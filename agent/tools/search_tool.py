import aiohttp
import feedparser
from pydantic import Field
from agent.base_agent import Tool
from backend.utils.logger import get_logger
from backend.utils.monitoring import duration_ms, increment, log_event, now_ms, observe_latency
from config.settings import settings

logger = get_logger(__name__)

class AcademicSearchTool(Tool):
    """学术文献检索工具，支持arXiv和Semantic Scholar"""
    
    name: str = "academic_search"
    description: str = "在arXiv和Semantic Scholar上检索相关学术文献"
    
    query: str = Field(..., description="检索关键词")
    max_results: int = Field(5, description="返回的最大结果数")
    source: str = Field("both", description="检索来源，可选值：arxiv, semantic_scholar, both")
    
    async def arun(self) -> dict:
        """异步检索学术文献"""
        start = now_ms()
        logger.info(f"开始检索学术文献: {self.query}, 来源: {self.source}")

        results = []

        if self.source in ["arxiv", "both"]:
            try:
                results.extend(await self._search_arxiv())
            except Exception as e:
                logger.warning(f"arXiv 检索失败（不影响其他来源）: {e}")

        if self.source in ["semantic_scholar", "both"]:
            try:
                results.extend(await self._search_semantic_scholar())
            except Exception as e:
                logger.warning(f"Semantic Scholar 检索失败（不影响其他来源）: {e}")

        if not results:
            elapsed = duration_ms(start)
            increment("academic_search_error_total", source=self.source)
            observe_latency("academic_search_duration_ms", elapsed, source=self.source)
            log_event(
                "academic_search",
                level="warning",
                query=self.query,
                source=self.source,
                max_results=self.max_results,
                returned=0,
                duration_ms=elapsed,
                status="error",
            )
            return {"error": "所有检索源均无法访问，请稍后重试"}

        # 去重
        seen_titles = set()
        unique_results = []
        for result in results:
            if result["title"] not in seen_titles:
                seen_titles.add(result["title"])
                unique_results.append(result)

        final_results = unique_results[:self.max_results]
        logger.info(f"检索完成，共找到{len(final_results)}篇相关文献")
        elapsed = duration_ms(start)
        increment("academic_search_total", source=self.source)
        observe_latency("academic_search_duration_ms", elapsed, source=self.source)
        log_event(
            "academic_search",
            query=self.query,
            source=self.source,
            max_results=self.max_results,
            returned=len(final_results),
            duration_ms=elapsed,
            status="ok",
        )

        return {
            "query": self.query,
            "total_results": len(final_results),
            "papers": final_results,
        }
    
    async def _search_arxiv(self) -> list[dict]:
        """在arXiv上检索文献（异步版本）"""
        params = {
            "search_query": f"all:{self.query}",
            "start": 0,
            "max_results": self.max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        headers = {"User-Agent": "AcademicAssistant/1.0 (mailto:user@example.com)"}

        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(
                "https://export.arxiv.org/api/query", params=params
            ) as response:
                response.raise_for_status()
                text = await response.text()
        
        feed = feedparser.parse(text)
        
        results = []
        for entry in feed.entries:
            results.append({
                "title": entry.title,
                "authors": [author.name for author in entry.authors],
                "abstract": entry.summary,
                "arxiv_id": entry.id.split("/")[-1],
                "pdf_url": entry.link.replace("abs", "pdf") + ".pdf",
                "published": entry.published,
                "source": "arXiv"
            })
        
        return results
    
    async def _search_semantic_scholar(self) -> list[dict]:
        """在Semantic Scholar上检索文献（异步版本）"""
        headers = {
            "User-Agent": "AcademicAssistant/1.0",
            "x-api-key": settings.SEMANTIC_SCHOLAR_API_KEY,
        }
        params = {
            "query": self.query,
            "limit": self.max_results,
            "fields": "title,authors,abstract,url,year,citationCount",
        }

        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                headers=headers,
                params=params
            ) as response:
                response.raise_for_status()
                data = await response.json()
        
        results = []
        for paper in data.get("data", []):
            results.append({
                "title": paper["title"],
                "authors": [author["name"] for author in paper["authors"]],
                "abstract": paper.get("abstract", "无摘要"),
                "url": paper["url"],
                "year": paper.get("year"),
                "citation_count": paper.get("citationCount", 0),
                "source": "Semantic Scholar"
            })
        
        return results
