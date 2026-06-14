import re

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.literature import Literature
from backend.utils.logger import get_logger
from agent.base_agent import BaseAgent
from agent.tools.search_tool import AcademicSearchTool
from rag.retriever import HybridRetriever

logger = get_logger(__name__)
router = APIRouter()


class ReviewRequest(BaseModel):
    topic: str
    max_papers: int = 10
    include_abstract: bool = True
    source: str = "external"


class ReviewResponse(BaseModel):
    topic: str
    summary: str
    paper_count: int
    papers: list[dict]
    source: str = "external"
    sources: list[dict] = []
    evidence_summary: list[dict] = []


# ---------------------------------------------------------------------------
# 综述写作的系统提示词
# ---------------------------------------------------------------------------

REVIEW_WRITER_PROMPT = """你是一个专业的学术文献综述撰写助手。

用户会提供一批学术论文信息及原文片段，以及一个研究主题。请你基于这些材料，
生成一份结构化、可追溯的学术文献综述。

综述必须包含以下六个部分：
- **研究背景与意义**
- **方法谱系与主要进展**
- **关键论文对比**
- **现有不足与挑战**
- **未来发展趋势**
- **参考文献**

要求：
- 每一部分引用具体文献，格式 [作者, 年份]
- 如果上下文提供了 [S1]、[S2] 等原文片段编号，涉及具体事实、实验结果、公式、方法描述时必须标注对应片段编号
- 如果上下文来自本地文献库，所有实质性判断必须来自给定论文和片段；不要补充未被材料支持的外部事实
- **关键论文对比**部分必须使用 Markdown 表格，列包含：论文、核心问题、方法/模型、证据、局限
- 正文中使用到的片段编号必须来自上下文中真实存在的 [S] 编号
- 数学公式必须使用 Markdown/KaTeX 兼容格式：行内公式用 `$...$`，独立公式用 `$$...$$`
- 不要使用 `\(...\)`、`\[...\]` 或方括号包裹公式；不要把中文说明文字放进公式块
- 逻辑清晰、内容充实，总字数不少于 800 字
- 如果材料不足以覆盖某个部分，要明确写出“当前材料不足以判断”，不要编造
- 在综述末尾列出所有引用的参考文献"""

LOCAL_REVIEW_NO_EVIDENCE_MESSAGE = (
    "当前本地文献库中没有检索到足够支撑该主题综述的原文片段。"
    "建议先上传更多相关论文，或换用更具体的研究主题后再生成。"
)


# ---------------------------------------------------------------------------
# 从检索结果中提取文献元数据
# ---------------------------------------------------------------------------

def _extract_papers(search_result: dict, max_papers: int) -> list[dict]:
    """从 AcademicSearchTool 的返回结果中提取文献信息"""
    papers = []
    seen_titles = set()

    for paper in search_result.get("papers", []):
        title = paper.get("title", "").strip()
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)
        papers.append({
            "title": title,
            "authors": (
                ", ".join(paper.get("authors", []))
                if isinstance(paper.get("authors"), list)
                else paper.get("authors", "")
            ),
            "year": str(paper.get("year") or paper.get("published", ""))[:4],
            "abstract": paper.get("abstract", "")[:500] if paper.get("abstract") else "",
            "source": paper.get("source", ""),
            "url": paper.get("url") or paper.get("pdf_url", ""),
        })

    return papers[:max_papers]


def _build_context(papers: list[dict]) -> str:
    """将文献列表格式化为 LLM 上下文"""
    parts = ["以下是通过学术检索获取的相关文献：\n"]
    for i, p in enumerate(papers, 1):
        parts.append(f"[{i}] **{p['title']}**")
        parts.append(f"    作者: {p['authors']}")
        if p["year"]:
            parts.append(f"    年份: {p['year']}")
        if p["abstract"]:
            parts.append(f"    摘要: {p['abstract']}")
        parts.append("")
    return "\n".join(parts)


def _source_ref_number(ref: str) -> int:
    match = re.search(r"\d+", str(ref or ""))
    return int(match.group(0)) if match else 0


def _parse_source_refs(output: str) -> set[str]:
    """Extract local evidence refs such as S1, S2 from generated review text."""
    refs = re.findall(r"\[S(\d+)\]", output or "", flags=re.IGNORECASE)
    return {f"S{int(ref)}" for ref in refs if ref.isdigit()}


def _filter_cited_sources(sources: list[dict], output: str) -> list[dict]:
    cited_refs = _parse_source_refs(output)
    if not cited_refs:
        return []
    cited = [source for source in sources if source.get("ref") in cited_refs]
    return sorted(cited, key=lambda item: _source_ref_number(item.get("ref")))


def _build_reference_lines(papers: list[dict]) -> str:
    lines = []
    for index, paper in enumerate(papers, 1):
        authors = paper.get("authors") or "未知作者"
        year = paper.get("year") or "年份未知"
        title = paper.get("title") or f"论文 {index}"
        venue = paper.get("venue") or paper.get("source") or ""
        suffix = f". {venue}" if venue else ""
        lines.append(f"{index}. {authors} ({year}). {title}{suffix}.")
    return "\n".join(lines)


def _build_evidence_summary(sources: list[dict]) -> list[dict]:
    summary: dict[str, dict] = {}
    for source in sources:
        title = source.get("title") or "未命名文献"
        item = summary.setdefault(
            title,
            {
                "title": title,
                "year": source.get("year") or "",
                "venue": source.get("venue") or "",
                "refs": [],
                "sections": [],
                "pages": [],
            },
        )
        ref = source.get("ref")
        if ref and ref not in item["refs"]:
            item["refs"].append(ref)
        section = source.get("section")
        if section and section not in item["sections"]:
            item["sections"].append(section)
        page_num = source.get("page_num")
        if page_num and page_num not in item["pages"]:
            item["pages"].append(page_num)

    for item in summary.values():
        item["refs"].sort(key=_source_ref_number)
        item["pages"].sort()
    return list(summary.values())


def _build_review_instruction(topic: str, source_label: str, is_local: bool) -> str:
    grounding_rule = (
        "这是本地文献库任务。所有观点必须由 [P] 文献信息或 [S] 原文片段支撑；"
        "涉及方法、结果、局限和对比时必须带 [S] 编号。"
        if is_local
        else "这是外部检索任务。优先基于给定论文标题、作者、年份和摘要进行归纳，材料不足处要明确说明。"
    )
    return (
        f'请基于以上{source_label}材料，为主题 "{topic}" 撰写一份学术文献综述。\n'
        f"{grounding_rule}\n\n"
        "请严格使用以下 Markdown 结构：\n"
        f"# {topic} 文献综述\n"
        "## 研究背景与意义\n"
        "## 方法谱系与主要进展\n"
        "## 关键论文对比\n"
        "| 论文 | 核心问题 | 方法/模型 | 证据 | 局限 |\n"
        "| --- | --- | --- | --- | --- |\n"
        "## 现有不足与挑战\n"
        "## 未来发展趋势\n"
        "## 参考文献"
    )


def _build_insufficient_local_review(topic: str) -> str:
    return f"# {topic} 文献综述\n\n{LOCAL_REVIEW_NO_EVIDENCE_MESSAGE}"


def _local_literature_to_paper(literature: Literature, include_abstract: bool) -> dict:
    return {
        "literature_id": literature.id,
        "title": literature.title or "未命名文献",
        "authors": literature.authors or "",
        "year": literature.year or "",
        "abstract": (literature.abstract or "")[:800] if include_abstract else "",
        "source": "本地文献库",
        "venue": literature.venue or "",
        "tags": literature.tags or "",
        "category": literature.category or "",
    }


def _get_local_papers(db: Session, topic: str, max_papers: int, include_abstract: bool) -> list[dict]:
    like = f"%{topic}%"
    query = (
        db.query(Literature)
        .filter(or_(
            Literature.title.ilike(like),
            Literature.authors.ilike(like),
            Literature.abstract.ilike(like),
            Literature.tags.ilike(like),
            Literature.category.ilike(like),
            Literature.notes.ilike(like),
        ))
        .order_by(Literature.created_at.desc())
        .limit(max_papers)
    )
    literatures = query.all()
    if not literatures:
        literatures = (
            db.query(Literature)
            .order_by(Literature.created_at.desc())
            .limit(max_papers)
            .all()
        )
    return [_local_literature_to_paper(lit, include_abstract) for lit in literatures]


def _source_sort_key(item: dict) -> tuple[int, int]:
    try:
        lit_id = int(item.get("literature_id") or 0)
    except (TypeError, ValueError):
        lit_id = 0
    try:
        chunk_index = int(item.get("chunk_index") or 0)
    except (TypeError, ValueError):
        chunk_index = 0
    return lit_id, chunk_index


def _retrieve_local_sources(topic: str, papers: list[dict], max_sources: int) -> list[dict]:
    if not papers:
        return []

    retriever = HybridRetriever()
    by_key: dict[tuple[int, int], dict] = {}
    per_paper = max(1, min(3, max_sources // max(1, len(papers))))

    for paper in papers:
        literature_id = paper.get("literature_id")
        if not literature_id:
            continue
        docs = retriever.retrieve(topic, literature_id=literature_id, top_k=per_paper)
        for doc in docs:
            lit_id = doc.metadata.get("literature_id") or literature_id
            chunk_index = doc.metadata.get("chunk_index", 0)
            key = (int(lit_id), int(chunk_index))
            if key in by_key:
                continue
            by_key[key] = {
                "ref": f"S{len(by_key) + 1}",
                "literature_id": lit_id,
                "chunk_index": chunk_index,
                "page_num": doc.metadata.get("page_num"),
                "section": doc.metadata.get("section") or "",
                "highlight_x": doc.metadata.get("highlight_x"),
                "highlight_y": doc.metadata.get("highlight_y"),
                "highlight_w": doc.metadata.get("highlight_w"),
                "highlight_h": doc.metadata.get("highlight_h"),
                "title": paper.get("title"),
                "authors": paper.get("authors"),
                "year": paper.get("year"),
                "venue": paper.get("venue"),
                "content": doc.page_content[:700],
            }
            if len(by_key) >= max_sources:
                break
        if len(by_key) >= max_sources:
            break

    return sorted(by_key.values(), key=_source_sort_key)


def _build_local_context(papers: list[dict], sources: list[dict]) -> str:
    parts = ["以下是用户本地文献库中与主题相关的论文：\n"]
    for i, paper in enumerate(papers, 1):
        parts.append(f"[P{i}] **{paper['title']}**")
        if paper.get("authors"):
            parts.append(f"    作者: {paper['authors']}")
        if paper.get("year"):
            parts.append(f"    年份: {paper['year']}")
        if paper.get("venue"):
            parts.append(f"    会议/期刊: {paper['venue']}")
        if paper.get("abstract"):
            parts.append(f"    摘要: {paper['abstract']}")
        parts.append("")

    if sources:
        parts.append("以下是从本地论文原文中检索到的证据片段，写作时请引用片段编号：\n")
        for source in sources:
            location = f"p.{source['page_num']}" if source.get("page_num") else f"chunk {source.get('chunk_index', 0)}"
            section = source.get("section") or "Unknown Section"
            parts.append(f"[{source['ref']}] {source.get('title', '')} ({section} · {location})")
            parts.append(source.get("content", ""))
            parts.append("")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# API 端点
# ---------------------------------------------------------------------------

@router.post("", response_model=ReviewResponse)
async def generate_review(
    request: ReviewRequest,
    db: Session = Depends(get_db)
):
    """生成文献综述：支持外部检索或本地文献库两种来源。"""
    try:
        review_source = request.source if request.source in {"external", "local"} else "external"
        logger.info(
            f"开始生成文献综述: topic={request.topic}, max_papers={request.max_papers}, "
            f"source={review_source}"
        )

        if review_source == "local":
            papers = _get_local_papers(
                db,
                request.topic,
                request.max_papers,
                request.include_abstract,
            )
            sources = _retrieve_local_sources(
                request.topic,
                papers,
                max_sources=max(4, min(12, request.max_papers * 2)),
            )
            context = _build_local_context(papers, sources)
            source_label = "本地文献库"
            if not sources:
                logger.info(
                    f"本地文献综述证据不足: topic={request.topic}, papers_found={len(papers)}"
                )
                return ReviewResponse(
                    topic=request.topic,
                    summary=_build_insufficient_local_review(request.topic),
                    paper_count=len(papers),
                    papers=papers,
                    source=review_source,
                    sources=[],
                    evidence_summary=[],
                )
        else:
            search_tool = AcademicSearchTool(query=request.topic, max_results=request.max_papers)
            search_result = await search_tool.arun()

            papers = _extract_papers(search_result, request.max_papers)
            if not request.include_abstract:
                for p in papers:
                    p["abstract"] = ""
            sources = []
            context = _build_context(papers)
            source_label = "外部学术检索"

        user_prompt = (
            f"{context}\n\n"
            f"{_build_review_instruction(request.topic, source_label, review_source == 'local')}\n\n"
            f"参考文献条目如下，末尾参考文献部分必须基于这些条目：\n{_build_reference_lines(papers)}"
        )

        agent = BaseAgent(system_prompt=REVIEW_WRITER_PROMPT)
        result = await agent.arun(user_prompt)

        summary = result.get("output", "")
        cited_sources = _filter_cited_sources(sources, summary) if review_source == "local" else sources
        evidence_summary = _build_evidence_summary(cited_sources)
        logger.info(
            f"文献综述生成完成: topic={request.topic}, source={review_source}, "
            f"papers_found={len(papers)}, sources={len(cited_sources)}"
        )

        return ReviewResponse(
            topic=request.topic,
            summary=summary or f"抱歉，无法为 '{request.topic}' 生成综述，请稍后重试。",
            paper_count=len(papers),
            papers=papers,
            source=review_source,
            sources=cited_sources,
            evidence_summary=evidence_summary,
        )

    except Exception as e:
        logger.error(f"生成文献综述失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"生成文献综述失败: {str(e)}")
