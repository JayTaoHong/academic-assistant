from pydantic import Field
from agent.base_agent import Tool
from backend.utils.logger import get_logger

logger = get_logger(__name__)

class CitationTool(Tool):
    """引用格式化工具，支持多种学术引用格式"""
    
    name: str = "citation_tool"
    description: str = "生成学术文献的引用格式，支持APA、MLA、GB/T 7714等格式"
    
    title: str = Field(..., description="文献标题")
    authors: str = Field(..., description="作者列表，多个作者用逗号分隔")
    year: str = Field(..., description="出版年份")
    journal: str = Field("", description="期刊名称")
    volume: str = Field("", description="卷号")
    issue: str = Field("", description="期号")
    pages: str = Field("", description="页码")
    format: str = Field("gb7714", description="引用格式，可选值：apa, mla, gb7714")
    
    async def arun(self) -> dict:
        """生成引用格式"""
        try:
            logger.info(f"生成{self.format}格式的引用: {self.title}")
            
            author_list = [author.strip() for author in self.authors.split(",")]
            
            if self.format.lower() == "apa":
                citation = self._format_apa(author_list)
            elif self.format.lower() == "mla":
                citation = self._format_mla(author_list)
            elif self.format.lower() == "gb7714":
                citation = self._format_gb7714(author_list)
            else:
                return {"error": f"不支持的引用格式: {self.format}"}
            
            return {
                "format": self.format,
                "citation": citation
            }
            
        except Exception as e:
            logger.error(f"生成引用出错: {str(e)}", exc_info=True)
            return {"error": f"生成引用时出错: {str(e)}"}
    
    def _format_apa(self, authors: list[str]) -> str:
        """APA格式"""
        if len(authors) == 1:
            author_str = f"{authors[0].split()[0]}, {authors[0].split()[1][0]}."
        elif len(authors) == 2:
            author_str = f"{authors[0].split()[0]}, {authors[0].split()[1][0]}., & {authors[1].split()[0]}, {authors[1].split()[1][0]}."
        else:
            author_str = f"{authors[0].split()[0]}, {authors[0].split()[1][0]}., et al."
        
        base = f"{author_str} ({self.year}). {self.title}."
        
        if self.journal:
            base += f" {self.journal}"
            if self.volume:
                base += f", {self.volume}"
                if self.issue:
                    base += f"({self.issue})"
            if self.pages:
                base += f", {self.pages}"
            base += "."
        
        return base
    
    def _format_mla(self, authors: list[str]) -> str:
        """MLA格式"""
        if len(authors) == 1:
            author_str = f"{authors[0].split()[0]}, {authors[0].split()[1]}."
        elif len(authors) == 2:
            author_str = f"{authors[0].split()[0]}, {authors[0].split()[1]}, and {authors[1]}."
        else:
            author_str = f"{authors[0].split()[0]}, {authors[0].split()[1]}, et al."
        
        base = f"{author_str} \"{self.title}.\""
        
        if self.journal:
            base += f" {self.journal}"
            if self.volume:
                base += f", vol. {self.volume}"
                if self.issue:
                    base += f", no. {self.issue}"
            if self.pages:
                base += f", pp. {self.pages}"
            base += f", {self.year}."
        
        return base
    
    def _format_gb7714(self, authors: list[str]) -> str:
        """GB/T 7714格式（中文标准）"""
        if len(authors) <= 3:
            author_str = ", ".join(authors) + "."
        else:
            author_str = ", ".join(authors[:3]) + ", 等."
        
        base = f"{author_str} {self.title}[J]."
        
        if self.journal:
            base += f" {self.journal}"
            if self.year:
                base += f", {self.year}"
                if self.volume:
                    base += f", {self.volume}"
                    if self.issue:
                        base += f"({self.issue})"
            if self.pages:
                base += f": {self.pages}"
            base += "."
        
        return base