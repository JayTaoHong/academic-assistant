import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from backend.utils.logger import get_logger

logger = get_logger(__name__)


SECTION_PATTERNS = [
    ("Abstract", r"abstract"),
    ("Introduction", r"introduction|1\s+introduction"),
    ("Related Work", r"related\s+work|background"),
    ("Method", r"method|methods|methodology|approach|model|architecture"),
    ("Experiments", r"experiment|experiments|evaluation|results"),
    ("Discussion", r"discussion|analysis"),
    ("Limitations", r"limitation|limitations"),
    ("Conclusion", r"conclusion|conclusions"),
]


def _detect_section_header(line: str) -> str | None:
    """识别论文常见章节标题，返回规范章节名。"""
    text = re.sub(r"\s+", " ", line or "").strip()
    if not text or len(text) > 120:
        return None

    normalized = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", text).strip()
    normalized = normalized.strip(":：.- ").lower()
    if not normalized:
        return None

    for section, pattern in SECTION_PATTERNS:
        if re.fullmatch(pattern, normalized):
            return section
        if section == "Abstract" and normalized.startswith("abstract "):
            return section
    return None


def _split_page_into_sections(page_text: str, active_section: str) -> tuple[list[tuple[str, str]], str]:
    """将单页文本按章节标题粗分，并延续上一页章节。"""
    segments: list[tuple[str, str]] = []
    current_section = active_section or "Front Matter"
    buffer: list[str] = []

    def flush():
        content = "\n".join(buffer).strip()
        if content:
            segments.append((current_section, content))
        buffer.clear()

    for line in page_text.splitlines():
        detected = _detect_section_header(line)
        if detected:
            flush()
            current_section = detected
        buffer.append(line)

    flush()
    return segments, current_section


def _strip_reference_section(text: str) -> str:
    """移除参考文献/附录等低价值尾部章节"""
    # 匹配常见的参考文献标题（独立成行的 "References" 或 "REFERENCES" 等）
    patterns = [
        r"\n{1,2}[Rr]eferences?\s*\n",
        r"\n{1,2}REFERENCES\s*\n",
        r"\n{1,2}Bibliography\s*\n",
        r"\n{1,2}BIBLIOGRAPHY\s*\n",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m and m.start() > len(text) * 0.2:  # 在前 20% 的位置不算（可能是目录）
            text = text[:m.start()]
            break
    return text


def _is_noise_chunk(chunk: Document) -> bool:
    """过滤表格、参考文献、附录等低质量文本块"""
    content = chunk.page_content
    if len(content) < 80:
        return True
    # 字母占比过低 → 表格或数字堆
    alpha = sum(1 for c in content if c.isalpha()) / max(len(content), 1)
    if alpha < 0.35:
        return True
    # 空白字符过多
    space = sum(1 for c in content if c.isspace()) / max(len(content), 1)
    if space > 0.4:
        return True
    # 以引用编号开头的行太多 → 参考文献列表
    ref_lines = len(re.findall(r"^\s*\[\d+\]", content, re.MULTILINE))
    if ref_lines >= 3:
        return True
    # 包含 "Changelog" 或 "Acknowledg" 等无关章节标题
    noise_headers = ["changelog", "acknowledg", "appendix", "supplementary"]
    first_line = content.split("\n")[0].strip().lower() if content else ""
    if any(h in first_line for h in noise_headers):
        return True
    return False


class SemanticChunker:
    """语义切分器（递归字符切分 + 质量过滤）"""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            length_function=len,
        )

    def split_text(self, text: str) -> list[Document]:
        """将文本切分为多个文档块，过滤低质量块"""
        logger.info(f"开始切分文本，总长度: {len(text)}")

        # 先去除参考文献等尾部章节
        text = _strip_reference_section(text)

        chunks = self.text_splitter.create_documents([text])

        # 过滤噪声块
        before = len(chunks)
        chunks = [c for c in chunks if not _is_noise_chunk(c)]
        logger.info(f"文本切分完成: {before} → {len(chunks)} 个有效块（过滤 {before - len(chunks)} 个噪声块）")
        return chunks

    def split_pages(self, pages: list[tuple[int, str]]) -> list[Document]:
        """按页切分文本，保留 chunk 对应的 PDF 页码。"""
        total_length = sum(len(text) for _, text in pages)
        logger.info(f"开始按页切分文本，总长度: {total_length}, 页数: {len(pages)}")

        chunks: list[Document] = []
        skipped = 0
        active_section = "Front Matter"
        for page_num, page_text in pages:
            if not page_text.strip():
                continue
            segments, active_section = _split_page_into_sections(page_text, active_section)
            for section, segment_text in segments:
                page_chunks = self.text_splitter.create_documents([segment_text])
                for chunk in page_chunks:
                    if _is_noise_chunk(chunk):
                        skipped += 1
                        continue
                    chunk.metadata = {
                        **(chunk.metadata or {}),
                        "page_num": page_num,
                        "section": section,
                    }
                    chunks.append(chunk)

        logger.info(f"按页切分完成: {len(chunks)} 个有效块（过滤 {skipped} 个噪声块）")
        return chunks
