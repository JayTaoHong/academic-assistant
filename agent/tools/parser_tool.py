import json
import os
import re
from datetime import datetime

import fitz  # PyMuPDF
from openai import AsyncOpenAI
from pydantic import Field
from sqlalchemy.orm import Session

from agent.base_agent import Tool
from backend.models.literature import Literature
from backend.utils.logger import get_logger
from backend.utils.monitoring import duration_ms, increment, log_event, now_ms, observe_latency
from config.settings import settings
from rag.chunker import SemanticChunker
from rag.embedding import EmbeddingModel
from rag.retriever import HybridRetriever

logger = get_logger(__name__)

_UNKNOWN_AUTHORS = {"", "未知作者", "unknown", "unknown author", "unknown authors", "n/a", "na"}
_AUTHOR_STOP_WORDS = {
    "abstract",
    "introduction",
    "keywords",
    "references",
    "proceedings",
    "conference",
    "published",
}
_AFFILIATION_MARKERS = {
    "university",
    "institute",
    "college",
    "laboratory",
    "laboratories",
    "department",
    "school",
    "faculty",
    "academy",
    "centre",
    "center",
    "labs",
    "research",
    "runway",
    "amazon",
    "google",
    "microsoft",
    "meta",
    "openai",
    "deepmind",
    "boson",
}
_ORG_ACRONYMS = {"AI", "ML", "AWS", "IBM", "IWR"}
_VENUE_ALIASES = {
    "NEURAL INFORMATION PROCESSING SYSTEMS": "NeurIPS",
    "NEURIPS": "NeurIPS",
    "NIPS": "NeurIPS",
    "INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS": "ICLR",
    "ICLR": "ICLR",
    "IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION": "CVPR",
    "CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION": "CVPR",
    "CVPR": "CVPR",
    "INTERNATIONAL CONFERENCE ON COMPUTER VISION": "ICCV",
    "ICCV": "ICCV",
    "EUROPEAN CONFERENCE ON COMPUTER VISION": "ECCV",
    "ECCV": "ECCV",
    "INTERNATIONAL CONFERENCE ON MACHINE LEARNING": "ICML",
    "ICML": "ICML",
    "ASSOCIATION FOR COMPUTATIONAL LINGUISTICS": "ACL",
    "ACL": "ACL",
    "EMNLP": "EMNLP",
    "AAAI": "AAAI",
    "IJCAI": "IJCAI",
    "KDD": "KDD",
    "SIGIR": "SIGIR",
    "WWW": "WWW",
    "ICRA": "ICRA",
    "IROS": "IROS",
    "UAI": "UAI",
    "AISTATS": "AISTATS",
    "COLT": "COLT",
}

_METADATA_PROMPT = """请从以下学术论文的首页文本中提取结构化信息，返回严格的 JSON 格式（不要 markdown 代码块）。

{
  "title": "论文完整标题",
  "authors": "作者1; 作者2; 作者3",
  "year": "2024",
  "abstract": "摘要内容（如能识别到）",
  "venue": "会议或期刊名称（如 ICLR/CVPR/NeurIPS/arXiv 等，如无法识别则留空）"
}

规则：
- title: 取论文完整标题，不要截断
- authors: 多个作者用 "; " 分隔
- year: 四位数字年份，如无法识别填 ""
- abstract: 如能在文本中找到摘要段落则提取，否则留空
- venue: 如能识别会议/期刊名则填，否则留空
- 只返回 JSON，不要任何额外文字

文本内容：
"""


def _parse_llm_json(raw: str) -> dict:
    """从 LLM 返回内容中提取 JSON"""
    raw = raw.strip()
    # 去掉可能的 markdown 代码块标记
    if raw.startswith("```"):
        lines = raw.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        raw = "\n".join(lines)
    # 找到 JSON 起止位置
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        raw = raw[start:end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def _normalize_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _looks_like_author_or_meta_line(line: str) -> bool:
    lowered = line.lower()
    if any(marker in lowered for marker in ["abstract", "published", "proceedings", "conference", "@"]):
        return True
    if re.search(r"\b(university|institute|college|laboratory|department)\b", lowered):
        return True
    if line.count(",") >= 2 or line.count(";") >= 2:
        return True
    return False


def _normalize_for_compare(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", text or "", flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().lower()


def _normalize_title_for_duplicate(title: str) -> str:
    title = _normalize_match_text(title)
    title = re.split(r"[:：]", title, maxsplit=1)[0]
    return _normalize_for_compare(title)


def _clean_author_name(line: str) -> str:
    line = re.sub(r"https?://\S+|\S+@\S+", "", line or "")
    line = line.replace("∗", "*")
    line = re.sub(r"[\*\u2020\u2021†‡§¶#]+", "", line)
    line = re.sub(r"(?<=\D)\d+\b", "", line)
    line = re.sub(r"\b\d+\b", "", line)
    line = re.sub(r"\([^)]*\)", "", line)
    line = re.sub(r"\[[^\]]*\]", "", line)
    line = re.sub(r"\s+", " ", line).strip(" ,;:-")
    return line


def _is_plausible_author_line(line: str) -> bool:
    cleaned = _clean_author_name(line)
    if not cleaned:
        return False

    lowered = cleaned.lower()
    if any(stop in lowered for stop in _AUTHOR_STOP_WORDS):
        return False
    if any(marker in lowered for marker in _AFFILIATION_MARKERS):
        return False
    if "@" in line or "http" in lowered or "www." in lowered:
        return False
    if re.search(r"\b(arxiv|doi|github|license|copyright)\b", lowered):
        return False

    parts = [part for part in re.split(r"\s+", cleaned) if part]
    if not 2 <= len(parts) <= 5:
        return False
    if any(part in _ORG_ACRONYMS for part in parts):
        return False
    if sum(bool(re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", part)) for part in parts) < 2:
        return False
    if len(cleaned) > 80:
        return False
    return True


def _normalize_authors(authors: str) -> str:
    raw = _normalize_match_text(authors)
    if raw.lower() in _UNKNOWN_AUTHORS:
        return ""

    parts = re.split(r"\s*(?:;|, and | and |\n)\s*", raw)
    cleaned = []
    seen = set()
    for part in parts:
        name = _clean_author_name(part)
        key = _normalize_for_compare(name)
        if not key or key in seen:
            continue
        if _is_plausible_author_line(name):
            cleaned.append(name)
            seen.add(key)
    return "; ".join(cleaned)


def _normalize_year_value(year: str) -> str:
    match = re.search(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", str(year or ""))
    if not match:
        return ""
    value = int(match.group(1))
    current_year = datetime.now().year
    if 1900 <= value <= current_year + 1:
        return str(value)
    return ""


def _normalize_venue_value(venue: str) -> str:
    raw = _normalize_match_text(venue)
    if not raw:
        return ""
    if re.search(r"\barxiv\b", raw, flags=re.IGNORECASE):
        return "arXiv"

    upper = re.sub(r"\s+", " ", raw.upper()).strip()
    for alias, canonical in sorted(_VENUE_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"(?<![A-Z0-9]){re.escape(alias)}(?![A-Z0-9])", upper):
            return canonical
    return raw[:100]


class PDFParserTool(Tool):
    """PDF文献解析工具"""

    name: str = "pdf_parser"
    description: str = "解析PDF文献，提取标题、作者、摘要、关键词、正文和参考文献等结构化信息"

    file_path: str = Field(..., description="PDF文件的本地路径")
    db_session: Session = Field(..., description="数据库会话")

    def __init__(self, db_session: Session):
        super().__init__(db_session=db_session)
        self.literature_id = None
        self.source_file_name = ""
        self.chunker = SemanticChunker()
        self.embedding_model = EmbeddingModel()
        self.retriever = HybridRetriever()

    def _repair_truncated_title(self, title: str, text: str) -> str:
        """修复 PDF 首页标题被 LLM 或行抽取截断的常见情况。"""
        title = _normalize_match_text(title)
        if not title:
            return title

        continuation_words = {"with", "for", "and", "of", "in", "on", "using", "via", "from", "to"}
        words = title.split()
        needs_repair = len(words) < 8 or words[-1].lower().strip(":,-") in continuation_words
        if not needs_repair:
            return title

        lines = [_normalize_match_text(line) for line in text[:3000].splitlines()]
        lines = [line for line in lines if line]
        title_lower = title.lower()
        for index, line in enumerate(lines[:25]):
            if line.lower() != title_lower:
                continue

            parts = [line]
            for next_line in lines[index + 1:index + 4]:
                joined = " ".join(parts)
                joined_last = joined.split()[-1].lower().strip(":,-") if joined.split() else ""
                expects_continuation = joined_last in continuation_words
                if _looks_like_author_or_meta_line(next_line):
                    break
                if not expects_continuation and _is_plausible_author_line(next_line):
                    break
                if len(" ".join(parts + [next_line])) > 180:
                    break
                parts.append(next_line)
                if len(parts) >= 2 and not parts[-1].lower().split()[-1].strip(":,-") in continuation_words:
                    break

            repaired = _normalize_match_text(" ".join(parts))
            if len(repaired) > len(title):
                return repaired
        return title

    def _choose_title(self, llm_title: str, metadata_title: str, text: str) -> str:
        """选择最可信标题，并修正 LLM 把作者拼进标题的情况。"""
        text_title = self._repair_truncated_title(self._extract_title_from_text(text), text)
        llm_title = self._repair_truncated_title(llm_title or "", text)
        metadata_title = _normalize_match_text(metadata_title or "")

        if llm_title and text_title:
            llm_norm = _normalize_for_compare(llm_title)
            text_norm = _normalize_for_compare(text_title)
            if llm_norm.startswith(text_norm) and llm_norm != text_norm:
                extra = llm_norm[len(text_norm):].strip()
                extra_words = extra.split()
                if 1 <= len(extra_words) <= 6:
                    return text_title
            if text_norm.startswith(llm_norm) and len(text_title) > len(llm_title):
                return text_title

        title = llm_title or metadata_title or text_title or "未命名文献"
        return _normalize_match_text(title)

    def _title_end_index(self, title: str, lines: list[str]) -> int:
        title_norm = _normalize_for_compare(title)
        if not title_norm:
            return -1

        for start in range(min(len(lines), 20)):
            combined = ""
            for end in range(start, min(len(lines), start + 5)):
                combined = _normalize_for_compare(f"{combined} {lines[end]}")
                if combined == title_norm or combined.startswith(title_norm):
                    return end
                if title_norm.startswith(combined):
                    continue
                if len(combined) > len(title_norm) + 40:
                    break
        return -1

    def _extract_authors_from_text(self, title: str, text: str) -> str:
        """从首页标题下方到 Abstract 之间提取作者行。"""
        lines = [_normalize_match_text(line) for line in text[:5000].splitlines()]
        lines = [line for line in lines if line]
        if not lines:
            return ""

        start = self._title_end_index(title, lines) + 1
        if start <= 0:
            start = 1

        authors = []
        seen = set()
        for line in lines[start:start + 80]:
            lowered = line.lower()
            if lowered in _AUTHOR_STOP_WORDS or lowered.startswith("abstract"):
                break
            if any(lowered.startswith(stop) for stop in ("abstract", "keywords", "1 introduction", "1. introduction")):
                break
            if _is_plausible_author_line(line):
                name = _clean_author_name(line)
                key = _normalize_for_compare(name)
                if key and key not in seen:
                    authors.append(name)
                    seen.add(key)
                continue

            # Many conference PDFs interleave one author per line with affiliation
            # and email lines. Keep scanning until the Abstract heading.
            if authors and len(authors) >= 20:
                break

        return "; ".join(authors)

    def _find_duplicate_literature(self, title: str, year: str) -> Literature | None:
        """按标题和年份判断同一篇论文是否已入库。"""
        title_key = _normalize_title_for_duplicate(title)
        if not title_key:
            return None

        query = self.db_session.query(Literature).filter(Literature.parse_status == "completed")
        if self.literature_id:
            query = query.filter(Literature.id != self.literature_id)

        for existing in query.all():
            if _normalize_title_for_duplicate(existing.title or "") != title_key:
                continue
            existing_year = _normalize_year_value(existing.year or "")
            current_year = _normalize_year_value(year or "")
            if existing_year and current_year and existing_year != current_year:
                continue
            return existing
        return None

    def _locate_chunk_bbox(self, page, chunk_text: str) -> dict | None:
        """用页面文本块近似定位 chunk 在 PDF 页内的矩形区域。"""
        chunk_norm = _normalize_match_text(chunk_text)
        if not chunk_norm:
            return None

        blocks = []
        for block in page.get_text("blocks") or []:
            if len(block) < 5:
                continue
            text = _normalize_match_text(str(block[4]))
            if not text:
                continue
            blocks.append({
                "text": text,
                "bbox": [float(block[0]), float(block[1]), float(block[2]), float(block[3])],
            })

        if not blocks:
            return None

        page_parts = []
        spans = []
        cursor = 0
        for block in blocks:
            if page_parts:
                page_parts.append(" ")
                cursor += 1
            start = cursor
            page_parts.append(block["text"])
            cursor += len(block["text"])
            spans.append({"start": start, "end": cursor, "bbox": block["bbox"]})

        page_norm = "".join(page_parts)
        needle = chunk_norm
        start = page_norm.find(needle)
        if start == -1:
            # RecursiveCharacterTextSplitter 可能在标点/空格处轻微改变边界，退而匹配前缀。
            for length in (300, 220, 160, 100, 60):
                if len(chunk_norm) < length:
                    continue
                needle = chunk_norm[:length]
                start = page_norm.find(needle)
                if start != -1:
                    break
        if start == -1:
            return None

        end = start + len(needle)
        matched = [
            span["bbox"]
            for span in spans
            if span["end"] >= start and span["start"] <= end
        ]
        if not matched:
            return None

        x0 = min(box[0] for box in matched)
        y0 = min(box[1] for box in matched)
        x1 = max(box[2] for box in matched)
        y1 = max(box[3] for box in matched)
        width = float(page.rect.width)
        height = float(page.rect.height)
        if width <= 0 or height <= 0:
            return None

        return {
            "highlight_x": max(0.0, min(1.0, x0 / width)),
            "highlight_y": max(0.0, min(1.0, y0 / height)),
            "highlight_w": max(0.0, min(1.0, (x1 - x0) / width)),
            "highlight_h": max(0.0, min(1.0, (y1 - y0) / height)),
        }

    async def arun(self) -> dict:
        """异步解析PDF文件"""
        start = now_ms()
        try:
            if not os.path.exists(self.file_path):
                return {"error": f"文件不存在: {self.file_path}"}

            logger.info(f"开始解析PDF文件: {self.file_path}")
            literature = None
            if self.literature_id:
                literature = self.db_session.query(Literature).filter(
                    Literature.id == self.literature_id
                ).first()
                if literature:
                    literature.parse_status = "processing"
                    literature.parse_error = ""
                    self.db_session.commit()

            # 使用PyMuPDF提取文本和元数据
            doc = fitz.open(self.file_path)
            text = ""
            page_texts = []
            page_count = 0
            for page in doc:
                page_count += 1
                page_text = page.get_text()
                page_texts.append((page_count, page_text))
                text += page_text + "\n\n"

            if not text:
                return {"error": "无法从PDF中提取文本内容"}

            # 提取元数据：优先 LLM，其次 PyMuPDF 内置元数据，最后启发式规则
            metadata = doc.metadata
            llm_result = await self._extract_metadata_via_llm(text)

            title = self._choose_title(llm_result.get("title", ""), metadata.get("title", ""), text)
            if (
                literature
                and literature.title
                and _normalize_title_for_duplicate(literature.title) == _normalize_title_for_duplicate(title)
            ):
                title = literature.title
            authors = (
                _normalize_authors(llm_result.get("authors", "")) or
                _normalize_authors(metadata.get("author", "")) or
                self._extract_authors_from_text(title, text) or
                "未知作者"
            )
            abstract = (
                llm_result.get("abstract") or
                self._extract_abstract_from_text(text)
            )
            year = (
                _normalize_year_value(llm_result.get("year", "")) or
                self._extract_year(text, metadata) or
                self._extract_year_from_filename(getattr(self, "source_file_name", "") or os.path.basename(self.file_path))
            )
            llm_venue = _normalize_venue_value(llm_result.get("venue", ""))
            text_venue = self._extract_venue_from_text(text)
            venue = text_venue if text_venue and text_venue != "arXiv" else (llm_venue or text_venue)

            duplicate = self._find_duplicate_literature(title, year)
            if duplicate and literature:
                literature.title = title
                literature.authors = authors
                literature.abstract = abstract
                literature.year = year
                literature.venue = venue
                literature.parse_status = "duplicate"
                literature.parse_error = f"该论文已存在，无需重复上传（已有文献 ID: {duplicate.id}）"
                literature.duplicate_of_id = duplicate.id
                literature.chunk_count = 0
                literature.file_hash = None
                self.db_session.commit()
                try:
                    doc.close()
                except Exception:
                    pass
                try:
                    if os.path.exists(self.file_path):
                        os.remove(self.file_path)
                except OSError as e:
                    logger.warning(f"删除重复上传 PDF 失败（保留原文件）: {e}")
                logger.info(f"检测到重复论文，跳过入库: duplicate={duplicate.id}, upload={literature.id}")
                return {
                    "literature_id": literature.id,
                    "duplicate": True,
                    "duplicate_of_id": duplicate.id,
                    "title": duplicate.title,
                    "authors": duplicate.authors,
                    "abstract": duplicate.abstract,
                    "year": duplicate.year,
                    "venue": duplicate.venue,
                    "chunk_count": duplicate.chunk_count or 0,
                    "message": literature.parse_error,
                }

            # 保存或更新文献信息到数据库
            if literature:
                literature.title = title
                literature.authors = authors
                literature.abstract = abstract
                literature.year = year
                literature.venue = venue
                literature.file_path = self.file_path
                literature.file_name = os.path.basename(self.file_path)
                literature.duplicate_of_id = None
            else:
                literature = Literature(
                    title=title,
                    authors=authors,
                    abstract=abstract,
                    year=year,
                    venue=venue,
                    file_path=self.file_path,
                    file_name=os.path.basename(self.file_path),
                    parse_status="processing",
                )
                self.db_session.add(literature)
            self.db_session.commit()

            # 语义切分：按页保留 page_num，便于前端跳转到原 PDF 页面
            chunks = self.chunker.split_pages(page_texts)
            if not chunks:
                return {"error": "PDF文本块为空，无法生成可检索内容"}
            for chunk in chunks:
                page_num = chunk.metadata.get("page_num")
                if not page_num:
                    continue
                try:
                    bbox = self._locate_chunk_bbox(doc[int(page_num) - 1], chunk.page_content)
                except Exception:
                    bbox = None
                if bbox:
                    chunk.metadata = {**(chunk.metadata or {}), **bbox}

            # 生成嵌入并保存到向量数据库
            embeddings = self.embedding_model.embed_documents([chunk.page_content for chunk in chunks])
            self.retriever.add_documents(chunks, embeddings, literature_id=literature.id)

            literature.parse_status = "completed"
            literature.parse_error = ""
            literature.duplicate_of_id = None
            literature.chunk_count = len(chunks)
            self.db_session.commit()

            logger.info(f"PDF解析完成，共生成{len(chunks)}个文本块")
            elapsed = duration_ms(start)
            increment("pdf_parse_total")
            observe_latency("pdf_parse_duration_ms", elapsed)
            log_event(
                "pdf_parse",
                literature_id=literature.id,
                file_path=self.file_path,
                page_count=page_count,
                chunk_count=len(chunks),
                title=title,
                year=year,
                venue=venue,
                duration_ms=elapsed,
            )

            return {
                "literature_id": literature.id,
                "title": title,
                "authors": authors,
                "abstract": abstract,
                "year": year,
                "venue": venue,
                "chunk_count": len(chunks),
            }

        except Exception as e:
            increment("pdf_parse_error_total")
            logger.error(f"PDF解析出错: {str(e)}", exc_info=True)
            log_event("pdf_parse_error", level="error", file_path=self.file_path, error=str(e))
            if self.literature_id:
                try:
                    literature = self.db_session.query(Literature).filter(
                        Literature.id == self.literature_id
                    ).first()
                    if literature:
                        literature.parse_status = "failed"
                        literature.parse_error = str(e)
                        self.db_session.commit()
                except Exception:
                    self.db_session.rollback()
            return {"error": f"解析PDF时出错: {str(e)}"}

    async def _extract_metadata_via_llm(self, text: str) -> dict:
        """使用 LLM 从 PDF 首页文本中提取结构化元数据"""
        start = now_ms()
        try:
            # 只取前 3000 字符（首页），足够提取标题/作者/摘要
            head = text[:3000]

            client = AsyncOpenAI(
                api_key=settings.DEEPSEEK_API_KEY,
                base_url=settings.DEEPSEEK_BASE_URL,
            )
            response = await client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[{"role": "user", "content": f"{_METADATA_PROMPT}\n\n{head}"}],
                temperature=0.0,
                max_tokens=800,
            )
            raw = response.choices[0].message.content or ""
            result = _parse_llm_json(raw)
            elapsed = duration_ms(start)
            increment("metadata_llm_calls_total", model=settings.LLM_MODEL)
            observe_latency("metadata_llm_duration_ms", elapsed, model=settings.LLM_MODEL)
            log_event(
                "metadata_llm_extract",
                model=settings.LLM_MODEL,
                success=bool(result),
                duration_ms=elapsed,
                title=(result.get("title", "")[:80] if result else ""),
            )
            if result:
                logger.info(f"LLM 提取元数据成功: title={result.get('title', '')[:60]}")
            return result
        except Exception as e:
            increment("metadata_llm_errors_total", model=settings.LLM_MODEL)
            logger.warning(f"LLM 提取元数据失败，回退到规则: {e}")
            log_event("metadata_llm_extract_error", level="warning", model=settings.LLM_MODEL, error=str(e))
            return {}

    def _extract_year(self, text: str, metadata: dict) -> str:
        """从文本或元数据中提取出版年份"""
        head = text[:5000]
        contextual_patterns = [
            r"\b(?:published|accepted|proceedings|conference|journal|workshop|arxiv|copyright|©)\D{0,80}(19\d{2}|20\d{2})\b",
            r"\b(19\d{2}|20\d{2})\D{0,80}\b(?:conference|proceedings|journal|workshop|cvpr|iccv|eccv|iclr|neurips|aaai|ijcai|acl|emnlp|arxiv)\b",
        ]
        for pattern in contextual_patterns:
            match = re.search(pattern, head, flags=re.IGNORECASE)
            if match:
                year = _normalize_year_value(match.group(1))
                if year:
                    return year

        # 再尝试 PyMuPDF 元数据。它常常是 PDF 生成/下载年份，只作为次级依据。
        for key in ("creationDate", "modDate"):
            val = metadata.get(key, "")
            if val and val.startswith("D:"):
                year = _normalize_year_value(val[2:6])
                if year:
                    return year

        # 最后从正文前部搜索常见年份格式
        # 匹配 "2024", "© 2024", "(2024)" 等
        m = re.search(r"(?:©|\(|^|\s)(19\d{2}|20\d{2})(?:\)|,|\s|$)", head[:1000], re.MULTILINE)
        if m:
            return _normalize_year_value(m.group(1))
        return ""

    def _extract_year_from_filename(self, file_name: str) -> str:
        """从上传文件名中提取年份，作为 PDF 正文缺失年份时的兜底。"""
        return _normalize_year_value(file_name)

    def _extract_venue_from_text(self, text: str) -> str:
        """从 PDF 首页/前言区域提取会议或期刊名，未发现正式 venue 时回退 arXiv。"""
        head = text[:7000]
        before_references = re.split(r"\n\s*references\s*\n", head, maxsplit=1, flags=re.IGNORECASE)[0]
        scan = before_references or head

        preferred_patterns = [
            r"published\s+as\s+(?:a\s+)?(?:conference|workshop|journal)?\s*paper\s+at\s+([A-Za-z][A-Za-z0-9/ .&-]{1,90})",
            r"\b\d+(?:st|nd|rd|th)\s+conference\s+on\s+neural\s+information\s+processing\s+systems\s*\((NeurIPS)\s+\d{4}\)",
            r"\b(?:accepted|appearing|to\s+appear|presented)\s+(?:at|in)\s+([A-Za-z][A-Za-z0-9/ .&-]{1,90})",
            r"\bproceedings\s+of\s+(?:the\s+)?([A-Za-z][A-Za-z0-9/ .&-]{1,90})",
        ]
        for pattern in preferred_patterns:
            match = re.search(pattern, scan, flags=re.IGNORECASE)
            if not match:
                continue
            venue = _normalize_venue_value(match.group(1))
            if venue and venue != "arXiv":
                return venue

        upper_scan = scan.upper()
        for alias, canonical in sorted(_VENUE_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
            if re.search(rf"(?<![A-Z0-9]){re.escape(alias)}(?:\s+\d{{4}})?(?![A-Z0-9])", upper_scan):
                return canonical

        if re.search(r"\barxiv\s*:\s*\d{4}\.\d+", scan, flags=re.IGNORECASE):
            return "arXiv"
        if re.search(r"\barxiv\b", scan, flags=re.IGNORECASE):
            return "arXiv"
        return ""

    def _extract_title_from_text(self, text: str) -> str:
        """从文本中提取标题（改进版）"""
        lines = text.split("\n")
        # 寻找最长的非空行作为标题候选
        candidate_lines = [line.strip() for line in lines if len(line.strip()) > 10]
        if candidate_lines:
            return candidate_lines[0]
        return "未命名文献"

    def _extract_abstract_from_text(self, text: str) -> str:
        """从文本中提取摘要（改进版）"""
        abstract_keywords = ["abstract", "摘要", "ABSTRACT", "Abstract"]
        for keyword in abstract_keywords:
            start_idx = text.lower().find(keyword.lower())
            if start_idx != -1:
                # 寻找摘要结束位置（通常是下一个大标题）
                end_keywords = ["introduction", "1.", "引言", "关键词", "keywords"]
                end_idx = len(text)
                for end_key in end_keywords:
                    idx = text.lower().find(end_key.lower(), start_idx + len(keyword))
                    if idx != -1 and idx < end_idx:
                        end_idx = idx

                abstract = text[start_idx + len(keyword):end_idx].strip()
                # 清理多余的空白字符
                abstract = " ".join(abstract.split())
                if len(abstract) > 50:  # 确保摘要有足够的长度
                    return abstract

        return "无法提取摘要"
