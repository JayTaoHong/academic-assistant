import os
import re
import asyncio
from celery import Celery
from backend.utils.logger import get_logger
from agent.tools.parser_tool import PDFParserTool
from backend.database import SessionLocal, ensure_runtime_schema
from config.settings import settings

logger = get_logger(__name__)

ensure_runtime_schema()

# 初始化Celery
celery = Celery(
    "academic_assistant",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
)

celery.conf.timezone = "Asia/Shanghai"
celery.conf.beat_schedule = {
    "extract-user-memories": {
        "task": "backend.worker.extract_memories_task",
        "schedule": settings.MEMORY_EXTRACTION_INTERVAL_SECONDS,
    },
}


def _run_async(coro):
    """安全地运行异步协程，兼容已有事件循环的场景"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    else:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(asyncio.run, coro)
            return future.result()


def _clean_title(title: str) -> str:
    """清理论文标题：去掉冒号后的副标题，只保留字母数字和连字符"""
    title = title.split(":")[0]  # 只取冒号前
    title = title.split("：")[0]  # 中文冒号
    # 只保留字母、数字、空格、连字符
    title = re.sub(r"[^\w\s-]", "", title)
    # 压缩多余空格
    title = re.sub(r"\s+", "_", title.strip())
    return title


def _clean_filename_part(value: str) -> str:
    """清理文件名片段，保留可读信息并避免路径分隔符。"""
    value = re.sub(r"[^\w\s.-]", "_", value or "")
    value = re.sub(r"\s+", "_", value.strip())
    value = re.sub(r"_+", "_", value)
    return value.strip("._-")


def _build_display_name(year: str, venue: str, title: str) -> str:
    """构建显示文件名: 2026_ICLR_FLOWCAST.pdf 或 2022_arXiv_LDM.pdf"""
    cleaned_year = _clean_filename_part(year)
    cleaned_venue = _clean_filename_part(venue)
    cleaned_title = _clean_title(title)
    parts = [p for p in [cleaned_year, cleaned_venue, cleaned_title] if p]
    name = "_".join(parts)
    return f"{name or 'paper'}.pdf"


def _unique_file_path(directory: str, file_name: str, current_path: str = "") -> str:
    """返回不覆盖已有 PDF 的目标路径。"""
    base, ext = os.path.splitext(file_name)
    candidate = os.path.join(directory, file_name)
    index = 2
    while os.path.exists(candidate) and os.path.abspath(candidate) != os.path.abspath(current_path):
        candidate = os.path.join(directory, f"{base}_{index}{ext}")
        index += 1
    return candidate


@celery.task(bind=True, max_retries=3)
def parse_pdf_task(
    self,
    file_path: str,
    file_name: str,
    venue: str = "",
    file_hash: str = "",
    literature_id: int | None = None,
):
    """异步解析PDF文件任务"""
    try:
        logger.info(f"开始异步解析PDF: {file_path}")

        db = SessionLocal()

        try:
            parser = PDFParserTool(db_session=db)
            parser.file_path = file_path
            parser.source_file_name = file_name
            parser.literature_id = literature_id

            result = _run_async(parser.arun())

            if "error" in result:
                raise Exception(result["error"])
            if result.get("duplicate"):
                logger.info(
                    "PDF重复上传，已跳过重命名和向量入库: "
                    f"upload={result.get('literature_id')}, existing={result.get('duplicate_of_id')}"
                )
                return result

            # 解析成功后，按规则重命名文件
            # venue：用户指定的优先，LLM 自动识别的作为备选
            llm_venue = str(result.get("venue", "") or "")
            final_venue = venue or llm_venue

            year = str(result.get("year", "")) or ""
            title = result.get("title", "")
            if not year:
                # 尝试从文件名提取年份
                m = re.match(r"(\d{4})", file_name)
                if m:
                    year = m.group(1)

            if title:
                new_name = _build_display_name(year, final_venue, title)
                os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
                new_path = _unique_file_path(settings.UPLOAD_DIR, new_name, file_path)
                new_name = os.path.basename(new_path)
                try:
                    os.rename(file_path, new_path)
                    # 更新数据库中的文件路径
                    from backend.models.literature import Literature
                    lit = db.query(Literature).filter(
                        Literature.id == result["literature_id"]
                    ).first()
                    if lit:
                        lit.file_path = new_path
                        lit.file_name = new_name
                        lit.file_hash = file_hash
                        lit.year = year or lit.year
                        lit.venue = final_venue or lit.venue
                        lit.parse_status = "completed"
                        lit.parse_error = ""
                        lit.chunk_count = result.get("chunk_count", lit.chunk_count or 0)
                        db.commit()
                    logger.info(f"文件已重命名: {file_path} → {new_path}")
                    result["file_path"] = new_path
                except OSError as e:
                    logger.warning(f"文件重命名失败（保留原名）: {e}")

            logger.info(f"PDF解析完成: {file_path}, 文献ID: {result['literature_id']}")
            return result

        finally:
            db.close()

    except Exception as e:
        logger.error(f"PDF解析失败: {str(e)}", exc_info=True)
        if literature_id:
            db = SessionLocal()
            try:
                from backend.models.literature import Literature
                lit = db.query(Literature).filter(Literature.id == literature_id).first()
                if lit:
                    lit.parse_status = "failed"
                    lit.parse_error = str(e)
                    db.commit()
            finally:
                db.close()
        self.retry(exc=e, countdown=60)


@celery.task(bind=True, max_retries=1)
def extract_memories_task(self):
    """后台批量提取记忆关键事实（建议每天跑一次）"""
    from backend.models.memory import MemoryItem
    from openai import OpenAI

    db = SessionLocal()
    try:
        batch_size = max(1, settings.MEMORY_EXTRACTION_BATCH_SIZE)
        items = (
            db.query(MemoryItem)
            .filter(MemoryItem.extracted == False)
            .limit(batch_size)
            .all()
        )
        if not items:
            return {"status": "no new memories"}

        # 构建批量提取 prompt
        dialogs = []
        for item in items:
            dialogs.append(f"Q: {item.query[:200]}\nA: {item.response[:200]}")
        dialog_text = "\n---\n".join(dialogs)

        prompt = (
            "从以下用户与AI助手的对话中提取关键事实（每条一句话），"
            "合并相似内容。返回格式：每行一条事实，用换行分隔。\n\n"
            f"{dialog_text}"
        )

        client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        )
        response = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1000,
        )
        facts_text = response.choices[0].message.content or ""

        # 解析事实并更新
        facts = [f.strip() for f in facts_text.split("\n") if f.strip() and not f.strip().startswith("#")]

        for item in items:
            item.extracted = True
            # 把提取到的事实分配给相关的记忆条目
            for fact in facts:
                if any(kw in item.query[:50] or kw in item.response[:50] for kw in fact.split()[:3]):
                    item.summary = fact[:500]
                    break

        db.commit()
        logger.info(f"记忆提取完成: {len(items)} 条处理, {len(facts)} 条事实")
        return {"status": "ok", "items_processed": len(items), "facts_extracted": len(facts)}

    except Exception as e:
        logger.error(f"记忆提取失败: {e}")
        return {"status": "error", "error": str(e)}
    finally:
        db.close()
