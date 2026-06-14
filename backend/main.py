from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session
from backend.utils.exceptions import global_exception_handler, http_exception_handler
import os
import re
import uuid
import hashlib
import redis

from config.settings import settings
from backend.database import get_db, engine, ensure_runtime_schema
from backend.models import Base
from backend.api import chat, evals, literature, review, sessions
from backend.utils.logger import get_logger
from backend.utils.monitoring import (
    duration_ms,
    increment,
    log_event,
    now_ms,
    observe_latency,
    snapshot_metrics,
)
from backend.worker import parse_pdf_task

logger = get_logger(__name__)

# 创建数据库表
Base.metadata.create_all(bind=engine)
ensure_runtime_schema()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG
)

# 配置CORS（安全版本）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        # 生产环境添加你的实际域名
        # "https://yourdomain.com"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_monitoring_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    start = now_ms()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed = duration_ms(start)
        path = request.url.path
        method = request.method
        increment("http_requests_total", method=method, path=path, status=status_code)
        observe_latency("http_request_duration_ms", elapsed, method=method, path=path)
        log_event(
            "http_request",
            request_id=request_id,
            method=method,
            path=path,
            status_code=status_code,
            duration_ms=elapsed,
        )


# 注册API路由
app.include_router(chat.router, prefix="/api/v1/chat", tags=["chat"])
app.include_router(literature.router, prefix="/api/v1/literature", tags=["literature"])
app.include_router(review.router, prefix="/api/v1/review", tags=["review"])
app.include_router(evals.router, prefix="/api/v1/evals", tags=["evals"])
app.include_router(sessions.router, prefix="/api/v1/sessions", tags=["sessions"])

# 确保上传目录存在
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

# 注册异常处理器
app.add_exception_handler(Exception, global_exception_handler)
app.add_exception_handler(HTTPException, http_exception_handler)

@app.get("/")
async def root():
    return {"message": f"欢迎使用{settings.APP_NAME} API", "version": settings.APP_VERSION}


@app.get("/health")
async def health():
    checks = {}

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["database"] = {"status": "ok"}
    except Exception as e:
        checks["database"] = {"status": "error", "detail": str(e)}

    try:
        redis_client = redis.Redis.from_url(settings.REDIS_URL, socket_connect_timeout=0.2, socket_timeout=0.2)
        redis_client.ping()
        checks["redis"] = {"status": "ok"}
    except Exception as e:
        checks["redis"] = {"status": "error", "detail": str(e)}

    checks["vector_store"] = {
        "status": "ok" if os.path.isdir(settings.CHROMA_PERSIST_DIRECTORY) else "missing",
        "path": settings.CHROMA_PERSIST_DIRECTORY,
    }
    checks["llm_config"] = {
        "status": "ok" if settings.DEEPSEEK_API_KEY else "missing_api_key",
        "model": settings.LLM_MODEL,
        "base_url": settings.DEEPSEEK_BASE_URL,
    }

    status = "ok" if all(c["status"] == "ok" for c in checks.values()) else "degraded"
    return {
        "status": status,
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "checks": checks,
    }


@app.get("/metrics")
async def metrics():
    return snapshot_metrics()

def _compute_file_hash(content: bytes) -> str:
    """计算文件内容的 SHA256 哈希（用于去重）"""
    return hashlib.sha256(content).hexdigest()


@app.post("/api/v1/upload", summary="上传PDF文献")
async def upload_pdf(
    file: UploadFile = File(...),
    venue: str = Form("", description="会议/期刊简写，如 ICLR、CVPR。留空则由 LLM 自动识别"),
    db: Session = Depends(get_db)
):
    start = now_ms()
    try:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="只支持上传PDF文件")

        # 校验文件大小
        content = await file.read()
        if len(content) > settings.MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"文件大小超过限制，最大允许{settings.MAX_UPLOAD_SIZE//1024//1024}MB"
            )

        # 内容去重：SHA256 查数据库，同一 PDF 无论什么路径/文件名都能识别
        content_hash = _compute_file_hash(content)
        from backend.models.literature import Literature
        existing = db.query(Literature).filter(
            Literature.file_hash == content_hash
        ).first()
        if existing:
            logger.info(f"文件已存在（哈希去重）: {existing.file_path}")
            increment("pdf_upload_duplicate_total")
            log_event(
                "pdf_upload_duplicate",
                literature_id=existing.id,
                file_name=file.filename,
                size_bytes=len(content),
            )
            return {
                "file_id": str(existing.id),
                "file_name": file.filename,
                "file_path": existing.file_path,
                "title": existing.title,
                "literature_id": existing.id,
                "parse_status": existing.parse_status or "completed",
                "parse_error": existing.parse_error,
                "chunk_count": existing.chunk_count or 0,
                "message": "文件已存在，无需重复上传",
            }

        # 保存文件
        file_id = str(uuid.uuid4())
        file_path = os.path.join(settings.UPLOAD_DIR, f"{file_id}.pdf")
        with open(file_path, "wb") as f:
            f.write(content)

        logger.info(f"文件上传成功: {file_path}")

        literature = Literature(
            title=os.path.splitext(file.filename)[0],
            authors="",
            abstract="",
            file_path=file_path,
            file_name=file.filename,
            file_hash=content_hash,
            venue=venue or "",
            parse_status="pending",
            parse_error="",
            chunk_count=0,
        )
        db.add(literature)
        db.commit()
        db.refresh(literature)

        # 提交异步解析任务
        try:
            task = parse_pdf_task.delay(
                file_path,
                file.filename,
                venue,
                content_hash,
                literature.id,
            )
        except Exception as e:
            literature.parse_status = "failed"
            literature.parse_error = f"提交解析任务失败: {str(e)}"
            db.commit()
            raise

        literature.parse_task_id = task.id
        db.commit()
        elapsed = duration_ms(start)
        increment("pdf_upload_total")
        observe_latency("pdf_upload_duration_ms", elapsed)
        log_event(
            "pdf_upload",
            file_id=file_id,
            literature_id=literature.id,
            file_name=file.filename,
            size_bytes=len(content),
            task_id=task.id,
            duration_ms=elapsed,
        )

        return {
            "file_id": file_id,
            "file_name": file.filename,
            "file_path": file_path,
            "literature_id": literature.id,
            "venue": venue,
            "task_id": task.id,
            "parse_status": literature.parse_status,
            "message": "文件上传成功，正在后台解析"
        }

    except HTTPException:
        raise
    except Exception as e:
        increment("pdf_upload_error_total")
        logger.error(f"文件上传失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"文件上传失败: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG
    )
