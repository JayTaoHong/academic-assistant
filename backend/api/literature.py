import json
import os

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
import fitz
from sqlalchemy.orm import Session
from sqlalchemy import or_
from typing import List

from backend.database import get_db
from backend.models.literature import Literature
from backend.utils.logger import get_logger
from backend.worker import parse_pdf_task
from rag.retriever import HybridRetriever

logger = get_logger(__name__)
router = APIRouter()


NOTE_FIELDS = [
    "core_contribution",
    "method_summary",
    "experiment_findings",
    "limitations",
    "personal_thoughts",
    "open_questions",
]


def _empty_structured_notes() -> dict:
    return {field: "" for field in NOTE_FIELDS}


def _parse_structured_notes(notes: str | None) -> dict:
    structured = _empty_structured_notes()
    if not notes:
        return structured

    try:
        parsed = json.loads(notes)
    except (TypeError, json.JSONDecodeError):
        structured["personal_thoughts"] = notes
        return structured

    if not isinstance(parsed, dict):
        structured["personal_thoughts"] = str(parsed)
        return structured

    for field in NOTE_FIELDS:
        value = parsed.get(field, "")
        structured[field] = value if isinstance(value, str) else str(value)
    return structured


def _serialize_structured_notes(value) -> str:
    if isinstance(value, dict):
        structured = _empty_structured_notes()
        for field in NOTE_FIELDS:
            field_value = value.get(field, "")
            structured[field] = field_value if isinstance(field_value, str) else str(field_value)
        return json.dumps(structured, ensure_ascii=False)
    if value is None:
        return ""
    return str(value)


def _literature_to_list_item(lit: Literature) -> dict:
    structured_notes = _parse_structured_notes(lit.notes)
    return {
        "id": lit.id,
        "title": lit.title,
        "authors": lit.authors,
        "abstract": lit.abstract[:200] + "..." if lit.abstract else "",
        "year": lit.year,
        "venue": lit.venue,
        "tags": lit.tags or "",
        "category": lit.category,
        "notes": lit.notes,
        "structured_notes": structured_notes,
        "parse_status": lit.parse_status or "completed",
        "parse_error": lit.parse_error,
        "chunk_count": lit.chunk_count or 0,
        "parse_task_id": lit.parse_task_id,
        "duplicate_of_id": lit.duplicate_of_id,
        "file_name": lit.file_name,
        "created_at": lit.created_at,
    }


def _literature_to_detail(literature: Literature) -> dict:
    structured_notes = _parse_structured_notes(literature.notes)
    return {
        "id": literature.id,
        "title": literature.title,
        "authors": literature.authors,
        "abstract": literature.abstract,
        "year": literature.year,
        "venue": literature.venue,
        "tags": literature.tags or "",
        "category": literature.category,
        "notes": literature.notes,
        "structured_notes": structured_notes,
        "parse_status": literature.parse_status or "completed",
        "parse_error": literature.parse_error,
        "chunk_count": literature.chunk_count or 0,
        "parse_task_id": literature.parse_task_id,
        "duplicate_of_id": literature.duplicate_of_id,
        "file_name": literature.file_name,
        "file_path": literature.file_path,
        "created_at": literature.created_at,
        "updated_at": literature.updated_at,
    }


@router.get("", response_model=List[dict])
async def get_all_literatures(
    q: str = Query("", description="按标题、作者、摘要、笔记搜索"),
    tag: str = Query("", description="按单个标签过滤"),
    category: str = Query("", description="按分类过滤"),
    venue: str = Query("", description="按会议/期刊过滤"),
    year: str = Query("", description="按年份过滤"),
    db: Session = Depends(get_db),
):
    """获取文献列表，支持搜索和标签/分类过滤"""
    try:
        query = db.query(Literature).filter(or_(
            Literature.parse_status.is_(None),
            Literature.parse_status != "duplicate",
        ))
        if q:
            like = f"%{q}%"
            query = query.filter(or_(
                Literature.title.ilike(like),
                Literature.authors.ilike(like),
                Literature.abstract.ilike(like),
                Literature.notes.ilike(like),
            ))
        if tag:
            query = query.filter(Literature.tags.ilike(f"%{tag}%"))
        if category:
            query = query.filter(Literature.category == category)
        if venue:
            query = query.filter(Literature.venue == venue)
        if year:
            query = query.filter(Literature.year == year)

        literatures = query.order_by(Literature.created_at.desc()).all()
        return [_literature_to_list_item(lit) for lit in literatures]
    except Exception as e:
        logger.error(f"获取文献列表失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取文献列表失败: {str(e)}")

@router.get("/{literature_id}", response_model=dict)
async def get_literature(literature_id: int, db: Session = Depends(get_db)):
    """获取单个文献详情"""
    try:
        literature = db.query(Literature).filter(Literature.id == literature_id).first()
        if not literature:
            raise HTTPException(status_code=404, detail="文献不存在")
        
        return _literature_to_detail(literature)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取文献详情失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取文献详情失败: {str(e)}")


@router.get("/{literature_id}/pdf")
async def get_literature_pdf(literature_id: int, db: Session = Depends(get_db)):
    """返回文献原始 PDF，用于前端来源预览。"""
    try:
        literature = db.query(Literature).filter(Literature.id == literature_id).first()
        if not literature:
            raise HTTPException(status_code=404, detail="文献不存在")
        if not literature.file_path or not os.path.exists(literature.file_path):
            raise HTTPException(status_code=404, detail="PDF 文件不存在")

        filename = literature.file_name or os.path.basename(literature.file_path)
        return FileResponse(
            literature.file_path,
            media_type="application/pdf",
            filename=filename,
            content_disposition_type="inline",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取 PDF 文件失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取 PDF 文件失败: {str(e)}")


@router.get("/{literature_id}/pdf/pages/{page_num}")
async def get_literature_pdf_page(
    literature_id: int,
    page_num: int,
    db: Session = Depends(get_db),
):
    """将 PDF 单页渲染为 PNG，用于来源高亮预览。"""
    try:
        literature = db.query(Literature).filter(Literature.id == literature_id).first()
        if not literature:
            raise HTTPException(status_code=404, detail="文献不存在")
        if not literature.file_path or not os.path.exists(literature.file_path):
            raise HTTPException(status_code=404, detail="PDF 文件不存在")

        doc = fitz.open(literature.file_path)
        try:
            if page_num < 1 or page_num > len(doc):
                raise HTTPException(status_code=404, detail="PDF 页码不存在")
            page = doc[page_num - 1]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            return Response(
                content=pixmap.tobytes("png"),
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=3600"},
            )
        finally:
            doc.close()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"渲染 PDF 页面失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"渲染 PDF 页面失败: {str(e)}")


@router.get("/{literature_id}/pdf/highlight")
async def get_literature_pdf_highlight(
    literature_id: int,
    page_num: int = Query(..., ge=1),
    x: float = Query(..., ge=0, le=1),
    y: float = Query(..., ge=0, le=1),
    w: float = Query(..., ge=0, le=1),
    h: float = Query(..., ge=0, le=1),
    db: Session = Depends(get_db),
):
    """返回带高亮标注的完整 PDF。"""
    try:
        literature = db.query(Literature).filter(Literature.id == literature_id).first()
        if not literature:
            raise HTTPException(status_code=404, detail="文献不存在")
        if not literature.file_path or not os.path.exists(literature.file_path):
            raise HTTPException(status_code=404, detail="PDF 文件不存在")

        doc = fitz.open(literature.file_path)
        try:
            if page_num < 1 or page_num > len(doc):
                raise HTTPException(status_code=404, detail="PDF 页码不存在")
            page = doc[page_num - 1]
            page_width = float(page.rect.width)
            page_height = float(page.rect.height)
            rect = fitz.Rect(
                x * page_width,
                y * page_height,
                min((x + w) * page_width, page_width),
                min((y + h) * page_height, page_height),
            )
            annot = page.add_highlight_annot(rect)
            annot.set_colors(stroke=(1, 0.72, 0))
            annot.set_opacity(0.35)
            annot.update()
            pdf_bytes = doc.tobytes(garbage=4, deflate=True)
            filename = literature.file_name or os.path.basename(literature.file_path)
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'inline; filename="{filename}"',
                    "Cache-Control": "no-store",
                },
            )
        finally:
            doc.close()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"生成 PDF 高亮预览失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"生成 PDF 高亮预览失败: {str(e)}")


@router.patch("/{literature_id}", response_model=dict)
async def update_literature(
    literature_id: int,
    body: dict,
    db: Session = Depends(get_db),
):
    """更新文献元数据、标签、分类和笔记"""
    try:
        literature = db.query(Literature).filter(Literature.id == literature_id).first()
        if not literature:
            raise HTTPException(status_code=404, detail="文献不存在")

        allowed_fields = {
            "title", "authors", "abstract", "year", "venue",
            "tags", "category", "notes",
        }
        for field, value in body.items():
            if field == "structured_notes":
                literature.notes = _serialize_structured_notes(value)
                continue
            if field == "notes":
                literature.notes = _serialize_structured_notes(value)
                continue
            if field in allowed_fields:
                setattr(literature, field, value)

        db.commit()
        db.refresh(literature)
        return _literature_to_detail(literature)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"更新文献失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"更新文献失败: {str(e)}")

@router.delete("/{literature_id}", response_model=dict)
async def delete_literature(literature_id: int, db: Session = Depends(get_db)):
    """删除文献"""
    try:
        literature = db.query(Literature).filter(Literature.id == literature_id).first()
        if not literature:
            raise HTTPException(status_code=404, detail="文献不存在")

        deleted_chunks = HybridRetriever().delete_documents(literature_id)
        db.delete(literature)
        db.commit()
        
        logger.info(f"删除文献成功: {literature_id}, 清理向量 chunk: {deleted_chunks}")
        return {"message": "文献删除成功", "deleted_chunks": deleted_chunks}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除文献失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"删除文献失败: {str(e)}")


@router.post("/{literature_id}/reparse", response_model=dict)
async def reparse_literature(literature_id: int, db: Session = Depends(get_db)):
    """重新解析文献：清理旧向量，重置状态，并重新提交后台解析任务"""
    try:
        literature = db.query(Literature).filter(Literature.id == literature_id).first()
        if not literature:
            raise HTTPException(status_code=404, detail="文献不存在")
        if not literature.file_path or not os.path.exists(literature.file_path):
            literature.parse_status = "failed"
            literature.parse_error = "PDF 文件不存在，无法重新解析"
            db.commit()
            raise HTTPException(status_code=400, detail="PDF 文件不存在，无法重新解析")

        deleted_chunks = HybridRetriever().delete_documents(literature_id)
        literature.parse_status = "pending"
        literature.parse_error = ""
        literature.chunk_count = 0
        db.commit()

        try:
            task = parse_pdf_task.delay(
                literature.file_path,
                literature.file_name or os.path.basename(literature.file_path),
                literature.venue or "",
                literature.file_hash or "",
                literature.id,
            )
        except Exception as e:
            literature.parse_status = "failed"
            literature.parse_error = f"提交解析任务失败: {str(e)}"
            db.commit()
            raise

        literature.parse_task_id = task.id
        db.commit()
        db.refresh(literature)

        logger.info(
            f"重新解析文献已提交: {literature_id}, task={task.id}, 清理向量 chunk: {deleted_chunks}"
        )
        result = _literature_to_detail(literature)
        result["deleted_chunks"] = deleted_chunks
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"重新解析文献失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"重新解析文献失败: {str(e)}")
