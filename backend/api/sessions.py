"""会话管理 API：创建、列表、详情、删除。"""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc, func

from backend.database import get_db
from backend.models.chat import ConversationSession, ChatMessage
from backend.schemas.chat import SessionCreate, SessionResponse, SessionDetail
from backend.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


def _session_payload(session: ConversationSession) -> dict:
    return {
        "id": session.id,
        "title": session.title,
        "created_at": session.created_at,
        "updated_at": session.updated_at or session.created_at,
    }


@router.post("", response_model=dict)
def create_session(
    body: SessionCreate,
    db: Session = Depends(get_db),
):
    """创建新对话会话"""
    if not body.title:
        reusable_sessions = (
            db.query(ConversationSession)
            .filter(
                ConversationSession.user_id == body.user_id,
                ConversationSession.literature_id == body.literature_id,
                ConversationSession.is_deleted == False,
            )
            .order_by(desc(func.coalesce(ConversationSession.updated_at, ConversationSession.created_at)))
            .all()
        )
        for existing in reusable_sessions:
            msg_count = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_id == existing.id)
                .count()
            )
            if msg_count == 0:
                return _session_payload(existing)

    session = ConversationSession(
        id=str(uuid.uuid4()),
        user_id=body.user_id,
        literature_id=body.literature_id,
        title=body.title or "新对话",
        updated_at=func.now(),
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return _session_payload(session)


@router.get("", response_model=list[SessionResponse])
def list_sessions(
    user_id: str = Query("default_user"),
    db: Session = Depends(get_db),
):
    """列出用户的所有活跃会话（按更新时间降序）"""
    sessions = (
        db.query(ConversationSession)
        .filter(
            ConversationSession.user_id == user_id,
            ConversationSession.is_deleted == False,
        )
        .order_by(desc(func.coalesce(ConversationSession.updated_at, ConversationSession.created_at)))
        .all()
    )
    result = []
    for s in sessions:
        msg_count = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == s.id)
            .count()
        )
        result.append(SessionResponse(
            id=s.id,
            title=s.title,
            message_count=msg_count,
            created_at=s.created_at,
            updated_at=s.updated_at,
        ))
    return result


@router.get("/{session_id}", response_model=SessionDetail)
def get_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    """获取会话详情，包含完整消息历史"""
    session = (
        db.query(ConversationSession)
        .filter(
            ConversationSession.id == session_id,
            ConversationSession.is_deleted == False,
        )
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at)
        .all()
    )
    # 按时间交叉排列：user1, assistant1, user2, assistant2...
    interleaved = []
    for m in messages:
        interleaved.append({
            "id": m.id,
            "role": "user",
            "content": m.message,
            "sources": m.sources,
            "created_at": m.created_at,
        })
        interleaved.append({
            "id": m.id,
            "role": "assistant",
            "content": m.response,
            "sources": m.sources,
            "created_at": m.created_at,
        })

    return SessionDetail(
        id=session.id,
        title=session.title,
        messages=interleaved,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


@router.delete("/{session_id}")
def delete_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    """软删除会话"""
    session = db.query(ConversationSession).filter(
        ConversationSession.id == session_id
    ).first()
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    session.is_deleted = True
    db.commit()
    return {"ok": True}


@router.patch("/{session_id}")
def update_session(
    session_id: str,
    body: dict,
    db: Session = Depends(get_db),
):
    """更新会话标题"""
    session = db.query(ConversationSession).filter(
        ConversationSession.id == session_id,
        ConversationSession.is_deleted == False,
    ).first()
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    if "title" in body:
        session.title = body["title"]
        db.commit()
    return {"id": session.id, "title": session.title}
