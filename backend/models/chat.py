from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Boolean
from sqlalchemy.sql import func
from backend.database import Base


class ConversationSession(Base):
    """对话会话模型"""
    __tablename__ = "chat_sessions"

    id = Column(String(36), primary_key=True)  # UUID4
    user_id = Column(String(100), index=True, nullable=False)
    literature_id = Column(Integer, nullable=True)
    title = Column(String(200), default="新对话")
    is_deleted = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ChatMessage(Base):
    """聊天消息模型"""
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(36), ForeignKey("chat_sessions.id"), index=True, nullable=True)
    user_id = Column(String(100), index=True, nullable=False)
    literature_id = Column(Integer, nullable=True)
    message = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    sources = Column(Text, nullable=True)   # JSON 格式存储引用来源
    citations = Column(Text, nullable=True)  # JSON: {"1": {...}, "2": {...}}
    created_at = Column(DateTime(timezone=True), server_default=func.now())
