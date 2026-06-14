from sqlalchemy import Column, Integer, String, Text, DateTime, Float, Boolean
from sqlalchemy.sql import func
from backend.database import Base


class MemoryItem(Base):
    """长期记忆条目"""
    __tablename__ = "memory_items"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(100), index=True, nullable=False)
    session_id = Column(String(36), nullable=True)
    query = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    summary = Column(Text, nullable=True)       # LLM 提取的关键事实
    importance = Column(Float, default=0.5)
    chroma_id = Column(String(100), nullable=True)  # ChromaDB 中的文档 ID
    extracted = Column(Boolean, default=False)      # 是否已被后台任务提取
    created_at = Column(DateTime(timezone=True), server_default=func.now())
