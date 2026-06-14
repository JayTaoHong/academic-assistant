from sqlalchemy import Column, Integer, String, Text, DateTime
from sqlalchemy.sql import func
from backend.database import Base

class Literature(Base):
    """文献模型"""
    
    __tablename__ = "literatures"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(500), index=True)
    authors = Column(String(500))
    abstract = Column(Text)
    year = Column(String(20), index=True)
    venue = Column(String(100), index=True)
    tags = Column(String(500), default="")      # 逗号分隔标签
    category = Column(String(100), index=True)
    notes = Column(Text)
    parse_status = Column(String(30), default="completed", index=True)
    parse_error = Column(Text)
    chunk_count = Column(Integer, default=0)
    parse_task_id = Column(String(100), index=True)
    duplicate_of_id = Column(Integer, index=True)
    file_path = Column(String(500))
    file_name = Column(String(200))
    file_hash = Column(String(64), unique=True, index=True)  # SHA256，防止重复入库
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
