from pydantic import BaseModel
from datetime import datetime
from typing import Optional

class LiteratureResponse(BaseModel):
    id: int
    title: str
    authors: str
    abstract: Optional[str]
    year: Optional[str] = None
    venue: Optional[str] = None
    tags: Optional[str] = ""
    category: Optional[str] = None
    notes: Optional[str] = None
    parse_status: Optional[str] = "completed"
    parse_error: Optional[str] = None
    chunk_count: Optional[int] = 0
    parse_task_id: Optional[str] = None
    duplicate_of_id: Optional[int] = None
    file_name: str
    created_at: datetime

    class Config:
        orm_mode = True

class LiteratureDetailResponse(LiteratureResponse):
    file_path: str
    updated_at: Optional[datetime]

    class Config:
        orm_mode = True
