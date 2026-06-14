from pydantic import BaseModel
from datetime import datetime
from typing import Optional


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    literature_id: Optional[int] = None
    user_id: str = "default_user"


class ChatResponse(BaseModel):
    response: str
    sources: list[dict] = []
    referenced_papers: list[dict] = []
    session_id: str = ""
    message_id: Optional[int] = None


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class SessionCreate(BaseModel):
    user_id: str = "default_user"
    literature_id: Optional[int] = None
    title: Optional[str] = None


class SessionResponse(BaseModel):
    id: str
    title: str
    message_count: int = 0
    created_at: datetime
    updated_at: Optional[datetime] = None


class SessionDetail(BaseModel):
    id: str
    title: str
    messages: list[dict] = []
    created_at: datetime
    updated_at: Optional[datetime] = None
