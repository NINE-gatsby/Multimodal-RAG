from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str
    vector_backend: str


class UploadResponse(BaseModel):
    status: str
    document_id: str
    filename: str
    chunks: int
    duplicate: bool = False


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    source: str
    page: Optional[int] = None
    chunk_id: str
    document_id: Optional[str] = None
    score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str
    sources: List[Source]


class DocumentRecord(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunks: int
    created_at: str
    path: str


class EvaluateResponse(BaseModel):
    status: str
    engine: str
    metrics: Dict[str, float] = Field(default_factory=dict)
    details: List[Dict[str, Any]] = Field(default_factory=list)
    message: str = ""
    debug_stage: Optional[str] = None
    debug_error: Optional[str] = None
    ragas_version: Optional[str] = None
