from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    doc_id: str
    total_pages: int
    chunk_count: int
    chunk_stats: dict[str, int]
    warnings: list[str] = Field(default_factory=list)


class SearchQuery(BaseModel):
    query: str
    doc_ids: Optional[list[str]] = None
    top_k: int = Field(default=5, ge=1, le=20)


class SourceBlock(BaseModel):
    chunk_id: str
    doc_id: str
    page_number: int
    chunk_type: str
    sequence: int
    bbox: Any
    content: str
    metadata: dict[str, Any]
    source_path: str


class SearchResponse(BaseModel):
    query: str
    results: list[SourceBlock]


class ChatToken(BaseModel):
    type: str
    text: str
