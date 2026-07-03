from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


BBox = Tuple[float, float, float, float]


class ChunkType(str, Enum):
    PAGE = "page"
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    OCR = "ocr"


class OCRBlock(BaseModel):
    text: str
    bbox: BBox
    confidence: float = 0.0


class TableMetadata(BaseModel):
    rows: int
    cols: int
    has_header: bool = False
    bbox: Optional[BBox] = None


class LayoutChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_path: Path
    page_number: int = Field(ge=1)
    chunk_type: ChunkType
    content: str
    markdown: Optional[str] = None
    sequence: int
    parent_id: str
    bbox: Optional[BBox] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def get_preview(self, max_length: int = 120) -> str:
        stripped = (self.content or "").strip()
        return stripped if len(stripped) <= max_length else f"{stripped[: max_length - 1].rstrip()}…"


class IngestionResult(BaseModel):
    doc_id: str
    source_pdf: Path
    total_pages: int
    artifacts_dir: Path
    chunks: List[LayoutChunk]
    page_index: Dict[str, List[str]]
    chunk_count_by_type: Dict[str, int]
    stats: Dict[str, int]
    warnings: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def chunk_count(self) -> int:
        return len(self.chunks)

