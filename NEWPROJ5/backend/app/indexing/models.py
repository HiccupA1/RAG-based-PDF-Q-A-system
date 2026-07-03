from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class DenseResult:
    chunk_id: str
    score: float
    doc_id: str
    page_number: int
    chunk_type: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SparseResult:
    chunk_id: str
    score: float
    doc_id: str
    page_number: int
    chunk_type: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class HybridCandidate:
    chunk_id: str
    rrf_score: float
    dense_score: Optional[float]
    sparse_score: Optional[float]
    doc_id: str
    page_number: int
    chunk_type: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RerankedChunk:
    chunk_id: str
    rerank_score: float
    source_text: str
    doc_id: str
    page_number: int
    chunk_type: str
    source: dict[str, Any]

