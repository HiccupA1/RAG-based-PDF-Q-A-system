"""Ingestion package for phase-1 layout-aware document processing."""

from .captioning import ImageCaptioner
from .config import IngestionConfig
from .layout_processor import LayoutAwarePdfProcessor
from .models import ChunkType, IngestionResult, LayoutChunk, OCRBlock, TableMetadata
from .pipeline import IngestionPipeline

__all__ = [
    "ImageCaptioner",
    "IngestionConfig",
    "LayoutAwarePdfProcessor",
    "IngestionPipeline",
    "ChunkType",
    "IngestionResult",
    "LayoutChunk",
    "OCRBlock",
    "TableMetadata",
]

