from __future__ import annotations

from pathlib import Path
from typing import Optional

from .captioning import ImageCaptioner
from .config import IngestionConfig
from .layout_processor import LayoutAwarePdfProcessor


class IngestionPipeline:
    """
    Wrapper around the phase-1 processor with explicit dependencies and
    one call point for API and CLI consumers.
    """

    def __init__(self, config: Optional[IngestionConfig] = None) -> None:
        self.config = config or IngestionConfig()
        self.processor = LayoutAwarePdfProcessor(
            config=self.config,
            captioner=ImageCaptioner.from_config(self.config) if self.config.caption_images else None,
        )

    def ingest(self, pdf_path: Path | str, doc_id: Optional[str] = None):
        return self.processor.process_pdf(pdf_path, doc_id=doc_id)

