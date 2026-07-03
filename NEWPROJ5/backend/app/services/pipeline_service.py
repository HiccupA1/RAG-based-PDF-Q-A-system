from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from app.core.config import Settings
from app.ingestion.config import IngestionConfig
from app.ingestion.pipeline import IngestionPipeline
from app.indexing.coordinator import HybridIndexEngine
from app.indexing.models import RerankedChunk
from app.llm.synthesizer import LocalGenerator
from app.search.service import SearchCoordinator


class RagPipelineService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ingestion_pipeline = IngestionPipeline(
            IngestionConfig(
                output_root=settings.processed_root,
                include_images=True,
                extract_tables=True,
                caption_images=True,
                include_ocr_fallback=True,
            )
        )
        self.index = HybridIndexEngine(settings)
        self.search = SearchCoordinator(self.index, settings)
        self.generator = LocalGenerator(settings)

    async def ingest_pdf_path(self, pdf_path: str, doc_id: Optional[str] = None) -> dict:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            self.ingestion_pipeline.ingest,
            Path(pdf_path),
            doc_id,
        )
        self.index.add_ingestion(result)
        return {
            "doc_id": result.doc_id,
            "total_pages": result.total_pages,
            "chunk_count": len(result.chunks),
            "warnings": result.warnings,
            "chunk_stats": result.chunk_count_by_type,
        }

    def get_documents(self) -> list[dict]:
        return self.index.list_documents()

    def get_document_chunks(self, doc_id: str) -> list[dict]:
        chunks = self.index.get_doc_chunks(doc_id)
        return [chunk.model_dump(mode="json") for chunk in chunks]

    def search_chunks(
        self,
        query: str,
        doc_ids: Optional[list[str]] = None,
        top_k: Optional[int] = None,
    ) -> list[RerankedChunk]:
        top = top_k if top_k and top_k > 0 else self.settings.final_top_k
        return self.search.search_with_rerank(query=query, top_k=top, doc_ids=doc_ids)
