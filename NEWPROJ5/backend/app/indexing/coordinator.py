from __future__ import annotations

import json
import logging
from pathlib import Path

from app.core.config import Settings
from app.ingestion.models import IngestionResult, LayoutChunk
from app.indexing.dense import DenseVectorStore
from app.indexing.sparse import BM25Index

LOGGER = logging.getLogger(__name__)


class ChunkRegistry:
    def __init__(self, registry_path: Path):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._chunks: dict[str, LayoutChunk] = {}
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            rows = data.get("chunks", [])
            self._chunks = {
                item["chunk_id"]: LayoutChunk.model_validate(item)
                for item in rows
                if isinstance(item, dict) and "chunk_id" in item
            }
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Cannot load chunk registry: %s", exc)

    def _save(self) -> None:
        payload = {"chunks": [chunk.model_dump(mode="json") for chunk in self._chunks.values()]}
        self.registry_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert_chunks(self, chunks: list[LayoutChunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        self._save()

    def get_chunk(self, chunk_id: str) -> LayoutChunk | None:
        return self._chunks.get(chunk_id)

    def all_chunks(self) -> list[LayoutChunk]:
        return list(self._chunks.values())

    def by_doc(self, doc_id: str) -> list[LayoutChunk]:
        return [chunk for chunk in self._chunks.values() if chunk.doc_id == doc_id]

    def docs(self) -> list[str]:
        return sorted({chunk.doc_id for chunk in self._chunks.values()})


class DocumentRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._docs: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            self._docs = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(self._docs, dict):
                self._docs = {}
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Unable to load document registry: %s", exc)
            self._docs = {}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self._docs, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert(self, result: IngestionResult) -> None:
        self._docs[result.doc_id] = {
            "doc_id": result.doc_id,
            "source_pdf": str(result.source_pdf),
            "artifacts_dir": str(result.artifacts_dir),
            "total_pages": result.total_pages,
            "chunk_count": len(result.chunks),
            "chunk_types": result.chunk_count_by_type,
            "warnings": result.warnings,
        }
        self._save()

    def list(self) -> list[dict]:
        return sorted(self._docs.values(), key=lambda x: x.get("doc_id", ""))


class HybridIndexEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.dense = DenseVectorStore(settings.chroma_root, embed_model=settings.dense_embed_model)
        self.sparse = BM25Index(settings.sparse_index_path)
        self.chunk_registry = ChunkRegistry(settings.chunk_registry_path)
        self.doc_registry = DocumentRegistry(settings.doc_registry_path)
        self.sparse.load()

    def add_ingestion(self, result: IngestionResult) -> IngestionResult:
        self.dense.upsert(result.chunks)
        self.chunk_registry.upsert_chunks(result.chunks)

        existing_chunks = self.chunk_registry.all_chunks()
        self.sparse.build(existing_chunks)
        self.doc_registry.upsert(result)
        return result

    def dense_search(self, query: str, top_k: int, doc_ids: Optional[list[str]] = None):
        return self.dense.search(query=query, top_k=top_k, doc_ids=doc_ids)

    def sparse_search(self, query: str, top_k: int, doc_ids: Optional[list[str]] = None):
        return self.sparse.search(query=query, top_k=top_k, doc_ids=doc_ids)

    def list_documents(self) -> list[dict]:
        return self.doc_registry.list()

    def get_chunk(self, chunk_id: str) -> LayoutChunk | None:
        return self.chunk_registry.get_chunk(chunk_id)

    def get_doc_chunks(self, doc_id: str) -> list[LayoutChunk]:
        return sorted(
            self.chunk_registry.by_doc(doc_id),
            key=lambda chunk: (chunk.page_number, chunk.sequence),
        )

    def list_doc_ids(self) -> list[str]:
        return self.chunk_registry.docs()

    def documents_map(self) -> dict[str, list[LayoutChunk]]:
        result: dict[str, list[LayoutChunk]] = {}
        for chunk in self.chunk_registry.all_chunks():
            result.setdefault(chunk.doc_id, []).append(chunk)
        return result
