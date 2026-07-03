from __future__ import annotations

import logging
from typing import Iterable, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.ingestion.models import LayoutChunk
from app.indexing.models import DenseResult

LOGGER = logging.getLogger(__name__)


class DenseVectorStore:
    def __init__(
        self,
        persist_dir,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        normalize_embeddings: bool = True,
    ):
        self.persist_dir = str(persist_dir)
        self.embed_model = embed_model
        self.normalize_embeddings = normalize_embeddings
        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(name="rag_chunks")
        self._model = SentenceTransformer(self.embed_model)

    def _serialize_chunk_metadata(self, chunk: LayoutChunk) -> dict:
        base = {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "page_number": chunk.page_number,
            "chunk_type": chunk.chunk_type.value,
            "sequence": chunk.sequence,
            "source_path": str(chunk.source_path),
            "parent_id": chunk.parent_id,
            "has_markdown": int(chunk.markdown is not None),
        }
        if chunk.bbox:
            base["bbox_x0"] = float(chunk.bbox[0])
            base["bbox_y0"] = float(chunk.bbox[1])
            base["bbox_x1"] = float(chunk.bbox[2])
            base["bbox_y1"] = float(chunk.bbox[3])
        for key, value in chunk.metadata.items():
            base[f"meta_{key}"] = str(value)
        return base

    def upsert(self, chunks: Iterable[LayoutChunk]) -> None:
        chunks = list(chunks)
        if not chunks:
            return

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []
        embeddings: list[list[float]] = []

        for chunk in chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.markdown or chunk.content)
            metadatas.append(self._serialize_chunk_metadata(chunk))
            embeddings.append(self._model_encode(chunk.markdown or chunk.content))

        self._collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def _model_encode(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=self.normalize_embeddings)
        return [float(x) for x in vector]

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Optional[list[str]] = None,
    ) -> List[DenseResult]:
        if top_k <= 0:
            return []

        where = None
        if doc_ids:
            if len(doc_ids) == 1:
                where = {"doc_id": {"$eq": doc_ids[0]}}
            else:
                where = {"doc_id": {"$in": doc_ids}}

        embedding = self._model_encode(query)
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "ids", "distances"],
        )

        ids = result.get("ids", [[]])[0] or []
        docs = result.get("documents", [[]])[0] or []
        metas = result.get("metadatas", [[]])[0] or []
        dists = result.get("distances", [[]])[0] or []

        outputs: list[DenseResult] = []
        for idx, doc, meta, distance in zip(ids, docs, metas, dists, strict=False):
            if not meta:
                continue
            # Chroma distance can vary by space; convert to inverse relevance-like score.
            score = max(0.0, 1.0 - float(distance))
            outputs.append(
                DenseResult(
                    chunk_id=str(idx),
                    score=score,
                    doc_id=meta.get("doc_id", ""),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_type=meta.get("chunk_type", ""),
                    content=doc or "",
                    metadata=meta,
                )
            )
        return outputs

    @property
    def collection_size(self) -> int:
        count = 0
        try:
            count = self._collection.count()
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Unable to read collection size: %s", exc)
        return int(count)

