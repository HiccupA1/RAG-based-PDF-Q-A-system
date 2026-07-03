from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable, List, Optional

from rank_bm25 import BM25Okapi

from app.ingestion.models import LayoutChunk
from app.indexing.models import SparseResult

LOGGER = logging.getLogger(__name__)


class BM25Index:
    def __init__(self, persist_path: Path):
        self.persist_path = Path(persist_path)
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._vector: Optional[BM25Okapi] = None
        self._chunk_ids: list[str] = []
        self._payloads: dict[str, LayoutChunk] = {}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [tok for tok in re.findall(r"[A-Za-z0-9_]+", (text or "").lower()) if tok]

    def _rebuild(self) -> None:
        ordered = [self._payloads.get(chunk_id) for chunk_id in self._chunk_ids]
        rows = [chunk for chunk in ordered if chunk is not None]
        if not rows:
            self._vector = None
            self._chunk_ids = []
            self._persist()
            return

        self._vector = BM25Okapi([self._tokenize(chunk.markdown or chunk.content) for chunk in rows])
        self._chunk_ids = [chunk.chunk_id for chunk in rows]
        self._persist()

    def build(self, chunks: Iterable[LayoutChunk]) -> None:
        rows = list(chunks)
        if not rows:
            self._vector = None
            self._chunk_ids = []
            self._payloads = {}
            self._persist()
            return

        self._payloads = {chunk.chunk_id: chunk for chunk in rows}
        self._chunk_ids = [chunk.chunk_id for chunk in rows]
        self._vector = BM25Okapi([self._tokenize(chunk.markdown or chunk.content) for chunk in rows])
        self._persist()

    def upsert(self, chunks: Iterable[LayoutChunk]) -> None:
        rows = list(chunks)
        if not rows:
            return

        for chunk in rows:
            if chunk.chunk_id not in self._chunk_ids:
                self._chunk_ids.append(chunk.chunk_id)
            self._payloads[chunk.chunk_id] = chunk

        self._rebuild()

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Optional[list[str]] = None,
    ) -> list[SparseResult]:
        if top_k <= 0 or not self._vector:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = self._vector.get_scores(query_tokens)
        candidates = sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True,
        )

        results: list[SparseResult] = []
        for idx, score in candidates:
            if idx >= len(self._chunk_ids):
                continue
            chunk_id = self._chunk_ids[idx]
            chunk = self._payloads.get(chunk_id)
            if chunk is None:
                continue
            if doc_ids and chunk.doc_id not in doc_ids:
                continue

            results.append(
                SparseResult(
                    chunk_id=chunk_id,
                    score=float(score),
                    doc_id=chunk.doc_id,
                    page_number=chunk.page_number,
                    chunk_type=chunk.chunk_type.value,
                    content=chunk.markdown or chunk.content,
                    metadata=chunk.model_dump(mode="json"),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def _persist(self) -> None:
        payload = {
            "chunk_ids": self._chunk_ids,
            "payloads": {
                chunk_id: chunk.model_dump(mode="json")
                for chunk_id, chunk in self._payloads.items()
            },
        }
        try:
            import pickle

            with open(self.persist_path, "wb") as f:
                pickle.dump(payload, f)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Unable to persist BM25 index: %s", exc)

    def load(self) -> None:
        if not self.persist_path.exists():
            return
        try:
            import pickle

            with open(self.persist_path, "rb") as f:
                payload = pickle.load(f)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Unable to read BM25 index: %s", exc)
            return

        raw_chunks = payload.get("payloads", {})
        chunk_ids = payload.get("chunk_ids", [])

        self._payloads = {}
        self._chunk_ids = []
        for chunk_id in chunk_ids:
            raw = raw_chunks.get(chunk_id)
            if not isinstance(raw, dict):
                continue
            try:
                chunk = LayoutChunk.model_validate(raw)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Skipping invalid chunk %s: %s", chunk_id, exc)
                continue
            self._payloads[chunk_id] = chunk
            self._chunk_ids.append(chunk_id)

        self._rebuild()
