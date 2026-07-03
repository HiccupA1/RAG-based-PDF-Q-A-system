from __future__ import annotations

import logging
from typing import Optional

from app.core.config import Settings
from app.indexing.coordinator import HybridIndexEngine
from app.indexing.models import DenseResult, HybridCandidate, RerankedChunk, SparseResult
from app.search.rrf import reciprocal_rank_fusion, sort_fused_map

LOGGER = logging.getLogger(__name__)


class SearchCoordinator:
    def __init__(self, index: HybridIndexEngine, settings: Settings):
        self.index = index
        self.settings = settings
        self._cross_encoder = None
        self._cross_tokenizer = None

    def _candidate_pool(
        self,
        query: str,
        top_k: int,
        doc_ids: Optional[list[str]],
    ) -> list[HybridCandidate]:
        dense_top_k = min(top_k, self.settings.top_k_dense)
        sparse_top_k = min(top_k, self.settings.top_k_sparse)

        dense_results: list[DenseResult] = self.index.dense_search(query, top_k=dense_top_k, doc_ids=doc_ids)
        sparse_results: list[SparseResult] = self.index.sparse_search(
            query,
            top_k=sparse_top_k,
            doc_ids=doc_ids,
        )

        fused = reciprocal_rank_fusion(
            [(res.chunk_id, res.score) for res in dense_results],
            [(res.chunk_id, res.score) for res in sparse_results],
            k=self.settings.rrf_k,
        )
        ranked = sort_fused_map(dict(fused))

        dense_map = {res.chunk_id: res for res in dense_results}
        sparse_map = {res.chunk_id: res for res in sparse_results}

        candidates: list[HybridCandidate] = []
        for chunk_id, fused_score in ranked:
            dense = dense_map.get(chunk_id)
            sparse = sparse_map.get(chunk_id)
            sample = dense or sparse
            if sample is None:
                continue

            candidates.append(
                HybridCandidate(
                    chunk_id=chunk_id,
                    rrf_score=fused_score,
                    dense_score=dense.score if dense else None,
                    sparse_score=sparse.score if sparse else None,
                    doc_id=sample.doc_id,
                    page_number=sample.page_number,
                    chunk_type=sample.chunk_type,
                    content=sample.content,
                    metadata=sample.metadata,
                )
            )
        return candidates

    def _load_cross_encoder(self):
        if not self.settings.enable_cross_encoder_rerank:
            return None, None

        if self._cross_encoder is not None and self._cross_tokenizer is not None:
            return self._cross_tokenizer, self._cross_encoder

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Cross-encoder dependencies unavailable: %s", exc)
            return None, None

        try:
            model_name = self.settings.cross_encoder_model
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            model.eval()
            self._cross_tokenizer = tokenizer
            self._cross_encoder = model
            return tokenizer, model
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Cross-encoder load failed; fallback to RRF: %s", exc)
            self._cross_encoder = None
            self._cross_tokenizer = None
            return None, None

    @staticmethod
    def _fallback_scores(candidates: list[HybridCandidate], top_k: int) -> list[RerankedChunk]:
        return [
            RerankedChunk(
                chunk_id=chunk.chunk_id,
                rerank_score=chunk.rrf_score,
                source_text=chunk.content,
                doc_id=chunk.doc_id,
                page_number=chunk.page_number,
                chunk_type=chunk.chunk_type,
                source=chunk.metadata,
            )
            for chunk in candidates[:top_k]
        ]

    def search_with_rerank(
        self,
        query: str,
        top_k: int,
        doc_ids: Optional[list[str]] = None,
    ) -> list[RerankedChunk]:
        max_candidates = max(top_k, self.settings.max_candidates)
        candidates = self._candidate_pool(query, top_k=max_candidates, doc_ids=doc_ids)
        if not candidates:
            return []

        tokenizer, model = self._load_cross_encoder()
        if tokenizer is None or model is None:
            return self._fallback_scores(candidates, top_k)

        try:
            import torch

            rerank_text_pairs = [(query, candidate.content) for candidate in candidates]
            with torch.no_grad():
                inputs = tokenizer(
                    rerank_text_pairs,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=512,
                )
                outputs = model(**inputs)
                logits = outputs.logits
                if logits.ndim == 2:
                    scores = logits[:, 0].squeeze(-1)
                else:
                    scores = logits

                scores_values = scores.tolist()
                if isinstance(scores_values, float):
                    scores_values = [scores_values]
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Cross-encoder failed; fallback to RRF: %s", exc)
            return self._fallback_scores(candidates, top_k)

        reranked: list[RerankedChunk] = []
        for candidate, score in zip(candidates, scores_values, strict=False):
            reranked.append(
                RerankedChunk(
                    chunk_id=candidate.chunk_id,
                    rerank_score=float(score),
                    source_text=candidate.content,
                    doc_id=candidate.doc_id,
                    page_number=candidate.page_number,
                    chunk_type=candidate.chunk_type,
                    source=candidate.metadata,
                )
            )

        reranked.sort(key=lambda item: item.rerank_score, reverse=True)
        return reranked[:top_k]

    def format_sources(self, reranked: list[RerankedChunk]) -> list[dict]:
        chunks: list[dict] = []
        for item in reranked:
            full = self.index.get_chunk(item.chunk_id)
            if full is None:
                continue
            chunks.append(
                {
                    "chunk_id": full.chunk_id,
                    "doc_id": full.doc_id,
                    "page_number": full.page_number,
                    "chunk_type": full.chunk_type.value,
                    "sequence": full.sequence,
                    "bbox": full.bbox,
                    "content": item.source_text,
                    "metadata": full.metadata,
                    "source_path": str(full.source_path),
                }
            )
        return chunks
