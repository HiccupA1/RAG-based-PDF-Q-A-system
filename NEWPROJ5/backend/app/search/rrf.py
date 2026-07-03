from __future__ import annotations

from collections import defaultdict
from typing import DefaultDict, Iterable, List, Tuple


def reciprocal_rank_fusion(
    dense_ranked: list[tuple[str, float]],
    sparse_ranked: list[tuple[str, float]],
    k: float = 60.0,
) -> DefaultDict[str, float]:
    """
    Blend ranking lists with RRF.
    Input: list of (chunk_id, score)
    Output: chunk_id -> fused_score map.
    """
    fused_scores: DefaultDict[str, float] = defaultdict(float)

    for rank, (chunk_id, _) in enumerate(dense_ranked, start=1):
        fused_scores[chunk_id] += 1.0 / (k + rank)

    for rank, (chunk_id, _) in enumerate(sparse_ranked, start=1):
        fused_scores[chunk_id] += 1.0 / (k + rank)
    return fused_scores


def sort_fused_map(fused: dict[str, float]) -> List[Tuple[str, float]]:
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)

