"""Reciprocal Rank Fusion (RRF) for hybrid dense + lexical retrieval."""

from collections import defaultdict
from collections.abc import Sequence


def rrf_fuse(
    ranked_lists: Sequence[Sequence[tuple[int, float]]],
    k: int = 60,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked (doc_index, score) lists using Reciprocal Rank Fusion.

    Each occurrence at 1-based rank ``r`` contributes ``1.0 / (k + r)``.
    """
    if top_k <= 0:
        return []
    if k < 0:
        raise ValueError("RRF constant k must be non-negative")

    fused_scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (doc_idx, _) in enumerate(ranked, start=1):
            fused_scores[doc_idx] += 1.0 / (k + rank)

    sorted_hits = sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [(doc_idx, float(score)) for doc_idx, score in sorted_hits[:top_k]]
