"""Pure retrieval evaluation metrics, bootstrap 95% CIs, and BM25 rank agreement."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from evidence_desk.eval.models import EvalExample, GoldSpan, all_gold_spans, hit_gold_spans
from evidence_desk.retrieval.chunking import ChunkRecord


@dataclass(frozen=True)
class AnswerableQueryMetrics:
    """Per-question retrieval metrics for one single_doc or multi_doc example."""

    question_id: str
    question_type: str
    span_hit_at_1: float
    span_hit_at_3: float
    span_hit_at_5: float
    span_hit_at_10: float
    doc_hit_at_1: float
    doc_hit_at_3: float
    doc_hit_at_5: float
    doc_hit_at_10: float
    span_mrr: float
    doc_mrr: float
    ndcg_at_10: float
    first_span_hit_rank: int | None
    first_doc_hit_rank: int | None
    multi_doc_any_hit_at_10: float | None = None
    multi_doc_all_docs_at_10: float | None = None
    multi_doc_doc_recall_at_10: float | None = None


def span_overlaps_chunk(chunk_pmcid: str, chunk_start: int, chunk_end: int, span: GoldSpan) -> bool:
    """Return True if a chunk's half-open character span strictly overlaps ``span``."""
    return chunk_pmcid == span.pmcid and max(chunk_start, span.start) < min(chunk_end, span.end)


def span_relevance_grade(span: GoldSpan) -> float:
    """Return graded gain for nDCG@10 (yes=1.0, partial=0.5 if pool label, else 1.0)."""
    return 0.5 if span.pool_label == "partial" else 1.0


def evaluate_answerable_query(
    example: EvalExample,
    retrieved_chunks: Sequence[ChunkRecord],
    *,
    k_eval: int = 10,
) -> AnswerableQueryMetrics:
    """Compute span/doc hit@k, MRR, nDCG@10, and multi_doc recall@10 for one query."""
    if example.type not in {"single_doc", "multi_doc"}:
        raise ValueError(
            f"Retrieval metrics apply only to single_doc/multi_doc, got {example.type!r}"
        )

    all_spans = all_gold_spans(example)
    hit_spans = hit_gold_spans(example)
    relevant_pmcids = {sp.pmcid for sp in hit_spans}
    top_chunks = list(retrieved_chunks[:k_eval])

    # Determine ideal grade per distinct relevant document (yes=1.0 over partial=0.5)
    doc_ideal_grades: dict[str, float] = {}
    for sp in all_spans:
        grade = span_relevance_grade(sp)
        prev = doc_ideal_grades.get(sp.pmcid, 0.0)
        if grade > prev:
            doc_ideal_grades[sp.pmcid] = grade

    first_span_rank: int | None = None
    first_doc_rank: int | None = None
    dcg = 0.0
    credited_docs_ndcg: set[str] = set()
    matched_pmcids_top10: set[str] = set()

    for rank, chunk in enumerate(top_chunks, start=1):
        # Hit@k, MRR, and doc-hit use original gold_spans + pooled "yes" spans ONLY.
        hit_overlapping = [
            sp for sp in hit_spans if span_overlaps_chunk(chunk.pmcid, chunk.start, chunk.end, sp)
        ]
        if hit_overlapping and first_span_rank is None:
            first_span_rank = rank
        if chunk.pmcid in relevant_pmcids:
            matched_pmcids_top10.add(chunk.pmcid)
            if first_doc_rank is None:
                first_doc_rank = rank

        # Graded nDCG@10 includes pooled "partial" spans at gain=0.5.
        ndcg_overlapping = [
            sp for sp in all_spans if span_overlaps_chunk(chunk.pmcid, chunk.start, chunk.end, sp)
        ]
        if ndcg_overlapping and chunk.pmcid not in credited_docs_ndcg:
            gain = max(span_relevance_grade(sp) for sp in ndcg_overlapping)
            dcg += gain / math.log2(rank + 1)
            credited_docs_ndcg.add(chunk.pmcid)

    ideal_grades = sorted(doc_ideal_grades.values(), reverse=True)[:k_eval]
    idcg = sum(g / math.log2(idx + 1) for idx, g in enumerate(ideal_grades, start=1))
    ndcg_at_10 = (dcg / idcg) if idcg > 0.0 else 0.0

    def _hit_at(k: int, rank: int | None) -> float:
        return 1.0 if (rank is not None and rank <= k) else 0.0

    multi_any: float | None = None
    multi_all: float | None = None
    multi_recall: float | None = None
    if example.type == "multi_doc" and relevant_pmcids:
        n_hit = len(matched_pmcids_top10 & relevant_pmcids)
        multi_any = 1.0 if n_hit >= 1 else 0.0
        multi_all = 1.0 if n_hit == len(relevant_pmcids) else 0.0
        multi_recall = float(n_hit / len(relevant_pmcids))

    return AnswerableQueryMetrics(
        question_id=example.id,
        question_type=example.type,
        span_hit_at_1=_hit_at(1, first_span_rank),
        span_hit_at_3=_hit_at(3, first_span_rank),
        span_hit_at_5=_hit_at(5, first_span_rank),
        span_hit_at_10=_hit_at(10, first_span_rank),
        doc_hit_at_1=_hit_at(1, first_doc_rank),
        doc_hit_at_3=_hit_at(3, first_doc_rank),
        doc_hit_at_5=_hit_at(5, first_doc_rank),
        doc_hit_at_10=_hit_at(10, first_doc_rank),
        span_mrr=(1.0 / first_span_rank) if first_span_rank is not None else 0.0,
        doc_mrr=(1.0 / first_doc_rank) if first_doc_rank is not None else 0.0,
        ndcg_at_10=round(ndcg_at_10, 6),
        first_span_hit_rank=first_span_rank,
        first_doc_hit_rank=first_doc_rank,
        multi_doc_any_hit_at_10=multi_any,
        multi_doc_all_docs_at_10=multi_all,
        multi_doc_doc_recall_at_10=multi_recall,
    )


def bootstrap_confidence_interval(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` percentile bootstrap CI for ``values``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    sample_means = arr[indices].mean(axis=1)
    lo = float(np.percentile(sample_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(sample_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_val, lo, hi


def paired_bootstrap_difference(
    candidate_values: Sequence[float],
    baseline_values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return paired bootstrap ``(diff_mean, ci_low, ci_high)`` for candidate - baseline."""
    cand = np.asarray(candidate_values, dtype=np.float64)
    base = np.asarray(baseline_values, dtype=np.float64)
    if cand.shape != base.shape:
        raise ValueError(f"Paired arrays must match in length, got {cand.shape} vs {base.shape}")
    if cand.size == 0:
        return 0.0, 0.0, 0.0
    return bootstrap_confidence_interval(
        cand - base,
        n_resamples=n_resamples,
        seed=seed,
        alpha=alpha,
    )


def summarize_latencies(
    per_query_timings: Sequence[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Compute p50 and p95 latencies (ms) for each stage across uncached warm queries."""
    stages = ("embed", "dense", "bm25", "fusion", "rerank", "total", "cpu")
    summary: dict[str, dict[str, float]] = {}
    for stage in stages:
        key = f"{stage}_ms"
        vals = [float(t.get(key, 0.0)) for t in per_query_timings]
        if not vals:
            summary[stage] = {"p50_ms": 0.0, "p95_ms": 0.0}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            summary[stage] = {
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
            }
    return summary


def compute_rank_agreement(
    rankings_a: Sequence[Sequence[str]],
    rankings_b: Sequence[Sequence[str]],
    *,
    top_k: int = 10,
) -> dict[str, float]:
    """Compare two ranked ID lists per query via overlap@k, Jaccard@k, top-1 match, and Spearman."""
    if len(rankings_a) != len(rankings_b):
        raise ValueError("Rankings lists must have equal query count")
    if not rankings_a:
        return {
            "mean_overlap_at_k": 0.0,
            "mean_jaccard_at_k": 0.0,
            "top1_exact_match": 0.0,
            "mean_spearman_shared": 0.0,
        }

    overlaps: list[float] = []
    jaccards: list[float] = []
    top1_matches: list[float] = []
    spearmans: list[float] = []

    for list_a, list_b in zip(rankings_a, rankings_b, strict=True):
        a = list(list_a[:top_k])
        b = list(list_b[:top_k])
        set_a = set(a)
        set_b = set(b)
        inter = set_a & set_b
        union = set_a | set_b
        denom = min(top_k, max(len(a), len(b), 1))
        overlaps.append(len(inter) / denom)
        jaccards.append(len(inter) / len(union) if union else 1.0)
        top1_matches.append(
            1.0 if (a and b and a[0] == b[0]) else (1.0 if not a and not b else 0.0)
        )

        if len(inter) >= 2:
            rank_a = {item: idx for idx, item in enumerate(a, start=1)}
            rank_b = {item: idx for idx, item in enumerate(b, start=1)}
            shared = sorted(inter)
            d_sq = sum((rank_a[item] - rank_b[item]) ** 2 for item in shared)
            n = len(shared)
            rho = 1.0 - (6.0 * d_sq) / (n * (n * n - 1))
            spearmans.append(float(rho))
        elif len(inter) == 1 and a and b and a[0] == b[0]:
            spearmans.append(1.0)

    return {
        "mean_overlap_at_k": round(float(np.mean(overlaps)), 4),
        "mean_jaccard_at_k": round(float(np.mean(jaccards)), 4),
        "top1_exact_match": round(float(np.mean(top1_matches)), 4),
        "mean_spearman_shared": round(float(np.mean(spearmans)) if spearmans else 0.0, 4),
    }
