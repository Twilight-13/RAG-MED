"""Evaluation dataset sampling, candidate generation, review export, and split finalization."""

from evidence_desk.eval.generate import (
    GenerationSummary,
    UpgradeSummary,
    generate_eval_candidates,
    has_banned_deictic_phrase,
    upgrade_eval_candidates,
)
from evidence_desk.eval.models import (
    CANDIDATE_TARGETS,
    PROTOCOL_MINIMUMS,
    UNANSWERABLE_SUBTYPE_MINIMUMS,
    CandidateRecord,
    EvalExample,
    GoldSpan,
    JudgeVoteRecord,
    QuestionType,
    UnanswerableSubtype,
    all_gold_spans,
    is_chunk_span_hit,
)
from evidence_desk.eval.pooling import PoolSummary, pool_eval_evidence
from evidence_desk.eval.review import export_review_csv, finalize_eval_set, load_candidates
from evidence_desk.eval.sampling import (
    SampledPassage,
    sample_stratified_passages,
    select_multi_doc_pairs,
    verify_quote_in_canonical,
)

__all__ = [
    "CANDIDATE_TARGETS",
    "PROTOCOL_MINIMUMS",
    "UNANSWERABLE_SUBTYPE_MINIMUMS",
    "CandidateRecord",
    "EvalExample",
    "GenerationSummary",
    "GoldSpan",
    "JudgeVoteRecord",
    "PoolSummary",
    "QuestionType",
    "SampledPassage",
    "UnanswerableSubtype",
    "UpgradeSummary",
    "all_gold_spans",
    "export_review_csv",
    "finalize_eval_set",
    "generate_eval_candidates",
    "has_banned_deictic_phrase",
    "is_chunk_span_hit",
    "load_candidates",
    "pool_eval_evidence",
    "sample_stratified_passages",
    "select_multi_doc_pairs",
    "upgrade_eval_candidates",
    "verify_quote_in_canonical",
]
