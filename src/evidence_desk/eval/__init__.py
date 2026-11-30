"""Evaluation dataset sampling, candidate generation, review export, and split finalization."""

from evidence_desk.eval.generate import GenerationSummary, generate_eval_candidates
from evidence_desk.eval.models import (
    CANDIDATE_TARGETS,
    PROTOCOL_MINIMUMS,
    CandidateRecord,
    EvalExample,
    GoldSpan,
    QuestionType,
)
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
    "CandidateRecord",
    "EvalExample",
    "GenerationSummary",
    "GoldSpan",
    "QuestionType",
    "SampledPassage",
    "export_review_csv",
    "finalize_eval_set",
    "generate_eval_candidates",
    "load_candidates",
    "sample_stratified_passages",
    "select_multi_doc_pairs",
    "verify_quote_in_canonical",
]
