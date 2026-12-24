"""Data models for eval candidate generation, human review, and finalized splits."""

from typing import Literal

from pydantic import BaseModel, Field

from evidence_desk.ingestion.models import LicenseInfo

QuestionType = Literal["single_doc", "multi_doc", "unanswerable_adjacent", "advice_seeking"]
UnanswerableSubtype = Literal["", "unanswerable_ood", "unanswerable_hard"]

PROTOCOL_MINIMUMS: dict[QuestionType, int] = {
    "single_doc": 50,
    "multi_doc": 10,
    "unanswerable_adjacent": 14,
    "advice_seeking": 10,
}

UNANSWERABLE_SUBTYPE_MINIMUMS: dict[str, int] = {
    "unanswerable_hard": 10,
    "unanswerable_ood": 4,
}

CANDIDATE_TARGETS: dict[QuestionType, int] = {
    "single_doc": 70,
    "multi_doc": 16,
    "unanswerable_adjacent": 18,
    "advice_seeking": 14,
}

STEP3C_TARGET_SINGLE_DOC = 75
STEP3C_TARGET_MULTI_DOC = 18
STEP3C_TARGET_UNANSWERABLE_HARD = 24
STEP3C_TARGET_UNANSWERABLE_OOD = 18
STEP3C_TARGET_ADVICE_SEEKING = 14


class GoldSpan(BaseModel):
    """Verified verbatim evidence span in canonical_text with full source attribution."""

    pmcid: str
    start: int
    end: int
    quote: str
    author_citation: str
    title: str
    journal: str | None = None
    year: int | None = None
    doi: str | None = None
    license: LicenseInfo
    article_url: str
    source: Literal["original", "pooled"] = "original"
    pool_label: Literal["", "yes", "partial"] = ""


class JudgeVoteRecord(BaseModel):
    """Independent verifier vote for unanswerable_hard checks."""

    provider: str
    model: str
    answered: bool
    quote: str = ""
    reason: str = ""
    quote_verified: bool = False


class CandidateRecord(BaseModel):
    """Generated evaluation candidate persisted to eval/candidates.jsonl."""

    id: str
    type: QuestionType
    subtype: str = ""
    batch_tag: str = "step3"
    question: str
    reference_answer: str = ""
    evidence_quotes: list[str] = Field(default_factory=list)
    gold_spans: list[GoldSpan] = Field(default_factory=list)
    extra_gold_spans: list[GoldSpan] = Field(default_factory=list)
    source_pmcids: list[str] = Field(default_factory=list)
    source_titles: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)
    corpus_sha256: str
    specificity: int | None = None
    self_contained_score: int | None = None
    answerable_from_passage_alone: bool | None = None
    judge_note: str = ""
    judge_votes: list[JudgeVoteRecord] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    needs_manual_review: bool = False
    generator_provider: str
    generator_model: str
    judge_provider: str | None = None
    judge_model: str | None = None
    failover_used: bool = False


class EvalExample(BaseModel):
    """Finalized and human-reviewed evaluation item persisted to dev.jsonl / test.jsonl."""

    id: str
    split: Literal["dev", "test"]
    type: QuestionType
    subtype: str = ""
    question: str
    reference_answer: str = ""
    gold_spans: list[GoldSpan] = Field(default_factory=list)
    extra_gold_spans: list[GoldSpan] = Field(default_factory=list)
    n_relevant_docs: int = 0
    self_contained_score: int | None = None
    flags: list[str] = Field(default_factory=list)
    corpus_sha256: str
    judge_note: str = ""
    reviewer_notes: str = ""
    generator_provider: str
    generator_model: str
    judge_provider: str | None = None
    judge_model: str | None = None
    failover_used: bool = False


def all_gold_spans(example: EvalExample) -> list[GoldSpan]:
    """Return original gold_spans plus all pooled extra_gold_spans (for graded nDCG)."""
    return [*example.gold_spans, *example.extra_gold_spans]


def hit_gold_spans(example: EvalExample) -> list[GoldSpan]:
    """Return original gold_spans plus pooled extra_gold_spans labelled 'yes' ONLY."""
    return [
        *example.gold_spans,
        *(sp for sp in example.extra_gold_spans if sp.pool_label == "yes"),
    ]


def is_chunk_span_hit(pmcid: str, chunk_start: int, chunk_end: int, example: EvalExample) -> bool:
    """Return True if [chunk_start, chunk_end] overlaps any original or pooled 'yes' gold span."""
    for span in hit_gold_spans(example):
        if span.pmcid == pmcid and max(chunk_start, span.start) < min(chunk_end, span.end):
            return True
    return False
