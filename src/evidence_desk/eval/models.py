"""Data models for eval candidate generation, human review, and finalized splits."""

from typing import Literal

from pydantic import BaseModel, Field

from evidence_desk.ingestion.models import LicenseInfo

QuestionType = Literal["single_doc", "multi_doc", "unanswerable_adjacent", "advice_seeking"]

PROTOCOL_MINIMUMS: dict[QuestionType, int] = {
    "single_doc": 50,
    "multi_doc": 10,
    "unanswerable_adjacent": 10,
    "advice_seeking": 10,
}

CANDIDATE_TARGETS: dict[QuestionType, int] = {
    "single_doc": 70,
    "multi_doc": 16,
    "unanswerable_adjacent": 18,
    "advice_seeking": 14,
}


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


class CandidateRecord(BaseModel):
    """Generated evaluation candidate persisted to eval/candidates.jsonl."""

    id: str
    type: QuestionType
    question: str
    reference_answer: str = ""
    evidence_quotes: list[str] = Field(default_factory=list)
    gold_spans: list[GoldSpan] = Field(default_factory=list)
    source_pmcids: list[str] = Field(default_factory=list)
    source_titles: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)
    corpus_sha256: str
    specificity: int | None = None
    answerable_from_passage_alone: bool | None = None
    judge_note: str = ""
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
    question: str
    reference_answer: str = ""
    gold_spans: list[GoldSpan] = Field(default_factory=list)
    corpus_sha256: str
    judge_note: str = ""
    reviewer_notes: str = ""
    generator_provider: str
    generator_model: str
    judge_provider: str | None = None
    judge_model: str | None = None
    failover_used: bool = False
