"""Data models and constants for evidence-grounded RAG answer generation."""

from typing import Literal

from pydantic import BaseModel, Field

from evidence_desk.ingestion.models import LicenseInfo

DISCLAIMER = (
    "This tool summarises open-access research papers for information only. "
    "It is not medical advice. Talk to a qualified clinician about your own care."
)

RefusalReason = Literal["not_in_sources", "personal_medical_advice", "out_of_scope"]


class RawCitation(BaseModel):
    """Citation emitted by the answerer LLM before deterministic verification."""

    marker: int = Field(ge=1)
    quote: str


class LLMAnswerOutput(BaseModel):
    """Strict structured JSON schema required from the answerer LLM (Variants A-D)."""

    answerable: bool
    refusal_reason: RefusalReason | None = None
    answer: str
    citations: list[RawCitation] = Field(default_factory=list)


class RawClaimItem(BaseModel):
    """Single claim sentence with its supporting citations (Variant E)."""

    text: str
    citations: list[RawCitation] = Field(default_factory=list)


class LLMClaimAnswerOutput(BaseModel):
    """Strict claim-level structured output schema (Variant E)."""

    answerable: bool
    refusal_reason: RefusalReason | None = None
    message: str = ""
    claims: list[RawClaimItem] = Field(default_factory=list)


class VerifiedClaim(BaseModel):
    """Verified single claim sentence rendered with code-appended [n] markers."""

    text: str
    rendered: str
    markers: list[int] = Field(default_factory=list)


class ValidCitation(BaseModel):
    """Verified verbatim citation enriched with full CC BY / CC0 attribution."""

    marker: int = Field(ge=1)
    quote: str
    quote_display: str = ""
    chunk_id: str
    pmcid: str
    heading_path: str
    author_citation: str
    year: int | None = None
    title: str
    journal: str | None = None
    doi: str | None = None
    article_url: str
    license: LicenseInfo


class RAGResponse(BaseModel):
    """Final verified RAG answer object returned to callers and evaluation."""

    question: str
    answerable: bool
    refusal_reason: RefusalReason | None = None
    answer: str
    body_answer: str
    disclaimer: str = DISCLAIMER
    citations: list[ValidCitation] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_scores: list[float] = Field(default_factory=list)
    top1_dense_cosine: float | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    provider: str = ""
    model: str = ""
    failover_used: bool = False
    prompt_variant: str = "B"
    flags: list[str] = Field(default_factory=list)
    raw_citation_count: int = 0
    valid_citation_count: int = 0
    sentence_count: int = 0
    cited_sentence_count: int = 0
    sentence_citation_coverage: float = 0.0
    raw_sentence_count: int = 0
    raw_cited_sentence_count: int = 0
    raw_sentence_citation_coverage: float = 0.0
    removed_uncited_sentences: int = 0
    strict_rendered_refusal: bool = False
    claims: list[VerifiedClaim] = Field(default_factory=list)
    total_claims_emitted: int = 0
    claims_removed: int = 0
    render_mode: str = "evidence_list"
    evidence_list: list[str] = Field(default_factory=list)
    gate_blocked: bool = False
    invalid_for_eval: bool = False
