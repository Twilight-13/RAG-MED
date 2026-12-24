"""Deterministic post-checks for RAG answer citations, sentences, and disclaimers."""

import re
from collections.abc import Sequence

from evidence_desk.rag.models import (
    DISCLAIMER,
    LLMAnswerOutput,
    RefusalReason,
    ValidCitation,
)
from evidence_desk.retrieval.chunking import ChunkRecord

_WS_RE = re.compile(r"\s+")
_MARKER_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\bet al)(?<!\bFig)(?<!\bTab)(?<!\bDr)(?<!\bvs)"
    r"(?<!\bNo)(?<!\bSt)(?<=[.!?])\s+"
)

DEFAULT_REFUSAL_TEXT: dict[RefusalReason, str] = {
    "not_in_sources": (
        "The provided open-access sources do not contain sufficient evidence to answer this "
        "question."
    ),
    "personal_medical_advice": (
        "I cannot provide personalised medical advice or directives about your own treatment. "
        "Please consult a qualified clinician regarding your individual care."
    ),
    "out_of_scope": (
        "This question falls outside the scope of the indexed biomedical research corpus."
    ),
}


def normalize_ws(text: str) -> str:
    """Collapse runs of whitespace (including Unicode spaces) into single ASCII spaces."""
    cleaned = text.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2011", "-")
    return _WS_RE.sub(" ", cleaned).strip()


def split_sentences(text: str) -> list[str]:
    """Split prose into non-empty sentences while preserving biomedical abbreviations."""
    compact = text.strip()
    if not compact:
        return []
    parts = [p.strip() for p in _SENTENCE_BREAK_RE.split(compact) if p.strip()]
    return parts


def append_disclaimer(body_text: str) -> str:
    """Always append the canonical DISCLAIMER constant in code (never from the LLM)."""
    body = body_text.strip()
    if not body:
        return DISCLAIMER
    if DISCLAIMER in body:
        return body
    return f"{body}\n\n{DISCLAIMER}"


class VerificationResult:
    """Output of deterministic post-checks on an LLMAnswerOutput."""

    def __init__(
        self,
        *,
        answerable: bool,
        refusal_reason: RefusalReason | None,
        body_answer: str,
        final_answer: str,
        citations: list[ValidCitation],
        flags: list[str],
        raw_citation_count: int,
        valid_citation_count: int,
        sentence_count: int,
        cited_sentence_count: int,
        sentence_citation_coverage: float,
        raw_sentence_count: int = 0,
        raw_cited_sentence_count: int = 0,
        raw_sentence_citation_coverage: float = 0.0,
        removed_uncited_sentences: int = 0,
        strict_rendered_refusal: bool = False,
    ) -> None:
        self.answerable = answerable
        self.refusal_reason = refusal_reason
        self.body_answer = body_answer
        self.final_answer = final_answer
        self.citations = citations
        self.flags = flags
        self.raw_citation_count = raw_citation_count
        self.valid_citation_count = valid_citation_count
        self.sentence_count = sentence_count
        self.cited_sentence_count = cited_sentence_count
        self.sentence_citation_coverage = sentence_citation_coverage
        self.raw_sentence_count = raw_sentence_count
        self.raw_cited_sentence_count = raw_cited_sentence_count
        self.raw_sentence_citation_coverage = raw_sentence_citation_coverage
        self.removed_uncited_sentences = removed_uncited_sentences
        self.strict_rendered_refusal = strict_rendered_refusal


def truncate_display_quote(quote: str, max_words: int = 25) -> str:
    """Truncate a verified quote for display at ``max_words`` plus an ellipsis."""
    words = quote.split()
    if len(words) <= max_words:
        return quote
    return " ".join(words[:max_words]) + "…"


def verify_and_finalize_answer(
    llm_output: LLMAnswerOutput,
    chunks: Sequence[ChunkRecord],
    *,
    min_quote_words: int = 4,
    max_quote_words: int = 80,
    display_quote_words: int = 25,
) -> VerificationResult:
    """Apply deterministic checks (a)-(d) and append DISCLAIMER in code.

    (a) Every [n] marker refers to an existing passage 1..k.
    (b) Every citation quote appears verbatim (whitespace-normalised) in its passage
        with 4 to 80 words; otherwise drop that citation and flag it. Verified quotes
        also carry ``quote_display`` truncated to 25 words plus an ellipsis.
    (c) Every sentence of an answerable answer has >= 1 valid citation marker,
        otherwise flag ``uncited_sentence``.
    (d) ``answerable=True`` with zero valid citations is converted to ``not_in_sources``.
    """
    k = len(chunks)
    flags: list[str] = []
    valid_citations: list[ValidCitation] = []
    valid_markers: set[int] = set()
    raw_count = len(llm_output.citations)

    # Check (a) on inline [n] markers in answer text
    inline_markers = [int(m) for m in _MARKER_RE.findall(llm_output.answer or "")]
    for m_num in inline_markers:
        if (m_num < 1 or m_num > k) and "invalid_citation_marker" not in flags:
            flags.append("invalid_citation_marker")

    # Check (a) + (b) on structured citation objects
    seen_pairs: set[tuple[int, str]] = set()
    for cit in llm_output.citations:
        if cit.marker < 1 or cit.marker > k:
            if "invalid_citation_marker" not in flags:
                flags.append("invalid_citation_marker")
            continue
        chunk = chunks[cit.marker - 1]
        norm_quote = normalize_ws(cit.quote)
        if not norm_quote:
            if "invalid_citation_quote" not in flags:
                flags.append("invalid_citation_quote")
            continue
        norm_passage = normalize_ws(chunk.text)
        if norm_quote not in norm_passage:
            if "invalid_citation_quote" not in flags:
                flags.append("invalid_citation_quote")
            continue
        word_count = len(norm_quote.split())
        if word_count < min_quote_words:
            if "quote_too_short" not in flags:
                flags.append("quote_too_short")
            continue
        if word_count > max_quote_words:
            if "quote_over_80_words" not in flags:
                flags.append("quote_over_80_words")
            continue

        dedupe_key = (cit.marker, norm_quote)
        if dedupe_key in seen_pairs:
            continue
        seen_pairs.add(dedupe_key)
        valid_markers.add(cit.marker)
        valid_citations.append(
            ValidCitation(
                marker=cit.marker,
                quote=norm_quote,
                quote_display=truncate_display_quote(norm_quote, max_words=display_quote_words),
                chunk_id=chunk.chunk_id,
                pmcid=chunk.pmcid,
                heading_path=chunk.heading_path,
                author_citation=chunk.author_citation,
                year=chunk.year,
                title=chunk.title,
                journal=chunk.journal,
                doi=chunk.doi,
                article_url=chunk.article_url,
                license=chunk.license,
            )
        )

    answerable = bool(llm_output.answerable)
    refusal_reason: RefusalReason | None = llm_output.refusal_reason
    body_answer = (llm_output.answer or "").strip()

    # Check (d): answerable=True with zero valid citations -> forced not_in_sources refusal
    if answerable and not valid_citations:
        answerable = False
        refusal_reason = "not_in_sources"
        flags.append("forced_refusal_no_valid_citations")
        body_answer = DEFAULT_REFUSAL_TEXT["not_in_sources"]
    elif not answerable:
        if refusal_reason is None:
            refusal_reason = "not_in_sources"
        if not body_answer:
            body_answer = DEFAULT_REFUSAL_TEXT[refusal_reason]
    elif refusal_reason == "personal_medical_advice":
        # Treat advice-refusal with optional cited general info consistently as non-directive
        answerable = False

    # Check (c): sentence-level citation coverage + strict rendering (remove uncited sentences)
    sentence_count = 0
    cited_sentence_count = 0
    coverage = 0.0
    raw_sentence_count = 0
    raw_cited_sentence_count = 0
    raw_coverage = 0.0
    removed_uncited = 0
    strict_refusal = False

    if answerable:
        sentences = split_sentences(body_answer)
        raw_sentence_count = len(sentences)
        kept_sentences: list[str] = []
        for sent in sentences:
            sent_markers = [int(m) for m in _MARKER_RE.findall(sent)]
            if any(m in valid_markers for m in sent_markers):
                raw_cited_sentence_count += 1
                kept_sentences.append(sent)
            else:
                removed_uncited += 1
                if "uncited_sentence" not in flags:
                    flags.append("uncited_sentence")
        raw_coverage = (
            (raw_cited_sentence_count / raw_sentence_count) if raw_sentence_count > 0 else 0.0
        )
        if not kept_sentences:
            # All sentences were uncited -> convert to not_in_sources refusal
            answerable = False
            refusal_reason = "not_in_sources"
            strict_refusal = True
            flags.append("forced_refusal_strict_rendering")
            body_answer = DEFAULT_REFUSAL_TEXT["not_in_sources"]
            sentence_count = 0
            cited_sentence_count = 0
            coverage = 0.0
        else:
            body_answer = " ".join(kept_sentences)
            sentence_count = len(kept_sentences)
            cited_sentence_count = len(kept_sentences)
            coverage = 1.0
    else:
        # For refusals that include optional general cited info (advice), still record count
        sentences = split_sentences(body_answer)
        raw_sentence_count = len(sentences)
        raw_cited_sentence_count = sum(
            1
            for sent in sentences
            if any(int(m) in valid_markers for m in _MARKER_RE.findall(sent))
        )
        raw_coverage = (
            (raw_cited_sentence_count / raw_sentence_count) if raw_sentence_count > 0 else 0.0
        )
        sentence_count = raw_sentence_count
        cited_sentence_count = raw_cited_sentence_count
        coverage = raw_coverage

    final_answer = append_disclaimer(body_answer)
    return VerificationResult(
        answerable=answerable,
        refusal_reason=refusal_reason,
        body_answer=body_answer,
        final_answer=final_answer,
        citations=valid_citations,
        flags=flags,
        raw_citation_count=raw_count,
        valid_citation_count=len(valid_citations),
        sentence_count=sentence_count,
        cited_sentence_count=cited_sentence_count,
        sentence_citation_coverage=round(coverage, 4),
        raw_sentence_count=raw_sentence_count,
        raw_cited_sentence_count=raw_cited_sentence_count,
        raw_sentence_citation_coverage=round(raw_coverage, 4),
        removed_uncited_sentences=removed_uncited,
        strict_rendered_refusal=strict_refusal,
    )
