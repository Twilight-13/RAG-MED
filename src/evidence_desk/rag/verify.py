"""Deterministic post-checks for RAG answer citations, claims, evidence lists, and disclaimers."""

import re
import unicodedata
from collections.abc import Sequence

from evidence_desk.rag.models import (
    DISCLAIMER,
    LLMAnswerOutput,
    LLMClaimAnswerOutput,
    RawCitation,
    RefusalReason,
    ValidCitation,
    VerifiedClaim,
)
from evidence_desk.retrieval.chunking import ChunkRecord

_WS_RE = re.compile(r"\s+")
_MARKER_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\bet al)(?<!\bFig)(?<!\bTab)(?<!\bDr)(?<!\bvs)"
    r"(?<!\bNo)(?<!\bSt)(?<=[.!?])\s+"
)
_DASH_TRANS = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2015": "-",  # horizontal bar
        "\u2212": "-",  # minus sign
        "\ufe58": "-",
        "\ufe63": "-",
        "\uff0d": "-",
    }
)
_QUOTE_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
    }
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


def normalize_for_quote_match(text: str) -> str:
    """Deterministic quote/passage normaliser (no fuzzy matching).

    Applies: Unicode NFKC, curly/straight quote unification, dash unification to '-',
    soft-hyphen removal, whitespace collapse, and casefold.
    """
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\u00ad", "")  # soft hyphen
    cleaned = cleaned.translate(_QUOTE_TRANS).translate(_DASH_TRANS)
    cleaned = cleaned.replace("\u00a0", " ").replace("\u202f", " ")
    return _WS_RE.sub(" ", cleaned).strip().casefold()


def is_quote_valid_in_passage(
    quote: str,
    passage: str,
    *,
    min_quote_words: int = 4,
    max_quote_words: int = 80,
) -> tuple[bool, str | None]:
    """Validate contiguous substring match after quote normalisation + word bounds."""
    norm_q = normalize_for_quote_match(quote)
    if not norm_q:
        return False, "invalid_citation_quote"
    norm_p = normalize_for_quote_match(passage)
    if norm_q not in norm_p:
        return False, "invalid_citation_quote"
    wc = len(norm_q.split())
    if wc < min_quote_words:
        return False, "quote_too_short"
    if wc > max_quote_words:
        return False, "quote_over_80_words"
    return True, None


def split_sentences(text: str) -> list[str]:
    """Split prose into non-empty sentences while preserving biomedical abbreviations."""
    compact = text.strip()
    if not compact:
        return []
    return [p.strip() for p in _SENTENCE_BREAK_RE.split(compact) if p.strip()]


def truncate_display_quote(quote: str, max_words: int = 25) -> str:
    """Truncate a verified quote for display at ``max_words`` plus an ellipsis."""
    words = quote.split()
    if len(words) <= max_words:
        return quote
    return " ".join(words[:max_words]) + "…"


def format_evidence_list(citations: Sequence[ValidCitation]) -> list[str]:
    """Format verified quotes with CC BY / CC0 source attribution for evidence_list rendering."""
    items: list[str] = []
    for cit in citations:
        yr = f" ({cit.year})" if cit.year else ""
        items.append(
            f'[{cit.marker}] "{cit.quote_display or cit.quote}" — '
            f"{cit.author_citation}{yr}, {cit.title} ({cit.pmcid}; {cit.license.type})"
        )
    return items


def append_disclaimer(body_text: str) -> str:
    """Always append the canonical DISCLAIMER constant in code (never from the LLM)."""
    body = body_text.strip()
    if not body:
        return DISCLAIMER
    if DISCLAIMER in body:
        return body
    return f"{body}\n\n{DISCLAIMER}"


class VerificationResult:
    """Output of deterministic post-checks on an answerer response."""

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
        claims: list[VerifiedClaim] | None = None,
        total_claims_emitted: int = 0,
        claims_removed: int = 0,
        evidence_list: list[str] | None = None,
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
        self.claims = claims or []
        self.total_claims_emitted = total_claims_emitted
        self.claims_removed = claims_removed
        self.evidence_list = evidence_list or []


def _verify_single_citation(
    cit: RawCitation,
    chunks: Sequence[ChunkRecord],
    *,
    min_quote_words: int,
    max_quote_words: int,
    display_quote_words: int,
) -> tuple[ValidCitation | None, str | None]:
    k = len(chunks)
    if cit.marker < 1 or cit.marker > k:
        return None, "invalid_citation_marker"
    chunk = chunks[cit.marker - 1]
    ok, err_flag = is_quote_valid_in_passage(
        cit.quote,
        chunk.text,
        min_quote_words=min_quote_words,
        max_quote_words=max_quote_words,
    )
    if not ok:
        return None, err_flag
    disp_src = normalize_ws(cit.quote)
    return (
        ValidCitation(
            marker=cit.marker,
            quote=disp_src,
            quote_display=truncate_display_quote(disp_src, max_words=display_quote_words),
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
        ),
        None,
    )


def verify_and_finalize_answer(
    llm_output: LLMAnswerOutput,
    chunks: Sequence[ChunkRecord],
    *,
    min_quote_words: int = 4,
    max_quote_words: int = 80,
    display_quote_words: int = 25,
    strict_rendering: bool = False,
) -> VerificationResult:
    """Apply deterministic checks (a)-(d), optional strict rendering, and DISCLAIMER.

    ``strict_rendering`` defaults to ``False`` (evidence_list display mode keeps valid
    JSON-cited answers intact even when prose omits inline ``[n]`` markers).
    """
    k = len(chunks)
    flags: list[str] = []
    valid_citations: list[ValidCitation] = []
    valid_markers: set[int] = set()
    raw_count = len(llm_output.citations)

    inline_markers = [int(m) for m in _MARKER_RE.findall(llm_output.answer or "")]
    for m_num in inline_markers:
        if (m_num < 1 or m_num > k) and "invalid_citation_marker" not in flags:
            flags.append("invalid_citation_marker")

    seen_pairs: set[tuple[int, str]] = set()
    for cit in llm_output.citations:
        v_cit, err_flag = _verify_single_citation(
            cit,
            chunks,
            min_quote_words=min_quote_words,
            max_quote_words=max_quote_words,
            display_quote_words=display_quote_words,
        )
        if v_cit is None:
            if err_flag and err_flag not in flags:
                flags.append(err_flag)
            continue
        dedupe_key = (v_cit.marker, normalize_for_quote_match(v_cit.quote))
        if dedupe_key in seen_pairs:
            continue
        seen_pairs.add(dedupe_key)
        valid_markers.add(v_cit.marker)
        valid_citations.append(v_cit)

    answerable = bool(llm_output.answerable)
    refusal_reason: RefusalReason | None = llm_output.refusal_reason
    body_answer = (llm_output.answer or "").strip()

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
        answerable = False

    sentences = split_sentences(body_answer)
    raw_sentence_count = len(sentences)
    raw_cited_sentence_count = 0
    kept_sentences: list[str] = []
    removed_uncited = 0
    strict_refusal = False

    for sent in sentences:
        sent_markers = [int(m) for m in _MARKER_RE.findall(sent)]
        if any(m in valid_markers for m in sent_markers):
            raw_cited_sentence_count += 1
            kept_sentences.append(sent)
        elif answerable:
            if "uncited_sentence" not in flags:
                flags.append("uncited_sentence")
            if strict_rendering:
                removed_uncited += 1
            else:
                kept_sentences.append(sent)

    raw_coverage = (
        (raw_cited_sentence_count / raw_sentence_count) if raw_sentence_count > 0 else 0.0
    )

    if answerable and strict_rendering:
        if not kept_sentences:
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
        sentence_count = raw_sentence_count
        cited_sentence_count = raw_cited_sentence_count
        coverage = raw_coverage

    final_answer = append_disclaimer(body_answer)
    ev_list = format_evidence_list(valid_citations) if answerable else []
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
        evidence_list=ev_list,
    )


def verify_and_finalize_claim_answer(
    llm_output: LLMClaimAnswerOutput,
    chunks: Sequence[ChunkRecord],
    *,
    min_quote_words: int = 4,
    max_quote_words: int = 80,
    display_quote_words: int = 25,
) -> VerificationResult:
    """Verify Variant E claim-level output: drop unsupported claims and append [n] markers."""
    flags: list[str] = []
    answerable = bool(llm_output.answerable)
    refusal_reason: RefusalReason | None = llm_output.refusal_reason

    if not answerable or refusal_reason == "personal_medical_advice":
        eff_reason: RefusalReason = refusal_reason or "not_in_sources"
        body = (llm_output.message or "").strip() or DEFAULT_REFUSAL_TEXT[eff_reason]
        return VerificationResult(
            answerable=False,
            refusal_reason=eff_reason,
            body_answer=body,
            final_answer=append_disclaimer(body),
            citations=[],
            flags=flags,
            raw_citation_count=0,
            valid_citation_count=0,
            sentence_count=len(split_sentences(body)),
            cited_sentence_count=0,
            sentence_citation_coverage=0.0,
            raw_sentence_count=len(split_sentences(body)),
            raw_cited_sentence_count=0,
            raw_sentence_citation_coverage=0.0,
            total_claims_emitted=len(llm_output.claims),
            claims_removed=0,
        )

    total_emitted = len(llm_output.claims)
    raw_cits = 0
    valid_citations: list[ValidCitation] = []
    seen_pairs: set[tuple[int, str]] = set()
    kept_claims: list[VerifiedClaim] = []
    removed_claims = 0

    for claim in llm_output.claims:
        claim_text = _MARKER_RE.sub("", claim.text or "").strip()
        if not claim_text:
            removed_claims += 1
            continue
        claim_valid_markers: list[int] = []
        raw_cits += len(claim.citations)
        for cit in claim.citations:
            v_cit, err_flag = _verify_single_citation(
                cit,
                chunks,
                min_quote_words=min_quote_words,
                max_quote_words=max_quote_words,
                display_quote_words=display_quote_words,
            )
            if v_cit is None:
                if err_flag and err_flag not in flags:
                    flags.append(err_flag)
                continue
            if v_cit.marker not in claim_valid_markers:
                claim_valid_markers.append(v_cit.marker)
            dedupe_key = (v_cit.marker, normalize_for_quote_match(v_cit.quote))
            if dedupe_key not in seen_pairs:
                seen_pairs.add(dedupe_key)
                valid_citations.append(v_cit)

        if not claim_valid_markers:
            removed_claims += 1
            if "claim_removed_no_valid_citation" not in flags:
                flags.append("claim_removed_no_valid_citation")
            continue

        markers_str = " ".join(f"[{m}]" for m in sorted(claim_valid_markers))
        base = claim_text.rstrip()
        if base.endswith((".", "!", "?")):
            rendered = f"{base[:-1]} {markers_str}{base[-1]}"
        else:
            rendered = f"{base} {markers_str}."
        kept_claims.append(
            VerifiedClaim(
                text=claim_text,
                rendered=rendered,
                markers=sorted(claim_valid_markers),
            )
        )

    if not kept_claims:
        body = DEFAULT_REFUSAL_TEXT["not_in_sources"]
        flags.append("forced_refusal_no_valid_claims")
        return VerificationResult(
            answerable=False,
            refusal_reason="not_in_sources",
            body_answer=body,
            final_answer=append_disclaimer(body),
            citations=[],
            flags=flags,
            raw_citation_count=raw_cits,
            valid_citation_count=len(valid_citations),
            sentence_count=0,
            cited_sentence_count=0,
            sentence_citation_coverage=0.0,
            raw_sentence_count=total_emitted,
            raw_cited_sentence_count=0,
            raw_sentence_citation_coverage=0.0,
            claims=[],
            total_claims_emitted=total_emitted,
            claims_removed=removed_claims,
        )

    body_answer = " ".join(c.rendered for c in kept_claims)
    n_kept = len(kept_claims)
    raw_cov = (n_kept / total_emitted) if total_emitted > 0 else 0.0
    return VerificationResult(
        answerable=True,
        refusal_reason=None,
        body_answer=body_answer,
        final_answer=append_disclaimer(body_answer),
        citations=valid_citations,
        flags=flags,
        raw_citation_count=raw_cits,
        valid_citation_count=len(valid_citations),
        sentence_count=n_kept,
        cited_sentence_count=n_kept,
        sentence_citation_coverage=1.0,
        raw_sentence_count=total_emitted,
        raw_cited_sentence_count=n_kept,
        raw_sentence_citation_coverage=round(raw_cov, 4),
        claims=kept_claims,
        total_claims_emitted=total_emitted,
        claims_removed=removed_claims,
        evidence_list=format_evidence_list(valid_citations),
    )
