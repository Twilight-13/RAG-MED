"""Chunking strategies, YAML config loading, strategy registry, and token counting."""

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, Field, model_validator

from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo
from evidence_desk.retrieval.canonical import CanonicalDocument, SectionSpan, canonical_text

_WORD_SPAN_RE = re.compile(r"\S+")
_APPROX_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\bet al)(?<!\bFig)(?<!\bTab)(?<!\bDr)(?<!\bvs)"
    r"(?<!\bNo)(?<!\bSt)(?<=[.!?])\s+"
)


class TokenCounter(Protocol):
    """Protocol for counting tokens in text spans."""

    def count_tokens(self, text: str) -> int: ...

    def count_tokens_batch(self, texts: Sequence[str]) -> list[int]: ...


class ApproximateTokenCounter:
    """Offline fallback token counter splitting words and punctuation symbols."""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(_APPROX_TOKEN_RE.findall(text))

    def count_tokens_batch(self, texts: Sequence[str]) -> list[int]:
        return [self.count_tokens(text) for text in texts]


class ChunkingConfig(BaseModel):
    """Parameterised chunking configuration loaded from configs/chunking/*.yaml."""

    name: str
    strategy: Literal["fixed", "section"]
    max_tokens: int = Field(ge=8)
    overlap_tokens: int = Field(ge=0)
    prepend_header: bool = True

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingConfig":
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be strictly less than max_tokens")
        return self

    def config_hash8(self) -> str:
        """Return a stable 8-character hash of the chunking parameters."""
        payload = {
            "strategy": self.strategy,
            "max_tokens": self.max_tokens,
            "overlap_tokens": self.overlap_tokens,
            "prepend_header": self.prepend_header,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:8]


class ChunkRecord(BaseModel):
    """Single chunk span tied to canonical_text offsets and full citation metadata."""

    chunk_id: str
    pmcid: str
    start: int
    end: int
    text: str
    heading_path: str
    n_tokens: int
    title: str
    author_citation: str
    journal: str | None = None
    year: int | None = None
    doi: str | None = None
    license: LicenseInfo
    article_url: str


ChunkerFn = Callable[
    [CanonicalDocument, DocumentRecord, ChunkingConfig, TokenCounter], list[ChunkRecord]
]
CHUNKERS: dict[str, ChunkerFn] = {}


def register_chunker(name: str) -> Callable[[ChunkerFn], ChunkerFn]:
    """Register a chunking strategy in the global strategy registry."""

    def _decorator(fn: ChunkerFn) -> ChunkerFn:
        CHUNKERS[name] = fn
        return fn

    return _decorator


def load_chunking_config(config_ref: str | Path) -> ChunkingConfig:
    """Load a chunking YAML config from an explicit path or short name under configs/chunking/."""
    candidate = Path(config_ref)
    if not candidate.exists():
        stem = str(config_ref).removesuffix(".yaml")
        candidate = Path("configs") / "chunking" / f"{stem}.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"Chunking config not found: {config_ref}")
    with candidate.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return ChunkingConfig.model_validate(raw)


def format_author_citation(authors: Sequence[str]) -> str:
    """Format author list as 'First Author et al.' when multiple authors exist."""
    if not authors:
        return "Unknown"
    if len(authors) == 1:
        return authors[0]
    return f"{authors[0]} et al."


def format_embed_text(chunk: ChunkRecord, prepend_header: bool) -> str:
    """Return text passed to the embedder without mutating stored chunk.text/offsets."""
    if prepend_header:
        return f"{chunk.title} | {chunk.heading_path}\n{chunk.text}"
    return chunk.text


def format_citation_line(chunk: ChunkRecord) -> str:
    """Format a compact citation + license attribution line for search results."""
    year_str = str(chunk.year) if chunk.year is not None else "n.d."
    journal_str = chunk.journal or "PubMed Central"
    doi_part = f" doi:{chunk.doi}." if chunk.doi else ""
    return (
        f"{chunk.author_citation} ({year_str}). {chunk.title}. {journal_str}.{doi_part} "
        f"[{chunk.license.type}]({chunk.license.url}) | {chunk.article_url}"
    )


def _make_chunk(
    doc: DocumentRecord,
    canonical: CanonicalDocument,
    start: int,
    end: int,
    heading_path: str,
    n_tokens: int,
    config_hash8: str,
) -> ChunkRecord:
    text = canonical.text[start:end]
    return ChunkRecord(
        chunk_id=f"{doc.pmcid}:{start}-{end}:{config_hash8}",
        pmcid=doc.pmcid,
        start=start,
        end=end,
        text=text,
        heading_path=heading_path,
        n_tokens=n_tokens,
        title=doc.title,
        author_citation=format_author_citation(doc.authors),
        journal=doc.journal,
        year=doc.year,
        doi=doc.doi,
        license=doc.license,
        article_url=doc.article_url,
    )


def _overlapping_heading_path(
    spans: Sequence[SectionSpan],
    start: int,
    end: int,
) -> str:
    headings = list(
        dict.fromkeys(span.heading for span in spans if span.start < end and span.end > start)
    )
    if headings:
        return " ; ".join(headings)
    return spans[0].heading if spans else ""


def _window_spans(
    full_text: str,
    unit_spans: Sequence[tuple[int, int]],
    max_tokens: int,
    overlap_tokens: int,
    token_counter: TokenCounter,
    min_one_unit_overlap: bool = False,
) -> list[tuple[int, int, int]]:
    """Slide a token-bounded window across pre-split (start, end) units without splitting units."""
    if not unit_spans:
        return []

    unit_toks = token_counter.count_tokens_batch([full_text[s:e] for s, e in unit_spans])
    windows: list[tuple[int, int, int]] = []
    idx = 0
    n_units = len(unit_spans)

    while idx < n_units:
        end_idx = idx + 1
        running = unit_toks[idx]
        while end_idx < n_units and running + unit_toks[end_idx] <= max_tokens:
            running += unit_toks[end_idx]
            end_idx += 1

        char_start = unit_spans[idx][0]
        char_end = unit_spans[end_idx - 1][1]
        actual_tokens = token_counter.count_tokens(full_text[char_start:char_end])

        while actual_tokens > max_tokens and end_idx > idx + 1:
            end_idx -= 1
            char_end = unit_spans[end_idx - 1][1]
            actual_tokens = token_counter.count_tokens(full_text[char_start:char_end])

        windows.append((char_start, char_end, actual_tokens))
        if end_idx >= n_units:
            break

        if overlap_tokens <= 0:
            idx = end_idx
            continue

        back_idx = end_idx
        overlap_acc = 0
        while back_idx > idx + 1 and overlap_acc + unit_toks[back_idx - 1] <= overlap_tokens:
            back_idx -= 1
            overlap_acc += unit_toks[back_idx]

        if (
            min_one_unit_overlap
            and back_idx == end_idx
            and end_idx - idx > 1
            and unit_toks[end_idx - 1] + unit_toks[end_idx] <= max_tokens
        ):
            back_idx = end_idx - 1

        idx = back_idx

    return windows


@register_chunker("fixed")
def chunk_fixed(
    canonical: CanonicalDocument,
    doc: DocumentRecord,
    config: ChunkingConfig,
    token_counter: TokenCounter,
) -> list[ChunkRecord]:
    """Fixed token-window chunking ignoring section boundaries without cutting mid-word."""
    word_spans = [(m.start(), m.end()) for m in _WORD_SPAN_RE.finditer(canonical.text)]
    if not word_spans:
        return []

    cfg_hash = config.config_hash8()
    windows = _window_spans(
        canonical.text,
        word_spans,
        max_tokens=config.max_tokens,
        overlap_tokens=config.overlap_tokens,
        token_counter=token_counter,
    )
    chunks: list[ChunkRecord] = []
    for start, end, n_tokens in windows:
        heading_path = _overlapping_heading_path(canonical.section_spans, start, end)
        chunks.append(_make_chunk(doc, canonical, start, end, heading_path, n_tokens, cfg_hash))
    return chunks


def _split_sentence_spans(
    text: str,
    span_start: int,
    span_end: int,
    max_tokens: int,
    token_counter: TokenCounter,
) -> list[tuple[int, int]]:
    """Split a canonical section slice into sentence spans, word-splitting only if oversized."""
    units: list[tuple[int, int]] = []
    segment = text[span_start:span_end]

    # Split paragraph boundaries first (including heading newline)
    for para_match in re.finditer(r"[^\n]+", segment):
        p_start = span_start + para_match.start()
        p_end = span_start + para_match.end()
        para_text = text[p_start:p_end]

        sent_cursor = 0
        for brk in _SENTENCE_BREAK_RE.finditer(para_text):
            s_start = p_start + sent_cursor
            s_end = p_start + brk.start()
            if s_end > s_start and text[s_start:s_end].strip():
                units.append((s_start, s_end))
            sent_cursor = brk.end()
        tail_start = p_start + sent_cursor
        if p_end > tail_start and text[tail_start:p_end].strip():
            units.append((tail_start, p_end))

    # Ensure no single unit exceeds max_tokens by splitting oversized sentences on word boundaries
    bounded: list[tuple[int, int]] = []
    unit_toks = token_counter.count_tokens_batch([text[s:e] for s, e in units])
    for (u_start, u_end), tok_count in zip(units, unit_toks, strict=True):
        if tok_count <= max_tokens:
            bounded.append((u_start, u_end))
            continue
        word_spans = [
            (u_start + m.start(), u_start + m.end())
            for m in _WORD_SPAN_RE.finditer(text[u_start:u_end])
        ]
        for w_start, w_end, _ in _window_spans(
            text,
            word_spans,
            max_tokens=max_tokens,
            overlap_tokens=0,
            token_counter=token_counter,
        ):
            bounded.append((w_start, w_end))
    return bounded


@register_chunker("section")
def chunk_section(
    canonical: CanonicalDocument,
    doc: DocumentRecord,
    config: ChunkingConfig,
    token_counter: TokenCounter,
) -> list[ChunkRecord]:
    """Section-aware chunking merging small consecutive sections and splitting oversized ones."""
    spans = canonical.section_spans
    if not spans:
        return []

    cfg_hash = config.config_hash8()
    sec_toks = token_counter.count_tokens_batch([canonical.text[s.start : s.end] for s in spans])
    chunks: list[ChunkRecord] = []

    merge_start_idx: int | None = None
    merge_end_idx: int | None = None

    def _flush_merged() -> None:
        nonlocal merge_start_idx, merge_end_idx
        if merge_start_idx is None or merge_end_idx is None:
            return
        start = spans[merge_start_idx].start
        end = spans[merge_end_idx].end
        heading_path = _overlapping_heading_path(
            spans[merge_start_idx : merge_end_idx + 1], start, end
        )
        n_tokens = token_counter.count_tokens(canonical.text[start:end])
        chunks.append(_make_chunk(doc, canonical, start, end, heading_path, n_tokens, cfg_hash))
        merge_start_idx = None
        merge_end_idx = None

    for idx, (span, s_toks) in enumerate(zip(spans, sec_toks, strict=True)):
        if s_toks > config.max_tokens:
            _flush_merged()
            sentence_units = _split_sentence_spans(
                canonical.text,
                span.start,
                span.end,
                max_tokens=config.max_tokens,
                token_counter=token_counter,
            )
            for start, end, n_tokens in _window_spans(
                canonical.text,
                sentence_units,
                max_tokens=config.max_tokens,
                overlap_tokens=config.overlap_tokens,
                token_counter=token_counter,
                min_one_unit_overlap=True,
            ):
                chunks.append(
                    _make_chunk(doc, canonical, start, end, span.heading, n_tokens, cfg_hash)
                )
            continue

        if merge_start_idx is None:
            merge_start_idx = idx
            merge_end_idx = idx
            continue

        candidate_text = canonical.text[spans[merge_start_idx].start : span.end]
        if token_counter.count_tokens(candidate_text) <= config.max_tokens:
            merge_end_idx = idx
        else:
            _flush_merged()
            merge_start_idx = idx
            merge_end_idx = idx

    _flush_merged()
    return chunks


def chunk_document(
    doc: DocumentRecord,
    config: ChunkingConfig,
    token_counter: TokenCounter | None = None,
) -> list[ChunkRecord]:
    """Chunk a single DocumentRecord using the configured strategy."""
    if config.strategy not in CHUNKERS:
        raise ValueError(
            f"Unknown chunking strategy '{config.strategy}'; available: {sorted(CHUNKERS)}"
        )
    counter = token_counter or ApproximateTokenCounter()
    canonical = canonical_text(doc)
    return CHUNKERS[config.strategy](canonical, doc, config, counter)


def chunk_corpus(
    docs: Sequence[DocumentRecord],
    config: ChunkingConfig,
    token_counter: TokenCounter | None = None,
) -> list[ChunkRecord]:
    """Chunk a corpus of DocumentRecord objects deterministically."""
    counter = token_counter or ApproximateTokenCounter()
    all_chunks: list[ChunkRecord] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, config, token_counter=counter))
    return all_chunks
