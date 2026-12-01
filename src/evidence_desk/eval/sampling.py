"""Stratified corpus passage sampling, multi-doc pairing, and quote verification."""

import random
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo
from evidence_desk.retrieval.chunking import ChunkRecord

_GENERIC_HEADINGS = frozenset(
    {
        "abstract",
        "background",
        "background and objective",
        "background and objectives",
        "introduction",
        "overview",
        "highlights",
        "body",
    }
)
_METHODOLOGY_HEADING_KEYWORDS = (
    "search strategy",
    "literature search",
    "eligibility criteria",
    "inclusion and exclusion",
    "study selection",
    "risk of bias",
    "quality assessment",
    "data extraction",
    "search terms",
    "prisma",
)
_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)


@dataclass(frozen=True)
class SampledPassage:
    """Corpus passage selected from a section_256 chunk for candidate generation."""

    chunk_idx: int
    chunk_id: str
    pmcid: str
    heading_path: str
    text: str
    body_text: str
    start: int
    end: int
    word_count: int
    title: str
    author_citation: str
    journal: str | None
    year: int | None
    doi: str | None
    license: LicenseInfo
    article_url: str


def extract_body_without_heading(text: str, heading_path: str) -> str:
    """Strip leading section heading line(s) from a chunk to count pure prose words."""
    first_heading = heading_path.split(" ; ")[0].strip()
    if first_heading and text.startswith(first_heading + "\n"):
        return text[len(first_heading) + 1 :].strip()
    if heading_path and text.startswith(heading_path + "\n"):
        return text[len(heading_path) + 1 :].strip()
    return text.strip()


def is_generic_background_heading(heading_path: str) -> bool:
    """Return True if all segments in heading_path are generic background/intro headings."""
    parts = [part.strip() for part in heading_path.split(" ; ") if part.strip()]
    if not parts:
        return True
    for part in parts:
        leaf = part.split(">")[-1].strip().lower()
        leaf_clean = re.sub(r"^\d+(?:\.\d+)*[.:)]?\s*", "", leaf).strip(" .:-")
        if leaf_clean not in _GENERIC_HEADINGS:
            return False
    return True


def _build_norm_index_map(raw: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize whitespace and smart punctuation 1-to-1 while tracking raw character bounds."""
    out_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    in_space = False

    for idx, ch in enumerate(raw):
        if ch.isspace():
            if out_chars and not in_space:
                out_chars.append(" ")
                spans.append((idx, idx + 1))
                in_space = True
            elif out_chars and in_space:
                prev_start, _ = spans[-1]
                spans[-1] = (prev_start, idx + 1)
            continue

        in_space = False
        mapped = ch.translate(_QUOTE_TRANSLATION)
        out_chars.append(mapped)
        spans.append((idx, idx + 1))

    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        spans.pop()
    return "".join(out_chars), spans


def verify_quote_in_canonical(quote: str, canonical: str) -> tuple[int, int] | None:
    """Locate a quote verbatim (or whitespace-normalized) inside canonical_text.

    Returns ``(start, end)`` character offsets in ``canonical``, or ``None`` if absent.
    """
    cleaned = quote.strip()
    if len(cleaned) < 15 or len(cleaned.split()) < 3:
        return None

    exact_idx = canonical.find(cleaned)
    if exact_idx != -1:
        return exact_idx, exact_idx + len(cleaned)

    norm_canonical, index_map = _build_norm_index_map(canonical)
    norm_quote = re.sub(r"\s+", " ", cleaned.translate(_QUOTE_TRANSLATION)).strip()
    if len(norm_quote) < 15:
        return None

    norm_idx = norm_canonical.find(norm_quote)
    if norm_idx == -1:
        return None

    end_norm_idx = norm_idx + len(norm_quote) - 1
    raw_start = index_map[norm_idx][0]
    raw_end = index_map[end_norm_idx][1]
    return raw_start, raw_end


def is_methodology_trivia_heading(heading_path: str) -> bool:
    """Return True if a heading explicitly targets review search/selection/bias-tool trivia."""
    lowered = heading_path.lower()
    return any(keyword in lowered for keyword in _METHODOLOGY_HEADING_KEYWORDS)


def sample_stratified_passages(
    chunks: Sequence[ChunkRecord],
    docs_by_pmcid: dict[str, DocumentRecord],
    *,
    min_words: int = 150,
    max_words: int = 350,
    hard_floor_words: int = 120,
    max_per_doc: int = 3,
    seed: int = 42,
    skip_methodology_headings: bool = False,
) -> list[SampledPassage]:
    """Filter eligible passages and stratify across (year, journal) and documents."""
    rng = random.Random(seed)
    preferred: list[SampledPassage] = []
    fallback: list[SampledPassage] = []

    for idx, chunk in enumerate(chunks):
        if is_generic_background_heading(chunk.heading_path):
            continue
        if skip_methodology_headings and is_methodology_trivia_heading(chunk.heading_path):
            continue
        body = extract_body_without_heading(chunk.text, chunk.heading_path)
        wc = len(body.split())
        if wc < hard_floor_words or wc > max_words:
            continue
        # Skip heading-only or stub chunks
        if len([line for line in body.splitlines() if line.strip()]) == 0:
            continue

        doc = docs_by_pmcid.get(chunk.pmcid)
        passage = SampledPassage(
            chunk_idx=idx,
            chunk_id=chunk.chunk_id,
            pmcid=chunk.pmcid,
            heading_path=chunk.heading_path,
            text=chunk.text,
            body_text=body,
            start=chunk.start,
            end=chunk.end,
            word_count=wc,
            title=chunk.title,
            author_citation=chunk.author_citation,
            journal=chunk.journal or (doc.journal if doc else None),
            year=chunk.year if chunk.year is not None else (doc.year if doc else None),
            doi=chunk.doi,
            license=chunk.license,
            article_url=chunk.article_url,
        )
        if wc >= min_words:
            preferred.append(passage)
        else:
            fallback.append(passage)

    def _stratified_order(items: list[SampledPassage]) -> list[SampledPassage]:
        strata: dict[tuple[int, str], list[SampledPassage]] = defaultdict(list)
        for item in items:
            strata[(item.year or 0, (item.journal or "unknown").lower())].append(item)

        keys = list(strata.keys())
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(strata[k])

        ordered: list[SampledPassage] = []
        per_doc: dict[str, int] = defaultdict(int)
        active = True
        while active:
            active = False
            for k in keys:
                bucket = strata[k]
                while bucket:
                    cand = bucket.pop()
                    if per_doc[cand.pmcid] < max_per_doc:
                        ordered.append(cand)
                        per_doc[cand.pmcid] += 1
                        active = True
                        break
        return ordered

    ordered_pref = _stratified_order(preferred)
    # Include fallback [120, 149]-word items only for documents under cap if preferred is small
    if len(ordered_pref) >= 200:
        return ordered_pref

    used_docs: dict[str, int] = defaultdict(int)
    for item in ordered_pref:
        used_docs[item.pmcid] += 1
    extra = [item for item in _stratified_order(fallback) if used_docs[item.pmcid] < max_per_doc]
    return ordered_pref + extra


def select_multi_doc_pairs(
    passages: Sequence[SampledPassage],
    embeddings: np.ndarray,
    *,
    min_similarity: float = 0.78,
    max_similarity: float = 0.96,
    max_pairs: int = 40,
    max_per_doc: int = 3,
    existing_doc_counts: dict[str, int] | None = None,
    excluded_doc_pairs: set[tuple[str, str]] | None = None,
) -> list[tuple[SampledPassage, SampledPassage, float]]:
    """Select pairs of passages from different documents with high dense similarity."""
    if len(passages) < 2:
        return []

    subset_indices = [p.chunk_idx for p in passages]
    mat = embeddings[subset_indices]
    sim_matrix = mat @ mat.T

    candidate_pairs: list[tuple[float, int, int]] = []
    n = len(passages)
    for i in range(n):
        pmcid_a = passages[i].pmcid
        for j in range(i + 1, n):
            if passages[j].pmcid == pmcid_a:
                continue
            sim = float(sim_matrix[i, j])
            if min_similarity <= sim <= max_similarity:
                candidate_pairs.append((sim, i, j))

    candidate_pairs.sort(key=lambda item: -item[0])
    doc_counts: dict[str, int] = defaultdict(int, existing_doc_counts or {})
    used_doc_pairs: set[tuple[str, str]] = set(excluded_doc_pairs or set())
    selected: list[tuple[SampledPassage, SampledPassage, float]] = []

    for sim, i, j in candidate_pairs:
        pa, pb = passages[i], passages[j]
        pair_key = tuple(sorted((pa.pmcid, pb.pmcid)))
        if pair_key in used_doc_pairs:
            continue
        if doc_counts[pa.pmcid] >= max_per_doc or doc_counts[pb.pmcid] >= max_per_doc:
            continue
        selected.append((pa, pb, sim))
        used_doc_pairs.add(pair_key)  # type: ignore[arg-type]
        doc_counts[pa.pmcid] += 1
        doc_counts[pb.pmcid] += 1
        if len(selected) >= max_pairs:
            break

    return selected
