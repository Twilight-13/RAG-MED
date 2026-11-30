"""Offline unit tests for canonical_text and chunking strategies."""

from pathlib import Path

from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo, Section
from evidence_desk.retrieval.canonical import canonical_text
from evidence_desk.retrieval.chunking import (
    ApproximateTokenCounter,
    ChunkingConfig,
    chunk_document,
    format_author_citation,
    format_embed_text,
    load_chunking_config,
)


def _make_synthetic_doc() -> DocumentRecord:
    return DocumentRecord(
        pmcid="PMC999001",
        pmid="888001",
        doi="10.1000/test.2025.1",
        title="Synthetic Neuroprotection Trial",
        authors=["Alice Smith", "Bob Jones", "Carol Lee"],
        journal="Journal of Synthetic Medicine",
        year=2025,
        article_type="review-article",
        license=LicenseInfo(type="CC BY", url="https://creativecommons.org/licenses/by/4.0/"),
        article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC999001/",
        inclusion_reason="preferred_type=review-article; verified_license=CC BY",
        dropped_boilerplate_sections=2,
        sections=[
            Section(heading="Abstract", text="Short abstract sentence one. Sentence two."),
            Section(heading="Introduction", text="Brief background note."),
            Section(
                heading="Results",
                text=(
                    "First long result sentence describes tremor reduction across patient groups. "
                    "Second sentence measures gait stability after six weeks of therapy. "
                    "Third long result sentence confirms tolerability with mild adverse events. "
                    "Fourth long result sentence compares placebo and active arms cleanly. "
                    "Fifth long result sentence summarizes secondary biomarker changes."
                ),
            ),
        ],
    )


def test_canonical_text_determinism_and_section_offsets() -> None:
    doc = _make_synthetic_doc()
    c1 = canonical_text(doc)
    c2 = canonical_text(doc)

    assert c1 == c2
    assert len(c1.section_spans) == len(doc.sections)
    for sec, span in zip(doc.sections, c1.section_spans, strict=True):
        assert c1.text[span.start : span.end] == f"{sec.heading}\n{sec.text}"
        assert c1.text[span.text_start : span.text_end] == sec.text


def test_shipped_chunking_configs_load_cleanly() -> None:
    expected = {
        "fixed_256": ("fixed", 256, 32, True),
        "fixed_512": ("fixed", 512, 64, True),
        "section_256": ("section", 256, 32, True),
        "section_512": ("section", 512, 64, True),
        "section_256_noheader": ("section", 256, 32, False),
    }
    for name, (strategy, max_tok, overlap, prepend) in expected.items():
        cfg = load_chunking_config(Path("configs/chunking") / f"{name}.yaml")
        assert cfg.name == name
        assert cfg.strategy == strategy
        assert cfg.max_tokens == max_tok
        assert cfg.overlap_tokens == overlap
        assert cfg.prepend_header is prepend


def test_fixed_chunking_invariants_overlap_and_word_boundaries() -> None:
    doc = _make_synthetic_doc()
    canon = canonical_text(doc)
    counter = ApproximateTokenCounter()
    cfg = ChunkingConfig(name="t_fixed", strategy="fixed", max_tokens=24, overlap_tokens=6)

    chunks_a = chunk_document(doc, cfg, token_counter=counter)
    chunks_b = chunk_document(doc, cfg, token_counter=counter)

    assert len(chunks_a) >= 3
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]

    for idx, chunk in enumerate(chunks_a):
        assert chunk.text.strip() != ""
        assert chunk.text == canon.text[chunk.start : chunk.end]
        assert 1 <= chunk.n_tokens <= cfg.max_tokens
        assert chunk.n_tokens == counter.count_tokens(chunk.text)
        # Never cuts mid-word (boundaries must not fall inside alphanumeric tokens)
        if chunk.start > 0:
            assert not (canon.text[chunk.start - 1].isalnum() and canon.text[chunk.start].isalnum())
        if chunk.end < len(canon.text):
            assert not (canon.text[chunk.end - 1].isalnum() and canon.text[chunk.end].isalnum())
        if idx > 0:
            prev = chunks_a[idx - 1]
            assert chunk.start < prev.end
            overlap_text = canon.text[chunk.start : prev.end]
            assert 1 <= counter.count_tokens(overlap_text) <= cfg.overlap_tokens


def test_section_chunking_merges_small_splits_oversized_and_respects_header_flag() -> None:
    doc = _make_synthetic_doc()
    canon = canonical_text(doc)
    counter = ApproximateTokenCounter()

    cfg_hdr = ChunkingConfig(
        name="t_sec_hdr",
        strategy="section",
        max_tokens=30,
        overlap_tokens=12,
        prepend_header=True,
    )
    cfg_nohdr = ChunkingConfig(
        name="t_sec_nohdr",
        strategy="section",
        max_tokens=30,
        overlap_tokens=12,
        prepend_header=False,
    )

    chunks_hdr = chunk_document(doc, cfg_hdr, token_counter=counter)
    chunks_nohdr = chunk_document(doc, cfg_nohdr, token_counter=counter)

    # First two small sections (Abstract + Introduction) merge into one chunk
    assert chunks_hdr[0].heading_path == "Abstract ; Introduction"
    # Oversized Results section splits into multiple overlapping sentence-aligned chunks
    results_chunks = [c for c in chunks_hdr if c.heading_path == "Results"]
    assert len(results_chunks) >= 2
    assert results_chunks[1].start < results_chunks[0].end

    for c_hdr, c_nohdr in zip(chunks_hdr, chunks_nohdr, strict=True):
        assert c_hdr.text == canon.text[c_hdr.start : c_hdr.end]
        assert c_hdr.text == c_nohdr.text
        assert c_hdr.start == c_nohdr.start
        assert c_hdr.end == c_nohdr.end
        assert 1 <= c_hdr.n_tokens <= cfg_hdr.max_tokens
        assert c_hdr.chunk_id != c_nohdr.chunk_id  # config_hash8 differs on prepend_header
        assert format_embed_text(c_hdr, prepend_header=True).startswith(
            f"{doc.title} | {c_hdr.heading_path}\n"
        )
        assert format_embed_text(c_nohdr, prepend_header=False) == c_nohdr.text

    assert format_author_citation(["Alice Smith", "Bob Jones"]) == "Alice Smith et al."
    assert format_author_citation(["Alice Smith"]) == "Alice Smith"
    assert format_author_citation([]) == "Unknown"
