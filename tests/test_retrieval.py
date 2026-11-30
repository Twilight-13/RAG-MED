"""Offline unit tests for FakeEmbedder, ExactNumpyIndex, BM25, RRF, index round-trip, and CLI."""

import json
from pathlib import Path

import numpy as np
import pytest

from evidence_desk.cli import main as cli_main
from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo, Section
from evidence_desk.ingestion.report import build_corpus_report_markdown
from evidence_desk.retrieval.bm25_index import BM25Index, tokenize_bm25
from evidence_desk.retrieval.chunking import ChunkingConfig
from evidence_desk.retrieval.embeddings import FakeEmbedder, resolve_model_prefixes
from evidence_desk.retrieval.hybrid import rrf_fuse
from evidence_desk.retrieval.index_io import build_index, search_index
from evidence_desk.retrieval.vector_index import ExactNumpyIndex


def _sample_docs() -> list[DocumentRecord]:
    return [
        DocumentRecord(
            pmcid="PMC5001",
            pmid="111",
            doi="10.1000/a",
            title="Guideline Parkinson's disease of the German Society of Neurology: sonography",
            authors=["Uwe Walter", "Kai Loewenbrück"],
            journal="Journal of Neurology",
            year=2024,
            article_type="review-article",
            license=LicenseInfo(type="CC BY", url="https://creativecommons.org/licenses/by/4.0/"),
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC5001/",
            inclusion_reason="preferred_type=review-article; verified_license=CC BY",
            dropped_boilerplate_sections=2,
            sections=[
                Section(
                    heading="Results",
                    text=(
                        "Transcranial sonography distinguishes Parkinson's disease from essential "
                        "tremor with high sensitivity and specificity."
                    ),
                )
            ],
        ),
        DocumentRecord(
            pmcid="PMC5002",
            pmid="222",
            doi="10.1000/b",
            title="Guideline Parkinson's disease of the German Society of Neurology: motor therapy",
            authors=["Jan Kassubek"],
            journal="Journal of Neurology",
            year=2025,
            article_type="review-article",
            license=LicenseInfo(
                type="CC0", url="https://creativecommons.org/publicdomain/zero/1.0/"
            ),
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC5002/",
            inclusion_reason="preferred_type=review-article; verified_license=CC0",
            dropped_boilerplate_sections=1,
            sections=[
                Section(
                    heading="Recommendations",
                    text=(
                        "Levodopa and dopamine agonists treat early motor symptoms, while "
                        "midodrine and fludrocortisone address orthostatic hypotension."
                    ),
                )
            ],
        ),
        DocumentRecord(
            pmcid="PMC5003",
            pmid="333",
            doi="10.1000/c",
            title="Consensus rehabilitation guidance in neurodegeneration",
            authors=["Elena Vance"],
            journal="Movement Disorders",
            year=2023,
            article_type="review-article",
            license=LicenseInfo(type="CC BY", url="https://creativecommons.org/licenses/by/4.0/"),
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC5003/",
            inclusion_reason="preferred_type=review-article; verified_license=CC BY",
            dropped_boilerplate_sections=0,
            sections=[
                Section(
                    heading="Discussion",
                    text="Aerobic exercise and physiotherapy support balance and gait training.",
                )
            ],
        ),
    ]


def test_model_prefixes_and_fake_embedder_determinism() -> None:
    q_pref, p_pref = resolve_model_prefixes("BAAI/bge-small-en-v1.5")
    assert q_pref == "Represent this sentence for searching relevant passages: "
    assert p_pref == ""

    emb = FakeEmbedder(dimension=32)
    v1 = emb.embed_documents(["transcranial sonography", "orthostatic hypotension"])
    v2 = emb.embed_documents(["transcranial sonography", "orthostatic hypotension"])
    assert v1.dtype == np.float32
    assert v1.shape == (2, 32)
    assert np.allclose(v1, v2)
    assert np.allclose(np.linalg.norm(v1, axis=1), 1.0)


def test_rrf_fuse_toy_rankings() -> None:
    dense = [(2, 0.9), (0, 0.8), (1, 0.7)]
    bm25 = [(0, 5.2), (2, 4.1), (3, 1.0)]
    fused = rrf_fuse([dense, bm25], k=60, top_k=3)

    # Doc 0: rank 2 in dense + rank 1 in bm25 -> 1/62 + 1/61
    # Doc 2: rank 1 in dense + rank 2 in bm25 -> 1/61 + 1/62 (tie on score -> lower idx 0 wins)
    assert [idx for idx, _ in fused] == [0, 2, 1]
    assert pytest.approx(fused[0][1]) == (1.0 / 61.0 + 1.0 / 62.0)
    assert pytest.approx(fused[2][1]) == (1.0 / 63.0)


def test_exact_numpy_and_bm25_index_roundtrip(tmp_path: Path) -> None:
    emb = FakeEmbedder(dimension=64)
    texts = ["sonography essential tremor", "orthostatic hypotension midodrine", "unrelated text"]
    vecs = emb.embed_documents(texts)
    v_idx = ExactNumpyIndex(vecs)
    v_idx.save(tmp_path)
    v_loaded = ExactNumpyIndex.load(tmp_path)
    hits = v_loaded.search(emb.embed_query("essential tremor sonography"), top_k=2)
    assert hits[0][0] == 0

    assert tokenize_bm25("Alpha-synuclein, L-DOPA!") == ["alpha", "synuclein", "l", "dopa"]
    bm25 = BM25Index.build(texts)
    bm25.save(tmp_path)
    bm25_loaded = BM25Index.load(tmp_path)
    bm25_hits = bm25_loaded.search("midodrine orthostatic", top_k=2)
    assert bm25_hits[0][0] == 1
    assert bm25_loaded.search("metformin diabetes", top_k=2) == []


def test_build_index_manifest_search_and_cli_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = _sample_docs()
    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text("\n".join(d.model_dump_json() for d in docs) + "\n", encoding="utf-8")

    cfg = ChunkingConfig(name="test_sec", strategy="section", max_tokens=128, overlap_tokens=16)
    index_dir = tmp_path / "indexes" / "test_sec"
    fake_emb = FakeEmbedder(dimension=64)

    manifest = build_index(
        documents_path=docs_path,
        chunking_config=cfg,
        out_dir=index_dir,
        embedder=fake_emb,
        rrf_k=60,
    )
    assert (index_dir / "chunks.jsonl").exists()
    assert (index_dir / "embeddings.npy").exists()
    assert (index_dir / "bm25_index.json").exists()
    assert (index_dir / "manifest.json").exists()

    saved_manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    assert saved_manifest["doc_count"] == 3
    assert saved_manifest["chunk_count"] == manifest["chunk_count"] == 3
    assert saved_manifest["model_name"] == "fake-hash-v1"
    assert saved_manifest["chunking_config"]["name"] == "test_sec"
    assert "fastembed" in saved_manifest["library_versions"]
    assert "git_sha" in saved_manifest
    assert isinstance(saved_manifest["git_dirty"], bool)
    assert len(saved_manifest["corpus_sha256"]) == 64
    assert saved_manifest["build_seconds"] >= 0.0
    assert saved_manifest["embed_seconds"] >= 0.0
    assert saved_manifest["file_sizes_bytes"]["total_bytes"] > 0

    for mode in ("dense", "bm25", "hybrid"):
        res = search_index(
            index_dir,
            query="transcranial sonography essential tremor",
            top_k=2,
            mode=mode,
            embedder=fake_emb,
        )
        assert res.hits[0].chunk.pmcid == "PMC5001"
        assert res.timings_ms["total_ms"] >= 0.0

    # CLI smoke test for BM25 (zero embedder load) and patched dense search
    rc_bm25 = cli_main(
        ["search", "--index", str(index_dir), "--query", "midodrine", "--k", "1", "--mode", "bm25"]
    )
    assert rc_bm25 == 0
    out_bm25 = capsys.readouterr().out
    assert "PMC5002" in out_bm25
    assert "Latencies (ms):" in out_bm25

    monkeypatch.setattr(
        "evidence_desk.retrieval.index_io.FastEmbedder",
        lambda model_name: FakeEmbedder(dimension=64, model_name=model_name),
    )
    rc_hybrid = cli_main(
        [
            "search",
            "--index",
            str(index_dir),
            "--query",
            "transcranial sonography",
            "--k",
            "2",
            "--mode",
            "hybrid",
        ]
    )
    assert rc_hybrid == 0
    out_hybrid = capsys.readouterr().out
    assert "PMC5001" in out_hybrid
    assert "Citation:" in out_hybrid


def test_extended_corpus_report_sections() -> None:
    docs = _sample_docs()
    md = build_corpus_report_markdown(docs, topic="Parkinson's disease")
    assert "## Words per Document Percentiles" in md
    assert "## Top 10 Journals" in md
    assert "Journal of Neurology" in md
    assert "## Top 10 Repeated 6-Word Title Prefixes" in md
    assert "guideline parkinson s disease of the" in md
    assert "Dropped boilerplate sections:** 3" in md
