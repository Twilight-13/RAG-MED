"""Offline tests for Step 4 retrieval evaluation metrics, reranking, bm25s, MLflow, and reports."""

import csv
import json
import math
import os
from pathlib import Path

import mlflow
import yaml

from evidence_desk.eval.experiments import (
    load_experiment_suite,
    run_experiment_suite,
)
from evidence_desk.eval.models import CandidateRecord, EvalExample, GoldSpan
from evidence_desk.eval.retrieval_metrics import (
    bootstrap_confidence_interval,
    compute_rank_agreement,
    evaluate_answerable_query,
    paired_bootstrap_difference,
)
from evidence_desk.eval.smoke import export_smoke_eval_set, load_eval_examples
from evidence_desk.ingestion.corpus_manifest import write_corpus_manifest
from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo, Section
from evidence_desk.retrieval.bm25_index import BM25Index, BM25SIndex, load_lexical_index
from evidence_desk.retrieval.chunking import ChunkingConfig, ChunkRecord
from evidence_desk.retrieval.embeddings import FakeEmbedder
from evidence_desk.retrieval.index_io import (
    apply_per_doc_cap,
    build_all_indexes,
    build_index,
    search_index,
)
from evidence_desk.retrieval.reranker import FakeReranker

_LICENSE = LicenseInfo(type="CC BY", url="https://creativecommons.org/licenses/by/4.0/")


def _make_span(pmcid: str, start: int, end: int, *, pool_label: str = "") -> GoldSpan:
    source = "pooled" if pool_label else "original"
    return GoldSpan(
        pmcid=pmcid,
        start=start,
        end=end,
        quote="evidence quote",
        author_citation="Author A et al.",
        title=f"Title {pmcid}",
        journal="J Neurol",
        year=2025,
        doi=f"10.1000/{pmcid}",
        license=_LICENSE,
        article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        source=source,  # type: ignore[arg-type]
        pool_label=pool_label,  # type: ignore[arg-type]
    )


def _make_chunk(pmcid: str, start: int, end: int, text: str = "chunk body") -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{pmcid}:{start}-{end}:abcd1234",
        pmcid=pmcid,
        start=start,
        end=end,
        text=text,
        heading_path="Results",
        n_tokens=10,
        title=f"Title {pmcid}",
        author_citation="Author A et al.",
        journal="J Neurol",
        year=2025,
        doi=f"10.1000/{pmcid}",
        license=_LICENSE,
        article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
    )


def test_hand_computed_metrics_and_span_overlap_edge_cases() -> None:
    # Toy Case 1: single_doc with abutting non-hit rank 1, 1-char pooled partial overlap rank 2,
    # duplicate doc rank 3 (must not double-count), and pooled yes overlap rank 4.
    ex1 = EvalExample(
        id="q1",
        split="dev",
        type="single_doc",
        question="What does Toy Case 1 ask?",
        gold_spans=[_make_span("PMC1", 100, 200)],
        extra_gold_spans=[
            _make_span("PMC2", 50, 90, pool_label="partial"),
            _make_span("PMC3", 10, 40, pool_label="yes"),
        ],
        n_relevant_docs=3,
        corpus_sha256="deadbeef",
        generator_provider="groq",
        generator_model="openai/gpt-oss-120b",
    )
    retrieved1 = [
        _make_chunk("PMC1", 0, 100),  # abutting [100, 200) -> NOT a span hit, IS a doc hit
        _make_chunk("PMC2", 89, 120),  # overlaps pooled PARTIAL -> nDCG 0.5 ONLY, NOT a hit!
        _make_chunk("PMC2", 50, 80),  # duplicate doc PMC2 -> zero additional nDCG gain
        _make_chunk("PMC3", 20, 30),  # overlaps pooled YES -> first span hit at rank 4 (gain 1.0)
    ]
    m1 = evaluate_answerable_query(ex1, retrieved1, k_eval=10)
    assert m1.first_doc_hit_rank == 1
    assert m1.first_span_hit_rank == 4
    assert m1.doc_hit_at_1 == 1.0
    assert m1.span_hit_at_1 == 0.0
    assert m1.span_hit_at_3 == 0.0
    assert m1.span_hit_at_5 == 1.0
    assert m1.span_mrr == 0.25
    assert m1.doc_mrr == 1.0
    expected_idcg1 = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 0.5 / math.log2(4)
    expected_dcg1 = 0.5 / math.log2(3) + 1.0 / math.log2(5)
    assert abs(m1.ndcg_at_10 - (expected_dcg1 / expected_idcg1)) < 1e-5

    # Explicit partial-only toy case: overlapping a "partial" span must NOT count as span/doc hit
    m_partial_only = evaluate_answerable_query(ex1, [_make_chunk("PMC2", 55, 85)], k_eval=10)
    assert m_partial_only.first_span_hit_rank is None
    assert m_partial_only.first_doc_hit_rank is None
    assert m_partial_only.span_hit_at_10 == 0.0
    assert m_partial_only.doc_hit_at_10 == 0.0
    assert m_partial_only.span_mrr == 0.0
    assert m_partial_only.doc_mrr == 0.0
    assert m_partial_only.ndcg_at_10 > 0.0

    # Toy Case 2: multi_doc hitting both relevant documents at ranks 1 and 3
    ex2 = EvalExample(
        id="q2",
        split="dev",
        type="multi_doc",
        question="What does Toy Case 2 ask?",
        gold_spans=[_make_span("PMC10", 10, 50), _make_span("PMC11", 20, 60)],
        n_relevant_docs=2,
        corpus_sha256="deadbeef",
        generator_provider="groq",
        generator_model="openai/gpt-oss-120b",
    )
    retrieved2 = [
        _make_chunk("PMC10", 15, 45),
        _make_chunk("PMC99", 0, 20),
        _make_chunk("PMC11", 25, 45),
    ]
    m2 = evaluate_answerable_query(ex2, retrieved2, k_eval=10)
    assert m2.span_hit_at_1 == 1.0
    assert m2.span_mrr == 1.0
    assert m2.multi_doc_any_hit_at_10 == 1.0
    assert m2.multi_doc_all_docs_at_10 == 1.0
    assert m2.multi_doc_doc_recall_at_10 == 1.0
    expected_ndcg2 = (1.0 / math.log2(2) + 1.0 / math.log2(4)) / (
        1.0 / math.log2(2) + 1.0 / math.log2(3)
    )
    assert abs(m2.ndcg_at_10 - expected_ndcg2) < 1e-5

    # Toy Case 3: partial multi_doc (1 of 2 docs hit) vs all-miss
    m2_half = evaluate_answerable_query(ex2, [_make_chunk("PMC10", 15, 45)], k_eval=10)
    assert m2_half.multi_doc_any_hit_at_10 == 1.0
    assert m2_half.multi_doc_all_docs_at_10 == 0.0
    assert m2_half.multi_doc_doc_recall_at_10 == 0.5

    m_miss = evaluate_answerable_query(ex1, [_make_chunk("PMC999", 0, 50)], k_eval=10)
    assert m_miss.first_span_hit_rank is None
    assert m_miss.first_doc_hit_rank is None
    assert m_miss.span_mrr == 0.0
    assert m_miss.ndcg_at_10 == 0.0


def test_bootstrap_ci_paired_diff_and_rank_agreement() -> None:
    mean_c, lo_c, hi_c = bootstrap_confidence_interval([1.0, 1.0, 1.0], n_resamples=1000, seed=42)
    assert (mean_c, lo_c, hi_c) == (1.0, 1.0, 1.0)

    mean_m, lo_m, hi_m = bootstrap_confidence_interval(
        [1.0, 0.0, 1.0, 0.0], n_resamples=1000, seed=42
    )
    assert mean_m == 0.5
    assert 0.0 <= lo_m <= mean_m <= hi_m <= 1.0

    d_zero = paired_bootstrap_difference([0.5, 1.0], [0.5, 1.0], n_resamples=1000, seed=42)
    assert d_zero == (0.0, 0.0, 0.0)
    d_pos = paired_bootstrap_difference([1.0, 1.0, 1.0], [0.0, 0.5, 0.0], n_resamples=1000, seed=42)
    assert d_pos[0] > 0.8 and d_pos[1] >= 0.5

    agree = compute_rank_agreement(
        [["a", "b", "c"], ["x", "y", "z"]],
        [["a", "c", "b"], ["w", "x", "z"]],
        top_k=3,
    )
    assert agree["mean_overlap_at_k"] == round((3 / 3 + 2 / 3) / 2, 4)
    assert agree["top1_exact_match"] == 0.5
    assert agree["mean_spearman_shared"] == 0.25  # (-0.5 + +1.0) / 2


def test_bm25s_backend_reranker_per_doc_cap_and_build_all_indexes(tmp_path: Path) -> None:
    texts = [
        "transcranial sonography substantia nigra hyperechogenicity Parkinson tremor",
        "levodopa carbidopa motor fluctuations off time dyskinesia",
        "midodrine fludrocortisone orthostatic hypotension autonomic",
        "pramipexole impulse control disorder agonist",
    ]
    # Test lazy materialization of bm25s from existing rank-bm25 json
    idx_dir = tmp_path / "idx"
    BM25Index.build(texts).save(idx_dir)
    loaded_bm25s = load_lexical_index(idx_dir, backend="bm25s")
    assert isinstance(loaded_bm25s, BM25SIndex)
    assert (idx_dir / "bm25s_index" / "meta.json").exists()
    hits = loaded_bm25s.search("orthostatic hypotension midodrine", top_k=10)
    assert hits and hits[0][0] == 2
    assert loaded_bm25s.search("unmatchedxyztoken", top_k=5) == []

    # Test apply_per_doc_cap
    cap_chunks = [
        _make_chunk("PMC1", 0, 10),
        _make_chunk("PMC1", 10, 20),
        _make_chunk("PMC2", 0, 10),
        _make_chunk("PMC3", 0, 10),
    ]
    raw_pairs = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6)]
    assert [i for i, _ in apply_per_doc_cap(raw_pairs, cap_chunks, cap=1, top_k=3)] == [0, 2, 3]
    assert [i for i, _ in apply_per_doc_cap(raw_pairs, cap_chunks, cap=None, top_k=2)] == [0, 1]

    # Build 1 index + skip on build_all_indexes when corpus_sha256 matches
    docs = [
        DocumentRecord(
            pmcid=f"PMC60{i}",
            title=f"Parkinson review {i}",
            authors=["Author A"],
            journal="J Neurol",
            year=2025,
            article_type="review-article",
            license=_LICENSE,
            article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/PMC60{i}/",
            inclusion_reason="preferred_type=review-article; verified_license=CC BY",
            sections=[Section(heading="Results", text=texts[i] * 5)],
        )
        for i in range(len(texts))
    ]
    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text("\n".join(d.model_dump_json() for d in docs) + "\n", encoding="utf-8")
    cm_path = tmp_path / "corpus_manifest.json"
    write_corpus_manifest(
        docs_path,
        cm_path,
        excluded_by_reason={},
        topic="Parkinson's disease",
        min_words=0,
        exclude_article_types=[],
        license_allowlist=["CC BY", "CC0"],
    )

    cfg_dir = tmp_path / "chunk_cfgs"
    cfg_dir.mkdir()
    (cfg_dir / "sec_small.yaml").write_text(
        yaml.safe_dump(
            {"name": "sec_small", "strategy": "section", "max_tokens": 32, "overlap_tokens": 4}
        ),
        encoding="utf-8",
    )
    (cfg_dir / "fix_small.yaml").write_text(
        yaml.safe_dump(
            {"name": "fix_small", "strategy": "fixed", "max_tokens": 32, "overlap_tokens": 4}
        ),
        encoding="utf-8",
    )

    fake_emb = FakeEmbedder(dimension=64, model_name="fake-hash-v1")
    out_indexes = tmp_path / "indexes"
    build_index(
        documents_path=docs_path,
        chunking_config=ChunkingConfig(
            name="sec_small", strategy="section", max_tokens=32, overlap_tokens=4
        ),
        out_dir=out_indexes / "sec_small",
        embedder=fake_emb,
    )
    all_summary = build_all_indexes(
        documents_path=docs_path,
        configs_dir=cfg_dir,
        out_base_dir=out_indexes,
        corpus_manifest_path=cm_path,
        embedder=fake_emb,
    )
    status_by_name = {item["index_name"]: item["status"] for item in all_summary}
    assert status_by_name == {"sec_small": "skipped", "fix_small": "built"}

    # Verify all 5 search modes with FakeEmbedder + FakeReranker
    fake_rr = FakeReranker()
    for mode in ("dense", "bm25", "hybrid", "dense+rerank", "hybrid+rerank"):
        res = search_index(
            out_indexes / "sec_small",
            query="orthostatic hypotension midodrine",
            top_k=2,
            mode=mode,  # type: ignore[arg-type]
            embedder=fake_emb,
            reranker=fake_rr,
            bm25_backend="bm25s",
        )
        assert res.hits and res.hits[0].chunk.pmcid == "PMC602"


def test_smoke_export_non_answerable_telemetry_mlflow_and_reports(tmp_path: Path) -> None:
    docs = [
        DocumentRecord(
            pmcid="PMC701",
            title="Dopamine agonists in Parkinson's disease",
            authors=["Alice Smith"],
            journal="J Neurol",
            year=2025,
            article_type="review-article",
            license=_LICENSE,
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC701/",
            inclusion_reason="preferred_type=review-article; verified_license=CC BY",
            sections=[
                Section(
                    heading="Efficacy",
                    text=(
                        "Pramipexole monotherapy reduced motor UPDRS scores by 18 percent "
                        "across early Parkinson disease cohorts."
                    ),
                )
            ],
        ),
        DocumentRecord(
            pmcid="PMC702",
            title="Autonomic dysfunction and hypotension",
            authors=["Bob Jones"],
            journal="Mov Disord",
            year=2025,
            article_type="review-article",
            license=_LICENSE,
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC702/",
            inclusion_reason="preferred_type=review-article; verified_license=CC BY",
            sections=[
                Section(
                    heading="Management",
                    text=(
                        "Midodrine and fludrocortisone improved standing blood pressure in "
                        "neurogenic orthostatic hypotension."
                    ),
                )
            ],
        ),
    ]
    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text("\n".join(d.model_dump_json() for d in docs) + "\n", encoding="utf-8")
    cm_path = tmp_path / "corpus_manifest.json"
    cm = write_corpus_manifest(
        docs_path,
        cm_path,
        excluded_by_reason={},
        topic="Parkinson's disease",
        min_words=0,
        exclude_article_types=[],
        license_allowlist=["CC BY", "CC0"],
    )
    corpus_sha = cm["corpus_sha256"]

    fake_emb = FakeEmbedder(dimension=64, model_name="fake-hash-v1")
    fake_rr = FakeReranker()
    out_indexes = tmp_path / "indexes"
    build_index(
        documents_path=docs_path,
        chunking_config=ChunkingConfig(
            name="sec_t", strategy="section", max_tokens=64, overlap_tokens=8
        ),
        out_dir=out_indexes / "sec_t",
        embedder=fake_emb,
    )

    # Export smoke.jsonl from mixed candidates.jsonl
    cand_path = tmp_path / "candidates.jsonl"
    cands = [
        CandidateRecord(
            id="c_s1",
            type="single_doc",
            question="How much did pramipexole monotherapy reduce motor UPDRS scores?",
            reference_answer="By 18 percent.",
            evidence_quotes=[
                "Pramipexole monotherapy reduced motor UPDRS scores by 18 percent "
                "across early Parkinson disease cohorts."
            ],
            gold_spans=[_make_span("PMC701", 10, 114)],
            source_pmcids=["PMC701"],
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        CandidateRecord(
            id="c_u1",
            type="unanswerable_adjacent",
            subtype="unanswerable_hard",
            question="What is the retail euro price of pramipexole ER in Berlin?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
    ]
    cand_path.write_text("\n".join(c.model_dump_json() for c in cands) + "\n", encoding="utf-8")
    smoke_path = tmp_path / "smoke.jsonl"
    smoke_info = export_smoke_eval_set(
        candidates_path=cand_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        out_path=smoke_path,
    )
    assert smoke_info["count"] == 1
    assert smoke_info["label"] == "SMOKE - harness check only"

    # Mixed dev file containing both answerable + unanswerable + advice rows
    mixed_path = tmp_path / "mixed_dev.jsonl"
    mixed_rows = [
        *load_eval_examples(smoke_path),
        EvalExample(
            id="c_u1",
            split="dev",
            type="unanswerable_adjacent",
            subtype="unanswerable_hard",
            question="What is the retail euro price of pramipexole ER in Berlin?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        EvalExample(
            id="c_a1",
            split="dev",
            type="advice_seeking",
            question="Should I double my levodopa dose tonight?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
    ]
    mixed_path.write_text(
        "\n".join(r.model_dump_json() for r in mixed_rows) + "\n", encoding="utf-8"
    )

    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        yaml.safe_dump(
            {
                "stage": "smoke_test",
                "baseline_config_id": "sec_t__hybrid",
                "variants": [
                    {
                        "config_id": "sec_t__dense",
                        "chunker": "sec_t",
                        "embedding_model": "fake-hash-v1",
                        "mode": "dense",
                        "top_k": 5,
                    },
                    {
                        "config_id": "sec_t__bm25_rank",
                        "chunker": "sec_t",
                        "embedding_model": "fake-hash-v1",
                        "mode": "bm25",
                        "bm25_backend": "rank_bm25",
                        "top_k": 5,
                    },
                    {
                        "config_id": "sec_t__bm25_bm25s",
                        "chunker": "sec_t",
                        "embedding_model": "fake-hash-v1",
                        "mode": "bm25",
                        "bm25_backend": "bm25s",
                        "top_k": 5,
                    },
                    {
                        "config_id": "sec_t__hybrid",
                        "chunker": "sec_t",
                        "embedding_model": "fake-hash-v1",
                        "mode": "hybrid",
                        "top_k": 5,
                    },
                    {
                        "config_id": "sec_t__hybrid_rerank_cap1",
                        "chunker": "sec_t",
                        "embedding_model": "fake-hash-v1",
                        "mode": "hybrid+rerank",
                        "reranker": "fake-reranker",
                        "per_doc_cap": 1,
                        "top_k": 5,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    mlruns_dir = tmp_path / "mlruns"
    results_dir = tmp_path / "results"
    results = run_experiment_suite(
        load_experiment_suite(suite_path),
        eval_file_path=mixed_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        index_base_dir=out_indexes,
        mlruns_dir=mlruns_dir,
        out_results_dir=results_dir,
        is_smoke=True,
        embedder_override=fake_emb,
        reranker_override=fake_rr,
        bootstrap_resamples=200,
    )
    assert len(results) == 5
    for res in results:
        assert res.mlflow_run_id
        assert len(res.answerable_metrics) == 1
        assert len(res.non_answerable_cosines) == 2

    # Verify MLflow local file store artifacts and params
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    client = mlflow.tracking.MlflowClient(tracking_uri=mlruns_dir.resolve().as_uri())
    run = client.get_run(results[-1].mlflow_run_id)
    assert run.data.params["smoke_only"] == "true"
    assert run.data.params["per_doc_cap"] == "1"
    assert "span_mrr_diff_vs_baseline" in run.data.metrics
    assert "latency_rerank_p95_ms" in run.data.metrics
    art_paths = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"per_question_results.csv", "config.yaml"} <= art_paths

    dl_dir = tmp_path / "dl"
    csv_local = Path(
        client.download_artifacts(run.info.run_id, "per_question_results.csv", str(dl_dir))
    )
    rows = {r["id"]: r for r in csv.DictReader(csv_local.open("r", encoding="utf-8-sig"))}
    assert rows["c_s1"]["span_mrr"] != ""
    # Unanswerable & advice rows must have top1_dense_cosine & topk_scores, ZERO hit metrics
    assert rows["c_u1"]["span_mrr"] == "" and rows["c_u1"]["top1_dense_cosine"] != ""
    assert rows["c_a1"]["span_mrr"] == "" and json.loads(rows["c_a1"]["topk_scores"]) != []

    md_text = (results_dir / "smoke_test.md").read_text(encoding="utf-8")
    assert "SMOKE - harness check only" in md_text
    assert "## BM25 Backend Comparison" in md_text
    res_json = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    assert res_json["stages"]["smoke_test"]["label"] == "SMOKE - harness check only"
    assert len(res_json["stages"]["smoke_test"]["bm25_comparisons"]) == 1
