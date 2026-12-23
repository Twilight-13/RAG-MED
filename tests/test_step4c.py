"""Offline unit tests for Step 4c paraphrase-aware hybrid stage selection and automation."""

from pathlib import Path

import pytest
from tests.test_step4b import _build_synthetic_workspace, _make_eval_rows

from evidence_desk.eval.experiments import (
    ConfigEvalResult,
    RetrievalVariantConfig,
    format_config_id,
    format_cpu_ms,
    select_stage_winner,
)
from evidence_desk.eval.retrieval_metrics import AnswerableQueryMetrics
from evidence_desk.eval.stages import run_staged_pipeline
from evidence_desk.retrieval.embeddings import FakeEmbedder
from evidence_desk.retrieval.reranker import FakeReranker


def _make_result(
    config_id: str,
    *,
    mode: str = "hybrid",
    bm25_backend: str = "bm25s",
    ablation_only: bool = False,
    reranker: str | None = None,
    per_query_mrr: list[float],
    total_p95_ms: float,
    index_bytes: int = 1000,
) -> ConfigEvalResult:
    cfg = RetrievalVariantConfig(
        config_id=config_id,
        chunker="section_256",
        mode=mode,  # type: ignore[arg-type]
        bm25_backend=bm25_backend,  # type: ignore[arg-type]
        reranker=reranker,
        ablation_only=ablation_only,
        top_k=10,
    )
    ans = {
        f"q{i}": AnswerableQueryMetrics(
            question_id=f"q{i}",
            question_type="single_doc",
            span_hit_at_1=1.0 if m == 1.0 else 0.0,
            span_hit_at_3=1.0 if m >= 1 / 3 else 0.0,
            span_hit_at_5=1.0 if m >= 0.2 else 0.0,
            span_hit_at_10=1.0 if m > 0.0 else 0.0,
            doc_hit_at_1=1.0 if m == 1.0 else 0.0,
            doc_hit_at_3=1.0 if m >= 1 / 3 else 0.0,
            doc_hit_at_5=1.0 if m >= 0.2 else 0.0,
            doc_hit_at_10=1.0 if m > 0.0 else 0.0,
            span_mrr=m,
            doc_mrr=m,
            ndcg_at_10=m,
            first_span_hit_rank=1 if m == 1.0 else None,
            first_doc_hit_rank=1 if m == 1.0 else None,
        )
        for i, m in enumerate(per_query_mrr)
    }
    mean_mrr = sum(per_query_mrr) / len(per_query_mrr)
    return ConfigEvalResult(
        stage="stage_b",
        split_name="dev",
        is_smoke=False,
        config=cfg,
        corpus_sha256="abc",
        eval_file_sha256="def",
        git_sha="000",
        git_dirty=False,
        chunk_config={},
        index_throughput={},
        answerable_metrics=ans,
        index_bytes=index_bytes,
        metric_summaries={
            "span_mrr": {"mean": round(mean_mrr, 4), "ci_low": 0.0, "ci_high": 1.0},
        },
        latency_summary={
            "embed": {"p50_ms": 1.0, "p95_ms": 1.5},
            "dense": {"p50_ms": 1.0, "p95_ms": 1.5},
            "bm25": {"p50_ms": 1.0, "p95_ms": 1.5},
            "fusion": {"p50_ms": 0.2, "p95_ms": 0.4},
            "rerank": {"p50_ms": 0.0, "p95_ms": 0.0},
            "total": {"p50_ms": total_p95_ms * 0.7, "p95_ms": total_p95_ms},
            "cpu": {"p50_ms": 0.0, "p95_ms": 10.0},
        },
    )


def test_config_id_omits_pool_for_non_rerank_and_cpu_format() -> None:
    non_rr = format_config_id(
        "section_256",
        "BAAI/bge-small-en-v1.5",
        "hybrid",
        rerank_pool_k=30,
        per_doc_cap=None,
        bm25_backend="bm25s",
    )
    assert "pool" not in non_rr
    assert non_rr == "section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s"

    rr = format_config_id(
        "section_256",
        "BAAI/bge-small-en-v1.5",
        "hybrid+rerank",
        reranker="jinaai/jina-reranker-v1-tiny-en",
        rerank_pool_k=20,
        per_doc_cap=2,
        bm25_backend="bm25s",
    )
    assert "pool20" in rr
    assert "cap2" in rr

    assert format_cpu_ms(0.0) == "n/a (below timer resolution)"
    assert format_cpu_ms(15.99) == "n/a (below timer resolution)"
    assert format_cpu_ms(16.0) == "16.00"


def test_ablation_configs_including_bm25_only_cannot_win() -> None:
    bm25_perfect = _make_result(
        "bm25_only",
        mode="bm25",
        per_query_mrr=[1.0] * 10,
        total_p95_ms=0.3,
        index_bytes=100,
    )
    dense_perfect = _make_result(
        "dense_only",
        mode="dense",
        per_query_mrr=[1.0] * 10,
        total_p95_ms=5.0,
        index_bytes=100,
    )
    dense_rr_perfect = _make_result(
        "dense_rr",
        mode="dense+rerank",
        reranker="jinaai/jina-reranker-v1-tiny-en",
        per_query_mrr=[1.0] * 10,
        total_p95_ms=50.0,
        index_bytes=100,
    )
    hybrid_rank_ablation = _make_result(
        "hybrid_rank_ablation",
        mode="hybrid",
        bm25_backend="rank_bm25",
        ablation_only=True,
        per_query_mrr=[0.9] * 10,
        total_p95_ms=10.0,
        index_bytes=100,
    )
    hybrid_prod = _make_result(
        "hybrid_bm25s",
        mode="hybrid",
        bm25_backend="bm25s",
        per_query_mrr=[0.6] * 10,
        total_p95_ms=12.0,
        index_bytes=5000,
    )

    trace = select_stage_winner(
        [bm25_perfect, dense_perfect, dense_rr_perfect, hybrid_rank_ablation, hybrid_prod],
        bootstrap_resamples=500,
    )
    assert trace.winner_config_id == "hybrid_bm25s"
    assert set(trace.non_selectable_config_ids) == {
        "bm25_only",
        "dense_only",
        "dense_rr",
        "hybrid_rank_ablation",
    }


def test_paraphrase_failure_excludes_config_from_within_noise() -> None:
    orig_peak = _make_result(
        "hybrid_robust",
        per_query_mrr=[0.7] * 10,
        total_p95_ms=80.0,
        index_bytes=5000,
    )
    para_peak = _make_result(
        "hybrid_robust",
        per_query_mrr=[0.7] * 10,
        total_p95_ms=80.0,
        index_bytes=5000,
    )
    # Matches peak on original, but collapses on paraphrased set despite lower latency
    orig_fragile = _make_result(
        "hybrid_fragile",
        per_query_mrr=[0.7] * 10,
        total_p95_ms=5.0,
        index_bytes=1000,
    )
    para_fragile = _make_result(
        "hybrid_fragile",
        per_query_mrr=[0.1] * 10,
        total_p95_ms=5.0,
        index_bytes=1000,
    )

    trace = select_stage_winner(
        [orig_peak, orig_fragile],
        paraphrased_results=[para_peak, para_fragile],
        bootstrap_resamples=500,
    )
    assert trace.paraphrased_used is True
    assert trace.best_mrr_config_id == "hybrid_robust"
    assert "hybrid_fragile" not in trace.within_noise_config_ids
    assert trace.winner_config_id == "hybrid_robust"
    frag_row = next(r for r in trace.rows if r["config_id"] == "hybrid_fragile")
    assert frag_row["within_noise_orig"] is True
    assert frag_row["within_noise_para"] is False
    assert frag_row["status_reason"] == "below_peak_para"


def test_latency_tolerance_under_100ms_ties_and_prefers_smaller_index() -> None:
    # Both within noise; 15ms vs 105ms => diff 90ms (<100ms) => TIED on latency!
    # Smaller index footprint (2000 vs 6000) wins despite slower 105ms p95.
    fast_big = _make_result(
        "hybrid_fast_big",
        per_query_mrr=[0.6] * 10,
        total_p95_ms=15.0,
        index_bytes=6000,
    )
    tied_small = _make_result(
        "hybrid_tied_small",
        per_query_mrr=[0.6] * 10,
        total_p95_ms=105.0,
        index_bytes=2000,
    )
    # 130ms (> 15 + 100 = 115ms) => NOT tied on latency, even with tiny index.
    slow_tiny = _make_result(
        "hybrid_slow_tiny",
        per_query_mrr=[0.6] * 10,
        total_p95_ms=130.0,
        index_bytes=500,
    )

    trace = select_stage_winner(
        [fast_big, tied_small, slow_tiny],
        latency_tolerance_ms=100.0,
        bootstrap_resamples=500,
    )
    assert set(trace.latency_tied_config_ids) == {"hybrid_fast_big", "hybrid_tied_small"}
    assert "hybrid_slow_tiny" not in trace.latency_tied_config_ids
    assert trace.winner_config_id == "hybrid_tied_small"


def test_reranker_wins_only_when_ci_excludes_zero_on_both_sets() -> None:
    # Case 1: Reranker beats hybrid clearly on orig, but overlaps 0 on paraphrased -> FAILS gate!
    orig_h = _make_result("hybrid_base", per_query_mrr=[0.4] * 10, total_p95_ms=12.0)
    para_h = _make_result("hybrid_base", per_query_mrr=[0.5] * 10, total_p95_ms=12.0)

    orig_rr_partial = _make_result(
        "hybrid_rr_partial",
        mode="hybrid+rerank",
        reranker="jinaai/jina-reranker-v1-tiny-en",
        per_query_mrr=[0.9] * 10,
        total_p95_ms=1000.0,
    )
    para_rr_partial = _make_result(
        "hybrid_rr_partial",
        mode="hybrid+rerank",
        reranker="jinaai/jina-reranker-v1-tiny-en",
        # Mixed +0.1 / -0.1 => CI includes 0 on paraphrased set!
        per_query_mrr=[0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.6, 0.4],
        total_p95_ms=1000.0,
    )

    trace_fail = select_stage_winner(
        [orig_h, orig_rr_partial],
        paraphrased_results=[para_h, para_rr_partial],
        bootstrap_resamples=500,
    )
    assert trace_fail.reranker_gate_failed_ids == ["hybrid_rr_partial"]
    assert trace_fail.winner_config_id == "hybrid_base"

    # Case 2: Reranker strictly beats hybrid on BOTH original and paraphrased -> WINS!
    orig_rr_win = _make_result(
        "hybrid_rr_win",
        mode="hybrid+rerank",
        reranker="jinaai/jina-reranker-v1-tiny-en",
        per_query_mrr=[0.9] * 10,
        total_p95_ms=1000.0,
    )
    para_rr_win = _make_result(
        "hybrid_rr_win",
        mode="hybrid+rerank",
        reranker="jinaai/jina-reranker-v1-tiny-en",
        per_query_mrr=[0.9] * 10,
        total_p95_ms=1000.0,
    )

    trace_win = select_stage_winner(
        [orig_h, orig_rr_win],
        paraphrased_results=[para_h, para_rr_win],
        bootstrap_resamples=500,
    )
    assert trace_win.reranker_gate_failed_ids == []
    assert trace_win.winner_config_id == "hybrid_rr_win"


def test_real_run_requires_paraphrased_file_and_stage_c_resume_build_missing(
    tmp_path: Path,
) -> None:
    docs_path, cm_path, cfg_dir, index_base, corpus_sha = _build_synthetic_workspace(tmp_path)
    dev_path = tmp_path / "dev.jsonl"
    rows = _make_eval_rows(corpus_sha, split="dev")
    dev_path.write_text("\n".join(r.model_dump_json() for r in rows) + "\n", encoding="utf-8")

    # 1) Real run fails fast if dev_paraphrased.jsonl is missing
    with pytest.raises(FileNotFoundError, match="eval-paraphrase"):
        run_staged_pipeline(
            eval_file_path=dev_path,
            corpus_manifest_path=cm_path,
            documents_path=docs_path,
            chunking_configs_dir=cfg_dir,
            index_base_dir=index_base,
            mlruns_dir=tmp_path / "mlruns",
            out_results_dir=tmp_path / "results",
            selected_yaml_path=tmp_path / "selected.yaml",
            is_smoke=False,
        )

    para_path = tmp_path / "dev_paraphrased.jsonl"
    para_path.write_text("\n".join(r.model_dump_json() for r in rows) + "\n", encoding="utf-8")

    fake_emb = FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5")
    fake_rr = FakeReranker()
    results_dir = tmp_path / "results"
    selected_yaml = tmp_path / "selected.yaml"

    # 2) Without --build-missing, Stage C fails fast with exact build-index command
    with pytest.raises(FileNotFoundError, match="build-index"):
        run_staged_pipeline(
            eval_file_path=dev_path,
            paraphrased_file_path=para_path,
            corpus_manifest_path=cm_path,
            documents_path=docs_path,
            chunking_configs_dir=cfg_dir,
            index_base_dir=index_base,
            mlruns_dir=tmp_path / "mlruns",
            out_results_dir=results_dir,
            selected_yaml_path=selected_yaml,
            is_smoke=False,
            build_missing=False,
            bootstrap_resamples=100,
            embedder_override=fake_emb,
            reranker_override=fake_rr,
        )

    # 3) Re-run with --build-missing resumes stage_a, stage_b_pre, stage_b & builds Stage C index!
    sum_build = run_staged_pipeline(
        eval_file_path=dev_path,
        paraphrased_file_path=para_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        chunking_configs_dir=cfg_dir,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=results_dir,
        selected_yaml_path=selected_yaml,
        is_smoke=False,
        build_missing=True,
        bootstrap_resamples=100,
        embedder_override=fake_emb,
        reranker_override=fake_rr,
    )
    assert sum_build.skipped_stages == ["stage_a", "stage_b_pre", "stage_b"]
    assert len(sum_build.built_indexes) == 1
    assert sum_build.built_indexes[0].endswith("__minilm_l6")
    assert (index_base / sum_build.built_indexes[0] / "manifest.json").exists()

    # 4) Subsequent full run skips all 4 stages cleanly
    sum_resume = run_staged_pipeline(
        eval_file_path=dev_path,
        paraphrased_file_path=para_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        chunking_configs_dir=cfg_dir,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=results_dir,
        selected_yaml_path=selected_yaml,
        is_smoke=False,
        build_missing=False,
        bootstrap_resamples=100,
        embedder_override=fake_emb,
        reranker_override=fake_rr,
    )
    assert sum_resume.skipped_stages == ["stage_a", "stage_b_pre", "stage_b", "stage_c"]

    # 5) --rerun-stage stage_c skips A/Pre-B/B and forces C
    sum_rerun_c = run_staged_pipeline(
        eval_file_path=dev_path,
        paraphrased_file_path=para_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        chunking_configs_dir=cfg_dir,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=results_dir,
        selected_yaml_path=selected_yaml,
        is_smoke=False,
        rerun_stage="stage_c",
        bootstrap_resamples=100,
        embedder_override=fake_emb,
        reranker_override=fake_rr,
    )
    assert sum_rerun_c.skipped_stages == ["stage_a", "stage_b_pre", "stage_b"]
