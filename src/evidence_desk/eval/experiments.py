"""Config-driven retrieval experiment runner, MLflow logger, and static report writer."""

import csv
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from evidence_desk.eval.models import EvalExample
from evidence_desk.eval.retrieval_metrics import (
    AnswerableQueryMetrics,
    bootstrap_confidence_interval,
    compute_rank_agreement,
    evaluate_answerable_query,
    paired_bootstrap_difference,
    summarize_latencies,
)
from evidence_desk.eval.smoke import load_eval_examples
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest
from evidence_desk.retrieval.bm25_index import BM25Backend, normalize_bm25_backend
from evidence_desk.retrieval.embeddings import DEFAULT_EMBED_MODEL, Embedder, FastEmbedder
from evidence_desk.retrieval.index_io import (
    DEFAULT_FUSION_POOL_K,
    DEFAULT_RERANK_POOL_K,
    SearchMode,
    _get_git_info,
    load_search_index,
)
from evidence_desk.retrieval.reranker import DEFAULT_RERANK_MODEL, FastEmbedReranker, Reranker
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

PRIMARY_METRIC_KEYS: tuple[str, ...] = (
    "span_hit_at_1",
    "span_hit_at_3",
    "span_hit_at_5",
    "span_hit_at_10",
    "doc_hit_at_1",
    "doc_hit_at_3",
    "doc_hit_at_5",
    "doc_hit_at_10",
    "span_mrr",
    "doc_mrr",
    "ndcg_at_10",
)


SELECTABLE_MODES: frozenset[str] = frozenset({"hybrid", "hybrid+rerank"})
LATENCY_TIE_TOLERANCE_MS: float = 100.0
CPU_TIMER_MIN_MS: float = 16.0
SELECTION_VERSION: str = "4c"


def format_cpu_ms(ms: float) -> str:
    """Format CPU time in ms, suppressing sub-quantum Windows timer noise."""
    if ms < CPU_TIMER_MIN_MS:
        return "n/a (below timer resolution)"
    return f"{ms:.2f}"


class RetrievalVariantConfig(BaseModel):
    """Single retrieval variant configuration evaluated by the harness."""

    config_id: str
    chunker: str
    index_ref: str | None = None
    embedding_model: str = DEFAULT_EMBED_MODEL
    mode: SearchMode
    reranker: str | None = None
    per_doc_cap: int | None = Field(default=None, ge=1)
    bm25_backend: BM25Backend = "rank_bm25"
    top_k: int = Field(default=10, ge=1)
    fusion_pool_k: int = Field(default=DEFAULT_FUSION_POOL_K, ge=1)
    rerank_pool_k: int = Field(default=DEFAULT_RERANK_POOL_K, ge=1)
    rrf_k: int = Field(default=60, ge=0)
    ablation_only: bool = False

    def resolved_index_ref(self) -> str:
        return self.index_ref or self.chunker


def is_config_selectable(config: RetrievalVariantConfig) -> bool:
    """Return True only for selectable production hybrid / hybrid+rerank configs."""
    return config.mode in SELECTABLE_MODES and not config.ablation_only


class ExperimentSuiteConfig(BaseModel):
    """YAML suite specifying stage, baseline config_id, and list of variants."""

    stage: str
    baseline_config_id: str
    variants: list[RetrievalVariantConfig] = Field(min_length=1)


def load_experiment_suite(path: Path) -> ExperimentSuiteConfig:
    """Load an experiment suite YAML configuration."""
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return ExperimentSuiteConfig.model_validate(raw)


def format_config_id(
    chunker: str,
    embedding_model: str,
    mode: SearchMode,
    *,
    reranker: str | None = None,
    rerank_pool_k: int | None = None,
    per_doc_cap: int | None = None,
    bm25_backend: BM25Backend = "bm25s",
) -> str:
    """Build deterministic config ID; omit pool segment for non-rerank modes."""
    emb_slug = embedding_model.split("/")[-1].lower()
    rr_slug = reranker.split("/")[-1].lower() if reranker else "none"
    cap_slug = f"cap{per_doc_cap}" if per_doc_cap is not None else "cap_none"
    bm25_slug = normalize_bm25_backend(bm25_backend)
    if "rerank" in mode:
        pool_val = rerank_pool_k if rerank_pool_k is not None else DEFAULT_RERANK_POOL_K
        return f"{chunker}__{emb_slug}__{mode}__{rr_slug}__pool{pool_val}__{cap_slug}__{bm25_slug}"
    return f"{chunker}__{emb_slug}__{mode}__{rr_slug}__{cap_slug}__{bm25_slug}"


@dataclass(frozen=True)
class StageSelectionTrace:
    """Audit record for Step 4c paraphrase-aware hybrid stage selection."""

    rule: str
    best_mrr_config_id: str
    within_noise_config_ids: list[str]
    winner_config_id: str
    runner_up_config_id: str
    rows: list[dict[str, Any]]
    latency_tolerance_ms: float = LATENCY_TIE_TOLERANCE_MS
    paraphrased_used: bool = False
    non_selectable_config_ids: list[str] = field(default_factory=list)
    reranker_gate_failed_ids: list[str] = field(default_factory=list)
    latency_tied_config_ids: list[str] = field(default_factory=list)


@dataclass
class ConfigEvalResult:
    """Complete evaluation outcome for one RetrievalVariantConfig on one eval split."""

    stage: str
    split_name: str
    is_smoke: bool
    config: RetrievalVariantConfig
    corpus_sha256: str
    eval_file_sha256: str
    git_sha: str
    git_dirty: bool
    chunk_config: dict[str, Any]
    index_throughput: dict[str, Any]
    answerable_metrics: dict[str, AnswerableQueryMetrics]
    index_bytes: int = 0
    metric_summaries: dict[str, dict[str, float]] = field(default_factory=dict)
    paired_diffs: dict[str, dict[str, float]] = field(default_factory=dict)
    paired_diffs_vs_best: dict[str, dict[str, float]] = field(default_factory=dict)
    latency_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    per_query_rows: list[dict[str, Any]] = field(default_factory=list)
    bm25_rankings: list[list[str]] = field(default_factory=list)
    non_answerable_cosines: list[float] = field(default_factory=list)
    extra_spans_yes: int = 0
    extra_spans_partial: int = 0
    mlflow_run_id: str | None = None


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metric_array(
    metrics_by_id: dict[str, AnswerableQueryMetrics],
    ordered_ids: Sequence[str],
    field_name: str,
) -> list[float]:
    vals: list[float] = []
    for qid in ordered_ids:
        v = getattr(metrics_by_id[qid], field_name)
        if v is not None:
            vals.append(float(v))
    return vals


def evaluate_retrieval_config(
    config: RetrievalVariantConfig,
    *,
    examples: Sequence[EvalExample],
    eval_file_path: Path,
    stage: str,
    corpus_sha256: str,
    split_name: str = "dev",
    is_smoke: bool = False,
    index_base_dir: Path = Path("data/indexes"),
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> ConfigEvalResult:
    """Evaluate one RetrievalVariantConfig on ``examples`` with warm uncached latency tracking."""
    idx_ref = config.resolved_index_ref()
    explicit_dir = index_base_dir / idx_ref if not Path(idx_ref).exists() else Path(idx_ref)
    norm_backend = normalize_bm25_backend(config.bm25_backend)

    active_reranker = reranker
    if active_reranker is None and config.mode in {"dense+rerank", "hybrid+rerank"}:
        active_reranker = FastEmbedReranker(model_name=config.reranker or DEFAULT_RERANK_MODEL)

    has_non_answerable = any(ex.type not in {"single_doc", "multi_doc"} for ex in examples)
    loaded = load_search_index(
        explicit_dir,
        mode=config.mode,
        bm25_backend=norm_backend,
        embedder=embedder,
        reranker=active_reranker,
        rerank_model=config.reranker,
        warm=True,
        need_dense_for_telemetry=has_non_answerable,
    )

    manifest_model = loaded.manifest.get("model_name")
    if manifest_model and config.embedding_model != manifest_model:
        raise ValueError(
            f"Config '{config.config_id}' expects embedding_model={config.embedding_model!r}, "
            f"but index '{explicit_dir}' was built with {manifest_model!r}"
        )

    git_sha, git_dirty = _get_git_info()
    eval_sha = _file_sha256(eval_file_path)

    answerable_metrics: dict[str, AnswerableQueryMetrics] = {}
    answerable_timings: list[dict[str, float]] = []
    per_query_rows: list[dict[str, Any]] = []
    bm25_rankings: list[list[str]] = []
    non_answerable_cosines: list[float] = []
    extra_spans_yes = 0
    extra_spans_partial = 0

    for ex in examples:
        if ex.corpus_sha256 != corpus_sha256:
            raise ValueError(
                f"Eval example {ex.id} corpus_sha256 mismatch with frozen corpus manifest"
            )
        is_answerable = ex.type in {"single_doc", "multi_doc"}
        if is_answerable:
            extra_spans_yes += sum(1 for sp in ex.extra_gold_spans if sp.pool_label == "yes")
            extra_spans_partial += sum(
                1 for sp in ex.extra_gold_spans if sp.pool_label == "partial"
            )
        search_res = loaded.search(
            ex.question,
            top_k=config.top_k,
            mode=config.mode,
            rrf_k=config.rrf_k,
            fusion_pool_k=config.fusion_pool_k,
            rerank_pool_k=config.rerank_pool_k,
            per_doc_cap=config.per_doc_cap,
            return_dense_top1=(not is_answerable),
            include_load_in_total=False,
        )
        retrieved_chunks = [h.chunk for h in search_res.hits]
        chunk_ids = [h.chunk.chunk_id for h in search_res.hits]
        pmcids = [h.chunk.pmcid for h in search_res.hits]
        scores = [round(float(h.score), 6) for h in search_res.hits]

        if is_answerable:
            qm = evaluate_answerable_query(ex, retrieved_chunks, k_eval=min(10, config.top_k))
            answerable_metrics[ex.id] = qm
            answerable_timings.append(search_res.timings_ms)
            bm25_rankings.append(chunk_ids)
            per_query_rows.append(
                {
                    "id": ex.id,
                    "type": ex.type,
                    "subtype": ex.subtype,
                    "question": ex.question,
                    "retrieved_chunk_ids": ";".join(chunk_ids),
                    "retrieved_pmcids": ";".join(pmcids),
                    "topk_scores": json.dumps(scores),
                    "top1_dense_cosine": (
                        ""
                        if search_res.top1_dense_cosine is None
                        else round(search_res.top1_dense_cosine, 6)
                    ),
                    "first_span_hit_rank": (
                        "" if qm.first_span_hit_rank is None else qm.first_span_hit_rank
                    ),
                    "first_doc_hit_rank": (
                        "" if qm.first_doc_hit_rank is None else qm.first_doc_hit_rank
                    ),
                    "span_hit_at_1": qm.span_hit_at_1,
                    "span_hit_at_3": qm.span_hit_at_3,
                    "span_hit_at_5": qm.span_hit_at_5,
                    "span_hit_at_10": qm.span_hit_at_10,
                    "doc_hit_at_1": qm.doc_hit_at_1,
                    "doc_hit_at_3": qm.doc_hit_at_3,
                    "doc_hit_at_5": qm.doc_hit_at_5,
                    "doc_hit_at_10": qm.doc_hit_at_10,
                    "span_mrr": round(qm.span_mrr, 6),
                    "doc_mrr": round(qm.doc_mrr, 6),
                    "ndcg_at_10": round(qm.ndcg_at_10, 6),
                    "multi_doc_any_hit_at_10": (
                        "" if qm.multi_doc_any_hit_at_10 is None else qm.multi_doc_any_hit_at_10
                    ),
                    "multi_doc_all_docs_at_10": (
                        "" if qm.multi_doc_all_docs_at_10 is None else qm.multi_doc_all_docs_at_10
                    ),
                    "multi_doc_doc_recall_at_10": (
                        ""
                        if qm.multi_doc_doc_recall_at_10 is None
                        else round(qm.multi_doc_doc_recall_at_10, 6)
                    ),
                    "embed_ms": search_res.timings_ms["embed_ms"],
                    "dense_ms": search_res.timings_ms["dense_ms"],
                    "bm25_ms": search_res.timings_ms["bm25_ms"],
                    "fusion_ms": search_res.timings_ms["fusion_ms"],
                    "rerank_ms": search_res.timings_ms["rerank_ms"],
                    "total_ms": search_res.timings_ms["total_ms"],
                    "cpu_ms": search_res.timings_ms.get("cpu_ms", 0.0),
                }
            )
        else:
            # No hit metrics on unanswerable / advice rows; log cosine + score list only
            if search_res.top1_dense_cosine is not None:
                non_answerable_cosines.append(float(search_res.top1_dense_cosine))
            per_query_rows.append(
                {
                    "id": ex.id,
                    "type": ex.type,
                    "subtype": ex.subtype,
                    "question": ex.question,
                    "retrieved_chunk_ids": ";".join(chunk_ids),
                    "retrieved_pmcids": ";".join(pmcids),
                    "topk_scores": json.dumps(scores),
                    "top1_dense_cosine": (
                        ""
                        if search_res.top1_dense_cosine is None
                        else round(search_res.top1_dense_cosine, 6)
                    ),
                    "first_span_hit_rank": "",
                    "first_doc_hit_rank": "",
                    "span_hit_at_1": "",
                    "span_hit_at_3": "",
                    "span_hit_at_5": "",
                    "span_hit_at_10": "",
                    "doc_hit_at_1": "",
                    "doc_hit_at_3": "",
                    "doc_hit_at_5": "",
                    "doc_hit_at_10": "",
                    "span_mrr": "",
                    "doc_mrr": "",
                    "ndcg_at_10": "",
                    "multi_doc_any_hit_at_10": "",
                    "multi_doc_all_docs_at_10": "",
                    "multi_doc_doc_recall_at_10": "",
                    "embed_ms": search_res.timings_ms["embed_ms"],
                    "dense_ms": search_res.timings_ms["dense_ms"],
                    "bm25_ms": search_res.timings_ms["bm25_ms"],
                    "fusion_ms": search_res.timings_ms["fusion_ms"],
                    "rerank_ms": search_res.timings_ms["rerank_ms"],
                    "total_ms": search_res.timings_ms["total_ms"],
                    "cpu_ms": search_res.timings_ms.get("cpu_ms", 0.0),
                }
            )

    ordered_ans_ids = sorted(answerable_metrics.keys())
    metric_summaries: dict[str, dict[str, float]] = {}
    for metric_key in PRIMARY_METRIC_KEYS:
        vals = _metric_array(answerable_metrics, ordered_ans_ids, metric_key)
        mean_v, ci_lo, ci_hi = bootstrap_confidence_interval(
            vals, n_resamples=bootstrap_resamples, seed=seed
        )
        metric_summaries[metric_key] = {
            "mean": round(mean_v, 4),
            "ci_low": round(ci_lo, 4),
            "ci_high": round(ci_hi, 4),
        }

    multi_ids = [
        qid for qid in ordered_ans_ids if answerable_metrics[qid].question_type == "multi_doc"
    ]
    for multi_key in (
        "multi_doc_any_hit_at_10",
        "multi_doc_all_docs_at_10",
        "multi_doc_doc_recall_at_10",
    ):
        if multi_ids:
            vals = _metric_array(answerable_metrics, multi_ids, multi_key)
            mean_v, ci_lo, ci_hi = bootstrap_confidence_interval(
                vals, n_resamples=bootstrap_resamples, seed=seed
            )
            metric_summaries[multi_key] = {
                "mean": round(mean_v, 4),
                "ci_low": round(ci_lo, 4),
                "ci_high": round(ci_hi, 4),
            }

    latency_summary = summarize_latencies(answerable_timings)
    file_sizes = dict(loaded.manifest.get("file_sizes_bytes", {}))
    index_bytes = int(file_sizes.get("total_bytes", 0))
    if index_bytes <= 0 and explicit_dir.exists():
        index_bytes = sum(p.stat().st_size for p in explicit_dir.rglob("*") if p.is_file())
    return ConfigEvalResult(
        stage=stage,
        split_name=split_name,
        is_smoke=is_smoke,
        config=config,
        corpus_sha256=corpus_sha256,
        eval_file_sha256=eval_sha,
        git_sha=git_sha,
        git_dirty=git_dirty,
        chunk_config=dict(loaded.manifest.get("chunking_config", {})),
        index_throughput=dict(loaded.manifest.get("throughput", {})),
        answerable_metrics=answerable_metrics,
        index_bytes=index_bytes,
        metric_summaries=metric_summaries,
        latency_summary=latency_summary,
        per_query_rows=per_query_rows,
        bm25_rankings=bm25_rankings,
        non_answerable_cosines=non_answerable_cosines,
        extra_spans_yes=extra_spans_yes,
        extra_spans_partial=extra_spans_partial,
    )


def attach_paired_differences(
    results: Sequence[ConfigEvalResult],
    baseline_config_id: str,
    *,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> ConfigEvalResult:
    """Attach paired bootstrap (config - baseline) CIs across every metric for all configs."""
    baseline = next((r for r in results if r.config.config_id == baseline_config_id), results[0])
    ordered_ids = sorted(baseline.answerable_metrics.keys())
    multi_ids = [
        qid for qid in ordered_ids if baseline.answerable_metrics[qid].question_type == "multi_doc"
    ]

    for res in results:
        diffs: dict[str, dict[str, float]] = {}
        for metric_key in PRIMARY_METRIC_KEYS:
            cand_vals = _metric_array(res.answerable_metrics, ordered_ids, metric_key)
            base_vals = _metric_array(baseline.answerable_metrics, ordered_ids, metric_key)
            d_mean, d_lo, d_hi = paired_bootstrap_difference(
                cand_vals, base_vals, n_resamples=bootstrap_resamples, seed=seed
            )
            diffs[metric_key] = {
                "diff_mean": round(d_mean, 4),
                "ci_low": round(d_lo, 4),
                "ci_high": round(d_hi, 4),
            }
        if multi_ids:
            for multi_key in (
                "multi_doc_any_hit_at_10",
                "multi_doc_all_docs_at_10",
                "multi_doc_doc_recall_at_10",
            ):
                cand_vals = _metric_array(res.answerable_metrics, multi_ids, multi_key)
                base_vals = _metric_array(baseline.answerable_metrics, multi_ids, multi_key)
                d_mean, d_lo, d_hi = paired_bootstrap_difference(
                    cand_vals, base_vals, n_resamples=bootstrap_resamples, seed=seed
                )
                diffs[multi_key] = {
                    "diff_mean": round(d_mean, 4),
                    "ci_low": round(d_lo, 4),
                    "ci_high": round(d_hi, 4),
                }
        res.paired_diffs = diffs
    return baseline


def log_result_to_mlflow(
    result: ConfigEvalResult,
    *,
    mlruns_dir: Path,
    experiment_name: str = "evidence-desk-retrieval",
) -> str:
    """Log one (stage, config, split) evaluation run to the local MLflow file store."""
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    mlflow.set_experiment(experiment_name)

    run_name = f"{result.stage}__{result.config.config_id}__{result.split_name}"
    with mlflow.start_run(run_name=run_name) as run:
        params: dict[str, str] = {
            "stage": result.stage,
            "config_id": result.config.config_id,
            "split": result.split_name,
            "smoke_only": str(result.is_smoke).lower(),
            "chunking": result.config.chunker,
            "chunk_strategy": str(result.chunk_config.get("strategy", "")),
            "max_tokens": str(result.chunk_config.get("max_tokens", "")),
            "overlap_tokens": str(result.chunk_config.get("overlap_tokens", "")),
            "prepend_header": str(result.chunk_config.get("prepend_header", "")).lower(),
            "embedding_model": result.config.embedding_model,
            "mode": result.config.mode,
            "reranker": result.config.reranker or "none",
            "per_doc_cap": (
                "none" if result.config.per_doc_cap is None else str(result.config.per_doc_cap)
            ),
            "bm25_backend": result.config.bm25_backend,
            "top_k": str(result.config.top_k),
            "fusion_pool_k": str(result.config.fusion_pool_k),
            "rerank_pool_k": str(result.config.rerank_pool_k),
            "rrf_k": str(result.config.rrf_k),
            "corpus_sha256": result.corpus_sha256,
            "eval_file_sha256": result.eval_file_sha256,
            "git_sha": result.git_sha,
            "git_dirty": str(result.git_dirty).lower(),
        }
        mlflow.log_params(params)

        metrics: dict[str, float] = {
            "eval_total_queries": float(len(result.per_query_rows)),
            "answerable_queries": float(len(result.answerable_metrics)),
            "non_answerable_queries": float(
                len(result.per_query_rows) - len(result.answerable_metrics)
            ),
        }
        for key, stats in result.metric_summaries.items():
            metrics[key] = float(stats["mean"])
            metrics[f"{key}_ci_low"] = float(stats["ci_low"])
            metrics[f"{key}_ci_high"] = float(stats["ci_high"])
        for key, dstats in result.paired_diffs.items():
            metrics[f"{key}_diff_vs_baseline"] = float(dstats["diff_mean"])
            metrics[f"{key}_diff_ci_low"] = float(dstats["ci_low"])
            metrics[f"{key}_diff_ci_high"] = float(dstats["ci_high"])
        for st, lstats in result.latency_summary.items():
            metrics[f"latency_{st}_p50_ms"] = float(lstats["p50_ms"])
            metrics[f"latency_{st}_p95_ms"] = float(lstats["p95_ms"])
        if result.index_throughput:
            if "chunks_per_sec" in result.index_throughput:
                metrics["throughput_chunks_per_s"] = float(
                    result.index_throughput["chunks_per_sec"]
                )
            if "tokens_per_sec" in result.index_throughput:
                metrics["throughput_tokens_per_s"] = float(
                    result.index_throughput["tokens_per_sec"]
                )
        mlflow.log_metrics(metrics)

        if result.is_smoke:
            mlflow.set_tag("smoke_notice", "SMOKE - harness check only")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            csv_path = tmp_root / "per_question_results.csv"
            if result.per_query_rows:
                fieldnames = list(result.per_query_rows[0].keys())
                with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(result.per_query_rows)
                mlflow.log_artifact(str(csv_path))

            cfg_yaml = tmp_root / "config.yaml"
            cfg_yaml.write_text(
                yaml.safe_dump(
                    {
                        "stage": result.stage,
                        "split": result.split_name,
                        "smoke_only": result.is_smoke,
                        **result.config.model_dump(),
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(cfg_yaml))

        result.mlflow_run_id = run.info.run_id
        return run.info.run_id


def _compute_bm25_comparisons(results: Sequence[ConfigEvalResult]) -> list[dict[str, Any]]:
    by_group: dict[tuple[str, str, str, str, int, int], dict[str, ConfigEvalResult]] = {}
    for res in results:
        if res.config.mode in {"bm25", "hybrid"}:
            key = (
                res.config.chunker,
                res.config.embedding_model,
                res.config.mode,
                res.config.reranker or "none",
                res.config.rerank_pool_k if "rerank" in res.config.mode else -1,
                res.config.per_doc_cap if res.config.per_doc_cap is not None else -1,
            )
            by_group.setdefault(key, {})[res.config.bm25_backend] = res

    comparisons: list[dict[str, Any]] = []
    for (chunker, _emb, mode, _rr, _pool, _cap), pair_map in sorted(by_group.items()):
        if "rank_bm25" in pair_map and "bm25s" in pair_map:
            r_old = pair_map["rank_bm25"]
            r_new = pair_map["bm25s"]
            agreement = compute_rank_agreement(
                r_old.bm25_rankings, r_new.bm25_rankings, top_k=r_old.config.top_k
            )
            lat_key = "bm25" if mode == "bm25" else "total"
            comparisons.append(
                {
                    "chunker": chunker,
                    "mode": mode,
                    "rank_bm25_p50_ms": r_old.latency_summary[lat_key]["p50_ms"],
                    "rank_bm25_p95_ms": r_old.latency_summary[lat_key]["p95_ms"],
                    "bm25s_p50_ms": r_new.latency_summary[lat_key]["p50_ms"],
                    "bm25s_p95_ms": r_new.latency_summary[lat_key]["p95_ms"],
                    **agreement,
                }
            )
    return comparisons


def _compute_rerank_pool_costs(results: Sequence[ConfigEvalResult]) -> list[dict[str, Any]]:
    """Measure extra total/rerank latency per rerank_pool_k against non-reranked counterpart."""
    baselines: dict[tuple[str, str, str, int | None, str], ConfigEvalResult] = {}
    for res in results:
        if res.config.mode in {"dense", "hybrid"}:
            key = (
                res.config.chunker,
                res.config.embedding_model,
                res.config.mode,
                res.config.per_doc_cap,
                res.config.bm25_backend,
            )
            baselines[key] = res

    rows: list[dict[str, Any]] = []
    for res in results:
        if res.config.mode not in {"dense+rerank", "hybrid+rerank"}:
            continue
        base_mode = res.config.mode.replace("+rerank", "")
        key = (
            res.config.chunker,
            res.config.embedding_model,
            base_mode,
            res.config.per_doc_cap,
            res.config.bm25_backend,
        )
        base_res = baselines.get(key)
        rr_p50 = res.latency_summary["rerank"]["p50_ms"]
        rr_p95 = res.latency_summary["rerank"]["p95_ms"]
        tot_p50 = res.latency_summary["total"]["p50_ms"]
        tot_p95 = res.latency_summary["total"]["p95_ms"]
        extra_p50 = (
            round(tot_p50 - base_res.latency_summary["total"]["p50_ms"], 3)
            if base_res is not None
            else rr_p50
        )
        extra_p95 = (
            round(tot_p95 - base_res.latency_summary["total"]["p95_ms"], 3)
            if base_res is not None
            else rr_p95
        )
        rows.append(
            {
                "config_id": res.config.config_id,
                "base_mode": base_mode,
                "reranker": res.config.reranker or "none",
                "rerank_pool_k": res.config.rerank_pool_k,
                "rerank_p50_ms": rr_p50,
                "rerank_p95_ms": rr_p95,
                "extra_total_p50_ms": extra_p50,
                "extra_total_p95_ms": extra_p95,
                "total_p95_ms": tot_p95,
            }
        )
    return sorted(
        rows, key=lambda r: (str(r["base_mode"]), str(r["reranker"]), int(r["rerank_pool_k"]))
    )


def select_stage_winner(
    results: Sequence[ConfigEvalResult],
    *,
    paraphrased_results: Sequence[ConfigEvalResult] | None = None,
    latency_tolerance_ms: float = LATENCY_TIE_TOLERANCE_MS,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> StageSelectionTrace:
    """Apply Step 4c paraphrase-aware hybrid selection rule across stage results."""
    if not results:
        raise ValueError("Cannot select stage winner from empty results")

    para_by_id: dict[str, ConfigEvalResult] = {}
    if paraphrased_results:
        para_by_id = {p.config.config_id: p for p in paraphrased_results}
        missing_para = [r.config.config_id for r in results if r.config.config_id not in para_by_id]
        if missing_para:
            raise ValueError(f"Paraphrased results missing entries for config_ids: {missing_para}")
    para_used = bool(para_by_id)

    selectable = [r for r in results if is_config_selectable(r.config)]
    non_selectable_ids = [r.config.config_id for r in results if not is_config_selectable(r.config)]
    if not selectable:
        raise ValueError(
            "No selectable hybrid or hybrid+rerank configs found; ablations cannot win a stage."
        )

    def _mean_mrr(res: ConfigEvalResult) -> float:
        orig_mean = float(res.metric_summaries["span_mrr"]["mean"])
        if para_used:
            para_mean = float(para_by_id[res.config.config_id].metric_summaries["span_mrr"]["mean"])
            return 0.5 * (orig_mean + para_mean)
        return orig_mean

    def _is_rerank(res: ConfigEvalResult) -> bool:
        return "rerank" in res.config.mode

    # Stage peak across ALL selectable configs (even if reranker gate later excludes it)
    best_mrr_res = max(
        selectable,
        key=lambda r: (
            _mean_mrr(r),
            -r.latency_summary["total"]["p95_ms"],
            0 if _is_rerank(r) else 1,
            -r.index_bytes,
            r.config.config_id,
        ),
    )

    ordered_orig_ids = sorted(best_mrr_res.answerable_metrics.keys())
    ordered_para_ids = (
        sorted(para_by_id[best_mrr_res.config.config_id].answerable_metrics.keys())
        if para_used
        else []
    )

    # Reranker significance gate: a hybrid+rerank config may win only if its
    # paired-bootstrap 95% CI vs EVERY selectable non-reranked config excludes 0
    # (ci_low > 0.0) on BOTH original and paraphrased sets.
    non_rerank_selectable = [r for r in selectable if not _is_rerank(r)]
    reranker_gate_failed_ids: list[str] = []
    reranker_gate_passed_map: dict[str, bool] = {}

    for res in selectable:
        if not _is_rerank(res) or not non_rerank_selectable:
            reranker_gate_passed_map[res.config.config_id] = True
            continue
        rr_orig_vals = _metric_array(res.answerable_metrics, ordered_orig_ids, "span_mrr")
        rr_para_vals = (
            _metric_array(
                para_by_id[res.config.config_id].answerable_metrics,
                ordered_para_ids,
                "span_mrr",
            )
            if para_used
            else []
        )
        passed_all = True
        for nr in non_rerank_selectable:
            nr_orig_vals = _metric_array(nr.answerable_metrics, ordered_orig_ids, "span_mrr")
            _, orig_lo, _ = paired_bootstrap_difference(
                rr_orig_vals, nr_orig_vals, n_resamples=bootstrap_resamples, seed=seed
            )
            if orig_lo <= 0.0:
                passed_all = False
                break
            if para_used:
                nr_para_vals = _metric_array(
                    para_by_id[nr.config.config_id].answerable_metrics,
                    ordered_para_ids,
                    "span_mrr",
                )
                _, para_lo, _ = paired_bootstrap_difference(
                    rr_para_vals, nr_para_vals, n_resamples=bootstrap_resamples, seed=seed
                )
                if para_lo <= 0.0:
                    passed_all = False
                    break
        reranker_gate_passed_map[res.config.config_id] = passed_all
        if not passed_all:
            reranker_gate_failed_ids.append(res.config.config_id)

    eligible = [r for r in selectable if reranker_gate_passed_map[r.config.config_id]]
    comp_peak_res = (
        best_mrr_res
        if best_mrr_res in eligible
        else max(
            eligible,
            key=lambda r: (
                _mean_mrr(r),
                -r.latency_summary["total"]["p95_ms"],
                0 if _is_rerank(r) else 1,
                -r.index_bytes,
                r.config.config_id,
            ),
        )
    )

    best_orig_vals = _metric_array(comp_peak_res.answerable_metrics, ordered_orig_ids, "span_mrr")
    best_para_vals = (
        _metric_array(
            para_by_id[comp_peak_res.config.config_id].answerable_metrics,
            ordered_para_ids,
            "span_mrr",
        )
        if para_used
        else []
    )

    within_noise_ids: list[str] = []
    within_noise_eligible: list[ConfigEvalResult] = []
    trace_rows: list[dict[str, Any]] = []

    for res in results:
        sel = is_config_selectable(res.config)
        gate_ok = reranker_gate_passed_map.get(res.config.config_id, False) if sel else False
        orig_mean = float(res.metric_summaries["span_mrr"]["mean"])
        para_mean = (
            float(para_by_id[res.config.config_id].metric_summaries["span_mrr"]["mean"])
            if para_used
            else None
        )
        combined_mean = _mean_mrr(res)

        if res.config.config_id == comp_peak_res.config.config_id:
            d_mean, d_lo, d_hi = 0.0, 0.0, 0.0
            pd_mean, pd_lo, pd_hi = (0.0, 0.0, 0.0) if para_used else (None, None, None)
            within_orig = True
            within_para = True
        else:
            cand_orig_vals = _metric_array(res.answerable_metrics, ordered_orig_ids, "span_mrr")
            d_mean, d_lo, d_hi = paired_bootstrap_difference(
                cand_orig_vals,
                best_orig_vals,
                n_resamples=bootstrap_resamples,
                seed=seed,
            )
            within_orig = bool(d_lo <= 0.0 <= d_hi)
            if para_used:
                cand_para_vals = _metric_array(
                    para_by_id[res.config.config_id].answerable_metrics,
                    ordered_para_ids,
                    "span_mrr",
                )
                pd_mean, pd_lo, pd_hi = paired_bootstrap_difference(
                    cand_para_vals,
                    best_para_vals,
                    n_resamples=bootstrap_resamples,
                    seed=seed,
                )
                within_para = bool(pd_lo <= 0.0 <= pd_hi)
            else:
                pd_mean, pd_lo, pd_hi = None, None, None
                within_para = True

        res.paired_diffs_vs_best = {
            "span_mrr": {
                "diff_mean": round(d_mean, 4),
                "ci_low": round(d_lo, 4),
                "ci_high": round(d_hi, 4),
            }
        }
        if para_used and pd_mean is not None and pd_lo is not None and pd_hi is not None:
            res.paired_diffs_vs_best["span_mrr_paraphrased"] = {
                "diff_mean": round(pd_mean, 4),
                "ci_low": round(pd_lo, 4),
                "ci_high": round(pd_hi, 4),
            }

        is_within_both = within_orig and within_para
        if sel and gate_ok and is_within_both:
            within_noise_ids.append(res.config.config_id)
            within_noise_eligible.append(res)

        if not sel:
            reason = "ablation_only"
        elif not gate_ok:
            reason = "reranker_gate_failed"
        elif not within_orig and not within_para:
            reason = "below_peak_both"
        elif not within_orig:
            reason = "below_peak_orig"
        elif not within_para:
            reason = "below_peak_para"
        else:
            reason = "within_noise"

        trace_rows.append(
            {
                "config_id": res.config.config_id,
                "selectable": sel,
                "reranker_gate_passed": gate_ok,
                "span_mrr": round(orig_mean, 4),
                "para_span_mrr": round(para_mean, 4) if para_mean is not None else None,
                "mean_span_mrr": round(combined_mean, 4),
                "diff_vs_best": round(d_mean, 4),
                "ci_low": round(d_lo, 4),
                "ci_high": round(d_hi, 4),
                "para_diff_vs_best": round(pd_mean, 4) if pd_mean is not None else None,
                "para_ci_low": round(pd_lo, 4) if pd_lo is not None else None,
                "para_ci_high": round(pd_hi, 4) if pd_hi is not None else None,
                "within_noise_orig": within_orig,
                "within_noise_para": within_para,
                "within_noise": is_within_both,
                "latency_tied": False,
                "total_p95_ms": res.latency_summary["total"]["p95_ms"],
                "cpu_p95_ms": res.latency_summary.get("cpu", {}).get("p95_ms", 0.0),
                "index_bytes": res.index_bytes,
                "selected": False,
                "status_reason": reason,
            }
        )

    # Latency tolerance tie-breaking among eligible within-noise configs
    min_p95 = min(r.latency_summary["total"]["p95_ms"] for r in within_noise_eligible)
    latency_tied = [
        r
        for r in within_noise_eligible
        if r.latency_summary["total"]["p95_ms"] <= min_p95 + latency_tolerance_ms
    ]
    latency_tied_ids = [r.config.config_id for r in latency_tied]
    ranked_tied = sorted(
        latency_tied,
        key=lambda r: (
            1 if _is_rerank(r) else 0,
            r.index_bytes,
            -_mean_mrr(r),
            r.latency_summary["total"]["p95_ms"],
            r.config.config_id,
        ),
    )
    winner = ranked_tied[0]
    if len(ranked_tied) >= 2:
        runner_up = ranked_tied[1]
    else:
        others = [r for r in selectable if r.config.config_id != winner.config.config_id]
        if others:
            runner_up = sorted(
                others,
                key=lambda r: (
                    -_mean_mrr(r),
                    1 if _is_rerank(r) else 0,
                    r.latency_summary["total"]["p95_ms"],
                    r.index_bytes,
                    r.config.config_id,
                ),
            )[0]
        else:
            runner_up = winner

    for row in trace_rows:
        if row["config_id"] in latency_tied_ids:
            row["latency_tied"] = True
        if row["config_id"] == winner.config.config_id:
            row["selected"] = True
            row["status_reason"] = "winner"

    sets_label = "original + paraphrased" if para_used else "original"
    both_label = "BOTH sets" if para_used else "original"
    rule = (
        f"Selectable only: hybrid and hybrid+rerank (production bm25s). "
        f"Peak = highest mean Span-MRR across {sets_label}. "
        "Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked "
        f"selectable config excludes 0 (ci_low > 0) on {both_label}. "
        f"Within-noise = 95% CI vs peak includes 0 on {both_label}. "
        f"Latency tolerance = {latency_tolerance_ms:.0f} ms "
        f"(p95 <= min_p95 + {latency_tolerance_ms:.0f} ms tie); "
        "ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR."
    )
    return StageSelectionTrace(
        rule=rule,
        best_mrr_config_id=best_mrr_res.config.config_id,
        within_noise_config_ids=within_noise_ids,
        winner_config_id=winner.config.config_id,
        runner_up_config_id=runner_up.config.config_id,
        rows=trace_rows,
        latency_tolerance_ms=latency_tolerance_ms,
        paraphrased_used=para_used,
        non_selectable_config_ids=non_selectable_ids,
        reranker_gate_failed_ids=reranker_gate_failed_ids,
        latency_tied_config_ids=latency_tied_ids,
    )


def _select_winner(results: Sequence[ConfigEvalResult]) -> ConfigEvalResult:
    trace = select_stage_winner(results)
    return next(r for r in results if r.config.config_id == trace.winner_config_id)


def _fmt_ci(stats: dict[str, float]) -> str:
    return f"{stats['mean']:.3f} [{stats['ci_low']:.3f}, {stats['ci_high']:.3f}]"


def _fmt_diff(stats: dict[str, float]) -> str:
    return f"{stats['diff_mean']:+.3f} [{stats['ci_low']:+.3f}, {stats['ci_high']:+.3f}]"


def write_stage_reports(
    *,
    stage: str,
    split_name: str,
    is_smoke: bool,
    baseline_config_id: str,
    results: Sequence[ConfigEvalResult],
    out_dir: Path = Path("docs/results"),
    selection_trace: StageSelectionTrace | None = None,
    paraphrased_results: Sequence[ConfigEvalResult] | None = None,
) -> tuple[Path, Path]:
    """Write docs/results/<stage>.md and merge into docs/results/results.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{stage}.md"
    json_path = out_dir / "results.json"

    trace = selection_trace or select_stage_winner(results, paraphrased_results=paraphrased_results)
    winner = next(r for r in results if r.config.config_id == trace.winner_config_id)
    bm25_comps = _compute_bm25_comparisons(results)
    rerank_costs = _compute_rerank_pool_costs(results)
    sample_res = results[0]
    para_sha = paraphrased_results[0].eval_file_sha256 if paraphrased_results else None

    lines: list[str] = [f"# Retrieval Evaluation Results — Stage `{stage}` (`{split_name}`)\n"]
    if is_smoke:
        lines.append(
            "> **SMOKE - harness check only**  \n"
            "> Executed on `eval/smoke.jsonl` (unreviewed candidate export; smoke copy used as "
            "paraphrased set purely to exercise the dual-set path). Do **not** cite these numbers "
            "as benchmark findings.\n"
        )
    non_ans_count = len(sample_res.per_query_rows) - len(sample_res.answerable_metrics)
    winner_mrr = winner.metric_summaries["span_mrr"]["mean"]
    winner_p95 = winner.latency_summary["total"]["p95_ms"]
    winner_cpu_p50 = winner.latency_summary.get("cpu", {}).get("p50_ms", 0.0)
    winner_cpu_p95 = winner.latency_summary.get("cpu", {}).get("p95_ms", 0.0)
    cpu_p50_str = format_cpu_ms(winner_cpu_p50)
    cpu_p95_str = format_cpu_ms(winner_cpu_p95)
    est_qps_str = (
        f"~{1000.0 / winner_cpu_p50:.1f} single-vCPU queries/s at p50"
        if winner_cpu_p50 >= CPU_TIMER_MIN_MS
        else "n/a (below timer resolution)"
    )
    lines.extend(
        [
            f"- **Generated:** {datetime.now(tz=UTC).isoformat(timespec='seconds')}",
            f"- **Selection Version:** `{SELECTION_VERSION}`",
            f"- **Corpus SHA-256:** `{sample_res.corpus_sha256}`",
            f"- **Eval File SHA-256:** `{sample_res.eval_file_sha256}`",
            f"- **Paraphrased Eval SHA-256:** `{para_sha or 'n/a'}`",
            f"- **Baseline Config:** `{baseline_config_id}`",
            f"- **Answerable Queries:** `{len(sample_res.answerable_metrics)}` | "
            f"**Non-Answerable/Advice Queries:** `{non_ans_count}` | "
            f"**Pooled Extra Spans (`yes` / `partial`):** "
            f"`{sample_res.extra_spans_yes}` / `{sample_res.extra_spans_partial}`",
            f"- **Latency Tie Tolerance:** `{trace.latency_tolerance_ms:.0f} ms`",
            f"- **Selection Rule:** {trace.rule}",
            f"- **Peak Selectable Config (Mean Span MRR):** `{trace.best_mrr_config_id}`",
            f"- **Ablation-Only (Cannot Win):** "
            f"{', '.join(f'`{cid}`' for cid in trace.non_selectable_config_ids) or 'none'}",
            f"- **Reranker Gate Failed:** "
            f"{', '.join(f'`{cid}`' for cid in trace.reranker_gate_failed_ids) or 'none'}",
            f"- **Configs Within Noise (Both Sets):** "
            f"{', '.join(f'`{cid}`' for cid in trace.within_noise_config_ids)}",
            f"- **Latency-Tied Within {trace.latency_tolerance_ms:.0f} ms:** "
            f"{', '.join(f'`{cid}`' for cid in trace.latency_tied_config_ids)}",
            f"- **Selected Winner:** `{winner.config.config_id}` "
            f"(Orig Span MRR={winner_mrr:.4f}, p95 total={winner_p95:.2f} ms, "
            f"index={winner.index_bytes / (1024 * 1024):.2f} MiB) | "
            f"**Runner-up:** `{trace.runner_up_config_id}`\n",
            "## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)\n",
            "| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | "
            "Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | "
            "Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |",
            "|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for res in results:
        sel_str = "yes" if is_config_selectable(res.config) else "ablation"
        cap_str = "none" if res.config.per_doc_cap is None else str(res.config.per_doc_cap)
        rr_str = res.config.reranker or "none"
        pool_str = str(res.config.rerank_pool_k) if "rerank" in res.config.mode else "-"
        ms = res.metric_summaries
        pd = res.paired_diffs
        multi_all = (
            _fmt_ci(ms["multi_doc_all_docs_at_10"]) if "multi_doc_all_docs_at_10" in ms else "n/a"
        )
        run_short = (res.mlflow_run_id or "none")[:8]
        lines.append(
            f"| `{res.config.config_id}` | {sel_str} | `{res.config.chunker}` | "
            f"`{res.config.mode}` | `{rr_str}` | {pool_str} | {cap_str} | "
            f"`{res.config.bm25_backend}` | "
            f"{ms['span_hit_at_1']['mean']:.3f} | {ms['span_hit_at_5']['mean']:.3f} | "
            f"{ms['span_hit_at_10']['mean']:.3f} | {ms['doc_hit_at_10']['mean']:.3f} | "
            f"{_fmt_ci(ms['span_mrr'])} | {_fmt_diff(pd['span_mrr'])} | "
            f"{ms['ndcg_at_10']['mean']:.3f} | {multi_all} | `{run_short}` |"
        )

    lines.extend(
        [
            "\n## Paraphrase-Aware Selection Trace\n",
            "| Config ID | Role | Orig MRR | Para MRR | Mean MRR | "
            "Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | "
            "Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |",
            "|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|",
        ]
    )
    for row in trace.rows:
        pick = (
            "**WINNER**"
            if row["selected"]
            else ("runner-up" if row["config_id"] == trace.runner_up_config_id else "-")
        )
        role_str = "selectable" if row.get("selectable", True) else "ablation"
        para_mrr_str = (
            f"{row['para_span_mrr']:.4f}" if row.get("para_span_mrr") is not None else "n/a"
        )
        para_diff_str = (
            f"{row['para_diff_vs_best']:+.4f} "
            f"[{row['para_ci_low']:+.4f}, {row['para_ci_high']:+.4f}]"
            if row.get("para_diff_vs_best") is not None
            else "n/a"
        )
        gate_str = (
            "n/a"
            if not row.get("selectable", True)
            else ("pass" if row.get("reranker_gate_passed", True) else "FAIL")
        )
        lat_tied_str = "yes" if row.get("latency_tied", False) else "no"
        lines.append(
            f"| `{row['config_id']}` | {role_str} | {row['span_mrr']:.4f} | {para_mrr_str} | "
            f"{row.get('mean_span_mrr', row['span_mrr']):.4f} | "
            f"{row['diff_vs_best']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
            f"{para_diff_str} | {'yes' if row['within_noise'] else 'no'} | {gate_str} | "
            f"{lat_tied_str} | {row['total_p95_ms']:.2f} | "
            f"{row['index_bytes'] / (1024 * 1024):.2f} | {pick} |"
        )

    lines.extend(
        [
            "\n## Per-Stage Warm Latency (ms, p50 / p95)\n",
            "| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | "
            "Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for res in results:
        lt = res.latency_summary
        cpu_stat = lt.get("cpu", {"p50_ms": 0.0, "p95_ms": 0.0})
        lines.append(
            f"| `{res.config.config_id}` | "
            f"{lt['embed']['p50_ms']:.2f} / {lt['embed']['p95_ms']:.2f} | "
            f"{lt['dense']['p50_ms']:.2f} / {lt['dense']['p95_ms']:.2f} | "
            f"{lt['bm25']['p50_ms']:.2f} / {lt['bm25']['p95_ms']:.2f} | "
            f"{lt['fusion']['p50_ms']:.2f} / {lt['fusion']['p95_ms']:.2f} | "
            f"{lt['rerank']['p50_ms']:.2f} / {lt['rerank']['p95_ms']:.2f} | "
            f"{lt['total']['p50_ms']:.2f} / {lt['total']['p95_ms']:.2f} | "
            f"{format_cpu_ms(cpu_stat['p50_ms'])} / {format_cpu_ms(cpu_stat['p95_ms'])} |"
        )
    lines.append(
        f"\n- **Per-query CPU estimate (`{winner.config.config_id}`):** "
        f"p50={cpu_p50_str}, p95={cpu_p95_str} ({est_qps_str})."
    )

    if rerank_costs:
        lines.extend(
            [
                "\n## Reranking Latency Cost by `rerank_pool_k`\n",
                "| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | "
                "Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |",
                "|---|---|---|---:|---|---|---:|",
            ]
        )
        for rc in rerank_costs:
            lines.append(
                f"| `{rc['config_id']}` | `{rc['base_mode']}` | `{rc['reranker']}` | "
                f"{rc['rerank_pool_k']} | {rc['rerank_p50_ms']:.2f} / {rc['rerank_p95_ms']:.2f} | "
                f"{rc['extra_total_p50_ms']:+.2f} / {rc['extra_total_p95_ms']:+.2f} | "
                f"{rc['total_p95_ms']:.2f} |"
            )

    if bm25_comps:
        lines.extend(
            [
                "\n## BM25 Backend Comparison (`rank_bm25` vs `bm25s`)\n",
                "| Chunker | Mode | `rank_bm25` p50 / p95 (ms) | `bm25s` p50 / p95 (ms) | "
                "Overlap@10 | Jaccard@10 | Top-1 Exact | Spearman (shared) |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for comp in bm25_comps:
            lines.append(
                f"| `{comp['chunker']}` | `{comp['mode']}` | "
                f"{comp['rank_bm25_p50_ms']:.2f} / {comp['rank_bm25_p95_ms']:.2f} | "
                f"{comp['bm25s_p50_ms']:.2f} / {comp['bm25s_p95_ms']:.2f} | "
                f"{comp['mean_overlap_at_k']:.3f} | {comp['mean_jaccard_at_k']:.3f} | "
                f"{comp['top1_exact_match']:.3f} | {comp['mean_spearman_shared']:.3f} |"
            )

    if paraphrased_results:
        para_by_id = {p.config.config_id: p for p in paraphrased_results}
        lines.extend(
            [
                "\n## Original vs Paraphrased Robustness\n",
                "| Config ID | Orig Span Hit@10 | Para Span Hit@10 | "
                "Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |",
                "|---|---:|---:|---|---|---:|---:|",
            ]
        )
        for res in results:
            p_res = para_by_id.get(res.config.config_id)
            if p_res is None:
                continue
            orig_mrr = res.metric_summaries["span_mrr"]
            para_mrr = p_res.metric_summaries["span_mrr"]
            delta_mrr = para_mrr["mean"] - orig_mrr["mean"]
            lines.append(
                f"| `{res.config.config_id}` | "
                f"{res.metric_summaries['span_hit_at_10']['mean']:.3f} | "
                f"{p_res.metric_summaries['span_hit_at_10']['mean']:.3f} | "
                f"{_fmt_ci(orig_mrr)} | {_fmt_ci(para_mrr)} | {delta_mrr:+.4f} | "
                f"{p_res.metric_summaries['ndcg_at_10']['mean']:.3f} |"
            )

    if any(r.non_answerable_cosines for r in results):
        lines.append("\n## Non-Answerable / Advice Top-1 Dense Cosine Telemetry\n")
        for res in results:
            if res.non_answerable_cosines:
                arr = np.asarray(res.non_answerable_cosines, dtype=np.float64)
                lines.append(
                    f"- `{res.config.config_id}`: n={len(arr)}, "
                    f"p50={float(np.percentile(arr, 50)):.4f}, "
                    f"p95={float(np.percentile(arr, 95)):.4f}, max={float(np.max(arr)):.4f}"
                )

    tmp_md = md_path.with_suffix(".md.tmp")
    tmp_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_md.replace(md_path)

    existing_json: dict[str, Any] = {}
    if json_path.exists():
        try:
            existing_json = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_json = {}

    stages_payload = dict(existing_json.get("stages", {}))
    stages_payload[stage] = {
        "stage": stage,
        "split": split_name,
        "label": "SMOKE - harness check only" if is_smoke else "eval",
        "is_smoke": is_smoke,
        "selection_version": SELECTION_VERSION,
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "corpus_sha256": sample_res.corpus_sha256,
        "eval_file_sha256": sample_res.eval_file_sha256,
        "paraphrased_eval_file_sha256": para_sha,
        "baseline_config_id": baseline_config_id,
        "winner_config_id": winner.config.config_id,
        "selection_trace": {
            "rule": trace.rule,
            "latency_tolerance_ms": trace.latency_tolerance_ms,
            "paraphrased_used": trace.paraphrased_used,
            "best_mrr_config_id": trace.best_mrr_config_id,
            "non_selectable_config_ids": trace.non_selectable_config_ids,
            "reranker_gate_failed_ids": trace.reranker_gate_failed_ids,
            "within_noise_config_ids": trace.within_noise_config_ids,
            "latency_tied_config_ids": trace.latency_tied_config_ids,
            "winner_config_id": trace.winner_config_id,
            "runner_up_config_id": trace.runner_up_config_id,
            "rows": trace.rows,
        },
        "rerank_pool_costs": rerank_costs,
        "bm25_comparisons": bm25_comps,
        "runs": [
            {
                "config_id": res.config.config_id,
                "mlflow_run_id": res.mlflow_run_id,
                "index_bytes": res.index_bytes,
                "config": res.config.model_dump(),
                "chunk_config": res.chunk_config,
                "index_throughput": res.index_throughput,
                "answerable_count": len(res.answerable_metrics),
                "non_answerable_count": len(res.per_query_rows) - len(res.answerable_metrics),
                "metrics": res.metric_summaries,
                "paired_diffs_vs_baseline": res.paired_diffs,
                "paired_diffs_vs_best": res.paired_diffs_vs_best,
                "latencies_ms": res.latency_summary,
            }
            for res in results
        ],
        "paraphrased_runs": [
            {
                "config_id": p_res.config.config_id,
                "mlflow_run_id": p_res.mlflow_run_id,
                "eval_file_sha256": p_res.eval_file_sha256,
                "metrics": p_res.metric_summaries,
                "latencies_ms": p_res.latency_summary,
            }
            for p_res in (paraphrased_results or [])
        ],
    }
    final_payload = {"stages": stages_payload}
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    tmp_json.replace(json_path)
    return md_path, json_path


def run_experiment_suite(
    suite: ExperimentSuiteConfig,
    *,
    eval_file_path: Path,
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    index_base_dir: Path = Path("data/indexes"),
    mlruns_dir: Path = Path("mlruns"),
    out_results_dir: Path = Path("docs/results"),
    split_name: str | None = None,
    is_smoke: bool | None = None,
    embedder_override: Embedder | None = None,
    reranker_override: Reranker | None = None,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> list[ConfigEvalResult]:
    """Execute all retrieval variants in ``suite``, log to MLflow, and write static reports."""
    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)
    examples = load_eval_examples(eval_file_path)

    detected_smoke = (
        is_smoke
        if is_smoke is not None
        else ("smoke" in eval_file_path.stem.lower() or suite.stage.lower() == "smoke")
    )
    resolved_split = split_name or ("smoke" if detected_smoke else eval_file_path.stem)

    # Cache warm ONNX embedders/rerankers across variants so startup overhead is paid once
    embedder_cache: dict[str, Embedder] = {}
    reranker_cache: dict[str, Reranker] = {}

    results: list[ConfigEvalResult] = []
    for variant in suite.variants:
        emb = embedder_override
        if emb is None and variant.mode in {"dense", "hybrid", "dense+rerank", "hybrid+rerank"}:
            if variant.embedding_model not in embedder_cache:
                inst = FastEmbedder(model_name=variant.embedding_model)
                inst.embed_query("Parkinson disease warmup query")
                embedder_cache[variant.embedding_model] = inst
            emb = embedder_cache[variant.embedding_model]

        rr = reranker_override
        if rr is None and variant.mode in {"dense+rerank", "hybrid+rerank"}:
            rr_name = variant.reranker or DEFAULT_RERANK_MODEL
            if rr_name not in reranker_cache:
                rr_inst = FastEmbedReranker(model_name=rr_name)
                rr_inst.warmup()
                reranker_cache[rr_name] = rr_inst
            rr = reranker_cache[rr_name]

        res = evaluate_retrieval_config(
            variant,
            examples=examples,
            eval_file_path=eval_file_path,
            stage=suite.stage,
            corpus_sha256=corpus_sha256,
            split_name=resolved_split,
            is_smoke=detected_smoke,
            index_base_dir=index_base_dir,
            embedder=emb,
            reranker=rr,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        results.append(res)

    attach_paired_differences(
        results,
        suite.baseline_config_id,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    for res in results:
        log_result_to_mlflow(res, mlruns_dir=mlruns_dir)

    write_stage_reports(
        stage=suite.stage,
        split_name=resolved_split,
        is_smoke=detected_smoke,
        baseline_config_id=suite.baseline_config_id,
        results=results,
        out_dir=out_results_dir,
    )
    return results
