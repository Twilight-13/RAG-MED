"""Staged experiment pipeline automation (`make run-stages`, `make run-final-test`)."""

import json
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from evidence_desk.eval.experiments import (
    SELECTION_VERSION,
    ConfigEvalResult,
    RetrievalVariantConfig,
    StageSelectionTrace,
    _file_sha256,
    attach_paired_differences,
    evaluate_retrieval_config,
    format_config_id,
    log_result_to_mlflow,
    select_stage_winner,
    write_stage_reports,
)
from evidence_desk.eval.smoke import load_eval_examples
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest
from evidence_desk.retrieval.chunking import load_chunking_config
from evidence_desk.retrieval.embeddings import DEFAULT_EMBED_MODEL, Embedder, FastEmbedder
from evidence_desk.retrieval.index_io import _get_git_info, build_index
from evidence_desk.retrieval.reranker import SUPPORTED_SMALL_RERANKERS, FastEmbedReranker, Reranker
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_CHUNKING_NAMES: tuple[str, ...] = (
    "section_256",
    "fixed_256",
    "section_512",
    "fixed_512",
    "section_256_noheader",
)

STAGE_C_MODEL_SLUGS: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "bge_small",
    "sentence-transformers/all-MiniLM-L6-v2": "minilm_l6",
    "BAAI/bge-base-en-v1.5": "bge_base",
}


@dataclass(frozen=True)
class StagedRunSummary:
    """Outputs and winner traces across Stage A, Pre-B, Stage B, and Stage C."""

    is_smoke: bool
    selected_yaml_path: Path
    stage_traces: dict[str, StageSelectionTrace]
    selected_config: RetrievalVariantConfig
    runner_up_config: RetrievalVariantConfig
    baseline_config: RetrievalVariantConfig
    skipped_stages: list[str] = field(default_factory=list)
    built_indexes: list[str] = field(default_factory=list)


def _resolve_stage_c_index_ref(chunker: str, embedding_model: str) -> str:
    if embedding_model == DEFAULT_EMBED_MODEL:
        return chunker
    slug = STAGE_C_MODEL_SLUGS.get(
        embedding_model,
        embedding_model.split("/")[-1].lower().replace("-", "_"),
    )
    return f"{chunker}__{slug}"


def _assert_index_ready(
    *,
    chunker: str,
    index_ref: str,
    embedding_model: str,
    corpus_sha256: str,
    index_base_dir: Path,
) -> Path:
    idx_dir = index_base_dir / index_ref
    manifest_path = idx_dir / "manifest.json"
    if embedding_model == DEFAULT_EMBED_MODEL:
        fix_cmd = f"make build-all-indexes  (or: make build-index CONFIG={chunker})"
    else:
        fix_cmd = (
            f'"{Path(".venv/Scripts/python.exe")}" -m evidence_desk build-index '
            f'--config {chunker} --model "{embedding_model}" --out-dir "{idx_dir}"'
        )
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing required index '{idx_dir}'. Fix: run `{fix_cmd}`.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("corpus_sha256") != corpus_sha256:
        raise ValueError(
            f"Stale index '{idx_dir}' (corpus_sha256 mismatch: "
            f"{manifest.get('corpus_sha256')} != {corpus_sha256}). Fix: rebuild via `{fix_cmd}`."
        )
    if manifest.get("model_name") != embedding_model:
        raise ValueError(
            f"Index '{idx_dir}' model mismatch ({manifest.get('model_name')} != "
            f"{embedding_model}). Fix: run `{fix_cmd}`."
        )
    return idx_dir


def _estimate_index_build_seconds(
    *,
    chunker: str,
    index_base_dir: Path,
) -> tuple[float | None, float | None]:
    """Estimate alternate-embedder build seconds using existing index throughput."""
    base_manifest_path = index_base_dir / chunker / "manifest.json"
    if not base_manifest_path.exists():
        return None, None
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    chunk_count = int(base_manifest.get("chunk_count", 0))
    if chunk_count <= 0:
        return None, None

    rates: list[float] = []
    base_rate = float(base_manifest.get("throughput", {}).get("chunks_per_sec", 0.0) or 0.0)
    if base_rate > 0:
        rates.append(base_rate)
    else:
        for mp in sorted(index_base_dir.glob("*/manifest.json")):
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            rate = float(data.get("throughput", {}).get("chunks_per_sec", 0.0) or 0.0)
            if rate > 0:
                rates.append(rate)
    if not rates:
        return None, None
    avg_rate = sum(rates) / len(rates)
    return chunk_count / avg_rate, avg_rate


def _normalize_rerun_stage(rerun_stage: str | None) -> str | None:
    if not rerun_stage:
        return None
    cleaned = rerun_stage.strip().lower()
    if cleaned.startswith("smoke_"):
        cleaned = cleaned[len("smoke_") :]
    valid = {"stage_a", "stage_b_pre", "stage_b", "stage_c"}
    if cleaned not in valid:
        raise ValueError(
            f"Unsupported --rerun-stage '{rerun_stage}'. Expected one of: {sorted(valid)}"
        )
    return cleaned


def _load_cached_stage(
    *,
    stage: str,
    canonical_stage: str,
    rerun_canonical: str | None,
    variants: list[RetrievalVariantConfig],
    corpus_sha256: str,
    eval_sha256: str,
    para_sha256: str | None,
    out_results_dir: Path,
) -> tuple[list[RetrievalVariantConfig], StageSelectionTrace] | None:
    if rerun_canonical == canonical_stage:
        return None
    json_path = out_results_dir / "results.json"
    md_path = out_results_dir / f"{stage}.md"
    if not json_path.exists() or not md_path.exists():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    entry = payload.get("stages", {}).get(stage)
    if not isinstance(entry, dict):
        return None
    if entry.get("selection_version") != SELECTION_VERSION:
        return None
    if entry.get("corpus_sha256") != corpus_sha256:
        return None
    if entry.get("eval_file_sha256") != eval_sha256:
        return None
    if entry.get("paraphrased_eval_file_sha256") != para_sha256:
        return None
    cached_runs = entry.get("runs")
    trace_raw = entry.get("selection_trace")
    if not isinstance(cached_runs, list) or not isinstance(trace_raw, dict):
        return None
    cached_ids = sorted(str(r.get("config_id", "")) for r in cached_runs)
    expected_ids = sorted(v.config_id for v in variants)
    if cached_ids != expected_ids:
        return None
    cached_configs = [RetrievalVariantConfig.model_validate(r["config"]) for r in cached_runs]
    trace = StageSelectionTrace(
        rule=str(trace_raw["rule"]),
        best_mrr_config_id=str(trace_raw["best_mrr_config_id"]),
        within_noise_config_ids=list(trace_raw.get("within_noise_config_ids", [])),
        winner_config_id=str(trace_raw["winner_config_id"]),
        runner_up_config_id=str(trace_raw["runner_up_config_id"]),
        rows=list(trace_raw.get("rows", [])),
        latency_tolerance_ms=float(trace_raw.get("latency_tolerance_ms", 100.0)),
        paraphrased_used=bool(trace_raw.get("paraphrased_used", False)),
        non_selectable_config_ids=list(trace_raw.get("non_selectable_config_ids", [])),
        reranker_gate_failed_ids=list(trace_raw.get("reranker_gate_failed_ids", [])),
        latency_tied_config_ids=list(trace_raw.get("latency_tied_config_ids", [])),
    )
    logger.info(
        "Resuming from cached stage report (hashes match)",
        extra={"stage": stage, "winner": trace.winner_config_id},
    )
    return cached_configs, trace


def _run_batch(
    *,
    stage: str,
    variants: list[RetrievalVariantConfig],
    baseline_config_id: str,
    examples,
    eval_file_path: Path,
    corpus_sha256: str,
    split_name: str,
    is_smoke: bool,
    index_base_dir: Path,
    mlruns_dir: Path,
    out_results_dir: Path,
    embedder_cache: dict[str, Embedder],
    reranker_cache: dict[str, Reranker],
    embedder_override: Embedder | None,
    reranker_override: Reranker | None,
    bootstrap_resamples: int,
    seed: int,
    paraphrased_examples=None,
    paraphrased_file_path: Path | None = None,
) -> tuple[list[ConfigEvalResult], StageSelectionTrace]:
    results: list[ConfigEvalResult] = []
    for var in variants:
        emb = embedder_override
        if emb is None and var.mode in {"dense", "hybrid", "dense+rerank", "hybrid+rerank"}:
            if var.embedding_model not in embedder_cache:
                inst = FastEmbedder(model_name=var.embedding_model)
                inst.embed_query("Parkinson disease warmup query")
                embedder_cache[var.embedding_model] = inst
            emb = embedder_cache[var.embedding_model]

        rr = reranker_override
        if rr is None and var.mode in {"dense+rerank", "hybrid+rerank"}:
            rr_name = var.reranker or SUPPORTED_SMALL_RERANKERS[0]
            if rr_name not in reranker_cache:
                rr_inst = FastEmbedReranker(model_name=rr_name)
                rr_inst.warmup()
                reranker_cache[rr_name] = rr_inst
            rr = reranker_cache[rr_name]

        res = evaluate_retrieval_config(
            var,
            examples=examples,
            eval_file_path=eval_file_path,
            stage=stage,
            corpus_sha256=corpus_sha256,
            split_name=split_name,
            is_smoke=is_smoke,
            index_base_dir=index_base_dir,
            embedder=emb,
            reranker=rr,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        results.append(res)

    attach_paired_differences(
        results, baseline_config_id, bootstrap_resamples=bootstrap_resamples, seed=seed
    )
    for res in results:
        log_result_to_mlflow(res, mlruns_dir=mlruns_dir)

    para_results: list[ConfigEvalResult] | None = None
    if paraphrased_examples is not None and paraphrased_file_path is not None:
        para_results = []
        for var in variants:
            emb = (
                embedder_cache.get(var.embedding_model)
                if embedder_override is None
                else embedder_override
            )
            rr = (
                reranker_cache.get(var.reranker or "")
                if reranker_override is None
                else reranker_override
            )
            p_res = evaluate_retrieval_config(
                var,
                examples=paraphrased_examples,
                eval_file_path=paraphrased_file_path,
                stage=f"{stage}_paraphrased",
                corpus_sha256=corpus_sha256,
                split_name=f"{split_name}_paraphrased",
                is_smoke=is_smoke,
                index_base_dir=index_base_dir,
                embedder=emb,
                reranker=rr,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            para_results.append(p_res)
        attach_paired_differences(
            para_results, baseline_config_id, bootstrap_resamples=bootstrap_resamples, seed=seed
        )
        for p_res in para_results:
            log_result_to_mlflow(p_res, mlruns_dir=mlruns_dir)

    trace = select_stage_winner(
        results,
        paraphrased_results=para_results,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    write_stage_reports(
        stage=stage,
        split_name=split_name,
        is_smoke=is_smoke,
        baseline_config_id=baseline_config_id,
        results=results,
        out_dir=out_results_dir,
        selection_trace=trace,
        paraphrased_results=para_results,
    )
    return results, trace


def run_staged_pipeline(
    *,
    eval_file_path: Path | None = None,
    paraphrased_file_path: Path | None = None,
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    chunking_configs_dir: Path = Path("configs/chunking"),
    index_base_dir: Path = Path("data/indexes"),
    mlruns_dir: Path = Path("mlruns"),
    out_results_dir: Path = Path("docs/results"),
    selected_yaml_path: Path = Path("configs/experiments/selected.yaml"),
    is_smoke: bool = False,
    include_base: bool = False,
    build_missing: bool = False,
    rerun_stage: str | None = None,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    embedder_override: Embedder | None = None,
    reranker_override: Reranker | None = None,
) -> StagedRunSummary:
    """Execute Stage A -> Stage B Pre -> Stage B -> Stage C with paraphrase-aware selection."""
    rerun_canonical = _normalize_rerun_stage(rerun_stage)
    resolved_eval = eval_file_path or (
        Path("eval/smoke.jsonl") if is_smoke else Path("eval/dev.jsonl")
    )
    if not resolved_eval.exists():
        hint = (
            "Run `make eval-smoke-export` first."
            if is_smoke
            else "Complete human review and run `make eval-finalize` (or pass `--smoke`)."
        )
        raise FileNotFoundError(f"Missing eval file '{resolved_eval}'. Fix: {hint}")

    resolved_para = paraphrased_file_path or resolved_eval.with_name(
        f"{resolved_eval.stem}_paraphrased.jsonl"
    )
    if not resolved_para.exists():
        if is_smoke:
            resolved_para.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resolved_eval, resolved_para)
            logger.info(
                "Copied smoke set as smoke paraphrased file (SMOKE - harness check only)",
                extra={"src": str(resolved_eval), "dst": str(resolved_para)},
            )
        else:
            raise FileNotFoundError(
                f"Missing paraphrased eval file '{resolved_para}'. "
                "Fix: run `make eval-paraphrase SPLIT=dev` first."
            )

    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)
    examples = load_eval_examples(resolved_eval)
    para_examples = load_eval_examples(resolved_para)
    if not any(ex.type in {"single_doc", "multi_doc"} for ex in examples):
        raise ValueError(f"Eval file '{resolved_eval}' contains no single_doc or multi_doc items")
    eval_sha256 = _file_sha256(resolved_eval)
    para_sha256 = _file_sha256(resolved_para)

    # Fail fast if any Stage A chunker index is missing or stale
    chunkers: list[str] = []
    for name in DEFAULT_CHUNKING_NAMES:
        cfg_file = chunking_configs_dir / f"{name}.yaml"
        if not cfg_file.exists():
            raise FileNotFoundError(f"Missing chunking config '{cfg_file}'")
        cfg_obj = load_chunking_config(cfg_file)
        _assert_index_ready(
            chunker=cfg_obj.name,
            index_ref=cfg_obj.name,
            embedding_model=DEFAULT_EMBED_MODEL,
            corpus_sha256=corpus_sha256,
            index_base_dir=index_base_dir,
        )
        chunkers.append(cfg_obj.name)

    split_name = "smoke" if is_smoke else resolved_eval.stem
    stage_prefix = "smoke_" if is_smoke else ""
    emb_default = (
        embedder_override.model_name if embedder_override is not None else DEFAULT_EMBED_MODEL
    )

    embedder_cache: dict[str, Embedder] = {}
    reranker_cache: dict[str, Reranker] = {}
    traces: dict[str, StageSelectionTrace] = {}
    skipped_stages: list[str] = []
    built_indexes: list[str] = []

    def _run_or_resume(
        canonical_stage: str,
        variants: list[RetrievalVariantConfig],
        baseline_config_id: str,
    ) -> tuple[list[RetrievalVariantConfig], StageSelectionTrace]:
        full_stage = f"{stage_prefix}{canonical_stage}"
        cached = _load_cached_stage(
            stage=full_stage,
            canonical_stage=canonical_stage,
            rerun_canonical=rerun_canonical,
            variants=variants,
            corpus_sha256=corpus_sha256,
            eval_sha256=eval_sha256,
            para_sha256=para_sha256,
            out_results_dir=out_results_dir,
        )
        if cached is not None:
            skipped_stages.append(canonical_stage)
            return cached
        res_list, trace = _run_batch(
            stage=full_stage,
            variants=variants,
            baseline_config_id=baseline_config_id,
            examples=examples,
            eval_file_path=resolved_eval,
            corpus_sha256=corpus_sha256,
            split_name=split_name,
            is_smoke=is_smoke,
            index_base_dir=index_base_dir,
            mlruns_dir=mlruns_dir,
            out_results_dir=out_results_dir,
            embedder_cache=embedder_cache,
            reranker_cache=reranker_cache,
            embedder_override=embedder_override,
            reranker_override=reranker_override,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            paraphrased_examples=para_examples,
            paraphrased_file_path=resolved_para,
        )
        return [r.config for r in res_list], trace

    # Stage A: Chunkers x {dense (ablation), hybrid + bm25s (selectable)}
    stage_a_variants: list[RetrievalVariantConfig] = []
    for ch in chunkers:
        for mode in ("dense", "hybrid"):
            is_ablation = mode != "hybrid"
            stage_a_variants.append(
                RetrievalVariantConfig(
                    config_id=format_config_id(
                        ch,
                        emb_default,
                        mode,  # type: ignore[arg-type]
                        per_doc_cap=None,
                        bm25_backend="bm25s",
                    ),
                    chunker=ch,
                    embedding_model=emb_default,
                    mode=mode,  # type: ignore[arg-type]
                    top_k=10,
                    fusion_pool_k=30,
                    per_doc_cap=None,
                    bm25_backend="bm25s",
                    ablation_only=is_ablation,
                )
            )
    a_base_id = format_config_id(
        "section_256", emb_default, "hybrid", per_doc_cap=None, bm25_backend="bm25s"
    )
    a_configs, a_trace = _run_or_resume("stage_a", stage_a_variants, a_base_id)
    traces["stage_a"] = a_trace
    winner_chunker = next(
        cfg.chunker for cfg in a_configs if cfg.config_id == a_trace.winner_config_id
    )

    # Pre-stage B: Pick better of the two verified small rerankers on Stage A winner (bm25s)
    pre_variants = [
        RetrievalVariantConfig(
            config_id=format_config_id(
                winner_chunker,
                emb_default,
                "hybrid+rerank",
                reranker=rr_model,
                rerank_pool_k=30,
                per_doc_cap=None,
                bm25_backend="bm25s",
            ),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="hybrid+rerank",
            reranker=rr_model,
            rerank_pool_k=30,
            fusion_pool_k=30,
            top_k=10,
            per_doc_cap=None,
            bm25_backend="bm25s",
        )
        for rr_model in SUPPORTED_SMALL_RERANKERS
    ]
    pre_configs, pre_trace = _run_or_resume("stage_b_pre", pre_variants, pre_variants[0].config_id)
    traces["stage_b_pre"] = pre_trace
    best_reranker = next(
        (
            cfg.reranker or SUPPORTED_SMALL_RERANKERS[0]
            for cfg in pre_configs
            if cfg.config_id == pre_trace.winner_config_id
        ),
        SUPPORTED_SMALL_RERANKERS[0],
    )

    # Stage B: Ablations (dense, bm25, rank_bm25, dense+rerank) + selectable bm25s hybrids
    b_variants: list[RetrievalVariantConfig] = [
        RetrievalVariantConfig(
            config_id=format_config_id(winner_chunker, emb_default, "dense", bm25_backend="bm25s"),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="dense",
            bm25_backend="bm25s",
            top_k=10,
            ablation_only=True,
        ),
        RetrievalVariantConfig(
            config_id=format_config_id(
                winner_chunker, emb_default, "bm25", bm25_backend="rank_bm25"
            ),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="bm25",
            bm25_backend="rank_bm25",
            top_k=10,
            ablation_only=True,
        ),
        RetrievalVariantConfig(
            config_id=format_config_id(winner_chunker, emb_default, "bm25", bm25_backend="bm25s"),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="bm25",
            bm25_backend="bm25s",
            top_k=10,
            ablation_only=True,
        ),
    ]
    for backend in ("rank_bm25", "bm25s"):
        for cap in (None, 2):
            b_variants.append(
                RetrievalVariantConfig(
                    config_id=format_config_id(
                        winner_chunker,
                        emb_default,
                        "hybrid",
                        per_doc_cap=cap,
                        bm25_backend=backend,  # type: ignore[arg-type]
                    ),
                    chunker=winner_chunker,
                    embedding_model=emb_default,
                    mode="hybrid",
                    per_doc_cap=cap,
                    bm25_backend=backend,  # type: ignore[arg-type]
                    fusion_pool_k=30,
                    top_k=10,
                    ablation_only=(backend == "rank_bm25"),
                )
            )
    b_variants.append(
        RetrievalVariantConfig(
            config_id=format_config_id(
                winner_chunker,
                emb_default,
                "dense+rerank",
                reranker=best_reranker,
                rerank_pool_k=30,
                per_doc_cap=None,
                bm25_backend="bm25s",
            ),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="dense+rerank",
            reranker=best_reranker,
            rerank_pool_k=30,
            bm25_backend="bm25s",
            top_k=10,
            ablation_only=True,
        )
    )
    for pool_k in (10, 20, 30):
        caps_for_pool = (None, 2) if pool_k == 30 else (None,)
        for cap in caps_for_pool:
            b_variants.append(
                RetrievalVariantConfig(
                    config_id=format_config_id(
                        winner_chunker,
                        emb_default,
                        "hybrid+rerank",
                        reranker=best_reranker,
                        rerank_pool_k=pool_k,
                        per_doc_cap=cap,
                        bm25_backend="bm25s",
                    ),
                    chunker=winner_chunker,
                    embedding_model=emb_default,
                    mode="hybrid+rerank",
                    reranker=best_reranker,
                    rerank_pool_k=pool_k,
                    fusion_pool_k=max(30, pool_k),
                    per_doc_cap=cap,
                    bm25_backend="bm25s",
                    top_k=10,
                )
            )

    b_base_id = format_config_id(winner_chunker, emb_default, "hybrid", bm25_backend="bm25s")
    b_configs, b_trace = _run_or_resume("stage_b", b_variants, b_base_id)
    traces["stage_b"] = b_trace
    b_winner_cfg = next(cfg for cfg in b_configs if cfg.config_id == b_trace.winner_config_id)
    b_runner_cfg = next(cfg for cfg in b_configs if cfg.config_id == b_trace.runner_up_config_id)

    # Stage C: Embedding comparison on Stage B winning mode/reranker/cap/backend
    c_models = ["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2"]
    if include_base:
        c_models.append("BAAI/bge-base-en-v1.5")

    c_variants: list[RetrievalVariantConfig] = []
    for em_model in c_models:
        active_model = embedder_override.model_name if embedder_override is not None else em_model
        idx_ref = _resolve_stage_c_index_ref(winner_chunker, em_model)
        idx_dir = index_base_dir / idx_ref
        if not (idx_dir / "manifest.json").exists():
            if build_missing:
                est_s, rate = _estimate_index_build_seconds(
                    chunker=winner_chunker, index_base_dir=index_base_dir
                )
                est_msg = (
                    f"estimated ~{est_s:.0f}s ({rate:.1f} chunks/s from existing manifest)"
                    if est_s is not None and rate is not None
                    else "estimated build time unavailable"
                )
                print(
                    f"[Stage C --build-missing] Building missing index '{idx_dir}' "
                    f"for model='{active_model}' ({est_msg})...",
                    flush=True,
                )
                logger.info(
                    "Building missing Stage C index",
                    extra={
                        "index_dir": str(idx_dir),
                        "model": active_model,
                        "estimated_seconds": round(est_s, 1) if est_s is not None else None,
                    },
                )
                chunk_cfg = load_chunking_config(chunking_configs_dir / f"{winner_chunker}.yaml")
                build_index(
                    documents_path=documents_path,
                    chunking_config=chunk_cfg,
                    out_dir=idx_dir,
                    model_name=active_model,
                    embedder=embedder_override,
                )
                built_indexes.append(idx_ref)
            elif is_smoke and em_model != DEFAULT_EMBED_MODEL:
                logger.info(
                    "Skipping unbuilt alternate Stage C index during --smoke",
                    extra={"index_ref": idx_ref, "model": em_model},
                )
                continue
            else:
                _assert_index_ready(
                    chunker=winner_chunker,
                    index_ref=idx_ref,
                    embedding_model=active_model,
                    corpus_sha256=corpus_sha256,
                    index_base_dir=index_base_dir,
                )
        else:
            _assert_index_ready(
                chunker=winner_chunker,
                index_ref=idx_ref,
                embedding_model=active_model,
                corpus_sha256=corpus_sha256,
                index_base_dir=index_base_dir,
            )

        pool_arg = b_winner_cfg.rerank_pool_k if "rerank" in b_winner_cfg.mode else None
        c_variants.append(
            RetrievalVariantConfig(
                config_id=format_config_id(
                    winner_chunker,
                    em_model
                    if embedder_override is None
                    else f"{active_model}_{STAGE_C_MODEL_SLUGS.get(em_model, 'alt')}",
                    b_winner_cfg.mode,
                    reranker=b_winner_cfg.reranker,
                    rerank_pool_k=pool_arg,
                    per_doc_cap=b_winner_cfg.per_doc_cap,
                    bm25_backend=b_winner_cfg.bm25_backend,
                ),
                chunker=winner_chunker,
                index_ref=idx_ref,
                embedding_model=active_model,
                mode=b_winner_cfg.mode,
                reranker=b_winner_cfg.reranker,
                rerank_pool_k=b_winner_cfg.rerank_pool_k,
                fusion_pool_k=b_winner_cfg.fusion_pool_k,
                per_doc_cap=b_winner_cfg.per_doc_cap,
                bm25_backend=b_winner_cfg.bm25_backend,
                top_k=b_winner_cfg.top_k,
            )
        )

    c_configs, c_trace = _run_or_resume("stage_c", c_variants, c_variants[0].config_id)
    traces["stage_c"] = c_trace

    selected_cfg = next(cfg for cfg in c_configs if cfg.config_id == c_trace.winner_config_id)
    baseline_cfg = next(cfg for cfg in a_configs if cfg.config_id == a_base_id)
    runner_up_cfg = (
        next(cfg for cfg in c_configs if cfg.config_id == c_trace.runner_up_config_id)
        if len(c_configs) > 1 and c_trace.runner_up_config_id != selected_cfg.config_id
        else b_runner_cfg
    )
    if runner_up_cfg.config_id == selected_cfg.config_id and len(b_configs) > 1:
        runner_up_cfg = next(cfg for cfg in b_configs if cfg.config_id != selected_cfg.config_id)

    selected_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    selected_payload = {
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "smoke_only": is_smoke,
        "selection_version": SELECTION_VERSION,
        "corpus_sha256": corpus_sha256,
        "eval_file_sha256": eval_sha256,
        "paraphrased_eval_file_sha256": para_sha256,
        "baseline": baseline_cfg.model_dump(),
        "selected": selected_cfg.model_dump(),
        "runner_up": runner_up_cfg.model_dump(),
        "stage_winners": {k: v.winner_config_id for k, v in traces.items()},
    }
    tmp_sel = selected_yaml_path.with_suffix(".yaml.tmp")
    tmp_sel.write_text(yaml.safe_dump(selected_payload, sort_keys=False), encoding="utf-8")
    tmp_sel.replace(selected_yaml_path)

    return StagedRunSummary(
        is_smoke=is_smoke,
        selected_yaml_path=selected_yaml_path,
        stage_traces=traces,
        selected_config=selected_cfg,
        runner_up_config=runner_up_cfg,
        baseline_config=baseline_cfg,
        skipped_stages=skipped_stages,
        built_indexes=built_indexes,
    )


def run_final_test_pipeline(
    *,
    selected_yaml_path: Path = Path("configs/experiments/selected.yaml"),
    eval_file_path: Path | None = None,
    paraphrased_file_path: Path | None = None,
    lock_file_path: Path | None = None,
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    index_base_dir: Path = Path("data/indexes"),
    mlruns_dir: Path = Path("mlruns"),
    out_results_dir: Path = Path("docs/results"),
    is_smoke: bool = False,
    force: bool = False,
    paraphrased_only: bool = False,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    embedder_override: Embedder | None = None,
    reranker_override: Reranker | None = None,
) -> dict[str, Any]:
    """Run final test once (or one logged paraphrased_only v2 refresh asserting originals)."""
    resolved_eval = eval_file_path or (
        Path("eval/smoke.jsonl") if is_smoke else Path("eval/test.jsonl")
    )
    if not resolved_eval.exists():
        hint = (
            "Run `make eval-smoke-export` first."
            if is_smoke
            else "Complete human review and run `make eval-finalize` first."
        )
        raise FileNotFoundError(f"Missing final test eval file '{resolved_eval}'. Fix: {hint}")

    if not selected_yaml_path.exists():
        cmd = "make run-stages SMOKE=1" if is_smoke else "make run-stages"
        raise FileNotFoundError(
            f"Missing selection file '{selected_yaml_path}'. Fix: run `{cmd}` first."
        )

    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)

    resolved_lock = lock_file_path or (
        Path("eval/smoke_final_test.lock.json") if is_smoke else Path("eval/final_test.lock.json")
    )
    prior_lock: dict[str, Any] | None = None
    if resolved_lock.exists():
        prior_lock = json.loads(resolved_lock.read_text(encoding="utf-8"))
        if paraphrased_only:
            logger.warning(
                "Final test PARAPHRASED_ONLY v2 refresh",
                extra={
                    "lock_path": str(resolved_lock),
                    "reason": "instrument defect in v1 paraphrase set",
                },
            )
        elif not force:
            raise RuntimeError(
                f"Final test lock '{resolved_lock}' already exists "
                f"(eval_sha256={prior_lock.get('eval_file_sha256')}). "
                "Held-out test runs are one-shot; pass `--force` to override (logged)."
            )
        else:
            logger.warning(
                "Final test lock overridden via --force",
                extra={"lock_path": str(resolved_lock), "eval_file": str(resolved_eval)},
            )
    elif paraphrased_only:
        raise FileNotFoundError(
            f"PARAPHRASED_ONLY requires an existing lock file '{resolved_lock}'."
        )

    sel_raw = yaml.safe_load(selected_yaml_path.read_text(encoding="utf-8")) or {}
    variants_raw: list[RetrievalVariantConfig] = [
        RetrievalVariantConfig.model_validate(sel_raw["baseline"]),
        RetrievalVariantConfig.model_validate(sel_raw["selected"]),
        RetrievalVariantConfig.model_validate(sel_raw["runner_up"]),
    ]
    # Preserve unique config_ids in order if two selections coincide
    variants: list[RetrievalVariantConfig] = []
    seen_ids: set[str] = set()
    for v in variants_raw:
        if v.config_id not in seen_ids:
            seen_ids.add(v.config_id)
            variants.append(v)

    # Validate all required indexes before launching evaluation
    for var in variants:
        if embedder_override is None:
            _assert_index_ready(
                chunker=var.chunker,
                index_ref=var.resolved_index_ref(),
                embedding_model=var.embedding_model,
                corpus_sha256=corpus_sha256,
                index_base_dir=index_base_dir,
            )

    examples = load_eval_examples(resolved_eval)
    resolved_para = paraphrased_file_path
    if resolved_para is None and not is_smoke:
        default_para = Path("eval/test_paraphrased.jsonl")
        if default_para.exists():
            resolved_para = default_para
    para_examples = (
        load_eval_examples(resolved_para)
        if resolved_para is not None and resolved_para.exists()
        else None
    )

    stage_name = (
        ("smoke_final_test_v2" if is_smoke else "final_test_v2")
        if paraphrased_only
        else ("smoke_final_test" if is_smoke else "final_test")
    )
    split_name = "smoke" if is_smoke else "test"
    results, trace = _run_batch(
        stage=stage_name,
        variants=variants,
        baseline_config_id=variants[0].config_id,
        examples=examples,
        eval_file_path=resolved_eval,
        corpus_sha256=corpus_sha256,
        split_name=split_name,
        is_smoke=is_smoke,
        index_base_dir=index_base_dir,
        mlruns_dir=mlruns_dir,
        out_results_dir=out_results_dir,
        embedder_cache={},
        reranker_cache={},
        embedder_override=embedder_override,
        reranker_override=reranker_override,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        paraphrased_examples=para_examples,
        paraphrased_file_path=resolved_para,
    )

    if paraphrased_only and prior_lock is not None:
        locked_orig = prior_lock.get("original_metrics", {})
        if not locked_orig:
            # Backfill comparison from results.json['stages']['final_test'] if lock predated Step 5c
            rjson_path = out_results_dir / "results.json"
            if rjson_path.exists():
                prev_stage = "smoke_final_test" if is_smoke else "final_test"
                prev_runs = (
                    json.loads(rjson_path.read_text(encoding="utf-8"))
                    .get("stages", {})
                    .get(prev_stage, {})
                    .get("runs", [])
                )
                locked_orig = {
                    str(run["config_id"]): {
                        "span_mrr": run["metrics"]["span_mrr"]["mean"],
                        "span_hit_at_10": run["metrics"]["span_hit_at_10"]["mean"],
                    }
                    for run in prev_runs
                    if "config_id" in run and "metrics" in run
                }
        for res in results:
            cid = res.config.config_id
            if cid not in locked_orig:
                continue
            exp_mrr = float(locked_orig[cid]["span_mrr"])
            got_mrr = float(res.metric_summaries["span_mrr"]["mean"])
            exp_h10 = float(locked_orig[cid]["span_hit_at_10"])
            got_h10 = float(res.metric_summaries["span_hit_at_10"]["mean"])
            if abs(got_mrr - exp_mrr) > 1e-4 or abs(got_h10 - exp_h10) > 1e-4:
                raise AssertionError(
                    f"PARAPHRASED_ONLY original-metric mismatch for '{cid}': "
                    f"span_mrr got={got_mrr:.4f} expected={exp_mrr:.4f}, "
                    f"span_hit@10 got={got_h10:.4f} expected={exp_h10:.4f}"
                )

    git_sha, git_dirty = _get_git_info()
    lock_payload: dict[str, Any] = {
        "locked_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "smoke_only": is_smoke,
        "forced": force,
        "paraphrased_only": paraphrased_only,
        "refresh_reason": ("instrument defect in v1 paraphrase set" if paraphrased_only else ""),
        "eval_file": str(resolved_eval),
        "eval_file_sha256": results[0].eval_file_sha256,
        "corpus_sha256": corpus_sha256,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "winner_config_id": trace.winner_config_id,
        "mlflow_run_ids": {r.config.config_id: r.mlflow_run_id for r in results},
        "original_metrics": {
            r.config.config_id: {
                "span_mrr": r.metric_summaries["span_mrr"]["mean"],
                "span_hit_at_10": r.metric_summaries["span_hit_at_10"]["mean"],
            }
            for r in results
        },
    }
    if prior_lock is not None:
        history = list(prior_lock.get("previous_locks", []))
        history.append(
            {
                "locked_at": prior_lock.get("locked_at"),
                "eval_file_sha256": prior_lock.get("eval_file_sha256"),
                "winner_config_id": prior_lock.get("winner_config_id"),
            }
        )
        lock_payload["previous_locks"] = history

    resolved_lock.parent.mkdir(parents=True, exist_ok=True)
    tmp_lock = resolved_lock.with_suffix(".json.tmp")
    tmp_lock.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    tmp_lock.replace(resolved_lock)
    return lock_payload
