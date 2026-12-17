"""Staged experiment pipeline automation (`make run-stages`, `make run-final-test`)."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from evidence_desk.eval.experiments import (
    ConfigEvalResult,
    RetrievalVariantConfig,
    StageSelectionTrace,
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
from evidence_desk.retrieval.index_io import _get_git_info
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
    trace = select_stage_winner(results, bootstrap_resamples=bootstrap_resamples, seed=seed)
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
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    chunking_configs_dir: Path = Path("configs/chunking"),
    index_base_dir: Path = Path("data/indexes"),
    mlruns_dir: Path = Path("mlruns"),
    out_results_dir: Path = Path("docs/results"),
    selected_yaml_path: Path = Path("configs/experiments/selected.yaml"),
    is_smoke: bool = False,
    include_base: bool = False,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    embedder_override: Embedder | None = None,
    reranker_override: Reranker | None = None,
) -> StagedRunSummary:
    """Execute Stage A -> Stage B Pre -> Stage B -> Stage C with fail-fast validation."""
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

    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)
    examples = load_eval_examples(resolved_eval)
    if not any(ex.type in {"single_doc", "multi_doc"} for ex in examples):
        raise ValueError(f"Eval file '{resolved_eval}' contains no single_doc or multi_doc items")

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

    # Stage A: Chunkers x {dense, hybrid}
    stage_a_variants: list[RetrievalVariantConfig] = []
    for ch in chunkers:
        for mode in ("dense", "hybrid"):
            stage_a_variants.append(
                RetrievalVariantConfig(
                    config_id=format_config_id(
                        ch, emb_default, mode, rerank_pool_k=None, per_doc_cap=None
                    ),
                    chunker=ch,
                    embedding_model=emb_default,
                    mode=mode,  # type: ignore[arg-type]
                    top_k=10,
                    fusion_pool_k=30,
                    per_doc_cap=None,
                    bm25_backend="rank_bm25",
                )
            )
    a_base_id = format_config_id(
        "section_256", emb_default, "hybrid", rerank_pool_k=None, per_doc_cap=None
    )
    a_results, a_trace = _run_batch(
        stage=f"{stage_prefix}stage_a",
        variants=stage_a_variants,
        baseline_config_id=a_base_id,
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
    )
    traces["stage_a"] = a_trace
    winner_chunker = next(
        r.config.chunker for r in a_results if r.config.config_id == a_trace.winner_config_id
    )

    # Pre-stage B: Pick better of the two verified small rerankers on Stage A winner
    pre_variants = [
        RetrievalVariantConfig(
            config_id=format_config_id(
                winner_chunker,
                emb_default,
                "hybrid+rerank",
                reranker=rr_model,
                rerank_pool_k=30,
                per_doc_cap=None,
                bm25_backend="rank_bm25",
            ),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="hybrid+rerank",
            reranker=rr_model,
            rerank_pool_k=30,
            fusion_pool_k=30,
            top_k=10,
            per_doc_cap=None,
            bm25_backend="rank_bm25",
        )
        for rr_model in SUPPORTED_SMALL_RERANKERS
    ]
    pre_results, pre_trace = _run_batch(
        stage=f"{stage_prefix}stage_b_pre",
        variants=pre_variants,
        baseline_config_id=pre_variants[0].config_id,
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
    )
    traces["stage_b_pre"] = pre_trace
    best_reranker = next(
        (
            r.config.reranker or SUPPORTED_SMALL_RERANKERS[0]
            for r in pre_results
            if r.config.config_id == pre_trace.winner_config_id
        ),
        SUPPORTED_SMALL_RERANKERS[0],
    )

    # Stage B: Trimmed grid on Stage A winner
    b_variants: list[RetrievalVariantConfig] = [
        RetrievalVariantConfig(
            config_id=format_config_id(winner_chunker, emb_default, "dense"),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="dense",
            top_k=10,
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
        ),
        RetrievalVariantConfig(
            config_id=format_config_id(winner_chunker, emb_default, "bm25", bm25_backend="bm25s"),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="bm25",
            bm25_backend="bm25s",
            top_k=10,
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
            ),
            chunker=winner_chunker,
            embedding_model=emb_default,
            mode="dense+rerank",
            reranker=best_reranker,
            rerank_pool_k=30,
            top_k=10,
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
                        bm25_backend="rank_bm25",
                    ),
                    chunker=winner_chunker,
                    embedding_model=emb_default,
                    mode="hybrid+rerank",
                    reranker=best_reranker,
                    rerank_pool_k=pool_k,
                    fusion_pool_k=max(30, pool_k),
                    per_doc_cap=cap,
                    bm25_backend="rank_bm25",
                    top_k=10,
                )
            )

    b_base_id = format_config_id(winner_chunker, emb_default, "hybrid", bm25_backend="rank_bm25")
    b_results, b_trace = _run_batch(
        stage=f"{stage_prefix}stage_b",
        variants=b_variants,
        baseline_config_id=b_base_id,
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
    )
    traces["stage_b"] = b_trace
    b_winner_cfg = next(
        r.config for r in b_results if r.config.config_id == b_trace.winner_config_id
    )
    b_runner_cfg = next(
        r.config for r in b_results if r.config.config_id == b_trace.runner_up_config_id
    )

    # Stage C: Embedding comparison on Stage B winning mode/reranker/cap/backend
    c_models = ["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2"]
    if include_base:
        c_models.append("BAAI/bge-base-en-v1.5")

    c_variants: list[RetrievalVariantConfig] = []
    for em_model in c_models:
        active_model = embedder_override.model_name if embedder_override is not None else em_model
        idx_ref = _resolve_stage_c_index_ref(winner_chunker, em_model)
        if not (index_base_dir / idx_ref / "manifest.json").exists():
            if is_smoke and em_model != DEFAULT_EMBED_MODEL:
                logger.info(
                    "Skipping unbuilt alternate Stage C index during --smoke",
                    extra={"index_ref": idx_ref, "model": em_model},
                )
                continue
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

        c_variants.append(
            RetrievalVariantConfig(
                config_id=format_config_id(
                    winner_chunker,
                    em_model
                    if embedder_override is None
                    else f"{active_model}_{STAGE_C_MODEL_SLUGS.get(em_model, 'alt')}",
                    b_winner_cfg.mode,
                    reranker=b_winner_cfg.reranker,
                    rerank_pool_k=b_winner_cfg.rerank_pool_k,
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

    c_results, c_trace = _run_batch(
        stage=f"{stage_prefix}stage_c",
        variants=c_variants,
        baseline_config_id=c_variants[0].config_id,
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
    )
    traces["stage_c"] = c_trace

    selected_cfg = next(
        r.config for r in c_results if r.config.config_id == c_trace.winner_config_id
    )
    baseline_cfg = next(r.config for r in a_results if r.config.config_id == a_base_id)
    runner_up_cfg = (
        next(r.config for r in c_results if r.config.config_id == c_trace.runner_up_config_id)
        if len(c_results) > 1 and c_trace.runner_up_config_id != selected_cfg.config_id
        else b_runner_cfg
    )
    if runner_up_cfg.config_id == selected_cfg.config_id and len(b_results) > 1:
        runner_up_cfg = next(
            r.config for r in b_results if r.config.config_id != selected_cfg.config_id
        )

    selected_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    selected_payload = {
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "smoke_only": is_smoke,
        "corpus_sha256": corpus_sha256,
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
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    embedder_override: Embedder | None = None,
    reranker_override: Reranker | None = None,
) -> dict[str, Any]:
    """Run final test once on baseline, selected winner, and runner-up with a hash lock."""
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
        if not force:
            raise RuntimeError(
                f"Final test lock '{resolved_lock}' already exists "
                f"(eval_sha256={prior_lock.get('eval_file_sha256')}). "
                "Held-out test runs are one-shot; pass `--force` to override (logged)."
            )
        logger.warning(
            "Final test lock overridden via --force",
            extra={"lock_path": str(resolved_lock), "eval_file": str(resolved_eval)},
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

    stage_name = "smoke_final_test" if is_smoke else "final_test"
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

    git_sha, git_dirty = _get_git_info()
    lock_payload: dict[str, Any] = {
        "locked_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "smoke_only": is_smoke,
        "forced": force,
        "eval_file": str(resolved_eval),
        "eval_file_sha256": results[0].eval_file_sha256,
        "corpus_sha256": corpus_sha256,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "winner_config_id": trace.winner_config_id,
        "mlflow_run_ids": {r.config.config_id: r.mlflow_run_id for r in results},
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
