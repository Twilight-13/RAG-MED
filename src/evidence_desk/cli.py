"""Command-line interface for evidence-desk ingestion, reporting, indexing, and search."""

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from evidence_desk.config import LogSettings, Settings, load_corpus_config
from evidence_desk.eval import (
    build_dev_extra,
    calibrate_retrieval_gate,
    compute_judge_agreement,
    export_judge_audit,
    export_smoke_eval_set,
    finalize_eval_set,
    generate_eval_candidates,
    generate_paraphrase_set,
    load_experiment_suite,
    merge_export_review_csv,
    pool_eval_evidence,
    run_answer_evaluation,
    run_experiment_suite,
    run_final_test_pipeline,
    run_hard_check,
    run_staged_pipeline,
    upgrade_eval_candidates,
)
from evidence_desk.ingestion import NCBIClient, run_ingestion, write_corpus_report
from evidence_desk.llm import LLMClient, load_llm_config
from evidence_desk.rag import adopt_selected_config, load_pipeline_config
from evidence_desk.retrieval import (
    DEFAULT_EMBED_MODEL,
    FastEmbedder,
    build_all_indexes,
    build_index,
    load_chunking_config,
    search_index,
)
from evidence_desk.utils import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="evidence-desk",
        description="Evidence-grounded RAG corpus ingestion and retrieval CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = subparsers.add_parser("ingest", help="Search PMC OA and ingest JATS articles.")
    ingest_cmd.add_argument(
        "--config",
        type=Path,
        default=Path("configs/medical.yaml"),
        help="Path to the corpus YAML configuration file.",
    )
    ingest_cmd.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of verified articles to save (overrides config max_articles).",
    )

    report_cmd = subparsers.add_parser("report", help="Generate corpus statistics markdown report.")
    report_cmd.add_argument(
        "--config",
        type=Path,
        default=Path("configs/medical.yaml"),
        help="Path to the corpus YAML configuration file.",
    )

    build_cmd = subparsers.add_parser(
        "build-index",
        help="Chunk documents.jsonl and build dense + BM25 retrieval indexes.",
    )
    build_cmd.add_argument(
        "--config",
        type=str,
        default="section_256",
        help="Chunking config name under configs/chunking/ or path to YAML file.",
    )
    build_cmd.add_argument(
        "--corpus-config",
        type=Path,
        default=Path("configs/medical.yaml"),
        help="Corpus YAML path used to locate documents.jsonl by default.",
    )
    build_cmd.add_argument(
        "--documents",
        type=Path,
        default=None,
        help="Optional explicit path to documents.jsonl.",
    )
    build_cmd.add_argument(
        "--model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help="fastembed model name (default: BAAI/bge-small-en-v1.5).",
    )
    build_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory (default: data/indexes/<config_name>).",
    )
    build_cmd.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="Default RRF smoothing constant stored in manifest.json.",
    )

    build_all_cmd = subparsers.add_parser(
        "build-all-indexes",
        help="Build missing chunking indexes and skip any matching corpus_sha256.",
    )
    build_all_cmd.add_argument("--configs-dir", type=Path, default=Path("configs/chunking"))
    build_all_cmd.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    build_all_cmd.add_argument("--documents", type=Path, default=None)
    build_all_cmd.add_argument("--model", type=str, default=DEFAULT_EMBED_MODEL)
    build_all_cmd.add_argument("--out-base-dir", type=Path, default=Path("data/indexes"))
    build_all_cmd.add_argument("--rrf-k", type=int, default=60)

    search_cmd = subparsers.add_parser(
        "search",
        help="Search a built index using dense, bm25, hybrid, dense+rerank, or hybrid+rerank.",
    )
    search_cmd.add_argument(
        "--index",
        type=str,
        default="section_256",
        help="Index name under data/indexes/ or explicit index directory.",
    )
    search_cmd.add_argument(
        "--query",
        type=str,
        required=True,
        help="Query string to search.",
    )
    search_cmd.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of top results to return.",
    )
    search_cmd.add_argument(
        "--mode",
        choices=["dense", "bm25", "hybrid", "dense+rerank", "hybrid+rerank"],
        default="hybrid",
        help="Retrieval mode.",
    )
    search_cmd.add_argument(
        "--rrf-k",
        type=int,
        default=None,
        help="Optional override for RRF constant k (default: manifest value).",
    )
    search_cmd.add_argument("--reranker", type=str, default=None)
    search_cmd.add_argument("--bm25-backend", default="rank_bm25")
    search_cmd.add_argument("--per-doc-cap", type=int, default=None)
    search_cmd.add_argument("--pool-k", type=int, default=30)

    usage_cmd = subparsers.add_parser(
        "llm-usage",
        help="Print today's UTC LLM requests and tokens per (provider, model) against caps.",
    )
    usage_cmd.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))

    ev_gen = subparsers.add_parser(
        "eval-generate",
        help="Generate stratified eval candidates from the frozen corpus.",
    )
    ev_gen.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ev_gen.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    ev_gen.add_argument("--index", type=Path, default=Path("data/indexes/section_256"))
    ev_gen.add_argument("--out", type=Path, default=Path("eval/candidates.jsonl"))
    ev_gen.add_argument("--seed", type=int, default=42)
    ev_gen.add_argument("--bypass-cache", action="store_true")

    ev_upg = subparsers.add_parser(
        "eval-upgrade",
        help="Filter candidates and fill targets in priority order (hard -> multi -> single).",
    )
    ev_upg.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ev_upg.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    ev_upg.add_argument("--index", type=Path, default=Path("data/indexes/section_256"))
    ev_upg.add_argument("--candidates", type=Path, default=Path("eval/candidates.jsonl"))
    ev_upg.add_argument("--out", type=Path, default=None)
    ev_upg.add_argument("--target-single", type=int, default=75)
    ev_upg.add_argument("--target-multi", type=int, default=18)
    ev_upg.add_argument("--target-hard", type=int, default=24)
    ev_upg.add_argument("--seed", type=int, default=42)
    ev_upg.add_argument("--bypass-cache", action="store_true")

    ev_pool = subparsers.add_parser(
        "eval-pool",
        help="Pool hybrid+dense evidence after human review on keep/edit items.",
    )
    ev_pool.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ev_pool.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    ev_pool.add_argument("--index", type=Path, default=Path("data/indexes/section_256"))
    ev_pool.add_argument("--review-csv", type=Path, default=Path("eval/review/review.csv"))
    ev_pool.add_argument("--candidates", type=Path, default=Path("eval/candidates.jsonl"))
    ev_pool.add_argument("--flags-csv", type=Path, default=Path("eval/review/pool_flags.csv"))
    ev_pool.add_argument("--bypass-cache", action="store_true")

    ev_hc = subparsers.add_parser(
        "eval-hard-check",
        help="No-LLM hybrid bm25s top-5 audit for kept unanswerable_hard rows.",
    )
    ev_hc.add_argument("--review-csv", type=Path, default=Path("eval/review/review.csv"))
    ev_hc.add_argument("--index", type=Path, default=Path("data/indexes/section_256"))
    ev_hc.add_argument("--out", type=Path, default=Path("eval/review/hard_check.md"))
    ev_hc.add_argument("--top-k", type=int, default=5)

    ev_rev = subparsers.add_parser(
        "eval-review-sheet",
        help="Export eval/candidates.jsonl to eval/review/review.csv (UTF-8-SIG).",
    )
    ev_rev.add_argument("--candidates", type=Path, default=Path("eval/candidates.jsonl"))
    ev_rev.add_argument("--out", type=Path, default=Path("eval/review/review.csv"))

    ev_fin = subparsers.add_parser(
        "eval-finalize",
        help="Finalize reviewed eval sheet into stratified dev/test splits.",
    )
    ev_fin.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ev_fin.add_argument("--review-csv", type=Path, default=Path("eval/review/review.csv"))
    ev_fin.add_argument("--candidates", type=Path, default=Path("eval/candidates.jsonl"))
    ev_fin.add_argument("--out-dir", type=Path, default=Path("eval"))
    ev_fin.add_argument("--seed", type=int, default=42)
    ev_fin.add_argument("--dev-size", type=int, default=30)

    ev_dext = subparsers.add_parser(
        "eval-dev-extra",
        help="Build eval/dev_extra.jsonl tuning set (unanswerable/advice only, disjoint).",
    )
    ev_dext.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ev_dext.add_argument("--review-csv", type=Path, default=Path("eval/review/review.csv"))
    ev_dext.add_argument("--candidates", type=Path, default=Path("eval/candidates.jsonl"))
    ev_dext.add_argument("--dev-file", type=Path, default=Path("eval/dev.jsonl"))
    ev_dext.add_argument("--test-file", type=Path, default=Path("eval/test.jsonl"))
    ev_dext.add_argument("--index", type=Path, default=Path("data/indexes/section_256"))
    ev_dext.add_argument("--out", type=Path, default=Path("eval/dev_extra.jsonl"))
    ev_dext.add_argument("--out-manifest", type=Path, default=Path("eval/dev_extra_manifest.json"))
    ev_dext.add_argument("--top-k", type=int, default=5)

    ev_smoke = subparsers.add_parser(
        "eval-smoke-export",
        help="Export answerable rows from eval/candidates.jsonl to eval/smoke.jsonl.",
    )
    ev_smoke.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ev_smoke.add_argument("--candidates", type=Path, default=Path("eval/candidates.jsonl"))
    ev_smoke.add_argument("--out", type=Path, default=Path("eval/smoke.jsonl"))

    ev_ret = subparsers.add_parser(
        "eval-retrieve",
        help="Run config-driven retrieval evaluation with MLflow and static markdown/JSON reports.",
    )
    ev_ret.add_argument(
        "--suite",
        type=Path,
        default=Path("configs/experiments/smoke_existing.yaml"),
    )
    ev_ret.add_argument("--eval-file", type=Path, default=Path("eval/smoke.jsonl"))
    ev_ret.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ev_ret.add_argument("--index-base-dir", type=Path, default=Path("data/indexes"))
    ev_ret.add_argument("--mlruns-dir", type=Path, default=Path("mlruns"))
    ev_ret.add_argument("--out-dir", type=Path, default=Path("docs/results"))
    ev_ret.add_argument("--bootstrap-resamples", type=int, default=1000)
    ev_ret.add_argument("--seed", type=int, default=42)
    ev_ret.add_argument("--smoke", action="store_true")

    rs_cmd = subparsers.add_parser(
        "run-stages",
        help="Run staged retrieval evaluation (Stage A -> Pre-B -> B -> C).",
    )
    rs_cmd.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    rs_cmd.add_argument("--eval-file", type=Path, default=None)
    rs_cmd.add_argument("--paraphrased-file", type=Path, default=None)
    rs_cmd.add_argument("--chunking-configs-dir", type=Path, default=Path("configs/chunking"))
    rs_cmd.add_argument("--index-base-dir", type=Path, default=Path("data/indexes"))
    rs_cmd.add_argument("--mlruns-dir", type=Path, default=Path("mlruns"))
    rs_cmd.add_argument("--out-dir", type=Path, default=Path("docs/results"))
    rs_cmd.add_argument(
        "--selected-yaml",
        type=Path,
        default=Path("configs/experiments/selected.yaml"),
    )
    rs_cmd.add_argument("--smoke", action="store_true")
    rs_cmd.add_argument("--include-base", action="store_true")
    rs_cmd.add_argument("--build-missing", action="store_true")
    rs_cmd.add_argument(
        "--rerun-stage",
        type=str,
        default=None,
        help="Force re-running one stage (stage_a, stage_b_pre, stage_b, or stage_c).",
    )
    rs_cmd.add_argument("--bootstrap-resamples", type=int, default=1000)
    rs_cmd.add_argument("--seed", type=int, default=42)

    ft_cmd = subparsers.add_parser(
        "run-final-test",
        help="Run held-out final test ONCE for baseline, selected winner, and runner-up.",
    )
    ft_cmd.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ft_cmd.add_argument(
        "--selected-yaml",
        type=Path,
        default=Path("configs/experiments/selected.yaml"),
    )
    ft_cmd.add_argument("--eval-file", type=Path, default=None)
    ft_cmd.add_argument("--paraphrased-file", type=Path, default=None)
    ft_cmd.add_argument("--lock-file", type=Path, default=None)
    ft_cmd.add_argument("--index-base-dir", type=Path, default=Path("data/indexes"))
    ft_cmd.add_argument("--mlruns-dir", type=Path, default=Path("mlruns"))
    ft_cmd.add_argument("--out-dir", type=Path, default=Path("docs/results"))
    ft_cmd.add_argument("--smoke", action="store_true")
    ft_cmd.add_argument("--force", action="store_true")
    ft_cmd.add_argument("--paraphrased-only", action="store_true")
    ft_cmd.add_argument("--bootstrap-resamples", type=int, default=1000)
    ft_cmd.add_argument("--seed", type=int, default=42)

    para_cmd = subparsers.add_parser(
        "eval-paraphrase",
        help="Generate and verify paraphrased evaluation sets (Gemini rewrite + Groq Qwen check).",
    )
    para_cmd.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    para_cmd.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    para_cmd.add_argument("--split", choices=["all", "dev", "test"], default="all")
    para_cmd.add_argument("--eval-file", type=Path, default=None)
    para_cmd.add_argument("--out", type=Path, default=None)
    para_cmd.add_argument("--bypass-cache", action="store_true")
    para_cmd.add_argument("--min-gemini-remaining", type=int, default=0)

    ad_cmd = subparsers.add_parser(
        "adopt-selected",
        help="Copy non-SMOKE selected.yaml retrieval config into configs/pipeline.yaml.",
    )
    ad_cmd.add_argument(
        "--selected-yaml",
        type=Path,
        default=Path("configs/experiments/selected.yaml"),
    )
    ad_cmd.add_argument(
        "--pipeline-yaml",
        type=Path,
        default=Path("configs/pipeline.yaml"),
    )

    cg_cmd = subparsers.add_parser(
        "calibrate-gate",
        help="Calibrate retrieval cosine gate threshold from dev telemetry.",
    )
    cg_cmd.add_argument("--eval-file", type=Path, default=Path("eval/dev.jsonl"))
    cg_cmd.add_argument("--pipeline-config", type=Path, default=Path("configs/pipeline.yaml"))
    cg_cmd.add_argument("--out", type=Path, default=Path("configs/gate.yaml"))
    cg_cmd.add_argument("--index-base-dir", type=Path, default=Path("data/indexes"))
    cg_cmd.add_argument("--min-pass-rate", type=float, default=0.95)

    ea_cmd = subparsers.add_parser(
        "eval-answers",
        help="Evaluate RAG answer quality and refusal across prompt variants.",
    )
    ea_cmd.add_argument("--split", choices=["dev", "test"], default="dev")
    ea_cmd.add_argument("--variant", choices=["A", "B", "C", "D", "E", "all"], default=None)
    ea_cmd.add_argument("--eval-file", type=Path, default=None)
    ea_cmd.add_argument("--corpus-config", type=Path, default=Path("configs/medical.yaml"))
    ea_cmd.add_argument("--llm-config", type=Path, default=Path("configs/llm.yaml"))
    ea_cmd.add_argument("--pipeline-config", type=Path, default=Path("configs/pipeline.yaml"))
    ea_cmd.add_argument("--gate-config", type=Path, default=Path("configs/gate.yaml"))
    ea_cmd.add_argument("--index-base-dir", type=Path, default=Path("data/indexes"))
    ea_cmd.add_argument("--state-dir", type=Path, default=Path("data/cache/eval"))
    ea_cmd.add_argument("--mlruns-dir", type=Path, default=Path("mlruns"))
    ea_cmd.add_argument("--out-dir", type=Path, default=Path("docs/results"))
    ea_cmd.add_argument("--lock-file", type=Path, default=Path("eval/answers_test.lock.json"))
    ea_cmd.add_argument("--force", action="store_true")
    ea_cmd.add_argument("--bypass-cache", action="store_true")
    ea_cmd.add_argument("--judge-version", choices=["v1", "v2"], default=None)
    ea_cmd.add_argument("--min-gemini-remaining", type=int, default=0)

    ja_cmd = subparsers.add_parser(
        "judge-audit",
        help="Export 20 stratified answerable rows to eval/judge_audit.csv.",
    )
    ja_cmd.add_argument(
        "--state-jsonl", type=Path, default=Path("data/cache/eval/answers_dev_B.jsonl")
    )
    ja_cmd.add_argument("--out", type=Path, default=Path("eval/judge_audit.csv"))
    ja_cmd.add_argument("--sample-size", type=int, default=20)
    ja_cmd.add_argument("--seed", type=int, default=42)

    jagr_cmd = subparsers.add_parser(
        "judge-agreement",
        help="Compute human-vs-judge agreement from filled eval/judge_audit.csv.",
    )
    jagr_cmd.add_argument("--audit-csv", type=Path, default=Path("eval/judge_audit.csv"))

    subparsers.add_parser(
        "judge-regression",
        help="Run Step 5d Judge v2 regression check on the 20 audited dev rows (passage mode).",
    )

    ml_ui = subparsers.add_parser(
        "mlflow-ui",
        help="Launch the local MLflow tracking UI against mlruns/.",
    )
    ml_ui.add_argument("--mlruns-dir", type=Path, default=Path("mlruns"))
    ml_ui.add_argument("--port", type=int, default=5000)
    return parser


def _preview_text(text: str, limit: int = 200) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[:limit].rstrip() + "..."


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        corpus_cfg = load_corpus_config(args.config)
        if args.limit is not None and args.limit <= 0:
            parser.error("--limit must be a positive integer")
        settings = Settings()
        run_id = configure_logging(level=settings.log_level, log_format=settings.log_format)
        logger = get_logger(__name__)
        logger.info(
            "Starting ingestion",
            extra={"topic": corpus_cfg.topic, "limit": args.limit or corpus_cfg.max_articles},
        )
        with NCBIClient(
            email=settings.ncbi_email,
            tool=settings.ncbi_tool,
            api_key=settings.ncbi_api_key,
            base_url=corpus_cfg.eutils_base_url,
            timeout_seconds=corpus_cfg.request_timeout_seconds,
            max_retries=corpus_cfg.max_retries,
        ) as client:
            stats = run_ingestion(corpus_cfg, client=client, limit=args.limit)
        print(
            f"[run_id={run_id}] Wrote {stats.records_written} records to {stats.output_path} "
            f"(candidates={stats.candidates_found}, skipped={stats.skipped_by_reason})"
        )
        return 0

    if args.command == "report":
        corpus_cfg = load_corpus_config(args.config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        report_path = write_corpus_report(
            documents_path=corpus_cfg.documents_path,
            report_path=corpus_cfg.report_path,
            topic=corpus_cfg.topic,
        )
        print(f"[run_id={run_id}] Generated corpus report at {report_path}")
        return 0

    if args.command == "build-index":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        chunk_cfg = load_chunking_config(args.config)
        docs_path = args.documents or load_corpus_config(args.corpus_config).documents_path
        manifest = build_index(
            documents_path=docs_path,
            chunking_config=chunk_cfg,
            out_dir=args.out_dir,
            model_name=args.model,
            rrf_k=args.rrf_k,
        )
        print(
            f"[run_id={run_id}] Built index '{manifest['index_name']}' "
            f"(docs={manifest['doc_count']}, chunks={manifest['chunk_count']}, "
            f"model={manifest['model_name']}, build_s={manifest['build_seconds']}, "
            f"embed_s={manifest['embed_seconds']})"
        )
        return 0

    if args.command == "build-all-indexes":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        corpus_cfg = load_corpus_config(args.corpus_config)
        docs_path = args.documents or corpus_cfg.documents_path
        summaries = build_all_indexes(
            documents_path=docs_path,
            configs_dir=args.configs_dir,
            out_base_dir=args.out_base_dir,
            corpus_manifest_path=corpus_cfg.corpus_manifest_path,
            model_name=args.model,
            rrf_k=args.rrf_k,
        )
        print(f"[run_id={run_id}] build-all-indexes completed:")
        for item in summaries:
            print(
                f"  {item['index_name']}: status={item['status']} "
                f"chunks={item['chunk_count']} ({item['manifest_path']})"
            )
        return 0

    if args.command == "search":
        if args.k <= 0:
            parser.error("--k must be a positive integer")
        if not args.query.strip():
            parser.error("--query must not be empty")
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        result = search_index(
            index_ref=args.index,
            query=args.query,
            top_k=args.k,
            mode=args.mode,
            rrf_k=args.rrf_k,
            rerank_model=args.reranker,
            bm25_backend=args.bm25_backend,
            fusion_pool_k=args.pool_k,
            rerank_pool_k=args.pool_k,
            per_doc_cap=args.per_doc_cap,
        )
        print(
            f"[run_id={run_id}] index={result.index_name} mode={result.mode} "
            f"k={args.k} query={result.query!r}"
        )
        for hit in result.hits:
            print(
                f"#{hit.rank} score={hit.score:.4f} pmcid={hit.chunk.pmcid} "
                f'heading="{hit.chunk.heading_path}"'
            )
            print(f"   {_preview_text(hit.chunk.text, limit=200)}")
            print(f"   Citation: {hit.citation}")
        timings = result.timings_ms
        print(
            f"Latencies (ms): load={timings['load_ms']} embed={timings['embed_ms']} "
            f"dense={timings['dense_ms']} bm25={timings['bm25_ms']} "
            f"fusion={timings['fusion_ms']} rerank={timings['rerank_ms']} "
            f"total={timings['total_ms']}"
        )
        return 0

    if args.command == "llm-usage":
        from datetime import UTC, datetime

        llm_cfg = load_llm_config(args.llm_config)
        client = LLMClient(llm_cfg)
        rows = client.all_daily_usage()
        print(
            f"LLM usage (Gemini: UTC calendar day; Groq: rolling 24h; "
            f"UTC date={client._limiter.current_day()}):"
        )
        for row in rows:
            tpd_cap = row["tpd_cap"]
            tok_part = (
                f"{row['daily_tokens']}/{tpd_cap} tok "
                f"(rem={row['tokens_remaining']}, reserve={row['reserve_tokens']})"
                if tpd_cap is not None
                else f"{row['daily_tokens']} tok (tpd=unbounded)"
            )
            status = (
                "EXHAUSTED"
                if row["requests_exhausted"]
                else ("BELOW_RESERVE" if row["below_reserve"] else "OK")
            )
            oldest_ts = row.get("oldest_call_ts")
            oldest_str = (
                datetime.fromtimestamp(float(oldest_ts), tz=UTC).isoformat(timespec="seconds")
                if oldest_ts is not None
                else "none"
            )
            secs_free = float(row.get("seconds_until_free") or 0.0)
            if secs_free > 0.0 and row.get("next_slot_free_ts") is not None:
                free_iso = datetime.fromtimestamp(
                    float(row["next_slot_free_ts"]), tz=UTC
                ).isoformat(timespec="seconds")
                mins = int(round(secs_free / 60.0))
                hrs, rem_m = divmod(mins, 60)
                free_str = f"{free_iso} (in {hrs}h{rem_m:02d}m)"
            else:
                free_str = "now"
            win_mode = row.get("window_mode", "calendar_day_utc")
            print(
                f"  {row['provider']}/{row['model']} [{win_mode}]: "
                f"req={row['daily_requests']}/{row['rpd_cap']} (rem={row['requests_remaining']}) "
                f"| {tok_part} | transient_errors={row['transient_errors']} | status={status}\n"
                f"    oldest_in_window={oldest_str} | next_slot_free={free_str}"
            )
        return 0

    if args.command == "eval-generate":
        corpus_cfg = load_corpus_config(args.corpus_config)
        llm_cfg = load_llm_config(args.llm_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        embedder = FastEmbedder(model_name=DEFAULT_EMBED_MODEL)
        with LLMClient(llm_cfg) as llm_client:
            summary = generate_eval_candidates(
                documents_path=corpus_cfg.documents_path,
                corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                index_dir=args.index,
                out_path=args.out,
                llm_client=llm_client,
                embedder=embedder,
                seed=args.seed,
                bypass_cache=args.bypass_cache,
            )
        print(
            f"[run_id={run_id}] Wrote candidates to {summary.output_path} | "
            f"counts={summary.counts_by_type} quote_drops={summary.quote_drops}/"
            f"{summary.quote_attempts} ({summary.quote_drop_rate:.2%}) "
            f"dedupe_drops={summary.dedupe_drops}"
        )
        return 0

    if args.command == "eval-upgrade":
        corpus_cfg = load_corpus_config(args.corpus_config)
        llm_cfg = load_llm_config(args.llm_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        embedder = FastEmbedder(model_name=DEFAULT_EMBED_MODEL)
        with LLMClient(llm_cfg) as llm_client:
            up_summary = upgrade_eval_candidates(
                candidates_path=args.candidates,
                documents_path=corpus_cfg.documents_path,
                corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                index_dir=args.index,
                out_path=args.out,
                llm_client=llm_client,
                embedder=embedder,
                target_single_doc=args.target_single,
                target_multi_doc=args.target_multi,
                target_unanswerable_hard=args.target_hard,
                seed=args.seed,
                bypass_cache=args.bypass_cache,
            )
            groq_usage = {
                row["model"]: {
                    "req": f"{row['daily_requests']}/{row['rpd_cap']}",
                    "tok": f"{row['daily_tokens']}/{row['tpd_cap']}",
                    "below_reserve": row["below_reserve"],
                }
                for row in llm_client.all_daily_usage()
                if row["provider"] == "groq"
            }
        print(
            f"[run_id={run_id}] Upgraded candidates at {up_summary.output_path} | "
            f"types={up_summary.counts_by_type} subtypes={up_summary.counts_by_subtype} | "
            f"rejected_regex=(old={up_summary.existing_rejected_by_regex}, "
            f"new={up_summary.new_rejected_by_regex}) "
            f"rejected_sc=(old={up_summary.existing_rejected_by_self_contained}, "
            f"new={up_summary.new_rejected_by_self_contained}) "
            f"quote_drops={up_summary.quote_drops}/{up_summary.quote_attempts} "
            f"({up_summary.quote_drop_rate:.2%}) "
            f"dedupe_drops={up_summary.dedupe_drops} groq_daily={groq_usage} "
            f"remaining={up_summary.remaining_targets} "
            f"stopped_due_to_budget={up_summary.stopped_due_to_budget}"
        )
        if up_summary.stopped_due_to_budget:
            print(
                f"Resume later when model quota resets ({up_summary.stop_reason}). "
                f"Remaining targets: {up_summary.remaining_targets}"
            )
        return 0

    if args.command == "eval-pool":
        corpus_cfg = load_corpus_config(args.corpus_config)
        llm_cfg = load_llm_config(args.llm_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        embedder = FastEmbedder(model_name=DEFAULT_EMBED_MODEL)
        with LLMClient(llm_cfg) as llm_client:
            p_summary = pool_eval_evidence(
                review_csv_path=args.review_csv,
                candidates_path=args.candidates,
                documents_path=corpus_cfg.documents_path,
                corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                index_dir=args.index,
                llm_client=llm_client,
                embedder=embedder,
                pool_flags_csv_path=args.flags_csv,
                bypass_cache=args.bypass_cache,
            )
        print(
            f"[run_id={run_id}] Pooled {p_summary.processed}/{p_summary.reviewed_eligible} "
            f"items | extra_spans_added={p_summary.total_extra_spans_added} "
            f"non_unique_flagged={p_summary.flagged_non_unique} "
            f"flags_csv={p_summary.pool_flags_csv_path} "
            f"stopped_due_to_budget={p_summary.stopped_due_to_budget}"
        )
        return 0

    if args.command == "eval-hard-check":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        hc_summary = run_hard_check(
            review_csv_path=args.review_csv,
            index_dir=args.index,
            out_path=args.out,
            top_k=args.top_k,
        )
        print(
            f"[run_id={run_id}] Hard check wrote {hc_summary.output_path} | "
            f"checked={hc_summary.questions_checked} "
            f"questions_flagged={hc_summary.questions_with_possible_answer} "
            f"possible_answer_hits={hc_summary.possible_answer_hits}"
        )
        return 0

    if args.command == "eval-review-sheet":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        rev_summary = merge_export_review_csv(args.candidates, args.out)
        print(
            f"[run_id={run_id}] Wrote review sheet to {rev_summary.csv_path} "
            f"(preserved={rev_summary.preserved}, appended={rev_summary.appended}, "
            f"orphaned={rev_summary.orphaned}, backup={rev_summary.backup_path})"
        )
        return 0

    if args.command == "eval-finalize":
        corpus_cfg = load_corpus_config(args.corpus_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        manifest = finalize_eval_set(
            review_csv_path=args.review_csv,
            candidates_path=args.candidates,
            documents_path=corpus_cfg.documents_path,
            corpus_manifest_path=corpus_cfg.corpus_manifest_path,
            out_dir=args.out_dir,
            seed=args.seed,
            dev_size=args.dev_size,
        )
        ps = manifest["pooling_stats"]
        print(
            f"[run_id={run_id}] Finalized eval splits at {args.out_dir} | "
            f"splits={manifest['counts_by_split']} types={manifest['counts_by_type']} | "
            f"extra_spans=(yes={ps['extra_gold_spans_yes']}, "
            f"partial={ps['extra_gold_spans_partial']})"
        )
        return 0

    if args.command == "eval-dev-extra":
        corpus_cfg = load_corpus_config(args.corpus_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        try:
            dx_manifest = build_dev_extra(
                review_csv_path=args.review_csv,
                candidates_path=args.candidates,
                dev_path=args.dev_file,
                test_path=args.test_file,
                corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                documents_path=corpus_cfg.documents_path,
                index_dir=args.index,
                out_jsonl_path=args.out,
                out_manifest_path=args.out_manifest,
                top_k=args.top_k,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
            return 2
        print(
            f"[run_id={run_id}] Wrote dev_extra to {args.out} | "
            f"total={dx_manifest['total_count']} types={dx_manifest['counts_by_type']} "
            f"subtypes={dx_manifest['counts_by_subtype']} "
            f"excluded={len(dx_manifest['excluded_ids'])}"
        )
        return 0

    if args.command == "eval-smoke-export":
        corpus_cfg = load_corpus_config(args.corpus_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        smoke_info = export_smoke_eval_set(
            candidates_path=args.candidates,
            corpus_manifest_path=corpus_cfg.corpus_manifest_path,
            documents_path=corpus_cfg.documents_path,
            out_path=args.out,
        )
        print(
            f"[run_id={run_id}] {smoke_info['label']} | exported {smoke_info['count']} "
            f"answerable rows (single_doc={smoke_info['single_doc']}, "
            f"multi_doc={smoke_info['multi_doc']}) to {smoke_info['output_path']}"
        )
        return 0

    if args.command == "eval-retrieve":
        corpus_cfg = load_corpus_config(args.corpus_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        suite = load_experiment_suite(args.suite)
        results = run_experiment_suite(
            suite,
            eval_file_path=args.eval_file,
            corpus_manifest_path=corpus_cfg.corpus_manifest_path,
            documents_path=corpus_cfg.documents_path,
            index_base_dir=args.index_base_dir,
            mlruns_dir=args.mlruns_dir,
            out_results_dir=args.out_dir,
            is_smoke=True if args.smoke else None,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        notice = " [SMOKE - harness check only]" if results[0].is_smoke else ""
        print(
            f"[run_id={run_id}] Retrieval eval stage={suite.stage}{notice} "
            f"completed ({len(results)} configs). Reports in {args.out_dir}"
        )
        for res in results:
            mrr = res.metric_summaries["span_mrr"]["mean"]
            p95 = res.latency_summary["total"]["p95_ms"]
            print(
                f"  {res.config.config_id}: span_mrr={mrr:.4f} "
                f"span_hit@10={res.metric_summaries['span_hit_at_10']['mean']:.4f} "
                f"p95_ms={p95:.2f} mlflow_run={res.mlflow_run_id}"
            )
        return 0

    if args.command == "run-stages":
        corpus_cfg = load_corpus_config(args.corpus_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        try:
            summary = run_staged_pipeline(
                eval_file_path=args.eval_file,
                paraphrased_file_path=args.paraphrased_file,
                corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                documents_path=corpus_cfg.documents_path,
                chunking_configs_dir=args.chunking_configs_dir,
                index_base_dir=args.index_base_dir,
                mlruns_dir=args.mlruns_dir,
                out_results_dir=args.out_dir,
                selected_yaml_path=args.selected_yaml,
                is_smoke=args.smoke,
                include_base=args.include_base,
                build_missing=args.build_missing,
                rerun_stage=args.rerun_stage,
                bootstrap_resamples=args.bootstrap_resamples,
                seed=args.seed,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
            return 2

        banner = "SMOKE - harness check only" if summary.is_smoke else "REAL EVAL (dev)"
        print(f"[run_id={run_id}] Staged pipeline completed [{banner}]")
        if summary.skipped_stages:
            print(f"  Resumed (skipped) stages: {', '.join(summary.skipped_stages)}")
        if summary.built_indexes:
            print(f"  Built missing indexes   : {', '.join(summary.built_indexes)}")
        print(f"Selected config saved to {summary.selected_yaml_path}:")
        print(f"  baseline : {summary.baseline_config.config_id}")
        print(f"  selected : {summary.selected_config.config_id}")
        print(f"  runner_up: {summary.runner_up_config.config_id}")
        for st_name, trace in summary.stage_traces.items():
            print(f"\n[{st_name}] Selection Rule: {trace.rule}")
            print(f"  Latency Tolerance: {trace.latency_tolerance_ms:.0f} ms")
            print(f"  Peak Selectable  : {trace.best_mrr_config_id}")
            if trace.non_selectable_config_ids:
                print(f"  Ablation-Only    : {', '.join(trace.non_selectable_config_ids)}")
            if trace.reranker_gate_failed_ids:
                print(f"  Rerank Gate Fail : {', '.join(trace.reranker_gate_failed_ids)}")
            print(f"  Within Noise     : {', '.join(trace.within_noise_config_ids)}")
            print(f"  Latency Tied     : {', '.join(trace.latency_tied_config_ids)}")
            print(
                f"  Selected Pick    : {trace.winner_config_id} "
                f"(runner-up: {trace.runner_up_config_id})"
            )
            for row in trace.rows:
                mark = "*" if row["selected"] else " "
                mib = row["index_bytes"] / (1024 * 1024)
                role = "sel" if row.get("selectable", True) else "abl"
                para_part = (
                    f" para={row['para_span_mrr']:.4f} "
                    f"[{row['para_ci_low']:+.4f}, {row['para_ci_high']:+.4f}]"
                    if row.get("para_span_mrr") is not None
                    else ""
                )
                print(
                    f"  {mark} [{role}] {row['config_id']}: orig={row['span_mrr']:.4f} "
                    f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]{para_part} "
                    f"noise={row['within_noise']} gate={row.get('reranker_gate_passed', True)} "
                    f"p95={row['total_p95_ms']:.2f}ms size={mib:.2f}MiB "
                    f"({row.get('status_reason', '')})"
                )
        return 0

    if args.command == "run-final-test":
        corpus_cfg = load_corpus_config(args.corpus_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        try:
            lock_info = run_final_test_pipeline(
                selected_yaml_path=args.selected_yaml,
                eval_file_path=args.eval_file,
                paraphrased_file_path=args.paraphrased_file,
                lock_file_path=args.lock_file,
                corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                documents_path=corpus_cfg.documents_path,
                index_base_dir=args.index_base_dir,
                mlruns_dir=args.mlruns_dir,
                out_results_dir=args.out_dir,
                is_smoke=args.smoke,
                force=args.force,
                paraphrased_only=args.paraphrased_only,
                bootstrap_resamples=args.bootstrap_resamples,
                seed=args.seed,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
            return 2

        banner = "SMOKE - harness check only" if lock_info["smoke_only"] else "HELD-OUT TEST"
        print(
            f"[run_id={run_id}] Final test completed [{banner}] | "
            f"winner={lock_info['winner_config_id']} eval_sha256={lock_info['eval_file_sha256']}"
        )
        return 0

    if args.command == "eval-paraphrase":
        corpus_cfg = load_corpus_config(args.corpus_config)
        settings = Settings()
        run_id = configure_logging(level=settings.log_level, log_format=settings.log_format)
        llm_cfg = load_llm_config(args.llm_config)
        if args.eval_file is not None:
            pairs = [
                (
                    args.eval_file,
                    args.out
                    or args.eval_file.with_name(f"{args.eval_file.stem}_paraphrased.jsonl"),
                )
            ]
        elif args.split == "all":
            pairs = [
                (Path("eval/dev.jsonl"), Path("eval/dev_paraphrased.jsonl")),
                (Path("eval/test.jsonl"), Path("eval/test_paraphrased.jsonl")),
            ]
        elif args.split == "dev":
            pairs = [(Path("eval/dev.jsonl"), args.out or Path("eval/dev_paraphrased.jsonl"))]
        else:
            pairs = [(Path("eval/test.jsonl"), args.out or Path("eval/test_paraphrased.jsonl"))]

        summaries_v2 = []
        with LLMClient(llm_cfg) as llm_client:
            for src_path, dst_path in pairs:
                try:
                    p_summary = generate_paraphrase_set(
                        eval_file_path=src_path,
                        out_path=dst_path,
                        corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                        documents_path=corpus_cfg.documents_path,
                        llm_client=llm_client,
                        bypass_cache=args.bypass_cache,
                        min_gemini_requests_remaining=args.min_gemini_remaining,
                    )
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
                    return 2
                summaries_v2.append(p_summary)
                print(
                    f"[run_id={run_id}] Paraphrased v{p_summary.paraphrase_version} "
                    f"{p_summary.input_path} -> {p_summary.output_path} | "
                    f"total={p_summary.total_rows} answerable={p_summary.answerable_rows} "
                    f"verified={p_summary.paraphrased_verified} "
                    f"fallback_original={p_summary.fallback_kept_original} "
                    f"rejections={p_summary.rejection_counts_by_type} "
                    f"stopped_due_to_budget={p_summary.stopped_due_to_budget}"
                )
                if p_summary.stopped_due_to_budget:
                    print(f"  stop_reason={p_summary.stop_reason}")
                    break
        if summaries_v2 and all(not s.stopped_due_to_budget for s in summaries_v2):
            from evidence_desk.eval.paraphrase import (
                write_paraphrase_manifest_v2,
                write_paraphrase_review_md,
            )

            write_paraphrase_manifest_v2(summaries=summaries_v2)
            rev_md = write_paraphrase_review_md(
                original_files=[s.input_path for s in summaries_v2],
                paraphrased_files=[s.output_path for s in summaries_v2],
                summaries=summaries_v2,
            )
            print(f"[run_id={run_id}] Wrote v2.1 review sheet: {rev_md}")
        return 0

    if args.command == "adopt-selected":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        try:
            updated = adopt_selected_config(
                selected_yaml_path=args.selected_yaml,
                pipeline_yaml_path=args.pipeline_yaml,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
            return 2
        print(
            f"[run_id={run_id}] Adopted retrieval settings into {args.pipeline_yaml}: "
            f"chunker={updated.retrieval.chunker} mode={updated.retrieval.mode} "
            f"bm25={updated.retrieval.bm25_backend} model={updated.retrieval.embedding_model}"
        )
        return 0

    if args.command == "calibrate-gate":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        try:
            summary = calibrate_retrieval_gate(
                eval_file_path=args.eval_file,
                pipeline_config_path=args.pipeline_config,
                out_path=args.out,
                index_base_dir=args.index_base_dir,
                min_pass_rate=args.min_pass_rate,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
            return 2
        print(
            f"[run_id={run_id}] Wrote gate config {args.out} | threshold={summary['threshold']} "
            f"enabled={summary['enabled']} dev_extra={summary['dev_extra_count']} "
            f"ans_passed={summary['answerable_passed']}/{summary['answerable_total']} "
            f"ood_blocked={summary['ood_blocked']}/{summary['ood_total']} "
            f"hard_blocked={summary['hard_blocked']}/{summary['hard_total']}"
        )
        return 0

    if args.command == "eval-answers":
        corpus_cfg = load_corpus_config(args.corpus_config)
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        llm_cfg = load_llm_config(args.llm_config)
        if args.variant == "all":
            variants_list = ["A", "B", "C"]
        elif args.variant is not None:
            variants_list = [args.variant]
        elif args.split == "dev":
            variants_list = ["A", "B", "C"]
        else:
            variants_list = [load_pipeline_config(args.pipeline_config).answerer.prompt_variant]

        with LLMClient(llm_cfg) as llm_client:
            try:
                res = run_answer_evaluation(
                    split=args.split,
                    variants=variants_list,  # type: ignore[arg-type]
                    llm_client=llm_client,
                    eval_file_path=args.eval_file,
                    pipeline_config_path=args.pipeline_config,
                    gate_config_path=args.gate_config,
                    corpus_manifest_path=corpus_cfg.corpus_manifest_path,
                    documents_path=corpus_cfg.documents_path,
                    index_base_dir=args.index_base_dir,
                    state_dir=args.state_dir,
                    mlruns_dir=args.mlruns_dir,
                    out_results_dir=args.out_dir,
                    lock_file_path=args.lock_file,
                    force=args.force,
                    bypass_cache=args.bypass_cache,
                    judge_version=args.judge_version,
                    min_gemini_requests_remaining=args.min_gemini_remaining,
                )
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
                return 2
        print(
            f"[run_id={run_id}] Answer eval ({res.split}) done | "
            f"variants={res.variants_evaluated} selected={res.selected_variant} "
            f"qualified={res.any_qualified} stopped={res.stopped_due_to_budget} "
            f"report={res.report_md_path}"
        )
        return 0

    if args.command == "judge-audit":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        try:
            out_path = export_judge_audit(
                state_jsonl_path=args.state_jsonl,
                out_csv_path=args.out,
                sample_size=args.sample_size,
                seed=args.seed,
            )
        except FileNotFoundError as exc:
            print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"[run_id={run_id}] Exported judge audit CSV to {out_path}")
        return 0

    if args.command == "judge-agreement":
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        try:
            agr = compute_judge_agreement(args.audit_csv)
        except FileNotFoundError as exc:
            print(f"[run_id={run_id}] ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"[run_id={run_id}] Judge agreement ({agr['audit_csv_path']}): {agr['formatted']}")
        return 0

    if args.command == "judge-regression":
        import csv as _csv
        import json as _json

        from evidence_desk.eval.judge_v2 import (
            PROBLEM_AUDIT_IDS,
            evaluate_judge_regression_criteria,
            judge_row_v2,
            load_chunk_texts_map,
        )

        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        llm_cfg = load_llm_config(Path("configs/llm.yaml"))
        with Path("eval/judge_audit.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
            audit_ids = [str(r["id"]) for r in _csv.DictReader(_fh)]
        a_rows = {
            str(r["id"]): r
            for r in (
                _json.loads(line)
                for line in Path("data/cache/eval/answers_dev_A.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            )
        }
        refs = {
            str(r["id"]): str(r.get("reference_answer", ""))
            for r in (
                _json.loads(line)
                for line in Path("eval/dev.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        chunk_texts = load_chunk_texts_map(Path("data/indexes/section_512/chunks.jsonl"))
        reg_rows = []
        total_tok = 0
        with LLMClient(llm_cfg) as llm_client:
            for qid in audit_ids:
                row = a_rows[qid]
                j_out, meta = judge_row_v2(
                    row=row,
                    reference_answer=refs.get(qid, ""),
                    context_mode="passage",
                    chunk_texts=chunk_texts,
                    llm_client=llm_client,
                )
                total_tok += int(meta["judge_tokens"])
                old_labels = [str(c.get("label", "")) for c in row.get("judge_claims", [])]
                new_labels = [c.label for c in j_out.claims]
                reg_rows.append(
                    {
                        "id": qid,
                        "group": "problem" if qid in PROBLEM_AUDIT_IDS else "good",
                        "old_labels": old_labels,
                        "new_labels": new_labels,
                        "old_correctness": float(row.get("correctness", 0.0)),
                        "new_correctness": float(j_out.correctness),
                        "tokens": int(meta["judge_tokens"]),
                        "new_claims": [c.model_dump() for c in j_out.claims],
                    }
                )
        eval_res = evaluate_judge_regression_criteria(reg_rows)
        out_path = Path("data/cache/eval/judge_regression_v2.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            _json.dumps(
                {"rows": reg_rows, "evaluation": eval_res, "total_tokens": total_tok}, indent=2
            ),
            encoding="utf-8",
        )
        print(
            f"[run_id={run_id}] judge-regression passed={eval_res['passed']} "
            f"total_tokens={total_tok} good_changed={eval_res['good_rows_changed']} "
            f"checks={eval_res['checks']}"
        )
        return 0 if eval_res["passed"] else 1

    if args.command == "mlflow-ui":
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        args.mlruns_dir.mkdir(parents=True, exist_ok=True)
        uri = args.mlruns_dir.resolve().as_uri()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mlflow",
                "ui",
                "--backend-store-uri",
                uri,
                "--port",
                str(args.port),
            ],
            check=True,
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
