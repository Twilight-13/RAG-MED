"""Command-line interface for evidence-desk ingestion, reporting, indexing, and search."""

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

from evidence_desk.config import LogSettings, Settings, load_corpus_config
from evidence_desk.eval import (
    finalize_eval_set,
    generate_eval_candidates,
    merge_export_review_csv,
    pool_eval_evidence,
    upgrade_eval_candidates,
)
from evidence_desk.ingestion import NCBIClient, run_ingestion, write_corpus_report
from evidence_desk.llm import LLMClient, load_llm_config
from evidence_desk.retrieval import (
    DEFAULT_EMBED_MODEL,
    FastEmbedder,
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

    search_cmd = subparsers.add_parser(
        "search",
        help="Search a built index using dense, bm25, or hybrid retrieval.",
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
        choices=["dense", "bm25", "hybrid"],
        default="hybrid",
        help="Retrieval mode.",
    )
    search_cmd.add_argument(
        "--rrf-k",
        type=int,
        default=None,
        help="Optional override for RRF constant k (default: manifest value).",
    )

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
            f"fusion={timings['fusion_ms']} total={timings['total_ms']}"
        )
        return 0

    if args.command == "llm-usage":
        llm_cfg = load_llm_config(args.llm_config)
        client = LLMClient(llm_cfg)
        rows = client.all_daily_usage()
        print(f"LLM daily usage (UTC date={client._limiter.current_day()}):")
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
            print(
                f"  {row['provider']}/{row['model']}: "
                f"req={row['daily_requests']}/{row['rpd_cap']} (rem={row['requests_remaining']}) "
                f"| {tok_part} | status={status}"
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
        print(
            f"[run_id={run_id}] Finalized eval splits at {args.out_dir} | "
            f"splits={manifest['counts_by_split']} types={manifest['counts_by_type']}"
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
