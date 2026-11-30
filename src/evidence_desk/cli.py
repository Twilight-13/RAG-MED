"""Command-line interface for evidence-desk ingestion and corpus reporting."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from evidence_desk.config import LogSettings, Settings, load_corpus_config
from evidence_desk.ingestion import NCBIClient, run_ingestion, write_corpus_report
from evidence_desk.utils import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="evidence-desk",
        description="Evidence-grounded RAG corpus ingestion CLI.",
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    corpus_cfg = load_corpus_config(args.config)

    if args.command == "ingest":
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
        log_settings = LogSettings()
        run_id = configure_logging(level=log_settings.log_level, log_format=log_settings.log_format)
        report_path = write_corpus_report(
            documents_path=corpus_cfg.documents_path,
            report_path=corpus_cfg.report_path,
            topic=corpus_cfg.topic,
        )
        print(f"[run_id={run_id}] Generated corpus report at {report_path}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
