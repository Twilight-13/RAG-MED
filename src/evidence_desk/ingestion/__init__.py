"""Ingestion package for evidence-desk."""

from evidence_desk.ingestion.corpus_manifest import (
    CorpusMismatchError,
    assert_corpus_matches,
    compute_corpus_sha256,
    load_corpus_manifest,
    write_corpus_manifest,
)
from evidence_desk.ingestion.jats_parser import ParseResult, parse_jats_xml
from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo, Section
from evidence_desk.ingestion.ncbi_client import NCBIClient
from evidence_desk.ingestion.pipeline import IngestionStats, run_ingestion
from evidence_desk.ingestion.report import write_corpus_report

__all__ = [
    "CorpusMismatchError",
    "DocumentRecord",
    "IngestionStats",
    "LicenseInfo",
    "NCBIClient",
    "ParseResult",
    "Section",
    "assert_corpus_matches",
    "compute_corpus_sha256",
    "load_corpus_manifest",
    "parse_jats_xml",
    "run_ingestion",
    "write_corpus_manifest",
    "write_corpus_report",
]
