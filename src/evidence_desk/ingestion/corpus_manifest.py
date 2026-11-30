"""Corpus hashing, manifest persistence, and frozen-corpus verification."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evidence_desk.ingestion.models import DocumentRecord


class CorpusMismatchError(ValueError):
    """Raised when documents.jsonl does not match the recorded corpus SHA-256."""


def compute_corpus_sha256(documents_path: Path) -> tuple[int, str]:
    """Compute (doc_count, sha256) over documents.jsonl records sorted by pmcid."""
    if not documents_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {documents_path}")

    keyed_records: list[tuple[str, str]] = []
    with documents_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = DocumentRecord.model_validate_json(stripped)
            except Exception as exc:
                raise ValueError(f"Invalid record on line {line_num} of {documents_path}") from exc
            keyed_records.append((rec.pmcid, rec.model_dump_json()))

    keyed_records.sort(key=lambda item: item[0])
    canonical_bytes = (
        "\n".join(raw for _, raw in keyed_records) + ("\n" if keyed_records else "")
    ).encode("utf-8")
    return len(keyed_records), hashlib.sha256(canonical_bytes).hexdigest()


def write_corpus_manifest(
    documents_path: Path,
    manifest_path: Path,
    excluded_by_reason: dict[str, int],
    *,
    topic: str,
    min_words: int,
    exclude_article_types: list[str],
    license_allowlist: list[str],
) -> dict[str, Any]:
    """Compute corpus hash and write data/medical/corpus_manifest.json."""
    doc_count, corpus_sha256 = compute_corpus_sha256(documents_path)
    manifest: dict[str, Any] = {
        "created_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "date": datetime.now(tz=UTC).date().isoformat(),
        "documents_path": str(documents_path),
        "doc_count": doc_count,
        "corpus_sha256": corpus_sha256,
        "hash_basis": "sha256 of canonical JSONL records sorted by pmcid",
        "topic": topic,
        "min_words": min_words,
        "exclude_article_types": exclude_article_types,
        "license_allowlist": license_allowlist,
        "excluded_counts_by_reason": dict(sorted(excluded_by_reason.items())),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(f"{manifest_path.suffix}.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)
    return manifest


def load_corpus_manifest(
    manifest_path: Path = Path("data/medical/corpus_manifest.json"),
) -> dict[str, Any]:
    """Load corpus_manifest.json from disk."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Corpus manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def assert_corpus_matches(
    expected_sha256: str,
    documents_path: Path = Path("data/medical/documents.jsonl"),
) -> str:
    """Verify that documents.jsonl matches an expected corpus SHA-256, raising on mismatch."""
    _, actual_sha256 = compute_corpus_sha256(documents_path)
    if actual_sha256 != expected_sha256:
        raise CorpusMismatchError(
            f"Corpus SHA-256 mismatch for {documents_path}: "
            f"expected {expected_sha256}, found {actual_sha256}"
        )
    return actual_sha256
