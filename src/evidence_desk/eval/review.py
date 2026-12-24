"""Review sheet export (eval/review/review.csv) and finalized dev/test split builder."""

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evidence_desk.eval.models import (
    PROTOCOL_MINIMUMS,
    UNANSWERABLE_SUBTYPE_MINIMUMS,
    CandidateRecord,
    EvalExample,
    GoldSpan,
)
from evidence_desk.eval.sampling import verify_quote_in_canonical
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest
from evidence_desk.ingestion.models import DocumentRecord
from evidence_desk.ingestion.report import load_documents
from evidence_desk.retrieval.canonical import canonical_text
from evidence_desk.retrieval.chunking import format_author_citation

REVIEW_CSV_COLUMNS = [
    "id",
    "type",
    "subtype",
    "question",
    "reference_answer",
    "evidence_quote_1",
    "evidence_quote_2",
    "evidence_quote_3",
    "source_title(s)",
    "source_url(s)",
    "self_contained_score",
    "flags",
    "judge_note",
    "status",
    "edited_question",
    "edited_reference_answer",
    "reviewer_notes",
]


def load_candidates(candidates_path: Path) -> list[CandidateRecord]:
    """Load CandidateRecord objects from eval/candidates.jsonl."""
    if not candidates_path.exists():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")
    records: list[CandidateRecord] = []
    with candidates_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(CandidateRecord.model_validate_json(stripped))
    return records


HUMAN_REVIEW_COLUMNS = (
    "status",
    "edited_question",
    "edited_reference_answer",
    "reviewer_notes",
)


@dataclass(frozen=True)
class ReviewExportSummary:
    """Counts and backup path from merge-safe review sheet regeneration."""

    csv_path: Path
    backup_path: Path | None
    preserved: int
    appended: int
    orphaned: int


def _candidate_to_csv_row(cand: CandidateRecord) -> dict[str, str]:
    quotes = (cand.evidence_quotes + ["", "", ""])[:3]
    return {
        "id": cand.id,
        "type": cand.type,
        "subtype": cand.subtype,
        "question": cand.question,
        "reference_answer": cand.reference_answer,
        "evidence_quote_1": quotes[0],
        "evidence_quote_2": quotes[1],
        "evidence_quote_3": quotes[2],
        "source_title(s)": " | ".join(cand.source_titles),
        "source_url(s)": " | ".join(cand.source_urls),
        "self_contained_score": (
            "" if cand.self_contained_score is None else str(cand.self_contained_score)
        ),
        "flags": "; ".join(cand.flags),
        "judge_note": cand.judge_note,
        "status": "",
        "edited_question": "",
        "edited_reference_answer": "",
        "reviewer_notes": "",
    }


def _mark_orphaned_note(existing_note: str) -> str:
    cleaned = existing_note.strip()
    if not cleaned:
        return "orphaned"
    if "orphaned" in cleaned.lower():
        return cleaned
    return f"orphaned; {cleaned}"


def _backup_existing_review_csv(out_csv_path: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_path = backup_dir / f"review_{stamp}.csv"
    suffix_idx = 1
    while backup_path.exists():
        backup_path = backup_dir / f"review_{stamp}_{suffix_idx}.csv"
        suffix_idx += 1
    shutil.copy2(out_csv_path, backup_path)
    return backup_path


def merge_export_review_csv(
    candidates_path: Path,
    out_csv_path: Path,
    *,
    backup_dir: Path | None = None,
) -> ReviewExportSummary:
    """Merge eval/candidates.jsonl into eval/review/review.csv without losing human edits."""
    candidates = sorted(
        load_candidates(candidates_path),
        key=lambda c: (c.type, c.subtype, c.id),
    )
    candidates_by_id = {cand.id: cand for cand in candidates}

    backup_path: Path | None = None
    existing_rows: list[dict[str, str]] = []
    if out_csv_path.exists():
        resolved_backup_dir = backup_dir or (out_csv_path.parent / "backups")
        backup_path = _backup_existing_review_csv(out_csv_path, resolved_backup_dir)
        with out_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                cand_id = (row.get("id") or "").strip()
                if not cand_id:
                    continue
                existing_rows.append({col: (row.get(col) or "") for col in REVIEW_CSV_COLUMNS})

    merged_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    preserved_count = 0
    orphaned_count = 0

    for old_row in existing_rows:
        cand_id = old_row["id"].strip()
        if cand_id in seen_ids:
            continue
        seen_ids.add(cand_id)
        cand = candidates_by_id.get(cand_id)
        if cand is not None:
            updated = _candidate_to_csv_row(cand)
            for col in HUMAN_REVIEW_COLUMNS:
                updated[col] = old_row.get(col, "")
            merged_rows.append(updated)
            preserved_count += 1
        else:
            orphaned_row = dict(old_row)
            orphaned_row["reviewer_notes"] = _mark_orphaned_note(old_row.get("reviewer_notes", ""))
            merged_rows.append(orphaned_row)
            orphaned_count += 1

    appended_count = 0
    for cand in candidates:
        if cand.id in seen_ids:
            continue
        seen_ids.add(cand.id)
        merged_rows.append(_candidate_to_csv_row(cand))
        appended_count += 1

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_CSV_COLUMNS)
        writer.writeheader()
        for row in merged_rows:
            writer.writerow(row)
    tmp_path.replace(out_csv_path)
    return ReviewExportSummary(
        csv_path=out_csv_path,
        backup_path=backup_path,
        preserved=preserved_count,
        appended=appended_count,
        orphaned=orphaned_count,
    )


def export_review_csv(candidates_path: Path, out_csv_path: Path) -> Path:
    """Export eval/candidates.jsonl into a merge-safe UTF-8-SIG review CSV."""
    return merge_export_review_csv(candidates_path, out_csv_path).csv_path


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_gold_spans_for_row(
    cand: CandidateRecord,
    quotes: list[str],
    docs_by_pmcid: dict[str, DocumentRecord],
    canonical_by_pmcid: dict[str, str],
) -> list[GoldSpan]:
    spans: list[GoldSpan] = []
    matched_pmcids: set[str] = set()

    for quote in quotes:
        matched_span: GoldSpan | None = None
        for pmcid in cand.source_pmcids:
            doc = docs_by_pmcid.get(pmcid)
            canon = canonical_by_pmcid.get(pmcid)
            if doc is None or canon is None:
                continue
            offsets = verify_quote_in_canonical(quote, canon)
            if offsets is not None:
                start, end = offsets
                matched_span = GoldSpan(
                    pmcid=doc.pmcid,
                    start=start,
                    end=end,
                    quote=canon[start:end],
                    author_citation=format_author_citation(doc.authors),
                    title=doc.title,
                    journal=doc.journal,
                    year=doc.year,
                    doi=doc.doi,
                    license=doc.license,
                    article_url=doc.article_url,
                )
                matched_pmcids.add(doc.pmcid)
                break
        if matched_span is None:
            raise ValueError(
                f"Candidate {cand.id} ({cand.type}) quote failed canonical verification: {quote!r}"
            )
        spans.append(matched_span)

    if cand.type == "multi_doc" and len(matched_pmcids) < 2:
        raise ValueError(
            f"multi_doc candidate {cand.id} must have verified quotes from 2 distinct documents"
        )
    return spans


def _stratum_key(example: EvalExample) -> str:
    if example.type == "unanswerable_adjacent" and example.subtype:
        return example.subtype
    return example.type


def _stratified_split(
    items: list[EvalExample],
    *,
    dev_target: int,
    seed: int,
) -> tuple[list[EvalExample], list[EvalExample]]:
    """Stratify ``dev_target`` rows into dev and put all remaining rows into test."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[EvalExample]] = defaultdict(list)
    for ex in items:
        by_stratum[_stratum_key(ex)].append(ex)

    total = len(items)
    min_test_needed = sum(1 for group in by_stratum.values() if len(group) >= 2)
    desired_dev = min(dev_target, max(1, total - min_test_needed))
    if total <= len(by_stratum):
        desired_dev = total

    # Proportional largest-remainder allocation per stratum, keeping >= 1 in dev and test
    raw_alloc = {st: len(group) * (desired_dev / total) for st, group in by_stratum.items()}
    dev_counts: dict[str, int] = {}
    for st, group in by_stratum.items():
        base = int(raw_alloc[st])
        if len(group) >= 2:
            base = max(1, min(len(group) - 1, base))
        dev_counts[st] = base

    diff = desired_dev - sum(dev_counts.values())
    if diff != 0:
        order = sorted(
            by_stratum.keys(),
            key=lambda st: raw_alloc[st] - dev_counts[st],
            reverse=(diff > 0),
        )
        step = 1 if diff > 0 else -1
        for min_keep_both in (True, False):
            for st in order:
                if diff == 0:
                    break
                new_val = dev_counts[st] + step
                lo = 1 if (min_keep_both and len(by_stratum[st]) >= 2) else 0
                hi = len(by_stratum[st]) - (
                    1 if (min_keep_both and len(by_stratum[st]) >= 2) else 0
                )
                if lo <= new_val <= hi:
                    dev_counts[st] = new_val
                    diff -= step

    dev_items: list[EvalExample] = []
    test_items: list[EvalExample] = []
    for st in sorted(by_stratum.keys()):
        group = list(by_stratum[st])
        rng.shuffle(group)
        n_dev = dev_counts[st]
        for ex in group[:n_dev]:
            dev_items.append(ex.model_copy(update={"split": "dev"}))
        for ex in group[n_dev:]:
            test_items.append(ex.model_copy(update={"split": "test"}))

    return dev_items, test_items


def finalize_eval_set(
    *,
    review_csv_path: Path,
    candidates_path: Path,
    documents_path: Path,
    corpus_manifest_path: Path,
    out_dir: Path = Path("eval"),
    seed: int = 42,
    dev_size: int = 30,
) -> dict[str, Any]:
    """Read reviewed CSV, merge pooled extra spans, split dev/test, and write manifest."""
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_csv_path}")

    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)

    docs = load_documents(documents_path)
    docs_by_pmcid = {doc.pmcid: doc for doc in docs}
    canonical_by_pmcid = {doc.pmcid: canonical_text(doc).text for doc in docs}
    candidates_by_id = {c.id: c for c in load_candidates(candidates_path)}

    kept_examples: list[EvalExample] = []
    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_num, row in enumerate(reader, start=2):
            status = (row.get("status") or "").strip().lower()
            if status in {"", "drop"}:
                continue
            if status not in {"keep", "edit"}:
                raise ValueError(
                    f"Invalid status '{row.get('status')}' on CSV row {row_num}; "
                    "expected keep, edit, drop, or blank"
                )

            cand_id = (row.get("id") or "").strip()
            cand = candidates_by_id.get(cand_id)
            if cand is None:
                raise ValueError(
                    f"Review CSV row {row_num} references unknown candidate id '{cand_id}'"
                )
            if cand.corpus_sha256 != corpus_sha256:
                raise ValueError(f"Candidate '{cand_id}' corpus_sha256 mismatch with frozen corpus")

            question = (row.get("edited_question") or "").strip() or (
                row.get("question") or ""
            ).strip()
            ref_answer = (row.get("edited_reference_answer") or "").strip() or (
                row.get("reference_answer") or ""
            ).strip()
            if not question:
                raise ValueError(f"Empty question on reviewed row '{cand_id}'")

            quotes = [
                (row.get(col) or "").strip()
                for col in ("evidence_quote_1", "evidence_quote_2", "evidence_quote_3")
                if (row.get(col) or "").strip()
            ]
            gold_spans: list[GoldSpan] = []
            extra_gold_spans = [sp.model_copy() for sp in cand.extra_gold_spans]
            if cand.type in {"single_doc", "multi_doc"}:
                if not quotes:
                    raise ValueError(
                        f"Answerable candidate '{cand_id}' must retain at least 1 quote"
                    )
                if not ref_answer:
                    raise ValueError(f"Answerable candidate '{cand_id}' requires reference_answer")
                gold_spans = _resolve_gold_spans_for_row(
                    cand, quotes, docs_by_pmcid, canonical_by_pmcid
                )

            relevant_pmcids = {sp.pmcid for sp in [*gold_spans, *extra_gold_spans]}
            subtype = (row.get("subtype") or cand.subtype or "").strip()
            kept_examples.append(
                EvalExample(
                    id=cand.id,
                    split="dev",
                    type=cand.type,
                    subtype=subtype,
                    question=question,
                    reference_answer=ref_answer,
                    gold_spans=gold_spans,
                    extra_gold_spans=extra_gold_spans,
                    n_relevant_docs=len(relevant_pmcids),
                    self_contained_score=cand.self_contained_score,
                    flags=list(cand.flags),
                    corpus_sha256=corpus_sha256,
                    judge_note=(row.get("judge_note") or "").strip(),
                    reviewer_notes=(row.get("reviewer_notes") or "").strip(),
                    generator_provider=cand.generator_provider,
                    generator_model=cand.generator_model,
                    judge_provider=cand.judge_provider,
                    judge_model=cand.judge_model,
                    failover_used=cand.failover_used,
                )
            )

    counts_by_type = Counter(ex.type for ex in kept_examples)
    counts_by_subtype = Counter(ex.subtype for ex in kept_examples if ex.subtype)
    below_min = [
        f"{qtype}: {counts_by_type.get(qtype, 0)} < {min_cnt}"
        for qtype, min_cnt in PROTOCOL_MINIMUMS.items()
        if counts_by_type.get(qtype, 0) < min_cnt
    ]
    for sub, min_sub in UNANSWERABLE_SUBTYPE_MINIMUMS.items():
        if counts_by_subtype.get(sub, 0) < min_sub:
            below_min.append(f"{sub}: {counts_by_subtype.get(sub, 0)} < {min_sub}")
    if below_min:
        raise ValueError("Reviewed eval set is below protocol minimums: " + ", ".join(below_min))

    dev_items, test_items = _stratified_split(
        kept_examples,
        dev_target=dev_size,
        seed=seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    dev_path = out_dir / "dev.jsonl"
    test_path = out_dir / "test.jsonl"
    for target_path, items in ((dev_path, dev_items), (test_path, test_items)):
        tmp = target_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(item.model_dump_json() + "\n")
        tmp.replace(target_path)

    manifest = {
        "created_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "date": datetime.now(tz=UTC).date().isoformat(),
        "seed": seed,
        "corpus_sha256": corpus_sha256,
        "total_count": len(dev_items) + len(test_items),
        "counts_by_split": {"dev": len(dev_items), "test": len(test_items)},
        "counts_by_type": dict(sorted(counts_by_type.items())),
        "counts_by_subtype": dict(sorted(counts_by_subtype.items())),
        "counts_by_split_and_type": {
            "dev": dict(sorted(Counter(ex.type for ex in dev_items).items())),
            "test": dict(sorted(Counter(ex.type for ex in test_items).items())),
        },
        "counts_by_split_and_subtype": {
            "dev": dict(sorted(Counter(ex.subtype for ex in dev_items if ex.subtype).items())),
            "test": dict(sorted(Counter(ex.subtype for ex in test_items if ex.subtype).items())),
        },
        "pooling_stats": {
            "items_with_extra_gold_spans": sum(1 for ex in kept_examples if ex.extra_gold_spans),
            "total_extra_gold_spans": sum(len(ex.extra_gold_spans) for ex in kept_examples),
            "extra_gold_spans_yes": sum(
                1 for ex in kept_examples for sp in ex.extra_gold_spans if sp.pool_label == "yes"
            ),
            "extra_gold_spans_partial": sum(
                1
                for ex in kept_examples
                for sp in ex.extra_gold_spans
                if sp.pool_label == "partial"
            ),
            "flagged_non_unique": sum(1 for ex in kept_examples if "non_unique" in ex.flags),
        },
        "file_sha256": {
            "dev.jsonl": _file_sha256(dev_path),
            "test.jsonl": _file_sha256(test_path),
        },
    }
    manifest_path = out_dir / "eval_manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(manifest_path)
    return manifest
