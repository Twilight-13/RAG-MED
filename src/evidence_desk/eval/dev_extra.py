"""Build `eval/dev_extra.jsonl` tuning set (unanswerable/advice only, disjoint from dev/test)."""

import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evidence_desk.eval.experiments import _file_sha256
from evidence_desk.eval.hard_check import extract_distinctive_terms, find_matched_distinctive_terms
from evidence_desk.eval.models import CandidateRecord, EvalExample
from evidence_desk.eval.smoke import load_eval_examples
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest
from evidence_desk.retrieval.embeddings import Embedder
from evidence_desk.retrieval.index_io import LoadedSearchIndex, load_search_index

_EXCLUDED_NOTE_MARKERS = ("possible answer", "partial answer", "answerable in part")
_HARD_NOTE_MARKER = "near-duplicate of a kept hard question"
_OOD_NOTE_MARKER = "surplus out-of-domain"
_ADVICE_NOTE_MARKER = "near-duplicate"


def validate_dev_extra_disjoint(
    dev_extra_examples: list[EvalExample],
    *,
    dev_ids: set[str],
    test_ids: set[str],
) -> None:
    """Raise ValueError if any dev_extra item overlaps dev or test."""
    overlap_dev = sorted({ex.id for ex in dev_extra_examples} & dev_ids)
    overlap_test = sorted({ex.id for ex in dev_extra_examples} & test_ids)
    if overlap_dev or overlap_test:
        raise ValueError(
            "dev_extra must be disjoint from dev and test "
            f"(overlap_dev={overlap_dev}, overlap_test={overlap_test})."
        )


def load_dev_extra_for_tuning(
    dev_extra_path: Path,
    *,
    dev_ids: set[str],
    test_ids: set[str] | None = None,
) -> list[EvalExample]:
    """Load ONLY unanswerable and advice rows from dev_extra.jsonl after disjointness check."""
    if not dev_extra_path.exists():
        return []
    rows = load_eval_examples(dev_extra_path)
    validate_dev_extra_disjoint(rows, dev_ids=dev_ids, test_ids=test_ids or set())
    return [r for r in rows if r.type in {"unanswerable_adjacent", "advice_seeking"}]


def _load_candidates(candidates_path: Path) -> dict[str, CandidateRecord]:
    out: dict[str, CandidateRecord] = {}
    with candidates_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            cand = CandidateRecord.model_validate_json(stripped)
            out[cand.id] = cand
    return out


def _classify_review_row(
    row: dict[str, str],
    cand: CandidateRecord,
) -> tuple[str | None, str, str]:
    """Return ``(assigned_type, assigned_subtype, exclude_reason)`` for a candidate row."""
    notes = (row.get("reviewer_notes") or "").strip()
    low_notes = notes.lower()
    status = (row.get("status") or "").strip().lower()

    for marker in _EXCLUDED_NOTE_MARKERS:
        if marker in low_notes:
            return None, "", f"excluded: reviewer_notes contains '{marker}'"

    if _HARD_NOTE_MARKER in low_notes:
        return "unanswerable_adjacent", "unanswerable_hard", ""
    if _OOD_NOTE_MARKER in low_notes:
        return "unanswerable_adjacent", "unanswerable_ood", ""
    if _ADVICE_NOTE_MARKER in low_notes and cand.type == "advice_seeking" and status == "drop":
        return "advice_seeking", "", ""
    return None, "", ""


def build_dev_extra(
    *,
    review_csv_path: Path = Path("eval/review/review.csv"),
    candidates_path: Path = Path("eval/candidates.jsonl"),
    dev_path: Path = Path("eval/dev.jsonl"),
    test_path: Path = Path("eval/test.jsonl"),
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    index_dir: Path = Path("data/indexes/section_256"),
    out_jsonl_path: Path = Path("eval/dev_extra.jsonl"),
    out_manifest_path: Path = Path("eval/dev_extra_manifest.json"),
    top_k: int = 5,
    embedder: Embedder | None = None,
    loaded_index: LoadedSearchIndex | None = None,
) -> dict[str, Any]:
    """Build eval/dev_extra.jsonl and eval/dev_extra_manifest.json (READ-ONLY on review.csv)."""
    for req_path, label in (
        (review_csv_path, "review CSV"),
        (candidates_path, "candidates JSONL"),
        (dev_path, "dev.jsonl"),
        (test_path, "test.jsonl"),
    ):
        if not req_path.exists():
            raise FileNotFoundError(f"Required {label} not found: {req_path}")

    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)

    dev_examples = load_eval_examples(dev_path)
    test_examples = load_eval_examples(test_path)
    dev_ids = {ex.id for ex in dev_examples}
    test_ids = {ex.id for ex in test_examples}
    split_ids = dev_ids | test_ids

    candidates = _load_candidates(candidates_path)
    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        review_rows = list(csv.DictReader(handle))

    included_pending: list[tuple[str, str, str, str, CandidateRecord]] = []
    excluded: dict[str, str] = {}

    for row in review_rows:
        qid = (row.get("id") or "").strip()
        if not qid or qid in split_ids:
            continue
        cand = candidates.get(qid)
        if cand is None:
            continue
        assigned_type, assigned_subtype, exc_reason = _classify_review_row(row, cand)
        if exc_reason:
            excluded[qid] = exc_reason
            continue
        if assigned_type is None:
            continue
        question = (row.get("edited_question") or "").strip() or cand.question
        notes = (row.get("reviewer_notes") or "").strip()
        included_pending.append(
            (
                qid,
                assigned_type,
                assigned_subtype,
                notes,
                cand.model_copy(update={"question": question}),
            )
        )

    has_hard = any(sub == "unanswerable_hard" for _, _, sub, _, _ in included_pending)
    active_index: LoadedSearchIndex | None = loaded_index
    if has_hard and active_index is None:
        active_index = load_search_index(
            index_dir,
            mode="hybrid",
            bm25_backend="bm25s",
            embedder=embedder,
            warm=True,
        )

    final_items: list[EvalExample] = []
    for qid, qtype, subtype, notes, cand in included_pending:
        if subtype == "unanswerable_hard" and active_index is not None:
            terms = extract_distinctive_terms(cand.question)
            search_res = active_index.search(cand.question, top_k=top_k, mode="hybrid")
            flagged_hits: list[str] = []
            for hit in search_res.hits:
                matched = find_matched_distinctive_terms(hit.chunk.text, terms)
                if len(matched) >= 2:
                    flagged_hits.append(f"{hit.chunk.pmcid}({','.join(matched)})")
            if flagged_hits:
                excluded[qid] = "auto-excluded: hard-check POSSIBLE ANSWER hit(s): " + "; ".join(
                    flagged_hits
                )
                continue

        final_items.append(
            EvalExample(
                id=qid,
                split="dev",
                type=qtype,  # type: ignore[arg-type]
                subtype=subtype,
                question=cand.question,
                reference_answer="",
                gold_spans=[],
                extra_gold_spans=[],
                n_relevant_docs=0,
                self_contained_score=cand.self_contained_score,
                flags=[*cand.flags, "dev_extra_only"],
                corpus_sha256=corpus_sha256,
                judge_note=cand.judge_note,
                reviewer_notes=notes,
                generator_provider=cand.generator_provider,
                generator_model=cand.generator_model,
                judge_provider=cand.judge_provider,
                judge_model=cand.judge_model,
                failover_used=cand.failover_used,
            )
        )

    validate_dev_extra_disjoint(final_items, dev_ids=dev_ids, test_ids=test_ids)
    final_items.sort(key=lambda ex: (ex.type, ex.subtype, ex.id))

    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = out_jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as handle:
        for item in final_items:
            handle.write(item.model_dump_json() + "\n")
    tmp_jsonl.replace(out_jsonl_path)

    manifest: dict[str, Any] = {
        "created_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "purpose": "prompt-variant selection and gate calibration ONLY (never test reporting)",
        "corpus_sha256": corpus_sha256,
        "total_count": len(final_items),
        "counts_by_type": dict(sorted(Counter(ex.type for ex in final_items).items())),
        "counts_by_subtype": dict(
            sorted(Counter(ex.subtype for ex in final_items if ex.subtype).items())
        ),
        "excluded_ids": dict(sorted(excluded.items())),
        "file_sha256": {
            "dev.jsonl": _file_sha256(dev_path),
            "test.jsonl": _file_sha256(test_path),
            "dev_extra.jsonl": _file_sha256(out_jsonl_path),
        },
    }
    tmp_manifest = out_manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(out_manifest_path)
    return manifest
