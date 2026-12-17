"""Smoke evaluation dataset loader and exporter (harness engineering checks ONLY)."""

import json
from pathlib import Path
from typing import Any

from evidence_desk.eval.models import EvalExample
from evidence_desk.eval.review import load_candidates
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest


def export_smoke_eval_set(
    *,
    candidates_path: Path = Path("eval/candidates.jsonl"),
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    out_path: Path = Path("eval/smoke.jsonl"),
) -> dict[str, Any]:
    """Export answerable rows from eval/candidates.jsonl to gitignored eval/smoke.jsonl.

    Results produced on eval/smoke.jsonl must ONLY be used for harness verification
    and labeled ``SMOKE - harness check only``.
    """
    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)

    candidates = load_candidates(candidates_path)
    smoke_examples: list[EvalExample] = []
    for cand in candidates:
        if cand.corpus_sha256 != corpus_sha256:
            raise ValueError(
                f"Candidate {cand.id} corpus_sha256 mismatch with frozen corpus manifest"
            )
        if cand.type not in {"single_doc", "multi_doc"}:
            continue
        relevant_docs = {sp.pmcid for sp in [*cand.gold_spans, *cand.extra_gold_spans]}
        smoke_examples.append(
            EvalExample(
                id=cand.id,
                split="dev",
                type=cand.type,
                subtype=cand.subtype,
                question=cand.question,
                reference_answer=cand.reference_answer,
                gold_spans=list(cand.gold_spans),
                extra_gold_spans=list(cand.extra_gold_spans),
                n_relevant_docs=len(relevant_docs),
                self_contained_score=cand.self_contained_score,
                flags=list(cand.flags),
                corpus_sha256=corpus_sha256,
                judge_note="SMOKE - harness check only",
                reviewer_notes=cand.judge_note,
                generator_provider=cand.generator_provider,
                generator_model=cand.generator_model,
                judge_provider=cand.judge_provider,
                judge_model=cand.judge_model,
                failover_used=cand.failover_used,
            )
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for ex in smoke_examples:
            handle.write(ex.model_dump_json() + "\n")
    tmp_path.replace(out_path)

    return {
        "output_path": str(out_path),
        "label": "SMOKE - harness check only",
        "corpus_sha256": corpus_sha256,
        "count": len(smoke_examples),
        "single_doc": sum(1 for e in smoke_examples if e.type == "single_doc"),
        "multi_doc": sum(1 for e in smoke_examples if e.type == "multi_doc"),
    }


def load_eval_examples(path: Path) -> list[EvalExample]:
    """Load EvalExample rows from dev.jsonl, test.jsonl, or smoke.jsonl."""
    if not path.exists():
        raise FileNotFoundError(f"Eval JSONL file not found: {path}")
    examples: list[EvalExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                examples.append(EvalExample.model_validate(json.loads(stripped)))
    return examples
