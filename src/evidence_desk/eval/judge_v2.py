"""Judge v2 prompts (passage & quote_only), regression check, audit v2, and A re-judge."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from evidence_desk.eval.answer_metrics import ClaimJudgment, aggregate_faithfulness, truncate_reason
from evidence_desk.llm.client import LLMClient
from evidence_desk.llm.config import ModelTarget

JudgeContextMode = Literal["passage", "quote_only"]

PROBLEM_AUDIT_IDS = (
    "cand_051",
    "cand_039",
    "cand_085",
    "cand_023",
    "cand_197",
    "cand_160",
    "cand_215",
)


class AnswerJudgeV2Output(BaseModel):
    """Structured Judge v2 output (every statement/gloss/qualifier listed separately)."""

    claims: list[ClaimJudgment] = Field(default_factory=list)
    correctness: float
    correctness_reason: str = ""

    @field_validator("correctness")
    @classmethod
    def _validate_correctness(cls, value: float) -> float:
        allowed = (0.0, 0.5, 1.0)
        if not any(abs(value - a) < 1e-9 for a in allowed):
            raise ValueError(f"correctness must be 0, 0.5, or 1; got {value}")
        return float(round(value * 2.0) / 2.0)

    @field_validator("correctness_reason", mode="before")
    @classmethod
    def _trunc_reason(cls, value: str | None) -> str:
        return truncate_reason(str(value or ""))


def build_judge_v2_messages(
    *,
    question: str,
    answer_body: str,
    context_items: Sequence[tuple[int, str]],
    reference_answer: str,
    context_mode: JudgeContextMode = "passage",
) -> list[dict[str, str]]:
    """Build Judge v2 messages implementing pre-registered Step 5d rubrics."""
    ctx_label = (
        "Cited Full Passages (use full text of each cited chunk)"
        if context_mode == "passage"
        else "Cited Quote Fragments ONLY"
    )
    ctx_block = (
        "\n\n".join(f"[{marker}] {text}" for marker, text in context_items)
        if context_items
        else "(No cited context.)"
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a strict biomedical evaluation judge. Evaluate claim faithfulness "
                "STRICTLY against the provided evidence context (never outside memory), and "
                "evaluate answer correctness strictly against the key facts needed to answer "
                "the QUESTION. Return ONLY valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Candidate Answer:\n{answer_body}\n\n"
                f"{ctx_label}:\n{ctx_block}\n\n"
                f"Reference Answer (guide for key facts ONLY):\n{reference_answer or '(none)'}\n\n"
                "FAITHFULNESS RUBRIC:\n"
                "- List EVERY statement of the answer as a separate claim, including definitions, "
                "glosses and qualifiers; never omit or rewrite a statement.\n"
                "- Label each claim:\n"
                '  * "supported": the passage says it at the SAME strength (no added qualifier, '
                "entity, gloss, or certainty).\n"
                '  * "partial": the passage says only part of it, OR the answer adds a qualifier, '
                "entity, or detail absent from the passage (e.g. 'preclinical', 'understanding', "
                "'within the same domain'), OR states as fact something the passage hedges with "
                "may/might/could/suggests/possibly/may indicate/could explain.\n"
                '  * "unsupported": absent from the passage (e.g., added textbook definitions, '
                "mechanisms, or unstated hypotheses).\n"
                '  * "contradicted": conflicts with the passage.\n\n'
                "CORRECTNESS RUBRIC:\n"
                "- Judge ONLY whether the answer contains the key facts needed to answer the "
                "QUESTION, using the reference as a guide.\n"
                "- 1.0 = all key facts needed to answer the question.\n"
                "- 0.5 = some key facts, OR a compatible overlapping value or range "
                "(e.g. '>=12 weeks' overlaps '13 to 24 weeks').\n"
                "- 0.0 = no key fact or a contradiction.\n"
                "- Do NOT penalise missing background, interpretation, or extra context not "
                "required to answer the question.\n\n"
                'Return JSON: {"claims": [{"claim": str, '
                '"label": "supported|partial|unsupported|contradicted", "reason": str}], '
                '"correctness": 0|0.5|1, "correctness_reason": str}'
            ),
        },
    ]


def load_chunk_texts_map(chunks_jsonl_path: Path) -> dict[str, str]:
    """Load chunk_id -> full chunk text mapping from an index chunks.jsonl file."""
    out: dict[str, str] = {}
    with chunks_jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            out[str(obj["chunk_id"])] = str(obj["text"])
    return out


def build_context_items_for_row(
    row: dict[str, Any],
    *,
    context_mode: JudgeContextMode,
    chunk_texts: dict[str, str],
) -> list[tuple[int, str]]:
    """Build (marker, text) pairs for either ``quote_only`` or full ``passage`` mode."""
    seen: set[tuple[int, str]] = set()
    items: list[tuple[int, str]] = []
    for cit in row.get("citations", []):
        marker = int(cit["marker"])
        if context_mode == "passage":
            cid = str(cit.get("chunk_id", ""))
            txt = chunk_texts.get(cid, str(cit.get("quote", "")))
            key = (marker, cid or txt)
        else:
            txt = str(cit.get("quote", ""))
            key = (marker, txt)
        if key not in seen:
            seen.add(key)
            items.append((marker, txt))
    return items


def resolve_judge_v2_target(llm_client: LLMClient) -> ModelTarget:
    """Resolve pinned Groq judge model with reasoning_effort='medium'."""
    primary = llm_client.config.roles["judge"].primary
    return primary.model_copy(update={"reasoning_effort": "medium", "max_tokens": 4096})


def judge_row_v2(
    *,
    row: dict[str, Any],
    reference_answer: str,
    context_mode: JudgeContextMode,
    chunk_texts: dict[str, str],
    llm_client: LLMClient,
    judge_target: ModelTarget | None = None,
    bypass_cache: bool = False,
) -> tuple[AnswerJudgeV2Output, dict[str, Any]]:
    """Run one pinned Judge v2 call on a non-refusal answerable row."""
    if row.get("refused") or not row.get("answerable", True):
        raise ValueError("Refusal answers must not be sent to Judge v2.")
    target = judge_target or resolve_judge_v2_target(llm_client)
    ctx_items = build_context_items_for_row(row, context_mode=context_mode, chunk_texts=chunk_texts)
    msgs = build_judge_v2_messages(
        question=str(row["question"]),
        answer_body=str(row.get("body_answer", row.get("answer", ""))),
        context_items=ctx_items,
        reference_answer=reference_answer,
        context_mode=context_mode,
    )
    out, resp = llm_client.complete_json_target(
        "judge",
        target,
        msgs,
        AnswerJudgeV2Output,
        bypass_cache=bypass_cache,
    )
    faith = aggregate_faithfulness(out.claims)
    return out, {
        "judge_provider": resp.provider,
        "judge_model": resp.model,
        "judge_tokens": resp.total_tokens,
        "judge_latency_ms": resp.latency_ms,
        "judge_context": context_mode,
        "faithfulness_score": faith["score"],
    }


def evaluate_judge_regression_criteria(
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate all pre-registered Section 6(d) judge-regression pass criteria.

    Each entry in ``rows`` must contain: ``id``, ``old_labels`` (list[str]),
    ``new_labels`` (list[str]), ``old_correctness`` (float), ``new_correctness`` (float).
    """
    by_id = {str(r["id"]): r for r in rows}
    checks: dict[str, bool] = {}

    def _moved_sup_to_part(qid: str) -> bool:
        r = by_id.get(qid)
        if r is None:
            return False
        old_sup = sum(1 for lbl in r["old_labels"] if lbl == "supported")
        new_part_or_worse = sum(
            1 for lbl in r["new_labels"] if lbl in {"partial", "unsupported", "contradicted"}
        )
        old_part_or_worse = sum(
            1 for lbl in r["old_labels"] if lbl in {"partial", "unsupported", "contradicted"}
        )
        return (new_part_or_worse > old_part_or_worse) and (old_sup > 0)

    c197 = by_id.get("cand_197")
    checks["cand_197_correctness_0_5_or_1"] = c197 is not None and float(
        c197["new_correctness"]
    ) in {0.5, 1.0}
    c160 = by_id.get("cand_160")
    checks["cand_160_correctness_1"] = (
        c160 is not None and abs(float(c160["new_correctness"]) - 1.0) < 1e-9
    )
    c215 = by_id.get("cand_215")
    checks["cand_215_correctness_1"] = (
        c215 is not None and abs(float(c215["new_correctness"]) - 1.0) < 1e-9
    )
    checks["cand_039_supported_to_partial"] = _moved_sup_to_part("cand_039")
    checks["cand_085_supported_to_partial"] = _moved_sup_to_part("cand_085")
    checks["cand_023_supported_to_partial"] = _moved_sup_to_part("cand_023")

    c051 = by_id.get("cand_051")
    checks["cand_051_plus_2_claims"] = c051 is not None and (
        len(c051["new_labels"]) >= len(c051["old_labels"]) + 2
    )

    good_changed: list[str] = []
    for r in rows:
        qid = str(r["id"])
        if qid in PROBLEM_AUDIT_IDS:
            continue
        labels_changed = sorted(r["old_labels"]) != sorted(r["new_labels"])
        corr_changed = abs(float(r["old_correctness"]) - float(r["new_correctness"])) > 1e-9
        if labels_changed or corr_changed:
            good_changed.append(qid)
    checks["good_rows_changed_le_2"] = len(good_changed) <= 2

    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "good_rows_changed": good_changed,
        "good_rows_changed_count": len(good_changed),
    }


_LABEL_RANK = {
    "supported": 3,
    "partial": 2,
    "unsupported": 1,
    "contradicted": 0,
}


def evaluate_good_rows_regression(
    rows: Sequence[dict[str, Any]],
    v1_claims_by_id: dict[str, Sequence[dict[str, Any]]],
    *,
    overlap_threshold: float = 0.60,
    max_regressed: int = 2,
) -> dict[str, Any]:
    """Amended post-hoc good-rows criterion: count only true regressions, not splits/fixes.

    A good row **regresses** if:
      - a v1 claim (matched to a v2 claim with >= ``overlap_threshold`` content-word overlap)
        receives a strictly worse label (``supported > partial > unsupported > contradicted``), OR
      - ``new_correctness < old_correctness``.
    """
    from evidence_desk.eval.answer_metrics import _content_words

    details: list[dict[str, Any]] = []
    regressed_ids: list[str] = []
    for r in rows:
        qid = str(r["id"])
        if qid in PROBLEM_AUDIT_IDS:
            continue
        old_corr = float(r["old_correctness"])
        new_corr = float(r["new_correctness"])
        corr_regressed = new_corr < old_corr - 1e-9

        v1_claims = list(v1_claims_by_id.get(qid, []))
        v2_claims = list(r.get("new_claims", []))
        claim_regressions: list[dict[str, Any]] = []
        matched_pairs = 0
        for c1 in v1_claims:
            w1 = _content_words(str(c1.get("claim", "")))
            if not w1:
                continue
            best_ov = 0.0
            best_c2: dict[str, Any] | None = None
            for c2 in v2_claims:
                w2 = _content_words(str(c2.get("claim", "")))
                ov = len(w1 & w2) / len(w1)
                if ov > best_ov:
                    best_ov = ov
                    best_c2 = c2
            if best_c2 is not None and best_ov >= overlap_threshold:
                matched_pairs += 1
                l1 = str(c1.get("label", ""))
                l2 = str(best_c2.get("label", ""))
                if _LABEL_RANK.get(l2, -1) < _LABEL_RANK.get(l1, -1):
                    claim_regressions.append(
                        {
                            "v1_claim": str(c1.get("claim", "")),
                            "v1_label": l1,
                            "v2_claim": str(best_c2.get("claim", "")),
                            "v2_label": l2,
                            "overlap": round(best_ov, 3),
                        }
                    )
        regressed = corr_regressed or bool(claim_regressions)
        if regressed:
            regressed_ids.append(qid)
        details.append(
            {
                "id": qid,
                "old_correctness": old_corr,
                "new_correctness": new_corr,
                "correctness_regressed": corr_regressed,
                "v1_claims_count": len(v1_claims),
                "v2_claims_count": len(v2_claims),
                "matched_v1_claims": matched_pairs,
                "claim_regressions": claim_regressions,
                "regressed": regressed,
            }
        )
    return {
        "passed": len(regressed_ids) <= max_regressed,
        "regressed_ids": regressed_ids,
        "regressed_count": len(regressed_ids),
        "good_total": len(details),
        "max_regressed": max_regressed,
        "details": details,
    }


def export_judge_audit_v2(
    *,
    old_audit_csv_path: Path = Path("eval/judge_audit.csv"),
    dev_jsonl_path: Path = Path("eval/dev.jsonl"),
    state_v2_rows: Sequence[dict[str, Any]],
    out_csv_path: Path = Path("eval/judge_audit_v2.csv"),
    judge_context: JudgeContextMode = "passage",
) -> Path:
    """Write eval/judge_audit_v2.csv preserving existing verdicts (never overwrites v1)."""
    if out_csv_path.resolve() == old_audit_csv_path.resolve():
        raise ValueError("Refusing to overwrite eval/judge_audit.csv")
    existing_verdicts: dict[str, tuple[str, str]] = {}
    if old_audit_csv_path.exists():
        with old_audit_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                existing_verdicts[str(r.get("id", ""))] = (
                    str(r.get("my_verdict", "")),
                    str(r.get("notes", "")),
                )
    refs = {
        str(ex["id"]): str(ex.get("reference_answer", ""))
        for ex in (
            json.loads(line)
            for line in dev_jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    fieldnames = [
        "id",
        "type",
        "variant",
        "judge_context",
        "question",
        "reference_answer",
        "answer",
        "cited_passages",
        "judge_claims_and_verdicts",
        "judge_correctness",
        "my_verdict",
        "notes",
    ]
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in state_v2_rows:
            qid = str(r["id"])
            old_v, old_n = existing_verdicts.get(qid, ("", ""))
            cited_txt = " | ".join(
                f"[{c['marker']}] ({c['pmcid']}) {c['quote']}" for c in r.get("citations", [])
            )
            claims_txt = " | ".join(
                f"[{c['label']}] {c['claim']}" for c in r.get("judge_claims", [])
            )
            writer.writerow(
                {
                    "id": qid,
                    "type": r.get("type", ""),
                    "variant": r.get("variant", "A"),
                    "judge_context": judge_context,
                    "question": r.get("question", ""),
                    "reference_answer": refs.get(qid, ""),
                    "answer": r.get("body_answer", r.get("answer", "")),
                    "cited_passages": cited_txt,
                    "judge_claims_and_verdicts": claims_txt,
                    "judge_correctness": r.get("correctness", ""),
                    "my_verdict": old_v,
                    "notes": old_n,
                }
            )
    tmp.replace(out_csv_path)
    return out_csv_path
