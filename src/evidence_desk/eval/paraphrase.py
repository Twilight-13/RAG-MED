"""Paraphrase robustness set v2 (standard medical terms preserved; Qwen checker)."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from evidence_desk.eval.experiments import _file_sha256
from evidence_desk.eval.models import EvalExample, all_gold_spans
from evidence_desk.eval.smoke import load_eval_examples
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest
from evidence_desk.llm.client import LLMClient
from evidence_desk.llm.config import ModelTarget
from evidence_desk.llm.rate_limit import DailyTokenBudgetExceededError, QuotaExhaustedError
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

PARAPHRASE_VERSION = "2.1"

_PARA_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "and",
        "or",
        "but",
        "not",
        "no",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "do",
        "does",
        "did",
        "what",
        "which",
        "how",
        "when",
        "where",
        "why",
        "who",
        "whom",
        "whose",
        "would",
        "could",
        "should",
        "may",
        "might",
        "will",
        "have",
        "has",
        "had",
        # Polite filler words required by Section 4(a)
        "can",
        "you",
        "tell",
        "me",
        "please",
        "explain",
        "describe",
        "know",
        "like",
        "want",
        "about",
        "there",
        "any",
        "some",
        "more",
        "most",
        "very",
    }
)


def content_word_jaccard(original: str, paraphrased: str) -> float:
    """Compute Jaccard similarity of content-word sets (stopwords + polite fillers removed)."""
    import re

    def _cset(text: str) -> set[str]:
        toks = re.findall(r"[a-z0-9]+", (text or "").lower())
        return {t for t in toks if len(t) >= 2 and t not in _PARA_STOPWORDS}

    a = _cset(original)
    b = _cset(paraphrased)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def is_materially_changed(
    original: str,
    paraphrased: str,
    *,
    max_jaccard: float = 0.75,
) -> tuple[bool, float, str]:
    """Return ``(ok, jaccard, reason)`` enforcing non-identical + Jaccard <= 0.75."""
    from evidence_desk.rag.verify import normalize_for_quote_match

    if normalize_for_quote_match(original) == normalize_for_quote_match(paraphrased):
        return False, 1.0, "identical_after_normalisation"
    jac = content_word_jaccard(original, paraphrased)
    if jac > max_jaccard:
        return False, jac, f"jaccard_too_high({jac:.3f}>{max_jaccard:.2f})"
    return True, jac, ""


class _ParaphraseV2Out(BaseModel):
    paraphrased_question: str
    preserved_key_terms: list[str] = Field(default_factory=list)


class ParaphraseCheckV2Out(BaseModel):
    """Structured v2 checker output enforcing standard-terminology preservation."""

    key_terms_original: list[str] = Field(default_factory=list)
    key_terms_present: list[str] = Field(default_factory=list)
    key_terms_missing: list[str] = Field(default_factory=list)
    nonstandard_substitutions: list[str] = Field(default_factory=list)
    same_meaning: bool
    answerable_from_same_evidence: bool


@dataclass(frozen=True)
class ParaphraseSummary:
    """Summary counts from paraphrase generation and verification."""

    input_path: Path
    output_path: Path
    total_rows: int
    answerable_rows: int
    paraphrased_verified: int
    fallback_kept_original: int
    stopped_due_to_budget: bool
    stop_reason: str = ""
    remaining_answerable: int = 0
    paraphrase_version: str = PARAPHRASE_VERSION
    rejection_counts_by_type: dict[str, int] = field(default_factory=dict)
    valid_count: int = 0
    invalid_count: int = 0
    identical_count: int = 0
    jaccard_scores: list[float] = field(default_factory=list)


def evaluate_paraphrase_check_v2(check: ParaphraseCheckV2Out) -> tuple[bool, list[str]]:
    """Return ``(passed, rejection_reasons)`` per pre-registered v2 checker rules.

    Reject if ``key_terms_missing`` or ``nonstandard_substitutions`` is non-empty,
    or if either ``same_meaning`` or ``answerable_from_same_evidence`` is False.
    """
    reasons: list[str] = []
    if check.key_terms_missing:
        reasons.append("key_terms_missing")
    if check.nonstandard_substitutions:
        reasons.append("nonstandard_substitutions")
    if not check.same_meaning:
        reasons.append("same_meaning_false")
    if not check.answerable_from_same_evidence:
        reasons.append("answerable_from_same_evidence_false")
    return len(reasons) == 0, reasons


def _resolve_pinned_gemini_target(llm_client: LLMClient) -> ModelTarget:
    for role_name in ("self_contained", "answerer", "question_gen"):
        chain = llm_client.config.roles.get(role_name)
        if chain is None:
            continue
        for cand in [chain.primary, *chain.fallbacks]:
            if cand.provider == "gemini" and "3.5-flash-lite" in cand.model:
                return cand.model_copy(update={"temperature": 0.3, "max_tokens": 512})
    return ModelTarget(
        provider="gemini", model="gemini-3.5-flash-lite", temperature=0.3, max_tokens=512
    )


def _resolve_pinned_qwen_target(llm_client: LLMClient) -> ModelTarget:
    for role_name in ("judge", "self_contained"):
        chain = llm_client.config.roles.get(role_name)
        if chain is None:
            continue
        for cand in [chain.primary, *chain.fallbacks]:
            if cand.provider == "groq" and "qwen" in cand.model.lower():
                return cand.model_copy(update={"temperature": 0.0, "max_tokens": 512})
    raise ValueError("configs/llm.yaml must configure a Groq qwen fallback model")


def _paraphrase_v2_messages(
    question: str,
    prior_feedback: str = "",
    *,
    strong_restructure: bool = False,
) -> list[dict[str, str]]:
    feedback_line = (
        f"\nPrevious attempt was rejected because: {prior_feedback}. Fix those issues.\n"
        if prior_feedback
        else ""
    )
    strong_line = (
        "CRITICAL: Restructure the sentence and replace everyday (non-medical) words with "
        "natural alternatives; do not just add a polite opening phrase; keep all medical "
        "terms in standard form.\n"
        if strong_restructure
        else ""
    )
    return [
        {
            "role": "system",
            "content": (
                "You rewrite biomedical questions as a patient, caregiver, or student would type "
                "them while preserving standard medical terminology. Return ONLY valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question: {question}\n"
                f"{feedback_line}{strong_line}\n"
                "Rules:\n"
                "1. KEEP every disease, drug, intervention, outcome, biomarker, and method name "
                "in a standard form (abbreviation or full name allowed, e.g., FMT or fecal "
                "microbiota transplantation, DBS or deep brain stimulation).\n"
                "2. NEVER replace a medical term with an archaic, regional, or looser term "
                "(e.g., never write 'shaking palsy' for Parkinson's disease).\n"
                "3. Change ONLY sentence structure and everyday words.\n"
                "4. Write it naturally as a patient, caregiver, or student would type it.\n"
                "5. Keep it completely self-contained (do not mention any paper or study).\n"
                'Return JSON: {"paraphrased_question": str, "preserved_key_terms": [str]}'
            ),
        },
    ]


def _verify_paraphrase_v2_messages(
    original_question: str,
    paraphrased_question: str,
    evidence_quotes: list[str],
    reference_answer: str,
) -> list[dict[str, str]]:
    ev_block = "\n".join(f"- {q}" for q in evidence_quotes[:4])
    return [
        {
            "role": "system",
            "content": (
                "You audit biomedical question paraphrases strictly for terminology preservation, "
                "semantic equivalence, and answerability from the provided evidence. "
                "Return ONLY valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question: {original_question}\n"
                f"Paraphrased question: {paraphrased_question}\n"
                f"Reference answer: {reference_answer}\n\n"
                f"Evidence spans:\n{ev_block}\n\n"
                "List every medical/scientific key term from Original (diseases, drugs, "
                "interventions, outcomes, biomarkers, methods) in 'key_terms_original'. "
                "Mark which standard forms (full name or standard abbreviation) appear in "
                "Paraphrased ('key_terms_present') vs are missing ('key_terms_missing'). "
                "List ANY archaic, regional, colloquial, or looser substitutions in "
                "'nonstandard_substitutions' (e.g., 'shaking palsy' for Parkinson's disease). "
                "Set 'same_meaning' and 'answerable_from_same_evidence' strictly.\n"
                "Return JSON: "
                '{"key_terms_original": [str], "key_terms_present": [str], '
                '"key_terms_missing": [str], "nonstandard_substitutions": [str], '
                '"same_meaning": bool, "answerable_from_same_evidence": bool}'
            ),
        },
    ]


def _state_key(ex_id: str, question: str) -> str:
    digest = hashlib.sha256(f"v{PARAPHRASE_VERSION}\n{ex_id}\n{question}".encode()).hexdigest()[:16]
    return f"{ex_id}:v{PARAPHRASE_VERSION}:{digest}"


def _format_rejection_feedback(check: ParaphraseCheckV2Out, reasons: list[str]) -> str:
    parts: list[str] = []
    if check.key_terms_missing:
        parts.append(f"missing key terms: {', '.join(check.key_terms_missing)}")
    if check.nonstandard_substitutions:
        parts.append(f"nonstandard substitutions: {', '.join(check.nonstandard_substitutions)}")
    if not check.same_meaning:
        parts.append("meaning shifted")
    if not check.answerable_from_same_evidence:
        parts.append("not answerable from the same evidence")
    return "; ".join(parts) if parts else ", ".join(reasons)


def write_paraphrase_review_md(
    *,
    original_files: list[Path],
    paraphrased_files: list[Path],
    out_md_path: Path = Path("eval/paraphrase_review_v2_1.md"),
    summaries: list[ParaphraseSummary] | None = None,
    sample_size: int = 15,
    seed: int = 42,
) -> Path:
    """Write stats table + 15 random VALID original-to-paraphrase v2.1 pairs (fixed seed)."""
    pairs: list[tuple[str, str, str, str, str, float]] = []
    for orig_p, para_p in zip(original_files, paraphrased_files, strict=True):
        if not orig_p.exists() or not para_p.exists():
            continue
        orig_rows = {ex.id: ex for ex in load_eval_examples(orig_p)}
        para_rows = load_eval_examples(para_p)
        for pex in para_rows:
            if pex.type not in {"single_doc", "multi_doc"}:
                continue
            if "paraphrase_invalid" in pex.flags or "paraphrase_v2_fallback" in pex.flags:
                continue
            oex = orig_rows.get(pex.id)
            if oex is None:
                continue
            jac = content_word_jaccard(oex.question, pex.question)
            pairs.append((orig_p.stem, pex.id, pex.type, oex.question, pex.question, jac))

    rng = random.Random(seed)
    chosen = rng.sample(pairs, k=min(sample_size, len(pairs)))
    lines = [
        "# Paraphrase v2.1 Manual Review Sheet\n",
        f"- **Version:** `{PARAPHRASE_VERSION}` | **Seed:** `{seed}` | "
        f"**Sampled:** `{len(chosen)}` of `{len(pairs)}` `paraphrase_valid` pairs\n",
    ]
    if summaries:
        import statistics

        lines.extend(
            [
                "## Split Statistics\n",
                "| Split | Answerable | Valid (`n`) | Invalid | Identical Share | "
                "Jaccard min / median / max | Rejections |",
                "|---|---:|---:|---:|---:|---|---|",
            ]
        )
        for s in summaries:
            js = s.jaccard_scores
            j_str = f"{min(js):.3f} / {statistics.median(js):.3f} / {max(js):.3f}" if js else "n/a"
            id_pct = (100.0 * s.identical_count / s.answerable_rows) if s.answerable_rows else 0.0
            lines.append(
                f"| `{s.input_path.stem}` | {s.answerable_rows} | {s.valid_count} | "
                f"{s.invalid_count} | {s.identical_count}/{s.answerable_rows} ({id_pct:.1f}%) | "
                f"{j_str} | `{s.rejection_counts_by_type}` |"
            )
        lines.append("")
    lines.append("## Sampled Valid Pairs\n")
    for idx, (split_name, qid, qtype, orig_q, para_q, jac) in enumerate(chosen, start=1):
        lines.append(f"## {idx}. `{qid}` (`{split_name}`, `{qtype}`, Jaccard=`{jac:.3f}`)\n")
        lines.append(f"- **ORIG:** {orig_q}")
        lines.append(f"- **PARA:** {para_q}\n")
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_md_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    tmp.replace(out_md_path)
    return out_md_path


def verify_unchanged_ids_and_spans(original_path: Path, paraphrased_path: Path) -> None:
    """Confirm paraphrase JSONL preserves exact example IDs and gold spans."""
    orig = load_eval_examples(original_path)
    para = load_eval_examples(paraphrased_path)
    if [ex.id for ex in orig] != [ex.id for ex in para]:
        raise ValueError(f"ID mismatch between {original_path} and {paraphrased_path}")
    for oex, pex in zip(orig, para, strict=True):
        if oex.gold_spans != pex.gold_spans or oex.extra_gold_spans != pex.extra_gold_spans:
            raise ValueError(f"Gold span mismatch for {oex.id} in {paraphrased_path}")


def write_paraphrase_manifest_v2(
    *,
    summaries: list[ParaphraseSummary],
    out_manifest_path: Path = Path("eval/paraphrase_manifest_v2.json"),
) -> dict[str, Any]:
    """Write paraphrase v2 manifest with version, hashes, counts, and rejection breakdown."""
    files_info: dict[str, Any] = {}
    agg_rejections: Counter[str] = Counter()
    for s in summaries:
        verify_unchanged_ids_and_spans(s.input_path, s.output_path)
        agg_rejections.update(s.rejection_counts_by_type)
        files_info[s.output_path.name] = {
            "source_file": s.input_path.name,
            "source_sha256": _file_sha256(s.input_path),
            "output_sha256": _file_sha256(s.output_path),
            "total_rows": s.total_rows,
            "answerable_rows": s.answerable_rows,
            "paraphrased_verified": s.paraphrased_verified,
            "fallback_kept_original": s.fallback_kept_original,
            "rejection_counts_by_type": dict(sorted(s.rejection_counts_by_type.items())),
            "ids_and_gold_spans_unchanged": True,
        }
    manifest = {
        "created_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "paraphrase_version": PARAPHRASE_VERSION,
        "files": files_info,
        "rejection_counts_by_type": dict(sorted(agg_rejections.items())),
    }
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(out_manifest_path)
    return manifest


def generate_paraphrase_set(
    *,
    eval_file_path: Path,
    out_path: Path,
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    llm_client: LLMClient,
    state_path: Path | None = None,
    bypass_cache: bool = False,
    min_gemini_requests_remaining: int = 0,
) -> ParaphraseSummary:
    """Rewrite answerable questions (v2: standard terms preserved) and verify via Groq Qwen."""
    if not eval_file_path.exists():
        raise FileNotFoundError(
            f"Eval file not found: {eval_file_path}. "
            "Run `make eval-finalize` first or pass --eval-file."
        )
    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)

    examples = load_eval_examples(eval_file_path)
    gemini_target = _resolve_pinned_gemini_target(llm_client)
    qwen_target = _resolve_pinned_qwen_target(llm_client)

    resolved_state = state_path or (
        Path("data/cache/eval") / f"paraphrase_v{PARAPHRASE_VERSION}_{eval_file_path.stem}.jsonl"
    )
    resolved_state.parent.mkdir(parents=True, exist_ok=True)
    cached_by_key: dict[str, dict[str, Any]] = {}
    if resolved_state.exists() and not bypass_cache:
        for line in resolved_state.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                cached_by_key[str(rec["key"])] = rec
            except Exception:
                continue

    out_rows: list[EvalExample] = []
    answerable_total = sum(1 for ex in examples if ex.type in {"single_doc", "multi_doc"})
    verified_count = 0
    fallback_count = 0
    identical_count = 0
    jaccard_scores: list[float] = []
    rejection_counts: Counter[str] = Counter()
    stopped_due_to_budget = False
    stop_reason = ""
    processed_answerable = 0

    try:
        for ex in examples:
            if ex.corpus_sha256 != corpus_sha256:
                raise ValueError(
                    f"Eval row {ex.id} corpus_sha256 mismatch with frozen corpus manifest"
                )
            if ex.type not in {"single_doc", "multi_doc"}:
                out_rows.append(ex)
                continue

            s_key = _state_key(ex.id, ex.question)
            if s_key in cached_by_key:
                saved = cached_by_key[s_key]
                new_q = str(saved["question"])
                note = str(saved["judge_note"])
                flags = list(saved.get("flags", ex.flags))
                for r_key, r_val in dict(saved.get("rejections", {})).items():
                    rejection_counts[str(r_key)] += int(r_val)
                if saved.get("verified", False):
                    verified_count += 1
                else:
                    fallback_count += 1
                if saved.get("identical", False):
                    identical_count += 1
                if "jaccard" in saved:
                    jaccard_scores.append(float(saved["jaccard"]))
                out_rows.append(
                    ex.model_copy(update={"question": new_q, "judge_note": note, "flags": flags})
                )
                processed_answerable += 1
                continue

            evidence_quotes = list(dict.fromkeys(sp.quote for sp in all_gold_spans(ex)))
            rewritten_q = ""
            passed = False
            feedback = ""
            strong_regen = False
            item_rejections: Counter[str] = Counter()
            checker_model = qwen_target.model
            last_jac = 1.0
            is_ident = True

            for _attempt in range(2):
                if min_gemini_requests_remaining > 0:
                    gem_usage = llm_client.daily_usage("gemini", gemini_target.model)
                    if int(gem_usage["requests_remaining"]) < min_gemini_requests_remaining:
                        raise QuotaExhaustedError(
                            f"Stopping paraphrase before gemini/{gemini_target.model} "
                            f"drops below {min_gemini_requests_remaining} remaining requests "
                            f"(remaining={gem_usage['requests_remaining']})"
                        )
                p_out, _p_resp = llm_client.complete_json_target(
                    "answerer",
                    gemini_target,
                    _paraphrase_v2_messages(ex.question, feedback, strong_restructure=strong_regen),
                    _ParaphraseV2Out,
                    temperature=0.3,
                    bypass_cache=bypass_cache,
                )
                cand_q = p_out.paraphrased_question.strip()
                if not cand_q:
                    item_rejections["empty_output"] += 1
                    feedback = "empty paraphrase output"
                    continue
                mat_ok, jac_val, mat_reason = is_materially_changed(ex.question, cand_q)
                last_jac = jac_val
                is_ident = mat_reason == "identical_after_normalisation"
                if not mat_ok:
                    item_rejections["identical" if is_ident else "jaccard_too_high"] += 1
                    feedback = mat_reason
                    strong_regen = True
                    continue
                v_out, v_resp = llm_client.complete_json_target(
                    "judge",
                    qwen_target,
                    _verify_paraphrase_v2_messages(
                        ex.question, cand_q, evidence_quotes, ex.reference_answer
                    ),
                    ParaphraseCheckV2Out,
                    temperature=0.0,
                    bypass_cache=bypass_cache,
                )
                checker_model = v_resp.model
                ok, reasons = evaluate_paraphrase_check_v2(v_out)
                if ok:
                    rewritten_q = cand_q
                    passed = True
                    break
                for r_code in reasons:
                    item_rejections[r_code] += 1
                feedback = _format_rejection_feedback(v_out, reasons)

            rejection_counts.update(item_rejections)
            if passed:
                verified_count += 1
                jaccard_scores.append(round(last_jac, 4))
                new_flags = list(ex.flags)
                note = (
                    f"paraphrase_v{PARAPHRASE_VERSION}_verified ({checker_model}, "
                    f"jaccard={last_jac:.3f})"
                )
                final_q = rewritten_q
            else:
                fallback_count += 1
                if is_ident:
                    identical_count += 1
                new_flags = list(
                    dict.fromkeys(
                        [
                            *ex.flags,
                            "fallback_original",
                            "paraphrase_v2_fallback",
                            "paraphrase_invalid",
                        ]
                    )
                )
                note = f"paraphrase_v{PARAPHRASE_VERSION}_invalid: {feedback}"
                final_q = ex.question

            state_rec = {
                "key": s_key,
                "id": ex.id,
                "paraphrase_version": PARAPHRASE_VERSION,
                "question": final_q,
                "judge_note": note,
                "flags": new_flags,
                "verified": passed,
                "paraphrase_valid": passed,
                "identical": (not passed and is_ident),
                "jaccard": round(last_jac, 4),
                "rejections": dict(item_rejections),
            }
            with resolved_state.open("a", encoding="utf-8") as sh:
                sh.write(json.dumps(state_rec, ensure_ascii=False) + "\n")
            cached_by_key[s_key] = state_rec
            out_rows.append(
                ex.model_copy(update={"question": final_q, "judge_note": note, "flags": new_flags})
            )
            processed_answerable += 1

    except (DailyTokenBudgetExceededError, QuotaExhaustedError) as exc:
        stopped_due_to_budget = True
        stop_reason = str(exc)
        logger.warning(
            "eval-paraphrase stopped gracefully on model quota/budget floor",
            extra={"processed": processed_answerable, "reason": stop_reason},
        )

    if out_rows:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for item in out_rows:
                handle.write(item.model_dump_json() + "\n")
        tmp.replace(out_path)

    return ParaphraseSummary(
        input_path=eval_file_path,
        output_path=out_path,
        total_rows=len(examples),
        answerable_rows=answerable_total,
        paraphrased_verified=verified_count,
        fallback_kept_original=fallback_count,
        stopped_due_to_budget=stopped_due_to_budget,
        stop_reason=stop_reason,
        remaining_answerable=max(0, answerable_total - processed_answerable),
        paraphrase_version=PARAPHRASE_VERSION,
        rejection_counts_by_type=dict(sorted(rejection_counts.items())),
        valid_count=verified_count,
        invalid_count=fallback_count,
        identical_count=identical_count,
        jaccard_scores=jaccard_scores,
    )
