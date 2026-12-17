"""Paraphrase robustness set generator (pinned Gemini rewrite + pinned Groq Qwen check)."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from evidence_desk.eval.models import EvalExample, all_gold_spans
from evidence_desk.eval.smoke import load_eval_examples
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest
from evidence_desk.llm.client import LLMClient
from evidence_desk.llm.config import ModelTarget
from evidence_desk.llm.rate_limit import DailyTokenBudgetExceededError, QuotaExhaustedError
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{3,}")
_COMMON_MED_TERMS = frozenset(
    {
        "parkinson",
        "parkinsons",
        "disease",
        "patients",
        "patient",
        "treatment",
        "therapy",
        "clinical",
        "symptoms",
        "motor",
        "effect",
        "effects",
        "risk",
        "study",
        "studies",
        "compared",
        "between",
        "with",
        "from",
        "that",
        "this",
        "these",
        "those",
        "what",
        "which",
        "when",
        "where",
        "after",
        "before",
        "during",
        "were",
        "been",
        "have",
        "more",
        "most",
        "than",
        "over",
        "into",
        "about",
    }
)


class _ParaphraseOut(BaseModel):
    paraphrased_question: str
    avoided_terms: list[str] = Field(default_factory=list)


class _ParaphraseVerifyOut(BaseModel):
    same_meaning: bool
    answerable_from_evidence: bool
    reason: str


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


def _extract_rare_evidence_terms(question: str, evidence_quotes: list[str]) -> list[str]:
    """Identify distinctive words shared between question and evidence quotes to avoid."""
    q_words = {w.lower() for w in _WORD_RE.findall(question)}
    ev_counts = Counter(w.lower() for q in evidence_quotes for w in _WORD_RE.findall(q))
    shared = [
        w
        for w in sorted(q_words & set(ev_counts.keys()))
        if w not in _COMMON_MED_TERMS and len(w) >= 5
    ]
    # Include rarest shared terms plus long evidence keywords
    shared.sort(key=lambda w: (ev_counts[w], -len(w), w))
    extra_ev = [
        w
        for w, _ in sorted(ev_counts.items(), key=lambda kv: (kv[1], -len(kv[0]), kv[0]))
        if w not in _COMMON_MED_TERMS and w not in shared and len(w) >= 7
    ]
    return (shared + extra_ev)[:10]


def _resolve_pinned_gemini_target(llm_client: LLMClient) -> ModelTarget:
    for role_name in ("self_contained", "answerer", "question_gen"):
        chain = llm_client.config.roles.get(role_name)
        if chain is None:
            continue
        for cand in [chain.primary, *chain.fallbacks]:
            if cand.provider == "gemini" and "3.5-flash-lite" in cand.model:
                return cand.model_copy(update={"temperature": 0.2, "max_tokens": 512})
    return ModelTarget(
        provider="gemini", model="gemini-3.5-flash-lite", temperature=0.2, max_tokens=512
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


def _paraphrase_messages(
    question: str,
    evidence_quotes: list[str],
    rare_terms: list[str],
    prior_feedback: str = "",
) -> list[dict[str, str]]:
    ev_block = "\n".join(f"- {q}" for q in evidence_quotes[:4])
    avoid_str = ", ".join(rare_terms) if rare_terms else "(rare exact words in the evidence)"
    feedback_line = (
        f"\nPrevious attempt failed verification ({prior_feedback}); fix that drift.\n"
        if prior_feedback
        else ""
    )
    return [
        {
            "role": "system",
            "content": (
                "You rewrite biomedical benchmark questions to test semantic retrieval "
                "robustness. Preserve exact meaning without copying rare lexical keywords "
                "from the evidence. Return ONLY valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question: {question}\n\n"
                f"Evidence passages:\n{ev_block}\n\n"
                f"Rare/distinctive words from evidence to AVOID reusing verbatim: {avoid_str}\n"
                f"{feedback_line}\n"
                "Rewrite the question using plain synonyms, mechanistic descriptions, or "
                "equivalent clinical phrasing so it preserves the EXACT meaning and remains "
                "completely self-contained for Parkinson's disease, without mentioning any paper "
                "or study.\n"
                'Return JSON: {"paraphrased_question": str, "avoided_terms": [str]}'
            ),
        },
    ]


def _verify_paraphrase_messages(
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
                "You verify paraphrase faithfulness for a biomedical retrieval benchmark. "
                "Answer STRICTLY from the provided evidence. Return ONLY valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question: {original_question}\n"
                f"Paraphrased question: {paraphrased_question}\n"
                f"Expected reference answer: {reference_answer}\n\n"
                f"Evidence spans:\n{ev_block}\n\n"
                "1) Does the paraphrased question preserve the same core clinical/scientific "
                "meaning?\n"
                "2) Is it still directly answerable from ONLY these evidence spans?\n"
                'Return JSON: {"same_meaning": bool, "answerable_from_evidence": bool, '
                '"reason": "one short sentence"}'
            ),
        },
    ]


def _state_key(ex_id: str, question: str) -> str:
    digest = hashlib.sha256(f"{ex_id}\n{question}".encode()).hexdigest()[:16]
    return f"{ex_id}:{digest}"


def generate_paraphrase_set(
    *,
    eval_file_path: Path,
    out_path: Path,
    corpus_manifest_path: Path = Path("data/medical/corpus_manifest.json"),
    documents_path: Path = Path("data/medical/documents.jsonl"),
    llm_client: LLMClient,
    state_path: Path | None = None,
    bypass_cache: bool = False,
) -> ParaphraseSummary:
    """Rewrite answerable questions without rare evidence words and verify via Groq Qwen.

    Pinned Gemini 3.5 Flash-Lite performs the rewrite; pinned Groq Qwen checks
    answerability against the original evidence. Gold spans stay identical.
    """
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
        Path("data/cache/eval") / f"paraphrase_{eval_file_path.stem}.jsonl"
    )
    resolved_state.parent.mkdir(parents=True, exist_ok=True)
    cached_by_key: dict[str, dict[str, object]] = {}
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
                if saved.get("verified", False):
                    verified_count += 1
                else:
                    fallback_count += 1
                out_rows.append(
                    ex.model_copy(update={"question": new_q, "judge_note": note, "flags": flags})
                )
                processed_answerable += 1
                continue

            evidence_quotes = list(dict.fromkeys(sp.quote for sp in all_gold_spans(ex)))
            rare_terms = _extract_rare_evidence_terms(ex.question, evidence_quotes)

            rewritten_q = ""
            verify_reason = ""
            passed = False
            feedback = ""
            for attempt in range(2):
                p_out, p_resp = llm_client.complete_json_target(
                    "answerer",
                    gemini_target,
                    _paraphrase_messages(ex.question, evidence_quotes, rare_terms, feedback),
                    _ParaphraseOut,
                    temperature=0.2 if attempt == 0 else 0.4,
                    bypass_cache=bypass_cache,
                )
                cand_q = p_out.paraphrased_question.strip()
                if not cand_q:
                    feedback = "empty paraphrase output"
                    continue
                v_out, v_resp = llm_client.complete_json_target(
                    "judge",
                    qwen_target,
                    _verify_paraphrase_messages(
                        ex.question, cand_q, evidence_quotes, ex.reference_answer
                    ),
                    _ParaphraseVerifyOut,
                    bypass_cache=bypass_cache,
                )
                if v_out.same_meaning and v_out.answerable_from_evidence:
                    rewritten_q = cand_q
                    verify_reason = v_out.reason.strip()
                    passed = True
                    break
                feedback = v_out.reason.strip() or "verification rejected answerability/equivalence"

            if passed:
                verified_count += 1
                new_flags = list(ex.flags)
                note = f"paraphrase_verified ({v_resp.model}): {verify_reason}"
                final_q = rewritten_q
            else:
                fallback_count += 1
                new_flags = list(dict.fromkeys([*ex.flags, "paraphrase_fallback_original"]))
                note = f"paraphrase_rejected_kept_original: {feedback}"
                final_q = ex.question

            state_rec = {
                "key": s_key,
                "id": ex.id,
                "question": final_q,
                "judge_note": note,
                "flags": new_flags,
                "verified": passed,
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
    )
