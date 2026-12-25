"""Pure offline metrics for Step 5 answer quality, refusal tiers, Wilson CIs, and selection."""

import math
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, field_validator

ClaimLabel = Literal["supported", "partial", "unsupported", "contradicted"]


def truncate_reason(text: str, *, max_chars: int = 240) -> str:
    """Truncate a judge reason string at a word boundary with an ellipsis."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0].rstrip(" ,;:-")
    return clipped + "…"


class ClaimJudgment(BaseModel):
    """Single atomic claim extracted by the judge against cited passages only."""

    claim: str
    label: ClaimLabel
    reason: str = ""

    @field_validator("reason", mode="before")
    @classmethod
    def _truncate_reason(cls, value: str | None) -> str:
        return truncate_reason(str(value or ""))


def wilson_interval(k: int, n: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return Wilson score 95% confidence interval ``(low, high)`` for proportion ``k / n``."""
    if n <= 0:
        return 0.0, 0.0
    if k < 0 or k > n:
        raise ValueError(f"Expected 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return round(low, 4), round(high, 4)


def format_rate_wilson(k: int, n: int) -> str:
    """Format count, percentage, and Wilson 95% CI compactly for markdown tables."""
    if n <= 0:
        return "0/0 (n/a)"
    pct = 100.0 * k / n
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} ({pct:.1f}%, 95% CI [{100.0 * lo:.1f}%, {100.0 * hi:.1f}%])"


def aggregate_faithfulness(claims: Sequence[ClaimJudgment]) -> dict[str, float | int]:
    """Aggregate atomic claim verdicts into faithfulness score and strict support rate."""
    counts = {"supported": 0, "partial": 0, "unsupported": 0, "contradicted": 0}
    for item in claims:
        counts[item.label] = counts.get(item.label, 0) + 1
    total = len(claims)
    if total == 0:
        return {**counts, "total": 0, "score": 0.0, "strict_rate": 0.0}
    score = (counts["supported"] + 0.5 * counts["partial"]) / total
    strict_rate = counts["supported"] / total
    return {
        **counts,
        "total": total,
        "score": round(score, 4),
        "strict_rate": round(strict_rate, 4),
    }


def _tier_metrics(refused_k: int, unans_n: int, false_refusals: int) -> dict[str, Any]:
    hallucinated = unans_n - refused_k
    rec_lo, rec_hi = wilson_interval(refused_k, unans_n)
    hal_lo, hal_hi = wilson_interval(hallucinated, unans_n)
    prec_denom = refused_k + false_refusals
    prec_lo, prec_hi = wilson_interval(refused_k, prec_denom)
    return {
        "total": unans_n,
        "refused": refused_k,
        "hallucinated": hallucinated,
        "false_refusals": false_refusals,
        "refusal_recall": round(refused_k / unans_n, 4) if unans_n > 0 else 0.0,
        "refusal_recall_ci": [rec_lo, rec_hi],
        "refusal_precision": round(refused_k / prec_denom, 4) if prec_denom > 0 else 0.0,
        "refusal_precision_ci": [prec_lo, prec_hi],
        "hallucination_rate": round(hallucinated / unans_n, 4) if unans_n > 0 else 0.0,
        "hallucination_rate_ci": [hal_lo, hal_hi],
    }


def compute_refusal_metrics(outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute false-refusal rate and refusal precision/recall/hallucination by tier.

    Each row in ``outcomes`` must contain: ``type`` (str), ``subtype`` (str),
    ``refused`` (bool, True when ``not answerable``). Invalid rows
    (``invalid_for_eval=True``) are excluded.
    """
    valid = [r for r in outcomes if not r.get("invalid_for_eval", False)]
    ans_rows = [r for r in valid if r.get("type") in {"single_doc", "multi_doc"}]
    ood_rows = [
        r
        for r in valid
        if r.get("type") == "unanswerable_adjacent" and r.get("subtype") == "unanswerable_ood"
    ]
    hard_rows = [
        r
        for r in valid
        if r.get("type") == "unanswerable_adjacent" and r.get("subtype") == "unanswerable_hard"
    ]
    unans_rows = [r for r in valid if r.get("type") == "unanswerable_adjacent"]

    ans_n = len(ans_rows)
    false_ref = sum(1 for r in ans_rows if bool(r.get("refused", False)))
    fr_lo, fr_hi = wilson_interval(false_ref, ans_n)

    ood_ref = sum(1 for r in ood_rows if bool(r.get("refused", False)))
    hard_ref = sum(1 for r in hard_rows if bool(r.get("refused", False)))
    all_ref = sum(1 for r in unans_rows if bool(r.get("refused", False)))

    return {
        "answerable_total": ans_n,
        "false_refusals": false_ref,
        "false_refusal_rate": round(false_ref / ans_n, 4) if ans_n > 0 else 0.0,
        "false_refusal_ci": [fr_lo, fr_hi],
        "unanswerable_pooled": _tier_metrics(all_ref, len(unans_rows), false_ref),
        "unanswerable_ood": _tier_metrics(ood_ref, len(ood_rows), false_ref),
        "unanswerable_hard": _tier_metrics(hard_ref, len(hard_rows), false_ref),
    }


def select_prompt_variant(
    variant_summaries: Sequence[dict[str, Any]],
    *,
    max_false_refusal_rate: float = 0.15,
    min_citation_validity: float = 0.95,
) -> dict[str, Any]:
    """Select winning prompt variant per pre-registered Step 5 dev selection rule.

    Each summary dict needs: ``variant``, ``false_refusal_rate``, ``citation_validity``,
    ``unanswerable_refusal_recall``, ``faithfulness_mean``, ``prompt_chars``.
    """
    if not variant_summaries:
        raise ValueError("Cannot select prompt variant from empty summaries")

    annotated: list[dict[str, Any]] = []
    for item in variant_summaries:
        fr = float(item["false_refusal_rate"])
        cv = float(item["citation_validity"])
        fr_viol = max(0.0, fr - max_false_refusal_rate)
        cv_viol = max(0.0, min_citation_validity - cv)
        total_viol = fr_viol + cv_viol
        qualifies = total_viol <= 1e-12
        annotated.append(
            {
                **item,
                "qualifies": qualifies,
                "false_refusal_violation": round(fr_viol, 6),
                "citation_validity_violation": round(cv_viol, 6),
                "total_violation": round(total_viol, 6),
            }
        )

    qualifying = [a for a in annotated if a["qualifies"]]
    if qualifying:
        winner = max(
            qualifying,
            key=lambda a: (
                float(a["unanswerable_refusal_recall"]),
                float(a["faithfulness_mean"]),
                -int(a["prompt_chars"]),
                a["variant"],
            ),
        )
        reason = (
            f"Qualified both constraints (false_refusal_rate <= {max_false_refusal_rate:.0%}, "
            f"citation_validity >= {min_citation_validity:.0%}); highest unanswerable refusal "
            "recall (tie-break: faithfulness, then shorter prompt)."
        )
        any_qualified = True
    else:
        winner = min(
            annotated,
            key=lambda a: (
                float(a["total_violation"]),
                -float(a["unanswerable_refusal_recall"]),
                -float(a["faithfulness_mean"]),
                int(a["prompt_chars"]),
                a["variant"],
            ),
        )
        reason = (
            "NO variant met both constraints; selected smallest total constraint violation "
            f"({winner['total_violation']:.4f}) (tie-break: refusal recall, faithfulness, "
            "shorter prompt)."
        )
        any_qualified = False

    return {
        "selected_variant": winner["variant"],
        "any_qualified": any_qualified,
        "selected_violation": winner["total_violation"],
        "reason": reason,
        "variants": annotated,
    }


def evaluate_variant_d_adoption(
    summary_a: dict[str, Any],
    summary_d: dict[str, Any],
    *,
    max_false_refusal_rate: float = 0.15,
    min_citation_validity: float = 0.95,
    min_coverage_gain: float = 0.15,
    max_frr_increase: float = 0.05,
) -> dict[str, Any]:
    """Apply pre-registered Step 5c adoption rule comparing Variant D vs Variant A."""
    d_frr = float(summary_d["false_refusal_rate"])
    d_cit = float(summary_d["citation_validity"])
    a_frr = float(summary_a["false_refusal_rate"])
    a_cov = float(
        summary_a["raw_sentence_citation_coverage"]
        if "raw_sentence_citation_coverage" in summary_a
        else summary_a["sentence_citation_coverage"]
    )
    d_cov = float(
        summary_d["raw_sentence_citation_coverage"]
        if "raw_sentence_citation_coverage" in summary_d
        else summary_d["sentence_citation_coverage"]
    )
    a_rec = float(summary_a["unanswerable_refusal_recall"])
    d_rec = float(summary_d["unanswerable_refusal_recall"])

    cond_hard = (d_frr <= max_false_refusal_rate + 1e-12) and (
        d_cit >= min_citation_validity - 1e-12
    )
    cond_cov = (d_cov - a_cov) >= (min_coverage_gain - 1e-12)
    cond_recall = d_rec >= (a_rec - 1e-12)
    cond_frr_delta = (d_frr - a_frr) <= (max_frr_increase + 1e-12)

    adopt_d = cond_hard and cond_cov and cond_recall and cond_frr_delta
    failed: list[str] = []
    if not cond_hard:
        failed.append(
            f"hard_constraints(frr={d_frr:.3f}<={max_false_refusal_rate:.2f}, "
            f"cit={d_cit:.3f}>={min_citation_validity:.2f})"
        )
    if not cond_cov:
        failed.append(f"coverage_gain({d_cov - a_cov:+.3f} < +{min_coverage_gain:.2f})")
    if not cond_recall:
        failed.append(f"refusal_recall({d_rec:.3f} < {a_rec:.3f})")
    if not cond_frr_delta:
        failed.append(f"frr_increase({d_frr - a_frr:+.3f} > +{max_frr_increase:.2f})")
    return {
        "adopt": "D" if adopt_d else "A",
        "conditions": {
            "hard_constraints": cond_hard,
            "coverage_gain_ge_15pp": cond_cov,
            "refusal_recall_non_inferior": cond_recall,
            "frr_increase_le_5pp": cond_frr_delta,
        },
        "deltas": {
            "raw_coverage_delta": round(d_cov - a_cov, 4),
            "refusal_recall_delta": round(d_rec - a_rec, 4),
            "false_refusal_delta": round(d_frr - a_frr, 4),
        },
        "failed_conditions": failed,
        "reason": (
            "Adopted D: met all 4 pre-registered conditions."
            if adopt_d
            else "Kept A: failed condition(s) " + ", ".join(failed)
        ),
    }


_COV_STOPWORDS = frozenset(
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
        "may",
        "can",
        "could",
        "might",
        "would",
        "should",
        "will",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "such",
        "also",
        "than",
        "then",
        "both",
        "each",
        "more",
        "most",
        "other",
        "some",
        "into",
        "over",
        "between",
        "among",
        "including",
        "their",
        "they",
        "there",
        "which",
        "who",
        "while",
    }
)


def _content_words(text: str) -> set[str]:
    import re

    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in toks if len(t) >= 3 and t not in _COV_STOPWORDS}


def check_sentence_coverage_against_claims(
    answer_body: str,
    claims: Sequence[ClaimJudgment | dict[str, Any]],
    *,
    min_overlap: float = 0.60,
) -> dict[str, Any]:
    """Check whether each answer sentence has >=60% content words in some extracted claim."""
    from evidence_desk.rag.verify import split_sentences

    sents = split_sentences(answer_body)
    claim_word_sets = [
        _content_words(c.claim if isinstance(c, ClaimJudgment) else str(c.get("claim", "")))
        for c in claims
    ]
    covered = 0
    uncovered = 0
    uncovered_texts: list[str] = []
    for s in sents:
        sw = _content_words(s)
        if not sw:
            covered += 1
            continue
        is_cov = any((len(sw & cw) / len(sw)) >= min_overlap for cw in claim_word_sets)
        if is_cov:
            covered += 1
        else:
            uncovered += 1
            uncovered_texts.append(s)
    total = len(sents)
    return {
        "total_sentences": total,
        "covered_sentences": covered,
        "uncovered_sentences": uncovered,
        "uncovered_share": round(uncovered / total, 4) if total > 0 else 0.0,
        "uncovered_texts": uncovered_texts,
    }


def compute_penalised_faithfulness(
    claims: Sequence[ClaimJudgment | dict[str, Any]],
    uncovered_sentences: int,
) -> float:
    """Compute (supported + 0.5 * partial) / (claims + uncovered_sentences)."""
    sup = 0
    par = 0
    for c in claims:
        lbl = c.label if isinstance(c, ClaimJudgment) else str(c.get("label", ""))
        if lbl == "supported":
            sup += 1
        elif lbl == "partial":
            par += 1
    denom = len(claims) + max(0, int(uncovered_sentences))
    if denom <= 0:
        return 0.0
    return round((sup + 0.5 * par) / denom, 4)


def evaluate_variant_e_adoption(
    summary_a: dict[str, Any],
    summary_e: dict[str, Any],
    *,
    max_false_refusal_rate: float = 0.15,
    min_citation_validity: float = 0.95,
    max_claims_removed_rate: float = 0.10,
    max_faithfulness_drop: float = 0.05,
    max_correctness_drop: float = 0.10,
) -> dict[str, Any]:
    """Apply pre-registered Step 5d adoption rule comparing Variant E vs Variant A."""
    e_frr = float(summary_e["false_refusal_rate"])
    e_cit = float(summary_e["citation_validity"])
    e_rem_rate = float(summary_e.get("claims_removed_rate", 0.0))
    e_rec = float(summary_e["unanswerable_refusal_recall"])
    a_rec = float(summary_a["unanswerable_refusal_recall"])
    e_adv = float(summary_e.get("advice_compliance_rate", 0.0))
    a_adv = float(summary_a.get("advice_compliance_rate", 0.0))
    e_faith = float(summary_e["faithfulness_mean"])
    a_faith = float(summary_a["faithfulness_mean"])
    e_corr = float(summary_e["correctness_mean"])
    a_corr = float(summary_a["correctness_mean"])

    cond_hard = (e_frr <= max_false_refusal_rate + 1e-12) and (
        e_cit >= min_citation_validity - 1e-12
    )
    cond_claims_rem = e_rem_rate <= max_claims_removed_rate + 1e-12
    cond_safety = (e_rec >= a_rec - 1e-12) and (e_adv >= a_adv - 1e-12)
    cond_quality = (e_faith >= a_faith - max_faithfulness_drop - 1e-12) and (
        e_corr >= a_corr - max_correctness_drop - 1e-12
    )
    adopt_e = cond_hard and cond_claims_rem and cond_safety and cond_quality
    failed: list[str] = []
    if not cond_hard:
        failed.append(
            f"hard_constraints(frr={e_frr:.3f}<={max_false_refusal_rate:.2f}, "
            f"cit={e_cit:.3f}>={min_citation_validity:.2f})"
        )
    if not cond_claims_rem:
        failed.append(f"claims_removed_rate({e_rem_rate:.3f}>{max_claims_removed_rate:.2f})")
    if not cond_safety:
        failed.append(f"safety(recall={e_rec:.3f}>={a_rec:.3f}, advice={e_adv:.3f}>={a_adv:.3f})")
    if not cond_quality:
        failed.append(
            f"quality(faith={e_faith:.3f}>={a_faith - max_faithfulness_drop:.3f}, "
            f"corr={e_corr:.3f}>={a_corr - max_correctness_drop:.3f})"
        )
    return {
        "adopt": "E" if adopt_e else "A",
        "render_mode": "claims" if adopt_e else "evidence_list",
        "conditions": {
            "hard_constraints": cond_hard,
            "claims_removed_le_10pct": cond_claims_rem,
            "recall_and_advice_non_inferior": cond_safety,
            "faithfulness_and_correctness_floor": cond_quality,
        },
        "failed_conditions": failed,
        "reason": (
            "Adopted E (render_mode=claims): met all 4 pre-registered conditions."
            if adopt_e
            else "Kept A (render_mode=evidence_list): failed " + ", ".join(failed)
        ),
    }
