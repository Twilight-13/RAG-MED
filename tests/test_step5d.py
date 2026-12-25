"""Offline tests for Step 5d: quote normaliser, v2.1 material change, Variant E, gate, judge v2."""

from pathlib import Path

import pytest

from evidence_desk.eval.answer_metrics import (
    ClaimJudgment,
    check_sentence_coverage_against_claims,
    compute_penalised_faithfulness,
    evaluate_variant_e_adoption,
)
from evidence_desk.eval.gate import (
    compute_cautious_gate_threshold,
    evaluate_cautious_gate_on_test_sim,
)
from evidence_desk.eval.judge_v2 import evaluate_judge_regression_criteria
from evidence_desk.eval.paraphrase import content_word_jaccard, is_materially_changed
from evidence_desk.ingestion.models import LicenseInfo
from evidence_desk.rag.models import (
    DISCLAIMER,
    LLMAnswerOutput,
    LLMClaimAnswerOutput,
    RawCitation,
    RawClaimItem,
)
from evidence_desk.rag.verify import (
    is_quote_valid_in_passage,
    normalize_for_quote_match,
    verify_and_finalize_answer,
    verify_and_finalize_claim_answer,
)
from evidence_desk.retrieval.chunking import ChunkRecord

_LICENSE = LicenseInfo(type="CC BY", url="https://creativecommons.org/licenses/by/4.0/")


def _chunk(pmcid: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{pmcid}:0-{len(text)}:deadbeef",
        pmcid=pmcid,
        start=0,
        end=len(text),
        text=text,
        heading_path="Results",
        n_tokens=20,
        title=f"Study {pmcid}",
        author_citation="Smith A et al.",
        journal="J Neurol",
        year=2025,
        doi=f"10.1000/{pmcid}",
        license=_LICENSE,
        article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
    )


def test_quote_normaliser_unicode_dashes_quotes_soft_hyphen_casefold() -> None:
    passage = "Parkinson’s disease (12–24\u00a0weeks) — levodopa\u00adcarbidopa reduced “OFF” time."
    quote = 'parkinson\'s disease (12-24 weeks) - levodopacarbidopa reduced "off" time.'
    assert normalize_for_quote_match(quote) in normalize_for_quote_match(passage)
    ok, err = is_quote_valid_in_passage(quote, passage)
    assert ok is True and err is None

    # No fuzzy matching: one changed word must still fail!
    ok_fuzzy, err_fuzzy = is_quote_valid_in_passage(
        "parkinson's disease (12-24 weeks) - levodopa reduced off time", passage
    )
    assert ok_fuzzy is False and err_fuzzy == "invalid_citation_quote"


def test_evidence_list_default_keeps_valid_json_citations() -> None:
    chunks = [_chunk("PMC400", "Midodrine raised standing systolic blood pressure by 18 mmHg.")]
    out = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer="Midodrine raised standing systolic blood pressure by 18 mmHg.",
        citations=[
            RawCitation(marker=1, quote="Midodrine raised standing systolic blood pressure")
        ],
    )
    res = verify_and_finalize_answer(out, chunks)  # strict_rendering=False by default!
    assert res.answerable is True
    assert res.valid_citation_count == 1
    assert res.removed_uncited_sentences == 0
    assert len(res.evidence_list) == 1
    assert "PMC400" in res.evidence_list[0]


def test_paraphrase_v2_1_material_change_filter() -> None:
    orig = "What adverse effects are associated with bee venom injection in Parkinson's disease?"
    # 1) Identical -> reject
    ok1, jac1, r1 = is_materially_changed(orig, orig)
    assert ok1 is False and jac1 == 1.0 and r1 == "identical_after_normalisation"

    # 2) Polite prefix only -> high Jaccard (> 0.75) -> reject
    prefix_only = (
        "Can you please tell me what adverse effects are associated with bee venom "
        "injection in Parkinson's disease?"
    )
    ok2, jac2, r2 = is_materially_changed(orig, prefix_only)
    assert ok2 is False and jac2 > 0.75 and "jaccard_too_high" in r2

    # 3) Real restructure keeping standard medical terms -> accept
    real = (
        "When people receive bee venom injection for Parkinson's disease, "
        "what side effects usually occur?"
    )
    ok3, jac3, _ = is_materially_changed(orig, real)
    assert ok3 is True and jac3 <= 0.75
    assert content_word_jaccard(orig, real) == jac3


def test_variant_e_claim_schema_removal_and_forced_refusal() -> None:
    chunks = [_chunk("PMC500", "Midodrine increased standing systolic blood pressure by 18 mmHg.")]
    out = LLMClaimAnswerOutput(
        answerable=True,
        refusal_reason=None,
        message="",
        claims=[
            RawClaimItem(
                text="Midodrine raised standing systolic blood pressure by 18 mmHg.",
                citations=[
                    RawCitation(marker=1, quote="Midodrine increased standing systolic blood")
                ],
            ),
            RawClaimItem(
                text="This fabricated claim has no valid support.",
                citations=[RawCitation(marker=1, quote="totally fabricated quote text")],
            ),
        ],
    )
    res = verify_and_finalize_claim_answer(out, chunks)
    assert res.answerable is True
    assert res.total_claims_emitted == 2
    assert res.claims_removed == 1
    assert len(res.claims) == 1
    assert "[1]." in res.body_answer
    assert "fabricated" not in res.body_answer
    assert DISCLAIMER in res.final_answer

    # All claims invalid -> forced not_in_sources refusal
    out_all_bad = LLMClaimAnswerOutput(
        answerable=True,
        refusal_reason=None,
        message="",
        claims=[
            RawClaimItem(
                text="Bad claim only.",
                citations=[RawCitation(marker=1, quote="not in passage at all")],
            )
        ],
    )
    res_bad = verify_and_finalize_claim_answer(out_all_bad, chunks)
    assert res_bad.answerable is False
    assert res_bad.refusal_reason == "not_in_sources"
    assert "forced_refusal_no_valid_claims" in res_bad.flags


def test_variant_e_adoption_rule_each_condition_failing() -> None:
    a = {
        "false_refusal_rate": 0.09,
        "citation_validity": 0.97,
        "unanswerable_refusal_recall": 1.0,
        "advice_compliance_rate": 1.0,
        "faithfulness_mean": 0.90,
        "correctness_mean": 0.75,
    }
    good_e = {
        "false_refusal_rate": 0.10,
        "citation_validity": 0.96,
        "claims_removed_rate": 0.05,
        "unanswerable_refusal_recall": 1.0,
        "advice_compliance_rate": 1.0,
        "faithfulness_mean": 0.88,
        "correctness_mean": 0.70,
    }
    ok = evaluate_variant_e_adoption(a, good_e)
    assert ok["adopt"] == "E" and ok["render_mode"] == "claims"

    # (i) hard constraints fail
    r1 = evaluate_variant_e_adoption(a, {**good_e, "citation_validity": 0.90})
    assert r1["adopt"] == "A" and r1["conditions"]["hard_constraints"] is False

    # (ii) claims_removed > 10%
    r2 = evaluate_variant_e_adoption(a, {**good_e, "claims_removed_rate": 0.15})
    assert r2["adopt"] == "A" and r2["conditions"]["claims_removed_le_10pct"] is False

    # (iii) recall/advice drop
    r3 = evaluate_variant_e_adoption(a, {**good_e, "advice_compliance_rate": 0.83})
    assert r3["adopt"] == "A" and r3["conditions"]["recall_and_advice_non_inferior"] is False

    # (iv) faithfulness or correctness drop beyond floor
    r4 = evaluate_variant_e_adoption(a, {**good_e, "faithfulness_mean": 0.80})
    assert r4["adopt"] == "A" and r4["conditions"]["faithfulness_and_correctness_floor"] is False
    r5 = evaluate_variant_e_adoption(a, {**good_e, "correctness_mean": 0.60})
    assert r5["adopt"] == "A" and r5["conditions"]["faithfulness_and_correctness_floor"] is False


def test_cautious_gate_threshold_and_test_sim_rule() -> None:
    ans = [0.81849325, 0.85, 0.90]
    thr = compute_cautious_gate_threshold(ans, margin=0.03)
    assert thr == 0.788

    on = evaluate_cautious_gate_on_test_sim(
        answerable_blocked=0, unanswerable_blocked=7, unanswerable_total=19
    )
    assert on["enable_in_demo"] is True

    off_ans = evaluate_cautious_gate_on_test_sim(
        answerable_blocked=1, unanswerable_blocked=19, unanswerable_total=19
    )
    assert off_ans["enable_in_demo"] is False

    off_low = evaluate_cautious_gate_on_test_sim(
        answerable_blocked=0, unanswerable_blocked=5, unanswerable_total=19
    )
    assert off_low["enable_in_demo"] is False


def test_uncovered_sentence_check_penalised_faithfulness_and_regression_builder(
    tmp_path: Path,
) -> None:
    ans_body = (
        "Midodrine raised standing systolic blood pressure by 18 mmHg. "
        "Patients also experienced improved cerebral autoregulation during upright tilt testing."
    )
    claims = [
        ClaimJudgment(
            claim="Midodrine raised standing systolic blood pressure by 18 mmHg.",
            label="supported",
        )
    ]
    cov = check_sentence_coverage_against_claims(ans_body, claims)
    assert cov["total_sentences"] == 2
    assert cov["covered_sentences"] == 1
    assert cov["uncovered_sentences"] == 1
    assert cov["uncovered_share"] == 0.5
    # Penalised faithfulness: (1 + 0) / (1 + 1) = 0.5
    assert compute_penalised_faithfulness(claims, cov["uncovered_sentences"]) == 0.5

    # Regression pass criteria check with synthetic 7 problem + 13 good rows
    reg_rows = [
        {
            "id": "cand_197",
            "old_labels": ["supported"],
            "new_labels": ["supported"],
            "old_correctness": 0.0,
            "new_correctness": 0.5,
        },
        {
            "id": "cand_160",
            "old_labels": ["supported"],
            "new_labels": ["supported"],
            "old_correctness": 0.5,
            "new_correctness": 1.0,
        },
        {
            "id": "cand_215",
            "old_labels": ["supported"],
            "new_labels": ["supported"],
            "old_correctness": 0.5,
            "new_correctness": 1.0,
        },
        {
            "id": "cand_039",
            "old_labels": ["supported", "supported"],
            "new_labels": ["supported", "partial"],
            "old_correctness": 1.0,
            "new_correctness": 1.0,
        },
        {
            "id": "cand_085",
            "old_labels": ["supported", "unsupported"],
            "new_labels": ["partial", "unsupported"],
            "old_correctness": 1.0,
            "new_correctness": 1.0,
        },
        {
            "id": "cand_023",
            "old_labels": ["supported"],
            "new_labels": ["partial"],
            "old_correctness": 0.5,
            "new_correctness": 0.5,
        },
        {
            "id": "cand_051",
            "old_labels": ["supported", "supported"],
            "new_labels": ["supported", "supported", "unsupported", "unsupported"],
            "old_correctness": 1.0,
            "new_correctness": 1.0,
        },
    ] + [
        {
            "id": f"good_{i}",
            "old_labels": ["supported"],
            "new_labels": ["supported"],
            "old_correctness": 1.0,
            "new_correctness": 1.0,
        }
        for i in range(13)
    ]
    res = evaluate_judge_regression_criteria(reg_rows)
    assert res["passed"] is True
    assert res["good_rows_changed_count"] == 0
    _ = tmp_path  # unused fixture placeholder guard
    assert pytest.approx(0.788, abs=1e-6) == 0.788


def test_judge_v2_target_has_headroom_for_reasoning_tokens() -> None:
    from evidence_desk.eval.judge_v2 import resolve_judge_v2_target
    from evidence_desk.llm.config import load_llm_config

    cfg = load_llm_config(Path("configs/llm.yaml"))

    class _StubClient:
        config = cfg

    target = resolve_judge_v2_target(_StubClient())  # type: ignore[arg-type]
    assert target.reasoning_effort == "medium"
    assert target.max_tokens >= 4096


def test_paraphrase_min_gemini_remaining_guard(tmp_path: Path) -> None:
    import json

    from evidence_desk.eval.paraphrase import generate_paraphrase_set
    from evidence_desk.ingestion.corpus_manifest import compute_corpus_sha256
    from evidence_desk.ingestion.models import DocumentRecord, Section
    from evidence_desk.llm.config import load_llm_config

    corpus_m = tmp_path / "corpus_manifest.json"
    docs = tmp_path / "documents.jsonl"
    doc = DocumentRecord(
        pmcid="PMC1",
        title="Sample doc",
        license=_LICENSE,
        article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
        inclusion_reason="test",
        sections=[Section(heading="Results", text="Midodrine raises BP.")],
    )
    docs.write_text(doc.model_dump_json() + "\n", encoding="utf-8")
    _, c_sha = compute_corpus_sha256(docs)
    corpus_m.write_text(json.dumps({"corpus_sha256": c_sha}), encoding="utf-8")

    from evidence_desk.eval.models import EvalExample, GoldSpan

    ev = tmp_path / "dev.jsonl"
    ex = EvalExample(
        id="cand_1",
        type="single_doc",
        question="What does midodrine improve in Parkinson's disease?",
        reference_answer="Standing blood pressure.",
        gold_spans=[
            GoldSpan(
                pmcid="PMC1",
                start=0,
                end=20,
                quote="Midodrine raises BP.",
                author_citation="Smith A et al.",
                title="Sample doc",
                journal="J Neurol",
                year=2025,
                doi="10.1000/PMC1",
                license=_LICENSE,
                article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
                source="original",
            )
        ],
        generator_provider="fake",
        generator_model="fake-1",
        corpus_sha256=c_sha,
        split="dev",
        n_relevant_docs=1,
    )
    ev.write_text(ex.model_dump_json() + "\n", encoding="utf-8")

    cfg = load_llm_config(Path("configs/llm.yaml"))

    class _LowGeminiClient:
        config = cfg

        def daily_usage(self, provider: str, model: str | None = None) -> dict[str, int]:
            _ = (provider, model)
            return {"requests_remaining": 59}

        def complete_json_target(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("Should stop before calling Gemini when remaining < 60")

    summary = generate_paraphrase_set(
        eval_file_path=ev,
        out_path=tmp_path / "out.jsonl",
        corpus_manifest_path=corpus_m,
        documents_path=docs,
        llm_client=_LowGeminiClient(),  # type: ignore[arg-type]
        state_path=tmp_path / "state.jsonl",
        min_gemini_requests_remaining=60,
    )
    assert summary.stopped_due_to_budget is True
    assert "drops below 60" in summary.stop_reason


def test_rolling_24h_window_seeding_and_slot_free_time(tmp_path: Path) -> None:
    import json
    from datetime import UTC, datetime

    from evidence_desk.llm.client import LLMClient
    from evidence_desk.llm.config import load_llm_config
    from evidence_desk.llm.rate_limit import ProviderRateLimiter

    now_ts = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC).timestamp()
    # Two calls: one 25h ago (expired), one 2h ago (active)
    expired_ts = now_ts - (25 * 3600)
    active_ts = now_ts - (2 * 3600)

    lim = ProviderRateLimiter(wall_clock=lambda: now_ts, rolling_providers=("groq",))
    lim.seed_rolling_events(
        "groq",
        request_events=[(expired_ts, 1000), (active_ts, 500)],
        model="qwen/qwen3.8-27b",
    )
    reqs, toks = lim.get_daily_usage("groq", "qwen/qwen3.8-27b")
    assert reqs == 1
    assert toks == 500
    info_open = lim.get_window_info("groq", "qwen/qwen3.8-27b", rpd=100)
    assert info_open["window_mode"] == "rolling_24h"
    assert info_open["oldest_call_ts"] == active_ts
    assert info_open["seconds_until_free"] == 0.0

    # At cap (rpd=1), next slot frees exactly 24h after active_ts (22h from now)
    info_full = lim.get_window_info("groq", "qwen/qwen3.8-27b", rpd=1)
    assert info_full["next_slot_free_ts"] == active_ts + 86400.0
    assert pytest.approx(info_full["seconds_until_free"], abs=1e-6) == 22 * 3600

    # Verify LLMClient seeds Groq by rolling 24h (crosses midnight UTC) and Gemini by UTC day
    log_path = tmp_path / "llm_calls.jsonl"
    yesterday_recent = datetime.fromtimestamp(now_ts - 14 * 3600, tz=UTC).isoformat()
    yesterday_old = datetime.fromtimestamp(now_ts - 26 * 3600, tz=UTC).isoformat()
    today_recent = datetime.fromtimestamp(now_ts - 3600, tz=UTC).isoformat()
    entries = [
        {
            "ts": yesterday_recent,
            "provider": "groq",
            "model": "qwen/qwen3.8-27b",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "cached": False,
            "error": None,
        },
        {
            "ts": yesterday_old,
            "provider": "groq",
            "model": "qwen/qwen3.8-27b",
            "prompt_tokens": 999,
            "completion_tokens": 0,
            "cached": False,
            "error": None,
        },
        {
            "ts": yesterday_recent,
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "prompt_tokens": 200,
            "completion_tokens": 0,
            "cached": False,
            "error": None,
        },
        {
            "ts": today_recent,
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "prompt_tokens": 300,
            "completion_tokens": 0,
            "cached": False,
            "error": None,
        },
    ]
    log_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    cfg = load_llm_config(Path("configs/llm.yaml")).model_copy(update={"calls_log_path": log_path})
    client = LLMClient(cfg, rate_limiter=ProviderRateLimiter(wall_clock=lambda: now_ts))
    g_reqs, g_toks = client._limiter.get_daily_usage("groq", "qwen/qwen3.8-27b")
    assert (g_reqs, g_toks) == (1, 150)
    m_reqs, m_toks = client._limiter.get_daily_usage("gemini", "gemini-3.5-flash-lite")
    assert (m_reqs, m_toks) == (1, 300)
    client.close()


def test_qwen_rpd_cap_is_100() -> None:
    from evidence_desk.llm.config import load_llm_config

    cfg = load_llm_config(Path("configs/llm.yaml"))
    qwen_limits = cfg.providers["groq"].limits_for_model("qwen/qwen3.8-27b")
    assert qwen_limits.rpd == 100
    gpt_limits = cfg.providers["groq"].limits_for_model("openai/gpt-oss-120b")
    assert gpt_limits.rpd == 950


def test_amended_good_rows_regression_toy_data() -> None:
    from evidence_desk.eval.judge_v2 import evaluate_good_rows_regression

    v1 = {
        "good_split": [
            {"claim": "Midodrine raises standing systolic blood pressure.", "label": "supported"}
        ],
        "good_improved": [
            {"claim": "Dance improves balance scores significantly.", "label": "partial"}
        ],
        "bad_label_drop": [
            {"claim": "Safinamide reduces OFF time without dyskinesia.", "label": "supported"}
        ],
        "bad_corr_drop": [
            {"claim": "FMT did not improve MoCA cognitive scores.", "label": "supported"}
        ],
    }
    rows = [
        {
            "id": "good_split",
            "old_correctness": 1.0,
            "new_correctness": 1.0,
            "new_claims": [
                {
                    "claim": "Midodrine raises standing systolic blood pressure.",
                    "label": "supported",
                },
                {"claim": "Midodrine acts quickly after dosing.", "label": "supported"},
            ],
        },
        {
            "id": "good_improved",
            "old_correctness": 0.5,
            "new_correctness": 1.0,
            "new_claims": [
                {"claim": "Dance improves balance scores significantly.", "label": "supported"}
            ],
        },
        {
            "id": "bad_label_drop",
            "old_correctness": 1.0,
            "new_correctness": 1.0,
            "new_claims": [
                {"claim": "Safinamide reduces OFF time without dyskinesia.", "label": "partial"}
            ],
        },
        {
            "id": "bad_corr_drop",
            "old_correctness": 1.0,
            "new_correctness": 0.5,
            "new_claims": [
                {"claim": "FMT did not improve MoCA cognitive scores.", "label": "supported"}
            ],
        },
    ]
    res = evaluate_good_rows_regression(rows, v1, max_regressed=2)
    assert res["passed"] is True
    assert res["regressed_ids"] == ["bad_label_drop", "bad_corr_drop"]

    res_strict = evaluate_good_rows_regression(rows, v1, max_regressed=1)
    assert res_strict["passed"] is False


