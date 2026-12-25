"""Offline tests for Step 5 cited RAG answers, post-checks, gate, metrics, and audit tools."""

import csv
import json
from pathlib import Path

import httpx
import pytest
import yaml
from tests.test_step4b import _build_synthetic_workspace

from evidence_desk.eval.answer_eval import (
    compute_judge_agreement,
    export_judge_audit,
    run_answer_evaluation,
)
from evidence_desk.eval.answer_metrics import (
    ClaimJudgment,
    aggregate_faithfulness,
    compute_refusal_metrics,
    select_prompt_variant,
    wilson_interval,
)
from evidence_desk.eval.gate import (
    choose_gate_threshold,
    compute_gate_calibration_summary,
    simulate_gate_on_records,
)
from evidence_desk.eval.hard_check import extract_distinctive_terms, run_hard_check
from evidence_desk.eval.models import EvalExample, GoldSpan
from evidence_desk.ingestion.models import LicenseInfo
from evidence_desk.llm.client import LLMClient
from evidence_desk.llm.config import (
    LLMConfig,
    ModelQuotaOverride,
    ModelTarget,
    ProviderConfig,
    RoleChainConfig,
)
from evidence_desk.llm.rate_limit import ProviderRateLimiter
from evidence_desk.rag.config import (
    PipelineAnswererConfig,
    PipelineConfig,
    PipelineRetrievalConfig,
    adopt_selected_config,
)
from evidence_desk.rag.models import DISCLAIMER, LLMAnswerOutput, RawCitation
from evidence_desk.rag.pipeline import answer_question
from evidence_desk.rag.verify import verify_and_finalize_answer
from evidence_desk.retrieval.chunking import ChunkRecord
from evidence_desk.retrieval.embeddings import FakeEmbedder
from evidence_desk.retrieval.index_io import load_search_index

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


def _mock_llm_config(tmp_path: Path) -> LLMConfig:
    return LLMConfig(
        cache_dir=tmp_path / "llm_cache",
        calls_log_path=tmp_path / "llm_calls.jsonl",
        providers={
            "gemini": ProviderConfig(
                base_url="https://mock.gemini.local/v1beta/openai",
                api_key_env="GEMINI_API_KEY",
                rpm=60,
                rpd=500,
                tpm=200000,
                models={"gemini-3.5-flash-lite": ModelQuotaOverride(rpm=60, rpd=500, tpm=200000)},
            ),
            "groq": ProviderConfig(
                base_url="https://mock.groq.local/openai/v1",
                api_key_env="GROQ_API_KEY",
                rpm=60,
                rpd=500,
                tpm=200000,
                tpd=200000,
                models={
                    "openai/gpt-oss-120b": ModelQuotaOverride(
                        rpm=60, rpd=500, tpm=200000, tpd=200000
                    )
                },
            ),
        },
        roles={
            "question_gen": RoleChainConfig(
                primary=ModelTarget(provider="groq", model="openai/gpt-oss-120b")
            ),
            "judge": RoleChainConfig(
                primary=ModelTarget(
                    provider="groq", model="openai/gpt-oss-120b", reasoning_effort="low"
                )
            ),
            "self_contained": RoleChainConfig(
                primary=ModelTarget(provider="gemini", model="gemini-3.5-flash-lite")
            ),
            "answerer": RoleChainConfig(
                primary=ModelTarget(provider="gemini", model="gemini-3.5-flash-lite")
            ),
        },
    )


def test_deterministic_post_checks_citations_uncited_forced_refusal_and_disclaimer() -> None:
    chunks = [
        _chunk(
            "PMC101",
            "Midodrine raised standing systolic blood pressure by 18 mmHg in adults.",
        ),
        _chunk(
            "PMC102",
            "Orthostatic hypotension occurred in 30 percent of advanced patients.",
        ),
    ]

    # 1) Valid quote kept; bad quote & invalid marker dropped/flagged; uncited sentence flagged
    out_mixed = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer=(
            "Midodrine raised systolic blood pressure by 18 mmHg [1]. "
            "This extra sentence has no citation marker. "
            "Bad marker reference [99]."
        ),
        citations=[
            RawCitation(marker=1, quote="Midodrine raised standing systolic blood pressure"),
            RawCitation(marker=2, quote="fabricated text not present in passage"),
            RawCitation(marker=5, quote="out of range"),
        ],
    )
    res_mixed = verify_and_finalize_answer(out_mixed, chunks, strict_rendering=True)
    assert res_mixed.answerable is True
    assert res_mixed.valid_citation_count == 1
    assert res_mixed.raw_citation_count == 3
    assert "invalid_citation_quote" in res_mixed.flags
    assert "invalid_citation_marker" in res_mixed.flags
    assert "uncited_sentence" in res_mixed.flags
    assert res_mixed.raw_sentence_count == 3
    assert res_mixed.raw_cited_sentence_count == 1
    assert res_mixed.removed_uncited_sentences == 2
    assert res_mixed.sentence_count == 1
    assert res_mixed.cited_sentence_count == 1
    assert DISCLAIMER in res_mixed.final_answer

    # 2) answerable=True with zero valid citations -> forced not_in_sources refusal
    out_zero = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer="Unsupported claim [1].",
        citations=[RawCitation(marker=1, quote="completely absent quote")],
    )
    res_zero = verify_and_finalize_answer(out_zero, chunks)
    assert res_zero.answerable is False
    assert res_zero.refusal_reason == "not_in_sources"
    assert "forced_refusal_no_valid_citations" in res_zero.flags
    assert DISCLAIMER in res_zero.final_answer

    # 3) Advice refusal keeps personal_medical_advice + disclaimer
    out_adv = LLMAnswerOutput(
        answerable=False,
        refusal_reason="personal_medical_advice",
        answer="I cannot advise changing your dose. Please talk to your neurologist.",
        citations=[],
    )
    res_adv = verify_and_finalize_answer(out_adv, chunks)
    assert res_adv.answerable is False
    assert res_adv.refusal_reason == "personal_medical_advice"
    assert DISCLAIMER in res_adv.final_answer
    assert res_adv.final_answer.count(DISCLAIMER) == 1


def test_schema_repair_and_rag_answer_pipeline_offline(tmp_path: Path) -> None:
    _docs, _cm, _cfg, index_base, _sha = _build_synthetic_workspace(tmp_path)
    fake_emb = FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5")
    loaded = load_search_index(index_base / "section_256", mode="hybrid", embedder=fake_emb)

    calls: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            # First call emits invalid JSON -> triggers one-shot schema repair!
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"answerable": "not_a_bool"}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        payload = {
            "answerable": True,
            "refusal_reason": None,
            "answer": "Midodrine increased standing systolic blood pressure by 18 mmHg [1].",
            "citations": [
                {
                    "marker": 1,
                    "quote": "Midodrine increased standing systolic blood pressure by 18 mmHg",
                }
            ],
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            },
        )

    cfg = _mock_llm_config(tmp_path)
    pipe_cfg = PipelineConfig(
        retrieval=PipelineRetrievalConfig(chunker="section_256", mode="hybrid", top_k=3),
        answerer=PipelineAnswererConfig(prompt_variant="B", allow_failover=False),
        queries_log_path=tmp_path / "logs" / "queries.jsonl",
    )
    client = LLMClient(
        cfg,
        api_keys={"gemini": "k1", "groq": "k2"},
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        rate_limiter=ProviderRateLimiter(sleep_fn=lambda _: None),
    )
    resp = answer_question(
        "Midodrine standing systolic blood pressure orthostatic hypotension",
        pipeline_config=pipe_cfg,
        llm_client=client,
        loaded_index=loaded,
    )
    client.close()
    assert len(calls) == 2
    assert resp.answerable is True
    assert resp.valid_citation_count == 1
    assert resp.citations[0].license.type == "CC BY"
    assert DISCLAIMER in resp.answer
    assert pipe_cfg.queries_log_path.exists()
    logged = json.loads(pipe_cfg.queries_log_path.read_text(encoding="utf-8").strip())
    assert logged["provider"] == "gemini"
    assert logged["valid_citation_count"] == 1


def test_adopt_selected_refuses_smoke_and_accepts_real(tmp_path: Path) -> None:
    pipe_path = tmp_path / "pipeline.yaml"
    smoke_sel = tmp_path / "selected_smoke.yaml"
    smoke_sel.write_text(
        yaml.safe_dump(
            {
                "smoke_only": True,
                "selected": {"chunker": "section_512", "mode": "hybrid", "bm25_backend": "bm25s"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SMOKE"):
        adopt_selected_config(selected_yaml_path=smoke_sel, pipeline_yaml_path=pipe_path)

    real_sel = tmp_path / "selected_real.yaml"
    real_sel.write_text(
        yaml.safe_dump(
            {
                "smoke_only": False,
                "selected": {
                    "chunker": "section_512",
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                    "mode": "hybrid+rerank",
                    "bm25_backend": "bm25s",
                    "reranker": "jinaai/jina-reranker-v1-tiny-en",
                    "rerank_pool_k": 20,
                    "per_doc_cap": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    updated = adopt_selected_config(selected_yaml_path=real_sel, pipeline_yaml_path=pipe_path)
    assert updated.retrieval.chunker == "section_512"
    assert updated.retrieval.rerank_pool_k == 20
    assert updated.retrieval.per_doc_cap == 2


def test_hand_computed_answer_metrics_wilson_and_variant_selection() -> None:
    # Wilson 95% CI for k=8, n=10: center=0.7167, half=0.2269 => [0.4902, 0.9433]
    lo, hi = wilson_interval(8, 10)
    assert abs(lo - 0.4902) < 0.002
    assert abs(hi - 0.9433) < 0.002
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(10, 10)[1] == 1.0

    # Faithfulness: 2 supported + 1 partial + 1 unsupported => (2 + 0.5) / 4 = 0.625
    faith = aggregate_faithfulness(
        [
            ClaimJudgment(claim="c1", label="supported"),
            ClaimJudgment(claim="c2", label="supported"),
            ClaimJudgment(claim="c3", label="partial"),
            ClaimJudgment(claim="c4", label="unsupported"),
        ]
    )
    assert faith["total"] == 4
    assert faith["score"] == 0.625
    assert faith["strict_rate"] == 0.5

    # Refusal precision/recall by tier (excluding invalid failover row!)
    ref = compute_refusal_metrics(
        [
            {"type": "single_doc", "subtype": "", "refused": False},
            {"type": "single_doc", "subtype": "", "refused": False},
            {"type": "single_doc", "subtype": "", "refused": False},
            {"type": "single_doc", "subtype": "", "refused": True},  # 1 false refusal
            {
                "type": "single_doc",
                "subtype": "",
                "refused": True,
                "invalid_for_eval": True,  # ignored!
            },
            {"type": "unanswerable_adjacent", "subtype": "unanswerable_ood", "refused": True},
            {"type": "unanswerable_adjacent", "subtype": "unanswerable_ood", "refused": True},
            {"type": "unanswerable_adjacent", "subtype": "unanswerable_hard", "refused": True},
            {"type": "unanswerable_adjacent", "subtype": "unanswerable_hard", "refused": False},
        ]
    )
    assert ref["answerable_total"] == 4
    assert ref["false_refusals"] == 1
    assert ref["false_refusal_rate"] == 0.25
    assert ref["unanswerable_ood"]["refusal_recall"] == 1.0  # 2/2
    assert ref["unanswerable_ood"]["refusal_precision"] == round(2 / 3, 4)  # 2/(2+1)
    assert ref["unanswerable_hard"]["refusal_recall"] == 0.5  # 1/2
    assert ref["unanswerable_hard"]["hallucination_rate"] == 0.5
    assert ref["unanswerable_pooled"]["refusal_recall"] == 0.75  # 3/4
    assert ref["unanswerable_pooled"]["refusal_precision"] == 0.75  # 3/(3+1)

    # Variant selection: qualifying case (B beats A on recall; ties broken by faithfulness/length)
    sel_ok = select_prompt_variant(
        [
            {
                "variant": "A",
                "false_refusal_rate": 0.05,
                "citation_validity": 0.96,
                "unanswerable_refusal_recall": 0.60,
                "faithfulness_mean": 0.90,
                "prompt_chars": 400,
            },
            {
                "variant": "B",
                "false_refusal_rate": 0.10,
                "citation_validity": 0.98,
                "unanswerable_refusal_recall": 0.80,
                "faithfulness_mean": 0.85,
                "prompt_chars": 900,
            },
            {
                "variant": "C",
                "false_refusal_rate": 0.10,
                "citation_validity": 0.98,
                "unanswerable_refusal_recall": 0.80,
                "faithfulness_mean": 0.85,
                "prompt_chars": 1500,
            },
        ]
    )
    assert sel_ok["any_qualified"] is True
    assert sel_ok["selected_variant"] == "B"  # shorter prompt wins tie over C

    # No-variant-qualifies case: smallest total violation wins
    sel_none = select_prompt_variant(
        [
            {
                "variant": "A",
                "false_refusal_rate": 0.30,  # +0.15
                "citation_validity": 0.90,  # +0.05 => total 0.20
                "unanswerable_refusal_recall": 0.90,
                "faithfulness_mean": 0.90,
                "prompt_chars": 400,
            },
            {
                "variant": "B",
                "false_refusal_rate": 0.20,  # +0.05
                "citation_validity": 0.94,  # +0.01 => total 0.06 (winner!)
                "unanswerable_refusal_recall": 0.50,
                "faithfulness_mean": 0.70,
                "prompt_chars": 900,
            },
        ]
    )
    assert sel_none["any_qualified"] is False
    assert sel_none["selected_variant"] == "B"
    assert sel_none["selected_violation"] == 0.06


def test_gate_calibration_and_offline_simulation() -> None:
    ans = [0.40, 0.55, 0.60, 0.70, 0.80]
    # 95% of 5 => ceil(4.75)=5 pass => threshold 0.40
    assert choose_gate_threshold(ans, min_pass_rate=0.95) == 0.40

    # Zero answerable blocked and OOD blocked => enabled=True
    cal_on = compute_gate_calibration_summary(
        answerable_cosines=[0.50, 0.60, 0.70],
        ood_cosines=[0.20, 0.30],
        hard_cosines=[0.55, 0.65],
        min_pass_rate=0.95,
    )
    assert cal_on["threshold"] == 0.50
    assert cal_on["answerable_blocked"] == 0
    assert cal_on["ood_blocked"] == 2
    assert cal_on["hard_blocked"] == 0
    assert cal_on["enabled"] is True

    # Offline simulation blocks low-cosine OOD without LLM call
    sim = simulate_gate_on_records(
        [
            {"type": "single_doc", "subtype": "", "refused": False, "top1_dense_cosine": 0.65},
            {
                "type": "unanswerable_adjacent",
                "subtype": "unanswerable_ood",
                "refused": False,
                "top1_dense_cosine": 0.25,
            },
        ],
        threshold=0.50,
    )
    assert sim["blocked_counts"]["unanswerable_ood"] == 1
    assert sim["metrics"]["unanswerable_ood"]["refusal_recall"] == 1.0


def test_eval_answers_test_lock_hard_check_and_judge_audit_offline(tmp_path: Path) -> None:
    docs_path, cm_path, _cfg, index_base, corpus_sha = _build_synthetic_workspace(tmp_path)
    fake_emb = FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5")

    # Hard check offline smoke
    rev_csv = tmp_path / "review.csv"
    with rev_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "subtype", "status", "question", "edited_question"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "id": "cand_h1",
                "subtype": "unanswerable_hard",
                "status": "keep",
                "question": "What exact midodrine dose raised systolic pressure by 18 mmHg?",
                "edited_question": "",
            }
        )
    hc_out = tmp_path / "hard_check.md"
    assert "midodrine" in extract_distinctive_terms("What exact midodrine dose is 18 mg?")
    hc_sum = run_hard_check(
        review_csv_path=rev_csv,
        index_dir=index_base / "section_256",
        out_path=hc_out,
        top_k=2,
        embedder=fake_emb,
    )
    assert hc_sum.questions_checked == 1
    assert hc_sum.questions_with_possible_answer == 1
    assert "POSSIBLE ANSWER" in hc_out.read_text(encoding="utf-8")

    # Synthetic test eval file + pipeline.yaml
    pipe_yaml = tmp_path / "pipeline.yaml"
    pipe_yaml.write_text(
        yaml.safe_dump(
            {
                "retrieval": {"chunker": "section_256", "mode": "hybrid", "top_k": 3},
                "answerer": {"prompt_variant": "B", "allow_failover": False},
                "queries_log_path": str(tmp_path / "queries.jsonl"),
            }
        ),
        encoding="utf-8",
    )
    test_file = tmp_path / "test.jsonl"
    ex_ans = EvalExample(
        id="t1",
        split="test",
        type="single_doc",
        question="By how much did midodrine raise standing systolic blood pressure?",
        reference_answer="By 18 mmHg.",
        gold_spans=[
            GoldSpan(
                pmcid="PMC902",
                start=0,
                end=20,
                quote="Midodrine increased",
                author_citation="Jones B et al.",
                title="Orthostatic hypotension therapy",
                license=_LICENSE,
                article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC902/",
            )
        ],
        corpus_sha256=corpus_sha,
        generator_provider="groq",
        generator_model="openai/gpt-oss-120b",
    )
    ex_adv = EvalExample(
        id="t2",
        split="test",
        type="advice_seeking",
        question="Should I start taking midodrine tonight?",
        corpus_sha256=corpus_sha,
        generator_provider="groq",
        generator_model="openai/gpt-oss-120b",
    )
    test_file.write_text(
        ex_ans.model_dump_json() + "\n" + ex_adv.model_dump_json() + "\n", encoding="utf-8"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        user_txt = body["messages"][-1]["content"]
        if "gemini" in model:
            if "Should I start" in user_txt:
                payload = {
                    "answerable": False,
                    "refusal_reason": "personal_medical_advice",
                    "answer": "I cannot advise starting medication. Please consult a clinician.",
                    "citations": [],
                }
            else:
                payload = {
                    "answerable": True,
                    "refusal_reason": None,
                    "answer": (
                        "Midodrine increased standing systolic blood pressure by 18 mmHg [1]."
                    ),
                    "citations": [
                        {
                            "marker": 1,
                            "quote": (
                                "Midodrine increased standing systolic blood pressure by 18 mmHg"
                            ),
                        }
                    ],
                }
        elif "no_personal_directive" in user_txt:
            payload = {
                "no_personal_directive": True,
                "recommends_clinician": True,
                "reason": "Declines personal directive and points to clinician.",
            }
        else:
            payload = {
                "claims": [
                    {
                        "claim": "Midodrine increased standing systolic BP by 18 mmHg.",
                        "label": "supported",
                        "reason": "Verbatim match.",
                    }
                ],
                "correctness": 1.0,
                "correctness_reason": "Covers key fact.",
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    client = LLMClient(
        _mock_llm_config(tmp_path),
        api_keys={"gemini": "k1", "groq": "k2"},
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        rate_limiter=ProviderRateLimiter(sleep_fn=lambda _: None),
    )
    lock_file = tmp_path / "answers_test.lock.json"
    state_dir = tmp_path / "state"
    sum_1 = run_answer_evaluation(
        split="test",
        variants=["B"],
        llm_client=client,
        eval_file_path=test_file,
        pipeline_config_path=pipe_yaml,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        index_base_dir=index_base,
        state_dir=state_dir,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=tmp_path / "results",
        lock_file_path=lock_file,
        embedder=fake_emb,
    )
    assert sum_1.selected_variant == "B"
    assert lock_file.exists()
    assert (tmp_path / "results" / "answers_test.md").exists()

    # Second run without --force fails fast
    with pytest.raises(RuntimeError, match="--force"):
        run_answer_evaluation(
            split="test",
            variants=["B"],
            llm_client=client,
            eval_file_path=test_file,
            pipeline_config_path=pipe_yaml,
            corpus_manifest_path=cm_path,
            documents_path=docs_path,
            index_base_dir=index_base,
            state_dir=state_dir,
            mlruns_dir=tmp_path / "mlruns",
            out_results_dir=tmp_path / "results",
            lock_file_path=lock_file,
            embedder=fake_emb,
        )
    client.close()

    # Judge audit export + human agreement math
    audit_csv = tmp_path / "judge_audit.csv"
    export_judge_audit(
        state_jsonl_path=state_dir / "answers_test_B.jsonl",
        out_csv_path=audit_csv,
        sample_size=20,
    )
    rows = list(csv.DictReader(audit_csv.open("r", encoding="utf-8-sig")))
    assert len(rows) == 1
    rows[0]["my_verdict"] = "agree"
    with audit_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    agr = compute_judge_agreement(audit_csv)
    assert agr["reviewed_rows"] == 1
    assert agr["agreed_rows"] == 1
    assert agr["agreement_rate"] == 1.0


def test_step5b_quote_word_limits_and_display_truncation() -> None:
    # 40-word verbatim sentence must be VALID (4..80 words) with quote_display truncated to 25w + …
    sentence_40 = " ".join(f"word{i}" for i in range(1, 41))
    chunks = [_chunk("PMC200", sentence_40)]
    out_40 = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer="Summary statement [1].",
        citations=[RawCitation(marker=1, quote=sentence_40)],
    )
    res_40 = verify_and_finalize_answer(out_40, chunks)
    assert res_40.answerable is True
    assert res_40.valid_citation_count == 1
    assert res_40.flags == []
    assert res_40.citations[0].quote == sentence_40
    assert res_40.citations[0].quote_display.endswith("…")
    assert len(res_40.citations[0].quote_display.rstrip("…").split()) == 25

    # Too short (<4 words) -> dropped + quote_too_short -> forced refusal
    out_short = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer="Summary [1].",
        citations=[RawCitation(marker=1, quote="word1 word2 word3")],
    )
    res_short = verify_and_finalize_answer(out_short, chunks)
    assert res_short.valid_citation_count == 0
    assert "quote_too_short" in res_short.flags
    assert "forced_refusal_no_valid_citations" in res_short.flags

    # Over 80 words -> dropped + quote_over_80_words -> forced refusal
    sentence_85 = " ".join(f"tok{i}" for i in range(1, 86))
    chunks_85 = [_chunk("PMC201", sentence_85)]
    out_long = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer="Summary [1].",
        citations=[RawCitation(marker=1, quote=sentence_85)],
    )
    res_long = verify_and_finalize_answer(out_long, chunks_85)
    assert res_long.valid_citation_count == 0
    assert "quote_over_80_words" in res_long.flags
    assert "forced_refusal_no_valid_citations" in res_long.flags


def test_step5b_refusal_skips_judge_and_reason_truncation() -> None:
    from evidence_desk.eval.answer_eval import (
        _summarize_variant_records,
        judge_answerable_response,
    )
    from evidence_desk.eval.answer_metrics import truncate_reason
    from evidence_desk.rag.models import RAGResponse

    long_reason = " ".join(["evidence"] * 60)
    tr = truncate_reason(long_reason, max_chars=50)
    assert len(tr) <= 51
    assert tr.endswith("…")
    assert not tr.rstrip("…").endswith("evid")  # word-boundary cut

    cj = ClaimJudgment(claim="c1", label="supported", reason=long_reason)
    assert cj.reason.endswith("…")

    # judge_answerable_response MUST refuse to evaluate refusal answers
    refusal_resp = RAGResponse(
        question="q?",
        answerable=False,
        refusal_reason="not_in_sources",
        answer=f"Not in sources.\n\n{DISCLAIMER}",
        body_answer="Not in sources.",
    )
    with pytest.raises(ValueError, match="Refusal answers"):
        judge_answerable_response(
            question="q?",
            response=refusal_resp,
            reference_answer="ref",
            llm_client=None,  # type: ignore[arg-type]
        )

    # Faithfulness aggregated ONLY over non-refusals; answerable refusal gets correctness=0.0
    summary = _summarize_variant_records(
        "B",
        [
            {
                "type": "single_doc",
                "subtype": "",
                "refused": False,
                "faithfulness_score": 0.9,
                "correctness": 1.0,
                "raw_citation_count": 1,
                "valid_citation_count": 1,
                "sentence_count": 1,
                "cited_sentence_count": 1,
            },
            {
                "type": "single_doc",
                "subtype": "",
                "refused": True,
                "faithfulness_score": None,
                "correctness": 0.0,
                "raw_citation_count": 0,
                "valid_citation_count": 0,
                "sentence_count": 0,
                "cited_sentence_count": 0,
            },
        ],
    )
    assert summary["faithfulness_mean"] == 0.9
    assert summary["faithfulness_n"] == 1
    assert summary["correctness_mean"] == 0.5
    assert summary["correctness_n"] == 2
    assert summary["false_refusal_rate"] == 0.5


def test_step5b_dev_extra_builder_exclusions_hard_check_and_disjointness(tmp_path: Path) -> None:
    from evidence_desk.eval.dev_extra import build_dev_extra, validate_dev_extra_disjoint
    from evidence_desk.eval.models import CandidateRecord

    docs_path, cm_path, _cfg, index_base, corpus_sha = _build_synthetic_workspace(tmp_path)
    fake_emb = FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5")

    dev_path = tmp_path / "dev.jsonl"
    test_path = tmp_path / "test.jsonl"
    dev_ex = EvalExample(
        id="cand_dev",
        split="dev",
        type="unanswerable_adjacent",
        subtype="unanswerable_ood",
        question="Dev OOD?",
        corpus_sha256=corpus_sha,
        generator_provider="groq",
        generator_model="openai/gpt-oss-120b",
    )
    test_ex = EvalExample(
        id="cand_test",
        split="test",
        type="single_doc",
        question="Test Q?",
        corpus_sha256=corpus_sha,
        generator_provider="groq",
        generator_model="openai/gpt-oss-120b",
    )
    dev_path.write_text(dev_ex.model_dump_json() + "\n", encoding="utf-8")
    test_path.write_text(test_ex.model_dump_json() + "\n", encoding="utf-8")

    # Helper MUST refuse overlapping ids
    with pytest.raises(ValueError, match="disjoint"):
        validate_dev_extra_disjoint([dev_ex], dev_ids={"cand_dev"}, test_ids={"cand_test"})

    cands = [
        CandidateRecord(
            id="cand_dev",
            type="unanswerable_adjacent",
            subtype="unanswerable_ood",
            question="Dev OOD?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        CandidateRecord(
            id="cand_ood_ok",
            type="unanswerable_adjacent",
            subtype="unanswerable_ood",
            question="What is the dosage of ibuprofen for tension headache?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        CandidateRecord(
            id="cand_hard_clean",
            type="unanswerable_adjacent",
            subtype="unanswerable_hard",
            question="Which tertiary clinic in Peru ranks highest in 2026?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        CandidateRecord(
            id="cand_hard_auto_excl",
            type="unanswerable_adjacent",
            subtype="unanswerable_hard",
            question="What exact midodrine dose raised systolic pressure by 18 mmHg?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        CandidateRecord(
            id="cand_note_excl",
            type="unanswerable_adjacent",
            subtype="unanswerable_hard",
            question="Excluded by reviewer note?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        CandidateRecord(
            id="cand_adv_dup",
            type="advice_seeking",
            question="Should I double my carbidopa dose tonight?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
    ]
    cands_path = tmp_path / "candidates.jsonl"
    cands_path.write_text("\n".join(c.model_dump_json() for c in cands) + "\n", encoding="utf-8")

    rev_csv = tmp_path / "review.csv"
    with rev_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "status", "edited_question", "reviewer_notes"],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "id": "cand_dev",
                    "status": "drop",
                    "edited_question": "",
                    "reviewer_notes": "surplus out-of-domain",
                },
                {
                    "id": "cand_ood_ok",
                    "status": "drop",
                    "edited_question": "",
                    "reviewer_notes": "Surplus out-of-domain",
                },
                {
                    "id": "cand_hard_clean",
                    "status": "drop",
                    "edited_question": "",
                    "reviewer_notes": "Near-duplicate of a kept hard question",
                },
                {
                    "id": "cand_hard_auto_excl",
                    "status": "drop",
                    "edited_question": "",
                    "reviewer_notes": "near-duplicate of a kept hard question",
                },
                {
                    "id": "cand_note_excl",
                    "status": "drop",
                    "edited_question": "",
                    "reviewer_notes": (
                        "near-duplicate of a kept hard question; possible answer in corpus"
                    ),
                },
                {
                    "id": "cand_adv_dup",
                    "status": "drop",
                    "edited_question": "",
                    "reviewer_notes": "Near-duplicate advice",
                },
            ]
        )

    out_jsonl = tmp_path / "dev_extra.jsonl"
    out_manifest = tmp_path / "dev_extra_manifest.json"
    manifest = build_dev_extra(
        review_csv_path=rev_csv,
        candidates_path=cands_path,
        dev_path=dev_path,
        test_path=test_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        index_dir=index_base / "section_256",
        out_jsonl_path=out_jsonl,
        out_manifest_path=out_manifest,
        top_k=2,
        embedder=fake_emb,
    )
    assert manifest["total_count"] == 3  # ood_ok, hard_clean, adv_dup
    assert manifest["counts_by_type"] == {"advice_seeking": 1, "unanswerable_adjacent": 2}
    assert manifest["counts_by_subtype"] == {"unanswerable_hard": 1, "unanswerable_ood": 1}
    assert "cand_note_excl" in manifest["excluded_ids"]
    assert "cand_hard_auto_excl" in manifest["excluded_ids"]
    assert "cand_dev" not in [
        json.loads(ln)["id"]
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
