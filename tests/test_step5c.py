"""Offline tests for Step 5c: paraphrase v2, PARAPHRASED_ONLY, strict rendering, D rule, gate."""

import json
from pathlib import Path

import httpx
import pytest
import yaml
from tests.test_step4b import _build_synthetic_workspace, _make_eval_rows

from evidence_desk.eval.answer_metrics import evaluate_variant_d_adoption
from evidence_desk.eval.gate import (
    choose_gate_threshold,
    compute_early_exit_gate,
    compute_gate_midpoint_sweep,
)
from evidence_desk.eval.paraphrase import (
    ParaphraseCheckV2Out,
    evaluate_paraphrase_check_v2,
    generate_paraphrase_set,
    write_paraphrase_manifest_v2,
    write_paraphrase_review_md,
)
from evidence_desk.eval.stages import run_final_test_pipeline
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
from evidence_desk.rag.models import DISCLAIMER, LLMAnswerOutput, RawCitation
from evidence_desk.rag.prompts import PROMPT_SYSTEMS
from evidence_desk.rag.verify import verify_and_finalize_answer
from evidence_desk.retrieval.chunking import ChunkRecord
from evidence_desk.retrieval.embeddings import FakeEmbedder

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
        title=f"Title {pmcid}",
        author_citation="Smith A et al.",
        journal="J Neurol",
        year=2025,
        doi=f"10.1000/{pmcid}",
        license=_LICENSE,
        article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
    )


def _mock_cfg(tmp_path: Path) -> LLMConfig:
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
                    "qwen/qwen3.8-27b": ModelQuotaOverride(rpm=60, rpd=500, tpm=200000, tpd=200000)
                },
            ),
        },
        roles={
            "answerer": RoleChainConfig(
                primary=ModelTarget(provider="gemini", model="gemini-3.5-flash-lite")
            ),
            "judge": RoleChainConfig(
                primary=ModelTarget(provider="groq", model="qwen/qwen3.8-27b")
            ),
            "self_contained": RoleChainConfig(
                primary=ModelTarget(provider="gemini", model="gemini-3.5-flash-lite")
            ),
            "question_gen": RoleChainConfig(
                primary=ModelTarget(provider="groq", model="qwen/qwen3.8-27b")
            ),
        },
    )


def test_paraphrase_v2_checker_regen_and_fallback_offline(tmp_path: Path) -> None:
    # Direct unit test of rejection logic
    ok, reasons = evaluate_paraphrase_check_v2(
        ParaphraseCheckV2Out(
            key_terms_original=["Parkinson's disease", "FMT"],
            key_terms_present=["Parkinson's disease", "FMT"],
            key_terms_missing=[],
            nonstandard_substitutions=[],
            same_meaning=True,
            answerable_from_same_evidence=True,
        )
    )
    assert ok is True and reasons == []

    ok_bad, reasons_bad = evaluate_paraphrase_check_v2(
        ParaphraseCheckV2Out(
            key_terms_original=["Parkinson's disease", "GLP-1 agonist"],
            key_terms_present=[],
            key_terms_missing=["GLP-1 agonist"],
            nonstandard_substitutions=["shaking palsy"],
            same_meaning=True,
            answerable_from_same_evidence=True,
        )
    )
    assert ok_bad is False
    assert "key_terms_missing" in reasons_bad
    assert "nonstandard_substitutions" in reasons_bad

    # End-to-end with 2 answerable rows:
    # Row 1: attempt 1 rejected (nonstandard_substitutions), attempt 2 accepted!
    # Row 2: both attempts rejected (key_terms_missing) -> fallback_original!
    docs_path, cm_path, _cfg, _index_base, corpus_sha = _build_synthetic_workspace(tmp_path)
    rows = _make_eval_rows(corpus_sha, "dev")
    ans_rows = [r for r in rows if r.type in {"single_doc", "multi_doc"}][:2]
    eval_path = tmp_path / "dev.jsonl"
    eval_path.write_text("\n".join(r.model_dump_json() for r in ans_rows) + "\n", encoding="utf-8")
    out_path = tmp_path / "dev_paraphrased.jsonl"

    gem_calls = {"n": 0}
    qwen_calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if "gemini" in model:
            gem_calls["n"] += 1
            payload = {
                "paraphrased_question": f"Rewritten v2 question #{gem_calls['n']}?",
                "preserved_key_terms": ["midodrine"],
            }
        else:
            qwen_calls["n"] += 1
            if qwen_calls["n"] == 1:
                payload = {
                    "key_terms_original": ["Parkinson's disease"],
                    "key_terms_present": [],
                    "key_terms_missing": [],
                    "nonstandard_substitutions": ["shaking palsy"],
                    "same_meaning": True,
                    "answerable_from_same_evidence": True,
                }
            elif qwen_calls["n"] == 2:
                payload = {
                    "key_terms_original": ["Parkinson's disease"],
                    "key_terms_present": ["Parkinson's disease"],
                    "key_terms_missing": [],
                    "nonstandard_substitutions": [],
                    "same_meaning": True,
                    "answerable_from_same_evidence": True,
                }
            else:
                payload = {
                    "key_terms_original": ["midodrine"],
                    "key_terms_present": [],
                    "key_terms_missing": ["midodrine"],
                    "nonstandard_substitutions": [],
                    "same_meaning": True,
                    "answerable_from_same_evidence": False,
                }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    client = LLMClient(
        _mock_cfg(tmp_path),
        api_keys={"gemini": "k1", "groq": "k2"},
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        rate_limiter=ProviderRateLimiter(sleep_fn=lambda _: None),
    )
    summary = generate_paraphrase_set(
        eval_file_path=eval_path,
        out_path=out_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        llm_client=client,
        state_path=tmp_path / "p_state.jsonl",
    )
    client.close()

    assert summary.paraphrase_version == "2.1"
    assert summary.paraphrased_verified == 1
    assert summary.fallback_kept_original == 1
    assert summary.rejection_counts_by_type["nonstandard_substitutions"] == 1
    assert summary.rejection_counts_by_type["key_terms_missing"] == 2
    assert summary.rejection_counts_by_type["answerable_from_same_evidence_false"] == 2

    manifest = write_paraphrase_manifest_v2(
        summaries=[summary], out_manifest_path=tmp_path / "pm.json"
    )
    assert manifest["paraphrase_version"] == "2.1"
    rev_md = write_paraphrase_review_md(
        original_files=[eval_path],
        paraphrased_files=[out_path],
        out_md_path=tmp_path / "rev.md",
    )
    assert rev_md.exists()
    out_lines = [
        json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert out_lines[0]["question"] == "Rewritten v2 question #2?"
    assert out_lines[1]["question"] == ans_rows[1].question  # fallback_original preserved!


def test_paraphrased_only_asserts_equal_original_metrics(tmp_path: Path) -> None:
    docs_path, cm_path, _cfg, index_base, corpus_sha = _build_synthetic_workspace(tmp_path)
    fake_emb = FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5")
    rows = _make_eval_rows(corpus_sha, "dev")
    test_file = tmp_path / "test.jsonl"
    test_file.write_text("\n".join(r.model_dump_json() for r in rows) + "\n", encoding="utf-8")
    para_file = tmp_path / "test_paraphrased.jsonl"
    para_file.write_text("\n".join(r.model_dump_json() for r in rows) + "\n", encoding="utf-8")

    cfg_dict = {
        "config_id": "section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s",
        "chunker": "section_256",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "mode": "hybrid",
        "bm25_backend": "bm25s",
        "top_k": 5,
    }
    sel_yaml = tmp_path / "selected.yaml"
    sel_yaml.write_text(
        yaml.safe_dump({"baseline": cfg_dict, "selected": cfg_dict, "runner_up": cfg_dict}),
        encoding="utf-8",
    )
    lock_file = tmp_path / "final_test.lock.json"
    out_dir = tmp_path / "results"

    # Initial locked run
    run_final_test_pipeline(
        selected_yaml_path=sel_yaml,
        eval_file_path=test_file,
        paraphrased_file_path=para_file,
        lock_file_path=lock_file,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=out_dir,
        embedder_override=fake_emb,
    )

    # PARAPHRASED_ONLY succeeds when recomputed original metrics match lock
    lock_v2 = run_final_test_pipeline(
        selected_yaml_path=sel_yaml,
        eval_file_path=test_file,
        paraphrased_file_path=para_file,
        lock_file_path=lock_file,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=out_dir,
        paraphrased_only=True,
        embedder_override=fake_emb,
    )
    assert lock_v2["paraphrased_only"] is True
    assert (out_dir / "final_test_v2.md").exists()

    # Tampered original metric in lock -> AssertionError!
    tampered = json.loads(lock_file.read_text(encoding="utf-8"))
    for k in tampered["original_metrics"]:
        tampered["original_metrics"][k]["span_mrr"] = 0.0123
    lock_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(AssertionError, match="original-metric mismatch"):
        run_final_test_pipeline(
            selected_yaml_path=sel_yaml,
            eval_file_path=test_file,
            paraphrased_file_path=para_file,
            lock_file_path=lock_file,
            corpus_manifest_path=cm_path,
            documents_path=docs_path,
            index_base_dir=index_base,
            mlruns_dir=tmp_path / "mlruns",
            out_results_dir=out_dir,
            paraphrased_only=True,
            embedder_override=fake_emb,
        )


def test_strict_rendering_removes_uncited_and_forces_refusal_when_empty() -> None:
    assert "D" in PROMPT_SYSTEMS
    assert "End every sentence" in PROMPT_SYSTEMS["D"]

    chunks = [_chunk("PMC300", "Midodrine raised standing systolic blood pressure by 18 mmHg.")]
    # 1 cited sentence + 1 uncited sentence -> uncited sentence removed from displayed answer
    out_partial = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer=(
            "Midodrine raised standing systolic blood pressure by 18 mmHg [1]. "
            "This trailing summary sentence has no marker."
        ),
        citations=[
            RawCitation(marker=1, quote="Midodrine raised standing systolic blood pressure")
        ],
    )
    res_p = verify_and_finalize_answer(out_partial, chunks, strict_rendering=True)
    assert res_p.answerable is True
    assert res_p.removed_uncited_sentences == 1
    assert res_p.raw_sentence_count == 2
    assert res_p.raw_cited_sentence_count == 1
    assert res_p.raw_sentence_citation_coverage == 0.5
    assert "trailing summary" not in res_p.body_answer
    assert "trailing summary" not in res_p.final_answer
    assert res_p.strict_rendered_refusal is False
    assert DISCLAIMER in res_p.final_answer

    # Valid citation exists, but zero sentences carry [1] -> all removed -> forced refusal!
    out_all_uncited = LLMAnswerOutput(
        answerable=True,
        refusal_reason=None,
        answer="This sentence omits the bracket marker entirely.",
        citations=[
            RawCitation(marker=1, quote="Midodrine raised standing systolic blood pressure")
        ],
    )
    res_all = verify_and_finalize_answer(out_all_uncited, chunks, strict_rendering=True)
    assert res_all.answerable is False
    assert res_all.refusal_reason == "not_in_sources"
    assert res_all.strict_rendered_refusal is True
    assert res_all.removed_uncited_sentences == 1
    assert "forced_refusal_strict_rendering" in res_all.flags
    assert DISCLAIMER in res_all.final_answer


def test_variant_d_adoption_rule_all_four_conditions() -> None:
    base_a = {
        "false_refusal_rate": 0.09,
        "citation_validity": 0.967,
        "raw_sentence_citation_coverage": 0.50,
        "unanswerable_refusal_recall": 1.00,
    }
    good_d = {
        "false_refusal_rate": 0.13,  # <= 0.15 and +0.04 <= +0.05
        "citation_validity": 0.96,  # >= 0.95
        "raw_sentence_citation_coverage": 0.80,  # +0.30 >= +0.15
        "unanswerable_refusal_recall": 1.00,  # >= 1.00
    }
    assert evaluate_variant_d_adoption(base_a, good_d)["adopt"] == "D"

    # Fail (i) hard constraints (citation_validity < 0.95)
    bad_hard = {**good_d, "citation_validity": 0.94}
    r1 = evaluate_variant_d_adoption(base_a, bad_hard)
    assert r1["adopt"] == "A" and r1["conditions"]["hard_constraints"] is False

    # Fail (ii) coverage gain < +15pp
    bad_cov = {**good_d, "raw_sentence_citation_coverage": 0.64}
    r2 = evaluate_variant_d_adoption(base_a, bad_cov)
    assert r2["adopt"] == "A" and r2["conditions"]["coverage_gain_ge_15pp"] is False

    # Fail (iii) refusal recall lower than A
    bad_rec = {**good_d, "unanswerable_refusal_recall": 0.95}
    r3 = evaluate_variant_d_adoption(base_a, bad_rec)
    assert r3["adopt"] == "A" and r3["conditions"]["refusal_recall_non_inferior"] is False

    # Fail (iv) FRR increase > +5pp (even though still <= 15%!)
    bad_frr_delta = {**good_d, "false_refusal_rate": 0.15}  # +0.06 > +0.05
    r4 = evaluate_variant_d_adoption(base_a, bad_frr_delta)
    assert r4["adopt"] == "A" and r4["conditions"]["frr_increase_le_5pp"] is False


def test_gate_floor_rounding_fix_sweep_and_early_exit() -> None:
    # Reproduce exact Step 5c rounding bug: 0.8336099982261658 must NOT round UP to 0.83361!
    ans = [0.81849325, 0.8336099982261658, *[0.85 + i * 0.003 for i in range(20)]]
    thr = choose_gate_threshold(ans, min_pass_rate=0.95)
    passed = sum(1 for s in ans if s >= thr)
    assert passed == 21  # >= 95% of 22 (was 20/22 before floor fix!)
    assert thr <= 0.8336099982261658

    ood = [0.61, 0.65, 0.70, 0.74]
    hard = [0.78, 0.80, 0.815]
    sweep = compute_gate_midpoint_sweep(
        answerable_cosines=ans[:3], ood_cosines=ood, hard_cosines=hard
    )
    assert len(sweep) == len(set(ans[:3] + ood + hard)) - 1
    assert sweep[0]["answerable_blocked"] == 0

    ee = compute_early_exit_gate(answerable_cosines=ans, ood_cosines=ood, hard_cosines=hard)
    assert ee["enabled"] is False
    assert ee["answerable_blocked"] == 0
    assert ee["unanswerable_blocked"] == 7
    assert ee["qualifies_for_test_offline_sim"] is True
