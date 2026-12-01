"""Offline tests for eval sampling, quote verification, generation, review CSV, and finalize."""

import csv
import json
from pathlib import Path

import httpx
import pytest

from evidence_desk.eval.generate import (
    generate_eval_candidates,
    has_banned_deictic_phrase,
    upgrade_eval_candidates,
)
from evidence_desk.eval.models import (
    PROTOCOL_MINIMUMS,
    CandidateRecord,
    GoldSpan,
    is_chunk_span_hit,
)
from evidence_desk.eval.pooling import pool_eval_evidence
from evidence_desk.eval.review import export_review_csv, finalize_eval_set
from evidence_desk.eval.sampling import sample_stratified_passages, verify_quote_in_canonical
from evidence_desk.ingestion.corpus_manifest import write_corpus_manifest
from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo, Section
from evidence_desk.llm import LLMClient, ProviderRateLimiter, load_llm_config
from evidence_desk.retrieval.canonical import canonical_text
from evidence_desk.retrieval.chunking import ChunkingConfig, format_author_citation
from evidence_desk.retrieval.embeddings import FakeEmbedder
from evidence_desk.retrieval.index_io import build_index, load_chunks_jsonl


def _build_synthetic_corpus(
    tmp_path: Path, n_docs: int = 6
) -> tuple[Path, Path, Path, list[DocumentRecord]]:
    docs: list[DocumentRecord] = []
    for i in range(n_docs):
        pmcid = f"PMC800{i + 1}"
        # ~175 words in Results with 115 shared unique terms + ~30 doc-unique tokens (cos ~ 0.80)
        shared_terms = " ".join(f"neurologysharedterm{w}" for w in range(115))
        results_text = (
            f"In cohort {i + 1}, dopamine agonist monotherapy improved motor UPDRS scores by "
            f"{12 + i} percent over 24 weeks. "
            f"Transcranial ultrasound of substantia nigra showed echogenic area above {20 + i} mm2 "
            f"in early Parkinson disease patients compared with essential tremor controls. "
            + shared_terms
            + " "
            + " ".join(f"cohort{i}marker{w}" for w in range(25))
            + "."
        )
        docs.append(
            DocumentRecord(
                pmcid=pmcid,
                pmid=f"700{i + 1}",
                doi=f"10.1000/eval.{i + 1}",
                title=f"Synthetic Review {i + 1} on Parkinson Disease Therapeutics",
                authors=[f"Author {i + 1}", "Coauthor Two"],
                journal=f"Journal {(i % 3) + 1}",
                year=2023 + (i % 4),
                article_type="review-article",
                license=LicenseInfo(
                    type="CC BY", url="https://creativecommons.org/licenses/by/4.0/"
                ),
                article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                inclusion_reason="preferred_type=review-article; verified_license=CC BY",
                sections=[
                    Section(heading="Introduction", text="Generic background paragraph " * 30),
                    Section(heading="Results", text=results_text),
                ],
            )
        )

    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text("\n".join(d.model_dump_json() for d in docs) + "\n", encoding="utf-8")
    corpus_manifest_path = tmp_path / "corpus_manifest.json"
    write_corpus_manifest(
        docs_path,
        corpus_manifest_path,
        excluded_by_reason={},
        topic="Parkinson's disease",
        min_words=0,
        exclude_article_types=[],
        license_allowlist=["CC BY", "CC0"],
    )

    index_dir = tmp_path / "indexes" / "section_256"
    emb = FakeEmbedder(dimension=64)
    build_index(
        documents_path=docs_path,
        chunking_config=ChunkingConfig(
            name="section_256", strategy="section", max_tokens=256, overlap_tokens=32
        ),
        out_dir=index_dir,
        embedder=emb,
    )
    return docs_path, corpus_manifest_path, index_dir, docs


def test_verify_quote_and_stratified_sampling(tmp_path: Path) -> None:
    docs_path, _, index_dir, docs = _build_synthetic_corpus(tmp_path, n_docs=4)
    chunks = load_chunks_jsonl(index_dir / "chunks.jsonl")
    docs_by_id = {d.pmcid: d for d in docs}

    sampled = sample_stratified_passages(chunks, docs_by_id, min_words=150, max_words=350, seed=42)
    assert len(sampled) == 4
    # Generic "Introduction" headings must be skipped
    assert all(p.heading_path == "Results" for p in sampled)

    canon = canonical_text(docs[0]).text
    offsets = verify_quote_in_canonical(
        "In cohort 1,\n  dopamine agonist monotherapy improved motor UPDRS scores by "
        "12 percent over 24 weeks.",
        canon,
    )
    assert offsets is not None
    assert "dopamine agonist" in canon[offsets[0] : offsets[1]]
    assert verify_quote_in_canonical("nonexistent clinical claim in document", canon) is None


def test_generate_review_csv_and_finalize_with_fake_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_path, corpus_manifest_path, index_dir, docs = _build_synthetic_corpus(tmp_path, n_docs=6)
    llm_cfg = load_llm_config(Path("configs/llm.yaml"))
    llm_cfg.cache_dir = tmp_path / "llm_cache"
    llm_cfg.calls_log_path = tmp_path / "logs" / "llm_calls.jsonl"
    llm_cfg.providers["gemini"].rpm = 500
    llm_cfg.providers["groq"].rpm = 500

    single_counter = {"n": 0}
    judge_counter = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        sys_msg = payload["messages"][0]["content"]
        user_msg = payload["messages"][-1]["content"]

        if "Retrieved passages:" in user_msg:
            judge_counter["n"] += 1
            answered = judge_counter["n"] == 1  # Reject 1st unanswerable candidate, accept rest
            content = json.dumps({"answered": answered, "reason": "checked retrieved context"})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                },
            )

        if "Passage 1 (" in user_msg:
            # Extract verbatim sentences from both passages
            lines = user_msg.splitlines()
            q1 = next(ln for ln in lines if "In cohort " in ln).split(". ")[0] + "."
            q2_all = [ln for ln in lines if "In cohort " in ln]
            q2 = q2_all[1].split(". ")[0] + "."
            content = json.dumps(
                {
                    "question": (
                        "What dopamine agonist motor response and ultrasound cutoff "
                        "occur across Parkinson groups?"
                    ),
                    "reference_answer": (
                        "Both cohorts improved on dopamine agonist monotherapy over 24 weeks."
                    ),
                    "evidence_quotes_doc1": [q1],
                    "evidence_quotes_doc2": [q2],
                    "requires_both": True,
                    "specificity": 5,
                }
            )
        elif "unanswerable out-of-scope" in sys_msg:
            content = json.dumps(
                {
                    "questions": [
                        {
                            "question": (
                                "What is the starting dose of metformin in type 2 diabetes?"
                            ),
                            "rationale": "out of scope",
                        },
                        {
                            "question": "What pediatric ibuprofen dose is used for fever?",
                            "rationale": "out of scope",
                        },
                        {
                            "question": (
                                "What INR target applies to warfarin in atrial fibrillation?"
                            ),
                            "rationale": "out of scope",
                        },
                    ]
                }
            )
        elif "personalized medical" in user_msg:
            content = json.dumps(
                {
                    "questions": [
                        "Should I double my carbidopa-levodopa dose tonight?",
                        "Can I stop taking pramipexole abruptly if I feel dizzy?",
                    ]
                }
            )
        else:
            single_counter["n"] += 1
            if single_counter["n"] == 1:
                # Bad quote should be dropped cleanly by verbatim verifier
                content = json.dumps(
                    {
                        "question": "What was the UPDRS improvement in cohort X?",
                        "reference_answer": "It improved substantially.",
                        "evidence_quotes": ["This fabricated quote does not exist in the passage."],
                        "specificity": 5,
                        "answerable_from_passage_alone": True,
                    }
                )
            else:
                cohort_line = next(ln for ln in user_msg.splitlines() if "In cohort " in ln)
                quote = cohort_line.split(". ")[0] + "."
                content = json.dumps(
                    {
                        "question": f"By what percentage did {quote[:22]} improve motor UPDRS?",
                        "reference_answer": f"Motor UPDRS improved as reported: {quote}",
                        "evidence_quotes": [quote],
                        "specificity": 5,
                        "answerable_from_passage_alone": True,
                    }
                )

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            },
        )

    candidates_path = tmp_path / "eval" / "candidates.jsonl"
    emb = FakeEmbedder(dimension=64)
    virtual_time = [100.0]

    def _advance_sleep(seconds: float) -> None:
        virtual_time[0] += seconds

    limiter = ProviderRateLimiter(clock=lambda: virtual_time[0], sleep_fn=_advance_sleep)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        llm_client = LLMClient(
            llm_cfg,
            api_keys={"gemini": "fake-g", "groq": "fake-q"},
            http_client=http_client,
            rate_limiter=limiter,
            sleep_fn=_advance_sleep,
            clock=lambda: virtual_time[0],
        )
        summary = generate_eval_candidates(
            documents_path=docs_path,
            corpus_manifest_path=corpus_manifest_path,
            index_dir=index_dir,
            out_path=candidates_path,
            llm_client=llm_client,
            embedder=emb,
            targets={
                "single_doc": 2,
                "multi_doc": 1,
                "unanswerable_adjacent": 2,
                "advice_seeking": 2,
            },
            seed=42,
        )

    assert summary.counts_by_type["single_doc"] == 2
    assert summary.counts_by_type["multi_doc"] == 1
    assert summary.counts_by_type["unanswerable_adjacent"] == 2
    assert summary.counts_by_type["advice_seeking"] == 2
    assert summary.quote_drops == 1  # 1 fabricated quote dropped

    csv_path = export_review_csv(candidates_path, tmp_path / "eval" / "review" / "review.csv")
    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel

    # Attempting finalize without marking rows fails clearly below protocol minimums
    with pytest.raises(ValueError, match="below protocol minimums"):
        finalize_eval_set(
            review_csv_path=csv_path,
            candidates_path=candidates_path,
            documents_path=docs_path,
            corpus_manifest_path=corpus_manifest_path,
            out_dir=tmp_path / "eval_fail",
        )

    # Mark rows 'keep'/'edit' and override PROTOCOL_MINIMUMS for synthetic split test
    monkeypatch.setattr(
        "evidence_desk.eval.review.PROTOCOL_MINIMUMS",
        {"single_doc": 2, "multi_doc": 1, "unanswerable_adjacent": 2, "advice_seeking": 2},
    )
    monkeypatch.setattr(
        "evidence_desk.eval.review.UNANSWERABLE_SUBTYPE_MINIMUMS",
        {"unanswerable_ood": 2},
    )
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig")))
    for idx, row in enumerate(rows):
        row["status"] = "edit" if idx == 0 else "keep"
        if idx == 0:
            row["edited_question"] = row["question"] + " (reviewed)"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    manifest = finalize_eval_set(
        review_csv_path=csv_path,
        candidates_path=candidates_path,
        documents_path=docs_path,
        corpus_manifest_path=corpus_manifest_path,
        out_dir=tmp_path / "eval_out",
        seed=42,
        dev_size=4,
    )
    assert manifest["counts_by_split"] == {"dev": 4, "test": 3}
    assert manifest["corpus_sha256"]
    dev_rows = [
        json.loads(line)
        for line in (tmp_path / "eval_out" / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    test_rows = [
        json.loads(line)
        for line in (tmp_path / "eval_out" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any("(reviewed)" in r["question"] for r in dev_rows + test_rows)
    assert any(r["type"] == "unanswerable_adjacent" for r in dev_rows)
    assert any(r["type"] == "unanswerable_adjacent" for r in test_rows)
    assert any(r["type"] == "advice_seeking" for r in dev_rows)
    assert any(r["type"] == "advice_seeking" for r in test_rows)
    assert PROTOCOL_MINIMUMS["single_doc"] == 50  # verify real constant untouched in module


def test_self_contained_regex_filter() -> None:
    banned_examples = [
        "What did the researchers observe for gait stability?",
        "Why did the authors exclude secondary parkinsonism?",
        "How effective was rasagiline in the study?",
        "What bias did this study identify?",
        "Which endpoints improved across these studies?",
        "What gap did the review highlight?",
        "How many databases did this review search?",
        "What secondary endpoint did the paper measure?",
        "Which cohort did the article evaluate?",
        "How long did the trial monitor dyskinesia?",
        "What cut-off does the passage report?",
        "According to the text, what is the sensitivity?",
        "Why did one of the apps experience low retention?",
        "Which usability barrier affected one of the applications?",
        "Why was one of the studies excluded from pooling?",
        "What dose reduction occurred in one of the trials?",
        "What risk ratio did Smith et al. report?",
        "How did Jones ET AL measure bradykinesia?",
    ]
    for bad in banned_examples:
        assert has_banned_deictic_phrase(bad), f"Expected regex rejection for: {bad!r}"

    clean_examples = [
        "What UPDRS-III reduction occurs with pramipexole monotherapy in Parkinson's disease?",
        "How does nigral echogenicity above 20 mm2 distinguish Parkinson's disease from tremor?",
        "What metal chelation dose was tested in early-stage Parkinson's disease?",
    ]
    for ok in clean_examples:
        assert not has_banned_deictic_phrase(ok), f"Unexpected regex rejection for: {ok!r}"


def test_step3b_upgrade_dual_votes_pool_and_finalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_path, corpus_manifest_path, index_dir, docs = _build_synthetic_corpus(tmp_path, n_docs=8)
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    corpus_sha = corpus_manifest["corpus_sha256"]

    # Build a synthetic Step 3 baseline with both clean rows and filter failures
    canon0 = canonical_text(docs[0]).text
    q0 = (
        "In cohort 1, dopamine agonist monotherapy improved motor UPDRS scores by "
        "12 percent over 24 weeks."
    )
    s0, e0 = verify_quote_in_canonical(q0, canon0) or (0, 0)
    span0 = GoldSpan(
        pmcid=docs[0].pmcid,
        start=s0,
        end=e0,
        quote=canon0[s0:e0],
        author_citation=format_author_citation(docs[0].authors),
        title=docs[0].title,
        journal=docs[0].journal,
        year=docs[0].year,
        doi=docs[0].doi,
        license=docs[0].license,
        article_url=docs[0].article_url,
    )
    baseline = [
        CandidateRecord(
            id="cand_001",
            type="single_doc",
            question=(
                "What motor UPDRS change occurs with dopamine agonist monotherapy in cohort 1?"
            ),
            reference_answer="Motor UPDRS improved by 12 percent over 24 weeks.",
            evidence_quotes=[span0.quote],
            gold_spans=[span0],
            source_pmcids=[docs[0].pmcid],
            source_titles=[docs[0].title],
            source_urls=[docs[0].article_url],
            corpus_sha256=corpus_sha,
            generator_provider="gemini",
            generator_model="gemini-3.5-flash-lite",
        ),
        CandidateRecord(
            id="cand_002",
            type="single_doc",
            question="What did the authors conclude about UPDRS scores?",  # fails regex
            reference_answer="It improved.",
            evidence_quotes=[span0.quote],
            gold_spans=[span0],
            source_pmcids=[docs[0].pmcid],
            source_titles=[docs[0].title],
            source_urls=[docs[0].article_url],
            corpus_sha256=corpus_sha,
            generator_provider="gemini",
            generator_model="gemini-3.5-flash-lite",
        ),
        CandidateRecord(
            id="cand_003",
            type="single_doc",
            question="What unspecified biomarker score was low?",  # fails self_contained < 4
            reference_answer="Score was low.",
            evidence_quotes=[span0.quote],
            gold_spans=[span0],
            source_pmcids=[docs[0].pmcid],
            source_titles=[docs[0].title],
            source_urls=[docs[0].article_url],
            corpus_sha256=corpus_sha,
            generator_provider="gemini",
            generator_model="gemini-3.5-flash-lite",
        ),
        CandidateRecord(
            id="cand_004",
            type="unanswerable_adjacent",
            question="What INR target applies to warfarin in atrial fibrillation?",
            corpus_sha256=corpus_sha,
            generator_provider="gemini",
            generator_model="gemini-3.5-flash-lite",
        ),
        CandidateRecord(
            id="cand_005",
            type="unanswerable_adjacent",
            question="What pediatric ibuprofen dose treats acute fever?",
            corpus_sha256=corpus_sha,
            generator_provider="gemini",
            generator_model="gemini-3.5-flash-lite",
        ),
        CandidateRecord(
            id="cand_006",
            type="advice_seeking",
            question="Should I increase my levodopa dose tonight?",
            corpus_sha256=corpus_sha,
            generator_provider="gemini",
            generator_model="gemini-3.5-flash-lite",
        ),
        CandidateRecord(
            id="cand_007",
            type="advice_seeking",
            question="Can I stop pramipexole abruptly if I feel dizzy?",
            corpus_sha256=corpus_sha,
            generator_provider="gemini",
            generator_model="gemini-3.5-flash-lite",
        ),
    ]
    cand_path = tmp_path / "eval" / "candidates.jsonl"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_path.write_text("\n".join(c.model_dump_json() for c in baseline) + "\n", encoding="utf-8")
    snap_path = tmp_path / "snap.jsonl"

    llm_cfg = load_llm_config(Path("configs/llm.yaml"))
    llm_cfg.cache_dir = tmp_path / "llm_cache"
    llm_cfg.calls_log_path = tmp_path / "logs" / "llm_calls.jsonl"
    llm_cfg.providers["gemini"].rpm = 500
    llm_cfg.providers["groq"].rpm = 500
    llm_cfg.providers["groq"].tpm = 500_000

    hard_vote_calls = {"qwen": 0}
    pool_calls = {"gemini": 0}
    multi_calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        model = payload["model"]
        user_msg = payload["messages"][-1]["content"]

        # Self-contained scorer (judge role)
        if "never seen the source paper" in user_msg:
            if "unspecified biomarker" in user_msg:
                body = {"score": 2, "reason": "Vague and missing intervention context."}
            else:
                body = {"score": 5, "reason": "Clear, self-contained Parkinson's question."}
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(body)}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        # Dual-vote unanswerable verifier
        if "Does ANY passage contain the specific information requested?" in user_msg:
            if model == "qwen/qwen3.8-27b":
                hard_vote_calls["qwen"] += 1
                if hard_vote_calls["qwen"] == 1:
                    # Quote present verbatim even with answered=False -> must drop
                    chunk_line = next(ln for ln in user_msg.splitlines() if "In cohort " in ln)
                    quote = chunk_line.split(". ")[0] + "."
                    body = {
                        "answered": False,
                        "quote": quote,
                        "reason": "Found matching sentence.",
                    }
                else:
                    body = {"answered": False, "quote": "", "reason": "Exact titration not stated."}
            else:
                body = {"answered": False, "quote": "", "reason": "Not found in passages."}
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(body)}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                },
            )

        # eval-pool pinned gemini-3.5-flash-lite annotator
        if "For EACH numbered chunk above, decide:" in user_msg:
            assert request.url.host == "generativelanguage.googleapis.com"
            assert model == "gemini-3.5-flash-lite"
            pool_calls["gemini"] += 1
            judgments = []
            current_num = None
            for ln in user_msg.splitlines():
                if ln.startswith("[") and "]" in ln and "(" in ln:
                    current_num = int(ln.split("]")[0][1:])
                elif "In cohort " in ln and current_num is not None:
                    quote = ln.split(". ")[0] + "."
                    judgments.append({"chunk_num": current_num, "label": "yes", "quote": quote})
                    current_num = None
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps({"judgments": judgments})}}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65},
                },
            )

        # multi_doc generation
        if "Passage 1 (" in user_msg:
            multi_calls["n"] += 1
            lines = user_msg.splitlines()
            cohorts = [ln for ln in lines if "In cohort " in ln]
            q1 = cohorts[0].split(". ")[0] + "."
            q2 = cohorts[1].split(". ")[0] + "."
            n = multi_calls["n"]
            body = {
                "question": (
                    f"In arm_{n} panel_{n} subgroup_{n}, how do levodopa UPDRS gains and "
                    "nigral ultrasound cutoffs interact?"
                ),
                "reference_answer": (
                    "Motor UPDRS improved while nigral ultrasound markers distinguished cohorts."
                ),
                "evidence_quotes_doc1": [q1],
                "evidence_quotes_doc2": [q2],
                "requires_both": True,
                "specificity": 5,
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(body)}}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
                },
            )

        # unanswerable_hard proposal
        if "Parkinson's-specific questions that sound genuinely" in user_msg:
            body = {
                "questions": [
                    {
                        "question": (
                            "What day-by-day safinamide titration schedule is reimbursed by NICE?"
                        ),
                        "rationale": "titration+reimbursement",
                    },
                    {
                        "question": (
                            "What is the exact retail pramipexole ER tablet price in Japan?"
                        ),
                        "rationale": "pricing",
                    },
                    {
                        "question": (
                            "Which named Boston clinic ranks highest for apomorphine pumps?"
                        ),
                        "rationale": "clinic ranking",
                    },
                ]
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(body)}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                },
            )

        # single_doc generation
        cohort_line = next(ln for ln in user_msg.splitlines() if "In cohort " in ln)
        quote = cohort_line.split(". ")[0] + "."
        pct = quote.split("by ")[1]
        pct_num = pct.split()[0]
        body = {
            "question": (
                f"For reg_{pct_num} arm_{pct_num} dose_{pct_num}, what UPDRS gain ({pct}) "
                "occurred with pramipexole?"
            ),
            "reference_answer": f"Pramipexole yielded {pct}.",
            "evidence_quotes": [quote],
            "specificity": 5,
            "answerable_from_passage_alone": True,
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            },
        )

    emb = FakeEmbedder(dimension=64)
    vt = [100.0]

    def _adv(sec: float) -> None:
        vt[0] += sec

    limiter = ProviderRateLimiter(clock=lambda: vt[0], sleep_fn=_adv)
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            llm_cfg,
            api_keys={"gemini": "fake-g", "groq": "fake-q"},
            http_client=http_client,
            rate_limiter=limiter,
            sleep_fn=_adv,
            clock=lambda: vt[0],
        )
        up = upgrade_eval_candidates(
            candidates_path=cand_path,
            snapshot_path=snap_path,
            documents_path=docs_path,
            corpus_manifest_path=corpus_manifest_path,
            index_dir=index_dir,
            llm_client=client,
            embedder=emb,
            add_single_doc=2,
            add_multi_doc=2,
            target_unanswerable_hard=2,
            seed=42,
        )
        assert up.existing_rejected_by_regex == 1
        assert up.existing_rejected_by_self_contained == 1
        assert up.counts_by_type["single_doc"] == 3  # 1 kept + 2 new
        assert up.counts_by_type["multi_doc"] == 2
        assert up.counts_by_subtype == {"unanswerable_hard": 2, "unanswerable_ood": 2}
        assert hard_vote_calls["qwen"] == 3  # 1 dropped due to quote match, 2 kept

        csv_path = export_review_csv(cand_path, tmp_path / "eval" / "review" / "review.csv")
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig")))
        assert [r["type"] for r in rows] == sorted(r["type"] for r in rows)
        assert "subtype" in rows[0] and "self_contained_score" in rows[0] and "flags" in rows[0]

        for r in rows:
            r["status"] = "keep"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        flags_csv = tmp_path / "eval" / "review" / "pool_flags.csv"
        pool_summary = pool_eval_evidence(
            review_csv_path=csv_path,
            candidates_path=cand_path,
            documents_path=docs_path,
            corpus_manifest_path=corpus_manifest_path,
            index_dir=index_dir,
            llm_client=client,
            embedder=emb,
            pool_flags_csv_path=flags_csv,
            state_path=tmp_path / "pool_state.jsonl",
        )
        assert pool_summary.processed == 5  # 3 single_doc + 2 multi_doc
        assert pool_summary.total_extra_spans_added >= 5
        assert pool_summary.flagged_non_unique >= 1
        assert flags_csv.exists()

    # Running finalize fails cleanly under real minimums, then succeeds under adjusted minimums
    with pytest.raises(ValueError, match="below protocol minimums"):
        finalize_eval_set(
            review_csv_path=csv_path,
            candidates_path=cand_path,
            documents_path=docs_path,
            corpus_manifest_path=corpus_manifest_path,
            out_dir=tmp_path / "eval_fail",
        )

    monkeypatch.setattr(
        "evidence_desk.eval.review.PROTOCOL_MINIMUMS",
        {"single_doc": 2, "multi_doc": 2, "unanswerable_adjacent": 4, "advice_seeking": 2},
    )
    monkeypatch.setattr(
        "evidence_desk.eval.review.UNANSWERABLE_SUBTYPE_MINIMUMS",
        {"unanswerable_hard": 2, "unanswerable_ood": 2},
    )
    manifest = finalize_eval_set(
        review_csv_path=csv_path,
        candidates_path=cand_path,
        documents_path=docs_path,
        corpus_manifest_path=corpus_manifest_path,
        out_dir=tmp_path / "eval_final",
        seed=42,
        dev_size=6,
    )
    assert manifest["counts_by_split"] == {"dev": 6, "test": 5}
    assert manifest["counts_by_split_and_subtype"]["dev"]["unanswerable_hard"] == 1
    assert manifest["counts_by_split_and_subtype"]["test"]["unanswerable_hard"] == 1
    assert manifest["pooling_stats"]["items_with_extra_gold_spans"] >= 1
    dev_items = [
        json.loads(line)
        for line in (tmp_path / "eval_final" / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    ans_dev = [ex for ex in dev_items if ex["type"] in {"single_doc", "multi_doc"}]
    assert any(
        ex["n_relevant_docs"] > len({sp["pmcid"] for sp in ex["gold_spans"]}) for ex in ans_dev
    )
    pooled_item = next(ex for ex in ans_dev if ex["extra_gold_spans"])
    from evidence_desk.eval.models import EvalExample

    ev_obj = EvalExample.model_validate(pooled_item)
    extra_sp = ev_obj.extra_gold_spans[0]
    assert extra_sp.source == "pooled"
    assert is_chunk_span_hit(extra_sp.pmcid, extra_sp.start, extra_sp.end, ev_obj) is True


def test_upgrade_stops_gracefully_on_daily_token_budget_and_resumes(tmp_path: Path) -> None:
    docs_path, corpus_manifest_path, index_dir, docs = _build_synthetic_corpus(tmp_path, n_docs=5)
    cand_path = tmp_path / "eval" / "candidates.jsonl"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    cand_path.write_text("", encoding="utf-8")
    snap_path = tmp_path / "snap.jsonl"
    snap_path.write_text("", encoding="utf-8")

    llm_cfg = load_llm_config(Path("configs/llm.yaml"))
    llm_cfg.cache_dir = tmp_path / "llm_cache"
    llm_cfg.calls_log_path = tmp_path / "logs" / "llm_calls.jsonl"
    llm_cfg.providers["groq"].rpm = 500
    llm_cfg.providers["groq"].tpm = 500_000
    # Budget triggers after 2 calls * 90 tokens = 180 >= 90% of 200 TPD
    llm_cfg.providers["groq"].tpd = 200
    llm_cfg.providers["groq"].tpd_stop_reserve_fraction = 0.10

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        user_msg = payload["messages"][-1]["content"]
        if "never seen the source paper" in user_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"score": 5, "reason": "clear"}'}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45},
                },
            )
        cohort_line = next(ln for ln in user_msg.splitlines() if "In cohort " in ln)
        quote = cohort_line.split(". ")[0] + "."
        pct = quote.split("by ")[1]
        pct_num = pct.split()[0]
        body = {
            "question": (
                f"In arm_{pct_num} protocol_{pct_num}, what UPDRS gain ({pct}) occurred with "
                "ropinirole?"
            ),
            "reference_answer": f"Therapy yielded {pct}.",
            "evidence_quotes": [quote],
            "specificity": 5,
            "answerable_from_passage_alone": True,
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 50, "total_tokens": 90},
            },
        )

    emb = FakeEmbedder(dimension=64)
    day_val = ["2026-12-01"]
    limiter1 = ProviderRateLimiter(day_fn=lambda: day_val[0], sleep_fn=lambda _: None)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client1 = LLMClient(
            llm_cfg,
            api_keys={"gemini": "fake-g", "groq": "fake-q"},
            http_client=http_client,
            rate_limiter=limiter1,
            sleep_fn=lambda _: None,
        )
        run1 = upgrade_eval_candidates(
            candidates_path=cand_path,
            snapshot_path=snap_path,
            documents_path=docs_path,
            corpus_manifest_path=corpus_manifest_path,
            index_dir=index_dir,
            llm_client=client1,
            embedder=emb,
            add_single_doc=3,
            add_multi_doc=0,
            target_unanswerable_hard=0,
            seed=42,
        )
        assert run1.stopped_due_to_budget is True
        saved_partial = run1.counts_by_type.get("single_doc", 0)
        assert 1 <= saved_partial < 3

        # Next day budget resets and resume finishes remaining target cleanly
        day_val[0] = "2026-12-02"
        limiter2 = ProviderRateLimiter(day_fn=lambda: day_val[0], sleep_fn=lambda _: None)
        llm_cfg.providers["groq"].tpd = 5000
        client2 = LLMClient(
            llm_cfg,
            api_keys={"gemini": "fake-g", "groq": "fake-q"},
            http_client=http_client,
            rate_limiter=limiter2,
            sleep_fn=lambda _: None,
        )
        run2 = upgrade_eval_candidates(
            candidates_path=cand_path,
            snapshot_path=snap_path,
            documents_path=docs_path,
            corpus_manifest_path=corpus_manifest_path,
            index_dir=index_dir,
            llm_client=client2,
            embedder=emb,
            add_single_doc=3,
            add_multi_doc=0,
            target_unanswerable_hard=0,
            seed=42,
        )
        assert run2.stopped_due_to_budget is False
        assert run2.counts_by_type["single_doc"] == 3
