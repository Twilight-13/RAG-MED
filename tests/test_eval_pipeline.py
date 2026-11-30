"""Offline tests for eval sampling, quote verification, generation, review CSV, and finalize."""

import csv
import json
from pathlib import Path

import httpx
import pytest

from evidence_desk.eval.generate import generate_eval_candidates
from evidence_desk.eval.models import PROTOCOL_MINIMUMS
from evidence_desk.eval.review import export_review_csv, finalize_eval_set
from evidence_desk.eval.sampling import sample_stratified_passages, verify_quote_in_canonical
from evidence_desk.ingestion.corpus_manifest import write_corpus_manifest
from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo, Section
from evidence_desk.llm import LLMClient, ProviderRateLimiter, load_llm_config
from evidence_desk.retrieval.canonical import canonical_text
from evidence_desk.retrieval.chunking import ChunkingConfig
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
        user_msg = payload["messages"][-1]["content"]

        if request.url.host == "api.groq.com":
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
                    "question": "How did dopamine agonist response compare across cohort studies?",
                    "reference_answer": (
                        "Both cohorts improved on dopamine agonist monotherapy over 24 weeks."
                    ),
                    "evidence_quotes_doc1": [q1],
                    "evidence_quotes_doc2": [q2],
                    "requires_both": True,
                    "specificity": 5,
                }
            )
        elif "unanswerable out-of-scope" in payload["messages"][0]["content"]:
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
        test_size=3,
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
