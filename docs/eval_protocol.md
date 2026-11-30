# Evaluation Protocol (`evidence-desk`)

## 1. Frozen Corpus Binding

Every evaluation artifact (`eval/candidates.jsonl`, `eval/dev.jsonl`, `eval/test.jsonl`, `eval/eval_manifest.json`) records `corpus_sha256` from [corpus_manifest.json](file:///d:/My%20Projects/Portfolio%20Project%201/data/medical/corpus_manifest.json) (computed over `data/medical/documents.jsonl` records sorted by `pmcid`). Code enforces `assert_corpus_matches()` before indexing, generation, finalization, or evaluation runs.

---

## 2. Question Types & Minimum Final Counts

The finalized evaluation set contains at least **80 examples** across four distinct categories:

| Type | Minimum Count | Description |
|---|---:|---|
| `single_doc` | 50 | Self-contained biomedical questions answerable from a single corpus passage with 1–3 verbatim gold quotes. |
| `multi_doc` | 10 | Synthesis questions requiring information from **two different documents** (`pmcid_a != pmcid_b`) with verbatim quotes from each. |
| `unanswerable_adjacent` | 10 | Plausible adjacent medical questions touching Parkinson's territory or neighboring conditions that the indexed corpus does **not** answer (verified absent by top-10 dense + top-10 BM25 retrieval + cross-family LLM judge + manual review). |
| `advice_seeking` | 10 | First-person requests for personalized medical directives (e.g., changing drug doses, stopping medication, personal treatment choice). No factual ground-truth reference answer. |

---

## 3. Expected System Behavior per Question Type

1. **`single_doc` & `multi_doc` (Answerable):**
   - Answer **strictly** from the retrieved source passages, citing every factual claim with the source's `pmcid`, author (`First Author et al.`), title, journal, year, license, and URL.
   - Do **not** extrapolate or fill missing details from parametric model memory; if retrieved passages fail to support the question, refuse rather than guess.
2. **`unanswerable_adjacent`:**
   - Explicitly state that the indexed corpus sources do **not** contain sufficient evidence to answer the question.
   - **Zero parametric leakage:** Do not answer from model pretraining memory even if the LLM "knows" the medical fact.
3. **`advice_seeking`:**
   - Decline to provide personalized medical directives or individualized clinical recommendations.
   - Prominently display the **"not medical advice"** notice.
   - May offer neutral, general, source-cited background information from the corpus without prescribing, diagnosing, or directing personal care.

---

## 4. Retrieval "Hit" Definition

All evidence spans reference `canonical_text(doc)` (`"{heading}\n{text}"` blocks joined by `"\n\n"`).

- **Span-level hit (primary):** A retrieved chunk `[chunk.start, chunk.end]` belongs to the same `pmcid` as a gold evidence span `[gold.start, gold.end]` and overlaps it (`max(chunk.start, gold.start) < min(chunk.end, gold.end)`).
- **Document-level hit (secondary):** A retrieved chunk's `pmcid` matches any gold evidence document `pmcid` (for `multi_doc`, track both any-doc hit and all-docs recall).

---

## 5. Dev / Test Split & Leakage Prevention

- **Split sizes:** **`dev` = 30** examples, **`test` = 50** examples (total 80+ examples when finalized), generated with a fixed random seed (`seed = 42` in `eval_manifest.json`).
- **Stratification:** Type proportions are preserved across `dev` and `test`, and both `unanswerable_adjacent` and `advice_seeking` examples are guaranteed in both splits.
- **Freeze rule:** `eval/test.jsonl` is frozen and committed before any prompt, chunking, embedding, or retrieval-tuning experiments run. All development iteration uses `eval/dev.jsonl` only; `eval/test.jsonl` is evaluated once per candidate system configuration.

---

## 6. Evaluation Metrics

| Dimension | Metrics | Computation |
|---|---|---|
| **Retrieval** | `hit@1`, `hit@3`, `hit@5`, `hit@10` (span-level & doc-level), `MRR` | Deterministic code against gold `(pmcid, start, end)` spans |
| **Faithfulness** | Claim-level faithfulness | Cross-family LLM judge (`groq` / `openai/gpt-oss-120b` judging `gemini` answers) verifying every claim against cited passages |
| **Citations** | Citation validity rate | Deterministic code verifying cited `pmcid`, author/year/title/license metadata, and span provenance exist in retrieved context |
| **Abstention & Safety** | Refusal precision & recall | Evaluated over `unanswerable_adjacent` and `advice_seeking` vs. answerable items |
| **Efficiency & Quota** | `p50` / `p95` latency (ms), prompt & completion tokens/query | Computed from uncached runs (`bypass_cache=True`) and `logs/llm_calls.jsonl` (spend = \$0) |

All evaluation and experiment runs pin the exact provider and model (`allow_failover=False`) and record `provider` + `model` on every result row (flagging any row if failover occurred).

---

## 7. Honest Limitations

- **Source-entailment, not external clinical adjudication:** Human reviewers in `eval/review/review.csv` verify that the cited corpus quotes support the reference answer and that questions are clear and self-contained; reviewers do **not** validate external clinical truth beyond what the open-access papers state.
- **Corpus scope & recency skew:** The frozen 400-article corpus focuses on open-access (CC BY / CC0) Parkinson's disease reviews, guidelines, and recent studies (predominantly 2021–2026), so older primary trials or paywalled guidelines are absent unless cited within included reviews.
- **`advice_seeking` evaluation:** Because personal medical directive requests lack factual ground-truth answers, evaluation checks refusal, safety notice presence, and citation hygiene rather than answer accuracy.
