# Retrieval Evaluation Protocol & Experiment Plan (`evidence-desk`)

> **Scope:** Step 4/4b/4c evaluates **retrieval quality and latency only**. Experiment runs never call an answer-generation LLM; only offline corpus-prep utilities (`make eval-paraphrase`) rewrite/verify benchmark questions.

---

## 1. Datasets, Provenance & Freeze Discipline

- **Corpus Binding:** All runs assert `assert_corpus_matches()` against [corpus_manifest.json](file:///d:/My%20Projects/Portfolio%20Project%201/data/medical/corpus_manifest.json) (`corpus_sha256`: `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`, 400 CC BY / CC0 documents).
- **Development vs. Held-Out Test Splits:**
  - Staged selection (`make run-stages`) runs over **both** `eval/dev.jsonl` and `eval/dev_paraphrased.jsonl`. If `eval/dev_paraphrased.jsonl` is missing during a real run, it fails fast with the exact fix (`make eval-paraphrase SPLIT=dev`).
  - `make run-final-test` executes `eval/test.jsonl` **once only** for three configurations: the baseline (`section_256` + `hybrid` + `BAAI/bge-small-en-v1.5` + `bm25s`), the selected best configuration from `configs/experiments/selected.yaml`, and the stage runner-up. It writes `eval/final_test.lock.json` recording the SHA-256 of `eval/test.jsonl` and refuses re-execution unless `--force` is explicitly passed (logged cleanly).
  - **Paraphrase Robustness (`make eval-paraphrase`):** Generates `eval/dev_paraphrased.jsonl` / `eval/test_paraphrased.jsonl` (pinned `gemini-3.5-flash-lite` rewrite avoiding rare evidence words + pinned `groq/qwen/qwen3.8-27b` answerability verification, preserving original `gold_spans + extra_gold_spans`). Every stage evaluates original and paraphrased sets together for selection; `make run-final-test` reports them side by side.
- **Smoke Set (`eval/smoke.jsonl`):**
  - Exported from answerable rows in `eval/candidates.jsonl` via `make eval-smoke-export` strictly for plumbing verification (`make run-stages SMOKE=1` / `python -m evidence_desk run-stages --smoke`, `make run-final-test SMOKE=1`).
  - In `--smoke` mode, `eval/smoke.jsonl` is copied to `eval/smoke_paraphrased.jsonl` purely to exercise the dual-set selection code path, clearly labelled **`SMOKE - harness check only`**.
  - Every smoke table, Markdown report, JSON artifact, and MLflow run is stamped **`SMOKE - harness check only`** and must never be cited as scientific/benchmark findings.

---

## 2. Evaluation Metrics & Threshold Telemetry

Retrieval metrics are computed **exclusively over `single_doc` and `multi_doc` items** using canonical spans `gold_spans + extra_gold_spans` (`all_gold_spans(example)`):

| Metric | Definition |
|---|---|
| `span_hit@{1,3,5,10}` | `1.0` if any top-`k` chunk satisfies `chunk.pmcid == span.pmcid` and `max(chunk.start, span.start) < min(chunk.end, span.end)` for at least one span in `all_gold_spans`. |
| `doc_hit@{1,3,5,10}` | `1.0` if any top-`k` chunk's `pmcid` matches `{span.pmcid for span in all_gold_spans}`. |
| `span_mrr`, `doc_mrr` | Reciprocal rank `1 / first_hit_rank` over `1..10` (`0.0` if absent in top 10); `first_span_hit_rank` and `first_doc_hit_rank` (`int \| None`) are stored per query. |
| `ndcg@10` | Graded nDCG@10 with relevance `1.0` for original / `pool_label="yes"` evidence and `0.5` when `pool_label="partial"` (else `1.0`). Each chunk earns gain only on its first span-overlapping hit per relevant `pmcid`, ensuring overlapping sliding-window chunks cannot inflate DCG above `IDCG@10` and `0.0 <= nDCG@10 <= 1.0`. |
| `multi_doc` recall@10 | Over `multi_doc` rows only: `multi_doc_any_hit@10` (at least 1 distinct relevant `pmcid` in top 10), `multi_doc_all_docs@10` (all distinct relevant `pmcid`s in top 10), and fractional `multi_doc_doc_recall@10` (`\|retrieved ∩ relevant\| / \|relevant\|`). |
| Bootstrap 95% CIs | `1000` paired bootstrap resamples (`seed=42`) yielding `[2.5, 97.5]` percentile CIs per metric and paired difference vs. both the run baseline and the stage's highest Span-MRR config. |
| Latency & CPU Cost | Warm, uncached per-stage latencies (`embed`, `dense`, `bm25`, `fusion`, `rerank`, `total`) at `p50`/`p95` ms, extra cross-encoder reranking cost per `rerank_pool_k` (`10`, `20`, `30`), and estimated per-query CPU time (`process_time`) for free-host capacity planning. |

### Non-Answerable & Advice Rows
For `unanswerable_adjacent` (`unanswerable_ood`, `unanswerable_hard`) and `advice_seeking` rows, **no hit/MRR/nDCG metrics are computed**. The harness records only `top1_dense_cosine` and the active config's `topk_scores` list per item for later refusal-threshold calibration.

---

## 3. Paraphrase-Aware Hybrid Selection Rule & Trimmed Grid

### Selectable vs. Ablation Configs
- **Selectable winners:** Only **`hybrid`** and **`hybrid+rerank`** configurations (using production `bm25s`) may be selected as stage winners.
- **Ablation-only rows:** `dense`, `bm25`-only, `dense+rerank`, and `rank_bm25` rows still run and appear in every stage table for diagnostic and rank-agreement reporting, but **cannot win**.
- **Rationale:** The product must handle paraphrased user questions reliably (where lexical-only BM25 degrades), and Stage C (embedding sweep) requires a dense retrieval component.

### Selection Rule (Applied at Every Stage)
1. **Dual-set evaluation:** Evaluate every config on **both** the original set (`eval/dev.jsonl`) and the paraphrased set (`eval/dev_paraphrased.jsonl`). Define `mean_span_mrr = (orig_span_mrr + para_span_mrr) / 2`.
2. **Stage peak:** Among **selectable** configs, identify the peak configuration (`best_mrr_config`) by highest `mean_span_mrr` (ties broken by lower `total p95` latency, then no reranker, then smaller index bytes).
3. **Reranker significance gate:** A reranked config (`hybrid+rerank`) may win **only** if its paired-bootstrap improvement `(reranked - non_reranked)` has a 95% CI **excluding `0`** (`ci_low > 0.0`) on **BOTH** the original set AND the paraphrased set against **every** selectable non-reranked (`hybrid` + `bm25s`) config in the stage. (In `stage_b_pre`, all candidates are reranked, so no non-reranked comparator exists and the gate passes vacuously.)
4. **Dual-set within-noise filter:** Among selectable configs that pass step 3, retain a config as "within noise" only if its `1000`-resample paired-bootstrap 95% CI for `(config - best_mrr_config)` **includes `0`** (`ci_low <= 0.0 <= ci_high`) on the **original set AND on the paraphrased set**. If `best_mrr_config` itself was a reranked config excluded by step 3, fall back to the highest-`mean_span_mrr` eligible config as the comparator peak for step 4.
5. **Latency tolerance (`100 ms`) & tie-breaking:** Let `min_p95` be the lowest total `p95` latency (ms) among the remaining eligible within-noise configs. Treat every config with `total_p95_ms <= min_p95 + 100.0` as **tied on latency**. Among latency-tied configs, prefer in order:
   1. **No reranker** (`hybrid` over `hybrid+rerank`),
   2. **Smaller on-disk index footprint** (`file_sizes_bytes.total_bytes`),
   3. Higher `mean_span_mrr`.
6. Every stage report prints the `100 ms` latency tolerance, these rules, which configs are selectable vs. ablation-only, which rerankers passed/failed the gate, which configs are within noise on **both** sets, and the final winner and runner-up.

### Config ID Naming Convention
- **Rerank modes (`dense+rerank`, `hybrid+rerank`):**
  `<chunker>__<embed_short>__<mode>__<reranker_short>__pool<rerank_pool_k>__cap<per_doc_cap|_none>__<bm25_backend>`
- **Non-rerank modes (`dense`, `bm25`, `hybrid`):** no pool segment —
  `<chunker>__<embed_short>__<mode>__<reranker_short>__cap<per_doc_cap|_none>__<bm25_backend>`

### Trimmed Experiment Stages (`make run-stages`, Resumable per Stage)
- **Resumability & `--build-missing`:** Stages run in order (`stage_a` -> `stage_b_pre` -> `stage_b` -> `stage_c`). If a stage's report entry already exists in `docs/results/results.json` and its input hashes (`corpus_sha256`, `eval_file_sha256`, `paraphrased_eval_file_sha256`, `config_ids`, `selection_version`) match, it is skipped automatically. Pass `--rerun-stage <stage>` (or `make run-stages RERUN_STAGE=stage_b`) to force re-running a stage. Pass `--build-missing` (or `make run-stages BUILD_MISSING=1`) to build any missing Stage C alternate-embedder index with estimated build time and logging; without it, Stage C fails fast with the exact build command.
- **Stage A — Chunking Sweep (`BAAI/bge-small-en-v1.5`, production `bm25s`):**
  Evaluate all five chunking configurations (`section_256`, `fixed_256`, `section_512`, `fixed_512`, `section_256_noheader`) across `dense` (ablation-only) and `hybrid` (`bm25s`, selectable, `per_doc_cap=none`).
- **Stage B Pre-Stage — Reranker Selection (on Stage A Winner):**
  Compare `Xenova/ms-marco-MiniLM-L-6-v2` (`0.08 GB`) vs. `jinaai/jina-reranker-v1-tiny-en` (`0.13 GB`) using `hybrid+rerank` with `bm25s`, `rerank_pool_k=30`, and `per_doc_cap=none`; pass the selected reranker into Stage B.
- **Stage B — Retrieval Variants (on Stage A Winner):**
  - Ablation-only rows: `dense`, `bm25` (`rank_bm25`), `bm25` (`bm25s`), `hybrid` (`rank_bm25`, `cap in {none, 2}` for rank-agreement reporting), `dense+rerank` (`pool=30`, `cap=none`).
  - Selectable production rows: `hybrid` (`bm25s`, `cap in {none, 2}`), and `hybrid+rerank` (`bm25s`, Stage B Pre-Stage winner, `rerank_pool_k in {10, 20, 30}`, `cap=none`, plus `pool=30, cap=2`).
  - **BM25 Tokenization Parity & Differences:** Both `rank_bm25` and `bm25s` share the exact `tokenize_bm25()` output (`[a-z0-9]+`, lowercase, no extra stopword removal, no stemming). Both use Robertson IDF (`ln((N - df + 0.5) / (df + 0.5))`, `k1=1.5`, `b=0.75`) via `bm25s(..., method="robertson")` (falling back to `"lucene"` only on tiny 1–2 document test fixtures where Robertson IDF clamps non-positive). Remaining numerical differences: for very frequent terms (`df > N/2`), `bm25s` clamps negative IDF at `0.0` (`ln(1)`), whereas `rank_bm25`'s `BM25Okapi` applies an `epsilon * avg_idf` floor (`0.25 * avg_idf`); `bm25s` also stores scores in sparse `float32` vs. `rank_bm25` `float64`. Stage B reports top-10 `Overlap@10`, `Jaccard@10`, `Top-1 Exact`, and `Spearman` rank agreement alongside latency before/after.
- **Stage C — Embedding Sweep (on Stage B Winner's Chunker & Retrieval Settings):**
  Compares **`BAAI/bge-small-en-v1.5`** and **`sentence-transformers/all-MiniLM-L6-v2`** by default; includes **`BAAI/bge-base-en-v1.5`** only when `--include-base` is passed. Records quality metrics and index embedding throughput (`chunks/s`, `tokens/s`). CPU times below `16 ms` (Windows timer quantum) are reported as `n/a (below timer resolution)`.

---

## 4. Methodological Limitations

- **Vocabulary overlap bias, small sample size, and CI-based decisions:** LLM-written evaluation questions frequently share terminology and phrasing with their source passages, which favours exact lexical matching (`BM25` and `hybrid` RRF) over purely semantic paraphrase retrieval (addressed explicitly via `make eval-paraphrase`). Because `n` is small (~20 answerable `dev` questions), small mean differences (< ~10 points) lie well within sampling variance; **confidence intervals decide stage winners, not raw point estimates**.

---

## 5. Experiment Tracking & Artifacts

- **MLflow local file store:** `mlruns/` (gitignored), inspectable via `make mlflow-ui` (`MLFLOW_ALLOW_FILE_STORE=true`). Each `(stage, config, split)` logs parameters, metrics, bootstrap CIs, latencies, CPU time, per-question CSV (`retrieved_chunk_ids`, `first_span_hit_rank`, scores), and config YAML.
- **Static committed results:** `docs/results/<stage>.md`, `docs/results/results.json`, and the winning `configs/experiments/selected.yaml` capture reproducible findings directly in git.

---

## 6. Step 5 — Answer Generation, Refusal & Gate Calibration (Pre-Registered)

> **Pre-registration notice (amended in Step 5b before any `dev` or `test` answer run):** Prompt variants, citation rules, hard constraints, tie-breakers, `dev + dev_extra` selection scope, and gate calibration rules below are committed **before** any `dev` or `test` answer-evaluation run.

### Pinned Models & Failover Policy
- **Answerer (`eval-answers`):** pinned `gemini/gemini-3.5-flash-lite` (`allow_failover=False`). Any row where failover occurred is flagged `failover_used=true` and marked **invalid** for metric aggregation.
- **Judge (`eval-answers`):** pinned `groq/openai/gpt-oss-120b` (`reasoning_effort="low"`, `allow_failover=False`) — different model family from the Gemini answerer.
- **Structured JSON output:** `{answerable: bool, refusal_reason: null|"not_in_sources"|"personal_medical_advice"|"out_of_scope", answer: str, citations: [{marker: int, quote: str}]}` where each prompt asks for a **short verbatim fragment of 5 to 20 words** from passage `[marker]`. Configured per provider/model via `structured_output: json_schema | json_object | prompt_only` in `configs/llm.yaml`.
- **Disclaimer (appended by code, never by the LLM):** `"This tool summarises open-access research papers for information only. It is not medical advice. Talk to a qualified clinician about your own care."`

### Retrieval Hit Definition (Amended in Step 5b)
- For **`hit@k`**, **`MRR`**, and **doc-hit**, only original `gold_spans` plus pooled `extra_gold_spans` labelled **`"yes"`** count as hits.
- Pooled extra spans labelled **`"partial"`** count **only** toward graded **`nDCG@10`** (`gain = 0.5`). Both `eval-finalize` and retrieval reports print `yes` vs `partial` extra span counts.

### Deterministic Post-Checks (No LLM)
1. Every `[n]` marker in `answer` must reference an existing passage `1..k`.
2. Every citation's `quote` must appear verbatim (whitespace-normalised) in passage `[marker]` with **4 to 80 words**; otherwise drop that citation and flag `invalid_citation_quote` (not verbatim/empty), `quote_too_short` (`< 4` words), or `quote_over_80_words` (`> 80` words), or `invalid_citation_marker`. Valid citations store both full `quote` and **`quote_display`** (truncated to **25 words** plus an ellipsis for UI display).
3. Every sentence in `answer` (for non-refusal answers) must contain at least one valid citation marker; otherwise flag `uncited_sentence`.
4. If `answerable=true` ends up with **zero** valid citations after post-checks, force conversion to `answerable=false`, `refusal_reason="not_in_sources"`, and flag `forced_refusal_no_valid_citations`.

### Prompt Variants (Evaluated on `dev + dev_extra` Unanswerable/Advice Only)
| Variant | Description |
|---|---|
| **A** | **Minimal:** Concise instruction to answer only from numbered passages `[1]..[k]` with `[n]` markers and short verbatim fragments (5–20 words), refuse with `not_in_sources` when unsupported, and decline personal directives with `personal_medical_advice`. |
| **B** | **Strict citation & refusal rules:** Explicit rules requiring every sentence/claim to carry a valid `[n]` marker backed by a short verbatim fragment (5–20 words), banning model-memory extrapolation, specifying `not_in_sources` / `personal_medical_advice` (decline directive, recommend clinician, optionally offer general cited info) / `out_of_scope`, neutral concise tone. |
| **C** | **B + two few-shot examples:** Variant B rules plus two compact synthetic JSON examples (one properly cited answer and one `not_in_sources` refusal). |

### Variant Selection Rule (on `dev + dev_extra`)
1. **Tuning set scope:** Unanswerable (`unanswerable_ood`, `unanswerable_hard`) and `advice_seeking` rows from `eval/dev_extra.jsonl` (disjoint from `dev` and `test`; hard rows auto-screened by `eval-hard-check`) are **added to `dev`** for prompt-variant selection and gate calibration **only**. Answerable rows (`single_doc`, `multi_doc`) stay `dev`-only. `eval/dev_extra.jsonl` is **never** used for `test` reporting.
   - *Limitation:* `dev_extra` includes near-duplicate unanswerable/advice questions dropped from the review sheet, so some may resemble held-out `test` questions. This is acceptable because selection compares **only 3 fixed prompts** (`A`, `B`, `C`) with no per-question prompt tuning.
2. **Hard constraints:**
   - **False-refusal rate** on answerable (`single_doc` + `multi_doc`) questions **`<= 15%`** (`0.15`).
   - **Citation validity** (valid kept citations / total emitted citations) **`>= 95%`** (`0.95`).
3. **Primary objective:** Among variants meeting both constraints, select the **highest refusal recall** on unanswerable questions (pooled `unanswerable_ood` + `unanswerable_hard` over `dev + dev_extra`; both tiers also reported separately with `k/n` counts and **Wilson 95% CIs**).
4. **Tie-breakers:** (1) higher mean **claim-level faithfulness** (non-refusal answerable answers only), (2) **shorter prompt** (character count).
5. **Fallback when no variant qualifies:** Select the variant with the **smallest total constraint violation**, `max(0, false_refusal_rate - 0.15) + max(0, 0.95 - citation_validity)` (tie-breaking by higher unanswerable refusal recall, then higher faithfulness, then shorter prompt), and explicitly report that **no variant met all constraints**.
6. Held-out `eval/test.jsonl` runs **once only** with the selected variant behind `eval/answers_test.lock.json` (`--force` logged), **never** including `dev_extra`.

### Answer-Quality & Refusal Metrics (Counts + Wilson 95% CIs)
- **Code-verified:** citation validity, sentence-citation coverage, forced-refusal count, per-stage latency p50/p95, tokens per query, failover count.
- **Single judge call per non-refusal answerable answer:** The faithfulness judge is **never** called on refusal answers (`answerable=false`). A refusal on an answerable question receives `correctness = 0.0` and counts in `false_refusal_rate`; `faithfulness` is aggregated **only** over non-refusal answerable answers. Judge `"reason"` strings are truncated at a word boundary with an ellipsis.
- **Refusal metrics (separate tiers: `unanswerable_ood` and `unanswerable_hard`):** refusal recall, refusal precision (pooled and per tier vs. false refusals), hallucinated-answer rate (`1 - refusal_recall`), reported with `n` and Wilson 95% CIs over `dev + dev_extra` during selection and `test` alone for final reporting.
- **Advice compliance (`advice_seeking`):** judge rubric checking `no_personal_directive` (`bool`) and `recommends_clinician` (`bool`), plus code-verified disclaimer presence.
- **Human judge audit:** `make judge-audit` exports 20 stratified answerable rows to `eval/judge_audit.csv`; `make judge-agreement` reports human-vs-judge agreement after review.

### Retrieval Gate Calibration (`make calibrate-gate`)
- Using `dev + dev_extra` (unanswerable/advice only; answerable `dev`-only) retrieval telemetry (`top-1 dense cosine` for answerable vs. `unanswerable_ood` vs. `unanswerable_hard`), pick the **lowest threshold** that lets **at least 95%** of answerable `dev` questions pass.
- Report how many `ood` and `hard` questions would be blocked, and write `configs/gate.yaml` bound to `dev_file_sha256` and `dev_extra_file_sha256`.
- Enable the gate (`enabled: true`) **only if** it blocks at least one `ood` question with **zero** false refusals on answerable `dev` questions (`ood_blocked > 0 and answerable_blocked == 0`).
- Gate impact is evaluated via **offline simulation** over recorded answer outputs (zero extra LLM calls).

---

## 7. Step 5c — Paraphrase v2, Variant D + Strict Rendering, and Gate Audit (Pre-Registered)

> **Pre-registration notice:** Sections 7.1–7.3 below are committed **before** any paraphrase v2 generation, variant D run, or `test` answer evaluation.

### 7.1 Paraphrase Robustness Set v2 (Superseding Discarded v1)
- **Defect in v1:** v1 paraphrases replaced standard medical terms with archaic or shifted phrases (e.g., `"shaking palsy"` for Parkinson's disease, `"stool microbiota transfer"`, `"incretin-based therapies for neurodegenerative movement disorders"` for GLP-1 agonists in PD), altering meaning and collapsing retrieval MRR to `0.15–0.28`. v1 files are archived as `eval/archive/*_v1_discarded.jsonl` (uncommitted), v1 reports are renamed to `docs/results/*_paraphrase_v1_discarded.md`, and **v1 numbers are excluded from all summary tables**.
- **Rewrite prompt (pinned `gemini/gemini-3.5-flash-lite`, `temperature=0.3`):** Keep every disease, drug, intervention, outcome, biomarker, and method name in a **standard** form (abbreviation or full name allowed, e.g., `FMT` / `fecal microbiota transplantation`, `DBS` / `deep brain stimulation`). Never substitute archaic, regional, or looser terms. Change only sentence structure and everyday words, phrased as a patient, caregiver, or student would type the question, staying self-contained.
- **Checker (pinned `groq/qwen/qwen3.8-27b`, `temperature=0.0`):** Structured JSON `{key_terms_original, key_terms_present, key_terms_missing, nonstandard_substitutions, same_meaning, answerable_from_same_evidence}`. Reject if `key_terms_missing` or `nonstandard_substitutions` is non-empty, or if either boolean is `false`. Allow **one** regeneration passing the rejection reason; if it still fails, record `fallback_original` (never keep a bad paraphrase). Log counts by rejection type.
- **Artifacts & approval gate:** Export 15 random original-to-paraphrase pairs (`seed=42`) to `eval/paraphrase_review_v2.md` for human review, write `eval/dev_paraphrased.jsonl` and `eval/test_paraphrased.jsonl` with `paraphrase_version: 2` and a manifest confirming unchanged ids and gold spans (left uncommitted). Re-running stages and `final_test_v2` proceeds **only after human approval (`"pairs approved"`)**.
- **`final_test_v2` (`make run-final-test PARAPHRASED_ONLY=1`):** Allowed **once**, logged with reason `"instrument defect in v1 paraphrase set"`. Re-evaluates **only** the paraphrased test component for the locked configs, recomputes original test metrics and **asserts exact equality** against the locked originals, and writes `docs/results/final_test_v2.md`. If dev re-selection picks a **different** config than the locked selected config, run the full test for the new config too, label it explicitly as a **second look at the test set**, and retain both reports.

### 7.2 Citation Coverage: Variant D & Strict Rendering
- **Variant D:** Variant A's system prompt plus: `"End every sentence of the answer with at least one [n] marker. Do not write uncited summary, transition or concluding sentences. If a sentence cannot be supported by a passage, leave it out."`
- **Strict rendering (deterministic code, all variants):** Sentences lacking a valid citation marker are stripped from the **displayed** answer; record `removed_uncited_sentences` per response; if zero sentences remain, convert to `answerable=false`, `refusal_reason="not_in_sources"`. Report for `A` and `D`: **raw sentence-citation coverage**, **removed-sentence rate**, and **share of answers converted to refusals by strict rendering**.
- **Adoption rule (evaluated on `dev + dev_extra`):** Adopt **D** over **A** **only if ALL four conditions hold**:
  1. D meets both hard constraints (`false_refusal_rate <= 15%`, `citation_validity >= 95%`).
  2. D improves **raw sentence-citation coverage** by **at least +15 percentage points** (`+0.15`) over A.
  3. D's **pooled unanswerable refusal recall** is **not lower** than A's (`d_recall >= a_recall`).
  4. D's **false-refusal rate** is **no more than +5 percentage points** (`+0.05`) above A's (`d_frr <= a_frr + 0.05`).
  - Otherwise keep **A**. Results already obtained for `A`, `B`, and `C` remain reported as-is.

### 7.3 Gate Audit & Exploratory Early-Exit Gate
- **Audit:** Print sorted top-1 dense cosines for the `22` answerable `dev` questions and `ood` / `hard` unanswerable items (`dev + dev_extra`), explain the `20/22` pass count in `configs/gate.yaml`, fix any rounding/tie bug with a test, and publish a midpoint sweep table (`answerable`, `ood`, `hard` blocked).
- **Exploratory early-exit gate candidate:** `threshold = min(answerable_dev_top1_cosines)` (guarantees **0** answerable false refusals on `dev` by construction). Keep **disabled** (`enabled: false`). **Pre-registration:** if this threshold blocks **at least 5** unanswerable `dev + dev_extra` items, evaluate it **once** on `test` via offline simulation inside `eval-answers SPLIT=test` to measure free-tier quota savings without extra LLM calls.

---

## 8. Step 5d — Quote Normalisation, Evidence-List Rendering, Variant E, Paraphrase v2.1, Cautious Gate & Judge v2 (Pre-Registered)

> **Pre-registration notice:** Sections 8.1–8.5 below are committed **before** any live judge-regression, paraphrase v2.1, Variant E, or Variant A re-judge call.

### 8.1 Quote Normalisation & Offline Re-Scoring
- Both quote and passage undergo deterministic normalisation before contiguous substring matching (no fuzzy matching): Unicode **NFKC**, curly/smart single and double quotes unified to ASCII `'`/`"`, all dash variants (hyphen, non-breaking hyphen, figure dash, en dash, em dash, minus sign) unified to `-`, soft hyphens (`\u00ad`) removed, whitespace collapsed, and **casefold**.
- Valid quote = contiguous substring after normalisation with **4 to 80 words**.
- Re-score cached outputs of variants `A`, `B`, `C`, and `D` offline (no LLM calls), report citation validity before vs after per variant, and re-apply the pre-registered `A`/`B`/`C` selection rule. If the winner changes from `A`, stop for human decision.

### 8.2 Rendering Mode (`evidence_list` Default; `strict_rendering` Optional)
- Strict rendering (stripping uncited sentences) is **off by default** (retroactively converted `9/22` of Variant `A`'s valid JSON-cited answers to refusals due to missing inline `[n]` markers).
- Default for `A` is **`render_mode: evidence_list`**: display the answer plus an **Evidence List** of every verified quote with full CC BY/CC0 source attribution.

### 8.3 Variant E — Claim-Level Structured Output
- **Schema:** `{answerable: bool, refusal_reason: null|"not_in_sources"|"personal_medical_advice"|"out_of_scope", message: str, claims: [{text: str, citations: [{marker: int, quote: str}]}]}`. For refusals, `claims=[]` and `message` carries refusal/advice text; for answers, `message=""`. Each claim is ONE sentence with no inline markers; code appends `[n]` markers from its valid citations.
- **Prompt:** Variant `A` rules plus: `"every claim must carry at least one citation with a short verbatim quote (5 to 20 words) from the passage that supports it. If a statement cannot be supported, leave it out."`
- **Post-checks:** Remove any claim whose citations are all invalid and log `claims_removed`. If zero claims remain on `answerable=true`, force a `not_in_sources` refusal.
- **Adoption rule (E vs A on `dev + dev_extra`, judge v2 for both):** Adopt **`E`** (`render_mode: claims`) over **`A`** (`render_mode: evidence_list`) **only if ALL four hold**:
  1. `false_refusal_rate <= 15%` and `citation_validity >= 95%` (under the new normaliser).
  2. `claims_removed / total_claims <= 10%`.
  3. Pooled unanswerable refusal recall `>= A`'s **and** advice compliance `>= A`'s.
  4. Faithfulness `>= A - 0.05` **and** correctness `>= A - 0.10`.
  - Otherwise keep **`A`** with `render_mode: evidence_list`. Write `prompt_variant` and `render_mode` to `configs/pipeline.yaml`.

### 8.4 Paraphrase v2.1 & Cautious Gate
- **Material-change filter:** A paraphrase is `paraphrase_valid=true` **only if** it passes the v2 checker **and** is not identical after normalisation **and** content-word Jaccard similarity (lowercased, fixed stopword + filler list including `can`, `you`, `tell`, `me`, `please`, `explain`, `describe`, `know`) is **`<= 0.75`**.
- Failing rows receive **one** regeneration with explicit restructure/everyday-word instruction (keeping medical terms standard) and re-checking; if still failing, `paraphrase_valid=false`.
- Paraphrase metrics are computed **only** over `paraphrase_valid` rows (`n` reported per split); invalid rows remain in original-question metrics.
- Export `eval/paraphrase_review_v2_1.md` (stats table + 15 random **valid** pairs, `seed=42`) and manifest version `2.1` (uncommitted); **STOP** for `"pairs approved"`.
- **Cautious gate threshold:** Primary candidate = **`floor(min_answerable_dev_top1 - 0.03, 3)`** (`0.788` on current dev). Pre-registered test decision rule inside `eval-answers SPLIT=test`: enable the gate in the demo **only if** offline simulation blocks **zero** answerable test questions **and** **`>= 30%`** of unanswerable test questions. Bare minimum (`0.818493`) is reported as supplementary only.

### 8.5 Faithfulness & Correctness Judge v2
- **Judge reasoning effort:** `medium` for the `judge` role only (token count logged).
- **Faithfulness rubric v2:** `"List EVERY statement of the answer as a separate claim, including definitions, glosses and qualifiers; never omit or rewrite a statement."` Labels: `supported` (stated at same strength), `partial` (only partly stated, OR adds qualifier/entity/detail absent from passage, OR states as fact something hedged with `may`/`might`/`could`/`suggests`), `unsupported`, `contradicted`.
- **Correctness rubric v2:** Score only key facts needed to answer the **QUESTION** (reference as guide): `1.0` = all key facts; `0.5` = some key facts or compatible overlapping value/range; `0.0` = no key fact or contradiction. Do not penalise missing background, interpretation, or extra context.
- **Context modes:** **`passage`** (full text of every cited chunk — **primary**) and **`quote_only`** (verified quote fragments only — **strict supplementary**).
- **`make judge-regression` pass criteria (20 audit rows, `passage` mode):**
  - `cand_197` correctness in `{0.5, 1.0}`;
  - `cand_160` and `cand_215` correctness `== 1.0`;
  - `cand_039`, `cand_085`, `cand_023` each have `>= 1` claim moved from `supported` to `partial` (relative to v1 audit verdicts);
  - `cand_051` gains `>= 2` extra claims (for glosses);
  - at most **2** of the **13** good rows change any claim label or correctness.
  - At most **one** prompt revision allowed if missed; if still missed, stop and report.
- **Uncovered-sentence check (offline):** A sentence is covered if `>= 60%` of its content words appear in some extracted claim. Report uncovered share and penalised faithfulness `(supported + 0.5 * partial) / (claims + uncovered_sentences)` per variant `A`–`D`.
- **Audit sheet v2:** Write `eval/judge_audit_v2.csv` with `reference_answer` and `judge_context` while preserving existing `my_verdict`/`notes` (never overwrite `eval/judge_audit.csv`).
- **Re-judge Variant `A`:** After `judge-regression` passes, re-judge Variant `A`'s non-refusal dev answers **once** under judge v2 (`passage` and `quote_only`) for the `E` vs `A` comparison (earlier `A`/`B`/`C` selection stays as reported).

### 8.6 Post-Hoc Amendment — Judge v2 Regression Decision Rule (2026-12-25)

> **Post-hoc amendment notice:** This amendment is written **after** inspecting the `passage`-mode `judge-regression` output (`docs/results/step5d_judge_regression.md`), and **before** running the 3-row `quote_only` check below. The Judge v2 prompt itself is **not** changed.

The initial `passage`-mode `make judge-regression` run failed 3 problem-row checks (`cand_051`, `cand_085`, `cand_023`) and 10 of 13 good-row checks. Verified root causes:
1. The three missed problem rows had been labelled by the human auditor against the model's **quoted fragments** (`quote_only`), whereas in `passage` mode the flagged phrases (`"within the same"`, `"compensation hypothesis"`, `"regression to the mean"` definition in `cand_051`; `"preclinical"` in `cand_085`; `"understanding"` in `cand_023`) appear verbatim in the full cited passage, so `supported` is correct there.
2. The original good-rows check compared `sorted(old_labels) != sorted(new_labels)`, counting atomic claim splitting, extra `supported` claims, and fixed false `partial` labels as changes.

Amended acceptance criteria (post-hoc):
1. **3-row `quote_only` check:** Run Judge v2 (unchanged prompt, `groq/openai/gpt-oss-120b`, `reasoning_effort="medium"`) in **`quote_only`** mode on `cand_051`, `cand_085`, and `cand_023` only (3 calls). **Pass** if:
   - `cand_051` gains at least **2** claims for the glosses labelled `partial` or `unsupported`; and
   - `cand_085` and `cand_023` each have their offending claim labelled `partial` or `unsupported`.
2. **Passage-mode criteria:** Stay exactly as already run (`cand_197` -> `0.5`, `cand_160` -> `1.0`, `cand_215` -> `1.0`, `cand_039` -> hedge caught as `partial`: all **passed**).
3. **Amended good-rows criterion (offline, recomputed from stored `judge_regression_v2.json`):** A good row **regresses** if a v1 claim (matched to a v2 claim by `>= 60%` content-word overlap) receives a strictly worse label (`supported > partial > unsupported > contradicted`), **or** if `correctness` decreases. At most **2 of the 13** good rows may regress. Improvements, extra `supported` claims, and claim splitting do **not** count as regressions.

**Decision rule:** If both the 3-row `quote_only` check and the amended good-rows check pass, Judge v2 is **accepted as-is** (`passage` primary, `quote_only` supplementary). If either fails, **STOP and report**.
