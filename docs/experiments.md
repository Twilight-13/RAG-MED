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
