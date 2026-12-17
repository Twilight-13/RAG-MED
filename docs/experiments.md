# Retrieval Evaluation Protocol & Experiment Plan (`evidence-desk`)

> **Scope:** Step 4/4b evaluates **retrieval quality and latency only**. Experiment runs never call an answer-generation LLM; only offline corpus-prep utilities (`make eval-paraphrase`) rewrite/verify benchmark questions.

---

## 1. Datasets, Provenance & Freeze Discipline

- **Corpus Binding:** All runs assert `assert_corpus_matches()` against [corpus_manifest.json](file:///d:/My%20Projects/Portfolio%20Project%201/data/medical/corpus_manifest.json) (`corpus_sha256`: `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`, 400 CC BY / CC0 documents).
- **Development vs. Held-Out Test Splits:**
  - Staged selection (`make run-stages`) runs over `eval/dev.jsonl` only (~20 answerable rows + stratified `unanswerable_ood`, `unanswerable_hard`, and `advice_seeking` rows).
  - `make run-final-test` executes `eval/test.jsonl` **once only** for three configurations: the baseline (`section_256` + `hybrid` + `BAAI/bge-small-en-v1.5`), the selected best configuration from `configs/experiments/selected.yaml`, and the stage runner-up. It writes `eval/final_test.lock.json` recording the SHA-256 of `eval/test.jsonl` and refuses re-execution unless `--force` is explicitly passed (logged cleanly).
  - **Paraphrase Robustness (`make eval-paraphrase`):** Evaluates the baseline, selected winner, and runner-up side by side on `eval/dev_paraphrased.jsonl` / `eval/test_paraphrased.jsonl` (pinned `gemini-3.5-flash-lite` rewrite avoiding rare evidence words + pinned `groq/qwen/qwen3.8-27b` answerability verification, preserving original `gold_spans + extra_gold_spans`).
- **Smoke Set (`eval/smoke.jsonl`):**
  - Exported from answerable rows in `eval/candidates.jsonl` via `make eval-smoke-export` strictly for plumbing verification (`make run-stages SMOKE=1` / `python -m evidence_desk run-stages --smoke`, `make run-final-test SMOKE=1`).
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

## 3. Noise-Aware Stage Selection Rule & Trimmed Grid

### Selection Rule (Applied at Every Stage)
1. Identify the stage's peak configuration by mean `dev` **Span MRR** (`best_mrr_config`).
2. Compute the `1000`-resample paired-bootstrap **95% CI** for `Span_MRR(config) - Span_MRR(best_mrr_config)` for every configuration in the stage (`ci_low`, `ci_high`).
3. Collect all configurations whose paired Span-MRR difference 95% CI **includes `0`** (`ci_low <= 0.0 <= ci_high` — statistically indistinguishable within bootstrap noise on small `n`).
4. Among those within-noise configurations, select the one with the **lowest total `p95` latency (ms)**, breaking further ties by the **smallest on-disk index footprint** (`file_sizes_bytes.total_bytes`).
5. Every stage report explicitly logs this rule, lists all configurations within noise of `best_mrr_config`, and names the final selected winner and runner-up.

### Config ID Naming Convention
Every `config_id` explicitly encodes:
`<chunker>__<embed_short>__<mode>__<reranker_short>__pool<rerank_pool_k|_none>__cap<per_doc_cap|_none>__<bm25_backend>`

### Trimmed Experiment Stages (`make run-stages`)
- **Stage A — Chunking Sweep (`BAAI/bge-small-en-v1.5`):**
  Evaluate all five chunking configurations (`section_256`, `fixed_256`, `section_512`, `fixed_512`, `section_256_noheader`) across `dense` and `hybrid` (`rank_bm25`, `per_doc_cap=none`). Built via `make build-all-indexes` (skips indexes whose `corpus_sha256` and `model_name` already match).
- **Stage B Pre-Stage — Reranker Selection (on Stage A Winner):**
  Compare `Xenova/ms-marco-MiniLM-L-6-v2` (`0.08 GB`) vs. `jinaai/jina-reranker-v1-tiny-en` (`0.13 GB`) using `hybrid+rerank` with `rerank_pool_k=30` and `per_doc_cap=none`; pass the selected reranker into Stage B.
- **Stage B — Retrieval Variants (on Stage A Winner):**
  - Base & lexical backends: `dense`, `bm25` (`rank_bm25`), `bm25` (`bm25s`), `hybrid` (`rank_bm25`), `hybrid` (`bm25s`).
  - `per_doc_cap` in `{none, 2}` on `hybrid`.
  - Cross-encoder `hybrid+rerank` with the Stage B Pre-Stage winner across `rerank_pool_k` in `{10, 20, 30}` and `per_doc_cap` in `{none, 2}` (plus `dense+rerank` at `rerank_pool_k=30`, `per_doc_cap=none`).
  - **BM25 Tokenization Parity & Differences:** Both `rank_bm25` and `bm25s` share the exact `tokenize_bm25()` output (`[a-z0-9]+`, lowercase, no extra stopword removal, no stemming). Both use Robertson IDF (`ln((N - df + 0.5) / (df + 0.5))`, `k1=1.5`, `b=0.75`) via `bm25s(..., method="robertson")` (falling back to `"lucene"` only on tiny 1–2 document test fixtures where Robertson IDF clamps non-positive). Remaining numerical differences: for very frequent terms (`df > N/2`), `bm25s` clamps negative IDF at `0.0` (`ln(1)`), whereas `rank_bm25`'s `BM25Okapi` applies an `epsilon * avg_idf` floor (`0.25 * avg_idf`); `bm25s` also stores scores in sparse `float32` vs. `rank_bm25` `float64`. Stage B reports top-10 `Overlap@10`, `Jaccard@10`, `Top-1 Exact`, and `Spearman` rank agreement alongside latency before/after.
- **Stage C — Embedding Sweep (on Stage B Winner's Chunker & Retrieval Settings):**
  Compares **`BAAI/bge-small-en-v1.5`** and **`sentence-transformers/all-MiniLM-L6-v2`** by default; includes **`BAAI/bge-base-en-v1.5`** only when `--include-base` is passed. Records quality metrics and index embedding throughput (`chunks/s`, `tokens/s`).

---

## 4. Methodological Limitations

- **Vocabulary overlap bias, small sample size, and CI-based decisions:** LLM-written evaluation questions frequently share terminology and phrasing with their source passages, which favours exact lexical matching (`BM25` and `hybrid` RRF) over purely semantic paraphrase retrieval (addressed explicitly via `make eval-paraphrase`). Because `n` is small (~20 answerable `dev` questions), small mean differences (< ~10 points) lie well within sampling variance; **confidence intervals decide stage winners, not raw point estimates**.

---

## 5. Experiment Tracking & Artifacts

- **MLflow local file store:** `mlruns/` (gitignored), inspectable via `make mlflow-ui` (`MLFLOW_ALLOW_FILE_STORE=true`). Each `(stage, config, split)` logs parameters, metrics, bootstrap CIs, latencies, CPU time, per-question CSV (`retrieved_chunk_ids`, `first_span_hit_rank`, scores), and config YAML.
- **Static committed results:** `docs/results/<stage>.md`, `docs/results/results.json`, and the winning `configs/experiments/selected.yaml` capture reproducible findings directly in git.
