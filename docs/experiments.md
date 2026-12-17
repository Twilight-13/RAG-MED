# Retrieval Evaluation Protocol & Experiment Plan (`evidence-desk`)

> **Scope:** Step 4 evaluates **retrieval quality and latency only**. No LLM generation, agent calls, API endpoints, or UI are executed during retrieval experiments.

---

## 1. Datasets, Provenance & Freeze Discipline

- **Corpus Binding:** All runs assert `assert_corpus_matches()` against [corpus_manifest.json](file:///d:/My%20Projects/Portfolio%20Project%201/data/medical/corpus_manifest.json) (`corpus_sha256`: `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`, 400 CC BY / CC0 documents).
- **Development vs. Held-Out Test Splits:**
  - Development tuning and selection use `eval/dev.jsonl` only (~20 answerable rows + stratified `unanswerable_ood`, `unanswerable_hard`, and `advice_seeking` rows).
  - **Small-sample caution:** Because `n` is small (~20 answerable dev items), differences under ~10 points fall within bootstrap noise and are interpreted alongside 95% confidence intervals and latency.
  - `eval/test.jsonl` is run **once only** after Stage A–C selection for three configurations: the baseline (`section_256` hybrid with `BAAI/bge-small-en-v1.5`), the selected best configuration, and one runner-up.
- **Smoke Set (`eval/smoke.jsonl`):**
  - Exported from answerable rows in `eval/candidates.jsonl` via `make eval-smoke-export` strictly for offline/local **harness engineering verification** before human review completes `dev.jsonl` / `test.jsonl`.
  - Every smoke table, Markdown report, JSON artifact, and MLflow run is explicitly stamped **`SMOKE - harness check only`** and must never be cited as scientific/benchmark findings.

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
| Bootstrap 95% CIs | `1000` paired bootstrap resamples (`seed=42`) yielding `[2.5, 97.5]` percentile CIs per metric and paired difference `(config - baseline)` mean + 95% CI vs. `section_256` hybrid (`BAAI/bge-small-en-v1.5`). |
| Stage Latency (`p50`/`p95` ms) | Warm-model, uncached query runs recording per-stage wall clock (`embed`, `dense`, `bm25`, `fusion`, `rerank`, `total`). |

### Non-Answerable & Advice Rows
For `unanswerable_adjacent` (`unanswerable_ood`, `unanswerable_hard`) and `advice_seeking` rows, **no hit/MRR/nDCG metrics are computed**. The harness records only `top1_dense_cosine` and the active config's `topk_scores` list per item for Step 5/6 refusal-threshold calibration.

---

## 3. Staged Experiment Protocol

- **Selection Rule:** At each stage, rank configurations on `dev` **Span MRR** (higher wins); break ties by lower **total p95 latency (ms)**, then simpler pipeline / lower resource cost.
- **Pool Constants:** `top_k = 10`, `fusion_pool_k = 30`, `rerank_pool_k = 30`, RRF `rrf_k = 60`.

### Stage A — Chunking Strategy Sweep (`BAAI/bge-small-en-v1.5`)
Evaluate all five chunking configurations (`configs/chunking/*.yaml`) across `dense` and `hybrid`:
1. `section_256` (`section`, `max_tokens=256`, `overlap=32`, `prepend_header=true`) — **baseline** (`hybrid` is baseline reference)
2. `fixed_256` (`fixed`, `max_tokens=256`, `overlap=32`, `prepend_header=true`)
3. `section_512` (`section`, `max_tokens=512`, `overlap=64`, `prepend_header=true`)
4. `fixed_512` (`fixed`, `max_tokens=512`, `overlap=64`, `prepend_header=true`)
5. `section_256_noheader` (`section`, `max_tokens=256`, `overlap=32`, `prepend_header=false`)

Built cleanly via `make build-all-indexes` (skips any index whose `manifest.json` `corpus_sha256` and `model_name` already match).

### Stage B — Retrieval Mode, Cross-Encoder Reranking, `per_doc_cap`, & BM25 Backend (Best Chunker Only)
Hold the Stage A winning chunker + `BAAI/bge-small-en-v1.5` fixed and evaluate:
1. **Modes:** `dense`, `bm25`, `hybrid`, `dense+rerank`, `hybrid+rerank`.
2. **Cross-encoder rerankers (`fastembed` `TextCrossEncoder`, top-30 -> top-10):**
   - `Xenova/ms-marco-MiniLM-L-6-v2` (`0.08 GB` ONNX, 6-layer MiniLM)
   - `jinaai/jina-reranker-v1-tiny-en` (`0.13 GB` ONNX, tiny 8K-ctx Jina reranker)
3. **`per_doc_cap` on final top-10:** `none`, `1`, `2`, `3`.
4. **BM25 backend comparison:** `rank-bm25` (`BM25Okapi`) vs. `bm25s` (eager sparse scoring), reporting query latency before/after and top-10 rank agreement (`overlap@10` and rank correlation).

### Stage C — Embedding Model Sweep (Best Stage B Configuration Only)
Compare three `fastembed`-supported dense encoders on the Stage B winning chunker + retrieval mode, recording quality metrics plus indexing throughput (`chunks/s` and `tokens/s`):
1. `BAAI/bge-small-en-v1.5` (`384` dims, `0.067 GB`, BGE query prefix)
2. `sentence-transformers/all-MiniLM-L6-v2` (`384` dims, `0.090 GB`, no prefix)
3. `BAAI/bge-base-en-v1.5` (`768` dims, `0.210 GB`, BGE query prefix)

### Stage Final — Held-Out Test Run (`eval/test.jsonl`, Executed Once)
Run once on `eval/test.jsonl` for:
1. **Baseline:** `section_256` + `hybrid` + `BAAI/bge-small-en-v1.5`
2. **Best config:** Stage A/B/C winner
3. **Runner-up:** Second-ranked Stage B/C configuration

---

## 4. Experiment Tracking & Artifacts

- **MLflow local file store:** `mlruns/` (gitignored), inspectable via `make mlflow-ui`. Each `(stage, config, split)` logs full parameters, metrics + bootstrap CIs + latencies, per-question results CSV (`retrieved_chunk_ids`, `first_span_hit_rank`, scores), and resolved config YAML.
- **Static committed results:** `docs/results/<stage>.md` and `docs/results/results.json` mirror all stage tables cleanly without requiring MLflow UI.
