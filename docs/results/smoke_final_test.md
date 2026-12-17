# Retrieval Evaluation Results — Stage `smoke_final_test` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export) solely for harness verification. Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-17T09:42:41+00:00
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Selection Rule:** Among configs whose paired-bootstrap 95% CI for (config - stage_best_span_mrr) includes 0, pick lowest total p95 latency, then smallest index bytes.
- **Peak Span MRR Config:** `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25`
- **Configs Within Noise (95% CI includes 0):** `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s`, `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25`
- **Selected Winner:** `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` (Span MRR=0.6329, p95 total=0.29 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | `section_256` | `hybrid` | `none` | - | none | `rank_bm25` | 0.559 | 0.796 | 0.850 | 0.957 | 0.650 [0.571, 0.734] | +0.000 [+0.000, +0.000] | 0.682 | 0.611 [0.389, 0.833] | `41b112c1` |
| `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` | `section_512` | `bm25` | `none` | - | none | `bm25s` | 0.538 | 0.796 | 0.871 | 0.957 | 0.633 [0.558, 0.715] | -0.017 [-0.077, +0.049] | 0.665 | 0.556 [0.333, 0.778] | `b15111a0` |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25` | `section_512` | `bm25` | `none` | - | none | `rank_bm25` | 0.559 | 0.839 | 0.860 | 0.979 | 0.659 [0.582, 0.743] | +0.009 [-0.058, +0.078] | 0.689 | 0.667 [0.444, 0.889] | `4b5d471c` |

## Noise-Aware Selection Trace

| Config ID | Span MRR | Diff vs Stage Best [95% CI] | Within Noise | Total p95 (ms) | Index Size (MiB) | Pick |
|---|---:|---|---|---:|---:|---|
| `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 0.6503 | -0.0090 [-0.0782, +0.0577] | yes | 184.19 | 75.42 | - |
| `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` | 0.6329 | -0.0264 [-0.0668, +0.0157] | yes | 0.29 | 54.90 | **WINNER** |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25` | 0.6593 | +0.0000 [+0.0000, +0.0000] | yes | 73.02 | 54.90 | runner-up |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 7.85 / 9.90 | 1.15 / 1.40 | 116.66 / 173.34 | 0.06 / 0.07 | 0.00 / 0.00 | 126.20 / 184.19 | 1750.00 / 2615.63 |
| `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` | 0.00 / 0.00 | 0.00 / 0.00 | 0.20 / 0.29 | 0.00 / 0.00 | 0.00 / 0.00 | 0.21 / 0.29 | 0.00 / 0.00 |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25` | 0.00 / 0.00 | 0.00 / 0.00 | 48.96 / 73.01 | 0.00 / 0.00 | 0.00 / 0.00 | 48.97 / 73.02 | 46.88 / 78.12 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s`):** p50=0.00 ms, p95=0.00 ms CPU-time/query (~0.0 single-vCPU queries/s at p50).

## BM25 Backend Comparison (`rank_bm25` vs `bm25s`)

| Chunker | Mode | `rank_bm25` p50 / p95 (ms) | `bm25s` p50 / p95 (ms) | Overlap@10 | Jaccard@10 | Top-1 Exact | Spearman (shared) |
|---|---|---|---|---|---|---|---|
| `section_512` | `bm25` | 48.96 / 73.01 | 0.20 / 0.29 | 0.814 | 0.704 | 0.796 | 0.617 |
