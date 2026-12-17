# Retrieval Evaluation Results — Stage `smoke_stage_b` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export) solely for harness verification. Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-17T09:42:02+00:00
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Selection Rule:** Among configs whose paired-bootstrap 95% CI for (config - stage_best_span_mrr) includes 0, pick lowest total p95 latency, then smallest index bytes.
- **Peak Span MRR Config:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25`
- **Configs Within Noise (95% CI includes 0):** `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25`
- **Selected Winner:** `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__bm25s` (Span MRR=0.6329, p95 total=0.35 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | `section_512` | `dense` | `none` | - | none | `rank_bm25` | 0.301 | 0.677 | 0.806 | 0.957 | 0.457 [0.381, 0.536] | -0.149 [-0.209, -0.097] | 0.524 | 0.833 [0.611, 1.000] | `d0ec6636` |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25` | `section_512` | `bm25` | `none` | - | none | `rank_bm25` | 0.559 | 0.839 | 0.860 | 0.979 | 0.659 [0.582, 0.743] | +0.053 [-0.010, +0.122] | 0.689 | 0.667 [0.444, 0.889] | `814ea881` |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__bm25s` | `section_512` | `bm25` | `none` | - | none | `bm25s` | 0.538 | 0.796 | 0.871 | 0.957 | 0.633 [0.558, 0.715] | +0.027 [-0.036, +0.094] | 0.665 | 0.556 [0.333, 0.778] | `21e83b31` |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | `section_512` | `hybrid` | `none` | - | none | `rank_bm25` | 0.473 | 0.763 | 0.882 | 0.989 | 0.606 [0.526, 0.686] | +0.000 [+0.000, +0.000] | 0.652 | 0.667 [0.444, 0.889] | `9f774e17` |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap2__rank_bm25` | `section_512` | `hybrid` | `none` | - | 2 | `rank_bm25` | 0.473 | 0.688 | 0.742 | 0.989 | 0.575 [0.485, 0.664] | -0.031 [-0.050, -0.013] | 0.596 | 0.833 [0.665, 1.000] | `6ac9dadb` |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__bm25s` | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.484 | 0.753 | 0.817 | 0.979 | 0.602 [0.521, 0.683] | -0.005 [-0.024, +0.017] | 0.639 | 0.667 [0.444, 0.889] | `8bd64800` |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap2__bm25s` | `section_512` | `hybrid` | `none` | - | 2 | `bm25s` | 0.484 | 0.677 | 0.699 | 0.979 | 0.573 [0.483, 0.661] | -0.034 [-0.058, -0.007] | 0.581 | 0.778 [0.556, 0.944] | `5d97be19` |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | `section_512` | `dense+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `rank_bm25` | 0.591 | 0.774 | 0.839 | 0.979 | 0.660 [0.576, 0.745] | +0.053 [-0.015, +0.124] | 0.679 | 0.722 [0.500, 0.944] | `4febd8d4` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__rank_bm25` | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 10 | none | `rank_bm25` | 0.581 | 0.817 | 0.882 | 0.989 | 0.673 [0.593, 0.751] | +0.066 [+0.000, +0.136] | 0.700 | 0.667 [0.444, 0.889] | `b36b4450` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__rank_bm25` | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 20 | none | `rank_bm25` | 0.591 | 0.796 | 0.882 | 1.000 | 0.675 [0.599, 0.756] | +0.068 [-0.001, +0.141] | 0.703 | 0.778 [0.556, 0.944] | `9f7affbb` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `rank_bm25` | 0.602 | 0.785 | 0.892 | 1.000 | 0.683 [0.604, 0.763] | +0.076 [+0.003, +0.154] | 0.705 | 0.778 [0.556, 0.944] | `7d4d3271` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__rank_bm25` | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 2 | `rank_bm25` | 0.602 | 0.720 | 0.774 | 1.000 | 0.658 [0.573, 0.748] | +0.052 [-0.024, +0.133] | 0.658 | 0.833 [0.665, 1.000] | `70d74592` |

## Noise-Aware Selection Trace

| Config ID | Span MRR | Diff vs Stage Best [95% CI] | Within Noise | Total p95 (ms) | Index Size (MiB) | Pick |
|---|---:|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 0.4569 | -0.2258 [-0.3126, -0.1432] | no | 9.92 | 54.90 | - |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25` | 0.6593 | -0.0233 [-0.0863, +0.0439] | yes | 72.73 | 54.90 | runner-up |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__bm25s` | 0.6329 | -0.0498 [-0.1165, +0.0176] | yes | 0.35 | 54.90 | **WINNER** |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 0.6062 | -0.0765 [-0.1538, -0.0032] | no | 113.28 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap2__rank_bm25` | 0.5751 | -0.1076 [-0.1900, -0.0337] | no | 108.80 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__bm25s` | 0.6015 | -0.0811 [-0.1588, -0.0080] | no | 12.04 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap2__bm25s` | 0.5726 | -0.1100 [-0.1946, -0.0346] | no | 11.91 | 54.90 | - |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | 0.6596 | -0.0231 [-0.0624, +0.0057] | yes | 1981.14 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__rank_bm25` | 0.6726 | -0.0101 [-0.0486, +0.0148] | yes | 1009.32 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__rank_bm25` | 0.6746 | -0.0081 [-0.0325, +0.0060] | yes | 1490.86 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | 0.6827 | +0.0000 [+0.0000, +0.0000] | yes | 2036.57 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__rank_bm25` | 0.6583 | -0.0243 [-0.0388, -0.0105] | no | 2039.42 | 54.90 | - |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 7.32 / 9.14 | 0.70 / 0.85 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.00 / 9.92 | 156.25 / 218.75 |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__rank_bm25` | 0.00 / 0.00 | 0.00 / 0.00 | 53.61 / 72.72 | 0.00 / 0.00 | 0.00 / 0.00 | 53.62 / 72.73 | 46.88 / 93.75 |
| `section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__bm25s` | 0.00 / 0.00 | 0.00 / 0.00 | 0.24 / 0.35 | 0.00 / 0.00 | 0.00 / 0.00 | 0.24 / 0.35 | 0.00 / 0.00 |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 8.48 / 10.77 | 0.79 / 0.93 | 71.03 / 102.93 | 0.06 / 0.07 | 0.00 / 0.00 | 80.34 / 113.28 | 1093.75 / 1531.25 |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap2__rank_bm25` | 8.13 / 10.71 | 0.77 / 0.89 | 64.63 / 97.47 | 0.06 / 0.07 | 0.00 / 0.00 | 73.88 / 108.80 | 1078.12 / 1521.87 |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__bm25s` | 8.22 / 10.42 | 0.73 / 0.83 | 0.58 / 0.92 | 0.05 / 0.06 | 0.00 / 0.00 | 9.52 / 12.04 | 203.12 / 218.75 |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap2__bm25s` | 8.57 / 10.05 | 0.80 / 0.93 | 0.59 / 0.87 | 0.05 / 0.06 | 0.00 / 0.00 | 10.06 / 11.91 | 218.75 / 218.75 |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | 25.22 / 77.56 | 0.80 / 7.25 | 0.00 / 0.00 | 0.00 / 0.00 | 1836.26 / 1944.21 | 1867.82 / 1981.14 | 29203.12 / 30856.25 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__rank_bm25` | 21.94 / 77.63 | 0.84 / 7.45 | 106.50 / 170.23 | 0.06 / 0.07 | 769.39 / 845.12 | 913.55 / 1009.32 | 16312.50 / 17784.37 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__rank_bm25` | 27.63 / 79.25 | 0.81 / 7.09 | 109.10 / 159.55 | 0.06 / 0.07 | 1262.33 / 1322.09 | 1403.97 / 1490.86 | 22953.12 / 24306.25 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | 23.91 / 72.37 | 0.82 / 7.98 | 108.85 / 158.56 | 0.06 / 0.08 | 1800.20 / 1865.65 | 1932.14 / 2036.57 | 30203.12 / 31615.62 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__rank_bm25` | 28.13 / 78.25 | 0.82 / 8.34 | 108.27 / 164.96 | 0.06 / 0.07 | 1794.78 / 1888.39 | 1941.04 / 2039.42 | 30343.75 / 31781.25 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__bm25__none__pool_none__cap_none__bm25s`):** p50=0.00 ms, p95=0.00 ms CPU-time/query (~0.0 single-vCPU queries/s at p50).

## Reranking Latency Cost by `rerank_pool_k`

| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |
|---|---|---|---:|---|---|---:|
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | `dense` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1836.26 / 1944.21 | +1859.82 / +1971.22 | 1981.14 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__rank_bm25` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 10 | 769.39 / 845.12 | +833.21 / +896.04 | 1009.32 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__rank_bm25` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 20 | 1262.33 / 1322.09 | +1323.63 / +1377.58 | 1490.86 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1800.20 / 1865.65 | +1851.80 / +1923.29 | 2036.57 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__rank_bm25` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1794.78 / 1888.39 | +1867.16 / +1930.62 | 2039.42 |

## BM25 Backend Comparison (`rank_bm25` vs `bm25s`)

| Chunker | Mode | `rank_bm25` p50 / p95 (ms) | `bm25s` p50 / p95 (ms) | Overlap@10 | Jaccard@10 | Top-1 Exact | Spearman (shared) |
|---|---|---|---|---|---|---|---|
| `section_512` | `bm25` | 53.61 / 72.72 | 0.24 / 0.35 | 0.814 | 0.704 | 0.796 | 0.617 |
| `section_512` | `hybrid` | 80.34 / 113.28 | 9.52 / 12.04 | 0.890 | 0.817 | 0.892 | 0.827 |
| `section_512` | `hybrid` | 73.88 / 108.80 | 10.06 / 11.91 | 0.791 | 0.682 | 0.892 | 0.796 |
