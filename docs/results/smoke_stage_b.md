# Retrieval Evaluation Results — Stage `smoke_stage_b` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export; smoke copy used as paraphrased set purely to exercise the dual-set path). Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-23T04:59:34+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Paraphrased Eval SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25`, `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Reranker Gate Failed:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s`
- **Configs Within Noise (Both Sets):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` (Orig Span MRR=0.6751, p95 total=1773.08 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_512` | `dense` | `none` | - | none | `bm25s` | 0.301 | 0.677 | 0.806 | 0.957 | 0.457 [0.381, 0.536] | -0.145 [-0.205, -0.091] | 0.524 | 0.833 [0.611, 1.000] | `09a8b5c8` |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | ablation | `section_512` | `bm25` | `none` | - | none | `rank_bm25` | 0.559 | 0.839 | 0.860 | 0.979 | 0.659 [0.582, 0.743] | +0.058 [-0.009, +0.127] | 0.689 | 0.667 [0.444, 0.889] | `c9c306a9` |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | ablation | `section_512` | `bm25` | `none` | - | none | `bm25s` | 0.538 | 0.796 | 0.871 | 0.957 | 0.633 [0.558, 0.715] | +0.031 [-0.031, +0.094] | 0.665 | 0.556 [0.333, 0.778] | `52661f20` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | ablation | `section_512` | `hybrid` | `none` | - | none | `rank_bm25` | 0.473 | 0.763 | 0.882 | 0.989 | 0.606 [0.526, 0.686] | +0.005 [-0.017, +0.024] | 0.652 | 0.667 [0.444, 0.889] | `4b35c452` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | ablation | `section_512` | `hybrid` | `none` | - | 2 | `rank_bm25` | 0.473 | 0.688 | 0.742 | 0.989 | 0.575 [0.485, 0.664] | -0.026 [-0.053, -0.001] | 0.596 | 0.833 [0.665, 1.000] | `c6666e31` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.484 | 0.753 | 0.817 | 0.979 | 0.602 [0.521, 0.683] | +0.000 [+0.000, +0.000] | 0.639 | 0.667 [0.444, 0.889] | `bdb4bbc6` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | yes | `section_512` | `hybrid` | `none` | - | 2 | `bm25s` | 0.484 | 0.677 | 0.699 | 0.979 | 0.573 [0.483, 0.661] | -0.029 [-0.048, -0.012] | 0.581 | 0.778 [0.556, 0.944] | `5fc1b255` |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | ablation | `section_512` | `dense+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `bm25s` | 0.591 | 0.774 | 0.839 | 0.979 | 0.660 [0.576, 0.745] | +0.058 [-0.011, +0.128] | 0.679 | 0.722 [0.500, 0.944] | `d318615b` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 10 | none | `bm25s` | 0.581 | 0.785 | 0.817 | 0.979 | 0.656 [0.573, 0.741] | +0.054 [-0.012, +0.122] | 0.681 | 0.667 [0.444, 0.889] | `a97a3868` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 20 | none | `bm25s` | 0.591 | 0.806 | 0.871 | 1.000 | 0.675 [0.598, 0.756] | +0.074 [+0.002, +0.147] | 0.699 | 0.778 [0.556, 0.944] | `c127cff1` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `bm25s` | 0.602 | 0.785 | 0.892 | 1.000 | 0.684 [0.604, 0.764] | +0.082 [+0.009, +0.159] | 0.706 | 0.778 [0.556, 0.944] | `9c9c6635` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 2 | `bm25s` | 0.602 | 0.731 | 0.763 | 1.000 | 0.659 [0.573, 0.748] | +0.058 [-0.020, +0.140] | 0.657 | 0.833 [0.665, 1.000] | `c7be5d5c` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.4569 | 0.4569 | 0.4569 | -0.2270 [-0.3120, -0.1451] | -0.2270 [-0.3120, -0.1451] | no | n/a | no | 11.36 | 54.90 | - |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | ablation | 0.6593 | 0.6593 | 0.6593 | -0.0246 [-0.0859, +0.0422] | -0.0246 [-0.0859, +0.0422] | yes | n/a | no | 72.92 | 54.90 | - |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | ablation | 0.6329 | 0.6329 | 0.6329 | -0.0510 [-0.1170, +0.0144] | -0.0510 [-0.1170, +0.0144] | yes | n/a | no | 0.38 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | ablation | 0.6062 | 0.6062 | 0.6062 | -0.0777 [-0.1557, -0.0050] | -0.0777 [-0.1557, -0.0050] | no | n/a | no | 100.68 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | ablation | 0.5751 | 0.5751 | 0.5751 | -0.1088 [-0.1903, -0.0347] | -0.1088 [-0.1903, -0.0347] | no | n/a | no | 104.58 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6015 | 0.6015 | 0.6015 | -0.0824 [-0.1589, -0.0095] | -0.0824 [-0.1589, -0.0095] | no | pass | no | 13.56 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | selectable | 0.5726 | 0.5726 | 0.5726 | -0.1113 [-0.1952, -0.0362] | -0.1113 [-0.1952, -0.0362] | no | pass | no | 13.70 | 54.90 | - |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | ablation | 0.6596 | 0.6596 | 0.6596 | -0.0243 [-0.0656, +0.0050] | -0.0243 [-0.0656, +0.0050] | yes | n/a | no | 2596.74 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | selectable | 0.6556 | 0.6556 | 0.6556 | -0.0283 [-0.0675, -0.0009] | -0.0283 [-0.0675, -0.0009] | no | FAIL | no | 1165.10 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | selectable | 0.6751 | 0.6751 | 0.6751 | -0.0088 [-0.0331, +0.0046] | -0.0088 [-0.0331, +0.0046] | yes | pass | yes | 1773.08 | 54.90 | **WINNER** |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | selectable | 0.6839 | 0.6839 | 0.6839 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | no | 2654.51 | 54.90 | runner-up |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | selectable | 0.6592 | 0.6592 | 0.6592 | -0.0248 [-0.0385, -0.0117] | -0.0248 [-0.0385, -0.0117] | no | FAIL | no | 2356.70 | 54.90 | - |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 8.26 / 10.58 | 0.77 / 0.91 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 9.02 / 11.36 | 218.75 / 218.75 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | 0.00 / 0.00 | 0.00 / 0.00 | 47.66 / 72.91 | 0.00 / 0.00 | 0.00 / 0.00 | 47.67 / 72.92 | 46.88 / 78.12 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | 0.00 / 0.00 | 0.00 / 0.00 | 0.26 / 0.38 | 0.00 / 0.00 | 0.00 / 0.00 | 0.26 / 0.38 | n/a (below timer resolution) / n/a (below timer resolution) |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | 8.33 / 10.02 | 0.76 / 0.90 | 62.83 / 90.11 | 0.05 / 0.06 | 0.00 / 0.00 | 72.12 / 100.68 | 1078.12 / 1506.25 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | 8.26 / 10.35 | 0.75 / 0.90 | 63.12 / 93.93 | 0.06 / 0.07 | 0.00 / 0.00 | 72.12 / 104.58 | 1078.12 / 1471.87 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 8.90 / 11.75 | 0.76 / 0.86 | 0.86 / 1.24 | 0.06 / 0.07 | 0.00 / 0.00 | 10.64 / 13.56 | 218.75 / 218.75 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | 9.45 / 11.64 | 0.84 / 1.00 | 0.95 / 1.25 | 0.07 / 0.07 | 0.00 / 0.00 | 11.27 / 13.70 | 218.75 / 218.75 |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 57.55 / 116.24 | 1.12 / 19.55 | 0.00 / 0.00 | 0.00 / 0.00 | 2266.40 / 2521.18 | 2327.40 / 2596.74 | 34625.00 / 37831.25 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | 60.54 / 93.41 | 1.23 / 3.20 | 1.51 / 5.10 | 0.06 / 1.23 | 975.36 / 1089.80 | 1039.29 / 1165.10 | 17656.25 / 18565.63 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | 57.92 / 84.67 | 1.23 / 3.15 | 1.26 / 4.79 | 0.06 / 1.09 | 1642.16 / 1706.18 | 1707.69 / 1773.08 | 26703.12 / 27725.00 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 55.50 / 101.78 | 1.32 / 3.73 | 1.21 / 4.98 | 0.07 / 1.16 | 2378.79 / 2561.60 | 2443.75 / 2654.51 | 36187.50 / 37771.87 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | 45.23 / 75.02 | 0.88 / 2.83 | 0.73 / 3.47 | 0.05 / 0.18 | 2185.26 / 2300.45 | 2230.25 / 2356.70 | 34531.25 / 36087.50 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`):** p50=26703.12, p95=27725.00 (~0.0 single-vCPU queries/s at p50).

## Reranking Latency Cost by `rerank_pool_k`

| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |
|---|---|---|---:|---|---|---:|
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | `dense` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 2266.40 / 2521.18 | +2318.38 / +2585.37 | 2596.74 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 10 | 975.36 / 1089.80 | +1028.65 / +1151.54 | 1165.10 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 20 | 1642.16 / 1706.18 | +1697.05 / +1759.52 | 1773.08 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 2378.79 / 2561.60 | +2433.11 / +2640.95 | 2654.51 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 2185.26 / 2300.45 | +2218.98 / +2343.00 | 2356.70 |

## BM25 Backend Comparison (`rank_bm25` vs `bm25s`)

| Chunker | Mode | `rank_bm25` p50 / p95 (ms) | `bm25s` p50 / p95 (ms) | Overlap@10 | Jaccard@10 | Top-1 Exact | Spearman (shared) |
|---|---|---|---|---|---|---|---|
| `section_512` | `bm25` | 47.66 / 72.91 | 0.26 / 0.38 | 0.814 | 0.704 | 0.796 | 0.617 |
| `section_512` | `hybrid` | 72.12 / 100.68 | 10.64 / 13.56 | 0.890 | 0.817 | 0.892 | 0.827 |
| `section_512` | `hybrid` | 72.12 / 104.58 | 11.27 / 13.70 | 0.791 | 0.682 | 0.892 | 0.796 |

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.806 | 0.806 | 0.457 [0.381, 0.536] | 0.457 [0.381, 0.536] | +0.0000 | 0.524 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | 0.860 | 0.860 | 0.659 [0.582, 0.743] | 0.659 [0.582, 0.743] | +0.0000 | 0.689 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | 0.871 | 0.871 | 0.633 [0.558, 0.715] | 0.633 [0.558, 0.715] | +0.0000 | 0.665 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | 0.882 | 0.882 | 0.606 [0.526, 0.686] | 0.606 [0.526, 0.686] | +0.0000 | 0.652 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | 0.742 | 0.742 | 0.575 [0.485, 0.664] | 0.575 [0.485, 0.664] | +0.0000 | 0.596 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.817 | 0.817 | 0.602 [0.521, 0.683] | 0.602 [0.521, 0.683] | +0.0000 | 0.639 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | 0.699 | 0.699 | 0.573 [0.483, 0.661] | 0.573 [0.483, 0.661] | +0.0000 | 0.581 |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 0.839 | 0.839 | 0.660 [0.576, 0.745] | 0.660 [0.576, 0.745] | +0.0000 | 0.679 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | 0.817 | 0.817 | 0.656 [0.573, 0.741] | 0.656 [0.573, 0.741] | +0.0000 | 0.681 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | 0.871 | 0.871 | 0.675 [0.598, 0.756] | 0.675 [0.598, 0.756] | +0.0000 | 0.699 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 0.892 | 0.892 | 0.684 [0.604, 0.764] | 0.684 [0.604, 0.764] | +0.0000 | 0.706 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | 0.763 | 0.763 | 0.659 [0.573, 0.748] | 0.659 [0.573, 0.748] | +0.0000 | 0.657 |
