> **DISCARDED (v1 paraphrase instrument defect):** Superseded - v1 paraphrases substituted archaic/non-standard medical terms (e.g., 'shaking palsy', 'stool microbiota transfer'), altering meaning. Excluded from summary tables.

# Retrieval Evaluation Results — Stage `stage_b` (`dev`)

- **Generated:** 2026-12-24T08:36:10+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `59153913cb4f0f33683ee414464ef7f3180cce3de2d6c071b9f4fb4020b1f3d0`
- **Paraphrased Eval SHA-256:** `b435b2919bd452aeaad23961efff5a9b910d310cfb7c090d94bbb5ff9298dce1`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Answerable Queries:** `22` | **Non-Answerable/Advice Queries:** `8` | **Pooled Extra Spans (`yes` / `partial`):** `26` / `58`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25`, `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Reranker Gate Failed:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s`
- **Configs Within Noise (Both Sets):** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` (Orig Span MRR=0.7338, p95 total=15.46 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_512` | `dense` | `none` | - | none | `bm25s` | 0.455 | 0.909 | 1.000 | 1.000 | 0.654 [0.505, 0.791] | -0.080 [-0.251, +0.067] | 0.670 | 1.000 [1.000, 1.000] | `9c5b3089` |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | ablation | `section_512` | `bm25` | `none` | - | none | `rank_bm25` | 0.636 | 0.773 | 0.818 | 1.000 | 0.675 [0.503, 0.843] | -0.059 [-0.161, +0.030] | 0.711 | 1.000 [1.000, 1.000] | `a7315a9c` |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | ablation | `section_512` | `bm25` | `none` | - | none | `bm25s` | 0.591 | 0.773 | 0.864 | 1.000 | 0.649 [0.475, 0.826] | -0.085 [-0.201, +0.012] | 0.699 | 1.000 [1.000, 1.000] | `c2eec25b` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | ablation | `section_512` | `hybrid` | `none` | - | none | `rank_bm25` | 0.636 | 0.864 | 0.955 | 1.000 | 0.738 [0.594, 0.895] | +0.004 [-0.009, +0.020] | 0.760 | 1.000 [1.000, 1.000] | `96b88dd8` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | ablation | `section_512` | `hybrid` | `none` | - | 2 | `rank_bm25` | 0.636 | 0.818 | 0.818 | 1.000 | 0.714 [0.554, 0.886] | -0.020 [-0.058, +0.005] | 0.742 | 1.000 [1.000, 1.000] | `868f149d` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.636 | 0.818 | 0.909 | 1.000 | 0.734 [0.589, 0.894] | +0.000 [+0.000, +0.000] | 0.758 | 1.000 [1.000, 1.000] | `b008fa33` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | yes | `section_512` | `hybrid` | `none` | - | 2 | `bm25s` | 0.636 | 0.773 | 0.818 | 1.000 | 0.711 [0.552, 0.886] | -0.023 [-0.061, +0.000] | 0.760 | 1.000 [1.000, 1.000] | `f40cab1c` |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | ablation | `section_512` | `dense+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `bm25s` | 0.773 | 0.909 | 1.000 | 1.000 | 0.841 [0.707, 0.955] | +0.107 [-0.028, +0.233] | 0.823 | 1.000 [1.000, 1.000] | `5c74a152` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 10 | none | `bm25s` | 0.773 | 0.909 | 0.909 | 1.000 | 0.830 [0.682, 0.955] | +0.096 [-0.038, +0.225] | 0.828 | 1.000 [1.000, 1.000] | `67711550` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 20 | none | `bm25s` | 0.773 | 0.909 | 1.000 | 1.000 | 0.842 [0.709, 0.955] | +0.108 [-0.026, +0.234] | 0.828 | 1.000 [1.000, 1.000] | `bb263e4c` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `bm25s` | 0.773 | 0.909 | 0.955 | 1.000 | 0.836 [0.696, 0.955] | +0.102 [-0.033, +0.230] | 0.827 | 1.000 [1.000, 1.000] | `47792815` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 2 | `bm25s` | 0.773 | 0.864 | 0.864 | 1.000 | 0.818 [0.659, 0.955] | +0.084 [-0.045, +0.215] | 0.825 | 1.000 [1.000, 1.000] | `82e05247` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.6538 | 0.2830 | 0.4684 | -0.0799 [-0.2511, +0.0666] | +0.0220 [-0.1286, +0.1652] | yes | n/a | no | 11.11 | 54.90 | - |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | ablation | 0.6747 | 0.1466 | 0.4106 | -0.0591 [-0.1610, +0.0303] | -0.1144 [-0.2360, +0.0084] | yes | n/a | no | 77.12 | 54.90 | - |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | ablation | 0.6492 | 0.1641 | 0.4067 | -0.0845 [-0.2008, +0.0120] | -0.0968 [-0.2038, +0.0199] | yes | n/a | no | 0.58 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | ablation | 0.7383 | 0.2481 | 0.4932 | +0.0045 [-0.0088, +0.0196] | -0.0129 [-0.1303, +0.0728] | yes | n/a | no | 84.29 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | ablation | 0.7136 | 0.2178 | 0.4657 | -0.0201 [-0.0580, +0.0052] | -0.0432 [-0.1547, +0.0493] | yes | n/a | no | 88.74 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.7338 | 0.2610 | 0.4974 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 15.46 | 54.90 | **WINNER** |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | selectable | 0.7110 | 0.2292 | 0.4701 | -0.0227 [-0.0606, +0.0000] | -0.0318 [-0.0636, -0.0045] | no | pass | no | 13.77 | 54.90 | - |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | ablation | 0.8406 | 0.3581 | 0.5994 | +0.1068 [-0.0279, +0.2327] | +0.0972 [-0.0475, +0.2578] | yes | n/a | no | 2013.75 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | selectable | 0.8295 | 0.3139 | 0.5717 | +0.0958 [-0.0379, +0.2251] | +0.0530 [-0.0318, +0.1564] | yes | FAIL | no | 1012.33 | 54.90 | runner-up |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | selectable | 0.8417 | 0.2664 | 0.5541 | +0.1079 [-0.0258, +0.2340] | +0.0054 [-0.0722, +0.0887] | yes | FAIL | no | 1516.54 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | selectable | 0.8360 | 0.2811 | 0.5585 | +0.1023 [-0.0325, +0.2295] | +0.0201 [-0.0644, +0.1061] | yes | FAIL | no | 2019.14 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | selectable | 0.8182 | 0.2811 | 0.5496 | +0.0844 [-0.0455, +0.2154] | +0.0201 [-0.0644, +0.1061] | yes | FAIL | no | 2028.67 | 54.90 | - |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 8.29 / 10.32 | 0.70 / 0.77 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 9.01 / 11.11 | 210.94 / 218.75 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | 0.00 / 0.00 | 0.00 / 0.00 | 53.77 / 77.10 | 0.00 / 0.00 | 0.00 / 0.00 | 53.77 / 77.12 | 54.69 / 1150.78 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | 0.00 / 0.00 | 0.00 / 0.00 | 0.37 / 0.58 | 0.00 / 0.00 | 0.00 / 0.00 | 0.38 / 0.58 | n/a (below timer resolution) / 60.16 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | 8.35 / 9.77 | 0.74 / 0.88 | 59.47 / 73.95 | 0.06 / 0.07 | 0.00 / 0.00 | 68.34 / 84.29 | 890.62 / 1294.54 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | 8.03 / 9.98 | 0.73 / 0.81 | 60.05 / 79.17 | 0.05 / 0.06 | 0.00 / 0.00 | 68.92 / 88.74 | 914.06 / 1201.56 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 9.59 / 13.46 | 0.77 / 0.90 | 0.90 / 1.10 | 0.06 / 0.07 | 0.00 / 0.00 | 11.37 / 15.46 | 210.94 / 218.75 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | 9.01 / 12.11 | 0.73 / 0.79 | 0.82 / 1.11 | 0.06 / 0.07 | 0.00 / 0.00 | 10.69 / 13.77 | 218.75 / 218.75 |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 28.36 / 66.48 | 0.81 / 21.56 | 0.00 / 0.00 | 0.00 / 0.00 | 1928.36 / 1972.64 | 1962.24 / 2013.75 | 30929.69 / 32100.79 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | 22.84 / 98.53 | 0.85 / 19.01 | 0.65 / 0.92 | 0.06 / 0.06 | 904.22 / 941.63 | 951.23 / 1012.33 | 17039.06 / 18171.87 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | 47.50 / 90.69 | 0.74 / 22.60 | 0.67 / 0.79 | 0.06 / 0.06 | 1402.91 / 1459.61 | 1462.07 / 1516.54 | 23968.75 / 25150.00 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 19.56 / 100.03 | 1.00 / 20.62 | 0.67 / 0.82 | 0.06 / 0.08 | 1900.36 / 1966.62 | 1948.54 / 2019.14 | 30921.88 / 31826.56 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | 26.05 / 98.91 | 0.89 / 20.73 | 0.72 / 0.92 | 0.06 / 0.08 | 1915.38 / 1961.21 | 1944.63 / 2028.67 | 30890.62 / 32307.81 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`):** p50=210.94, p95=218.75 (~4.7 single-vCPU queries/s at p50).

## Reranking Latency Cost by `rerank_pool_k`

| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |
|---|---|---|---:|---|---|---:|
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | `dense` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1928.36 / 1972.64 | +1953.23 / +2002.65 | 2013.75 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 10 | 904.22 / 941.63 | +939.87 / +996.87 | 1012.33 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 20 | 1402.91 / 1459.61 | +1450.70 / +1501.08 | 1516.54 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1900.36 / 1966.62 | +1937.17 / +2003.68 | 2019.14 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1915.38 / 1961.21 | +1933.94 / +2014.90 | 2028.67 |

## BM25 Backend Comparison (`rank_bm25` vs `bm25s`)

| Chunker | Mode | `rank_bm25` p50 / p95 (ms) | `bm25s` p50 / p95 (ms) | Overlap@10 | Jaccard@10 | Top-1 Exact | Spearman (shared) |
|---|---|---|---|---|---|---|---|
| `section_512` | `bm25` | 53.77 / 77.10 | 0.37 / 0.58 | 0.800 | 0.690 | 0.864 | 0.451 |
| `section_512` | `hybrid` | 68.34 / 84.29 | 11.37 / 15.46 | 0.904 | 0.836 | 0.864 | 0.739 |
| `section_512` | `hybrid` | 68.92 / 88.74 | 10.69 / 13.77 | 0.791 | 0.680 | 0.864 | 0.694 |

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 1.000 | 0.455 | 0.654 [0.505, 0.791] | 0.283 [0.140, 0.455] | -0.3708 | 0.342 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25` | 0.818 | 0.273 | 0.675 [0.503, 0.843] | 0.147 [0.028, 0.295] | -0.5281 | 0.198 |
| `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s` | 0.864 | 0.273 | 0.649 [0.475, 0.826] | 0.164 [0.045, 0.311] | -0.4851 | 0.204 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25` | 0.955 | 0.591 | 0.738 [0.594, 0.895] | 0.248 [0.125, 0.397] | -0.4902 | 0.358 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25` | 0.818 | 0.409 | 0.714 [0.554, 0.886] | 0.218 [0.087, 0.375] | -0.4958 | 0.328 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.909 | 0.591 | 0.734 [0.589, 0.894] | 0.261 [0.128, 0.414] | -0.4728 | 0.351 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s` | 0.818 | 0.409 | 0.711 [0.552, 0.886] | 0.229 [0.093, 0.390] | -0.4818 | 0.322 |
| `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 1.000 | 0.682 | 0.841 [0.707, 0.955] | 0.358 [0.199, 0.531] | -0.4825 | 0.465 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s` | 0.909 | 0.591 | 0.830 [0.682, 0.955] | 0.314 [0.154, 0.494] | -0.5156 | 0.379 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | 1.000 | 0.409 | 0.842 [0.709, 0.955] | 0.266 [0.119, 0.448] | -0.5753 | 0.342 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 0.955 | 0.455 | 0.836 [0.696, 0.955] | 0.281 [0.133, 0.462] | -0.5549 | 0.346 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s` | 0.864 | 0.455 | 0.818 [0.659, 0.955] | 0.281 [0.133, 0.462] | -0.5371 | 0.346 |

## Non-Answerable / Advice Top-1 Dense Cosine Telemetry

- `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__bm25__none__cap_none__rank_bm25`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__bm25__none__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid__none__cap_none__rank_bm25`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid__none__cap2__rank_bm25`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid__none__cap2__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__dense+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool10__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap2__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
