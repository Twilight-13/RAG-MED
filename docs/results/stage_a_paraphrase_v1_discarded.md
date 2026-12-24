> **DISCARDED (v1 paraphrase instrument defect):** Superseded - v1 paraphrases substituted archaic/non-standard medical terms (e.g., 'shaking palsy', 'stool microbiota transfer'), altering meaning. Excluded from summary tables.

# Retrieval Evaluation Results — Stage `stage_a` (`dev`)

- **Generated:** 2026-12-24T08:22:57+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `59153913cb4f0f33683ee414464ef7f3180cce3de2d6c071b9f4fb4020b1f3d0`
- **Paraphrased Eval SHA-256:** `b435b2919bd452aeaad23961efff5a9b910d310cfb7c090d94bbb5ff9298dce1`
- **Baseline Config:** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Answerable Queries:** `22` | **Non-Answerable/Advice Queries:** `8` | **Pooled Extra Spans (`yes` / `partial`):** `26` / `58`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s`
- **Reranker Gate Failed:** none
- **Configs Within Noise (Both Sets):** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` (Orig Span MRR=0.7338, p95 total=10.26 ms, index=54.90 MiB) | **Runner-up:** `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_256` | `dense` | `none` | - | none | `bm25s` | 0.500 | 0.864 | 1.000 | 1.000 | 0.654 [0.507, 0.790] | -0.025 [-0.158, +0.108] | 0.661 | 1.000 [1.000, 1.000] | `f46b711f` |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_256` | `hybrid` | `none` | - | none | `bm25s` | 0.591 | 0.773 | 0.909 | 1.000 | 0.679 [0.513, 0.846] | +0.000 [+0.000, +0.000] | 0.757 | 1.000 [1.000, 1.000] | `2d8b80df` |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `fixed_256` | `dense` | `none` | - | none | `bm25s` | 0.500 | 0.773 | 0.818 | 0.955 | 0.616 [0.437, 0.773] | -0.064 [-0.236, +0.091] | 0.590 | 0.667 [0.000, 1.000] | `65f9c24f` |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `fixed_256` | `hybrid` | `none` | - | none | `bm25s` | 0.500 | 0.773 | 0.818 | 1.000 | 0.616 [0.441, 0.793] | -0.063 [-0.166, +0.058] | 0.645 | 1.000 [1.000, 1.000] | `38fb8b92` |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_512` | `dense` | `none` | - | none | `bm25s` | 0.455 | 0.909 | 1.000 | 1.000 | 0.654 [0.505, 0.791] | -0.025 [-0.189, +0.115] | 0.670 | 1.000 [1.000, 1.000] | `3bd0ae9b` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.636 | 0.818 | 0.909 | 1.000 | 0.734 [0.589, 0.894] | +0.054 [-0.039, +0.168] | 0.758 | 1.000 [1.000, 1.000] | `76ec8d95` |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `fixed_512` | `dense` | `none` | - | none | `bm25s` | 0.591 | 0.818 | 0.909 | 1.000 | 0.701 [0.530, 0.849] | +0.021 [-0.114, +0.168] | 0.687 | 0.667 [0.000, 1.000] | `659f9633` |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `fixed_512` | `hybrid` | `none` | - | none | `bm25s` | 0.727 | 0.773 | 0.909 | 1.000 | 0.764 [0.578, 0.919] | +0.085 [-0.054, +0.249] | 0.731 | 0.667 [0.000, 1.000] | `1fc79a45` |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_256_noheader` | `dense` | `none` | - | none | `bm25s` | 0.364 | 0.727 | 0.773 | 1.000 | 0.502 [0.342, 0.670] | -0.177 [-0.342, -0.024] | 0.565 | 1.000 [1.000, 1.000] | `78dcf8e6` |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_256_noheader` | `hybrid` | `none` | - | none | `bm25s` | 0.500 | 0.682 | 0.773 | 1.000 | 0.580 [0.412, 0.767] | -0.099 [-0.209, +0.009] | 0.651 | 1.000 [1.000, 1.000] | `d7bbecb9` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.6542 | 0.2667 | 0.4605 | -0.1099 [-0.2959, +0.0840] | +0.0098 [-0.1683, +0.1821] | yes | n/a | no | 9.57 | 75.42 | - |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6792 | 0.2162 | 0.4477 | -0.0849 [-0.2486, +0.0545] | -0.0407 [-0.1976, +0.1044] | yes | pass | yes | 11.09 | 75.42 | - |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.6155 | 0.2803 | 0.4479 | -0.1486 [-0.3350, +0.0428] | +0.0234 [-0.1860, +0.2156] | yes | n/a | no | 9.90 | 70.12 | - |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6159 | 0.2356 | 0.4258 | -0.1482 [-0.2961, -0.0078] | -0.0213 [-0.2005, +0.1352] | no | pass | no | 11.40 | 70.12 | - |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.6538 | 0.2830 | 0.4684 | -0.1103 [-0.2628, +0.0263] | +0.0261 [-0.1393, +0.1886] | yes | n/a | no | 10.33 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.7338 | 0.2610 | 0.4974 | -0.0304 [-0.1425, +0.1065] | +0.0041 [-0.1379, +0.1402] | yes | pass | yes | 10.26 | 54.90 | **WINNER** |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.7008 | 0.2858 | 0.4933 | -0.0634 [-0.1667, +0.0182] | +0.0289 [-0.1168, +0.1782] | yes | n/a | no | 9.14 | 55.52 | - |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.7641 | 0.2569 | 0.5105 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 9.50 | 55.52 | runner-up |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.5023 | 0.2485 | 0.3754 | -0.2619 [-0.4515, -0.0729] | -0.0084 [-0.2111, +0.1802] | no | n/a | no | 9.85 | 75.42 | - |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.5803 | 0.2067 | 0.3935 | -0.1838 [-0.3725, -0.0060] | -0.0501 [-0.2295, +0.1360] | no | pass | no | 12.40 | 75.42 | - |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.68 / 8.35 | 1.09 / 1.26 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.78 / 9.57 | 195.31 / 218.75 |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 8.30 / 9.10 | 1.13 / 1.37 | 0.65 / 0.95 | 0.04 / 0.05 | 0.00 / 0.00 | 10.14 / 11.09 | 187.50 / 218.75 |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.05 / 8.97 | 0.89 / 0.96 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 7.95 / 9.90 | 125.00 / 218.75 |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.17 / 9.60 | 0.92 / 0.99 | 0.69 / 0.87 | 0.04 / 0.05 | 0.00 / 0.00 | 8.87 / 11.40 | 179.69 / 218.75 |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.28 / 9.71 | 0.59 / 0.65 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 7.85 / 10.33 | 187.50 / 218.75 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.26 / 9.09 | 0.65 / 0.73 | 0.47 / 0.80 | 0.04 / 0.05 | 0.00 / 0.00 | 8.36 / 10.26 | 171.88 / 218.75 |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.20 / 8.54 | 0.56 / 0.70 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 7.72 / 9.14 | 109.37 / 218.75 |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.12 / 8.29 | 0.57 / 0.69 | 0.49 / 0.67 | 0.04 / 0.05 | 0.00 / 0.00 | 8.18 / 9.50 | 125.00 / 218.75 |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.55 / 8.80 | 1.13 / 1.38 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.68 / 9.85 | 203.12 / 218.75 |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.75 / 10.09 | 1.15 / 1.31 | 0.61 / 1.04 | 0.04 / 0.06 | 0.00 / 0.00 | 9.55 / 12.40 | 210.94 / 218.75 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`):** p50=171.88, p95=218.75 (~5.8 single-vCPU queries/s at p50).

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 1.000 | 0.545 | 0.654 [0.507, 0.790] | 0.267 [0.139, 0.426] | -0.3875 | 0.319 |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.909 | 0.636 | 0.679 [0.513, 0.846] | 0.216 [0.107, 0.354] | -0.4630 | 0.288 |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.818 | 0.500 | 0.616 [0.437, 0.773] | 0.280 [0.144, 0.432] | -0.3352 | 0.324 |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.818 | 0.591 | 0.616 [0.441, 0.793] | 0.236 [0.131, 0.372] | -0.3803 | 0.333 |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 1.000 | 0.455 | 0.654 [0.505, 0.791] | 0.283 [0.140, 0.455] | -0.3708 | 0.342 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.909 | 0.591 | 0.734 [0.589, 0.894] | 0.261 [0.128, 0.414] | -0.4728 | 0.351 |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.909 | 0.591 | 0.701 [0.530, 0.849] | 0.286 [0.146, 0.463] | -0.4150 | 0.337 |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.909 | 0.636 | 0.764 [0.578, 0.919] | 0.257 [0.132, 0.412] | -0.5072 | 0.367 |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.773 | 0.545 | 0.502 [0.342, 0.670] | 0.248 [0.127, 0.386] | -0.2538 | 0.329 |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.773 | 0.591 | 0.580 [0.412, 0.767] | 0.207 [0.095, 0.337] | -0.3736 | 0.291 |

## Non-Answerable / Advice Top-1 Dense Cosine Telemetry

- `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s`: n=8, p50=0.7673, p95=0.8009, max=0.8044
- `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=8, p50=0.7673, p95=0.8009, max=0.8044
- `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s`: n=8, p50=0.7765, p95=0.8016, max=0.8051
- `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=8, p50=0.7765, p95=0.8016, max=0.8051
- `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`: n=8, p50=0.7691, p95=0.8092, max=0.8158
- `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=8, p50=0.7691, p95=0.8092, max=0.8158
- `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s`: n=8, p50=0.7666, p95=0.8002, max=0.8095
- `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=8, p50=0.7666, p95=0.8002, max=0.8095
