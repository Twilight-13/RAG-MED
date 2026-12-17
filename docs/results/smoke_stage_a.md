# Retrieval Evaluation Results — Stage `smoke_stage_a` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export) solely for harness verification. Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-17T09:22:23+00:00
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Selection Rule:** Among configs whose paired-bootstrap 95% CI for (config - stage_best_span_mrr) includes 0, pick lowest total p95 latency, then smallest index bytes.
- **Peak Span MRR Config:** `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`
- **Configs Within Noise (95% CI includes 0):** `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`, `fixed_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`, `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` (Span MRR=0.6062, p95 total=100.41 ms, index=54.90 MiB) | **Runner-up:** `fixed_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | `section_256` | `dense` | `none` | - | none | `rank_bm25` | 0.398 | 0.720 | 0.806 | 0.968 | 0.519 [0.433, 0.605] | -0.132 [-0.202, -0.062] | 0.574 | 0.667 [0.444, 0.833] | `3b6ed97b` |
| `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | `section_256` | `hybrid` | `none` | - | none | `rank_bm25` | 0.559 | 0.796 | 0.850 | 0.957 | 0.650 [0.571, 0.734] | +0.000 [+0.000, +0.000] | 0.682 | 0.611 [0.389, 0.833] | `8dad74ce` |
| `fixed_256__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | `fixed_256` | `dense` | `none` | - | none | `rank_bm25` | 0.366 | 0.645 | 0.763 | 0.946 | 0.485 [0.397, 0.567] | -0.165 [-0.242, -0.094] | 0.537 | 0.778 [0.556, 0.944] | `7fd6f3f3` |
| `fixed_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | `fixed_256` | `hybrid` | `none` | - | none | `rank_bm25` | 0.538 | 0.774 | 0.850 | 0.989 | 0.640 [0.553, 0.728] | -0.010 [-0.073, +0.058] | 0.671 | 0.778 [0.556, 0.944] | `7c2ec760` |
| `section_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | `section_512` | `dense` | `none` | - | none | `rank_bm25` | 0.301 | 0.677 | 0.806 | 0.957 | 0.457 [0.381, 0.536] | -0.193 [-0.276, -0.111] | 0.524 | 0.833 [0.611, 1.000] | `268dc5a5` |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | `section_512` | `hybrid` | `none` | - | none | `rank_bm25` | 0.473 | 0.763 | 0.882 | 0.989 | 0.606 [0.526, 0.686] | -0.044 [-0.111, +0.022] | 0.652 | 0.667 [0.444, 0.889] | `0dcbbe5b` |
| `fixed_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | `fixed_512` | `dense` | `none` | - | none | `rank_bm25` | 0.312 | 0.763 | 0.839 | 0.935 | 0.486 [0.410, 0.563] | -0.164 [-0.240, -0.091] | 0.553 | 0.722 [0.500, 0.944] | `00aacfcc` |
| `fixed_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | `fixed_512` | `hybrid` | `none` | - | none | `rank_bm25` | 0.462 | 0.720 | 0.892 | 0.989 | 0.587 [0.510, 0.669] | -0.063 [-0.126, -0.005] | 0.633 | 0.611 [0.389, 0.833] | `9428c653` |
| `section_256_noheader__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | `section_256_noheader` | `dense` | `none` | - | none | `rank_bm25` | 0.269 | 0.634 | 0.763 | 0.968 | 0.404 [0.324, 0.485] | -0.247 [-0.324, -0.169] | 0.474 | 0.778 [0.556, 0.944] | `6b7ce697` |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | `section_256_noheader` | `hybrid` | `none` | - | none | `rank_bm25` | 0.462 | 0.720 | 0.828 | 0.968 | 0.573 [0.493, 0.660] | -0.077 [-0.136, -0.024] | 0.611 | 0.722 [0.500, 0.944] | `9dc1d973` |

## Noise-Aware Selection Trace

| Config ID | Span MRR | Diff vs Stage Best [95% CI] | Within Noise | Total p95 (ms) | Index Size (MiB) | Pick |
|---|---:|---|---|---:|---:|---|
| `section_256__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 0.5187 | -0.1316 [-0.2019, -0.0620] | no | 9.35 | 75.42 | - |
| `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 0.6503 | +0.0000 [+0.0000, +0.0000] | yes | 180.17 | 75.42 | - |
| `fixed_256__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 0.4850 | -0.1653 [-0.2418, -0.0940] | no | 9.74 | 70.12 | - |
| `fixed_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 0.6399 | -0.0104 [-0.0727, +0.0575] | yes | 157.49 | 70.12 | runner-up |
| `section_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 0.4569 | -0.1934 [-0.2756, -0.1110] | no | 9.98 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 0.6062 | -0.0441 [-0.1114, +0.0216] | yes | 100.41 | 54.90 | **WINNER** |
| `fixed_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 0.4859 | -0.1644 [-0.2397, -0.0912] | no | 9.57 | 55.52 | - |
| `fixed_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 0.5870 | -0.0633 [-0.1261, -0.0050] | no | 82.73 | 55.52 | - |
| `section_256_noheader__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 0.4035 | -0.2468 [-0.3239, -0.1691] | no | 10.91 | 75.42 | - |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 0.5731 | -0.0772 [-0.1360, -0.0237] | no | 185.82 | 75.42 | - |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 6.96 / 8.25 | 1.10 / 1.21 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.07 / 9.35 | 171.88 / 218.75 |
| `section_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 7.79 / 9.64 | 1.18 / 1.52 | 123.82 / 170.48 | 0.06 / 0.07 | 0.00 / 0.00 | 133.62 / 180.17 | 1796.88 / 2606.25 |
| `fixed_256__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 7.26 / 8.78 | 0.95 / 1.16 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.32 / 9.74 | 203.12 / 218.75 |
| `fixed_256__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 7.67 / 9.43 | 1.00 / 1.19 | 95.82 / 148.18 | 0.05 / 0.06 | 0.00 / 0.00 | 104.71 / 157.49 | 1515.62 / 2156.25 |
| `section_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 7.48 / 9.31 | 0.67 / 0.83 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.22 / 9.98 | 203.12 / 218.75 |
| `section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 7.81 / 9.61 | 0.71 / 0.88 | 59.33 / 91.45 | 0.05 / 0.07 | 0.00 / 0.00 | 68.23 / 100.41 | 875.00 / 1500.00 |
| `fixed_512__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 7.34 / 8.97 | 0.60 / 0.73 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 7.98 / 9.57 | 125.00 / 218.75 |
| `fixed_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 7.83 / 9.95 | 0.65 / 0.77 | 50.87 / 72.24 | 0.05 / 0.06 | 0.00 / 0.00 | 59.54 / 82.73 | 859.38 / 1118.75 |
| `section_256_noheader__bge-small-en-v1.5__dense__none__pool_none__cap_none__rank_bm25` | 7.73 / 9.44 | 1.21 / 1.55 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.96 / 10.91 | 218.75 / 218.75 |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25` | 8.16 / 10.40 | 1.20 / 1.43 | 126.02 / 175.76 | 0.06 / 0.07 | 0.00 / 0.00 | 135.65 / 185.82 | 1953.12 / 2615.63 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid__none__pool_none__cap_none__rank_bm25`):** p50=875.00 ms, p95=1500.00 ms CPU-time/query (~1.1 single-vCPU queries/s at p50).
