> **DISCARDED (v1 paraphrase instrument defect):** Superseded - v1 paraphrases substituted archaic/non-standard medical terms (e.g., 'shaking palsy', 'stool microbiota transfer'), altering meaning. Excluded from summary tables.

# Retrieval Evaluation Results — Stage `stage_c` (`dev`)

- **Generated:** 2026-12-24T08:40:12+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `59153913cb4f0f33683ee414464ef7f3180cce3de2d6c071b9f4fb4020b1f3d0`
- **Paraphrased Eval SHA-256:** `b435b2919bd452aeaad23961efff5a9b910d310cfb7c090d94bbb5ff9298dce1`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Answerable Queries:** `22` | **Non-Answerable/Advice Queries:** `8` | **Pooled Extra Spans (`yes` / `partial`):** `26` / `58`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** none
- **Reranker Gate Failed:** none
- **Configs Within Noise (Both Sets):** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` (Orig Span MRR=0.7338, p95 total=11.83 ms, index=54.90 MiB) | **Runner-up:** `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.636 | 0.818 | 0.909 | 1.000 | 0.734 [0.589, 0.894] | +0.000 [+0.000, +0.000] | 0.758 | 1.000 [1.000, 1.000] | `88d89d4d` |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.409 | 0.773 | 0.909 | 1.000 | 0.582 [0.422, 0.743] | -0.152 [-0.306, -0.020] | 0.613 | 1.000 [1.000, 1.000] | `6c1fbfab` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.7338 | 0.2610 | 0.4974 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 11.83 | 54.90 | **WINNER** |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | selectable | 0.5816 | 0.2765 | 0.4291 | -0.1522 [-0.3058, -0.0204] | +0.0155 [-0.1341, +0.1746] | no | pass | no | 7.26 | 54.90 | runner-up |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 8.40 / 9.80 | 0.95 / 1.08 | 0.94 / 1.21 | 0.05 / 0.06 | 0.00 / 0.00 | 10.49 / 11.83 | 218.75 / 218.75 |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | 4.38 / 5.19 | 0.76 / 0.83 | 0.81 / 1.30 | 0.06 / 0.07 | 0.00 / 0.00 | 6.20 / 7.26 | n/a (below timer resolution) / 218.75 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`):** p50=218.75, p95=218.75 (~4.6 single-vCPU queries/s at p50).

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.909 | 0.591 | 0.734 [0.589, 0.894] | 0.261 [0.128, 0.414] | -0.4728 | 0.351 |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | 0.909 | 0.500 | 0.582 [0.422, 0.743] | 0.277 [0.118, 0.439] | -0.3051 | 0.343 |

## Non-Answerable / Advice Top-1 Dense Cosine Telemetry

- `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s`: n=8, p50=0.5907, p95=0.6659, max=0.6694
