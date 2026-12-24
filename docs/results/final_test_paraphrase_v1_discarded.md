> **DISCARDED (v1 paraphrase instrument defect):** Superseded - v1 paraphrases substituted archaic/non-standard medical terms (e.g., 'shaking palsy', 'stool microbiota transfer'), altering meaning. Excluded from summary tables.

# Retrieval Evaluation Results — Stage `final_test` (`test`)

- **Generated:** 2026-12-24T08:40:43+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `c7a2e0e0175aafede8e85aff1593e11d303f5c6da934607a7c34ef78161f55c1`
- **Paraphrased Eval SHA-256:** `9eea715d704d3a5073387628effcbe8fdf9cf9ad99e782860158ac54cdd28626`
- **Baseline Config:** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Answerable Queries:** `51` | **Non-Answerable/Advice Queries:** `19` | **Pooled Extra Spans (`yes` / `partial`):** `46` / `96`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** none
- **Reranker Gate Failed:** none
- **Configs Within Noise (Both Sets):** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` (Orig Span MRR=0.6657, p95 total=11.05 ms, index=54.90 MiB) | **Runner-up:** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_256` | `hybrid` | `none` | - | none | `bm25s` | 0.588 | 0.922 | 0.941 | 0.961 | 0.735 [0.638, 0.826] | +0.000 [+0.000, +0.000] | 0.731 | 0.625 [0.250, 0.875] | `454918b9` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.510 | 0.882 | 0.922 | 0.980 | 0.666 [0.571, 0.763] | -0.069 [-0.159, +0.014] | 0.670 | 0.625 [0.250, 0.875] | `5c416832` |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.431 | 0.824 | 0.922 | 1.000 | 0.599 [0.501, 0.699] | -0.136 [-0.249, -0.023] | 0.621 | 0.625 [0.250, 0.875] | `a2fe5303` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.7348 | 0.1471 | 0.4410 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 11.45 | 75.42 | runner-up |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6657 | 0.2025 | 0.4341 | -0.0691 [-0.1585, +0.0138] | +0.0554 [-0.0065, +0.1142] | yes | pass | yes | 11.05 | 54.90 | **WINNER** |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | selectable | 0.5985 | 0.1997 | 0.3991 | -0.1363 [-0.2494, -0.0226] | +0.0526 [-0.0283, +0.1235] | no | pass | no | 10.02 | 54.90 | - |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.64 / 9.36 | 1.11 / 1.24 | 0.67 / 1.06 | 0.05 / 0.07 | 0.00 / 0.00 | 9.59 / 11.45 | 218.75 / 250.00 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.64 / 9.69 | 0.65 / 0.73 | 0.50 / 0.84 | 0.04 / 0.06 | 0.00 / 0.00 | 8.97 / 11.05 | 203.12 / 218.75 |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | 3.73 / 8.53 | 0.60 / 0.78 | 0.58 / 0.83 | 0.05 / 0.06 | 0.00 / 0.00 | 5.06 / 10.02 | n/a (below timer resolution) / 218.75 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`):** p50=203.12, p95=218.75 (~4.9 single-vCPU queries/s at p50).

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.941 | 0.372 | 0.735 [0.638, 0.826] | 0.147 [0.082, 0.234] | -0.5877 | 0.199 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.922 | 0.431 | 0.666 [0.571, 0.763] | 0.203 [0.114, 0.297] | -0.4632 | 0.273 |
| `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s` | 0.922 | 0.392 | 0.599 [0.501, 0.699] | 0.200 [0.113, 0.303] | -0.3988 | 0.252 |

## Non-Answerable / Advice Top-1 Dense Cosine Telemetry

- `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=19, p50=0.7218, p95=0.8178, max=0.8254
- `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`: n=19, p50=0.7310, p95=0.7986, max=0.8256
- `section_512__all-minilm-l6-v2__hybrid__none__cap_none__bm25s`: n=19, p50=0.5411, p95=0.6994, max=0.7269
