> **DISCARDED (v1 paraphrase instrument defect):** Superseded - v1 paraphrases substituted archaic/non-standard medical terms (e.g., 'shaking palsy', 'stool microbiota transfer'), altering meaning. Excluded from summary tables.

# Retrieval Evaluation Results — Stage `stage_b_pre` (`dev`)

- **Generated:** 2026-12-24T08:27:03+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `59153913cb4f0f33683ee414464ef7f3180cce3de2d6c071b9f4fb4020b1f3d0`
- **Paraphrased Eval SHA-256:** `b435b2919bd452aeaad23961efff5a9b910d310cfb7c090d94bbb5ff9298dce1`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s`
- **Answerable Queries:** `22` | **Non-Answerable/Advice Queries:** `8` | **Pooled Extra Spans (`yes` / `partial`):** `26` / `58`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** none
- **Reranker Gate Failed:** none
- **Configs Within Noise (Both Sets):** `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` (Orig Span MRR=0.8360, p95 total=1965.26 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `Xenova/ms-marco-MiniLM-L-6-v2` | 30 | none | `bm25s` | 0.636 | 0.909 | 0.909 | 1.000 | 0.773 [0.636, 0.909] | +0.000 [+0.000, +0.000] | 0.775 | 1.000 [1.000, 1.000] | `261b23cb` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `bm25s` | 0.773 | 0.909 | 0.955 | 1.000 | 0.836 [0.696, 0.955] | +0.063 [-0.062, +0.188] | 0.827 | 1.000 [1.000, 1.000] | `c0378709` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | selectable | 0.7727 | 0.3210 | 0.5469 | -0.0633 [-0.1883, +0.0617] | +0.0399 [-0.1030, +0.1697] | yes | pass | no | 2122.33 | 54.90 | runner-up |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | selectable | 0.8360 | 0.2811 | 0.5585 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 1965.26 | 54.90 | **WINNER** |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | 13.88 / 107.36 | 0.78 / 24.19 | 0.56 / 0.67 | 0.05 / 0.05 | 1974.54 / 2083.82 | 2002.13 / 2122.33 | 31226.56 / 32366.41 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 28.12 / 80.56 | 0.74 / 17.86 | 0.57 / 0.68 | 0.04 / 0.05 | 1845.39 / 1896.53 | 1879.10 / 1965.26 | 29984.38 / 30776.56 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`):** p50=29984.38, p95=30776.56 (~0.0 single-vCPU queries/s at p50).

## Reranking Latency Cost by `rerank_pool_k`

| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |
|---|---|---|---:|---|---|---:|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | `hybrid` | `Xenova/ms-marco-MiniLM-L-6-v2` | 30 | 1974.54 / 2083.82 | +1974.54 / +2083.82 | 2122.33 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1845.39 / 1896.53 | +1845.39 / +1896.53 | 1965.26 |

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | 0.909 | 0.455 | 0.773 [0.636, 0.909] | 0.321 [0.146, 0.511] | -0.4517 | 0.359 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 0.955 | 0.455 | 0.836 [0.696, 0.955] | 0.281 [0.133, 0.462] | -0.5549 | 0.346 |

## Non-Answerable / Advice Top-1 Dense Cosine Telemetry

- `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
- `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`: n=8, p50=0.7684, p95=0.8015, max=0.8053
