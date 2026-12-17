# Retrieval Evaluation Results — Stage `smoke_stage_b_pre` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export) solely for harness verification. Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-17T09:28:47+00:00
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__rank_bm25`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Selection Rule:** Among configs whose paired-bootstrap 95% CI for (config - stage_best_span_mrr) includes 0, pick lowest total p95 latency, then smallest index bytes.
- **Peak Span MRR Config:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25`
- **Configs Within Noise (95% CI includes 0):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` (Span MRR=0.6827, p95 total=2023.02 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__rank_bm25`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__rank_bm25` | `section_512` | `hybrid+rerank` | `Xenova/ms-marco-MiniLM-L-6-v2` | 30 | none | `rank_bm25` | 0.473 | 0.710 | 0.817 | 0.979 | 0.577 [0.493, 0.666] | +0.000 [+0.000, +0.000] | 0.609 | 0.778 [0.556, 0.944] | `aba51b1b` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `rank_bm25` | 0.602 | 0.785 | 0.892 | 1.000 | 0.683 [0.604, 0.763] | +0.106 [+0.039, +0.176] | 0.705 | 0.778 [0.556, 0.944] | `69cbe7d4` |

## Noise-Aware Selection Trace

| Config ID | Span MRR | Diff vs Stage Best [95% CI] | Within Noise | Total p95 (ms) | Index Size (MiB) | Pick |
|---|---:|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__rank_bm25` | 0.5765 | -0.1062 [-0.1764, -0.0386] | no | 2135.72 | 54.90 | runner-up |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | 0.6827 | +0.0000 [+0.0000, +0.0000] | yes | 2023.02 | 54.90 | **WINNER** |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__rank_bm25` | 23.49 / 67.55 | 0.81 / 7.05 | 108.46 / 153.11 | 0.06 / 0.07 | 1935.16 / 1986.51 | 2068.66 / 2135.72 | 32140.62 / 33093.75 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | 19.62 / 73.12 | 0.84 / 8.24 | 96.60 / 162.19 | 0.06 / 0.07 | 1784.55 / 1855.12 | 1921.15 / 2023.02 | 30046.88 / 31762.50 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25`):** p50=30046.88 ms, p95=31762.50 ms CPU-time/query (~0.0 single-vCPU queries/s at p50).

## Reranking Latency Cost by `rerank_pool_k`

| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |
|---|---|---|---:|---|---|---:|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__rank_bm25` | `hybrid` | `Xenova/ms-marco-MiniLM-L-6-v2` | 30 | 1935.16 / 1986.51 | +1935.16 / +1986.51 | 2135.72 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__rank_bm25` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 1784.55 / 1855.12 | +1784.55 / +1855.12 | 2023.02 |
