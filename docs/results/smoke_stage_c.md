# Retrieval Evaluation Results — Stage `smoke_stage_c` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export; smoke copy used as paraphrased set purely to exercise the dual-set path). Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-23T05:05:24+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Paraphrased Eval SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** none
- **Reranker Gate Failed:** none
- **Configs Within Noise (Both Sets):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` (Orig Span MRR=0.6751, p95 total=1968.18 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 20 | none | `bm25s` | 0.591 | 0.806 | 0.871 | 1.000 | 0.675 [0.598, 0.756] | +0.000 [+0.000, +0.000] | 0.699 | 0.778 [0.556, 0.944] | `e85376ef` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | selectable | 0.6751 | 0.6751 | 0.6751 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 1968.18 | 54.90 | **WINNER** |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | 68.95 / 102.85 | 1.22 / 3.24 | 1.33 / 4.36 | 0.08 / 1.39 | 1785.97 / 1884.43 | 1857.33 / 1968.18 | 27625.00 / 28637.50 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s`):** p50=27625.00, p95=28637.50 (~0.0 single-vCPU queries/s at p50).

## Reranking Latency Cost by `rerank_pool_k`

| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |
|---|---|---|---:|---|---|---:|
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 20 | 1785.97 / 1884.43 | +1785.97 / +1884.43 | 1968.18 |

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool20__cap_none__bm25s` | 0.871 | 0.871 | 0.675 [0.598, 0.756] | 0.675 [0.598, 0.756] | +0.0000 | 0.699 |
