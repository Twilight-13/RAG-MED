# Retrieval Evaluation Results — Stage `smoke_stage_b_pre` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export; smoke copy used as paraphrased set purely to exercise the dual-set path). Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-23T04:27:51+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Paraphrased Eval SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** none
- **Reranker Gate Failed:** none
- **Configs Within Noise (Both Sets):** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` (Orig Span MRR=0.6839, p95 total=2506.28 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `Xenova/ms-marco-MiniLM-L-6-v2` | 30 | none | `bm25s` | 0.473 | 0.710 | 0.817 | 0.968 | 0.578 [0.497, 0.667] | +0.000 [+0.000, +0.000] | 0.609 | 0.778 [0.556, 0.944] | `e30a615c` |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | yes | `section_512` | `hybrid+rerank` | `jinaai/jina-reranker-v1-tiny-en` | 30 | none | `bm25s` | 0.602 | 0.785 | 0.892 | 1.000 | 0.684 [0.604, 0.764] | +0.106 [+0.036, +0.175] | 0.706 | 0.778 [0.556, 0.944] | `9786a3fb` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | selectable | 0.5782 | 0.5782 | 0.5782 | -0.1057 [-0.1747, -0.0362] | -0.1057 [-0.1747, -0.0362] | no | pass | no | 2162.91 | 54.90 | runner-up |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | selectable | 0.6839 | 0.6839 | 0.6839 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 2506.28 | 54.90 | **WINNER** |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | 21.29 / 93.50 | 0.79 / 22.39 | 0.61 / 0.94 | 0.05 / 0.07 | 1976.60 / 2123.94 | 2007.77 / 2162.91 | 31406.25 / 33978.12 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 45.35 / 100.11 | 0.84 / 2.93 | 0.76 / 2.53 | 0.06 / 0.20 | 2168.89 / 2438.63 | 2217.54 / 2506.28 | 33812.50 / 36040.62 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s`):** p50=33812.50, p95=36040.62 (~0.0 single-vCPU queries/s at p50).

## Reranking Latency Cost by `rerank_pool_k`

| Config ID | Base Mode | Reranker | Pool K | Rerank p50 / p95 (ms) | Extra Total vs Base p50 / p95 (ms) | Total p95 (ms) |
|---|---|---|---:|---|---|---:|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | `hybrid` | `Xenova/ms-marco-MiniLM-L-6-v2` | 30 | 1976.60 / 2123.94 | +1976.60 / +2123.94 | 2162.91 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | `hybrid` | `jinaai/jina-reranker-v1-tiny-en` | 30 | 2168.89 / 2438.63 | +2168.89 / +2438.63 | 2506.28 |

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_512__bge-small-en-v1.5__hybrid+rerank__ms-marco-minilm-l-6-v2__pool30__cap_none__bm25s` | 0.817 | 0.817 | 0.578 [0.497, 0.667] | 0.578 [0.497, 0.667] | +0.0000 | 0.609 |
| `section_512__bge-small-en-v1.5__hybrid+rerank__jina-reranker-v1-tiny-en__pool30__cap_none__bm25s` | 0.892 | 0.892 | 0.684 [0.604, 0.764] | 0.684 [0.604, 0.764] | +0.0000 | 0.706 |
