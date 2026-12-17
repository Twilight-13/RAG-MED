# Retrieval Evaluation Results — Stage `smoke_stage_c` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export) solely for harness verification. Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-17T09:42:02+00:00
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Selection Rule:** Among configs whose paired-bootstrap 95% CI for (config - stage_best_span_mrr) includes 0, pick lowest total p95 latency, then smallest index bytes.
- **Peak Span MRR Config:** `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s`
- **Configs Within Noise (95% CI includes 0):** `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` (Span MRR=0.6329, p95 total=0.38 ms, index=54.90 MiB) | **Runner-up:** `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` | `section_512` | `bm25` | `none` | - | none | `bm25s` | 0.538 | 0.796 | 0.871 | 0.957 | 0.633 [0.558, 0.715] | +0.000 [+0.000, +0.000] | 0.665 | 0.556 [0.333, 0.778] | `ae0660dd` |

## Noise-Aware Selection Trace

| Config ID | Span MRR | Diff vs Stage Best [95% CI] | Within Noise | Total p95 (ms) | Index Size (MiB) | Pick |
|---|---:|---|---|---:|---:|---|
| `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` | 0.6329 | +0.0000 [+0.0000, +0.0000] | yes | 0.38 | 54.90 | **WINNER** |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s` | 0.00 / 0.00 | 0.00 / 0.00 | 0.24 / 0.38 | 0.00 / 0.00 | 0.00 / 0.00 | 0.25 / 0.38 | 0.00 / 0.00 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__bm25__none__pool30__cap_none__bm25s`):** p50=0.00 ms, p95=0.00 ms CPU-time/query (~0.0 single-vCPU queries/s at p50).
