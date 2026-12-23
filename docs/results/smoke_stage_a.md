# Retrieval Evaluation Results — Stage `smoke_stage_a` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export; smoke copy used as paraphrased set purely to exercise the dual-set path). Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-23T04:14:19+00:00
- **Selection Version:** `4c`
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Paraphrased Eval SHA-256:** `d0215588d4ba1ca53b70223adda74a0514b9030c66030d3f1243632dfda97955`
- **Baseline Config:** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Answerable Queries:** `93` | **Non-Answerable/Advice Queries:** `0`
- **Latency Tie Tolerance:** `100 ms`
- **Selection Rule:** Selectable only: hybrid and hybrid+rerank (production bm25s). Peak = highest mean Span-MRR across original + paraphrased. Reranked configs win only if paired-bootstrap 95% CI vs every non-reranked selectable config excludes 0 (ci_low > 0) on BOTH sets. Within-noise = 95% CI vs peak includes 0 on BOTH sets. Latency tolerance = 100 ms (p95 <= min_p95 + 100 ms tie); ties broken by no reranker, then smaller index footprint, then higher mean Span-MRR.
- **Peak Selectable Config (Mean Span MRR):** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Ablation-Only (Cannot Win):** `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s`, `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s`
- **Reranker Gate Failed:** none
- **Configs Within Noise (Both Sets):** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Latency-Tied Within 100 ms:** `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`, `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`
- **Selected Winner:** `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` (Orig Span MRR=0.6015, p95 total=10.12 ms, index=54.90 MiB) | **Runner-up:** `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Selectable | Chunker | Mode | Reranker | Pool K | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_256` | `dense` | `none` | - | none | `bm25s` | 0.398 | 0.720 | 0.806 | 0.968 | 0.519 [0.433, 0.605] | -0.119 [-0.186, -0.051] | 0.574 | 0.667 [0.444, 0.833] | `7ced85dd` |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_256` | `hybrid` | `none` | - | none | `bm25s` | 0.538 | 0.774 | 0.839 | 0.968 | 0.638 [0.552, 0.726] | +0.000 [+0.000, +0.000] | 0.672 | 0.667 [0.444, 0.889] | `ea8e7e42` |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `fixed_256` | `dense` | `none` | - | none | `bm25s` | 0.366 | 0.645 | 0.763 | 0.946 | 0.485 [0.397, 0.567] | -0.153 [-0.233, -0.078] | 0.537 | 0.778 [0.556, 0.944] | `3d2f6378` |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `fixed_256` | `hybrid` | `none` | - | none | `bm25s` | 0.516 | 0.753 | 0.828 | 0.989 | 0.615 [0.532, 0.698] | -0.023 [-0.084, +0.036] | 0.653 | 0.722 [0.500, 0.889] | `efaa128d` |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_512` | `dense` | `none` | - | none | `bm25s` | 0.301 | 0.677 | 0.806 | 0.957 | 0.457 [0.381, 0.536] | -0.181 [-0.266, -0.098] | 0.524 | 0.833 [0.611, 1.000] | `9242f63c` |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_512` | `hybrid` | `none` | - | none | `bm25s` | 0.484 | 0.753 | 0.817 | 0.979 | 0.602 [0.521, 0.683] | -0.036 [-0.107, +0.034] | 0.639 | 0.667 [0.444, 0.889] | `5d4dcb37` |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `fixed_512` | `dense` | `none` | - | none | `bm25s` | 0.312 | 0.763 | 0.839 | 0.935 | 0.486 [0.410, 0.563] | -0.152 [-0.227, -0.079] | 0.553 | 0.722 [0.500, 0.944] | `e15b27e6` |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `fixed_512` | `hybrid` | `none` | - | none | `bm25s` | 0.516 | 0.763 | 0.860 | 0.979 | 0.624 [0.545, 0.708] | -0.014 [-0.076, +0.050] | 0.665 | 0.667 [0.444, 0.889] | `37f48640` |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | `section_256_noheader` | `dense` | `none` | - | none | `bm25s` | 0.269 | 0.634 | 0.763 | 0.968 | 0.404 [0.324, 0.485] | -0.234 [-0.310, -0.156] | 0.474 | 0.778 [0.556, 0.944] | `d6a55ccf` |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | yes | `section_256_noheader` | `hybrid` | `none` | - | none | `bm25s` | 0.452 | 0.699 | 0.817 | 0.968 | 0.568 [0.485, 0.656] | -0.070 [-0.117, -0.018] | 0.605 | 0.722 [0.500, 0.944] | `69131d6f` |

## Paraphrase-Aware Selection Trace

| Config ID | Role | Orig MRR | Para MRR | Mean MRR | Orig Diff vs Peak [95% CI] | Para Diff vs Peak [95% CI] | Within Noise | Gate | Lat Tied | Total p95 (ms) | Index (MiB) | Pick |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.5187 | 0.5187 | 0.5187 | -0.1191 [-0.1865, -0.0506] | -0.1191 [-0.1865, -0.0506] | no | n/a | no | 9.98 | 75.42 | - |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6379 | 0.6379 | 0.6379 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | yes | pass | yes | 10.18 | 75.42 | - |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.4850 | 0.4850 | 0.4850 | -0.1528 [-0.2333, -0.0783] | -0.1528 [-0.2333, -0.0783] | no | n/a | no | 10.96 | 70.12 | - |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6145 | 0.6145 | 0.6145 | -0.0234 [-0.0843, +0.0356] | -0.0234 [-0.0843, +0.0356] | yes | pass | yes | 11.49 | 70.12 | - |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.4569 | 0.4569 | 0.4569 | -0.1810 [-0.2662, -0.0978] | -0.1810 [-0.2662, -0.0978] | no | n/a | no | 9.60 | 54.90 | - |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6015 | 0.6015 | 0.6015 | -0.0363 [-0.1067, +0.0343] | -0.0363 [-0.1067, +0.0343] | yes | pass | yes | 10.12 | 54.90 | **WINNER** |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.4859 | 0.4859 | 0.4859 | -0.1519 [-0.2269, -0.0790] | -0.1519 [-0.2269, -0.0790] | no | n/a | no | 12.06 | 55.52 | - |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.6243 | 0.6243 | 0.6243 | -0.0136 [-0.0762, +0.0503] | -0.0136 [-0.0762, +0.0503] | yes | pass | yes | 9.81 | 55.52 | runner-up |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | ablation | 0.4035 | 0.4035 | 0.4035 | -0.2343 [-0.3098, -0.1556] | -0.2343 [-0.3098, -0.1556] | no | n/a | no | 10.35 | 75.42 | - |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | selectable | 0.5677 | 0.5677 | 0.5677 | -0.0702 [-0.1174, -0.0180] | -0.0702 [-0.1174, -0.0180] | no | pass | no | 10.93 | 75.42 | - |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 | CPU p50 / p95 |
|---|---|---|---|---|---|---|---|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 6.98 / 8.79 | 1.06 / 1.18 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.07 / 9.98 | 203.12 / 218.75 |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 6.88 / 8.50 | 1.08 / 1.21 | 0.59 / 1.02 | 0.04 / 0.05 | 0.00 / 0.00 | 8.69 / 10.18 | 203.12 / 218.75 |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.94 / 9.89 | 0.97 / 1.11 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.98 / 10.96 | 203.12 / 218.75 |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.59 / 9.55 | 0.99 / 1.25 | 0.62 / 1.07 | 0.04 / 0.06 | 0.00 / 0.00 | 9.35 / 11.49 | 203.12 / 218.75 |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.47 / 8.94 | 0.63 / 0.80 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.14 / 9.60 | 187.50 / 218.75 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 6.79 / 8.75 | 0.62 / 0.77 | 0.43 / 0.78 | 0.03 / 0.05 | 0.00 / 0.00 | 7.92 / 10.12 | 187.50 / 218.75 |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.97 / 11.23 | 0.60 / 0.84 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.60 / 12.06 | 187.50 / 218.75 |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.10 / 8.51 | 0.57 / 0.66 | 0.45 / 0.74 | 0.03 / 0.05 | 0.00 / 0.00 | 8.25 / 9.81 | 187.50 / 218.75 |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 7.43 / 9.23 | 1.13 / 1.42 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.61 / 10.35 | 203.12 / 218.75 |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 7.40 / 8.87 | 1.16 / 1.40 | 0.65 / 1.13 | 0.05 / 0.06 | 0.00 / 0.00 | 9.29 / 10.93 | 218.75 / 281.25 |

- **Per-query CPU estimate (`section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s`):** p50=187.50, p95=218.75 (~5.3 single-vCPU queries/s at p50).

## Original vs Paraphrased Robustness

| Config ID | Orig Span Hit@10 | Para Span Hit@10 | Orig Span MRR [95% CI] | Para Span MRR [95% CI] | Delta MRR | Para nDCG@10 |
|---|---:|---:|---|---|---:|---:|
| `section_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.806 | 0.806 | 0.519 [0.433, 0.605] | 0.519 [0.433, 0.605] | +0.0000 | 0.574 |
| `section_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.839 | 0.839 | 0.638 [0.552, 0.726] | 0.638 [0.552, 0.726] | +0.0000 | 0.672 |
| `fixed_256__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.763 | 0.763 | 0.485 [0.397, 0.567] | 0.485 [0.397, 0.567] | +0.0000 | 0.537 |
| `fixed_256__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.828 | 0.828 | 0.615 [0.532, 0.698] | 0.615 [0.532, 0.698] | +0.0000 | 0.653 |
| `section_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.806 | 0.806 | 0.457 [0.381, 0.536] | 0.457 [0.381, 0.536] | +0.0000 | 0.524 |
| `section_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.817 | 0.817 | 0.602 [0.521, 0.683] | 0.602 [0.521, 0.683] | +0.0000 | 0.639 |
| `fixed_512__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.839 | 0.839 | 0.486 [0.410, 0.563] | 0.486 [0.410, 0.563] | +0.0000 | 0.553 |
| `fixed_512__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.860 | 0.860 | 0.624 [0.545, 0.708] | 0.624 [0.545, 0.708] | +0.0000 | 0.665 |
| `section_256_noheader__bge-small-en-v1.5__dense__none__cap_none__bm25s` | 0.763 | 0.763 | 0.404 [0.324, 0.485] | 0.404 [0.324, 0.485] | +0.0000 | 0.474 |
| `section_256_noheader__bge-small-en-v1.5__hybrid__none__cap_none__bm25s` | 0.817 | 0.817 | 0.568 [0.485, 0.656] | 0.568 [0.485, 0.656] | +0.0000 | 0.605 |
