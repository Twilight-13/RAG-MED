# Retrieval Evaluation Results — Stage `smoke` (`smoke`)

> **SMOKE - harness check only**  
> Executed on `eval/smoke.jsonl` (unreviewed candidate export) solely for harness verification. Do **not** cite these numbers as benchmark findings.

- **Generated:** 2026-12-17T05:37:52+00:00
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `88d7c2323c00019f4891c6523f565634d868521da9c29d31bc6fec1ad6b72447`
- **Baseline Config:** `section_256__hybrid`
- **Answerable Queries:** `53` | **Non-Answerable/Advice Queries:** `0`
- **Stage Selection (Span MRR, tie-break lower p95 total latency):** `section_256__hybrid` (Span MRR=0.7810, p95 total=195.44 ms)

## Retrieval Quality Metrics (95% Bootstrap CIs, 1000 resamples)

| Config ID | Chunker | Mode | Cap | BM25 | Span Hit@1 | Span Hit@5 | Span Hit@10 | Doc Hit@10 | Span MRR [95% CI] | Paired Diff Span MRR | nDCG@10 | Multi All-Docs@10 | MLflow Run |
|---|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| `section_256__dense` | `section_256` | `dense` | none | `rank_bm25` | 0.547 | 0.792 | 0.906 | 0.962 | 0.650 [0.542, 0.755] | -0.131 [-0.213, -0.054] | 0.694 | 0.714 [0.286, 1.000] | `c8c45a74` |
| `section_256__bm25__rank_bm25` | `section_256` | `bm25` | none | `rank_bm25` | 0.623 | 0.849 | 0.943 | 0.962 | 0.729 [0.634, 0.834] | -0.052 [-0.119, +0.018] | 0.760 | 0.429 [0.143, 0.714] | `998dce82` |
| `section_256__bm25__bm25s` | `section_256` | `bm25` | none | `bm25s` | 0.604 | 0.811 | 0.924 | 0.962 | 0.704 [0.601, 0.808] | -0.077 [-0.156, -0.003] | 0.736 | 0.571 [0.143, 1.000] | `9b3dff68` |
| `section_256__hybrid` | `section_256` | `hybrid` | none | `rank_bm25` | 0.679 | 0.924 | 0.962 | 0.981 | 0.781 [0.690, 0.871] | +0.000 [+0.000, +0.000] | 0.801 | 0.571 [0.143, 0.857] | `6bc15f06` |
| `section_256__dense_rerank` | `section_256` | `dense+rerank` | none | `rank_bm25` | 0.679 | 0.924 | 0.981 | 1.000 | 0.771 [0.682, 0.859] | -0.010 [-0.086, +0.059] | 0.800 | 0.714 [0.286, 1.000] | `271436a4` |
| `section_256__hybrid_rerank` | `section_256` | `hybrid+rerank` | none | `rank_bm25` | 0.679 | 0.868 | 0.962 | 0.981 | 0.758 [0.665, 0.850] | -0.023 [-0.102, +0.048] | 0.780 | 0.714 [0.429, 1.000] | `e71396c4` |
| `fixed_256__dense` | `fixed_256` | `dense` | none | `rank_bm25` | 0.491 | 0.792 | 0.849 | 0.943 | 0.611 [0.501, 0.712] | -0.170 [-0.278, -0.069] | 0.650 | 0.429 [0.143, 0.857] | `b260d258` |
| `fixed_256__bm25__rank_bm25` | `fixed_256` | `bm25` | none | `rank_bm25` | 0.660 | 0.887 | 0.943 | 0.962 | 0.768 [0.671, 0.855] | -0.013 [-0.098, +0.065] | 0.788 | 0.429 [0.143, 0.857] | `e5e7f051` |
| `fixed_256__bm25__bm25s` | `fixed_256` | `bm25` | none | `bm25s` | 0.698 | 0.906 | 0.906 | 0.943 | 0.772 [0.669, 0.869] | -0.009 [-0.097, +0.070] | 0.784 | 0.429 [0.143, 0.857] | `df396fb0` |
| `fixed_256__hybrid` | `fixed_256` | `hybrid` | none | `rank_bm25` | 0.698 | 0.849 | 0.943 | 0.981 | 0.766 [0.666, 0.861] | -0.015 [-0.107, +0.073] | 0.797 | 0.571 [0.143, 0.857] | `edacc5bb` |
| `fixed_256__dense_rerank` | `fixed_256` | `dense+rerank` | none | `rank_bm25` | 0.641 | 0.849 | 0.906 | 0.962 | 0.735 [0.637, 0.826] | -0.046 [-0.158, +0.051] | 0.750 | 0.429 [0.143, 0.857] | `48bef830` |
| `fixed_256__hybrid_rerank` | `fixed_256` | `hybrid+rerank` | none | `rank_bm25` | 0.660 | 0.849 | 0.924 | 0.981 | 0.749 [0.645, 0.846] | -0.032 [-0.141, +0.070] | 0.767 | 0.571 [0.282, 0.857] | `16d4a4c0` |

## Per-Stage Warm Latency (ms, p50 / p95)

| Config ID | Embed p50 / p95 | Dense p50 / p95 | BM25 p50 / p95 | Fusion p50 / p95 | Rerank p50 / p95 | Total p50 / p95 |
|---|---|---|---|---|---|---|
| `section_256__dense` | 7.85 / 12.86 | 1.13 / 1.48 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 8.95 / 14.28 |
| `section_256__bm25__rank_bm25` | 0.00 / 0.00 | 0.00 / 0.00 | 115.55 / 189.73 | 0.00 / 0.00 | 0.00 / 0.00 | 115.56 / 189.73 |
| `section_256__bm25__bm25s` | 0.00 / 0.00 | 0.00 / 0.00 | 0.34 / 0.53 | 0.00 / 0.00 | 0.00 / 0.00 | 0.35 / 0.53 |
| `section_256__hybrid` | 7.76 / 9.66 | 1.13 / 1.34 | 125.21 / 184.89 | 0.05 / 0.07 | 0.00 / 0.00 | 134.56 / 195.44 |
| `section_256__dense_rerank` | 21.47 / 96.31 | 1.30 / 25.05 | 0.00 / 0.00 | 0.00 / 0.00 | 1106.88 / 1173.71 | 1148.87 / 1243.90 |
| `section_256__hybrid_rerank` | 19.09 / 107.22 | 1.42 / 23.75 | 204.77 / 364.29 | 0.07 / 0.07 | 969.58 / 1037.63 | 1226.21 / 1365.35 |
| `fixed_256__dense` | 9.61 / 11.36 | 0.98 / 1.31 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 10.56 / 12.37 |
| `fixed_256__bm25__rank_bm25` | 0.00 / 0.00 | 0.00 / 0.00 | 88.64 / 127.83 | 0.00 / 0.00 | 0.00 / 0.00 | 88.65 / 127.83 |
| `fixed_256__bm25__bm25s` | 0.00 / 0.00 | 0.00 / 0.00 | 0.38 / 0.57 | 0.00 / 0.00 | 0.00 / 0.00 | 0.38 / 0.57 |
| `fixed_256__hybrid` | 8.39 / 10.15 | 0.94 / 1.34 | 106.87 / 150.65 | 0.06 / 0.07 | 0.00 / 0.00 | 116.24 / 161.59 |
| `fixed_256__dense_rerank` | 42.41 / 118.04 | 1.11 / 11.51 | 0.00 / 0.00 | 0.00 / 0.00 | 1168.40 / 1255.17 | 1222.37 / 1341.03 |
| `fixed_256__hybrid_rerank` | 27.81 / 86.29 | 1.18 / 6.90 | 206.99 / 308.18 | 0.07 / 0.14 | 1082.17 / 1197.42 | 1321.19 / 1468.17 |

## BM25 Backend Comparison (`rank_bm25` vs `bm25s`)

| Chunker | `rank_bm25` p50 / p95 (ms) | `bm25s` p50 / p95 (ms) | Overlap@10 | Jaccard@10 | Top-1 Exact | Spearman (shared) |
|---|---|---|---|---|---|---|
| `fixed_256` | 88.64 / 127.83 | 0.38 / 0.57 | 0.806 | 0.694 | 0.849 | 0.687 |
| `section_256` | 115.55 / 189.73 | 0.34 / 0.53 | 0.796 | 0.682 | 0.868 | 0.647 |
