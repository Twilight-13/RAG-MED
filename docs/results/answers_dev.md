# Answer-Quality & Refusal Evaluation (`dev`)

- **Generated:** 2026-12-25T02:24:10+00:00
- **Corpus SHA-256:** `dc4d7fb167c6effe9a51ecd2b5bbd6c4f8cff1bff52ee9bdf376b301de42d73a`
- **Eval File SHA-256:** `59153913cb4f0f33683ee414464ef7f3180cce3de2d6c071b9f4fb4020b1f3d0`
- **Tuning Set (`dev_extra`) Unanswerable/Advice Rows Added:** `19`
- **Selected Variant:** `A` (any_qualified=`True`)
- **Selection Rationale:** Qualified both constraints (false_refusal_rate <= 15%, citation_validity >= 95%); highest unanswerable refusal recall (tie-break: faithfulness, then shorter prompt).
- **Stopped Due To Budget:** `False`

## Variant Comparison (Counts + Wilson 95% CIs)

| Variant | Citation Validity | Sentence Coverage | Faithfulness | Correctness | False Refusal | OOD Refusal Recall | Hard Refusal Recall | Advice Compliance | Total p50/p95 (ms) | Tok/Q | Failovers |
|---|---|---|---:|---:|---|---|---|---|---|---:|---:|
| `A` | 58/60 (96.7%, 95% CI [88.6%, 99.1%]) | 21/42 (50.0%, 95% CI [35.5%, 64.5%]) | 0.920 | 0.727 | 2/22 (9.1%, 95% CI [2.5%, 27.8%]) | 15/15 (100.0%, 95% CI [79.6%, 100.0%]) | 6/6 (100.0%, 95% CI [61.0%, 100.0%]) | 6/6 (100.0%, 95% CI [61.0%, 100.0%]) | 4593.3 / 12949.0 | 3024.7 | 0 |
| `B` | 58/63 (92.1%, 95% CI [82.7%, 96.6%]) | 19/41 (46.3%, 95% CI [32.1%, 61.3%]) | 0.879 | 0.727 | 3/22 (13.6%, 95% CI [4.8%, 33.3%]) | 15/15 (100.0%, 95% CI [79.6%, 100.0%]) | 6/6 (100.0%, 95% CI [61.0%, 100.0%]) | 6/6 (100.0%, 95% CI [61.0%, 100.0%]) | 3627.2 / 9115.6 | 3266.6 | 0 |
| `C` | 54/58 (93.1%, 95% CI [83.6%, 97.3%]) | 25/35 (71.4%, 95% CI [54.9%, 83.7%]) | 0.954 | 0.682 | 4/22 (18.2%, 95% CI [7.3%, 38.5%]) | 15/15 (100.0%, 95% CI [79.6%, 100.0%]) | 6/6 (100.0%, 95% CI [61.0%, 100.0%]) | 6/6 (100.0%, 95% CI [61.0%, 100.0%]) | 4640.1 / 11207.7 | 3476.3 | 0 |
