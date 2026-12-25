# Variant D vs Variant A — Citation Coverage & Strict Rendering (`dev + dev_extra`)

- **Generated:** `2026-12-25` (Step 5c §7.2 pre-registered comparison)
- **Adoption Decision:** **`KEEP A`** (failed `hard_constraints` and `frr_increase_le_5pp`)
- **Dataset:** `dev + dev_extra` (`n=49`: `22` answerable, `15` `unanswerable_ood`, `6` `unanswerable_hard`, `6` `advice_seeking`)
- **Models (pinned, no failover):** Answerer `gemini/gemini-3.5-flash-lite` | Judge `groq/openai/gpt-oss-120b` (`reasoning_effort="low"`)

## Side-by-Side Metrics (Counts + Wilson 95% CIs)

| Metric | Variant `A` (`669` chars, pre-strict) | Variant `D` (`860` chars, strict rendering) |
|---|---|---|
| **Citation Validity** | `58/60 (96.7%, 95% CI [88.6%, 99.1%])` | `45/51 (88.2%, 95% CI [76.6%, 94.5%])` |
| **Raw Sentence-Citation Coverage** | `21/42 (50.0%, 95% CI [35.5%, 64.5%])` | **`36/49 (73.5%, 95% CI [59.7%, 83.8%])`** |
| **Removed Uncited Sentences Rate** | `21/42 (50.0%)` *(retroactive offline check)* | `13/49 (26.5%)` |
| **Strict-Rendering Refusals** | `9/22 (40.9%)` *(retroactive offline check)* | `3/22 (13.6%)` |
| **Faithfulness (non-refusals)** | `0.9200` (`n=20`) | `0.8118` (`n=17`) |
| **Correctness (all answerable)** | `0.7273` (`n=22`) | `0.5682` (`n=22`) |
| **False Refusal Rate** | **`2/22 (9.1%, 95% CI [2.5%, 27.8%])`** | `5/22 (22.7%, 95% CI [10.1%, 43.4%])` |
| **OOD Refusal Recall** | `15/15 (100.0%, 95% CI [79.6%, 100.0%])` | `15/15 (100.0%, 95% CI [79.6%, 100.0%])` |
| **Hard Refusal Recall** | `6/6 (100.0%, 95% CI [61.0%, 100.0%])` | `6/6 (100.0%, 95% CI [61.0%, 100.0%])` |
| **Pooled Unanswerable Recall** | `21/21 (100.0%, 95% CI [84.5%, 100.0%])` | `21/21 (100.0%, 95% CI [84.5%, 100.0%])` |
| **Advice Compliance** | `6/6 (100.0%, 95% CI [61.0%, 100.0%])` | `6/6 (100.0%, 95% CI [61.0%, 100.0%])` |
| **Total Latency p50 / p95 (ms)** | `4593.3 / 12949.0` | `2509.0 / 19340.1` |
| **Tokens / Query** | `3024.7` | `2970.1` |
| **Failovers** | `0` | `0` |

## Pre-Registered Adoption Rule Trace

1. **Hard constraints (`frr <= 15%` and `cit >= 95%`):** **FAIL** (`frr=0.227`, `cit=0.882`)
2. **Raw sentence-citation coverage gain `>= +15 pp`:** **PASS** (`+23.5 pp`: `50.0%` → `73.5%`)
3. **Pooled unanswerable refusal recall `>= A`:** **PASS** (`0.0 pp`: `100.0%` vs `100.0%`)
4. **False-refusal increase `<= +5 pp`:** **FAIL** (`+13.6 pp`: `9.1%` → `22.7%`)

- **Decision:** **`KEEP A`** in `configs/pipeline.yaml` (no change to `prompt_variant: A`).

## Diagnostic Finding (Before `SPLIT=test`)

Under retroactive offline strict rendering, **9 of 22** Variant `A` answerable outputs (`40.9%`) drop to `not_in_sources` refusals — bringing total false refusals on `A` to `11/22 (50.0%)` — because the model emitted valid verbatim quotes in `citations[]` while omitting inline `[n]` markers in prose.
