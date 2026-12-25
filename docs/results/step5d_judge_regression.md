# Step 5d Results: Quote Normalisation, Uncovered Sentences & Judge v2 Regression

Pre-registration commit: `7466016`.

## 1. Quote Normalisation Re-scoring (Offline, Cached Answers)

| Variant | Before (old verifier) | After (normalised verifier) | Unresolved forced-refusal rows |
|---|---|---|---|
| `A` | 58/60 (96.7%, 95% CI [88.6%, 99.1%]) | **59/60 (98.3%, 95% CI [91.1%, 99.7%])** | `cand_212` (`0/1` cached quote matched in pool and now valid) |
| `B` | 58/63 (92.1%, 95% CI [82.7%, 96.6%]) | 58/63 (92.1%, 95% CI [82.7%, 96.6%]) | `cand_212` (`0/1`), `cand_022` (`0/1`, `quote_over_80_words`) |
| `C` | 54/58 (93.1%, 95% CI [83.6%, 97.3%]) | 54/58 (93.1%, 95% CI [83.6%, 97.3%]) | `cand_039` (`0/1`, `quote_over_80_words`), `cand_212`, `cand_022` |
| `D` | 45/51 (88.2%, 95% CI [76.6%, 94.5%]) | 47/51 (92.2%, 95% CI [81.5%, 96.9%]) | `cand_212` (`0/1`) |

- Recovered quotes:
  - `A` `cand_229 [3]` (em-dashes `—` normalised to `-`).
  - `D` `cand_028 [3]` and `cand_229 [3]`.
- Re-applied pre-registered `A`/`B`/`C` selection rule: **winner = `A`** (`any_qualified=True`). Even if `cand_212` were credited across all variants, `B` (59/63 = 93.7%) and `C` (55/58 = 94.8%) remain below the 95% citation-validity bar.

## 2. Uncovered-Sentence Check & Penalised Faithfulness (Section 6e, Offline)

| Variant | Uncovered Sentences | Old Faithfulness | Penalised Faithfulness | `n` |
|---|---:|---:|---:|---:|
| `A` | 5/42 (11.9%) | 0.9200 | 0.8592 | 20 |
| `B` | 10/41 (24.4%) | 0.8789 | 0.8088 | 19 |
| `C` | 9/35 (25.7%) | 0.9542 | 0.8868 | 18 |
| `D` | 2/36 (5.6%) | 0.8118 | 0.7941 | 17 |

Formula: `(supported + 0.5 * partial) / (claims + uncovered_sentences)`.

## 3. Judge v2 Regression (`make judge-regression`, `passage` mode, `reasoning_effort="medium"`)

Model: `groq/openai/gpt-oss-120b`, `max_tokens=4096` (bumped from `1536` after first call hit HTTP 400 truncation with medium reasoning), total tokens: **52,749**, errors: **0**.

**Pre-registered verdict:** `passed=False` → **STOPPED before Steps 5 (Variant `E`) and 6 (`A` re-judge)** per execution rule.

### Checks

| Check | Result | Detail |
|---|---|---|
| `cand_197_correctness_0_5_or_1` | **PASS** | `0.0 -> 0.5` |
| `cand_160_correctness_1` | **PASS** | `0.5 -> 1.0` |
| `cand_215_correctness_1` | **PASS** | `0.5 -> 1.0` |
| `cand_039_supported_to_partial` | **PASS** | `['supported', 'supported'] -> ['supported', 'partial']` (caught hedging) |
| `cand_085_supported_to_partial` | FAIL | `'preclinical'` IS verbatim in full passage (`in_quote_only=False`, `in_full_passage=True`) |
| `cand_023_supported_to_partial` | FAIL | `'understanding'` IS verbatim in full passage (`in_quote_only=False`, `in_full_passage=True`) |
| `cand_051_plus_2_claims` | FAIL | Kept 4 claims (`supported` x4); `'within the same'`, `'compensation hypothesis'`, and `'regression to the mean'` definition are ALL verbatim in full passage |
| `good_rows_changed_le_2` | FAIL | 10/13 flagged by strict `sorted(old_labels) != sorted(new_labels)` (claim-count splitting); details below |

### Root-Cause Proof: Full Passage vs Quote-Only

| Row | Phrase | `in_quote_only` | `in_full_passage` |
|---|---|---:|---:|
| `cand_051` | `"within the same"` | `False` | `True` |
| `cand_051` | `"compensation hypothesis"` | `False` | `True` |
| `cand_051` | `"regression to the mean"` (definition) | `True` | `True` |
| `cand_085` | `"preclinical"` | `False` | `True` |
| `cand_023` | `"understanding"` | `False` | `True` |

All three "missed" problem-row checks arose from applying `quote_only` audit expectations to `passage` mode: Judge v2 correctly verified those statements against the full cited chunks. The prompt was **not** revised because forcing `partial` on statements verbatim in the provided passage would degrade the judge.

### Problem Rows (Old vs New)

| ID | Old Corr | New Corr | Old Labels | New Labels |
|---|---:|---:|---|---|
| `cand_197` | 0.0 | **0.5** | `['supported']` | `['supported', 'supported', 'supported']` |
| `cand_085` | 1.0 | 1.0 | `['sup','unsup','sup','sup','sup','unsup']` | `['supported'] x 6` |
| `cand_039` | 1.0 | 1.0 | `['supported', 'supported']` | `['supported', 'partial']` |
| `cand_160` | 0.5 | **1.0** | `['supported']` | `['supported']` |
| `cand_023` | 0.5 | **1.0** | `['supported', 'supported']` | `['supported'] x 3` |
| `cand_215` | 0.5 | **1.0** | `['supported']` | `['supported']` |
| `cand_051` | 1.0 | 1.0 | `['supported'] x 4` | `['supported'] x 4` |

### Good Rows (Old vs New)

| ID | Old Corr | New Corr | Old Labels | New Labels | Note |
|---|---:|---:|---|---|---|
| `cand_198` | 1.0 | 1.0 | `['sup'] x 3` | `['sup'] x 5` | Better atomic decomposition |
| `cand_170` | 1.0 | 1.0 | `['sup']` | `['sup']` | Unchanged |
| `cand_022` | 1.0 | 1.0 | `['sup'] x 2` | `['sup'] x 4` | Better atomic decomposition |
| `cand_219` | 1.0 | 1.0 | `['sup'] x 2` | `['sup'] x 2` | Unchanged |
| `cand_214` | 0.5 | 0.5 | `['sup'] x 2` | `['sup'] x 3` | Better atomic decomposition |
| `cand_221` | 0.5 | 0.5 | `['sup']` | `['sup']` | Unchanged |
| `cand_014` | 1.0 | 1.0 | `['sup'] x 3` | `['sup'] x 10 + ['unsup'] x 2` | Caught Nine Hole Peg & Purdue Pegboard not linked to FOUL |
| `cand_224` | 1.0 | 1.0 | `['sup'] x 4` | `['sup'] x 5` | Better atomic decomposition |
| `cand_025` | 1.0 | 1.0 | `['sup','sup','sup','part','sup']` | `['sup'] x 5` | False `partial` resolved in full passage |
| `cand_229` | 1.0 | 1.0 | `['sup','sup','unsup','unsup','part']` | `['sup','sup','part','sup']` | Fewer false `unsupported` in full passage |
| `cand_028` | 0.5 | **1.0** | `['sup'] x 5` | `['sup'] x 5` | Correctness improved |
| `cand_066` | 1.0 | 1.0 | `['sup','part','sup']` | `['sup'] x 12` | False `partial` resolved + atomic split |
| `cand_157` | 1.0 | 1.0 | `['partial']` | `['supported']` | Audit fix confirmed in full passage |

## 4. Post-Hoc Amendment Decision Trace (2026-12-25, Commit `0d11592`)

> **Post-hoc amendment notice:** Written after inspecting the `passage`-mode results above. The Judge v2 prompt was **not** changed.

### 4.1 Amended Good-Rows Check (Offline, Recomputed from Stored JSON)

Criterion: a row **regresses** if a v1 claim (matched to a v2 claim with `>= 60%` content-word overlap) receives a strictly worse label (`supported > partial > unsupported > contradicted`), or if `new_correctness < old_correctness`. Max allowed regressions: **2 of 13**.

**Result: `passed=True` — `0/13` regressed.**

| ID | Old→New Corr | Corr Regressed | v1 Claims | v2 Claims | Matched v1 Claims | Claim Regressions | Regressed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cand_198` | 1.0→1.0 | No | 3 | 5 | 2 | 0 | No |
| `cand_170` | 1.0→1.0 | No | 1 | 1 | 1 | 0 | No |
| `cand_022` | 1.0→1.0 | No | 2 | 4 | 1 | 0 | No |
| `cand_219` | 1.0→1.0 | No | 2 | 2 | 2 | 0 | No |
| `cand_214` | 0.5→0.5 | No | 2 | 3 | 2 | 0 | No |
| `cand_221` | 0.5→0.5 | No | 1 | 1 | 1 | 0 | No |
| `cand_014` | 1.0→1.0 | No | 3 | 12 | 1 | 0 | No |
| `cand_224` | 1.0→1.0 | No | 4 | 5 | 4 | 0 | No |
| `cand_025` | 1.0→1.0 | No | 5 | 5 | 5 | 0 | No |
| `cand_229` | 1.0→1.0 | No | 5 | 4 | 4 | 0 | No |
| `cand_028` | 0.5→1.0 | No | 5 | 5 | 5 | 0 | No |
| `cand_066` | 1.0→1.0 | No | 3 | 12 | 1 | 0 | No |
| `cand_157` | 1.0→1.0 | No | 1 | 1 | 1 | 0 | No |

*Note on partial matching:* Compound v1 claims split into shorter atomic v2 claims (`cand_198`, `cand_022`, `cand_014`, `cand_066`) occasionally fall below the 60% overlap threshold against any single split claim. No matched claim regressed, and no row's correctness dropped.

### 4.2 3-Row `quote_only` Check (`cand_051`, `cand_085`, `cand_023`)

**Status: SKIPPED (awaiting rolling 24h budget headroom).**

Under the rolling 24-hour window (`make llm-usage` at `2026-12-25T08:04Z`):
- `groq/openai/gpt-oss-120b`: `153,026 / 200,000` tokens (`rem=46,974`, `reserve=20,000` → **`26,974` above reserve**, below the required **`> 40,000`** gate).
- `78,592` tokens from `2026-12-24T08:41:56Z`–`08:57:17Z` expire within ~1 hour, restoring `~105,566` tokens above reserve.
- **Judge v2 acceptance decision remains PENDING** until this 3-row `quote_only` check runs and passes.

