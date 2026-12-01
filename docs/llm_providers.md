# Free-Tier LLM Providers (`evidence-desk`)

This document summarizes the two permitted free-tier LLM providers for `evidence-desk`, verified directly from official documentation on **2026-11-30**. All calls use OpenAI-compatible HTTP chat endpoints via `httpx` (zero heavy provider SDKs, \$0 total spend).

> **Providers allowed:** Google Gemini API (AI Studio key) and Groq **only**.

---

## 1. Google Gemini API (AI Studio OpenAI-Compatible Endpoint)

- **OpenAI-compatible base URL:** `https://generativelanguage.googleapis.com/v1beta/openai` (chat completions: `/chat/completions`; models listing: `/models`)
- **Authentication:** `Authorization: Bearer $GEMINI_API_KEY` (loaded from `.env`, never committed)
- **Structured / JSON output:** Supports `response_format={"type": "json_object"}` and schema-based `response_format` (`json_schema` / OpenAI `.parse()`). Note: reasoning/thinking Gemini models (`gemini-3.6-flash`, `gemini-3.5-flash`) count thinking tokens inside `max_tokens`, so `reasoning_effort: "low"` and sufficient `max_tokens` (e.g. `2048`) are configured to avoid truncated JSON.

### Active Free-Tier Models & Deprecation Status
Verified on `2026-11-30` from Google AI Studio's official Models documentation (`https://ai.google.dev/gemini-api/docs/models` -> `https://aistudio.google.com/docs/models`) and live `/v1beta/openai/models` + `/v1beta/openai/chat/completions` verification:
- **Active Gemini 4 / Gemini 3 text models:**
  - `gemini-4-hydrogen` (Gemini 4 Hydrogen — documented as default example on the OpenAI compatibility page; returned `503 UNAVAILABLE` under transient high demand during live probe on `2026-11-30`).
  - `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-argon` (returned `429` quota=0 on the tested Free AI Studio project).
  - `gemini-3.8-flash` (returned `503 UNAVAILABLE` during live probe).
  - `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.5-flash` (`gemini-3.6-flash` returned `200` on initial probes, then hit repeated `>20s–45s` `ReadTimeout` errors alongside `3.5-flash` and `3.7-flash` under server load on `2026-11-30`).
  - `gemini-3-flash-preview` (`200` in ~`1.9s`, **5 RPM**, **20 RPD** verified via live `QuotaFailure` `quotaValue: "20"` on `GenerateRequestsPerDayPerProjectPerModel-FreeTier` — daily cap too small for ~100-call generation or 30/50-question eval runs without paid billing).
  - **`gemini-3.5-flash-lite`** (**15 RPM**, `>20 RPD`, `0.8s` latency, reliable JSON + verbatim quotes verified on `2026-11-30`; selected as the **strongest available free Gemini model** with sufficient daily quota for **`question_gen`** and **`answerer`**).
  - **`gemini-3.1-flash-lite`** (`200` in ~`3.5s`; configured as `question_gen` fallback).
- **Deprecated / shut-down older models:** `gemini-2.0-flash` and `gemini-2.0-flash-lite` are shut down; `gemini-2.5-flash` and `gemini-2.5-pro` are deprecated and route to `gemini-3.5-flash-lite` / `gemini-3.8-flash` effective December 1, 2026.

### Free-Tier Rate Limits (Gemini API)
The official Rate Limits page (`https://ai.google.dev/gemini-api/docs/rate-limits` -> `https://aistudio.google.com/docs/rate-limits`) explicitly states that **standard Gemini text model RPM/TPM/RPD limits are project/tier-specific and displayed only inside the Google AI Studio console** (`https://aistudio.google.com/rate-limit?timeRange=last-28-days`), rather than as a fixed public table:
- *"Rate limits depend on a variety of factors (such as your usage tier) and can be viewed in Google AI Studio."*
- *"Specified rate limits are not guaranteed and actual capacity may vary."*
- RPD quotas reset at **midnight Pacific Time**.
- **Observed Free Tier 429 headers/payloads during live testing (`2026-11-30`):**
  - `gemini-3-flash-preview` returned `QuotaFailure` `GenerateRequestsPerMinutePerProjectPerModel-FreeTier` (`quotaValue: "5"`) and `GenerateRequestsPerDayPerProjectPerModel-FreeTier` (`quotaValue: "20"`).
  - `gemini-3.5-flash-lite` returned `QuotaFailure` `GenerateRequestsPerMinutePerProjectPerModel-FreeTier` (`quotaValue: "15"`) with >20 RPD available.
- **Conservative configurable defaults in `configs/llm.yaml`:** `rpm: 12` (< 15 RPM), `rpd: 250`, `tpm: 250000` (all adjustable in `configs/llm.yaml`; per-minute 429s automatically parse `RetryInfo.retryDelay` / `Please retry in X.Xs` and backoff-retry rather than tripping daily quota exhaustion).

---

## 2. Groq API (OpenAI-Compatible Endpoint)

- **OpenAI-compatible base URL:** `https://api.groq.com/openai/v1` (chat completions: `/chat/completions`; models listing: `/models`)
- **Authentication:** `Authorization: Bearer $GROQ_API_KEY` (loaded from `.env`, never committed)
- **Structured / JSON output:**
  - `response_format={"type": "json_object"}` is supported across **all models**.
  - `response_format={"type": "json_schema", "strict": true}` (constrained decoding) is supported on `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, and `meta-models/muse-spark-open`.
  - Unsupported OpenAI parameters (`logprobs`, `logit_bias`, `top_logprobs`, `messages[].name`, `n != 1`) are never sent; `temperature=0` is accepted (`1e-8` internally on Groq).

### Active Free-Plan Models & Published Rate Limits
Verified on `2026-11-30` from `https://console.groq.com/docs/models` and `https://console.groq.com/docs/rate-limits`:
- **Note on legacy Llama models:** `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` are now marked **Enterprise · Contact Sales** and do **not** appear in Groq's Free Plan limits table.
- **Active Free Plan text/reasoning models & exact published Free Plan limits:**

| Model ID | Status | RPM | RPD | TPM | TPD | Notes |
|---|---|---:|---:|---:|---:|---|
| **`openai/gpt-oss-120b`** | Production | 30 | 1,000 | 8,000 | 200,000 | 131K ctx; reasoning model (`max_tokens >= 512` needed for JSON) |
| `openai/gpt-oss-20b` | Production | 30 | 1,000 | 8,000 | 200,000 | 131K ctx; 1,000 t/s |
| `qwen/qwen3.8-27b` | Preview | 30 | 1,000 | 8,000 | 200,000 | 131K ctx; evaluation only |
| `openai/gpt-oss-safeguard-20b` | Preview | 3 | 1,000 | 2,000 | 200,000 | Safety/classification |

- **Conservative configurable defaults in `configs/llm.yaml`:** `rpm: 25` (< 30 RPM), `rpd: 950` (< 1,000 RPD), `tpm: 7500` (< 8,000 TPM, enforced via rolling 60-second token pacing so large judge prompts do not burst over 8K TPM), `tpd: 200000`, `tpd_stop_reserve_fraction: 0.10` (tracks daily Groq tokens in `ProviderRateLimiter` seeded from `logs/llm_calls.jsonl` and stops gracefully when under 10% (`<= 20,000`) of the daily budget remains). Live `/openai/v1/models` and chat-completions check on `2026-12-01` re-confirmed `qwen/qwen3.8-27b` (`200 OK` JSON).

---

## 3. Role Assignment & Failover Policy

| Role | Primary Provider / Model | Fallback | Rationale |
|---|---|---|---|
| `question_gen` | `groq` / `openai/gpt-oss-120b` | `gemini` / `gemini-3.5-flash-lite` | Higher-capability 120B generator for clinically sharp eval candidates (`tpd` tracked with 10% reserve guard + cache resume) |
| `judge` | `groq` / `openai/gpt-oss-120b` | `groq` / `qwen/qwen3.8-27b` | Cross-family judge vs. Gemini `answerer`; dual-vote unanswerable verification pairs pinned `gemini-3.5-flash-lite` + pinned `qwen/qwen3.8-27b`; pooled evidence pins `gemini-3.5-flash-lite` to preserve Groq TPD |
| `answerer` | `gemini` / `gemini-3.5-flash-lite` | `groq` / `openai/gpt-oss-120b` | Gemini primary (`>20 RPD`, `<1s`) with cross-provider Groq fallback for live demo uptime |

- **Eval & Experiment pinning:** Failover is **disabled** (`allow_failover=False`) for evaluation and experiment runs; every output row records exact `provider` and `model` (and sets a `failover_used` flag if a failover ever occurs).
- **Live Demo:** Failover is **enabled** (`allow_failover=True`) on HTTP `429`, `5xx`, timeouts, or quota exhaustion.

---

## 4. Official Sources Consulted

| Provider / Topic | Official URL | Accessed |
|---|---|---|
| Gemini API OpenAI Compatibility | https://ai.google.dev/gemini-api/docs/openai | 2026-11-30 |
| Gemini API Models Reference | https://ai.google.dev/gemini-api/docs/models | 2026-11-30 |
| Gemini API Rate Limits | https://ai.google.dev/gemini-api/docs/rate-limits | 2026-11-30 |
| Groq OpenAI Compatibility | https://console.groq.com/docs/openai | 2026-11-30 |
| Groq Models Reference | https://console.groq.com/docs/models | 2026-11-30 |
| Groq Free Plan Rate Limits | https://console.groq.com/docs/rate-limits | 2026-11-30 |
| Groq Structured Outputs | https://console.groq.com/docs/structured-outputs | 2026-11-30 |
