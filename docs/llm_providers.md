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
Verified on `2026-11-30` and re-checked on `2026-12-01` from `https://console.groq.com/docs/models`, `https://console.groq.com/docs/rate-limits`, and `https://console.groq.com/docs/reasoning`:
- **Per-model vs. organization limits finding (`https://console.groq.com/docs/rate-limits`, accessed `2026-12-01`):**
  - Under **Understanding Rate Limits**, Groq states: *"Rate limits apply at the organization level, not individual users. You can hit any limit type depending on which threshold you reach first."*
  - Groq's **Rate Limits** table is indexed per **`MODEL ID`** (giving each model its own RPM, RPD, TPM, TPD, ASH, and ASD quotas—e.g., separate Free Plan rows for `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`), without stating a cross-model daily token pool in prose. The page does not state an explicit Free Plan RPD/TPD reset clock (only illustrative `x-ratelimit-reset-requests` / `x-ratelimit-reset-tokens` headers).
  - Accordingly, `ProviderRateLimiter`, `LLMClient` daily tracking, `logs/llm_calls.jsonl` log seeding, and the `10%` TPD reserve guard are keyed by **`(provider, model)`** (matching both Groq's per-`MODEL ID` table and Gemini's `PerProjectPerModel-FreeTier` quotas) and inspectable offline via `make llm-usage`.
- **Reasoning effort & format (`https://console.groq.com/docs/reasoning`, accessed `2026-12-01`):**
  - `openai/gpt-oss-120b` (and `openai/gpt-oss-20b`) supports `reasoning_effort` in `{"low", "medium", "high"}` (default `"medium"`) and does **not** support `reasoning_format` (reasoning is returned separately). We set `reasoning_effort: "low"` on `openai/gpt-oss-120b` for `question_gen`, `judge`, and `answerer` fallback to curb reasoning token usage.
  - `qwen/qwen3.8-27b` supports `reasoning_effort` in `{"none", "default", "low", "medium", "high"}`, where `"default"` / `"none"` returns **zero reasoning tokens** (*"On Groq, Qwen 3.8 27B does not return reasoning tokens at this setting"*), and JSON mode rejects `reasoning_format: "raw"` with HTTP 400. We leave `qwen/qwen3.8-27b` at default (`unset`) so it consumes zero reasoning tokens.
- **Note on legacy Llama models:** `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` are now marked **Enterprise · Contact Sales** and do **not** appear in Groq's Free Plan limits table.
- **Active Free Plan text/reasoning models & exact published Free Plan limits:**

| Model ID | Status | RPM | RPD | TPM | TPD | Notes |
|---|---|---:|---:|---:|---:|---|
| **`openai/gpt-oss-120b`** | Production | 30 | 1,000 | 8,000 | 200,000 | 131K ctx; `reasoning_effort: "low"` configured (`medium` default) |
| `openai/gpt-oss-20b` | Production | 30 | 1,000 | 8,000 | 200,000 | 131K ctx; 1,000 t/s |
| `qwen/qwen3.8-27b` | Preview | 30 | 1,000 | 8,000 | 200,000 | 131K ctx; zero reasoning tokens at Groq `default` |
| `openai/gpt-oss-safeguard-20b` | Preview | 3 | 1,000 | 2,000 | 200,000 | Safety/classification |

- **Conservative configurable defaults in `configs/llm.yaml`:** Per-model limits under `providers.groq.models` default to `rpm: 25` (< 30 RPM), `tpm: 7500` (< 8,000 TPM rolling 60s window), `tpd: 200000`, `tpd_stop_reserve_fraction: 0.10` (each Groq model stops independently when under 10% (`<= 20,000`) of its daily budget remains). `openai/gpt-oss-120b` keeps `rpd: 950` (no `gpt-oss` 429 observed in `logs/llm_calls.jsonl` yet). `qwen/qwen3.8-27b` is tightened to **`rpd: 100`** per the live 429 observed below. Live `/openai/v1/models` and chat-completions check on `2026-12-01` re-confirmed `qwen/qwen3.8-27b` (`200 OK` JSON).
- **Live Groq 429 findings (`2026-12-25`, from `logs/llm_calls.jsonl`):**
  - `qwen/qwen3.8-27b` RPD (100/day, rolling window):
    > `HTTP 429: {"error":{"message":"Rate limit reached for model \`qwen/qwen3.8-27b\` in organization \`org_01k2hpk8zsfsgt1z2cfhhcttzx\` service tier \`on_demand\` on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need mor`
  - `qwen/qwen3.8-27b` RPM (also observed lower than the public Free Plan table's 30 RPM; `configs/llm.yaml` `rpm` left unchanged for now and noted here):
    > `HTTP 429: {"error":{"message":"Rate limit reached for model \`qwen/qwen3.8-27b\` in organization \`org_01k2hpk8zsfsgt1z2cfhhcttzx\` service tier \`on_demand\` on requests per minute (RPM): Limit 10, Used 10, Requested 1. Please try again in 6s. Need more t`
  - `openai/gpt-oss-120b`: **No 429 entries** recorded in `logs/llm_calls.jsonl` (RPD/RPM left unchanged at `950` / `25`).
- **Rolling 24-hour window accounting:** Because Groq enforces a rolling window, Groq per-model request and token usage in `ProviderRateLimiter` and `LLMClient` is tracked over a **rolling 24-hour window** seeded from the last 24 hours of `logs/llm_calls.jsonl`. Gemini RPD continues on its calendar-day basis (official Google docs confirm Gemini RPD resets at **midnight Pacific Time**, not rolling 24h; code currently seeds by UTC calendar day). `make llm-usage` prints, per model, the oldest call in the window and when the next request slot frees.

---

## 3. Role Assignment & Failover Policy

| Role | Primary Provider / Model | Fallback | Rationale |
|---|---|---|---|
| `question_gen` | `groq` / `openai/gpt-oss-120b` (`reasoning_effort="low"`) | `gemini` / `gemini-3.5-flash-lite` | Higher-capability 120B generator for clinically sharp eval candidates; per-model TPD reserve stop + cache resume |
| `judge` | `groq` / `openai/gpt-oss-120b` (`reasoning_effort="low"`) | `groq` / `qwen/qwen3.8-27b` | Cross-family judge vs. Gemini `answerer`; dual-vote unanswerable verification pairs pinned `gemini-3.5-flash-lite` + pinned `qwen/qwen3.8-27b`; pooled evidence pins `gemini-3.5-flash-lite` |
| `self_contained` | `gemini` / `gemini-3.5-flash-lite` | `groq` / `qwen/qwen3.8-27b` | Moves self-containedness scoring (`1–5`) off `openai/gpt-oss-120b` to spare Groq `gpt-oss` TPD |
| `answerer` | `gemini` / `gemini-3.5-flash-lite` | `groq` / `openai/gpt-oss-120b` (`reasoning_effort="low"`) | Gemini primary (`>20 RPD`, `<1s`) with cross-provider Groq fallback for live demo uptime |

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
| Groq Free Plan Rate Limits | https://console.groq.com/docs/rate-limits | 2026-12-01 |
| Groq Reasoning Documentation | https://console.groq.com/docs/reasoning | 2026-12-01 |
| Groq Structured Outputs | https://console.groq.com/docs/structured-outputs | 2026-11-30 |
