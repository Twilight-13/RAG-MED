"""OpenAI-compatible httpx LLM client with caching, rate limiting, failover, and JSON repair."""

import json
import os
import random
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from evidence_desk.llm.cache import LLMCache, compute_cache_key
from evidence_desk.llm.config import (
    AllowedProvider,
    AllowedRole,
    LLMConfig,
    LLMKeySettings,
    ModelTarget,
    ProviderConfig,
)
from evidence_desk.llm.rate_limit import (
    DailyTokenBudgetExceededError,
    ProviderRateLimiter,
    QuotaExhaustedError,
)
from evidence_desk.utils.logging import get_logger, get_run_id

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_GEMINI_RETRY_IN_RE = re.compile(
    r"(?:Please retry in\s+|\"retryDelay\"\s*:\s*\")([0-9]+(?:\.[0-9]+)?)s",
    re.IGNORECASE,
)


class LLMError(RuntimeError):
    """Raised when an LLM request fails permanently across allowed targets."""


class LLMJSONValidationError(LLMError):
    """Raised when structured JSON output fails schema validation even after repair."""


class LLMResponse(BaseModel):
    """Normalized LLM chat completion result with quota/telemetry metadata."""

    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float
    cached: bool
    failover_count: int = 0
    failover_used: bool = False
    error: str | None = None


def _normalize_strict_schema(node: Any) -> Any:
    """Ensure every object node has additionalProperties=False and all properties required."""
    if isinstance(node, list):
        return [_normalize_strict_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "default":
            continue
        out[k] = _normalize_strict_schema(v)
    if out.get("type") == "object" and isinstance(out.get("properties"), dict):
        out["additionalProperties"] = False
        out["required"] = list(out["properties"].keys())
    return out


def _build_json_schema_response_format(schema_model: type[BaseModel]) -> dict[str, Any]:
    """Build OpenAI-compatible strict json_schema response_format (Gemini & Groq)."""
    raw_schema = schema_model.model_json_schema()
    strict_schema = _normalize_strict_schema(raw_schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_model.__name__,
            "strict": True,
            "schema": strict_schema,
        },
    }


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _is_hard_quota_error(status_code: int, body: str) -> bool:
    if status_code != 429:
        return False
    lowered = body.lower()
    if "limit: 0" in lowered or '"quotavalue": "0"' in lowered:
        return True
    if any(
        rpm_marker in lowered
        for rpm_marker in (
            "perminute",
            "per minute",
            "requests per minute",
            "tokens per minute",
        )
    ):
        return False
    return any(
        marker in lowered
        for marker in (
            "perday",
            "per day",
            "requests per day",
            "tokens per day",
            "daily limit",
            "daily quota",
            "rpd",
            "tpd",
        )
    )


class LLMClient:
    """OpenAI-compatible chat client supporting Gemini AI Studio and Groq over httpx."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        api_keys: dict[AllowedProvider, str] | None = None,
        http_client: httpx.Client | None = None,
        rate_limiter: ProviderRateLimiter | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config
        self._cache = LLMCache(config.cache_dir)
        self._limiter = rate_limiter or ProviderRateLimiter(sleep_fn=sleep_fn)
        self._sleep = sleep_fn
        self._clock = clock
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=60.0)

        if api_keys is not None:
            self._api_keys: dict[str, str] = {k: v for k, v in api_keys.items() if v}
        else:
            key_settings = LLMKeySettings()
            self._api_keys = {}
            if key_settings.gemini_api_key:
                self._api_keys["gemini"] = key_settings.gemini_api_key
            if key_settings.groq_api_key:
                self._api_keys["groq"] = key_settings.groq_api_key

        self._seed_daily_counts_from_log()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _seed_daily_counts_from_log(self) -> None:
        log_path = self.config.calls_log_path
        if not log_path.exists():
            return
        today = self._limiter.current_day()
        now_ts = self._limiter._wall_clock()
        rolling_cutoff = now_ts - 86400.0
        counts: dict[tuple[str, str], int] = {}
        tokens: dict[tuple[str, str], int] = {}
        transients: dict[tuple[str, str], int] = {}
        oldest_cal_ts: dict[tuple[str, str], float] = {}
        rolling_reqs: dict[tuple[str, str], list[tuple[float, int]]] = {}
        rolling_trans: dict[tuple[str, str], list[float]] = {}
        try:
            with log_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        row = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if row.get("cached", False):
                        continue
                    ts_str = str(row.get("ts", ""))
                    prov = str(row.get("provider", ""))
                    mod = str(row.get("model", ""))
                    if not prov or not mod or not ts_str:
                        continue
                    is_roll = self._limiter.is_rolling(prov)
                    try:
                        row_ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
                    except ValueError:
                        continue
                    if is_roll:
                        if row_ts <= rolling_cutoff:
                            continue
                    elif not ts_str.startswith(today):
                        continue
                    key = (prov, mod)
                    err = row.get("error")
                    err_str = str(err) if err is not None else ""
                    # Count ONLY 2xx (error is None) and HTTP 429 toward daily RPD cap
                    counted_request = err is None or err_str.startswith("HTTP 429")
                    if counted_request:
                        tok = int(row.get("prompt_tokens") or 0) + int(
                            row.get("completion_tokens") or 0
                        )
                        if is_roll:
                            rolling_reqs.setdefault(key, []).append((row_ts, tok))
                        else:
                            counts[key] = counts.get(key, 0) + 1
                            tokens[key] = tokens.get(key, 0) + tok
                            if key not in oldest_cal_ts or row_ts < oldest_cal_ts[key]:
                                oldest_cal_ts[key] = row_ts
                    is_transient = (
                        int(row.get("transient_errors") or 0) > 0
                        or bool(row.get("transient_error", False))
                        or err_str.startswith("HTTP 5")
                        or any(
                            err_str.startswith(prefix)
                            for prefix in (
                                "Timeout",
                                "ReadTimeout",
                                "ConnectTimeout",
                                "PoolTimeout",
                                "WriteTimeout",
                                "ConnectError",
                                "NetworkError",
                                "RemoteProtocolError",
                            )
                        )
                    )
                    if is_transient:
                        inc = int(row.get("transient_errors") or 1)
                        if is_roll:
                            rolling_trans.setdefault(key, []).extend([row_ts] * inc)
                        else:
                            transients[key] = transients.get(key, 0) + inc
        except OSError:
            return
        for key in set(rolling_reqs) | set(rolling_trans):
            prov, mod = key
            self._limiter.seed_rolling_events(
                prov,
                request_events=rolling_reqs.get(key, []),
                transient_timestamps=rolling_trans.get(key, []),
                model=mod,
            )
        for (prov, mod), count in counts.items():
            self._limiter.seed_daily_count(
                prov, count, model=mod, oldest_ts=oldest_cal_ts.get((prov, mod))
            )
        for (prov, mod), tok_total in tokens.items():
            self._limiter.seed_daily_tokens(prov, tok_total, model=mod)
        for (prov, mod), tr_total in transients.items():
            self._limiter.seed_transient_errors(prov, tr_total, model=mod)

    def daily_usage(self, provider: AllowedProvider, model: str | None = None) -> dict[str, Any]:
        """Return current daily request and token counts alongside configured caps."""
        prov_cfg = self.config.providers[provider]
        if model is None:
            reqs, toks = self._limiter.get_provider_daily_usage(provider)
            return {
                "provider": provider,
                "daily_requests": reqs,
                "rpd_cap": prov_cfg.rpd,
                "daily_tokens": toks,
                "tpd_cap": prov_cfg.tpd,
            }

        reqs, toks = self._limiter.get_daily_usage(provider, model)
        limits = prov_cfg.limits_for_model(model)
        win_info = self._limiter.get_window_info(provider, model, rpd=limits.rpd)
        reserve_tokens = (
            int(limits.tpd * limits.tpd_stop_reserve_fraction) if limits.tpd is not None else None
        )
        tokens_remaining = max(0, limits.tpd - toks) if limits.tpd is not None else None
        below_reserve = (
            limits.tpd is not None
            and limits.tpd > 0
            and (limits.tpd - toks) <= (limits.tpd * limits.tpd_stop_reserve_fraction)
        )
        return {
            "provider": provider,
            "model": model,
            "daily_requests": reqs,
            "rpd_cap": limits.rpd,
            "requests_remaining": max(0, limits.rpd - reqs),
            "daily_tokens": toks,
            "tpd_cap": limits.tpd,
            "tokens_remaining": tokens_remaining,
            "reserve_fraction": (
                limits.tpd_stop_reserve_fraction if limits.tpd is not None else None
            ),
            "reserve_tokens": reserve_tokens,
            "transient_errors": self._limiter.get_transient_errors(provider, model),
            "below_reserve": below_reserve,
            "requests_exhausted": reqs >= limits.rpd,
            "window_mode": win_info["window_mode"],
            "oldest_call_ts": win_info["oldest_call_ts"],
            "next_slot_free_ts": win_info["next_slot_free_ts"],
            "seconds_until_free": win_info["seconds_until_free"],
        }

    def all_daily_usage(self) -> list[dict[str, Any]]:
        """Return per-(provider, model) usage summaries across configured and logged models."""
        pairs: set[tuple[AllowedProvider, str]] = set()
        for prov, prov_cfg in self.config.providers.items():
            for model_name in prov_cfg.models:
                pairs.add((prov, model_name))
        for chain in self.config.roles.values():
            pairs.add((chain.primary.provider, chain.primary.model))
            for fb in chain.fallbacks:
                pairs.add((fb.provider, fb.model))
        for prov, mod in self._limiter.list_tracked_models():
            if prov in self.config.providers:
                pairs.add((prov, mod))  # type: ignore[arg-type]
        return [self.daily_usage(prov, mod) for prov, mod in sorted(pairs)]

    def _resolve_api_key(self, provider: AllowedProvider, prov_cfg: ProviderConfig) -> str:
        key = self._api_keys.get(provider) or os.environ.get(prov_cfg.api_key_env, "").strip()
        if not key:
            raise LLMError(
                f"Missing API key for provider '{provider}'; set {prov_cfg.api_key_env} in .env"
            )
        return key

    def _append_call_log(
        self,
        *,
        role: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        cached: bool,
        failover_count: int,
        failover_used: bool,
        error: str | None,
        transient_errors: int = 0,
    ) -> None:
        log_path: Path = self.config.calls_log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "run_id": get_run_id(),
            "role": role,
            "provider": provider,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": round(latency_ms, 2),
            "cached": cached,
            "failover_count": failover_count,
            "failover_used": failover_used,
            "transient_errors": transient_errors,
            "error": error,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _backoff_delay(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return max(0.1, float(retry_after))
                except ValueError:
                    pass
            match = _GEMINI_RETRY_IN_RE.search(response.text)
            if match:
                try:
                    return min(90.0, max(0.5, float(match.group(1)) + 0.5))
                except ValueError:
                    pass
        return min(30.0, 1.0 * (2**attempt)) + random.uniform(0.05, 0.25)

    def _estimate_request_tokens(self, messages: list[dict[str, str]], max_tokens: int) -> int:
        chars = sum(len(m.get("content", "")) for m in messages)
        return max(1, (chars // 4) + min(max_tokens, 512))

    def _invoke_target(
        self,
        *,
        role: str,
        target: ModelTarget,
        messages: list[dict[str, str]],
        params: dict[str, Any],
        failover_count: int,
        bypass_cache: bool,
    ) -> LLMResponse:
        cache_key = compute_cache_key(target.provider, target.model, messages, params)
        if not bypass_cache:
            cached_payload = self._cache.get(cache_key)
            if cached_payload is not None:
                resp = LLMResponse(
                    content=str(cached_payload["content"]),
                    provider=target.provider,
                    model=target.model,
                    prompt_tokens=int(cached_payload.get("prompt_tokens", 0)),
                    completion_tokens=int(cached_payload.get("completion_tokens", 0)),
                    total_tokens=int(cached_payload.get("total_tokens", 0)),
                    latency_ms=0.0,
                    cached=True,
                    failover_count=failover_count,
                    failover_used=failover_count > 0,
                    error=None,
                )
                self._append_call_log(
                    role=role,
                    provider=target.provider,
                    model=target.model,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_ms=0.0,
                    cached=True,
                    failover_count=failover_count,
                    failover_used=failover_count > 0,
                    error=None,
                )
                return resp

        prov_cfg = self.config.providers[target.provider]
        limits = prov_cfg.limits_for_model(target.model)
        api_key = self._resolve_api_key(target.provider, prov_cfg)
        url = f"{prov_cfg.base_url.rstrip('/')}/chat/completions"
        body: dict[str, Any] = {
            "model": target.model,
            "messages": messages,
            **params,
        }
        est_tokens = self._estimate_request_tokens(messages, int(params.get("max_tokens", 512)))

        last_err = "unknown error"
        for attempt in range(prov_cfg.max_retries + 1):
            t0 = self._clock()
            try:
                self._limiter.acquire(
                    target.provider,
                    target.model,
                    rpm=limits.rpm,
                    rpd=limits.rpd,
                    tpm=limits.tpm,
                    tpd=limits.tpd,
                    tpd_stop_reserve_fraction=limits.tpd_stop_reserve_fraction,
                    estimated_tokens=est_tokens,
                    count_request=False,
                )
                response = self._client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                    timeout=prov_cfg.timeout_seconds,
                )
            except QuotaExhaustedError as exc:
                latency_ms = (self._clock() - t0) * 1000.0
                self._append_call_log(
                    role=role,
                    provider=target.provider,
                    model=target.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=latency_ms,
                    cached=False,
                    failover_count=failover_count,
                    failover_used=failover_count > 0,
                    error=str(exc),
                )
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                latency_ms = (self._clock() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                self._limiter.record_transient_error(target.provider, model=target.model)
                self._append_call_log(
                    role=role,
                    provider=target.provider,
                    model=target.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=latency_ms,
                    cached=False,
                    failover_count=failover_count,
                    failover_used=failover_count > 0,
                    error=last_err,
                    transient_errors=1,
                )
                if attempt >= prov_cfg.max_retries:
                    raise LLMError(last_err) from exc
                self._sleep(self._backoff_delay(attempt))
                continue

            latency_ms = (self._clock() - t0) * 1000.0
            if response.status_code in _RETRYABLE_HTTP_CODES:
                last_err = f"HTTP {response.status_code}: {response.text[:240]}"
                is_transient = 500 <= response.status_code < 600
                if response.status_code == 429:
                    self._limiter.record_counted_request(target.provider, model=target.model)
                elif is_transient:
                    self._limiter.record_transient_error(target.provider, model=target.model)
                self._append_call_log(
                    role=role,
                    provider=target.provider,
                    model=target.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=latency_ms,
                    cached=False,
                    failover_count=failover_count,
                    failover_used=failover_count > 0,
                    error=last_err,
                    transient_errors=1 if is_transient else 0,
                )
                if _is_hard_quota_error(response.status_code, response.text):
                    self._limiter.mark_exhausted(target.provider, limits.rpd, model=target.model)
                    raise QuotaExhaustedError(last_err)
                if attempt >= prov_cfg.max_retries:
                    raise LLMError(last_err)
                self._sleep(self._backoff_delay(attempt, response))
                continue

            if response.status_code >= 400:
                last_err = f"HTTP {response.status_code}: {response.text[:300]}"
                self._append_call_log(
                    role=role,
                    provider=target.provider,
                    model=target.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=latency_ms,
                    cached=False,
                    failover_count=failover_count,
                    failover_used=failover_count > 0,
                    error=last_err,
                )
                raise LLMError(last_err)

            # 2xx response: count toward daily RPD cap
            self._limiter.record_counted_request(target.provider, model=target.model)

            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                last_err = f"No choices in response: {response.text[:200]}"
                raise LLMError(last_err)
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
            self._limiter.record_actual_tokens(
                target.provider, total_tokens, est_tokens, model=target.model
            )

            if not bypass_cache:
                self._cache.put(
                    cache_key,
                    {
                        "content": content,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "finish_reason": choices[0].get("finish_reason"),
                    },
                )

            self._append_call_log(
                role=role,
                provider=target.provider,
                model=target.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                cached=False,
                failover_count=failover_count,
                failover_used=failover_count > 0,
                error=None,
            )
            return LLMResponse(
                content=content,
                provider=target.provider,
                model=target.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=round(latency_ms, 2),
                cached=False,
                failover_count=failover_count,
                failover_used=failover_count > 0,
                error=None,
            )

        raise LLMError(last_err)

    def chat_target(
        self,
        role: AllowedRole,
        target: ModelTarget,
        messages: list[dict[str, str]],
        *,
        bypass_cache: bool = False,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Execute a pinned chat completion against one explicit ModelTarget."""
        if role not in self.config.roles:
            raise ValueError(f"Unknown LLM role: {role}")
        params: dict[str, Any] = {
            "temperature": target.temperature if temperature is None else temperature,
            "max_tokens": target.max_tokens if max_tokens is None else max_tokens,
        }
        if target.reasoning_effort:
            params["reasoning_effort"] = target.reasoning_effort
        if response_format is not None:
            params["response_format"] = response_format
        return self._invoke_target(
            role=role,
            target=target,
            messages=messages,
            params=params,
            failover_count=0,
            bypass_cache=bypass_cache,
        )

    def _response_format_for_target(
        self,
        target: ModelTarget,
        schema_model: type[BaseModel],
    ) -> dict[str, Any] | None:
        mode = self.config.providers[target.provider].structured_output_for_model(target.model)
        if mode == "json_schema":
            return _build_json_schema_response_format(schema_model)
        if mode == "json_object":
            return {"type": "json_object"}
        return None

    def chat(
        self,
        role: AllowedRole,
        messages: list[dict[str, str]],
        *,
        allow_failover: bool = False,
        bypass_cache: bool = False,
        stop_on_token_budget: bool = True,
        response_format: dict[str, Any] | None = None,
        schema_model: type[BaseModel] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Execute a chat completion for a configured role with optional failover."""
        if role not in self.config.roles:
            raise ValueError(f"Unknown LLM role: {role}")
        chain = self.config.roles[role]
        targets = [chain.primary] + (list(chain.fallbacks) if allow_failover else [])

        errors: list[str] = []
        for idx, target in enumerate(targets):
            params: dict[str, Any] = {
                "temperature": target.temperature if temperature is None else temperature,
                "max_tokens": target.max_tokens if max_tokens is None else max_tokens,
            }
            if target.reasoning_effort:
                params["reasoning_effort"] = target.reasoning_effort
            eff_fmt = (
                self._response_format_for_target(target, schema_model)
                if schema_model is not None and response_format is None
                else response_format
            )
            if eff_fmt is not None:
                params["response_format"] = eff_fmt

            try:
                return self._invoke_target(
                    role=role,
                    target=target,
                    messages=messages,
                    params=params,
                    failover_count=idx,
                    bypass_cache=bypass_cache,
                )
            except DailyTokenBudgetExceededError:
                if stop_on_token_budget:
                    raise
                errors.append(f"{target.provider}/{target.model}: daily token budget low")
            except QuotaExhaustedError as exc:
                errors.append(f"{target.provider}/{target.model}: {exc}")
            except LLMError as exc:
                errors.append(f"{target.provider}/{target.model}: {exc}")

            if idx + 1 < len(targets):
                logger.warning(
                    "LLM target failed; failing over",
                    extra={"role": role, "from_model": target.model, "failover_count": idx + 1},
                )

        raise LLMError(f"All LLM targets failed for role '{role}': {' | '.join(errors)}")

    def _validate_or_repair_json(
        self,
        role: AllowedRole,
        messages: list[dict[str, str]],
        schema_model: type[T],
        call_fn: Callable[[list[dict[str, str]], float | None], LLMResponse],
        *,
        temperature: float | None = None,
    ) -> tuple[T, LLMResponse]:
        response = call_fn(messages, temperature)
        raw_text = _strip_json_fences(response.content)
        try:
            parsed = schema_model.model_validate_json(raw_text)
            return parsed, response
        except (ValidationError, ValueError) as first_err:
            logger.warning(
                "LLM JSON validation failed; attempting repair",
                extra={"role": role, "provider": response.provider, "model": response.model},
            )
            repair_messages = [
                *messages,
                {"role": "assistant", "content": response.content},
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON output failed validation with error:\n{first_err}\n\n"
                        "Return ONLY a valid JSON object strictly matching the required schema."
                    ),
                },
            ]
            repaired_resp = call_fn(repair_messages, 0.0)
            repaired_raw = _strip_json_fences(repaired_resp.content)
            try:
                parsed = schema_model.model_validate_json(repaired_raw)
                return parsed, repaired_resp
            except (ValidationError, ValueError) as second_err:
                raise LLMJSONValidationError(
                    f"JSON repair failed for role '{role}': {second_err}"
                ) from second_err

    def complete_json(
        self,
        role: AllowedRole,
        messages: list[dict[str, str]],
        schema_model: type[T],
        *,
        allow_failover: bool = False,
        bypass_cache: bool = False,
        stop_on_token_budget: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[T, LLMResponse]:
        """Request JSON matching a Pydantic schema, retrying once with a repair prompt."""
        return self._validate_or_repair_json(
            role,
            messages,
            schema_model,
            lambda msgs, temp: self.chat(
                role,
                msgs,
                allow_failover=allow_failover,
                bypass_cache=bypass_cache,
                stop_on_token_budget=stop_on_token_budget,
                schema_model=schema_model,
                temperature=temp,
                max_tokens=max_tokens,
            ),
            temperature=temperature,
        )

    def complete_json_target(
        self,
        role: AllowedRole,
        target: ModelTarget,
        messages: list[dict[str, str]],
        schema_model: type[T],
        *,
        bypass_cache: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[T, LLMResponse]:
        """Request JSON matching a schema against one explicit pinned ModelTarget."""
        resp_fmt = self._response_format_for_target(target, schema_model)
        return self._validate_or_repair_json(
            role,
            messages,
            schema_model,
            lambda msgs, temp: self.chat_target(
                role,
                target,
                msgs,
                bypass_cache=bypass_cache,
                response_format=resp_fmt,
                temperature=temp,
                max_tokens=max_tokens,
            ),
            temperature=temperature,
        )
