"""Offline unit tests for the OpenAI-compatible LLM client layer."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from evidence_desk.llm import (
    DailyTokenBudgetExceededError,
    LLMClient,
    LLMConfig,
    LLMError,
    LLMJSONValidationError,
    ProviderRateLimiter,
    load_llm_config,
)


class _ToySchema(BaseModel):
    answer: str
    score: int


def _make_test_config(tmp_path: Path, *, max_retries: int = 2) -> LLMConfig:
    cfg = load_llm_config(Path("configs/llm.yaml"))
    cfg.cache_dir = tmp_path / "llm_cache"
    cfg.calls_log_path = tmp_path / "logs" / "llm_calls.jsonl"
    for prov_name in ("gemini", "groq"):
        cfg.providers[prov_name].max_retries = max_retries
        cfg.providers[prov_name].rpm = 100
        cfg.providers[prov_name].rpd = 100
        cfg.providers[prov_name].models.clear()
    return cfg


def _ok_body(content: str, prompt_tok: int = 10, comp_tok: int = 5) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "total_tokens": prompt_tok + comp_tok,
        },
    }


def test_llm_config_rejects_third_provider(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_llm.yaml"
    bad_yaml.write_text(
        """
providers:
  openrouter:
    base_url: "https://openrouter.ai/api/v1"
    api_key_env: "OPENROUTER_API_KEY"
    rpm: 10
    rpd: 100
roles:
  question_gen:
    primary:
      provider: "openrouter"
      model: "foo"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_llm_config(bad_yaml)


def test_role_chain_selection_and_pinned_vs_failover(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path, max_retries=0)
    seen_hosts: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(f"{request.url.host}{request.url.path}")
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, json=_ok_body("groq fallback ok"))

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            sleep_fn=lambda _: None,
        )
        # Pinned mode (allow_failover=False) must NOT fail over to Groq
        with pytest.raises(LLMError):
            client.chat("answerer", [{"role": "user", "content": "hi"}], allow_failover=False)
        assert seen_hosts == ["generativelanguage.googleapis.com/v1beta/openai/chat/completions"]

        # Demo mode (allow_failover=True) fails over from Gemini to Groq
        resp = client.chat("answerer", [{"role": "user", "content": "hi"}], allow_failover=True)
        assert resp.provider == "groq"
        assert resp.model == cfg.roles["answerer"].fallbacks[0].model
        assert resp.failover_used is True
        assert resp.failover_count == 1
        assert seen_hosts[-1] == "api.groq.com/openai/v1/chat/completions"

        # Judge role targets Groq primary directly
        judge_resp = client.chat("judge", [{"role": "user", "content": "check"}])
        assert judge_resp.provider == "groq"
        assert judge_resp.model == cfg.roles["judge"].primary.model
        assert judge_resp.failover_used is False


def test_retry_after_and_cache_hit_with_bypass(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path, max_retries=2)
    attempts = {"count": 0}
    sleeps: list[float] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2.5"}, text="slow down")
        return httpx.Response(200, json=_ok_body("cached hello", prompt_tok=12, comp_tok=4))

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            sleep_fn=sleeps.append,
        )
        r1 = client.chat("question_gen", [{"role": "user", "content": "ping"}])
        assert r1.content == "cached hello"
        assert r1.cached is False
        assert sleeps == [2.5]
        assert attempts["count"] == 2

        # Second identical call hits disk cache
        r2 = client.chat("question_gen", [{"role": "user", "content": "ping"}])
        assert r2.cached is True
        assert r2.content == "cached hello"
        assert attempts["count"] == 2

        # bypass_cache=True forces live network call
        r3 = client.chat("question_gen", [{"role": "user", "content": "ping"}], bypass_cache=True)
        assert r3.cached is False
        assert attempts["count"] == 3

    log_lines = cfg.calls_log_path.read_text(encoding="utf-8").strip().splitlines()
    parsed_logs = [json.loads(line) for line in log_lines]
    assert len(parsed_logs) == 4  # 429 attempt + success + cache hit + bypass call
    assert parsed_logs[2]["cached"] is True


def test_gemini_rpm_vs_daily_429_classification(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path, max_retries=2)
    sleeps: list[float] = []
    calls = {"n": 0}

    rpm_429 = json.dumps(
        {
            "error": {
                "code": 429,
                "message": (
                    "You exceeded your current quota, please check your plan and billing details. "
                    "Generate content requests per minute limit exceeded on Free Tier.\n"
                    "Please retry in 12.0s."
                ),
                "details": [
                    {
                        "violations": [
                            {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}
                        ]
                    },
                    {"retryDelay": "12s"},
                ],
            }
        }
    )
    daily_429 = json.dumps(
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.",
                "details": [
                    {
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ]
                    }
                ],
            }
        }
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text=rpm_429)
        if calls["n"] == 2:
            return httpx.Response(200, json=_ok_body("rpm recovered"))
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(429, text=daily_429)
        return httpx.Response(200, json=_ok_body("groq after daily exhaustion"))

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            sleep_fn=sleeps.append,
        )
        r_rpm = client.chat("answerer", [{"role": "user", "content": "test rpm"}])
        assert r_rpm.content == "rpm recovered"
        assert sleeps == [12.5]

        # Daily quota error must not waste retries and must failover to Groq in live mode
        r_day = client.chat(
            "answerer", [{"role": "user", "content": "test daily"}], allow_failover=True
        )
        assert r_day.provider == "groq"
        assert r_day.content == "groq after daily exhaustion"
        assert calls["n"] == 4


def test_rate_limiter_enforces_rpm_and_rpd() -> None:
    now = {"t": 100.0}
    slept: list[float] = []

    def _sleep(sec: float) -> None:
        slept.append(sec)
        now["t"] += sec

    limiter = ProviderRateLimiter(
        clock=lambda: now["t"],
        sleep_fn=_sleep,
        day_fn=lambda: "2026-11-30",
    )
    limiter.acquire("groq", rpm=2, rpd=3, tpm=10_000, estimated_tokens=100)
    limiter.acquire("groq", rpm=2, rpd=3, tpm=10_000, estimated_tokens=100)
    assert slept == []

    # 3rd request within 60s must sleep until window rolls past 100.0 + 60.0
    limiter.acquire("groq", rpm=2, rpd=3, tpm=10_000, estimated_tokens=100)
    assert len(slept) == 1
    assert slept[0] >= 60.0

    # 4th request hits RPD=3 cap
    with pytest.raises(Exception, match="daily request cap"):
        limiter.acquire("groq", rpm=2, rpd=3, tpm=10_000, estimated_tokens=100)


def test_complete_json_repairs_invalid_output_once(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path, max_retries=0)
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            # Missing required integer 'score'
            return httpx.Response(200, json=_ok_body('{"answer": "ok"}'))
        if calls["n"] == 2:
            return httpx.Response(
                200, json=_ok_body('```json\n{"answer": "fixed", "score": 5}\n```')
            )
        return httpx.Response(200, json=_ok_body("not-json"))

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            sleep_fn=lambda _: None,
        )
        obj, resp = client.complete_json(
            "question_gen",
            [{"role": "user", "content": "emit json"}],
            _ToySchema,
        )
        assert obj == _ToySchema(answer="fixed", score=5)
        assert calls["n"] == 2
        assert resp.provider == cfg.roles["question_gen"].primary.provider

        # If repair also fails, raises LLMJSONValidationError
        calls["n"] = 2
        with pytest.raises(LLMJSONValidationError):
            client.complete_json(
                "question_gen",
                [{"role": "user", "content": "emit bad json"}],
                _ToySchema,
                bypass_cache=True,
            )


def test_daily_token_budget_reserve_stop_and_log_seeding(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path, max_retries=0)
    cfg.providers["groq"].tpd = 1000
    cfg.providers["groq"].tpd_stop_reserve_fraction = 0.10

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_body("groq ok", prompt_tok=800, comp_tok=105))

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            sleep_fn=lambda _: None,
        )
        # First call uses 905/1000 tokens (9.5% remaining <= 10% reserve)
        r1 = client.chat("question_gen", [{"role": "user", "content": "first"}])
        assert r1.provider == "groq"
        assert client.daily_usage("groq")["daily_tokens"] == 905
        assert client.daily_usage("groq", "openai/gpt-oss-120b")["daily_tokens"] == 905
        assert client.daily_usage("groq", "openai/gpt-oss-120b")["below_reserve"] is True

        # Next gpt-oss call must stop even with allow_failover=True and stop_on_token_budget=True
        with pytest.raises(DailyTokenBudgetExceededError):
            client.chat(
                "question_gen",
                [{"role": "user", "content": "second"}],
                allow_failover=True,
                stop_on_token_budget=True,
            )

        # Fresh client on same log seeds 905 tokens and enforces the same stop floor
        restarted = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            sleep_fn=lambda _: None,
        )
        assert restarted.daily_usage("groq")["daily_tokens"] == 905
        assert restarted.daily_usage("groq", "openai/gpt-oss-120b")["daily_tokens"] == 905
        with pytest.raises(DailyTokenBudgetExceededError):
            restarted.chat("question_gen", [{"role": "user", "content": "third"}])


def test_per_model_quotas_reasoning_effort_and_cli_llm_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = load_llm_config(Path("configs/llm.yaml"))
    cfg.cache_dir = tmp_path / "llm_cache"
    cfg.calls_log_path = tmp_path / "logs" / "llm_calls.jsonl"
    cfg.providers["groq"].rpm = 500
    cfg.providers["groq"].models["openai/gpt-oss-120b"].tpd = 1000
    cfg.providers["groq"].models["openai/gpt-oss-120b"].tpd_stop_reserve_fraction = 0.10
    cfg.providers["groq"].models["qwen/qwen3.8-27b"].tpd = 1000
    cfg.providers["groq"].models["qwen/qwen3.8-27b"].tpd_stop_reserve_fraction = 0.10

    seen_payloads: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if payload["model"] == "openai/gpt-oss-120b":
            return httpx.Response(200, json=_ok_body("oss ok", prompt_tok=850, comp_tok=60))
        return httpx.Response(200, json=_ok_body("qwen ok", prompt_tok=40, comp_tok=10))

    from datetime import UTC, datetime

    day_str = datetime.now(tz=UTC).date().isoformat()
    day_fn = lambda: day_str  # noqa: E731
    limiter = ProviderRateLimiter(day_fn=day_fn, sleep_fn=lambda _: None)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            rate_limiter=limiter,
            sleep_fn=lambda _: None,
        )
        # 1. question_gen hits gpt-oss-120b with reasoning_effort="low" and NO reasoning_format
        r_oss = client.chat("question_gen", [{"role": "user", "content": "q"}])
        assert r_oss.model == "openai/gpt-oss-120b"
        assert seen_payloads[-1]["reasoning_effort"] == "low"
        assert "reasoning_format" not in seen_payloads[-1]

        # 2. gpt-oss-120b is now at 910/1000 (below reserve), but qwen/qwen3.8-27b stays unaffected
        with pytest.raises(DailyTokenBudgetExceededError, match="openai/gpt-oss-120b"):
            client.chat("judge", [{"role": "user", "content": "judge q"}])

        qwen_target = cfg.roles["judge"].fallbacks[0]
        r_qwen = client.chat_target("judge", qwen_target, [{"role": "user", "content": "vote"}])
        assert r_qwen.model == "qwen/qwen3.8-27b"
        assert "reasoning_effort" not in seen_payloads[-1]

        # 3. Fresh client seeds log counts per (provider, model) separately
        restarted = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            rate_limiter=ProviderRateLimiter(day_fn=day_fn, sleep_fn=lambda _: None),
            sleep_fn=lambda _: None,
        )
        assert restarted.daily_usage("groq", "openai/gpt-oss-120b")["daily_tokens"] == 910
        assert restarted.daily_usage("groq", "openai/gpt-oss-120b")["below_reserve"] is True
        assert restarted.daily_usage("groq", "qwen/qwen3.8-27b")["daily_tokens"] == 50
        assert restarted.daily_usage("groq", "qwen/qwen3.8-27b")["below_reserve"] is False

    # 4. Verify CLI `llm-usage` works offline cleanly on persisted config + log
    from datetime import UTC, datetime

    from evidence_desk.cli import main as cli_main

    today_utc = datetime.now(tz=UTC).date().isoformat()
    cfg.calls_log_path.write_text(
        json.dumps(
            {
                "ts": f"{today_utc}T01:00:00+00:00",
                "provider": "groq",
                "model": "openai/gpt-oss-120b",
                "prompt_tokens": 900,
                "completion_tokens": 10,
                "cached": False,
                "error": None,
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": f"{today_utc}T01:05:00+00:00",
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "cached": False,
                "error": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_yaml = tmp_path / "llm_test.yaml"
    cfg_yaml.write_text(
        Path("configs/llm.yaml")
        .read_text(encoding="utf-8")
        .replace("logs/llm_calls.jsonl", cfg.calls_log_path.as_posix())
        .replace("tpd: 200000", "tpd: 1000"),
        encoding="utf-8",
    )
    rc = cli_main(["llm-usage", "--llm-config", str(cfg_yaml)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "groq/openai/gpt-oss-120b [rolling_24h]: req=1/950" in out
    assert "BELOW_RESERVE" in out
    assert "groq/qwen/qwen3.8-27b [rolling_24h]: req=0/100" in out
    assert "gemini/gemini-3.5-flash-lite [calendar_day_utc]: req=1/250" in out
    assert "transient_errors=0" in out
    assert "oldest_in_window=" in out
    assert "next_slot_free=" in out


def test_5xx_retries_do_not_count_toward_rpd_and_log_transient_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_test_config(tmp_path, max_retries=4)
    cfg.providers["gemini"].rpd = 2
    seq = [503, 502, 500, 503, 200]
    calls = {"n": 0}
    sleeps: list[float] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        code = seq[calls["n"]]
        calls["n"] += 1
        if code >= 500:
            return httpx.Response(code, text=f"transient {code}")
        return httpx.Response(200, json=_ok_body('{"answer": "ok", "score": 7}'))

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client,
            sleep_fn=sleeps.append,
        )
        target = cfg.roles["answerer"].primary
        # Pinned call retries through 4 x 5xx and succeeds on try 5!
        parsed, resp = client.complete_json_target(
            "answerer",
            target,
            [{"role": "user", "content": "hi"}],
            _ToySchema,
            bypass_cache=True,
        )
        assert parsed.score == 7
        assert resp.failover_used is False
        assert calls["n"] == 5
        assert len(sleeps) == 4
        # ONLY the single 200 counts toward RPD; the 4 x 5xx are transient_errors!
        usage = client.daily_usage("gemini", target.model)
        assert usage["daily_requests"] == 1
        assert usage["transient_errors"] == 4

        # Now test exhausting all 5 tries on 5xx (must raise LLMError and NOT consume RPD)
        calls_fail = {"n": 0}

        def _always_503(request: httpx.Request) -> httpx.Response:
            calls_fail["n"] += 1
            return httpx.Response(503, text="still down")

    with httpx.Client(transport=httpx.MockTransport(_always_503)) as http_client2:
        client2 = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client2,
            sleep_fn=lambda _: None,
        )
        with pytest.raises(LLMError, match="HTTP 503"):
            client2.chat_target(
                "answerer",
                target,
                [{"role": "user", "content": "down"}],
                bypass_cache=True,
            )
        assert calls_fail["n"] == 5
        assert client2.daily_usage("gemini", target.model)["daily_requests"] == 1
        assert client2.daily_usage("gemini", target.model)["transient_errors"] == 9

    # Check 429 DOES count toward RPD
    def _single_429_then_ok(request: httpx.Request) -> httpx.Response:
        if _single_429_then_ok.n == 0:  # type: ignore[attr-defined]
            _single_429_then_ok.n += 1  # type: ignore[attr-defined]
            return httpx.Response(429, headers={"Retry-After": "0.1"}, text="rate limited")
        return httpx.Response(200, json=_ok_body("after 429"))

    _single_429_then_ok.n = 0  # type: ignore[attr-defined]
    cfg.providers["gemini"].rpd = 10
    with httpx.Client(transport=httpx.MockTransport(_single_429_then_ok)) as http_client3:
        client3 = LLMClient(
            cfg,
            api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
            http_client=http_client3,
            sleep_fn=lambda _: None,
        )
        client3.chat_target(
            "answerer",
            target,
            [{"role": "user", "content": "429 check"}],
            bypass_cache=True,
        )
        u3 = client3.daily_usage("gemini", target.model)
        # Prior 1 (200) + 1 (429) + 1 (200) = 3 counted requests; transient stays 9
        assert u3["daily_requests"] == 3
        assert u3["transient_errors"] == 9

    # Verify llm-usage CLI prints transient_errors count
    from evidence_desk.cli import main as cli_main

    cfg_yaml = tmp_path / "llm_5xx.yaml"
    cfg_yaml.write_text(
        Path("configs/llm.yaml")
        .read_text(encoding="utf-8")
        .replace("logs/llm_calls.jsonl", cfg.calls_log_path.as_posix()),
        encoding="utf-8",
    )
    assert cli_main(["llm-usage", "--llm-config", str(cfg_yaml)]) == 0
    out = capsys.readouterr().out
    assert "transient_errors=9" in out


def test_structured_output_modes_per_provider(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path, max_retries=0)
    seen_fmts: list[object] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_fmts.append(body.get("response_format"))
        return httpx.Response(200, json=_ok_body('{"answer": "ok", "score": 3}'))

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        target = cfg.roles["answerer"].primary
        for mode, expected in (
            ("json_schema", "json_schema"),
            ("json_object", "json_object"),
            ("prompt_only", None),
        ):
            cfg.providers["gemini"].structured_output = mode  # type: ignore[assignment]
            client = LLMClient(
                cfg,
                api_keys={"gemini": "fake-gem", "groq": "fake-groq"},
                http_client=http_client,
                sleep_fn=lambda _: None,
            )
            client.complete_json_target(
                "answerer",
                target,
                [{"role": "user", "content": mode}],
                _ToySchema,
                bypass_cache=True,
            )
            got = seen_fmts[-1]
            if expected is None:
                assert got is None
            else:
                assert isinstance(got, dict) and got["type"] == expected
