"""Per-(provider, model) RPM, TPM, RPD, and TPD rate limiter."""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime


class QuotaExhaustedError(RuntimeError):
    """Raised when a model's configured daily request cap or quota is exhausted."""


class DailyTokenBudgetExceededError(QuotaExhaustedError):
    """Raised when remaining daily token budget drops below the reserve threshold."""


@dataclass
class _ModelBudgetState:
    rpm_window: deque[float] = field(default_factory=deque)
    tpm_window: deque[tuple[float, int]] = field(default_factory=deque)
    day_key: str = ""
    daily_requests: int = 0
    daily_tokens: int = 0
    transient_errors: int = 0


def _bucket_label(provider: str, model: str) -> str:
    return f"{provider}/{model}" if model else provider


class ProviderRateLimiter:
    """Thread-safe per-(provider, model) rate limiter enforcing RPM, TPM, RPD, and TPD."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        day_fn: Callable[[], str] | None = None,
    ) -> None:
        self._clock = clock
        self._sleep = sleep_fn
        self._day_fn = day_fn or (lambda: datetime.now(tz=UTC).date().isoformat())
        self._lock = threading.Lock()
        self._states: dict[tuple[str, str], _ModelBudgetState] = {}

    def current_day(self) -> str:
        """Return today's date string according to this limiter's clock/day function."""
        return self._day_fn()

    def _get_state(self, provider: str, model: str = "") -> _ModelBudgetState:
        today = self._day_fn()
        key = (provider, model)
        state = self._states.get(key)
        if state is None:
            state = _ModelBudgetState(day_key=today)
            self._states[key] = state
        elif state.day_key != today:
            state.day_key = today
            state.daily_requests = 0
            state.daily_tokens = 0
            state.transient_errors = 0
            state.rpm_window.clear()
            state.tpm_window.clear()
        return state

    def seed_daily_count(self, provider: str, count: int, model: str = "") -> None:
        """Seed today's request count from persisted logs for ``(provider, model)``."""
        with self._lock:
            state = self._get_state(provider, model)
            state.daily_requests = max(state.daily_requests, max(0, count))

    def seed_daily_tokens(self, provider: str, tokens: int, model: str = "") -> None:
        """Seed today's token total from persisted logs for ``(provider, model)``."""
        with self._lock:
            state = self._get_state(provider, model)
            state.daily_tokens = max(state.daily_tokens, max(0, tokens))

    def seed_transient_errors(self, provider: str, count: int, model: str = "") -> None:
        """Seed today's transient error count from persisted logs for ``(provider, model)``."""
        with self._lock:
            state = self._get_state(provider, model)
            state.transient_errors = max(state.transient_errors, max(0, count))

    def record_counted_request(self, provider: str, *, model: str = "") -> None:
        """Increment daily request count (called only for HTTP 2xx or 429 responses)."""
        with self._lock:
            state = self._get_state(provider, model)
            state.daily_requests += 1

    def record_transient_error(self, provider: str, *, model: str = "") -> None:
        """Increment daily transient error count (5xx, timeout, connection errors)."""
        with self._lock:
            state = self._get_state(provider, model)
            state.transient_errors += 1

    def get_transient_errors(self, provider: str, model: str = "") -> int:
        """Return today's transient error count for ``(provider, model)``."""
        with self._lock:
            return self._get_state(provider, model).transient_errors

    def get_daily_usage(self, provider: str, model: str = "") -> tuple[int, int]:
        """Return ``(daily_requests, daily_tokens)`` for ``(provider, model)`` today."""
        with self._lock:
            state = self._get_state(provider, model)
            return state.daily_requests, state.daily_tokens

    def get_provider_daily_usage(self, provider: str) -> tuple[int, int]:
        """Return summed ``(daily_requests, daily_tokens)`` across all models of ``provider``."""
        with self._lock:
            matching_keys = [k for k in self._states if k[0] == provider]
            total_reqs = 0
            total_toks = 0
            for _, mod in matching_keys:
                st = self._get_state(provider, mod)
                total_reqs += st.daily_requests
                total_toks += st.daily_tokens
            return total_reqs, total_toks

    def list_tracked_models(self) -> list[tuple[str, str]]:
        """Return sorted ``(provider, model)`` keys currently tracked today."""
        with self._lock:
            today = self._day_fn()
            return sorted(
                (prov, mod)
                for (prov, mod), state in self._states.items()
                if state.day_key == today and mod
            )

    def acquire(
        self,
        provider: str,
        model: str = "",
        *,
        rpm: int,
        rpd: int,
        tpm: int,
        tpd: int | None = None,
        tpd_stop_reserve_fraction: float = 0.0,
        estimated_tokens: int = 0,
        count_request: bool = True,
    ) -> None:
        """Wait for RPM/TPM headroom and consume one request slot for ``(provider, model)``."""
        est_tok = max(0, estimated_tokens)
        label = _bucket_label(provider, model)
        while True:
            sleep_for = 0.0
            with self._lock:
                state = self._get_state(provider, model)
                if state.daily_requests >= rpd:
                    raise QuotaExhaustedError(
                        f"{label} reached configured daily request cap ({rpd} RPD)"
                    )
                if tpd is not None and tpd > 0:
                    remaining = tpd - state.daily_tokens
                    if remaining <= (tpd * tpd_stop_reserve_fraction):
                        raise DailyTokenBudgetExceededError(
                            f"{label} daily token budget low: "
                            f"{state.daily_tokens}/{tpd} tokens used "
                            f"(<= {tpd_stop_reserve_fraction:.0%} remaining)"
                        )

                now = self._clock()
                cutoff = now - 60.0
                while state.rpm_window and state.rpm_window[0] <= cutoff:
                    state.rpm_window.popleft()
                while state.tpm_window and state.tpm_window[0][0] <= cutoff:
                    state.tpm_window.popleft()

                if len(state.rpm_window) >= rpm:
                    sleep_for = max(sleep_for, (state.rpm_window[0] + 60.0) - now + 0.01)

                used_tokens = sum(tok for _, tok in state.tpm_window)
                if est_tok > 0 and state.tpm_window and (used_tokens + est_tok) > tpm:
                    needed = (used_tokens + est_tok) - tpm
                    freed = 0
                    for ts, tok in state.tpm_window:
                        freed += tok
                        if freed >= needed:
                            sleep_for = max(sleep_for, (ts + 60.0) - now + 0.01)
                            break

                if sleep_for <= 0.0:
                    state.rpm_window.append(now)
                    if est_tok > 0:
                        state.tpm_window.append((now, est_tok))
                    if count_request:
                        state.daily_requests += 1
                    return

            self._sleep(sleep_for)

    def record_actual_tokens(
        self,
        provider: str,
        actual_tokens: int,
        estimated_tokens: int,
        *,
        model: str = "",
    ) -> None:
        """Reconcile reserved TPM entry and accumulate ``daily_tokens`` per model."""
        est = max(0, estimated_tokens)
        if actual_tokens <= 0 and est <= 0:
            return
        with self._lock:
            state = self._get_state(provider, model)
            if actual_tokens > 0:
                state.daily_tokens += actual_tokens
            if actual_tokens > 0 and est > 0:
                for idx in range(len(state.tpm_window) - 1, -1, -1):
                    ts, tok = state.tpm_window[idx]
                    if tok == est:
                        state.tpm_window[idx] = (ts, actual_tokens)
                        return
            delta = actual_tokens - est
            if delta > 0:
                state.tpm_window.append((self._clock(), delta))

    def mark_exhausted(self, provider: str, rpd: int, *, model: str = "") -> None:
        """Mark ``(provider, model)`` daily quota exhausted on hard provider quota failure."""
        with self._lock:
            state = self._get_state(provider, model)
            state.daily_requests = max(state.daily_requests, rpd)
