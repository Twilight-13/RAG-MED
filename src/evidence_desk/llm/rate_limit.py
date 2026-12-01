"""Per-provider RPM, TPM, and RPD rate limiter."""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime


class QuotaExhaustedError(RuntimeError):
    """Raised when a provider's configured daily request cap or quota is exhausted."""


class DailyTokenBudgetExceededError(QuotaExhaustedError):
    """Raised when remaining daily token budget drops below the reserve threshold."""


@dataclass
class _ProviderBudgetState:
    rpm_window: deque[float] = field(default_factory=deque)
    tpm_window: deque[tuple[float, int]] = field(default_factory=deque)
    day_key: str = ""
    daily_requests: int = 0
    daily_tokens: int = 0


class ProviderRateLimiter:
    """Thread-safe per-provider rate limiter enforcing RPM, TPM, and RPD limits."""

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
        self._states: dict[str, _ProviderBudgetState] = {}

    def _get_state(self, provider: str) -> _ProviderBudgetState:
        today = self._day_fn()
        state = self._states.get(provider)
        if state is None:
            state = _ProviderBudgetState(day_key=today)
            self._states[provider] = state
        elif state.day_key != today:
            state.day_key = today
            state.daily_requests = 0
            state.daily_tokens = 0
            state.rpm_window.clear()
            state.tpm_window.clear()
        return state

    def seed_daily_count(self, provider: str, count: int) -> None:
        """Seed today's request count from persisted logs so restarts honor daily caps."""
        with self._lock:
            state = self._get_state(provider)
            state.daily_requests = max(state.daily_requests, count)

    def seed_daily_tokens(self, provider: str, tokens: int) -> None:
        """Seed today's token total from persisted logs so restarts honor daily budgets."""
        with self._lock:
            state = self._get_state(provider)
            state.daily_tokens = max(state.daily_tokens, max(0, tokens))

    def get_daily_usage(self, provider: str) -> tuple[int, int]:
        """Return ``(daily_requests, daily_tokens)`` for ``provider`` on the current day."""
        with self._lock:
            state = self._get_state(provider)
            return state.daily_requests, state.daily_tokens

    def acquire(
        self,
        provider: str,
        *,
        rpm: int,
        rpd: int,
        tpm: int,
        tpd: int | None = None,
        tpd_stop_reserve_fraction: float = 0.0,
        estimated_tokens: int = 0,
    ) -> None:
        """Wait for RPM/TPM headroom and consume one request slot under RPD/TPD."""
        est_tok = max(0, estimated_tokens)
        while True:
            sleep_for = 0.0
            with self._lock:
                state = self._get_state(provider)
                if state.daily_requests >= rpd:
                    raise QuotaExhaustedError(
                        f"Provider '{provider}' reached configured daily request cap ({rpd} RPD)"
                    )
                if tpd is not None and tpd > 0:
                    remaining = tpd - state.daily_tokens
                    if remaining <= (tpd * tpd_stop_reserve_fraction):
                        raise DailyTokenBudgetExceededError(
                            f"Provider '{provider}' daily token budget low: "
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
                    # Release enough oldest token entries to fit est_tok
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
                    state.daily_requests += 1
                    return

            self._sleep(sleep_for)

    def record_actual_tokens(
        self, provider: str, actual_tokens: int, estimated_tokens: int
    ) -> None:
        """Reconcile the reserved TPM entry and accumulate daily_tokens from response usage."""
        est = max(0, estimated_tokens)
        if actual_tokens <= 0 and est <= 0:
            return
        with self._lock:
            state = self._get_state(provider)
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

    def mark_exhausted(self, provider: str, rpd: int) -> None:
        """Mark provider daily quota exhausted when provider reports hard quota failure."""
        with self._lock:
            state = self._get_state(provider)
            state.daily_requests = max(state.daily_requests, rpd)
