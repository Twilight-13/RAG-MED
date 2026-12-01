"""LLM client layer for free-tier Gemini API and Groq OpenAI-compatible endpoints."""

from evidence_desk.llm.cache import LLMCache
from evidence_desk.llm.client import (
    LLMClient,
    LLMError,
    LLMJSONValidationError,
    LLMResponse,
    QuotaExhaustedError,
)
from evidence_desk.llm.config import (
    LLMConfig,
    LLMKeySettings,
    ModelQuotaOverride,
    ModelTarget,
    ProviderConfig,
    ResolvedModelLimits,
    RoleChainConfig,
    load_llm_config,
)
from evidence_desk.llm.rate_limit import (
    DailyTokenBudgetExceededError,
    ProviderRateLimiter,
)

__all__ = [
    "DailyTokenBudgetExceededError",
    "LLMCache",
    "LLMClient",
    "LLMConfig",
    "LLMError",
    "LLMJSONValidationError",
    "LLMKeySettings",
    "LLMResponse",
    "ModelQuotaOverride",
    "ModelTarget",
    "ProviderConfig",
    "ProviderRateLimiter",
    "QuotaExhaustedError",
    "ResolvedModelLimits",
    "RoleChainConfig",
    "load_llm_config",
]
