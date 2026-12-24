"""Configuration models and API key loading for Gemini and Groq LLM endpoints."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AllowedProvider = Literal["gemini", "groq"]
AllowedRole = Literal["question_gen", "judge", "self_contained", "answerer"]
StructuredOutputMode = Literal["json_schema", "json_object", "prompt_only"]


class LLMKeySettings(BaseSettings):
    """API keys loaded from environment or .env (never logged or committed)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str | None = Field(default=None)
    groq_api_key: str | None = Field(default=None)

    @field_validator("gemini_api_key", "groq_api_key", mode="before")
    @classmethod
    def _normalize_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class ModelQuotaOverride(BaseModel):
    """Optional per-model rate-limit and structured-output overrides under a provider."""

    rpm: int | None = Field(default=None, ge=1)
    rpd: int | None = Field(default=None, ge=1)
    tpm: int | None = Field(default=None, ge=1)
    tpd: int | None = Field(default=None, ge=1)
    tpd_stop_reserve_fraction: float | None = Field(default=None, ge=0.0, lt=1.0)
    structured_output: StructuredOutputMode | None = None


class ResolvedModelLimits(BaseModel):
    """Effective rate limits for a single (provider, model) pair."""

    rpm: int
    rpd: int
    tpm: int
    tpd: int | None
    tpd_stop_reserve_fraction: float


class ProviderConfig(BaseModel):
    """Endpoint and rate-limit configuration for an OpenAI-compatible provider."""

    base_url: str
    api_key_env: str
    rpm: int = Field(ge=1)
    rpd: int = Field(ge=1)
    tpm: int = Field(default=250_000, ge=1)
    tpd: int | None = Field(default=None, ge=1)
    tpd_stop_reserve_fraction: float = Field(default=0.10, ge=0.0, lt=1.0)
    models: dict[str, ModelQuotaOverride] = Field(default_factory=dict)
    structured_output: StructuredOutputMode = "json_schema"
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=4, ge=0)

    def structured_output_for_model(self, model: str) -> StructuredOutputMode:
        """Return effective structured-output mode for ``model`` under this provider."""
        override = self.models.get(model)
        if override is not None and override.structured_output is not None:
            return override.structured_output
        return self.structured_output

    def limits_for_model(self, model: str) -> ResolvedModelLimits:
        """Return effective rate limits combining provider defaults with model overrides."""
        override = self.models.get(model)
        if override is None:
            return ResolvedModelLimits(
                rpm=self.rpm,
                rpd=self.rpd,
                tpm=self.tpm,
                tpd=self.tpd,
                tpd_stop_reserve_fraction=self.tpd_stop_reserve_fraction,
            )
        return ResolvedModelLimits(
            rpm=override.rpm if override.rpm is not None else self.rpm,
            rpd=override.rpd if override.rpd is not None else self.rpd,
            tpm=override.tpm if override.tpm is not None else self.tpm,
            tpd=override.tpd if override.tpd is not None else self.tpd,
            tpd_stop_reserve_fraction=(
                override.tpd_stop_reserve_fraction
                if override.tpd_stop_reserve_fraction is not None
                else self.tpd_stop_reserve_fraction
            ),
        )


class ModelTarget(BaseModel):
    """Single provider + model target with default generation parameters."""

    provider: AllowedProvider
    model: str
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1)
    reasoning_effort: str | None = None


class RoleChainConfig(BaseModel):
    """Primary pinned model plus optional live-demo fallback chain for a role."""

    primary: ModelTarget
    fallbacks: list[ModelTarget] = Field(default_factory=list)


class LLMConfig(BaseModel):
    """Top-level configuration loaded from configs/llm.yaml."""

    providers: dict[AllowedProvider, ProviderConfig]
    roles: dict[AllowedRole, RoleChainConfig]
    cache_dir: Path = Field(default=Path("data/cache/llm"))
    calls_log_path: Path = Field(default=Path("logs/llm_calls.jsonl"))


def load_llm_config(path: Path = Path("configs/llm.yaml")) -> LLMConfig:
    """Load and validate configs/llm.yaml."""
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return LLMConfig.model_validate(raw)
