"""Application settings and corpus YAML configuration."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LogSettings(BaseSettings):
    """Logging settings loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = Field(default="INFO")
    log_format: Literal["json", "kv"] = Field(default="kv")


class Settings(LogSettings):
    """Runtime settings for NCBI E-Utilities access and logging."""

    ncbi_email: str
    ncbi_api_key: str | None = Field(default=None)
    ncbi_tool: str = Field(default="evidence-desk")

    @field_validator("ncbi_email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
            raise ValueError("NCBI_EMAIL must be a valid email address")
        return cleaned

    @field_validator("ncbi_api_key", mode="before")
    @classmethod
    def normalize_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("ncbi_tool")
    @classmethod
    def validate_tool(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or " " in cleaned:
            raise ValueError("NCBI_TOOL must be a non-empty string with no spaces")
        return cleaned


class MedicalCorpusConfig(BaseModel):
    """Configuration for the medical literature ingestion pack."""

    topic: str
    license_allowlist: list[str] = Field(default_factory=lambda: ["CC BY", "CC0"])
    max_articles: int = Field(default=400, ge=1)
    sample_articles: int = Field(default=20, ge=1)
    min_words: int = Field(default=800, ge=0)
    exclude_article_types: list[str] = Field(
        default_factory=lambda: [
            "correction",
            "retraction",
            "erratum",
            "expression-of-concern",
            "article-commentary",
            "editorial",
            "letter",
            "news",
        ]
    )
    preferred_article_types: list[str] = Field(
        default_factory=lambda: [
            "review",
            "systematic review",
            "meta-analysis",
            "guideline",
            "practice guideline",
            "consensus",
        ]
    )
    recent_years_window: int = Field(default=5, ge=0)
    output_dir: Path = Field(default=Path("data/medical"))
    cache_dir: Path = Field(default=Path("data/medical/cache/jats"))
    documents_path: Path = Field(default=Path("data/medical/documents.jsonl"))
    corpus_manifest_path: Path = Field(default=Path("data/medical/corpus_manifest.json"))
    report_path: Path = Field(default=Path("docs/corpus_report.md"))
    eutils_base_url: str = Field(default="https://eutils.ncbi.nlm.nih.gov/entrez/eutils")
    request_timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=5, ge=0)
    batch_size: int = Field(default=20, ge=1, le=200)

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("topic must be a non-empty string")
        return cleaned

    @field_validator("license_allowlist")
    @classmethod
    def validate_allowlist(cls, values: list[str]) -> list[str]:
        allowed = {"CC BY", "CC0"}
        normalized: list[str] = []
        for item in values:
            norm = item.strip().upper()
            if norm not in allowed:
                raise ValueError(
                    f"Unsupported license '{item}' in allowlist; "
                    f"only {sorted(allowed)} are permitted"
                )
            if norm not in normalized:
                normalized.append(norm)
        if not normalized:
            raise ValueError("license_allowlist cannot be empty")
        return normalized


def load_corpus_config(path: Path) -> MedicalCorpusConfig:
    """Load and validate a YAML corpus configuration file."""
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return MedicalCorpusConfig.model_validate(raw)
