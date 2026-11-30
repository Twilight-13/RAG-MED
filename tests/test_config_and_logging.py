"""Unit tests for configuration validation and structured logging."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evidence_desk.config.settings import MedicalCorpusConfig, Settings, load_corpus_config
from evidence_desk.utils.logging import configure_logging, get_logger


def test_load_default_medical_yaml() -> None:
    cfg = load_corpus_config(Path("configs/medical.yaml"))
    assert cfg.topic == "Parkinson's disease"
    assert cfg.license_allowlist == ["CC BY", "CC0"]
    assert cfg.max_articles == 400


def test_medical_config_rejects_disallowed_license() -> None:
    with pytest.raises(ValidationError):
        MedicalCorpusConfig(topic="Asthma", license_allowlist=["CC BY-NC"])


def test_settings_requires_email_and_normalizes_empty_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("NCBI_EMAIL", "dev@example.org")
    monkeypatch.setenv("NCBI_API_KEY", "   ")
    settings = Settings(_env_file=None)
    assert settings.ncbi_email == "dev@example.org"
    assert settings.ncbi_api_key is None


def test_structured_logging_json_and_kv(capsys: pytest.CaptureFixture[str]) -> None:
    run_id = configure_logging(level="INFO", log_format="json", run_id="run123")
    assert run_id == "run123"
    logger = get_logger("test")
    logger.info("hello world", extra={"pmcid": "PMC1"})
    out = capsys.readouterr().err.strip()
    parsed = json.loads(out)
    assert parsed["run_id"] == "run123"
    assert parsed["msg"] == "hello world"
    assert parsed["pmcid"] == "PMC1"

    configure_logging(level="INFO", log_format="kv", run_id="run456")
    logger.info("kv event", extra={"count": 5})
    kv_out = capsys.readouterr().err.strip()
    assert "run_id=run456" in kv_out
    assert 'msg="kv event"' in kv_out
    assert "count=5" in kv_out
