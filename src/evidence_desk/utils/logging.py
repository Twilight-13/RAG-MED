"""Structured logging with per-run request/run ID context."""

import json
import logging
import sys
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_RUN_ID: ContextVar[str] = ContextVar("evidence_desk_run_id", default="-")

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def new_run_id() -> str:
    """Generate a short unique identifier for an execution run."""
    return uuid.uuid4().hex[:12]


def get_run_id() -> str:
    """Return the active run ID from context."""
    return _RUN_ID.get()


def set_run_id(run_id: str) -> None:
    """Set the active run ID in context."""
    _RUN_ID.set(run_id)


def _extract_extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    for key, value in record.__dict__.items():
        if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_"):
            extra[key] = value
    return extra


def _format_kv_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if not text or any(ch.isspace() or ch in ('"', "=") for ch in text):
        return json.dumps(text, ensure_ascii=False)
    return text


class StructuredFormatter(logging.Formatter):
    """Formats log records as single-line JSON or key=value strings."""

    def __init__(self, fmt_mode: str = "kv") -> None:
        super().__init__()
        if fmt_mode not in {"json", "kv"}:
            raise ValueError(f"Unsupported log format: {fmt_mode}")
        self.fmt_mode = fmt_mode

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="seconds")
        payload: dict[str, Any] = {
            "ts": timestamp,
            "level": record.levelname,
            "run_id": get_run_id(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(_extract_extra_fields(record))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)

        if self.fmt_mode == "json":
            return json.dumps(payload, ensure_ascii=False)
        return " ".join(f"{key}={_format_kv_value(val)}" for key, val in payload.items())


class _DynamicStderrHandler(logging.StreamHandler):
    """StreamHandler that always resolves sys.stderr dynamically."""

    def __init__(self) -> None:
        super().__init__(stream=sys.stderr)

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        _ = value


def configure_logging(
    level: str = "INFO",
    log_format: str = "kv",
    run_id: str | None = None,
) -> str:
    """Configure structured logging for evidence_desk and bind a run ID."""
    active_run_id = run_id or new_run_id()
    set_run_id(active_run_id)

    root = logging.getLogger("evidence_desk")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False
    root.handlers.clear()

    handler = _DynamicStderrHandler()
    handler.setFormatter(StructuredFormatter(fmt_mode=log_format))
    root.addHandler(handler)
    return active_run_id


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the evidence_desk namespace."""
    if name.startswith("evidence_desk"):
        return logging.getLogger(name)
    return logging.getLogger(f"evidence_desk.{name}")
