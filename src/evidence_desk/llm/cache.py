"""On-disk SHA-256 response cache for LLM chat completions."""

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_cache_key(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    params: dict[str, Any],
) -> str:
    """Compute a deterministic sha256 cache key over request inputs and params."""
    payload = {
        "provider": provider,
        "model": model,
        "messages": messages,
        "params": params,
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class LLMCache:
    """JSON file cache keyed by sha256(provider, model, messages, params)."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._entry_path(key)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)
        return path
