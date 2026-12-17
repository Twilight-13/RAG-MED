"""Cross-encoder reranker interface using fastembed TextCrossEncoder and offline FakeReranker."""

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from evidence_desk.retrieval.bm25_index import tokenize_bm25

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
SUPPORTED_SMALL_RERANKERS: tuple[str, ...] = (
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "jinaai/jina-reranker-v1-tiny-en",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Reranker(Protocol):
    """Protocol implemented by ONNX cross-encoder and deterministic offline test rerankers."""

    model_name: str

    def warmup(self) -> None: ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...


class FastEmbedReranker:
    """CPU ONNX cross-encoder reranker powered by Qdrant fastembed ``TextCrossEncoder``."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        batch_size: int = 32,
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        supported = {
            entry["model"].lower(): entry for entry in TextCrossEncoder.list_supported_models()
        }
        entry = supported.get(model_name.strip().lower())
        if entry is None:
            raise ValueError(
                f"Reranker model '{model_name}' is not in fastembed TextCrossEncoder models"
            )
        self.model_name: str = entry["model"]
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.local_files_only = local_files_only
        self.batch_size = batch_size
        self._model: TextCrossEncoder | None = None

    def _get_model(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
        return self._model

    def warmup(self) -> None:
        """Load ONNX session and execute a tiny warmup pass."""
        self.rerank("Parkinson disease warmup query", ["Parkinson disease warmup passage."])

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score each candidate document cleanly for ``query`` in input order."""
        if not documents:
            return []
        model = self._get_model()
        scores = model.rerank(query, list(documents), batch_size=self.batch_size)
        return [float(score) for score in scores]


class FakeReranker:
    """Deterministic lexical-overlap cross-encoder mock for offline unit and CLI tests."""

    def __init__(self, model_name: str = "fake-reranker") -> None:
        self.model_name = model_name

    def warmup(self) -> None:
        return None

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        q_terms = set(tokenize_bm25(query))
        scores: list[float] = []
        for doc in documents:
            d_terms = set(_TOKEN_RE.findall(doc.lower()))
            overlap = len(q_terms & d_terms) / max(len(q_terms), 1)
            digest = hashlib.sha256(f"{query}\n{doc}".encode()).digest()
            tiebreak = (int.from_bytes(digest[:4], "big") / 2**32) * 1e-4
            scores.append(float(overlap + tiebreak))
        return scores
