"""Embedder protocol, ONNX FastEmbedder, and deterministic offline FakeEmbedder."""

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from evidence_desk.retrieval.chunking import ApproximateTokenCounter

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Official model card retrieval instruction prefixes (verified against Hugging Face & fastembed)
_MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "baai/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "baai/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "baai/bge-large-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake/snowflake-arctic-embed-s": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: "),
}

_FAKE_TOKEN_RE = re.compile(r"[a-z0-9]+")


def resolve_model_prefixes(model_name: str) -> tuple[str, str]:
    """Return (query_prefix, passage_prefix) for a supported retrieval embedding model."""
    return _MODEL_PREFIXES.get(model_name.strip().lower(), ("", ""))


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return (vectors / norms).astype(np.float32, copy=False)


class Embedder(Protocol):
    """Protocol implemented by both production ONNX and offline test embedders."""

    model_name: str
    dimension: int
    query_prefix: str
    passage_prefix: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...

    def count_tokens(self, text: str) -> int: ...

    def count_tokens_batch(self, texts: Sequence[str]) -> list[int]: ...


class FastEmbedder:
    """CPU ONNX embedding wrapper using Qdrant fastembed and untruncated HF token counting."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        batch_size: int = 64,
    ) -> None:
        from fastembed import TextEmbedding

        supported = {
            entry["model"].lower(): entry for entry in TextEmbedding.list_supported_models()
        }
        entry = supported.get(model_name.strip().lower())
        if entry is None:
            raise ValueError(f"Model '{model_name}' is not in fastembed's supported models list")

        self.model_name = entry["model"]
        self.dimension = int(entry["dim"])
        self.query_prefix, self.passage_prefix = resolve_model_prefixes(self.model_name)
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.local_files_only = local_files_only
        self.batch_size = batch_size
        self._model: TextEmbedding | None = None
        self._raw_tokenizer = None

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
        return self._model

    def _get_raw_tokenizer(self):
        if self._raw_tokenizer is None:
            from tokenizers import Tokenizer

            model = self._get_model()
            inner = model.model
            # Ensure model files/tokenizer exist on disk without forcing an ONNX session yet
            if hasattr(inner, "_ensure_tokenizer"):
                inner._ensure_tokenizer()
            tokenizer_path = Path(inner._model_dir) / "tokenizer.json"
            tok = Tokenizer.from_file(str(tokenizer_path))
            # fastembed enables 512-token truncation internally; disable it for true span counting
            tok.no_truncation()
            tok.no_padding()
            self._raw_tokenizer = tok
        return self._raw_tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        tok = self._get_raw_tokenizer()
        return len(tok.encode(text, add_special_tokens=False).ids)

    def count_tokens_batch(self, texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        tok = self._get_raw_tokenizer()
        encodings = tok.encode_batch(list(texts), add_special_tokens=False)
        return [len(enc.ids) for enc in encodings]

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._get_model()
        prefixed = [f"{self.passage_prefix}{text}" for text in texts]
        vectors = np.asarray(
            list(model.passage_embed(prefixed, batch_size=self.batch_size)),
            dtype=np.float32,
        )
        return _l2_normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._get_model()
        prefixed = f"{self.query_prefix}{query}"
        vectors = np.asarray(list(model.query_embed(prefixed)), dtype=np.float32)
        return _l2_normalize(vectors)[0]


class FakeEmbedder:
    """Deterministic hash-based embedder for offline unit tests and CI."""

    def __init__(self, dimension: int = 64, model_name: str = "fake-hash-v1") -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.query_prefix = ""
        self.passage_prefix = ""
        self._counter = ApproximateTokenCounter()

    def count_tokens(self, text: str) -> int:
        return self._counter.count_tokens(text)

    def count_tokens_batch(self, texts: Sequence[str]) -> list[int]:
        return self._counter.count_tokens_batch(texts)

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = _FAKE_TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(text) for text in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)
