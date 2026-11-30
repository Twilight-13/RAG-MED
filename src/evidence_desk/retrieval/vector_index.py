"""VectorIndex protocol and exact NumPy cosine-similarity index."""

from pathlib import Path
from typing import Protocol

import numpy as np


class VectorIndex(Protocol):
    """Protocol for dense vector similarity search."""

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[int, float]]: ...

    def save(self, directory: Path) -> Path: ...


class ExactNumpyIndex:
    """Exact cosine-similarity index backed by float32 L2-normalized NumPy vectors.

    Note on scaling: vectors are stored in float32 for exact baseline precision; for
    larger corpora (>100k chunks), quantizing to float16 halves memory/disk with minor
    cosine precision trade-offs, or an ANN index (e.g., HNSW/FAISS) can be substituted.
    """

    FILENAME = "embeddings.npy"

    def __init__(self, embeddings: np.ndarray) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        self.embeddings = (arr / norms).astype(np.float32, copy=False)

    @property
    def size(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dimension(self) -> int:
        return int(self.embeddings.shape[1])

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        if top_k <= 0 or self.embeddings.shape[0] == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        scores = self.embeddings @ q
        k = min(top_k, scores.shape[0])
        if k == scores.shape[0]:
            top_indices = np.arange(scores.shape[0])
        else:
            top_indices = np.argpartition(scores, -k)[-k:]

        ranked = sorted(
            ((int(idx), float(scores[idx])) for idx in top_indices),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:k]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        out_path = directory / self.FILENAME
        tmp_path = directory / f"{self.FILENAME}.tmp"
        with tmp_path.open("wb") as handle:
            np.save(handle, self.embeddings)
        tmp_path.replace(out_path)
        return out_path

    @classmethod
    def load(cls, directory: Path) -> "ExactNumpyIndex":
        path = directory / cls.FILENAME
        embeddings = np.load(path, allow_pickle=False)
        return cls(embeddings)
