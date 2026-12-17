"""Lexical BM25 index backends (rank-bm25 and bm25s) sharing deterministic tokenization."""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from rank_bm25 import BM25Okapi

BM25Backend = Literal["rank_bm25", "bm25s"]

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization stripping punctuation."""
    return _BM25_TOKEN_RE.findall(text.lower())


def normalize_bm25_backend(backend: str) -> BM25Backend:
    """Normalize backend aliases ('rank-bm25', 'rank_bm25', 'bm25s') to BM25Backend."""
    cleaned = backend.strip().lower().replace("-", "_")
    if cleaned not in {"rank_bm25", "bm25s"}:
        raise ValueError(f"Unsupported BM25 backend '{backend}'; expected rank_bm25 or bm25s")
    return cleaned  # type: ignore[return-value]


class LexicalIndex(Protocol):
    """Protocol implemented by both rank-bm25 and bm25s lexical indexes."""

    @property
    def size(self) -> int: ...

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]: ...

    def save(self, directory: Path) -> Path: ...


class BM25Index:
    """BM25Okapi lexical index backed by rank-bm25 with JSON persistence."""

    FILENAME = "bm25_index.json"

    def __init__(self, tokenized_corpus: list[list[str]]) -> None:
        self.tokenized_corpus = tokenized_corpus
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @property
    def size(self) -> int:
        return len(self.tokenized_corpus)

    @classmethod
    def build(cls, texts: Sequence[str]) -> "BM25Index":
        tokenized = [tokenize_bm25(text) for text in texts]
        return cls(tokenized)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if top_k <= 0 or self._bm25 is None:
            return []
        q_tokens = tokenize_bm25(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        positives = [
            (int(idx), float(score)) for idx, score in enumerate(scores) if float(score) > 0.0
        ]
        if not positives and len(self.tokenized_corpus) <= 2:
            # BM25Okapi assigns idf=0 when N=2 and df=1; fall back to lexical overlap
            q_set = set(q_tokens)
            positives = [
                (idx, float(sum(1 for tok in doc_tokens if tok in q_set)))
                for idx, doc_tokens in enumerate(self.tokenized_corpus)
                if any(tok in q_set for tok in doc_tokens)
            ]
        positives.sort(key=lambda item: (-item[1], item[0]))
        return positives[:top_k]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        out_path = directory / self.FILENAME
        tmp_path = directory / f"{self.FILENAME}.tmp"
        payload = {
            "library": "rank-bm25",
            "algorithm": "BM25Okapi",
            "tokenizer": "lowercase_alphanumeric",
            "corpus": self.tokenized_corpus,
        }
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(out_path)
        return out_path

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        path = directory / cls.FILENAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload["corpus"])


class BM25SIndex:
    """Eager sparse BM25 index backed by ``bm25s`` using Robertson IDF (``N > 2``)."""

    DIRNAME = "bm25s_index"
    META_FILENAME = "meta.json"

    def __init__(self, retriever, corpus_size: int, method: str = "robertson") -> None:
        self._retriever = retriever
        self._corpus_size = corpus_size
        self._method = method

    @property
    def size(self) -> int:
        return self._corpus_size

    @property
    def method(self) -> str:
        return self._method

    @classmethod
    def from_tokenized(cls, tokenized_corpus: list[list[str]]) -> "BM25SIndex":
        import bm25s

        corpus_size = len(tokenized_corpus)
        if not tokenized_corpus:
            return cls(retriever=None, corpus_size=0, method="robertson")
        # Robertson IDF yields 0 for df=1 when N<=2; keep Lucene on tiny 1-2 doc fixtures
        method = "robertson" if corpus_size > 2 else "lucene"
        retriever = bm25s.BM25(method=method)
        # bm25s rejects empty inner doc token lists if corpus has zero vocab
        safe_tokens = [toks if toks else [""] for toks in tokenized_corpus]
        retriever.index(safe_tokens, create_empty_token=True, show_progress=False)
        return cls(retriever=retriever, corpus_size=corpus_size, method=method)

    @classmethod
    def build(cls, texts: Sequence[str]) -> "BM25SIndex":
        return cls.from_tokenized([tokenize_bm25(text) for text in texts])

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if top_k <= 0 or self._retriever is None or self._corpus_size == 0:
            return []
        q_tokens = tokenize_bm25(query)
        if not q_tokens:
            return []
        k_req = min(top_k, self._corpus_size)
        results = self._retriever.retrieve([q_tokens], k=k_req, show_progress=False)
        ids_arr, scores_arr = results[0], results[1]
        positives = [
            (int(doc_idx), float(score))
            for doc_idx, score in zip(ids_arr[0], scores_arr[0], strict=True)
            if float(score) > 0.0
        ]
        positives.sort(key=lambda item: (-item[1], item[0]))
        return positives[:top_k]

    def save(self, directory: Path) -> Path:
        out_dir = directory / self.DIRNAME
        out_dir.mkdir(parents=True, exist_ok=True)
        if self._retriever is not None:
            self._retriever.save(str(out_dir), allow_pickle=False, show_progress=False)
        meta_path = out_dir / self.META_FILENAME
        meta_tmp = out_dir / f"{self.META_FILENAME}.tmp"
        meta_tmp.write_text(
            json.dumps(
                {
                    "library": "bm25s",
                    "method": self._method,
                    "tokenizer": "lowercase_alphanumeric",
                    "corpus_size": self._corpus_size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        meta_tmp.replace(meta_path)
        return out_dir

    @classmethod
    def load(cls, directory: Path) -> "BM25SIndex":
        import bm25s

        out_dir = directory / cls.DIRNAME
        meta = json.loads((out_dir / cls.META_FILENAME).read_text(encoding="utf-8"))
        corpus_size = int(meta["corpus_size"])
        method = str(meta.get("method", "robertson"))
        if corpus_size == 0:
            return cls(retriever=None, corpus_size=0, method=method)
        retriever = bm25s.BM25.load(
            str(out_dir), load_corpus=False, mmap=False, allow_pickle=False, show_progress=False
        )
        return cls(retriever=retriever, corpus_size=corpus_size, method=method)


def load_lexical_index(
    directory: Path,
    backend: str = "rank_bm25",
    *,
    fallback_texts: Sequence[str] | None = None,
) -> LexicalIndex:
    """Load requested lexical backend, lazily materializing bm25s from existing corpus tokens."""
    norm_backend = normalize_bm25_backend(backend)
    if norm_backend == "rank_bm25":
        json_path = directory / BM25Index.FILENAME
        if json_path.exists():
            return BM25Index.load(directory)
        if fallback_texts is not None:
            idx = BM25Index.build(fallback_texts)
            idx.save(directory)
            return idx
        raise FileNotFoundError(f"BM25 index not found: {json_path}")

    meta_path = directory / BM25SIndex.DIRNAME / BM25SIndex.META_FILENAME
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_method = "robertson" if int(meta.get("corpus_size", 0)) > 2 else "lucene"
        if meta.get("method") == expected_method:
            return BM25SIndex.load(directory)

    rank_json = directory / BM25Index.FILENAME
    if rank_json.exists():
        payload = json.loads(rank_json.read_text(encoding="utf-8"))
        idx = BM25SIndex.from_tokenized(payload["corpus"])
        idx.save(directory)
        return idx

    if fallback_texts is not None:
        idx = BM25SIndex.build(fallback_texts)
        idx.save(directory)
        return idx

    raise FileNotFoundError(f"BM25S index and fallback tokens not found in {directory}")
