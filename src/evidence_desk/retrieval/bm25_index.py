"""Pure-Python/NumPy BM25 lexical index backed by rank-bm25."""

import json
import re
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization stripping punctuation."""
    return _BM25_TOKEN_RE.findall(text.lower())


class BM25Index:
    """BM25Okapi lexical index with JSON persistence."""

    FILENAME = "bm25_index.json"

    def __init__(self, tokenized_corpus: list[list[str]]) -> None:
        self.tokenized_corpus = tokenized_corpus
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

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
