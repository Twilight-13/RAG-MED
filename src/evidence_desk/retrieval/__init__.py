"""Retrieval package exporting canonical text, chunking, embeddings, indexes, and search."""

from evidence_desk.retrieval.bm25_index import BM25Index, tokenize_bm25
from evidence_desk.retrieval.canonical import CanonicalDocument, SectionSpan, canonical_text
from evidence_desk.retrieval.chunking import (
    CHUNKERS,
    ApproximateTokenCounter,
    ChunkingConfig,
    ChunkRecord,
    TokenCounter,
    chunk_corpus,
    chunk_document,
    format_citation_line,
    format_embed_text,
    load_chunking_config,
)
from evidence_desk.retrieval.embeddings import (
    DEFAULT_EMBED_MODEL,
    Embedder,
    FakeEmbedder,
    FastEmbedder,
    resolve_model_prefixes,
)
from evidence_desk.retrieval.hybrid import rrf_fuse
from evidence_desk.retrieval.index_io import (
    SearchHit,
    SearchMode,
    SearchResult,
    build_index,
    search_index,
)
from evidence_desk.retrieval.vector_index import ExactNumpyIndex, VectorIndex

__all__ = [
    "CHUNKERS",
    "DEFAULT_EMBED_MODEL",
    "ApproximateTokenCounter",
    "BM25Index",
    "CanonicalDocument",
    "ChunkRecord",
    "ChunkingConfig",
    "Embedder",
    "ExactNumpyIndex",
    "FakeEmbedder",
    "FastEmbedder",
    "SearchHit",
    "SearchMode",
    "SearchResult",
    "SectionSpan",
    "TokenCounter",
    "VectorIndex",
    "build_index",
    "canonical_text",
    "chunk_corpus",
    "chunk_document",
    "format_citation_line",
    "format_embed_text",
    "load_chunking_config",
    "resolve_model_prefixes",
    "rrf_fuse",
    "search_index",
    "tokenize_bm25",
]
