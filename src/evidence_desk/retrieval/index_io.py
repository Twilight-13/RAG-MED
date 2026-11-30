"""Index build, manifest generation, loading, and multi-mode search orchestration."""

import importlib.metadata
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, compute_corpus_sha256
from evidence_desk.ingestion.report import load_documents
from evidence_desk.retrieval.bm25_index import BM25Index
from evidence_desk.retrieval.chunking import (
    ChunkingConfig,
    ChunkRecord,
    chunk_corpus,
    format_citation_line,
    format_embed_text,
)
from evidence_desk.retrieval.embeddings import DEFAULT_EMBED_MODEL, Embedder, FastEmbedder
from evidence_desk.retrieval.hybrid import rrf_fuse
from evidence_desk.retrieval.vector_index import ExactNumpyIndex
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

SearchMode = Literal["dense", "bm25", "hybrid"]


@dataclass(frozen=True)
class SearchHit:
    """Single ranked retrieval hit with chunk record and score."""

    rank: int
    score: float
    chunk: ChunkRecord

    @property
    def citation(self) -> str:
        return format_citation_line(self.chunk)


@dataclass(frozen=True)
class SearchResult:
    """Ranked hits and per-stage latency telemetry in milliseconds."""

    query: str
    index_name: str
    mode: SearchMode
    hits: list[SearchHit]
    timings_ms: dict[str, float]


def _get_git_info() -> tuple[str, bool]:
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = sha_proc.stdout.strip() or "unknown"
        dirty = bool(status_proc.stdout.strip())
        return sha, dirty
    except Exception:
        return "unknown", False


def _package_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for pkg in ("fastembed", "numpy", "rank-bm25", "onnxruntime", "pydantic", "tokenizers"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _save_chunks_jsonl(path: Path, chunks: list[ChunkRecord]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    tmp_path.replace(path)
    return path


def load_chunks_jsonl(path: Path) -> list[ChunkRecord]:
    """Load ChunkRecord objects from chunks.jsonl."""
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")
    chunks: list[ChunkRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                chunks.append(ChunkRecord.model_validate_json(stripped))
    return chunks


def resolve_index_dir(index_ref: str | Path) -> Path:
    """Resolve an index name (e.g. 'section_256') or path to its artifact directory."""
    candidate = Path(index_ref)
    if candidate.exists() and candidate.is_dir():
        return candidate
    return Path("data") / "indexes" / str(index_ref)


def build_index(
    documents_path: Path,
    chunking_config: ChunkingConfig,
    out_dir: Path | None = None,
    embedder: Embedder | None = None,
    model_name: str = DEFAULT_EMBED_MODEL,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Chunk documents, build dense + BM25 indexes, and write manifest.json."""
    build_start = time.perf_counter()
    target_dir = out_dir or (Path("data") / "indexes" / chunking_config.name)
    target_dir.mkdir(parents=True, exist_ok=True)

    active_embedder = embedder or FastEmbedder(model_name=model_name)
    docs = load_documents(documents_path)
    _, corpus_sha256 = compute_corpus_sha256(documents_path)
    corpus_manifest_file = documents_path.parent / "corpus_manifest.json"
    if corpus_manifest_file.exists():
        expected_sha = json.loads(corpus_manifest_file.read_text(encoding="utf-8")).get(
            "corpus_sha256"
        )
        if expected_sha:
            assert_corpus_matches(expected_sha, documents_path=documents_path)
    git_sha, git_dirty = _get_git_info()

    chunk_start = time.perf_counter()
    chunks = chunk_corpus(docs, chunking_config, token_counter=active_embedder)
    chunk_seconds = time.perf_counter() - chunk_start

    embed_texts = [
        format_embed_text(chunk, prepend_header=chunking_config.prepend_header) for chunk in chunks
    ]
    embed_start = time.perf_counter()
    embeddings = active_embedder.embed_documents(embed_texts)
    embed_seconds = time.perf_counter() - embed_start

    bm25_start = time.perf_counter()
    bm25_index = BM25Index.build([chunk.text for chunk in chunks])
    bm25_seconds = time.perf_counter() - bm25_start

    vector_index = ExactNumpyIndex(embeddings)

    save_start = time.perf_counter()
    chunks_path = _save_chunks_jsonl(target_dir / "chunks.jsonl", chunks)
    emb_path = vector_index.save(target_dir)
    bm25_path = bm25_index.save(target_dir)
    save_seconds = time.perf_counter() - save_start

    build_seconds = time.perf_counter() - build_start

    file_sizes = {
        chunks_path.name: chunks_path.stat().st_size,
        emb_path.name: emb_path.stat().st_size,
        bm25_path.name: bm25_path.stat().st_size,
    }
    manifest: dict[str, Any] = {
        "index_name": chunking_config.name,
        "created_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "documents_path": str(documents_path),
        "chunking_config": {
            **chunking_config.model_dump(),
            "config_hash8": chunking_config.config_hash8(),
        },
        "model_name": active_embedder.model_name,
        "embedding_dim": active_embedder.dimension,
        "embedding_dtype": "float32",
        "query_prefix": active_embedder.query_prefix,
        "passage_prefix": active_embedder.passage_prefix,
        "rrf_k_default": rrf_k,
        "library_versions": _package_versions(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "corpus_sha256": corpus_sha256,
        "doc_count": len(docs),
        "chunk_count": len(chunks),
        "build_seconds": round(build_seconds, 4),
        "embed_seconds": round(embed_seconds, 4),
        "timings_seconds": {
            "chunk_seconds": round(chunk_seconds, 4),
            "embed_seconds": round(embed_seconds, 4),
            "bm25_seconds": round(bm25_seconds, 4),
            "save_seconds": round(save_seconds, 4),
            "build_seconds": round(build_seconds, 4),
        },
        "file_sizes_bytes": {
            **file_sizes,
            "total_bytes": sum(file_sizes.values()),
        },
    }

    manifest_path = target_dir / "manifest.json"
    tmp_manifest = target_dir / "manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(manifest_path)

    # Refresh manifest file size into returned dict without creating circular byte mismatch
    logger.info(
        "Index built",
        extra={
            "index": chunking_config.name,
            "docs": len(docs),
            "chunks": len(chunks),
            "build_s": round(build_seconds, 3),
            "embed_s": round(embed_seconds, 3),
        },
    )
    return manifest


def search_index(
    index_ref: str | Path,
    query: str,
    top_k: int = 5,
    mode: SearchMode = "hybrid",
    rrf_k: int | None = None,
    embedder: Embedder | None = None,
) -> SearchResult:
    """Search a built index in dense, bm25, or hybrid (RRF) mode."""
    total_start = time.perf_counter()
    index_dir = resolve_index_dir(index_ref)
    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Index manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    load_start = time.perf_counter()
    chunks = load_chunks_jsonl(index_dir / "chunks.jsonl")
    vector_index = ExactNumpyIndex.load(index_dir) if mode in {"dense", "hybrid"} else None
    bm25_index = BM25Index.load(index_dir) if mode in {"bm25", "hybrid"} else None
    load_ms = (time.perf_counter() - load_start) * 1000.0

    embed_ms = 0.0
    dense_ms = 0.0
    bm25_ms = 0.0
    fusion_ms = 0.0

    candidate_k = max(top_k * 5, 50) if mode == "hybrid" else top_k
    dense_hits: list[tuple[int, float]] = []
    bm25_hits: list[tuple[int, float]] = []

    if mode in {"dense", "hybrid"}:
        assert vector_index is not None
        active_embedder = embedder or FastEmbedder(model_name=manifest["model_name"])
        t0 = time.perf_counter()
        query_vec = active_embedder.embed_query(query)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        dense_hits = vector_index.search(query_vec, top_k=candidate_k)
        dense_ms = (time.perf_counter() - t1) * 1000.0

    if mode in {"bm25", "hybrid"}:
        assert bm25_index is not None
        t2 = time.perf_counter()
        bm25_hits = bm25_index.search(query, top_k=candidate_k)
        bm25_ms = (time.perf_counter() - t2) * 1000.0

    if mode == "dense":
        final_pairs = dense_hits[:top_k]
    elif mode == "bm25":
        final_pairs = bm25_hits[:top_k]
    else:
        t3 = time.perf_counter()
        effective_rrf_k = rrf_k if rrf_k is not None else int(manifest.get("rrf_k_default", 60))
        final_pairs = rrf_fuse([dense_hits, bm25_hits], k=effective_rrf_k, top_k=top_k)
        fusion_ms = (time.perf_counter() - t3) * 1000.0

    hits = [
        SearchHit(rank=rank, score=score, chunk=chunks[idx])
        for rank, (idx, score) in enumerate(final_pairs, start=1)
    ]
    total_ms = (time.perf_counter() - total_start) * 1000.0
    timings_ms = {
        "load_ms": round(load_ms, 2),
        "embed_ms": round(embed_ms, 2),
        "dense_ms": round(dense_ms, 2),
        "bm25_ms": round(bm25_ms, 2),
        "fusion_ms": round(fusion_ms, 2),
        "total_ms": round(total_ms, 2),
    }

    logger.info(
        "Search completed",
        extra={
            "index": manifest.get("index_name", index_dir.name),
            "mode": mode,
            "k": top_k,
            "hits": len(hits),
            **timings_ms,
        },
    )
    return SearchResult(
        query=query,
        index_name=str(manifest.get("index_name", index_dir.name)),
        mode=mode,
        hits=hits,
        timings_ms=timings_ms,
    )
