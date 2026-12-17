"""Index build, manifest generation, loading, reranking, and multi-mode search orchestration."""

import importlib.metadata
import json
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, compute_corpus_sha256
from evidence_desk.ingestion.report import load_documents
from evidence_desk.retrieval.bm25_index import (
    BM25Backend,
    BM25Index,
    BM25SIndex,
    LexicalIndex,
    load_lexical_index,
    normalize_bm25_backend,
)
from evidence_desk.retrieval.chunking import (
    ChunkingConfig,
    ChunkRecord,
    chunk_corpus,
    format_citation_line,
    format_embed_text,
    load_chunking_config,
)
from evidence_desk.retrieval.embeddings import DEFAULT_EMBED_MODEL, Embedder, FastEmbedder
from evidence_desk.retrieval.hybrid import rrf_fuse
from evidence_desk.retrieval.reranker import DEFAULT_RERANK_MODEL, FastEmbedReranker, Reranker
from evidence_desk.retrieval.vector_index import ExactNumpyIndex
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

SearchMode = Literal["dense", "bm25", "hybrid", "dense+rerank", "hybrid+rerank"]
DEFAULT_FUSION_POOL_K = 30
DEFAULT_RERANK_POOL_K = 30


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
    top1_dense_cosine: float | None = None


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
    for pkg in (
        "fastembed",
        "numpy",
        "rank-bm25",
        "bm25s",
        "mlflow",
        "onnxruntime",
        "pydantic",
        "tokenizers",
    ):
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
    bm25s_index = BM25SIndex.from_tokenized(bm25_index.tokenized_corpus)
    bm25_seconds = time.perf_counter() - bm25_start

    vector_index = ExactNumpyIndex(embeddings)

    save_start = time.perf_counter()
    chunks_path = _save_chunks_jsonl(target_dir / "chunks.jsonl", chunks)
    emb_path = vector_index.save(target_dir)
    bm25_path = bm25_index.save(target_dir)
    bm25s_index.save(target_dir)
    save_seconds = time.perf_counter() - save_start

    build_seconds = time.perf_counter() - build_start
    total_tokens = sum(chunk.n_tokens for chunk in chunks)
    chunks_per_sec = (len(chunks) / embed_seconds) if embed_seconds > 0 else 0.0
    tokens_per_sec = (total_tokens / embed_seconds) if embed_seconds > 0 else 0.0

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
        "total_tokens": total_tokens,
        "build_seconds": round(build_seconds, 4),
        "embed_seconds": round(embed_seconds, 4),
        "throughput": {
            "chunks_per_sec": round(chunks_per_sec, 2),
            "tokens_per_sec": round(tokens_per_sec, 2),
        },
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


def apply_per_doc_cap(
    pairs: Sequence[tuple[int, float]],
    chunks: Sequence[ChunkRecord],
    cap: int | None,
    top_k: int,
) -> list[tuple[int, float]]:
    """Enforce optional max chunks per document in final ranked results."""
    if top_k <= 0:
        return []
    if cap is None:
        return list(pairs[:top_k])
    if cap <= 0:
        raise ValueError("per_doc_cap must be a positive integer or None")

    counts: dict[str, int] = defaultdict(int)
    capped: list[tuple[int, float]] = []
    for idx, score in pairs:
        pmcid = chunks[idx].pmcid
        if counts[pmcid] >= cap:
            continue
        counts[pmcid] += 1
        capped.append((idx, score))
        if len(capped) >= top_k:
            break
    return capped


def build_all_indexes(
    *,
    documents_path: Path,
    configs_dir: Path = Path("configs/chunking"),
    out_base_dir: Path = Path("data/indexes"),
    corpus_manifest_path: Path | None = None,
    embedder: Embedder | None = None,
    model_name: str = DEFAULT_EMBED_MODEL,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Build indexes for all chunking configs, skipping any whose corpus_sha256 & model match."""
    manifest_path = corpus_manifest_path or (documents_path.parent / "corpus_manifest.json")
    if manifest_path.exists():
        expected_sha = str(
            json.loads(manifest_path.read_text(encoding="utf-8")).get("corpus_sha256", "")
        )
        if expected_sha:
            assert_corpus_matches(expected_sha, documents_path=documents_path)
    else:
        _, expected_sha = compute_corpus_sha256(documents_path)

    active_embedder = embedder or FastEmbedder(model_name=model_name)
    yaml_files = sorted(configs_dir.glob("*.yaml"))
    if not yaml_files:
        raise FileNotFoundError(f"No chunking YAML configs found in {configs_dir}")

    results: list[dict[str, Any]] = []
    for cfg_file in yaml_files:
        chunk_cfg = load_chunking_config(cfg_file)
        target_dir = out_base_dir / chunk_cfg.name
        idx_manifest_file = target_dir / "manifest.json"
        if idx_manifest_file.exists():
            existing = json.loads(idx_manifest_file.read_text(encoding="utf-8"))
            if (
                existing.get("corpus_sha256") == expected_sha
                and existing.get("model_name") == active_embedder.model_name
            ):
                logger.info(
                    "Skipped index build (corpus_sha256 matches)",
                    extra={"index": chunk_cfg.name, "corpus_sha256": expected_sha[:12]},
                )
                results.append(
                    {
                        "index_name": chunk_cfg.name,
                        "status": "skipped",
                        "chunk_count": existing.get("chunk_count", 0),
                        "manifest_path": str(idx_manifest_file),
                    }
                )
                continue

        built = build_index(
            documents_path=documents_path,
            chunking_config=chunk_cfg,
            out_dir=target_dir,
            embedder=active_embedder,
            model_name=active_embedder.model_name,
            rrf_k=rrf_k,
        )
        results.append(
            {
                "index_name": chunk_cfg.name,
                "status": "built",
                "chunk_count": built["chunk_count"],
                "manifest_path": str(idx_manifest_file),
            }
        )
    return results


@dataclass
class LoadedSearchIndex:
    """Preloaded retrieval artifacts + warm embedder/reranker for latency-clean evaluation."""

    index_dir: Path
    manifest: dict[str, Any]
    chunks: list[ChunkRecord]
    vector_index: ExactNumpyIndex | None
    lexical_index: LexicalIndex | None
    bm25_backend: BM25Backend
    embedder: Embedder | None
    reranker: Reranker | None
    load_ms: float

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        mode: SearchMode = "hybrid",
        rrf_k: int | None = None,
        fusion_pool_k: int = DEFAULT_FUSION_POOL_K,
        rerank_pool_k: int = DEFAULT_RERANK_POOL_K,
        per_doc_cap: int | None = None,
        return_dense_top1: bool = False,
        include_load_in_total: bool = False,
    ) -> SearchResult:
        """Run one uncached search over warm loaded index components."""
        query_start = time.perf_counter()
        cpu_start = time.process_time()
        uses_dense = mode in {"dense", "hybrid", "dense+rerank", "hybrid+rerank"}
        uses_bm25 = mode in {"bm25", "hybrid", "hybrid+rerank"}
        uses_rerank = mode in {"dense+rerank", "hybrid+rerank"}

        embed_ms = 0.0
        dense_ms = 0.0
        bm25_ms = 0.0
        fusion_ms = 0.0
        rerank_ms = 0.0
        top1_dense_cosine: float | None = None

        dense_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []

        if uses_rerank:
            dense_pool = max(rerank_pool_k, fusion_pool_k, top_k)
            bm25_pool = max(fusion_pool_k, rerank_pool_k, top_k)
        elif mode == "hybrid":
            dense_pool = max(fusion_pool_k, top_k * 3 if per_doc_cap else top_k)
            bm25_pool = max(fusion_pool_k, top_k * 3 if per_doc_cap else top_k)
        else:
            dense_pool = max(top_k * 5, 50, fusion_pool_k) if per_doc_cap is not None else top_k
            bm25_pool = max(top_k * 5, 50, fusion_pool_k) if per_doc_cap is not None else top_k

        if uses_dense:
            if self.vector_index is None or self.embedder is None:
                raise RuntimeError(f"Dense artifacts unavailable for mode '{mode}'")
            t0 = time.perf_counter()
            query_vec = self.embedder.embed_query(query)
            embed_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            dense_hits = self.vector_index.search(query_vec, top_k=max(dense_pool, 1))
            dense_ms = (time.perf_counter() - t1) * 1000.0
            if dense_hits:
                top1_dense_cosine = float(dense_hits[0][1])

        if uses_bm25:
            if self.lexical_index is None:
                raise RuntimeError(f"BM25 index unavailable for mode '{mode}'")
            t2 = time.perf_counter()
            bm25_hits = self.lexical_index.search(query, top_k=bm25_pool)
            bm25_ms = (time.perf_counter() - t2) * 1000.0

        if mode in {"dense", "dense+rerank"}:
            pool_pairs = dense_hits
        elif mode == "bm25":
            pool_pairs = bm25_hits
        else:
            t3 = time.perf_counter()
            effective_rrf_k = (
                rrf_k if rrf_k is not None else int(self.manifest.get("rrf_k_default", 60))
            )
            fuse_k = max(rerank_pool_k if uses_rerank else top_k, top_k * 3 if per_doc_cap else 0)
            pool_pairs = rrf_fuse([dense_hits, bm25_hits], k=effective_rrf_k, top_k=fuse_k)
            fusion_ms = (time.perf_counter() - t3) * 1000.0

        if uses_rerank:
            if self.reranker is None:
                raise RuntimeError(f"Reranker must be configured for mode '{mode}'")
            rerank_candidates = pool_pairs[:rerank_pool_k]
            t4 = time.perf_counter()
            cand_indices = [idx for idx, _ in rerank_candidates]
            rerank_scores = self.reranker.rerank(
                query, [self.chunks[idx].text for idx in cand_indices]
            )
            rerank_ms = (time.perf_counter() - t4) * 1000.0
            rescored = sorted(
                ((idx, float(sc)) for idx, sc in zip(cand_indices, rerank_scores, strict=True)),
                key=lambda item: (-item[1], item[0]),
            )
            final_pairs = apply_per_doc_cap(rescored, self.chunks, per_doc_cap, top_k)
        else:
            final_pairs = apply_per_doc_cap(pool_pairs, self.chunks, per_doc_cap, top_k)

        query_total_ms = (time.perf_counter() - query_start) * 1000.0
        cpu_ms = (time.process_time() - cpu_start) * 1000.0
        total_ms = query_total_ms + (self.load_ms if include_load_in_total else 0.0)

        # Compute dense top-1 telemetry separately on pure BM25 runs if requested
        if (
            return_dense_top1
            and top1_dense_cosine is None
            and self.vector_index is not None
            and self.embedder is not None
        ):
            qv = self.embedder.embed_query(query)
            d1 = self.vector_index.search(qv, top_k=1)
            if d1:
                top1_dense_cosine = float(d1[0][1])

        hits = [
            SearchHit(rank=rank, score=score, chunk=self.chunks[idx])
            for rank, (idx, score) in enumerate(final_pairs, start=1)
        ]
        timings_ms = {
            "load_ms": round(self.load_ms, 2),
            "embed_ms": round(embed_ms, 2),
            "dense_ms": round(dense_ms, 2),
            "bm25_ms": round(bm25_ms, 2),
            "fusion_ms": round(fusion_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "total_ms": round(total_ms, 2),
            "cpu_ms": round(cpu_ms, 2),
        }
        return SearchResult(
            query=query,
            index_name=str(self.manifest.get("index_name", self.index_dir.name)),
            mode=mode,
            hits=hits,
            timings_ms=timings_ms,
            top1_dense_cosine=top1_dense_cosine,
        )


def load_search_index(
    index_ref: str | Path,
    *,
    mode: SearchMode = "hybrid",
    bm25_backend: str = "rank_bm25",
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    rerank_model: str | None = None,
    warm: bool = True,
    need_dense_for_telemetry: bool = False,
) -> LoadedSearchIndex:
    """Load index artifacts, lexical backend, and warm embedder/reranker once."""
    index_dir = resolve_index_dir(index_ref)
    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Index manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    load_start = time.perf_counter()
    chunks = load_chunks_jsonl(index_dir / "chunks.jsonl")
    uses_dense = mode in {"dense", "hybrid", "dense+rerank", "hybrid+rerank"}
    uses_bm25 = mode in {"bm25", "hybrid", "hybrid+rerank"}
    uses_rerank = mode in {"dense+rerank", "hybrid+rerank"}

    load_dense = uses_dense or (
        need_dense_for_telemetry and (index_dir / ExactNumpyIndex.FILENAME).exists()
    )
    vector_index = ExactNumpyIndex.load(index_dir) if load_dense else None
    norm_backend = normalize_bm25_backend(bm25_backend)
    lexical_index = (
        load_lexical_index(
            index_dir, backend=norm_backend, fallback_texts=[chunk.text for chunk in chunks]
        )
        if uses_bm25
        else None
    )
    load_ms = (time.perf_counter() - load_start) * 1000.0

    active_embedder: Embedder | None = embedder
    if active_embedder is None and load_dense:
        active_embedder = FastEmbedder(model_name=manifest["model_name"])
    active_reranker: Reranker | None = reranker
    if active_reranker is None and uses_rerank:
        active_reranker = FastEmbedReranker(model_name=rerank_model or DEFAULT_RERANK_MODEL)

    if warm:
        if active_embedder is not None:
            active_embedder.embed_query("Parkinson disease warmup query")
        if active_reranker is not None:
            active_reranker.warmup()

    return LoadedSearchIndex(
        index_dir=index_dir,
        manifest=manifest,
        chunks=chunks,
        vector_index=vector_index,
        lexical_index=lexical_index,
        bm25_backend=norm_backend,
        embedder=active_embedder,
        reranker=active_reranker,
        load_ms=load_ms,
    )


def search_index(
    index_ref: str | Path,
    query: str,
    top_k: int = 5,
    mode: SearchMode = "hybrid",
    rrf_k: int | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    rerank_model: str | None = None,
    bm25_backend: str = "rank_bm25",
    fusion_pool_k: int = DEFAULT_FUSION_POOL_K,
    rerank_pool_k: int = DEFAULT_RERANK_POOL_K,
    per_doc_cap: int | None = None,
) -> SearchResult:
    """Search a built index in dense, bm25, hybrid, dense+rerank, or hybrid+rerank mode."""
    loaded = load_search_index(
        index_ref,
        mode=mode,
        bm25_backend=bm25_backend,
        embedder=embedder,
        reranker=reranker,
        rerank_model=rerank_model,
        warm=False,
    )
    result = loaded.search(
        query,
        top_k=top_k,
        mode=mode,
        rrf_k=rrf_k,
        fusion_pool_k=fusion_pool_k,
        rerank_pool_k=rerank_pool_k,
        per_doc_cap=per_doc_cap,
        include_load_in_total=True,
    )
    logger.info(
        "Search completed",
        extra={
            "index": result.index_name,
            "mode": mode,
            "bm25_backend": loaded.bm25_backend,
            "k": top_k,
            "hits": len(result.hits),
            **result.timings_ms,
        },
    )
    return result
