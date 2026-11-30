# evidence-desk

An evidence-grounded RAG agent with a **pluggable corpus**.

> **Important Notice:** The medical literature demonstration uses publicly available open-access biomedical articles and will carry a **"not medical advice"** notice across user-facing outputs. It is strictly for technical/educational demonstration.

## Data License & Attribution Policy

- All indexed medical papers are verified directly from each article's JATS XML `<permissions>` block to carry **CC BY** or **CC0** licenses only (NC, ND, SA, and unclear licenses are skipped).
- **Attribution requirement:** Every retrieved evidence snippet and generated answer must display the paper's **author (`First Author et al.`), title, journal, year, and license (type + URL)** alongside the article URL.

## Current Scope (Steps 1–2: Ingestion, Chunking, Embeddings & Retrieval Baseline)

- **Step 1 (Ingestion & Reporting):** Official-API PMC Open Access JATS XML retrieval via NCBI E-Utilities (`ESearch`, `ESummary`, `EFetch`), strict XML-level license verification, citation/boilerplate/figure/table removal, deterministic `canonical_text`, and corpus reporting ([docs/data_sources.md](docs/data_sources.md), [docs/corpus_report.md](docs/corpus_report.md)).
- **Step 2 (Chunking & Retrieval Baseline):** Parameterised chunkers (`fixed`, `section`) under `configs/chunking/`, CPU ONNX embeddings via `fastembed` (`BAAI/bge-small-en-v1.5`), exact NumPy cosine similarity index, `rank-bm25` lexical index, and Reciprocal Rank Fusion (`k=60`) hybrid search.

## How Retrieval Works

1. **Canonical text & chunking:** Each document's kept sections are serialized deterministically into `"{heading_path}\n{section_text}"` blocks separated by blank lines (`canonical_text(doc)`). Chunking configs (`configs/chunking/*.yaml`) slice exact `(start, end)` spans referencing this canonical string:
   - `fixed`: sliding token window (`max_tokens`, `overlap_tokens`) ignoring section boundaries without cutting mid-word.
   - `section`: merges small consecutive sections up to `max_tokens` and splits oversized sections at sentence boundaries with `overlap_tokens`.
   - When `prepend_header: true`, `"Title | heading_path\n"` is prepended only to text sent to the embedder; stored `chunk.text` and `[start, end]` offsets remain exact canonical spans.
   - Token counting uses the embedder's untruncated Hugging Face `tokenizer.json` when available, and falls back to `ApproximateTokenCounter` (word + punctuation regex tokenization) in offline tests.
2. **Dense embeddings (`fastembed`, CPU ONNX):** Default model `BAAI/bge-small-en-v1.5` (384 dims, 512-token context). Per the official BGE v1.5 model card, queries use the retrieval instruction prefix `"Represent this sentence for searching relevant passages: "` while passages have no prefix (verified in `fastembed` `0.9.1`, where `OnnxTextEmbedding.query_embed` does not automatically prepend this string). Proposed `fastembed`-supported alternatives for later comparison:
   - `BAAI/bge-base-en-v1.5` (768 dims, 512 context; higher capacity in the same family).
   - `nomic-ai/nomic-embed-text-v1.5` (768 dims, 8192 context; uses `search_query: ` / `search_document: ` prefixes, enabling larger chunk sizes).
3. **Exact NumPy vector index (no FAISS yet):** Dense vectors are stored as L2-normalized `float32` arrays (`embeddings.npy`). At our corpus scale (up to 400 articles, tens of thousands of chunks), exact NumPy dot-product search executes in a few milliseconds with zero approximation error and avoids extra native C++ dependency issues on Windows/CI. `float16` quantization or ANN indexes (e.g., FAISS/HNSW) are deferred to scaling experiments.
4. **Lexical BM25 & Hybrid RRF:** `BM25Okapi` (`rank-bm25`) indexes lowercase alphanumeric tokens (`[a-z0-9]+`). Hybrid mode fuses top candidates from dense and BM25 using Reciprocal Rank Fusion: `sum(1 / (k + rank))` with `k=60`.

## Quick Start

1. Copy `.env.example` to `.env` and fill in `NCBI_EMAIL` (and optionally `NCBI_API_KEY`).
2. Install dependencies, lint, and run offline tests:
   ```bash
   make install
   make lint
   make test
   ```
3. Ingest corpus and generate report:
   ```bash
   make ingest-sample    # 20 articles
   make ingest-full      # up to max_articles (default 400)
   make corpus-report
   ```
4. Build indexes and run search:
   ```bash
   make build-index CONFIG=section_256
   make build-index CONFIG=fixed_256
   make search Q="How accurate is transcranial sonography in telling Parkinson's disease from essential tremor?" K=3 MODE=hybrid INDEX=section_256
   ```
