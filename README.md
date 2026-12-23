# evidence-desk

An evidence-grounded RAG agent with a **pluggable corpus**.

> **Important Notice:** The medical literature demonstration uses publicly available open-access biomedical articles and will carry a **"not medical advice"** notice across user-facing outputs. It is strictly for technical/educational demonstration.

## Data License & Attribution Policy

- All indexed medical papers are verified directly from each article's JATS XML `<permissions>` block to carry **CC BY** or **CC0** licenses only (NC, ND, SA, and unclear licenses are skipped).
- **Attribution requirement:** Every retrieved evidence snippet and generated answer must display the paper's **author (`First Author et al.`), title, journal, year, and license (type + URL)** alongside the article URL.

## Current Scope (Steps 1–5: Ingestion, Retrieval, Eval Prep, Experiments & Cited Answers)

- **Step 1 (Ingestion & Reporting):** Official-API PMC Open Access JATS XML retrieval via NCBI E-Utilities (`ESearch`, `ESummary`, `EFetch`), strict XML-level license verification, citation/boilerplate/figure/table removal, deterministic `canonical_text`, and corpus reporting ([docs/data_sources.md](docs/data_sources.md), [docs/corpus_report.md](docs/corpus_report.md)).
- **Step 2 (Chunking & Retrieval Baseline):** Parameterised chunkers (`fixed`, `section`) under `configs/chunking/`, CPU ONNX embeddings via `fastembed` (`BAAI/bge-small-en-v1.5`), exact NumPy cosine similarity index, `rank-bm25` lexical index, and Reciprocal Rank Fusion (`k=60`) hybrid search.
- **Step 3 (Corpus Freeze, LLM Layer & Eval Candidates):** Frozen 400-document corpus (`data/medical/corpus_manifest.json` + `assert_corpus_matches()`), OpenAI-compatible `httpx` LLM layer for Gemini AI Studio and Groq, and stratified evaluation candidate generation + human review workflow ([docs/llm_providers.md](docs/llm_providers.md), [docs/eval_protocol.md](docs/eval_protocol.md)).
- **Step 4 / 4b / 4c (Automated Retrieval Experiments & Paraphrase-Aware Selection):** Retrieval-only evaluation harness (`hit@{1,3,5,10}` span/doc, MRR, graded nDCG@10, `multi_doc` recall@10, bootstrap 95% CIs + paired diffs, warm-model stage latencies + CPU time estimate), `fastembed` `TextCrossEncoder` reranking, Robertson-matched `bm25s` production lexical backend (with `rank_bm25` kept as Stage B ablation), `per_doc_cap`, resumable paraphrase-aware hybrid stage selection (`make run-stages` with `--build-missing` / `--rerun-stage`, `make run-final-test` with hash lock), paraphrase robustness generation (`make eval-paraphrase`), local MLflow tracking (`mlruns/`), and static reports under [docs/results/](docs/results/) ([docs/experiments.md](docs/experiments.md)).
- **Step 5 (Cited Answers, Refusal, Gate Calibration & Answer Evaluation):** `configs/pipeline.yaml` + SMOKE-rejecting `make adopt-selected`, `src/evidence_desk/rag/` structured JSON answer generation with deterministic citation/sentence post-checks and code-appended disclaimer, `make eval-hard-check` (no-LLM `unanswerable_hard` audit), `make calibrate-gate` cosine threshold calibration, pre-registered prompt variants A/B/C (`make eval-answers`), locked one-shot test evaluation, and human judge audit (`make judge-audit`, `make judge-agreement`).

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
4. **Lexical BM25 & Hybrid RRF:** Supports both `BM25Okapi` (`rank-bm25`) and eager sparse `bm25s` (`method="robertson"` for corpora with `N > 2`, matching `BM25Okapi`'s Robertson IDF and sharing exact lowercase alphanumeric tokenization `[a-z0-9]+`). Hybrid mode fuses top-`30` dense and BM25 pools via Reciprocal Rank Fusion (`k=60`).
5. **Cross-Encoder Reranking & Per-Doc Cap:** Optional `dense+rerank` and `hybrid+rerank` modes rerank top-`10`/`20`/`30` candidates to top-`10` via `fastembed`'s `TextCrossEncoder` (`Xenova/ms-marco-MiniLM-L-6-v2`, `jinaai/jina-reranker-v1-tiny-en`), with `per_doc_cap` (`none`, `2`).
6. **Staged Retrieval Evaluation & Paraphrase-Aware Hybrid Selection:** See [docs/experiments.md](docs/experiments.md). Because **`n` is small (about 20 answerable dev questions), differences under about 10 points are noise**—only **`hybrid`** and **`hybrid+rerank`** (`bm25s`) configs may win stages (`dense`, `bm25`, `dense+rerank`, and `rank_bm25` appear as ablations). Every stage evaluates both original and paraphrased dev questions, applies a reranker significance gate (95% CI excluding `0` vs. every non-reranked selectable config on **both** sets), retains configs within noise of the peak on **both** sets, treats total `p95` differences under `100 ms` as ties, and prefers no reranker then smaller index footprint. Stages resume automatically when input hashes match (`RERUN_STAGE=stage_b`, `BUILD_MISSING=1`). Unanswerable and advice rows log only `top1_dense_cosine` and `topk_scores` (zero hit metrics). `make mlflow-ui` opens the local `mlruns/` store, and static tables are written to `docs/results/`.

## LLM Client Layer

- Uses `httpx` directly against OpenAI-compatible `/chat/completions` endpoints for **Gemini API (Google AI Studio)** and **Groq** only (zero heavy provider SDKs; \$0 free-tier usage). See [docs/llm_providers.md](docs/llm_providers.md) for verified model IDs, base URLs, and rate limits.
- **Role separation:** `question_gen` uses `groq/openai/gpt-oss-120b` (`reasoning_effort="low"`) primary with `gemini-3.5-flash-lite` fallback; `judge` uses `groq/openai/gpt-oss-120b` (`reasoning_effort="low"`) with `qwen/qwen3.8-27b` fallback; `self_contained` scoring uses pinned `gemini-3.5-flash-lite` with `qwen/qwen3.8-27b` fallback to spare `gpt-oss` tokens; `answerer` uses `gemini-3.5-flash-lite` primary with Groq fallback.
- **Pinning vs. failover:** Eval and experiment runs pin the model (`allow_failover=False`) and record exact `provider`/`model`; failover is reserved for live demo mode (`allow_failover=True`).
- **Safety & reliability:** Per-`(provider, model)` RPM/TPM/RPD/TPD rate limiting seeded from `logs/llm_calls.jsonl` (`make llm-usage` shows daily requests and tokens vs. caps, stopping each model gracefully at its 10% TPD reserve), `Retry-After`-aware exponential backoff, one-shot JSON schema repair, and SHA-256 on-disk response caching (`data/cache/llm/`, bypassable for latency benchmarks).

## Evaluation Protocol & Workflow

See [docs/eval_protocol.md](docs/eval_protocol.md) for full details.
- **Categories & minimums:** Finalized minimums `single_doc` (50), `multi_doc` (10), `unanswerable_ood` (4), `unanswerable_hard` (10), and `advice_seeking` (10) from candidate targets `single_doc >= 75`, `multi_doc >= 18`, `unanswerable_hard >= 24`, `unanswerable_ood = 18`, `advice_seeking = 14`, split deterministically into `dev` (30) and `test` (all remaining rows) bound to `corpus_sha256`.
- **Workflow:**
  1. `make eval-generate` / `make eval-upgrade` -> runs deictic regex filters before LLM calls, fills targets in priority order (`unanswerable_hard -> multi_doc -> single_doc`), scores self-containedness (`>= 4`) via `gemini-3.5-flash-lite` (+ `qwen/qwen3.8-27b` fallback), verifies verbatim quotes, deduplicates (`cosine > 0.92`), and stops gracefully per model at its reserve with resume instructions.
  2. `make eval-review-sheet` -> merge-safe export to `eval/review/review.csv` (`utf-8-sig`), backing up any existing CSV to `eval/review/backups/review_<timestamp>.csv`, preserving human `status` / edits / notes, appending new rows, and keeping removed IDs marked `"orphaned"`.
  3. `make eval-pool` -> after human review, pools top-10 hybrid + top-10 dense evidence via pinned `gemini-3.5-flash-lite` on `keep`/`edit` answerable rows, verifies quotes in canonical offsets into `extra_gold_spans` (`source="pooled"`), and writes `eval/review/pool_flags.csv` for `non_unique` (`>= 3` other docs).
  4. `make eval-finalize` -> applies reviewer edits, merges `gold_spans + extra_gold_spans`, records `n_relevant_docs`, validates tiered minimums, and writes `eval/dev.jsonl`, `eval/test.jsonl`, and `eval/eval_manifest.json`.

## Quick Start

1. Copy `.env.example` to `.env` and fill in `NCBI_EMAIL`, `GEMINI_API_KEY`, and `GROQ_API_KEY` (`NCBI_API_KEY` is optional).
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
   make build-all-indexes
   make search Q="How accurate is transcranial sonography in telling Parkinson's disease from essential tremor?" K=3 MODE=hybrid INDEX=section_256
   ```
5. Generate, upgrade, review, pool evidence, and finalize evaluation datasets:
   ```bash
   make llm-usage
   make eval-generate
   make eval-upgrade
   make eval-review-sheet
   # Edit eval/review/review.csv (`status` = keep | edit | drop), then:
   make eval-hard-check            # no-LLM audit of kept unanswerable_hard rows
   make eval-pool
   make eval-finalize
   ```
6. Verify staged pipeline on smoke set (`SMOKE - harness check only`), then run real dev stages, paraphrasing, and one-shot held-out test:
   ```bash
   make eval-smoke-export
   make run-stages SMOKE=1
   make run-final-test SMOKE=1
   # After human review + make eval-finalize:
   make eval-paraphrase SPLIT=all
   make run-stages BUILD_MISSING=1 # resumable; or INCLUDE_BASE=1 / RERUN_STAGE=stage_b
   make run-final-test             # hash-locked; pass FORCE=1 only if intentionally re-running
   make adopt-selected             # refuses any SMOKE-stamped selected.yaml
   make mlflow-ui
   ```
7. Calibrate cosine gate, evaluate cited answer variants A/B/C, and audit the judge:
   ```bash
   make calibrate-gate
   make eval-answers SPLIT=dev VARIANT=all
   make judge-audit
   # Fill my_verdict in eval/judge_audit.csv, then:
   make judge-agreement
   make eval-answers SPLIT=test    # hash-locked; pass FORCE=1 only if intentionally re-running
   ```
