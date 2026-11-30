# evidence-desk

An evidence-grounded RAG agent with a **pluggable corpus**.

> **Important Notice:** The medical literature demonstration uses publicly available open-access biomedical articles and will carry a **"not medical advice"** notice across user-facing outputs. It is strictly for technical/educational demonstration.

## Current Scope (Step 1: Repository Scaffold & Data Ingestion)

Step 1 implements:
- Project layout (`src/evidence_desk/`), configuration (`configs/medical.yaml`, `pydantic-settings`), and structured logging with a per-run `run_id`.
- Official-API PubMed Central (PMC) Open Access JATS XML ingestion via NCBI E-Utilities (`ESearch`, `ESummary`, `EFetch`), with strict XML-level `CC BY` / `CC0` verification, rate-limit throttling, exponential backoff, and a resumable on-disk JATS cache.
- Clean JATS parsing into `data/medical/documents.jsonl` and corpus statistics reporting (`docs/corpus_report.md`).
- Synthetic JATS unit tests and GitHub Actions CI.

See [docs/data_sources.md](docs/data_sources.md) for the PMC API selection rationale, 2026 NCBI changes, rate limits, license filtering, and parsing rules.

## Quick Start

1. Copy `.env.example` to `.env` and fill in `NCBI_EMAIL` (and optionally `NCBI_API_KEY`):
   ```bash
   cp .env.example .env
   ```
2. Install dependencies, lint, and run tests:
   ```bash
   make install
   make lint
   make test
   ```
3. Ingest a 20-document sample and generate the corpus report:
   ```bash
   make ingest-sample
   make corpus-report
   ```
4. Change `topic` in `configs/medical.yaml` to swap the medical topic, or run `make ingest-full` for up to `max_articles` (default `400`).
