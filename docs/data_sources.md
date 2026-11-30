# Data Sources & Programmatic Access Policy (`evidence-desk`)

> **Disclaimer:** `evidence-desk` indexes publicly available biomedical research articles for technical/educational RAG demonstrations only. Output from this system is **not medical advice**.

## 1. Permitted Automated Retrieval Services (NCBI / PMC Policy)

Per PubMed Central (PMC) official policy, automated or systematic retrieval of PMC content is **prohibited** via web scraping or unapproved tools. Only four designated services are permitted for automated retrieval:

1. **PMC Cloud Service (AWS Open Data S3)**
   - Bucket: `arn:aws:s3:::pmc-oa-opendata` (`https://pmc-oa-opendata.s3.amazonaws.com/`, region `us-east-1`, anonymous access via `--no-sign-request`).
   - Replaced legacy bulk FTP packages and `oa_comm`/`oa_noncomm` directory splits in **August 2026** (legacy FTP dataset files and `oa.fcgi` were retired the week of August 24–26, 2026; `https://ftp.ncbi.nlm.nih.gov/pub/pmc/PMC-ids.csv.gz` remains on FTP for ID cross-referencing).
   - Stores per-article-version files individually (JSON metadata, NISO Z39.96-2015 JATS XML, plain text, PDF, media/supplements when licensed), indexed via a daily S3 inventory CSV.
2. **PMC OAI-PMH Service (v2.0)**
   - Base URL: `https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/`
   - Verbs: `Identify`, `ListMetadataFormats`, `ListIdentifiers` (max 50/request), `ListRecords` (max 10/request), `ListSets` (max 10/request), `GetRecord`.
   - `metadataPrefix=pmc` returns full NISO JATS XML for `set=pmc-open` items (`identifier=oai:pubmedcentral.nih.gov:<numeric_pmcid>`).
   - Strict usage limits: **3 requests/second max**, **no concurrent requests** (even off-peak), and scripts exceeding **100 requests** must run outside peak hours (peak hours = Monday–Friday, 5:00 AM – 9:00 PM U.S. Eastern Time). Does not support topic/keyword search.
3. **NCBI Entrez Programming Utilities (E-Utilities)**
   - Base URL: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/` (`esearch.fcgi`, `efetch.fcgi`, `esummary.fcgi`, `epost.fcgi`, `einfo.fcgi`, etc.).
   - **Early-2026 `db=pmc` update (February 2026):** `ESearch` and `EPost` for `db=pmc` were updated to match the modernized PMC website search engine. `ESearch` (`db=pmc`) is now capped at the **first 10,000 records** per query (`retmax <= 10,000` and `retstart + retmax <= 10,000`), and `EPost` (`db=pmc`) accepts at most **10,000 PMCIDs** per request.
4. **BioC API for PMC Open Access**
   - Endpoint: `https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_[format]/[ID]/[encoding]` (`format`: `xml` or `json`; `encoding`: `unicode` or `ascii`).
   - Returns **BioC XML or BioC JSON**, not NISO JATS XML.

Note: The legacy **PMC OA Web Service (`oa.fcgi`)** was retired in **August 2026** alongside the FTP article dataset transition.

---

## 2. Chosen Retrieval Method & Rationale

**Chosen method:** **NCBI E-Utilities (`esearch.fcgi` + `esummary.fcgi` + `efetch.fcgi` on `db=pmc`)**.

Why E-Utilities fits Step 1 of `evidence-desk`:
- **Integrated topic search + license pre-filtering:** `ESearch` (`db=pmc`) natively supports topic queries, Open Access subset filters, license filters, and date/relevance sorting in one API (unlike OAI-PMH and S3, which do not provide keyword search).
- **Direct NISO JATS XML output:** Unlike the BioC API, `efetch.fcgi?db=pmc` returns full NISO Z39.96-2015 JATS XML (`<pmc-articleset><article ...>`) for articles in the PMC Open Access Subset, Author Manuscript Dataset, and Historical OCR Dataset (and omits `<body>`/`<back>` with an XML comment for publisher-restricted non-OA articles).
- **Higher authenticated throughput & batching:** Providing `api_key` raises the rate limit from **3 req/s** to **10 req/s**, and `EFetch` accepts multiple PMCIDs per request (via HTTP POST), minimizing request count alongside an on-disk per-PMCID XML cache.
- **Scale compatibility with Feb 2026 limits:** Our corpus targets 20 sample documents and up to `max_articles: 400` documents, well below the `db=pmc` 10,000-record `ESearch` limit. (If a future corpus requires >10,000 articles, queries should be partitioned by `[pmcrdat]` / `[dp]` date ranges or shifted to the PMC Cloud Service S3 inventory.)

---

## 3. Rate Limits & Required / Recommended Parameters

### Rate Limits (E-Utilities)
- **Without `api_key`:** Maximum **3 requests per second** per IP address.
- **With `api_key`:** Maximum **10 requests per second** (default; higher limits require explicit approval from NCBI).
- **Politeness & operational guidance:**
  - `evidence-desk` enforces client-side rate limiting slightly below the ceiling (`<= 2.8 req/s` without a key; `<= 9.0 req/s` with a key) plus exponential backoff with retries on HTTP `429` / `5xx` and transient network errors.
  - NCBI recommends running large bulk jobs off-peak (weekends or 9:00 PM – 5:00 AM U.S. Eastern Time on weekdays) and batching IDs rather than making per-article HTTP calls.

### Parameters Used
All parameter names are lowercase except `WebEnv`:
- **Common parameters (sent on every E-Utilities call):**
  - `tool`: Application identifier string with no spaces (e.g., `evidence-desk`).
  - `email`: Valid developer/operator email address (`NCBI_EMAIL`, required in `.env`).
  - `api_key`: NCBI account API key (`NCBI_API_KEY`, optional in `.env`; omitted if unset).
- **`esearch.fcgi`:**
  - `db=pmc`, `term=<query>`, `retstart`, `retmax` (`<= 10000`, `retstart + retmax <= 10000`), `retmode=json`, `sort` (`relevance`, `pubdate`, or `date` — note `sort=pub_date` is specific to `db=pubmed` and is rejected with a warning on `db=pmc`).
  - Note on publication types: `db=pmc` does not index a `[pt]` / `[Publication Type]` field (`einfo.fcgi?db=pmc`). Review, guideline, and consensus preferences are therefore combined at search time (title terms + `sort=pubdate` / `sort=relevance`) and verified from parsed JATS XML (`<article @article-type>`, `<subject>`, and `<article-title>`).
- **`esummary.fcgi`:**
  - `db=pmc`, `id=<comma-separated PMCIDs>` (via HTTP POST), `retmode=json`.
- **`efetch.fcgi`:**
  - `db=pmc`, `id=<comma-separated PMCIDs>` (via HTTP POST), `retmode=xml` (default when `rettype` is omitted).

---

## 4. License Filtering & JATS XML Verification

### Search-Time Filtering (`db=pmc`)
PMC documents the following search filters in `term`:
- `"open access"[filter]` — restricts to the PMC Open Access Subset.
- License filters: `"cc0 license"[filter]`, `"cc by license"[filter]` (as well as `"cc by-sa license"[filter]`, `"cc by-nd license"[filter]`, `"cc by-nc license"[filter]`, `"cc by-nc-sa license"[filter]`, `"cc by-nc-nd license"[filter]`).

For `evidence-desk`, we query `[Title]`/`[Abstract]` first to keep the corpus focused on the target topic (falling back to full-text phrase search only when fewer than `limit` candidates are returned):
`("<topic>"[Title] OR "<topic>"[Abstract]) AND "open access"[filter] AND ("cc by license"[filter] OR "cc0 license"[filter])`.

### Mandatory XML-Level Verification
Search filters alone are **not** trusted as proof of licensing. Every retrieved JATS XML document is verified directly from `<front>/<article-meta>/<permissions>/<license>`:
- Extract machine-readable license URIs from `<ali:license_ref>` (`xmlns:ali="http://www.niso.org/schemas/ali/1.0/"`), `<license @xlink:href>`, `<ext-link @xlink:href>` inside `<license-p>`, or explicit Creative Commons URLs in `<license-p>`.
- **Allow-list (strict):**
  - **CC BY** (`/licenses/by/<version>/...`)
  - **CC0** (`/publicdomain/zero/<version>/...`)
- **Excluded / skipped:** Any article with NC, ND, or SA terms (`by-nc`, `by-nd`, `by-sa`, `by-nc-sa`, `by-nc-nd`), non-CC licenses, conflicting multiple license URLs, missing `<body>` full text, or missing/ambiguous license metadata.

---

## 5. JATS XML Parsing & Dropped Content Policy

Each cached `<article>` XML file (`data/medical/cache/jats/<PMCID>.xml`) is parsed into a structured JSONL record containing:
- `pmcid`, `pmid`, `doi`, `title`, `authors`, `journal`, `year`
- `license` (`type` + `url`), `article_url` (`https://pmc.ncbi.nlm.nih.gov/articles/<PMCID>/`), `article_type`, `inclusion_reason`
- `sections`: ordered `[{heading, text}]` extracted from `<abstract>` and `<body>` `<sec>` nodes.

**Explicitly dropped elements (by design):**
- **Reference lists and back matter (`<back>`, `<ref-list>`, `<ref>`):** excluded so retrieval corpora contain primary narrative evidence rather than bibliography strings.
- **Figures (`<fig>`, `<fig-group>`, `<graphic>`, `<media>`) and tables (`<table-wrap>`, `<table-wrap-group>`, `<table>`):** excluded in Step 1 so section text stays clean narrative prose without fragmented captions or flattened cell text.
- **Raw TeX, inline SVG glyphs, and supplementary tags (`<tex-math>`, `<private-char>`, `<glyph-data>`, `<svg>`, `<supplementary-material>`, `<object-id>`):** excluded to prevent markup artifacts in extracted text.

---

## 6. Official Sources Consulted

All sources below are official NCBI / NIH / NLM / JATS pages, accessed on **2026-11-30**:

| Topic | Official URL | Accessed |
|---|---|---|
| PMC Text Mining & Permitted Services | https://pmc.ncbi.nlm.nih.gov/tools/textmining/ | 2026-11-30 |
| PMC Developer Tools Overview | https://pmc.ncbi.nlm.nih.gov/tools/developers/ | 2026-11-30 |
| PMC Cloud Service Overview | https://pmc.ncbi.nlm.nih.gov/tools/cloud/ | 2026-11-30 |
| PMC Open Access on AWS Documentation | https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/ | 2026-11-30 |
| PMC FTP Service Status (Aug 2026) | https://pmc.ncbi.nlm.nih.gov/tools/ftp/ | 2026-11-30 |
| PMC OA Web Service Retirement Notice | https://pmc.ncbi.nlm.nih.gov/tools/oa-service/ | 2026-11-30 |
| PMC OAI-PMH Service Documentation | https://pmc.ncbi.nlm.nih.gov/tools/oai/ | 2026-11-30 |
| BioC API for PMC Open Access | https://www.ncbi.nlm.nih.gov/research/bionlp/APIs/BioC-PMC/ | 2026-11-30 |
| E-utilities General Usage & Rate Limits (NBK25497) | https://www.ncbi.nlm.nih.gov/books/NBK25497/ | 2026-11-30 |
| E-utilities Parameters Reference (NBK25499) | https://www.ncbi.nlm.nih.gov/books/NBK25499/ | 2026-11-30 |
| PMC Search User Guide & License Filters | https://pmc.ncbi.nlm.nih.gov/about/userguide/ | 2026-11-30 |
| PMC Articles by License Guide | https://pmc.ncbi.nlm.nih.gov/tools/articles-by-license/ | 2026-11-30 |
| PMC News & 2026 API/Dataset Updates | https://pmc.ncbi.nlm.nih.gov/about/new-in-pmc/ | 2026-11-30 |
| NCBI Insights: PMC Article Dataset Services (Feb 2026) | https://ncbiinsights.ncbi.nlm.nih.gov/2026/02/12/pmc-article-dataset-distribution-services/ | 2026-11-30 |
| EInfo Schema for `db=pmc` | https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi?db=pmc | 2026-11-30 |
| PMC Tagging Guidelines (Tags & License) | https://pmc.ncbi.nlm.nih.gov/tagging-guidelines/article/tags/ | 2026-11-30 |
| PMC Tagging Guidelines (DOBs / CC URLs) | https://pmc.ncbi.nlm.nih.gov/tagging-guidelines/article/dobs/ | 2026-11-30 |
| NISO JATS 1.4 `<license>` & `<ali:license_ref>` | https://jats.nlm.nih.gov/archiving/tag-library/1.4/element/license.html | 2026-11-30 |
