"""Polite NCBI E-Utilities client with rate limiting, retries, and disk XML cache."""

import random
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from evidence_desk.ingestion.jats_parser import extract_article_ids, normalize_pmcid
from evidence_desk.ingestion.xml_utils import find_child, iter_by_name
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_MAX_PMC_ESEARCH_WINDOW = 10_000


class NCBIRequestError(RuntimeError):
    """Raised when an NCBI E-Utilities request fails permanently."""


class RateLimiter:
    """Thread-safe monotonic interval rate limiter."""

    def __init__(self, max_requests_per_second: float) -> None:
        self.min_interval = 1.0 / max_requests_per_second if max_requests_per_second > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                time.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = now + self.min_interval


@dataclass(frozen=True)
class SummaryItem:
    """Lightweight bibliographic fields from ESummary for candidate ranking."""

    pmcid: str
    title: str
    pubdate: str
    epubdate: str
    journal: str


def _numeric_id(pmcid: str) -> str:
    norm = normalize_pmcid(pmcid)
    return norm.removeprefix("PMC")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def _split_articleset_xml(xml_text: str, requested_pmcids: Sequence[str]) -> dict[str, str]:
    """Split an EFetch <pmc-articleset> response into per-PMCID <article> XML strings."""
    root = ET.fromstring(xml_text)
    articles = iter_by_name(root, "article")
    extracted: dict[str, str] = {}

    for article in articles:
        front = find_child(article, "front")
        article_meta = find_child(front, "article-meta")
        pmcid, _, _ = extract_article_ids(article_meta)
        if pmcid is None and len(articles) == 1 and len(requested_pmcids) == 1:
            pmcid = normalize_pmcid(requested_pmcids[0])
        if pmcid is not None:
            extracted[pmcid] = ET.tostring(article, encoding="unicode")
    return extracted


class NCBIClient:
    """Client for NCBI E-Utilities (db=pmc) respecting official rate limits."""

    def __init__(
        self,
        email: str,
        tool: str = "evidence-desk",
        api_key: str | None = None,
        base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        timeout_seconds: float = 30.0,
        max_retries: int = 5,
        rate_limit_rps: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.email = email
        self.tool = tool
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        # Stay slightly below NCBI caps (3 req/s without key, 10 req/s with key)
        effective_rps = rate_limit_rps if rate_limit_rps is not None else (9.0 if api_key else 2.8)
        self._limiter = RateLimiter(effective_rps)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_seconds,
            headers={"User-Agent": f"{tool}/0.1 ({email})"},
        )

    def __enter__(self) -> "NCBIClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _base_params(self) -> dict[str, str]:
        params = {"tool": self.tool, "email": self.email}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _backoff_seconds(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return max(0.5, float(retry_after))
                except ValueError:
                    pass
        base = min(30.0, 1.0 * (2**attempt))
        return base + random.uniform(0.05, 0.35)

    def _request_with_retries(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> httpx.Response:
        url = f"{self.base_url}/{endpoint}"
        merged_params = self._base_params()
        if params:
            merged_params.update({k: str(v) for k, v in params.items()})
        post_data = (
            {**self._base_params(), **{k: str(v) for k, v in data.items()}} if data else None
        )

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            try:
                if method == "GET":
                    response = self._client.get(url, params=merged_params)
                else:
                    response = self._client.post(url, data=post_data)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                delay = self._backoff_seconds(attempt)
                logger.warning(
                    "NCBI transport error; retrying",
                    extra={
                        "endpoint": endpoint,
                        "attempt": attempt + 1,
                        "delay_s": round(delay, 2),
                    },
                )
                time.sleep(delay)
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES:
                if attempt >= self.max_retries:
                    raise NCBIRequestError(
                        f"NCBI {endpoint} returned HTTP {response.status_code} after retries"
                    )
                delay = self._backoff_seconds(attempt, response)
                logger.warning(
                    "NCBI rate/server status; retrying",
                    extra={
                        "endpoint": endpoint,
                        "status": response.status_code,
                        "attempt": attempt + 1,
                        "delay_s": round(delay, 2),
                    },
                )
                time.sleep(delay)
                continue

            if response.status_code >= 400:
                raise NCBIRequestError(
                    f"NCBI {endpoint} failed with HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )

            if "API rate limit exceeded" in response.text:
                if attempt >= self.max_retries:
                    raise NCBIRequestError(f"NCBI {endpoint} exceeded rate limit after retries")
                delay = self._backoff_seconds(attempt, response)
                logger.warning(
                    "NCBI rate limit body received; retrying",
                    extra={
                        "endpoint": endpoint,
                        "attempt": attempt + 1,
                        "delay_s": round(delay, 2),
                    },
                )
                time.sleep(delay)
                continue

            return response

        raise NCBIRequestError(f"NCBI {endpoint} failed after retries: {last_error}")

    def esearch(
        self,
        term: str,
        retstart: int = 0,
        retmax: int = 100,
        sort: str = "relevance",
    ) -> list[str]:
        """Search db=pmc and return normalized PMCIDs (respecting the 10k window cap)."""
        if retmax <= 0:
            return []
        if retstart < 0 or retstart + retmax > _MAX_PMC_ESEARCH_WINDOW:
            raise ValueError(
                f"db=pmc ESearch requires retstart + retmax <= {_MAX_PMC_ESEARCH_WINDOW}"
            )

        response = self._request_with_retries(
            "GET",
            "esearch.fcgi",
            params={
                "db": "pmc",
                "term": term,
                "retstart": retstart,
                "retmax": retmax,
                "retmode": "json",
                "sort": sort,
            },
        )
        payload = response.json()
        if "error" in payload:
            raise NCBIRequestError(f"ESearch error: {payload['error']}")
        result = payload.get("esearchresult", {})
        if "ERROR" in result:
            raise NCBIRequestError(f"ESearch error: {result['ERROR']}")

        id_list = result.get("idlist", [])
        pmcids = [normalize_pmcid(str(item)) for item in id_list]
        logger.info(
            "ESearch completed",
            extra={"sort": sort, "returned": len(pmcids), "total_count": result.get("count", "0")},
        )
        return pmcids

    def esummary(self, pmcids: Sequence[str], batch_size: int = 200) -> dict[str, SummaryItem]:
        """Fetch lightweight ESummary metadata for candidate PMCIDs."""
        summaries: dict[str, SummaryItem] = {}
        unique_ids = list(dict.fromkeys(normalize_pmcid(pid) for pid in pmcids))

        for start in range(0, len(unique_ids), batch_size):
            batch = unique_ids[start : start + batch_size]
            numeric_ids = ",".join(_numeric_id(pid) for pid in batch)
            response = self._request_with_retries(
                "POST",
                "esummary.fcgi",
                data={"db": "pmc", "id": numeric_ids, "retmode": "json"},
            )
            payload = response.json()
            result = payload.get("result", {})
            for uid in result.get("uids", []):
                item = result.get(str(uid), {})
                pmcid = normalize_pmcid(str(uid))
                summaries[pmcid] = SummaryItem(
                    pmcid=pmcid,
                    title=str(item.get("title", "")).strip(),
                    pubdate=str(item.get("pubdate", "")).strip(),
                    epubdate=str(item.get("epubdate", "")).strip(),
                    journal=str(item.get("fulljournalname") or item.get("source") or "").strip(),
                )
        logger.info(
            "ESummary completed",
            extra={"requested": len(unique_ids), "found": len(summaries)},
        )
        return summaries

    def fetch_jats_articles(
        self,
        pmcids: Sequence[str],
        cache_dir: Path,
        batch_size: int = 20,
    ) -> dict[str, str]:
        """Return JATS XML per PMCID, reading cached files first and fetching missing IDs."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        unique_ids = list(dict.fromkeys(normalize_pmcid(pid) for pid in pmcids))
        results: dict[str, str] = {}
        missing: list[str] = []

        for pmcid in unique_ids:
            cache_file = cache_dir / f"{pmcid}.xml"
            if cache_file.exists():
                results[pmcid] = cache_file.read_text(encoding="utf-8")
            else:
                missing.append(pmcid)

        logger.info(
            "JATS cache lookup",
            extra={
                "requested": len(unique_ids),
                "cache_hits": len(results),
                "to_fetch": len(missing),
            },
        )

        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            numeric_ids = ",".join(_numeric_id(pid) for pid in batch)
            response = self._request_with_retries(
                "POST",
                "efetch.fcgi",
                data={"db": "pmc", "id": numeric_ids, "retmode": "xml"},
            )
            try:
                split_articles = _split_articleset_xml(response.text, batch)
            except ET.ParseError as exc:
                logger.warning(
                    "Failed parsing EFetch batch XML",
                    extra={"batch_size": len(batch), "error": str(exc)},
                )
                continue

            for pmcid, article_xml in split_articles.items():
                _atomic_write_text(cache_dir / f"{pmcid}.xml", article_xml)
                results[pmcid] = article_xml

            not_returned = [pid for pid in batch if pid not in split_articles]
            if not_returned:
                logger.warning(
                    "Some PMCIDs absent from EFetch XML response",
                    extra={"missing_count": len(not_returned), "sample_pmcid": not_returned[0]},
                )

        return results
