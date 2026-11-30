"""Offline pipeline, caching, retry, and corpus report unit tests."""

import json
from pathlib import Path

import httpx
import pytest

from evidence_desk.config.settings import MedicalCorpusConfig
from evidence_desk.ingestion.ncbi_client import NCBIClient
from evidence_desk.ingestion.pipeline import run_ingestion
from evidence_desk.ingestion.report import write_corpus_report


def _synthetic_article_xml(pmcid: str, title: str, year: int, cc_url: str, words: int) -> str:
    body_words = " ".join(f"word{i}" for i in range(words))
    return f"""<article xmlns:ali="http://www.niso.org/schemas/ali/1.0/"
         article-type="review-article">
      <front>
        <journal-meta>
          <journal-title-group><journal-title>Test Med</journal-title></journal-title-group>
        </journal-meta>
        <article-meta>
          <article-id pub-id-type="pmcid">{pmcid}</article-id>
          <title-group><article-title>{title}</article-title></title-group>
          <pub-date pub-type="epub"><year>{year}</year></pub-date>
          <permissions>
            <license><ali:license_ref>{cc_url}</ali:license_ref></license>
          </permissions>
        </article-meta>
      </front>
      <body>
        <sec><title>Introduction</title><p>{body_words}</p></sec>
      </body>
    </article>"""


def test_pipeline_retries_caches_filters_and_generates_report(tmp_path: Path) -> None:
    call_counts = {"esearch": 0, "esummary": 0, "efetch": 0}
    efetch_attempt = {"count": 0}

    articles_xml = (
        "<pmc-articleset>"
        + "".join(
            [
                _synthetic_article_xml(
                    "PMC101",
                    "Synthetic Review on Target Topic",
                    2025,
                    "https://creativecommons.org/licenses/by/4.0/",
                    40,
                ),
                _synthetic_article_xml(
                    "PMC102",
                    "Excluded Non-Commercial Review",
                    2025,
                    "https://creativecommons.org/licenses/by-nc/4.0/",
                    50,
                ),
                _synthetic_article_xml(
                    "PMC103",
                    "Valid CC0 Primary Report",
                    2024,
                    "https://creativecommons.org/publicdomain/zero/1.0/",
                    15,
                ),
            ]
        )
        + "</pmc-articleset>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/esearch.fcgi"):
            call_counts["esearch"] += 1
            assert request.url.params["tool"] == "evidence-desk"
            assert request.url.params["email"] == "dev@example.org"
            assert request.url.params["api_key"] == "dummy_key"
            return httpx.Response(
                200,
                json={"esearchresult": {"count": "3", "idlist": ["101", "102", "103"]}},
            )
        if path.endswith("/esummary.fcgi"):
            call_counts["esummary"] += 1
            return httpx.Response(
                200,
                json={
                    "result": {
                        "uids": ["101", "102", "103"],
                        "101": {"title": "Synthetic Review on Target Topic", "pubdate": "2025"},
                        "102": {"title": "Excluded Non-Commercial Review", "pubdate": "2025"},
                        "103": {"title": "Valid CC0 Primary Report", "pubdate": "2024"},
                    }
                },
            )
        if path.endswith("/efetch.fcgi"):
            efetch_attempt["count"] += 1
            if efetch_attempt["count"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
            call_counts["efetch"] += 1
            return httpx.Response(200, text=articles_xml)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    cfg = MedicalCorpusConfig(
        topic="Synthetic Disease",
        max_articles=10,
        min_words=0,
        output_dir=tmp_path / "data",
        cache_dir=tmp_path / "data" / "cache",
        documents_path=tmp_path / "data" / "documents.jsonl",
        corpus_manifest_path=tmp_path / "data" / "corpus_manifest.json",
        report_path=tmp_path / "docs" / "corpus_report.md",
        max_retries=2,
        batch_size=10,
    )

    with httpx.Client(transport=transport) as http_client:
        client = NCBIClient(
            email="dev@example.org",
            api_key="dummy_key",
            rate_limit_rps=0.0,
            max_retries=2,
            client=http_client,
        )
        stats = run_ingestion(cfg, client=client, limit=2)
        assert stats.records_written == 2
        assert stats.skipped_by_reason == {"license_rejected": 1}
        assert call_counts["efetch"] == 1

        # Re-running uses disk XML cache without additional EFetch calls
        stats_second = run_ingestion(cfg, client=client, limit=2)
        assert stats_second.records_written == 2
        assert call_counts["efetch"] == 1

    lines = cfg.documents_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    saved = [json.loads(line) for line in lines]
    assert {item["pmcid"] for item in saved} == {"PMC101", "PMC103"}
    assert all("verified_license=" in item["inclusion_reason"] for item in saved)

    report_path = write_corpus_report(cfg.documents_path, cfg.report_path, topic=cfg.topic)
    report_md = report_path.read_text(encoding="utf-8")
    assert "Document count:** 2" in report_md
    assert "Total words:** 55" in report_md
    assert "| CC BY |" in report_md
    assert "| CC0 |" in report_md
    assert "## 5 Shortest Documents" in report_md
    assert "## 5 Longest Documents" in report_md


def test_esearch_rejects_above_10k_window() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200))
    with httpx.Client(transport=transport) as http_client:
        client = NCBIClient(email="dev@example.org", rate_limit_rps=0.0, client=http_client)
        with pytest.raises(ValueError, match="10000"):
            client.esearch("asthma", retstart=9500, retmax=600)


def test_cli_report_runs_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from evidence_desk.cli import main

    docs_path = tmp_path / "documents.jsonl"
    report_path = tmp_path / "report.md"
    cfg_path = tmp_path / "cfg.yaml"

    record_json = json.dumps(
        {
            "pmcid": "PMC777",
            "pmid": None,
            "doi": None,
            "title": "CLI Report Synthetic Doc",
            "authors": ["Ada Lovelace"],
            "journal": "Synth Med",
            "year": 2025,
            "article_type": "review-article",
            "license": {"type": "CC BY", "url": "https://creativecommons.org/licenses/by/4.0/"},
            "article_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC777/",
            "inclusion_reason": "preferred_type=review-article; verified_license=CC BY",
            "sections": [{"heading": "Abstract", "text": "Short synthetic abstract text."}],
        }
    )
    docs_path.write_text(record_json + "\n", encoding="utf-8")
    cfg_path.write_text(
        f'topic: "Test Topic"\n'
        f'documents_path: "{docs_path.as_posix()}"\n'
        f'report_path: "{report_path.as_posix()}"\n',
        encoding="utf-8",
    )

    exit_code = main(["report", "--config", str(cfg_path)])
    assert exit_code == 0
    assert report_path.exists()
    assert "Document count:** 1" in report_path.read_text(encoding="utf-8")
    stdout = capsys.readouterr().out
    assert "Generated corpus report" in stdout


def test_corpus_manifest_hash_and_assert_corpus_matches(tmp_path: Path) -> None:
    from evidence_desk.ingestion.corpus_manifest import (
        CorpusMismatchError,
        assert_corpus_matches,
        compute_corpus_sha256,
        write_corpus_manifest,
    )

    docs_path = tmp_path / "documents.jsonl"
    manifest_path = tmp_path / "corpus_manifest.json"
    rec_a = {
        "pmcid": "PMC2",
        "title": "Doc Two",
        "authors": [],
        "license": {"type": "CC BY", "url": "https://creativecommons.org/licenses/by/4.0/"},
        "article_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC2/",
        "inclusion_reason": "test",
        "sections": [{"heading": "Body", "text": "Text two."}],
    }
    rec_b = {
        "pmcid": "PMC1",
        "title": "Doc One",
        "authors": [],
        "license": {"type": "CC BY", "url": "https://creativecommons.org/licenses/by/4.0/"},
        "article_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
        "inclusion_reason": "test",
        "sections": [{"heading": "Body", "text": "Text one."}],
    }
    docs_path.write_text(json.dumps(rec_a) + "\n" + json.dumps(rec_b) + "\n", encoding="utf-8")
    manifest = write_corpus_manifest(
        docs_path,
        manifest_path,
        excluded_by_reason={"below_min_words": 2},
        topic="Test",
        min_words=800,
        exclude_article_types=["correction"],
        license_allowlist=["CC BY"],
    )
    assert manifest["doc_count"] == 2
    assert assert_corpus_matches(manifest["corpus_sha256"], docs_path) == manifest["corpus_sha256"]

    # Reordered by pmcid produces the identical SHA-256
    docs_path.write_text(json.dumps(rec_b) + "\n" + json.dumps(rec_a) + "\n", encoding="utf-8")
    _, reordered_sha = compute_corpus_sha256(docs_path)
    assert reordered_sha == manifest["corpus_sha256"]

    # Content modification raises CorpusMismatchError
    rec_b["title"] = "Tampered Doc One"
    docs_path.write_text(json.dumps(rec_b) + "\n" + json.dumps(rec_a) + "\n", encoding="utf-8")
    with pytest.raises(CorpusMismatchError):
        assert_corpus_matches(manifest["corpus_sha256"], docs_path)
