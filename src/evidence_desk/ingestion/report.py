"""Generate docs/corpus_report.md from an ingested documents.jsonl corpus."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evidence_desk.ingestion.models import DocumentRecord
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

_PREFIX_CLEAN_RE = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class DocWordSummary:
    """Word count summary for a single document."""

    pmcid: str
    title: str
    year: int | None
    license_type: str
    word_count: int


def classify_section_type(heading: str) -> str:
    """Bucket a raw section heading into a standard biomedical section type."""
    leaf = heading.split(">")[-1].strip().lower()
    root = heading.split(">")[0].strip().lower()

    if root.startswith("abstract") or "abstract" in leaf:
        return "Abstract"
    if any(k in leaf for k in ("introduction", "background", "overview")):
        return "Introduction / Background"
    if any(
        k in leaf
        for k in ("method", "material", "protocol", "study design", "participants", "search")
    ):
        return "Methods"
    if any(k in leaf for k in ("result", "finding", "outcome", "efficacy", "safety")):
        return "Results"
    if any(k in leaf for k in ("discussion", "limitation", "interpretation")):
        return "Discussion"
    if any(k in leaf for k in ("conclusion", "summary", "future", "recommendation")):
        return "Conclusions"
    if any(k in leaf for k in ("case", "clinical", "patient")):
        return "Case / Clinical"
    return "Other"


def load_documents(documents_path: Path) -> list[DocumentRecord]:
    """Read DocumentRecord entries from a JSONL file."""
    if not documents_path.exists():
        raise FileNotFoundError(f"Corpus JSONL file not found: {documents_path}")
    records: list[DocumentRecord] = []
    with documents_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(DocumentRecord.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid record on line {line_num} of {documents_path}") from exc
    return records


def _pct(part: int, total: int) -> str:
    if total <= 0:
        return "0.0%"
    return f"{(part / total) * 100:.1f}%"


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _title_prefix_6words(title: str) -> str | None:
    normalized = _PREFIX_CLEAN_RE.sub(" ", title.lower())
    words = normalized.split()
    if len(words) < 6:
        return None
    return " ".join(words[:6])


def build_corpus_report_markdown(records: list[DocumentRecord], topic: str) -> str:
    """Render a Markdown summary report for the provided corpus records."""
    doc_count = len(records)
    doc_summaries: list[DocWordSummary] = []
    section_words: Counter[str] = Counter()
    section_counts: Counter[str] = Counter()
    year_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    article_type_counts: Counter[str] = Counter()
    journal_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()

    kept_sections = 0
    dropped_boilerplate_total = 0
    docs_with_boilerplate = 0

    for rec in records:
        words = rec.word_count()
        doc_summaries.append(
            DocWordSummary(
                pmcid=rec.pmcid,
                title=rec.title,
                year=rec.year,
                license_type=rec.license.type,
                word_count=words,
            )
        )
        year_key = str(rec.year) if rec.year is not None else "Unknown"
        year_counts[year_key] += 1
        license_counts[rec.license.type] += 1
        article_type_counts[rec.article_type or "unspecified"] += 1
        journal_counts[rec.journal or "Unknown"] += 1

        prefix = _title_prefix_6words(rec.title)
        if prefix is not None:
            prefix_counts[prefix] += 1

        kept_sections += len(rec.sections)
        dropped_boilerplate_total += rec.dropped_boilerplate_sections
        if rec.dropped_boilerplate_sections > 0:
            docs_with_boilerplate += 1

        for sec in rec.sections:
            sec_type = classify_section_type(sec.heading)
            sec_wc = len(sec.text.split())
            section_counts[sec_type] += 1
            section_words[sec_type] += sec_wc

    total_words = sum(item.word_count for item in doc_summaries)
    avg_words = round(total_words / doc_count, 1) if doc_count else 0.0
    total_candidate_sections = kept_sections + dropped_boilerplate_total

    lines: list[str] = [
        "# Medical Corpus Report",
        "",
        f"- **Topic:** {topic}",
        f"- **Document count:** {doc_count}",
        f"- **Total words:** {total_words:,}",
        f"- **Average words per document:** {avg_words:,}",
        f"- **Kept narrative sections:** {kept_sections:,}",
        (
            f"- **Dropped boilerplate sections:** {dropped_boilerplate_total:,} "
            f"({_pct(dropped_boilerplate_total, total_candidate_sections)} of "
            f"{total_candidate_sections:,} candidate sections; across "
            f"{docs_with_boilerplate:,}/{doc_count} docs)"
        ),
        "",
        "> **Note:** Reference lists (`<back>`/`<ref-list>`), inline `<xref ref-type='bibr'>` "
        "citations, figures, tables, and boilerplate sections are excluded during JATS parsing.",
        "",
        "## Words per Document Percentiles",
        "",
        "| Metric | Words |",
        "|---|---:|",
    ]
    if doc_summaries:
        wc_arr = np.array([item.word_count for item in doc_summaries], dtype=np.float64)
        pct_points = [10, 25, 50, 75, 90, 95]
        pct_vals = np.percentile(wc_arr, pct_points)
        lines.append(f"| min | {int(wc_arr.min()):,} |")
        for p, val in zip(pct_points, pct_vals, strict=True):
            label = f"p{p} (median)" if p == 50 else f"p{p}"
            lines.append(f"| {label} | {int(round(val)):,} |")
        lines.append(f"| max | {int(wc_arr.max()):,} |")
    else:
        lines.append("| (none) | 0 |")

    lines.extend(
        [
            "",
            "## Words per Section Type",
            "",
            "| Section Type | Section Count | Words | Share of Words |",
            "|---|---:|---:|---:|",
        ]
    )
    for sec_type, words in section_words.most_common():
        share = _pct(words, total_words)
        lines.append(f"| {sec_type} | {section_counts[sec_type]:,} | {words:,} | {share} |")
    if not section_words:
        lines.append("| (none) | 0 | 0 | 0.0% |")

    lines.extend(
        [
            "",
            "## License Breakdown",
            "",
            "| License | Documents | Share |",
            "|---|---:|---:|",
        ]
    )
    for lic, count in license_counts.most_common():
        lines.append(f"| {lic} | {count:,} | {_pct(count, doc_count)} |")
    if not license_counts:
        lines.append("| (none) | 0 | 0.0% |")

    lines.extend(
        [
            "",
            "## Year Distribution",
            "",
            "| Year | Documents | Share |",
            "|---|---:|---:|",
        ]
    )
    sorted_years = sorted(
        year_counts.items(),
        key=lambda kv: -1 if kv[0] == "Unknown" else int(kv[0]),
        reverse=True,
    )
    for yr, count in sorted_years:
        lines.append(f"| {yr} | {count:,} | {_pct(count, doc_count)} |")
    if not sorted_years:
        lines.append("| (none) | 0 | 0.0% |")

    lines.extend(
        [
            "",
            "## Top 10 Journals",
            "",
            "| Journal | Documents | Share |",
            "|---|---:|---:|",
        ]
    )
    for journal, count in journal_counts.most_common(10):
        lines.append(f"| {_escape_md(journal)} | {count:,} | {_pct(count, doc_count)} |")
    if not journal_counts:
        lines.append("| (none) | 0 | 0.0% |")

    lines.extend(
        [
            "",
            "## Top 10 Repeated 6-Word Title Prefixes",
            "",
            "| 6-Word Title Prefix | Documents | Share |",
            "|---|---:|---:|",
        ]
    )
    repeated_prefixes = [(pref, cnt) for pref, cnt in prefix_counts.most_common() if cnt >= 2][:10]
    for pref, count in repeated_prefixes:
        lines.append(f"| `{_escape_md(pref)}` | {count:,} | {_pct(count, doc_count)} |")
    if not repeated_prefixes:
        lines.append("| (no repeated 6-word prefixes) | 0 | 0.0% |")

    lines.extend(
        [
            "",
            "## JATS Article Types",
            "",
            "| Article Type | Documents | Share |",
            "|---|---:|---:|",
        ]
    )
    for atype, count in article_type_counts.most_common():
        lines.append(f"| `{atype}` | {count:,} | {_pct(count, doc_count)} |")
    if not article_type_counts:
        lines.append("| (none) | 0 | 0.0% |")

    shortest = sorted(doc_summaries, key=lambda d: (d.word_count, d.pmcid))[:5]
    longest = sorted(doc_summaries, key=lambda d: (-d.word_count, d.pmcid))[:5]

    lines.extend(
        [
            "",
            "## 5 Shortest Documents",
            "",
            "| PMCID | Year | License | Words | Title |",
            "|---|---|---|---:|---|",
        ]
    )
    for doc in shortest:
        lines.append(
            f"| {doc.pmcid} | {doc.year or 'Unknown'} | {doc.license_type} | "
            f"{doc.word_count:,} | {_escape_md(doc.title)} |"
        )

    lines.extend(
        [
            "",
            "## 5 Longest Documents",
            "",
            "| PMCID | Year | License | Words | Title |",
            "|---|---|---|---:|---|",
        ]
    )
    for doc in longest:
        lines.append(
            f"| {doc.pmcid} | {doc.year or 'Unknown'} | {doc.license_type} | "
            f"{doc.word_count:,} | {_escape_md(doc.title)} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_corpus_report(documents_path: Path, report_path: Path, topic: str) -> Path:
    """Load documents.jsonl and write the Markdown corpus report."""
    records = load_documents(documents_path)
    markdown = build_corpus_report_markdown(records, topic=topic)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")
    logger.info(
        "Corpus report generated",
        extra={"doc_count": len(records), "report_path": str(report_path)},
    )
    return report_path
