"""Medical corpus pipeline orchestrating search, caching, verification, and JSONL output."""

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from evidence_desk.config.settings import MedicalCorpusConfig
from evidence_desk.ingestion.corpus_manifest import write_corpus_manifest
from evidence_desk.ingestion.jats_parser import parse_jats_xml
from evidence_desk.ingestion.models import DocumentRecord
from evidence_desk.ingestion.ncbi_client import NCBIClient, SummaryItem
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

_LICENSE_FILTER_MAP = {
    "CC BY": '"cc by license"[filter]',
    "CC0": '"cc0 license"[filter]',
}
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


@dataclass
class _Candidate:
    pmcid: str
    matched_queries: list[str] = field(default_factory=list)
    relevance_rank: int | None = None
    summary: SummaryItem | None = None
    score: float = 0.0


@dataclass(frozen=True)
class IngestionStats:
    """Summary counters produced by an ingestion run."""

    candidates_found: int
    records_written: int
    skipped_by_reason: dict[str, int]
    output_path: Path


def _build_topic_clause(topic: str, focused: bool) -> str:
    cleaned = topic.strip()
    has_operators = any(op in cleaned for op in (" AND ", " OR ", " NOT ", "[", "]"))
    if has_operators:
        return f"({cleaned})"
    phrase = cleaned.strip('"')
    if focused:
        return f'("{phrase}"[Title] OR "{phrase}"[Abstract])'
    return f'"{phrase}"'


def build_search_queries(config: MedicalCorpusConfig) -> dict[str, str]:
    """Build PMC ESearch queries derived from the single editable `topic` field."""
    license_terms = [_LICENSE_FILTER_MAP[lic] for lic in config.license_allowlist]
    license_clause = " OR ".join(license_terms)
    focused_topic = _build_topic_clause(config.topic, focused=True)
    broad_topic = _build_topic_clause(config.topic, focused=False)

    focused_base = f'{focused_topic} AND "open access"[filter] AND ({license_clause})'
    broad_base = f'{broad_topic} AND "open access"[filter] AND ({license_clause})'

    pref_terms = " OR ".join(f'"{kw}"[Title]' for kw in config.preferred_article_types)
    preferred_focused = f"({focused_base}) AND ({pref_terms})" if pref_terms else focused_base
    return {
        "preferred_focused": preferred_focused,
        "general_focused": focused_base,
        "general_broad": broad_base,
    }


def _extract_summary_year(summary: SummaryItem | None) -> int | None:
    if summary is None:
        return None
    for raw in (summary.epubdate, summary.pubdate):
        match = _YEAR_RE.search(raw)
        if match:
            return int(match.group(1))
    return None


def _matches_preferred_keywords(text: str, keywords: list[str]) -> str | None:
    lowered = text.lower()
    for kw in keywords:
        if kw.lower() in lowered:
            return kw
    return None


def _score_candidate(
    candidate: _Candidate,
    config: MedicalCorpusConfig,
    current_year: int,
) -> float:
    score = 0.0
    topic_phrase = config.topic.strip().strip('"').lower()
    title_lower = candidate.summary.title.lower() if candidate.summary else ""

    if topic_phrase and topic_phrase in title_lower:
        score += 10.0
    if any(q.startswith("preferred") for q in candidate.matched_queries):
        score += 8.0
    if candidate.summary and _matches_preferred_keywords(
        candidate.summary.title, config.preferred_article_types
    ):
        score += 6.0

    year = _extract_summary_year(candidate.summary)
    if year is not None:
        if year >= current_year - config.recent_years_window:
            score += 5.0
        elif year >= current_year - (2 * config.recent_years_window):
            score += 2.0
        score += max(0.0, (year - 1990) * 0.01)

    if candidate.relevance_rank is not None:
        score += max(0.5, 4.0 - (candidate.relevance_rank * 0.02))
    return score


def _build_inclusion_reason(
    candidate: _Candidate,
    record: DocumentRecord,
    subjects: tuple[str, ...],
    config: MedicalCorpusConfig,
    current_year: int,
) -> str:
    reasons: list[str] = []
    if record.article_type and _matches_preferred_keywords(
        record.article_type.replace("-", " "), config.preferred_article_types
    ):
        reasons.append(f"preferred_type={record.article_type}")
    elif subjects and any(
        _matches_preferred_keywords(subj, config.preferred_article_types) for subj in subjects
    ):
        reasons.append("preferred_subject")
    elif kw := _matches_preferred_keywords(record.title, config.preferred_article_types):
        reasons.append(f"preferred_title_keyword={kw}")

    if record.year is not None and record.year >= current_year - config.recent_years_window:
        reasons.append(f"recent_year={record.year}")
    if candidate.relevance_rank is not None:
        reasons.append(f"relevance_rank={candidate.relevance_rank + 1}")
    if candidate.matched_queries:
        reasons.append(f"queries={','.join(candidate.matched_queries)}")
    reasons.append(f"verified_license={record.license.type}")
    return "; ".join(reasons)


def _write_jsonl_atomic(path: Path, records: list[DocumentRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
    tmp_path.replace(path)


def run_ingestion(
    config: MedicalCorpusConfig,
    client: NCBIClient,
    limit: int | None = None,
) -> IngestionStats:
    """Search PMC OA, rank preferred candidates, verify XML licenses, and save JSONL."""
    target_limit = limit if limit is not None else config.max_articles
    current_year = datetime.now(tz=UTC).year
    queries = build_search_queries(config)
    candidate_window = min(max(target_limit * 3, 60), 2000)

    candidates_by_id: dict[str, _Candidate] = {}

    def _register(pmcids: list[str], tag: str, is_relevance: bool = False) -> None:
        for idx, pmcid in enumerate(pmcids):
            cand = candidates_by_id.setdefault(pmcid, _Candidate(pmcid=pmcid))
            if tag not in cand.matched_queries:
                cand.matched_queries.append(tag)
            if is_relevance and cand.relevance_rank is None:
                cand.relevance_rank = idx

    _register(
        client.esearch(queries["preferred_focused"], retmax=candidate_window, sort="relevance"),
        "preferred_focused_relevant",
        is_relevance=True,
    )
    _register(
        client.esearch(queries["preferred_focused"], retmax=candidate_window, sort="pubdate"),
        "preferred_focused_recent",
    )
    _register(
        client.esearch(queries["general_focused"], retmax=candidate_window, sort="relevance"),
        "general_focused_relevant",
        is_relevance=True,
    )
    _register(
        client.esearch(queries["general_focused"], retmax=candidate_window, sort="pubdate"),
        "general_focused_recent",
    )
    if len(candidates_by_id) < target_limit:
        _register(
            client.esearch(queries["general_broad"], retmax=candidate_window, sort="relevance"),
            "general_broad_relevant",
            is_relevance=True,
        )

    all_pmcids = list(candidates_by_id.keys())
    logger.info(
        "Candidate pool assembled",
        extra={"unique_candidates": len(all_pmcids), "limit": target_limit},
    )

    summaries = client.esummary(all_pmcids)
    for pmcid, cand in candidates_by_id.items():
        cand.summary = summaries.get(pmcid)
        cand.score = _score_candidate(cand, config, current_year)

    ranked_candidates = sorted(
        candidates_by_id.values(),
        key=lambda item: (-item.score, item.pmcid),
    )

    records: list[DocumentRecord] = []
    skipped_by_reason: dict[str, int] = {}
    excluded_types = {t.strip().lower() for t in config.exclude_article_types}
    fetch_chunk_size = max(
        config.batch_size * 2,
        target_limit if target_limit <= 40 else config.batch_size * 2,
    )

    for start in range(0, len(ranked_candidates), fetch_chunk_size):
        if len(records) >= target_limit:
            break
        chunk = ranked_candidates[start : start + fetch_chunk_size]
        xml_map = client.fetch_jats_articles(
            [cand.pmcid for cand in chunk],
            cache_dir=config.cache_dir,
            batch_size=config.batch_size,
        )

        for cand in chunk:
            if len(records) >= target_limit:
                break
            xml_text = xml_map.get(cand.pmcid)
            if xml_text is None:
                skipped_by_reason["missing_efetch_xml"] = (
                    skipped_by_reason.get("missing_efetch_xml", 0) + 1
                )
                continue

            parsed = parse_jats_xml(
                xml_text,
                allowlist=config.license_allowlist,
                pmcid_hint=cand.pmcid,
            )
            if parsed.record is None:
                reason = parsed.skip_reason or "parse_failed"
                skipped_by_reason[reason] = skipped_by_reason.get(reason, 0) + 1
                logger.info("Skipped candidate", extra={"pmcid": cand.pmcid, "reason": reason})
                continue

            article_type_norm = (parsed.record.article_type or "").strip().lower()
            if article_type_norm in excluded_types:
                reason = f"excluded_article_type:{article_type_norm}"
                skipped_by_reason[reason] = skipped_by_reason.get(reason, 0) + 1
                logger.info("Excluded candidate", extra={"pmcid": cand.pmcid, "reason": reason})
                continue

            if parsed.record.word_count() < config.min_words:
                reason = "below_min_words"
                skipped_by_reason[reason] = skipped_by_reason.get(reason, 0) + 1
                logger.info(
                    "Excluded short candidate",
                    extra={
                        "pmcid": cand.pmcid,
                        "words": parsed.record.word_count(),
                        "min_words": config.min_words,
                    },
                )
                continue

            inclusion_reason = _build_inclusion_reason(
                cand, parsed.record, parsed.subjects, config, current_year
            )
            final_record = parsed.record.model_copy(update={"inclusion_reason": inclusion_reason})
            records.append(final_record)

    _write_jsonl_atomic(config.documents_path, records)
    manifest = write_corpus_manifest(
        documents_path=config.documents_path,
        manifest_path=config.corpus_manifest_path,
        excluded_by_reason=skipped_by_reason,
        topic=config.topic,
        min_words=config.min_words,
        exclude_article_types=config.exclude_article_types,
        license_allowlist=config.license_allowlist,
    )
    logger.info(
        "Ingestion finished",
        extra={
            "records_written": len(records),
            "output_path": str(config.documents_path),
            "corpus_sha256": manifest["corpus_sha256"][:12],
            "skipped": json.dumps(skipped_by_reason),
        },
    )
    return IngestionStats(
        candidates_found=len(all_pmcids),
        records_written=len(records),
        skipped_by_reason=skipped_by_reason,
        output_path=config.documents_path,
    )
