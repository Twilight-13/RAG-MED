"""Parser for NISO JATS XML articles into clean DocumentRecord objects."""

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

from evidence_desk.ingestion.license import extract_verified_license
from evidence_desk.ingestion.models import DocumentRecord, Section
from evidence_desk.ingestion.xml_utils import (
    find_child,
    find_children,
    find_first_descendant,
    local_name,
)
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

# Elements dropped from narrative extraction per corpus specification
_IGNORED_TAGS = frozenset(
    {
        "back",
        "ref-list",
        "ref",
        "fig",
        "fig-group",
        "table-wrap",
        "table-wrap-group",
        "table",
        "supplementary-material",
        "media",
        "graphic",
        "inline-graphic",
        "glyph-data",
        "private-char",
        "svg",
        "tex-math",
        "annotation",
        "annotation-xml",
        "object-id",
        "fn-group",
        "fn",
        "ack",
        "glossary",
    }
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_WHITESPACE_RE = re.compile(r"\s+")
_BLOCK_BOUNDARY_TAGS = frozenset(
    {"p", "list", "list-item", "disp-quote", "statement", "title", "label"}
)
_BIBR_MARKER = "\x00BIBR\x00"
_BIBR_BRACKET_RE = re.compile(r"\s*\[\s*\x00BIBR\x00(?:[\s,;–—\-]*\x00BIBR\x00)*\s*\]")
_BIBR_PAREN_RE = re.compile(r"\s*\(\s*\x00BIBR\x00(?:[\s,;–—\-]*\x00BIBR\x00)*\s*\)")
_BIBR_CHAIN_RE = re.compile(r"\x00BIBR\x00(?:[\s,;–—\-]*\x00BIBR\x00)+")
_BIBR_BEFORE_PUNCT_RE = re.compile(r"\s*\x00BIBR\x00(?=[.,;:!?)])")
_BIBR_OPEN_DELIM_RE = re.compile(r"([(\[])\s*[;,]\s*")

_BOILERPLATE_HEADINGS = frozenset(
    {
        "supplementary information",
        "supplementary material",
        "supplementary materials",
        "supporting information",
        "supplementary data",
        "electronic supplementary material",
        "supplementary file",
        "supplementary files",
        "acknowledgement",
        "acknowledgements",
        "acknowledgment",
        "acknowledgments",
        "funding",
        "funding information",
        "funding statement",
        "funding sources",
        "sources of funding",
        "financial support",
        "declaration",
        "declarations",
        "declaration of interest",
        "declaration of interests",
        "declaration of competing interest",
        "declaration of competing interests",
        "declarations of interest",
        "author contribution",
        "author contributions",
        "authors contribution",
        "authors contributions",
        "authors' contributions",
        "author's contributions",
        "credit authorship contribution statement",
        "competing interest",
        "competing interests",
        "conflict of interest",
        "conflicts of interest",
        "conflict of interest statement",
        "conflicts of interest statement",
        "ethics",
        "ethics statement",
        "ethics statements",
        "ethics approval",
        "ethics approval and consent to participate",
        "ethical approval",
        "ethical statement",
        "institutional review board statement",
        "informed consent statement",
        "consent for publication",
        "data availability",
        "data availability statement",
        "code availability",
        "code availability statement",
        "data and code availability",
        "data and code availability statement",
        "availability of data and materials",
        "availability of data",
        "abbreviations",
        "list of abbreviations",
        "disclosure",
        "disclosures",
        "financial disclosure",
        "financial disclosures",
        "publisher's note",
        "publishers note",
        "publisher note",
    }
)
_SUPP_LINK_TEXT_RE = re.compile(
    r"^(?:"
    r"(?:the\s+)?(?:online\s+version\s+contains\s+)?(?:electronic\s+)?"
    r"(?:supplementary|supporting)\s+(?:material|information|data|files?)\b"
    r".{0,160}?(?:available\s+at|below\s+is\s+the\s+link|https?://|10\.\d{4,9}/)"
    r"|below\s+is\s+the\s+link\s+to\s+the\s+(?:electronic\s+)?(?:supplementary|supporting)"
    r"\s+(?:material|information)"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParseResult:
    """Outcome of parsing a single JATS XML document."""

    record: DocumentRecord | None
    skip_reason: str | None = None
    subjects: tuple[str, ...] = ()
    dropped_boilerplate_sections: int = 0


def _normalize_heading_for_boilerplate(heading: str) -> str:
    leaf = heading.split(">")[-1].strip()
    leaf = leaf.replace("\u2019", "'").replace("\u2018", "'")
    leaf = re.sub(r"^\s*\d+(?:\.\d+)*[.:)]?\s*", "", leaf)
    leaf = leaf.strip(" .:;,-").lower()
    return _WHITESPACE_RE.sub(" ", leaf)


def is_boilerplate_heading(heading: str) -> bool:
    """Return True if a section heading denotes non-evidence boilerplate."""
    normalized = _normalize_heading_for_boilerplate(heading)
    return normalized in _BOILERPLATE_HEADINGS


def is_supplementary_link_only_text(text: str) -> bool:
    """Return True if section text consists solely of a supplementary-link notice."""
    compact = _WHITESPACE_RE.sub(" ", text).strip()
    if not compact or len(compact) > 400:
        return False
    return bool(_SUPP_LINK_TEXT_RE.match(compact))


def _clean_inline_text(elem: ET.Element) -> str:
    parts: list[str] = []

    def _walk(node: ET.Element, is_root: bool = False) -> None:
        tag = local_name(node.tag)
        if tag in _IGNORED_TAGS:
            return
        if tag == "xref" and node.attrib.get("ref-type", "").strip().lower() == "bibr":
            parts.append(_BIBR_MARKER)
            return
        if tag == "break":
            parts.append(" ")
            return
        is_nested_block = not is_root and tag in _BLOCK_BOUNDARY_TAGS
        if is_nested_block:
            parts.append(" ")
        if node.text:
            parts.append(node.text)
        for child in node:
            _walk(child)
            if child.tail:
                parts.append(child.tail)
        if is_nested_block:
            parts.append(" ")

    _walk(elem, is_root=True)
    raw = "".join(parts)
    if _BIBR_MARKER in raw:
        raw = _BIBR_BRACKET_RE.sub("", raw)
        raw = _BIBR_PAREN_RE.sub("", raw)
        raw = _BIBR_CHAIN_RE.sub(_BIBR_MARKER, raw)
        raw = _BIBR_BEFORE_PUNCT_RE.sub("", raw)
        raw = raw.replace(_BIBR_MARKER, " ")
        raw = _BIBR_OPEN_DELIM_RE.sub(r"\1", raw)
    return _WHITESPACE_RE.sub(" ", raw).strip()


def normalize_pmcid(raw_id: str) -> str:
    """Normalize a numeric or prefixed PMCID into canonical 'PMC<digits>' form."""
    cleaned = raw_id.strip().upper()
    if "." in cleaned:
        cleaned = cleaned.split(".", 1)[0]
    if cleaned.startswith("PMC"):
        return cleaned
    return f"PMC{cleaned}"


def _extract_article_element(root: ET.Element) -> ET.Element | None:
    if local_name(root.tag) == "article":
        return root
    for child in root:
        if local_name(child.tag) == "article":
            return child
    return find_first_descendant(root, "article")


def extract_article_ids(
    article_meta: ET.Element | None,
) -> tuple[str | None, str | None, str | None]:
    """Extract (pmcid, pmid, doi) from a JATS <article-meta> element."""
    pmcid: str | None = None
    pmid: str | None = None
    doi: str | None = None

    for aid in find_children(article_meta, "article-id"):
        id_type = aid.attrib.get("pub-id-type", "").strip().lower()
        val = (aid.text or "").strip()
        if not val:
            continue
        if id_type in {"pmcid", "pmc"} and pmcid is None:
            pmcid = normalize_pmcid(val)
        elif id_type == "pmid" and pmid is None:
            pmid = val
        elif id_type == "doi" and doi is None:
            doi = val
    return pmcid, pmid, doi


def _extract_authors(article_meta: ET.Element | None) -> list[str]:
    authors: list[str] = []
    for contrib_group in find_children(article_meta, "contrib-group"):
        for contrib in find_children(contrib_group, "contrib"):
            if contrib.attrib.get("contrib-type", "author") != "author":
                continue
            name_elem = find_child(contrib, "name")
            if name_elem is not None:
                surname_el = find_child(name_elem, "surname")
                given_el = find_child(name_elem, "given-names")
                surname = _clean_inline_text(surname_el) if surname_el is not None else ""
                given = _clean_inline_text(given_el) if given_el is not None else ""
                full_name = f"{given} {surname}".strip()
                if full_name:
                    authors.append(full_name)
                continue
            collab_elem = find_child(contrib, "collab")
            if collab_elem is not None:
                collab_name = _clean_inline_text(collab_elem)
                if collab_name:
                    authors.append(collab_name)
    return authors


def _extract_journal(front: ET.Element | None) -> str | None:
    journal_meta = find_child(front, "journal-meta")
    if journal_meta is None:
        return None
    title_group = find_child(journal_meta, "journal-title-group")
    journal_title = find_child(title_group, "journal-title")
    if journal_title is None:
        journal_title = find_child(journal_meta, "journal-title")
    if journal_title is not None:
        text = _clean_inline_text(journal_title)
        if text:
            return text
    journal_id = find_child(journal_meta, "journal-id")
    if journal_id is not None:
        text = _clean_inline_text(journal_id)
        if text:
            return text
    return None


def _extract_year(article_meta: ET.Element | None) -> int | None:
    pub_dates = find_children(article_meta, "pub-date")
    if not pub_dates:
        return None

    def _priority(elem: ET.Element) -> int:
        pub_type = elem.attrib.get("pub-type", "").lower()
        pub_fmt = elem.attrib.get("publication-format", "").lower()
        if pub_type == "epub" or pub_fmt == "electronic":
            return 0
        if pub_type == "ppub" or pub_fmt == "print":
            return 1
        if pub_type == "collection":
            return 2
        if pub_type == "pmc-release":
            return 3
        return 4

    for pub_date in sorted(pub_dates, key=_priority):
        year_elem = find_child(pub_date, "year")
        if year_elem is not None and year_elem.text:
            match = _YEAR_RE.search(year_elem.text)
            if match:
                return int(match.group(1))
        string_date = find_child(pub_date, "string-date")
        if string_date is not None:
            match = _YEAR_RE.search(_clean_inline_text(string_date))
            if match:
                return int(match.group(1))
    return None


def _extract_subjects(article_meta: ET.Element | None) -> tuple[str, ...]:
    categories = find_child(article_meta, "article-categories")
    if categories is None:
        return ()
    subjects: list[str] = []
    for elem in categories.iter():
        if local_name(elem.tag) == "subject":
            text = _clean_inline_text(elem)
            if text and text not in subjects:
                subjects.append(text)
    return tuple(subjects)


def _extract_child_paragraphs(child: ET.Element) -> list[str]:
    tag = local_name(child.tag)
    if tag in _IGNORED_TAGS or tag in {"title", "label", "sec"}:
        return []
    if tag == "p":
        text = _clean_inline_text(child)
        return [text] if text else []
    if tag == "list":
        items: list[str] = []
        for item in child:
            if local_name(item.tag) == "list-item":
                item_text = _clean_inline_text(item)
                if item_text:
                    items.append(f"- {item_text}")
        return ["\n".join(items)] if items else []
    if tag in {"disp-quote", "boxed-text", "statement"}:
        nested: list[str] = []
        for sub in child:
            nested.extend(_extract_child_paragraphs(sub))
        return nested
    return []


def _extract_ordered_container_sections(
    container: ET.Element,
    heading_for_direct: str,
    child_parent_headings: list[str],
    out: list[Section],
    default_child_heading: str,
) -> int:
    """Extract sections from a container while preserving exact document reading order."""
    dropped = 0
    pending: list[str] = []

    def _flush() -> None:
        nonlocal dropped
        if not pending:
            return
        text = "\n\n".join(pending)
        pending.clear()
        if is_boilerplate_heading(heading_for_direct) or is_supplementary_link_only_text(text):
            dropped += 1
            return
        out.append(Section(heading=heading_for_direct, text=text))

    for child in container:
        if local_name(child.tag) == "sec":
            _flush()
            dropped += _extract_sec_recursive(
                child,
                child_parent_headings,
                out,
                default_heading=default_child_heading,
            )
        else:
            pending.extend(_extract_child_paragraphs(child))

    _flush()
    return dropped


def _count_sections_in_subtree(sec_elem: ET.Element) -> int:
    """Count leaf/direct sections inside a dropped boilerplate <sec> subtree."""
    child_secs = find_children(sec_elem, "sec")
    if not child_secs:
        return 1
    has_direct = any(_extract_child_paragraphs(child) for child in sec_elem)
    return (1 if has_direct else 0) + sum(_count_sections_in_subtree(child) for child in child_secs)


def _extract_sec_recursive(
    sec_elem: ET.Element,
    parent_headings: list[str],
    out: list[Section],
    default_heading: str = "Section",
) -> int:
    title_elem = find_child(sec_elem, "title")
    raw_heading = _clean_inline_text(title_elem) if title_elem is not None else ""
    if raw_heading and is_boilerplate_heading(raw_heading):
        return _count_sections_in_subtree(sec_elem)

    headings = parent_headings + (
        [raw_heading] if raw_heading else ([] if parent_headings else [default_heading])
    )
    full_heading = " > ".join(headings)
    return _extract_ordered_container_sections(
        sec_elem,
        heading_for_direct=full_heading,
        child_parent_headings=headings,
        out=out,
        default_child_heading=default_heading,
    )


def _extract_abstract_sections(article_meta: ET.Element | None) -> tuple[list[Section], int]:
    abstracts = find_children(article_meta, "abstract")
    if not abstracts:
        return [], 0

    chosen = next(
        (
            ab
            for ab in abstracts
            if ab.attrib.get("abstract-type", "").lower() not in {"graphical", "teaser"}
        ),
        None,
    )
    if chosen is None:
        return [], 0

    sections: list[Section] = []
    dropped = _extract_ordered_container_sections(
        chosen,
        heading_for_direct="Abstract",
        child_parent_headings=["Abstract"],
        out=sections,
        default_child_heading="Abstract",
    )
    return sections, dropped


def _extract_body_sections(body: ET.Element) -> tuple[list[Section], int]:
    sections: list[Section] = []
    dropped = _extract_ordered_container_sections(
        body,
        heading_for_direct="Body",
        child_parent_headings=[],
        out=sections,
        default_child_heading="Body",
    )
    return sections, dropped


def parse_jats_xml(
    xml_content: str | bytes,
    allowlist: Sequence[str] = ("CC BY", "CC0"),
    pmcid_hint: str | None = None,
    inclusion_reason: str = "verified_oa",
) -> ParseResult:
    """Parse a JATS XML article string into a verified DocumentRecord.

    Drops reference lists (<back>, <ref-list>), inline <xref ref-type="bibr"> citations,
    figures, tables, and boilerplate sections.
    """
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return ParseResult(record=None, skip_reason="invalid_xml")

    article = _extract_article_element(root)
    if article is None:
        return ParseResult(record=None, skip_reason="missing_article")

    front = find_child(article, "front")
    article_meta = find_child(front, "article-meta")
    subjects = _extract_subjects(article_meta)

    license_info = extract_verified_license(article, allowlist=allowlist)
    if license_info is None:
        return ParseResult(record=None, skip_reason="license_rejected", subjects=subjects)

    body = find_child(article, "body")
    if body is None:
        return ParseResult(record=None, skip_reason="missing_body", subjects=subjects)

    pmcid, pmid, doi = extract_article_ids(article_meta)
    if pmcid is None and pmcid_hint:
        pmcid = normalize_pmcid(pmcid_hint)
    if pmcid is None:
        return ParseResult(record=None, skip_reason="missing_pmcid", subjects=subjects)

    title_group = find_child(article_meta, "title-group")
    title_elem = find_child(title_group, "article-title")
    title = _clean_inline_text(title_elem) if title_elem is not None else ""
    if not title:
        return ParseResult(record=None, skip_reason="missing_title", subjects=subjects)

    abstract_sections, dropped_abs = _extract_abstract_sections(article_meta)
    body_sections, dropped_body = _extract_body_sections(body)
    sections = abstract_sections + body_sections
    dropped_total = dropped_abs + dropped_body
    if dropped_total > 0:
        logger.info(
            "Dropped boilerplate sections",
            extra={"pmcid": pmcid, "dropped_boilerplate_sections": dropped_total},
        )
    if not sections:
        return ParseResult(
            record=None,
            skip_reason="empty_sections",
            subjects=subjects,
            dropped_boilerplate_sections=dropped_total,
        )

    article_type = article.attrib.get("article-type")
    record = DocumentRecord(
        pmcid=pmcid,
        pmid=pmid,
        doi=doi,
        title=title,
        authors=_extract_authors(article_meta),
        journal=_extract_journal(front),
        year=_extract_year(article_meta),
        article_type=article_type.strip() if article_type else None,
        license=license_info,
        article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        inclusion_reason=inclusion_reason,
        dropped_boilerplate_sections=dropped_total,
        sections=sections,
    )
    return ParseResult(
        record=record,
        skip_reason=None,
        subjects=subjects,
        dropped_boilerplate_sections=dropped_total,
    )
