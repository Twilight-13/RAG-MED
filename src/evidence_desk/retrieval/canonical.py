"""Deterministic canonical text builder and section span index."""

from dataclasses import dataclass

from evidence_desk.ingestion.models import DocumentRecord


@dataclass(frozen=True)
class SectionSpan:
    """Character offsets of a single section block inside canonical text."""

    heading: str
    start: int
    end: int
    text_start: int
    text_end: int


@dataclass(frozen=True)
class CanonicalDocument:
    """Deterministic canonical string and per-section character spans for a document."""

    pmcid: str
    text: str
    section_spans: tuple[SectionSpan, ...]


def canonical_text(doc: DocumentRecord) -> CanonicalDocument:
    """Build a deterministic canonical string and per-section (start, end) offsets.

    Each section is formatted as ``"{heading}\\n{text}"`` and joined by blank lines
    (``"\\n\\n"``). All downstream chunk offsets and evidence spans reference this string.
    """
    blocks: list[str] = []
    spans: list[SectionSpan] = []
    cursor = 0

    for idx, section in enumerate(doc.sections):
        if idx > 0:
            cursor += 2  # "\n\n" separator between section blocks
        block = f"{section.heading}\n{section.text}"
        start = cursor
        end = start + len(block)
        text_start = start + len(section.heading) + 1
        text_end = end
        blocks.append(block)
        spans.append(
            SectionSpan(
                heading=section.heading,
                start=start,
                end=end,
                text_start=text_start,
                text_end=text_end,
            )
        )
        cursor = end

    return CanonicalDocument(
        pmcid=doc.pmcid,
        text="\n\n".join(blocks),
        section_spans=tuple(spans),
    )
