"""Document data models for evidence-desk ingestion."""

from pydantic import BaseModel, Field


class LicenseInfo(BaseModel):
    """Verified open-access license metadata extracted from article XML."""

    type: str
    url: str


class Section(BaseModel):
    """A cleaned narrative section extracted from an article."""

    heading: str
    text: str


class DocumentRecord(BaseModel):
    """Normalized biomedical document record persisted to documents.jsonl."""

    pmcid: str
    pmid: str | None = None
    doi: str | None = None
    title: str
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    year: int | None = None
    article_type: str | None = None
    license: LicenseInfo
    article_url: str
    inclusion_reason: str
    dropped_boilerplate_sections: int = 0
    sections: list[Section]

    def word_count(self) -> int:
        """Count whitespace-delimited words across all extracted sections."""
        return sum(len(section.text.split()) for section in self.sections)
