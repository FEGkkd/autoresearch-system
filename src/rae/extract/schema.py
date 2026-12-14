"""Element schema shared by all extractors, and evidence verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

ELEMENT_TYPES = ("object", "problem", "method", "theory", "variable", "dataset", "conclusion")


@dataclass
class PaperText:
    paper_id: int
    title: str
    abstract: str | None
    fulltext: str | None = None

    def fields(self) -> dict[str, str]:
        out = {"title": self.title or ""}
        if self.abstract:
            out["abstract"] = self.abstract
        if self.fulltext:
            out["fulltext"] = self.fulltext
        return out


@dataclass
class ExtractedElement:
    type: str
    text: str  # surface name of the element
    evidence: str  # verbatim quote from the source field
    field: str
    char_start: int
    char_end: int
    confidence: float = 0.5
    polarity: int = 0
    canonical_hint: str | None = None  # e.g. acronym expansion

    def verify(self, paper: PaperText) -> bool:
        """Evidence must be an exact substring of the named field at the stated offsets, and the
        element name must occur inside its evidence (case-insensitive)."""
        src = paper.fields().get(self.field)
        if src is None or self.type not in ELEMENT_TYPES:
            return False
        if not (0 <= self.char_start < self.char_end <= len(src)):
            return False
        if src[self.char_start : self.char_end] != self.evidence:
            return False
        return self.type == "conclusion" or self.text.lower() in self.evidence.lower()


class Extractor(Protocol):
    name: str
    version: str

    def extract(self, paper: PaperText) -> list[ExtractedElement]: ...
