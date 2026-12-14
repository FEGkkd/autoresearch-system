"""Source adapter contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable


@dataclass
class RawPaper:
    """A paper record exactly as normalised from one source. No field is ever invented:
    missing values stay ``None``."""

    source: str
    source_id: str
    title: str
    abstract: str | None = None
    authors: list[str] = field(default_factory=list)
    published_date: date | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    s2_id: str | None = None
    venue: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = None
    references: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class FetchPage:
    papers: list[RawPaper]
    next_cursor: dict[str, Any] | None  # None = exhausted
    total: int | None = None  # total hits reported by the source for this query, when available


@runtime_checkable
class SourceAdapter(Protocol):
    name: str

    def fetch_page(
        self, query: str, cursor: dict[str, Any] | None, page_size: int, since: date | None = None,
        until: date | None = None,
    ) -> FetchPage: ...
