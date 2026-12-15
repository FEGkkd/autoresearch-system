"""ORM models.

Design rules:
* Every derived artefact (paradigm, edge, topic, score) belongs to a ``Snapshot`` = (domain, cutoff_date).
  Backtests create snapshots with a cutoff so that nothing published on/after the cutoff can leak in.
* Every extracted element stores an *exact* evidence quote and character offsets into the source field.
* ``is_demo`` marks synthetic demo records; real-mode queries exclude them.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from rae.db.base import Base, utcnow

# --------------------------------------------------------------------------- corpus


class Domain(Base):
    __tablename__ = "domains"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    queries: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # {source: query}
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Paper(Base):
    __tablename__ = "papers"
    id: Mapped[int] = mapped_column(primary_key=True)
    doi: Mapped[str | None] = mapped_column(String(255), index=True)
    arxiv_id: Mapped[str | None] = mapped_column(String(64), index=True)
    openalex_id: Mapped[str | None] = mapped_column(String(64), index=True)
    s2_id: Mapped[str | None] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(Text)
    norm_title: Mapped[str] = mapped_column(String(512), index=True)
    simhash: Mapped[int | None] = mapped_column(BigInteger, index=True)
    abstract: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list[str]] = mapped_column(JSON, default=list)
    venue: Mapped[str | None] = mapped_column(String(512))
    published_date: Mapped[date | None] = mapped_column(Date, index=True)
    year: Mapped[int | None] = mapped_column(Integer, index=True)
    url: Mapped[str | None] = mapped_column(Text)
    pdf_url: Mapped[str | None] = mapped_column(Text)
    # Citation counts are *current* values returned by APIs; they are never used in backtests (leakage).
    citation_count: Mapped[int | None] = mapped_column(Integer)
    citation_count_at: Mapped[datetime | None] = mapped_column(DateTime)
    references: Mapped[list[str]] = mapped_column(JSON, default=list)
    fulltext: Mapped[str | None] = mapped_column(Text)
    fulltext_status: Mapped[str] = mapped_column(String(32), default="none")  # none|ok|failed|unavailable
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    sources: Mapped[list[PaperSource]] = relationship(back_populates="paper", cascade="all, delete-orphan")
    elements: Mapped[list[Element]] = relationship(back_populates="paper", cascade="all, delete-orphan")


class PaperSource(Base):
    """Provenance: which source returned this paper, under which id."""

    __tablename__ = "paper_sources"
    __table_args__ = (UniqueConstraint("source", "source_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(String(64))
    source_id: Mapped[str] = mapped_column(String(255))
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    paper: Mapped[Paper] = relationship(back_populates="sources")


class DomainPaper(Base):
    __tablename__ = "domain_papers"
    __table_args__ = (UniqueConstraint("domain_id", "paper_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    domain_id: Mapped[int] = mapped_column(ForeignKey("domains.id", ondelete="CASCADE"), index=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    added_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    # Set when the domain's relevance rule rejects the paper (reason: no_any / no_context / excluded).
    # The link is kept so a looser rule can bring the paper back without re-fetching it.
    excluded: Mapped[str | None] = mapped_column(String(32), index=True)


class IngestCursor(Base):
    """Incremental-update state for (domain, source, query)."""

    __tablename__ = "ingest_cursors"
    __table_args__ = (UniqueConstraint("domain_id", "source", "query"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    domain_id: Mapped[int] = mapped_column(ForeignKey("domains.id", ondelete="CASCADE"))
    source: Mapped[str] = mapped_column(String(64))
    query: Mapped[str] = mapped_column(Text)
    state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


# --------------------------------------------------------------------------- extraction


class Concept(Base):
    __tablename__ = "concepts"
    __table_args__ = (UniqueConstraint("type", "name"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    type: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(255))  # canonical normalised key
    display_name: Mapped[str] = mapped_column(String(255))
    aliases: Mapped[list[str]] = mapped_column(JSON, default=list)


class Element(Base):
    """A typed research element mentioned in a paper, with exact evidence."""

    __tablename__ = "elements"
    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    concept_id: Mapped[int | None] = mapped_column(ForeignKey("concepts.id"), index=True)
    type: Mapped[str] = mapped_column(String(32), index=True)
    text: Mapped[str] = mapped_column(String(512))
    evidence: Mapped[str] = mapped_column(Text)  # exact substring of the source field
    field: Mapped[str] = mapped_column(String(32))  # title|abstract|fulltext
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    polarity: Mapped[int] = mapped_column(Integer, default=0)  # conclusions: +1 / -1 / 0
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    extractor: Mapped[str] = mapped_column(String(64))
    extractor_version: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    paper: Mapped[Paper] = relationship(back_populates="elements")


class PaperExtraction(Base):
    """Marks a paper as processed by an extractor version (enables resume / incremental runs)."""

    __tablename__ = "paper_extractions"
    __table_args__ = (UniqueConstraint("paper_id", "extractor", "extractor_version"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    extractor: Mapped[str] = mapped_column(String(64))
    extractor_version: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="ok")  # ok|failed
    n_elements: Mapped[int] = mapped_column(Integer, default=0)
    rejected_unverified: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


# --------------------------------------------------------------------------- snapshots & derived


class Snapshot(Base):
    """A (domain, cutoff) context. All derived artefacts hang off a snapshot."""

    __tablename__ = "snapshots"
    id: Mapped[int] = mapped_column(primary_key=True)
    domain_id: Mapped[int] = mapped_column(ForeignKey("domains.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16), default="live")  # live|backtest
    cutoff_date: Mapped[date | None] = mapped_column(Date)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Paradigm(Base):
    __tablename__ = "paradigms"
    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(ForeignKey("snapshots.id", ondelete="CASCADE"), index=True)
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("paradigms.id", ondelete="SET NULL"))
    level: Mapped[int] = mapped_column(Integer, default=1)  # 0 = top-level family, 1 = paradigm
    label: Mapped[str] = mapped_column(String(512))
    top_terms: Mapped[list[str]] = mapped_column(JSON, default=list)
    signature: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # top concepts per element type
    size: Mapped[int] = mapped_column(Integer, default=0)
    representative_paper_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default="active")  # active|merged|split
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class PaperParadigm(Base):
    __tablename__ = "paper_paradigms"
    __table_args__ = (UniqueConstraint("paper_id", "paradigm_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    paradigm_id: Mapped[int] = mapped_column(ForeignKey("paradigms.id", ondelete="CASCADE"), index=True)
    weight: Mapped[float] = mapped_column(Float, default=1.0)


class KGEdge(Base):
    __tablename__ = "kg_edges"
    __table_args__ = (Index("ix_kg_edges_snap_src_dst", "snapshot_id", "src_concept_id", "dst_concept_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(ForeignKey("snapshots.id", ondelete="CASCADE"), index=True)
    src_concept_id: Mapped[int] = mapped_column(ForeignKey("concepts.id"))
    dst_concept_id: Mapped[int] = mapped_column(ForeignKey("concepts.id"))
    relation: Mapped[str] = mapped_column(String(64))
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    paper_ids: Mapped[list[int]] = mapped_column(JSON, default=list)  # evidence


class Finding(Base):
    """Detected gaps / contradictions / missing mechanisms / transfer opportunities."""

    __tablename__ = "findings"
    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(ForeignKey("snapshots.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)  # gap|contradiction|missing_mechanism|transfer
    description: Mapped[str] = mapped_column(Text)
    concept_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # paper_ids / element_ids
    strength: Mapped[float] = mapped_column(Float, default=0.0)


class Topic(Base):
    __tablename__ = "topics"
    __table_args__ = (
        UniqueConstraint("snapshot_id", "signature"),
        Index("ix_topics_snapshot_score", "snapshot_id", "total_score"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(ForeignKey("snapshots.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    signature: Mapped[str] = mapped_column(String(255))
    title: Mapped[str] = mapped_column(Text)
    statement: Mapped[str] = mapped_column(Text)
    components: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    paradigm_id: Mapped[int | None] = mapped_column(ForeignKey("paradigms.id", ondelete="SET NULL"))
    finding_id: Mapped[int | None] = mapped_column(ForeignKey("findings.id", ondelete="SET NULL"))
    # tier: 0 generated, 1 passed prefilter, 2 scored, 3 llm-reviewed, 4 planned
    tier: Mapped[int] = mapped_column(Integer, default=0, index=True)
    features: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    scores: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    total_score: Mapped[float | None] = mapped_column(Float)
    confidence: Mapped[float | None] = mapped_column(Float)
    pareto_rank: Mapped[int | None] = mapped_column(Integer)
    rank: Mapped[int | None] = mapped_column(Integer)
    simhash: Mapped[int | None] = mapped_column(BigInteger)
    duplicate_of: Mapped[int | None] = mapped_column(ForeignKey("topics.id", ondelete="SET NULL"))
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    llm_review: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ResearchPlan(Base):
    __tablename__ = "research_plans"
    id: Mapped[int] = mapped_column(primary_key=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id", ondelete="CASCADE"), index=True)
    generator: Mapped[str] = mapped_column(String(64))
    content: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class WeightProfile(Base):
    __tablename__ = "weight_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    weights: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    source: Mapped[str] = mapped_column(String(32), default="manual")
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class BacktestRun(Base):
    __tablename__ = "backtest_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    domain_id: Mapped[int] = mapped_column(ForeignKey("domains.id", ondelete="CASCADE"), index=True)
    snapshot_id: Mapped[int | None] = mapped_column(ForeignKey("snapshots.id", ondelete="SET NULL"))
    cutoff_date: Mapped[date] = mapped_column(Date)
    horizon_days: Mapped[int] = mapped_column(Integer)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Outcome(Base):
    """A real research outcome reported by a user (success, failure, cost)."""

    __tablename__ = "outcomes"
    id: Mapped[int] = mapped_column(primary_key=True)
    topic_id: Mapped[int | None] = mapped_column(ForeignKey("topics.id", ondelete="SET NULL"), index=True)
    title: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16))  # success|partial|failure|abandoned|in_progress
    result_summary: Mapped[str | None] = mapped_column(Text)
    failure_reason: Mapped[str | None] = mapped_column(Text)
    cost_hours: Mapped[float | None] = mapped_column(Float)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    compute_hours: Mapped[float | None] = mapped_column(Float)
    evidence_url: Mapped[str | None] = mapped_column(Text)
    features_at_selection: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    recorded_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


# --------------------------------------------------------------------------- ops


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(64), index=True)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    progress: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    checkpoint: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    error: Mapped[str | None] = mapped_column(Text)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class LLMCall(Base):
    __tablename__ = "llm_calls"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), index=True)
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    purpose: Mapped[str] = mapped_column(String(64))
    cache_key: Mapped[str] = mapped_column(String(64), index=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class LLMCache(Base):
    __tablename__ = "llm_cache"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    response: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
