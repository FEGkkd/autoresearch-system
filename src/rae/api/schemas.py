from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


class DomainIn(BaseModel):
    name: str
    description: str | None = None
    queries: dict[str, str] = Field(default_factory=dict, description="{source: query}")


class IngestIn(BaseModel):
    source: str = Field("arxiv", description="arxiv | openalex | semantic_scholar | plugin name")
    query: str
    max_papers: int = Field(200, ge=1, le=100_000)
    mode: Literal["backfill", "update"] = "backfill"
    page_size: int = Field(100, ge=1, le=1000)
    since: date | None = None
    until: date | None = None


class ExtractIn(BaseModel):
    extractor: str = "rule"
    limit: int | None = None
    workers: int = 4


class GenerationIn(BaseModel):
    min_support: int = 3
    max_pair_cooc: int = 0
    max_candidates: int = 200_000
    triple_beam: int = 2000


class SnapshotIn(BaseModel):
    cutoff: date | None = None
    paradigm_target: int = 40
    generation: GenerationIn = Field(default_factory=GenerationIn)
    weight_profile: str | None = None
    include_demo: bool = False


class BacktestIn(BaseModel):
    cutoff: date
    horizon_days: int = 730
    generation: GenerationIn = Field(default_factory=GenerationIn)
    weight_profile: str | None = None
    include_demo: bool = False


class SourceSpec(BaseModel):
    source: str
    query: str
    max_papers: int = 200
    mode: Literal["backfill", "update"] = "backfill"
    since: date | None = None
    until: date | None = None


class PipelineIn(BaseModel):
    sources: list[SourceSpec] = Field(default_factory=list)
    extractors: list[str] = Field(default_factory=lambda: ["rule"])
    fulltext: bool = False
    paradigm_target: int = 40
    generation: GenerationIn = Field(default_factory=GenerationIn)
    weight_profile: str | None = None
    review_top_k: int = 0
    plan_top_k: int = 5
    plan_llm: bool = False
    budget_usd: float | None = None
    include_demo: bool = False


class WeightsIn(BaseModel):
    name: str
    weights: dict[str, float]
    notes: str | None = None


class RescoreIn(BaseModel):
    weights: dict[str, float] | None = None
    weight_profile: str | None = None


class MergeIn(BaseModel):
    keep_id: int
    merge_id: int


class OutcomeIn(BaseModel):
    title: str
    status: Literal["success", "partial", "failure", "abandoned", "in_progress"]
    topic_id: int | None = None
    result_summary: str | None = None
    failure_reason: str | None = None
    cost_hours: float | None = None
    cost_usd: float | None = None
    compute_hours: float | None = None
    evidence_url: str | None = None


class ReviewIn(BaseModel):
    top_k: int = 20
    budget_usd: float | None = None


class PlanIn(BaseModel):
    use_llm: bool = False


class JobOut(BaseModel):
    id: int
    kind: str
    status: str
    params: dict[str, Any]
    progress: dict[str, Any]
    checkpoint: dict[str, Any]
    attempts: int
    error: str | None
    cost_usd: float

    model_config = {"from_attributes": True}
