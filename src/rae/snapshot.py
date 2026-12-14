"""Build a snapshot: paradigms -> knowledge graph -> findings -> candidate topics -> scores -> ranking."""

from __future__ import annotations

import logging
import time
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.core.corpus import CorpusView
from rae.db.models import Snapshot, WeightProfile
from rae.graph.kg import persist_graph
from rae.paradigm.induce import induce_paradigms
from rae.scoring.features import DEFAULT_WEIGHTS, FeatureContext
from rae.topics.dedup import dedup_and_rank
from rae.topics.findings import persist_findings
from rae.topics.generate import GenerationConfig, generate_topics

log = logging.getLogger(__name__)


def resolve_weights(s: Session, profile: str | None) -> dict[str, float]:
    if not profile:
        return dict(DEFAULT_WEIGHTS)
    wp = s.scalars(select(WeightProfile).where(WeightProfile.name == profile)).first()
    if wp is None:
        raise ValueError(f"weight profile '{profile}' not found")
    return {**DEFAULT_WEIGHTS, **wp.weights}


def build_snapshot(
    s: Session,
    domain_id: int,
    cutoff: date | None = None,
    kind: str = "live",
    paradigm_target: int = 40,
    gen: GenerationConfig | None = None,
    weight_profile: str | None = None,
    include_demo: bool = True,
    snapshot: Snapshot | None = None,
) -> Snapshot:
    gen = gen or GenerationConfig()
    gen.weights = resolve_weights(s, weight_profile) if weight_profile else gen.weights
    snap = snapshot or Snapshot(domain_id=domain_id, kind=kind, cutoff_date=cutoff,
                                params={"paradigm_target": paradigm_target, "min_support": gen.min_support,
                                        "max_pair_cooc": gen.max_pair_cooc, "weights": gen.weights,
                                        "weight_profile": weight_profile})
    if snapshot is None:
        s.add(snap)
        s.flush()
    snap.status = "running"
    s.commit()
    timings: dict[str, float] = {}
    t0 = time.time()
    view = CorpusView.load(s, domain_id, cutoff=cutoff, include_demo=include_demo)
    stats: dict = {"papers": len(view.papers), "elements": len(view.elements), "concepts": len(view.concepts),
                   "extraction_coverage": round(view.extraction_coverage, 3),
                   "max_date": view.max_date.isoformat() if view.max_date else None}
    timings["load"] = time.time() - t0
    t = time.time()
    stats["paradigms"] = induce_paradigms(s, snap.id, view, target_count=paradigm_target)
    timings["paradigms"] = time.time() - t
    t = time.time()
    stats["graph"] = persist_graph(s, snap.id, view)
    timings["graph"] = time.time() - t
    t = time.time()
    stats["findings"] = persist_findings(s, snap.id, view, min_support=gen.min_support)
    timings["findings"] = time.time() - t
    t = time.time()
    ctx = FeatureContext(view, gen.min_support)
    stats["topics"] = generate_topics(s, snap.id, view, gen, ctx)
    timings["topics"] = time.time() - t
    t = time.time()
    stats["ranking"] = dedup_and_rank(s, snap.id)
    timings["ranking"] = time.time() - t
    stats["timings_s"] = {k: round(v, 2) for k, v in timings.items()}
    snap.stats = stats
    snap.status = "done"
    s.commit()
    log.info("snapshot %s built: %s", snap.id, stats)
    return snap
