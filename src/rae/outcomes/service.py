"""Record real research outcomes (results, failures, cost) and calibrate weights from them."""

from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.db.models import Outcome, Topic, WeightProfile
from rae.scoring.features import DIMENSIONS

STATUSES = ("success", "partial", "failure", "abandoned", "in_progress")


def record_outcome(s: Session, title: str, status: str, topic_id: int | None = None, **kw) -> Outcome:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    feats = {}
    if topic_id is not None:
        t = s.get(Topic, topic_id)
        if t is None:
            raise ValueError("topic not found")
        feats = {"features": t.features, "total_score": t.total_score, "confidence": t.confidence,
                 "snapshot_id": t.snapshot_id}
    o = Outcome(title=title, status=status, topic_id=topic_id, features_at_selection=feats, **kw)
    s.add(o)
    s.commit()
    return o


def outcome_summary(s: Session) -> dict:
    rows = list(s.scalars(select(Outcome)))
    by = {st: [o for o in rows if o.status == st] for st in STATUSES}
    return {
        "n": len(rows),
        "by_status": {k: len(v) for k, v in by.items()},
        "total_cost_hours": float(sum(o.cost_hours or 0 for o in rows)),
        "total_cost_usd": float(sum(o.cost_usd or 0 for o in rows)),
        "failure_reasons": [o.failure_reason for o in rows if o.failure_reason],
    }


def calibrate_from_outcomes(s: Session, name: str = "calibrated_outcomes", min_n: int = 8) -> WeightProfile:
    from sklearn.linear_model import LogisticRegression

    X, Y = [], []
    for o in s.scalars(select(Outcome).where(Outcome.status.in_(["success", "partial", "failure", "abandoned"]))):
        f = (o.features_at_selection or {}).get("features")
        if not f:
            continue
        X.append([f.get(d, 0.0) for d in DIMENSIONS])
        Y.append(1 if o.status in ("success", "partial") else 0)
    if len(Y) < min_n or len(set(Y)) < 2:
        raise ValueError(f"need >= {min_n} finished outcomes linked to topics, with successes and failures "
                         f"(have {len(Y)})")
    clf = LogisticRegression(max_iter=1000).fit(np.array(X), np.array(Y))
    coef = np.clip(clf.coef_[0], 0, None)
    if coef.sum() == 0:
        coef = np.ones_like(coef)
    w = {d: float(c / coef.sum()) for d, c in zip(DIMENSIONS, coef, strict=True)}
    existing = s.scalars(select(WeightProfile).where(WeightProfile.name == name)).first()
    if existing:
        existing.weights, existing.notes = w, f"refit on {len(Y)} outcomes"
        s.commit()
        return existing
    wp = WeightProfile(name=name, weights=w, source="calibrated_outcomes", notes=f"fit on {len(Y)} outcomes")
    s.add(wp)
    s.commit()
    return wp
