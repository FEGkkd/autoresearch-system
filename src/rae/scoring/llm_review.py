"""Optional LLM deep analysis of top candidates. Stored separately from the deterministic score; it never
overwrites it. Cost is bounded by the LLM client's budget guard."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.db.models import Element, Paper, Topic
from rae.llm.client import BudgetExceeded, LLMClient

log = logging.getLogger(__name__)

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["promising", "uncertain", "weak"]},
        "llm_score": {"type": "number"},
        "novelty_assessment": {"type": "string"},
        "feasibility_assessment": {"type": "string"},
        "key_risks": {"type": "array", "items": {"type": "string"}},
        "suggested_refinement": {"type": "string"},
    },
    "required": ["verdict", "llm_score", "novelty_assessment", "feasibility_assessment", "key_risks",
                 "suggested_refinement"],
    "additionalProperties": False,
}
SYSTEM = ("You are a critical senior researcher reviewing candidate research topics. Judge only from the "
          "evidence provided; say 'insufficient evidence' rather than guessing. Do not invent papers or results.")


def _context(s: Session, t: Topic, per_comp: int = 2) -> dict:
    ev = []
    for cid, pids in (t.evidence or {}).get("component_papers", {}).items():
        for pid in pids[:per_comp]:
            p = s.get(Paper, pid)
            q = s.scalars(select(Element.evidence).where(Element.paper_id == pid, Element.concept_id == int(cid)).limit(1)).first()
            ev.append({"paper_id": pid, "title": p.title, "year": p.year, "quote": q})
    return {"title": t.title, "statement": t.statement, "components": t.components,
            "deterministic_features": t.features, "evidence": ev}


def review_top(s: Session, snapshot_id: int, top_k: int = 20, llm: LLMClient | None = None) -> dict:
    llm = llm or LLMClient()
    if not llm.enabled:
        return {"reviewed": 0, "skipped": "LLM provider is 'none'"}
    topics = list(s.scalars(select(Topic).where(Topic.snapshot_id == snapshot_id, Topic.duplicate_of.is_(None),
                                                Topic.tier >= 2, Topic.rank.is_not(None)).order_by(Topic.rank).limit(top_k)))
    payloads = [(t.id, json.dumps(_context(s, t), default=str)) for t in topics]

    def work(item: tuple[int, str]) -> tuple[int, dict | None, str | None]:
        tid, ctx = item
        try:
            return tid, llm.complete_json("review", SYSTEM, "Review this candidate topic:\n" + ctx, SCHEMA), None
        except BudgetExceeded as e:
            return tid, None, f"budget: {e}"
        except Exception as e:
            return tid, None, f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(max_workers=llm.s.llm_concurrency) as pool:
        results = list(pool.map(work, payloads))
    n, errors = 0, []
    for tid, out, err in results:
        t = s.get(Topic, tid)
        if out is not None:
            t.llm_review = {**out, "model": llm.provider.model}
            t.tier = max(t.tier, 3)
            n += 1
        else:
            errors.append({"topic_id": tid, "error": err})
    s.commit()
    return {"reviewed": n, "errors": errors, "spent_usd": round(llm.spent_usd, 4), "llm_stats": llm.stats}


# --- Offline review: export candidates for a reviewer (a person, or Claude in a chat session) and import the
# verdicts. Imported reviews are stored like LLM reviews, labelled with the reviewer, and never change the
# deterministic score; ``dedup_and_rank`` only moves topics judged weak or incoherent behind the others.

REVIEW_VERDICTS = ("promising", "uncertain", "weak")


def _short(text: str | None, n: int = 220) -> str | None:
    if not text:
        return text
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def export_for_review(s: Session, snapshot_id: int, top_k: int = 200, per_comp: int = 2) -> list[dict]:
    """Compact, evidence-carrying records of the top-``top_k`` ranked topics."""
    from rae.db.models import Paradigm

    topics = list(s.scalars(select(Topic).where(Topic.snapshot_id == snapshot_id, Topic.duplicate_of.is_(None),
                                                Topic.tier >= 2, Topic.rank.is_not(None))
                            .order_by(Topic.rank).limit(top_k)))
    out = []
    for t in topics:
        comps = []
        for c in t.components:
            ev = []
            for pid in (t.evidence or {}).get("component_papers", {}).get(str(c["concept_id"]), [])[:per_comp]:
                p = s.get(Paper, pid)
                q = s.scalars(select(Element.evidence).where(Element.paper_id == pid,
                                                             Element.concept_id == c["concept_id"]).limit(1)).first()
                ev.append({"paper_id": pid, "year": p.year, "title": _short(p.title, 140), "quote": _short(q)})
            comps.append({"type": c["type"], "name": c["name"], "support": c.get("support"), "evidence": ev})
        f = t.features or {}
        par = s.get(Paradigm, t.paradigm_id) if t.paradigm_id else None
        out.append({
            "topic_id": t.id, "rank": t.rank, "kind": t.kind, "title": t.title, "total_score": round(t.total_score, 4),
            "paradigm": par.label if par else None, "components": comps,
            "features": {k: round(float(f.get(k, 0.0)), 3) for k in
                         ("plausibility", "feasibility", "momentum", "confidence", "cooc_text", "near_cooc")},
        })
    return out


def _topic_key(t: Topic) -> tuple:
    return (t.kind, tuple(sorted((c["type"], c["name"].lower()) for c in t.components)))


def import_reviews(s: Session, records: list[dict], reviewer: str, snapshot_id: int | None = None) -> dict:
    """Store reviewer verdicts: {topic_id, verdict, coherent, issues?, note?}. Unknown ids are reported.

    With ``snapshot_id``, verdicts given for topics of an earlier snapshot are carried over to the topic of
    that snapshot with the same kind and component names (so a review survives re-extraction and rebuilds);
    reviewed topics with no counterpart there are reported as ``not_carried``."""
    index: dict[tuple, Topic] = {}
    if snapshot_id is not None:
        for t in s.scalars(select(Topic).where(Topic.snapshot_id == snapshot_id)):
            index.setdefault(_topic_key(t), t)
    n, missing, bad, not_carried, carried = 0, [], [], [], 0
    for r in records:
        t = s.get(Topic, int(r["topic_id"]))
        if t is None:
            missing.append(r["topic_id"])
            continue
        if snapshot_id is not None and t.snapshot_id != snapshot_id:
            t = index.get(_topic_key(t))
            if t is None:
                not_carried.append(r["topic_id"])
                continue
            carried += 1
        if r.get("verdict") not in REVIEW_VERDICTS:
            bad.append(r["topic_id"])
            continue
        t.llm_review = {"verdict": r["verdict"], "coherent": bool(r.get("coherent", True)),
                        "issues": list(r.get("issues", [])), "note": r.get("note", ""),
                        "model": reviewer, "source": "imported review"}
        t.tier = max(t.tier, 3)
        n += 1
    s.commit()
    out = {"imported": n, "missing_topic_ids": missing, "invalid_verdicts": bad}
    if snapshot_id is not None:
        out.update(carried_over=carried, not_carried=not_carried)
    return out


def is_rejected(review: dict | None) -> bool:
    return bool(review) and (review.get("verdict") == "weak" or review.get("coherent") is False)
