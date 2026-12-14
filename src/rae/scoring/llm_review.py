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
