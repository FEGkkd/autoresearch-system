"""Duplicate detection and record merging."""

from __future__ import annotations

import re

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from rae.core.text import hamming, normalize_title, simhash
from rae.db.models import Paper
from rae.sources.base import RawPaper

NEAR_DUP_HAMMING = 3


def clean_arxiv_id(aid: str | None) -> str | None:
    if not aid:
        return None
    aid = aid.strip().replace("arXiv:", "")
    return re.sub(r"v\d+$", "", aid)


def paper_simhash(title: str, abstract: str | None) -> int:
    return simhash(normalize_title(title) + " " + (abstract or "")[:600])


def find_duplicate(s: Session, rp: RawPaper) -> Paper | None:
    conds = []
    if rp.doi:
        conds.append(Paper.doi == rp.doi.lower())
    aid = clean_arxiv_id(rp.arxiv_id)
    if aid:
        conds.append(Paper.arxiv_id == aid)
    if rp.openalex_id:
        conds.append(Paper.openalex_id == rp.openalex_id)
    if rp.s2_id:
        conds.append(Paper.s2_id == rp.s2_id)
    if conds:
        hit = s.scalars(select(Paper).where(or_(*conds)).limit(1)).first()
        if hit:
            return hit
    nt = normalize_title(rp.title)
    if len(nt) >= 12:
        cands = s.scalars(select(Paper).where(Paper.norm_title == nt).limit(5)).all()
        for c in cands:
            if rp.published_date is None or c.year is None or abs(c.year - rp.published_date.year) <= 1:
                return c
        # near-duplicate: same title prefix, SimHash within threshold
        sh = paper_simhash(rp.title, rp.abstract)
        prefix = nt[:40]
        for c in s.scalars(select(Paper).where(Paper.norm_title.like(prefix + "%")).limit(20)):
            if c.simhash is None or hamming(c.simhash, sh) > NEAR_DUP_HAMMING:
                continue
            if rp.published_date and c.year and abs(c.year - rp.published_date.year) > 1:
                continue
            # near-identical text is not enough: require shared authors when both lists are known
            a1 = {normalize_title(a) for a in rp.authors if a}
            a2 = {normalize_title(a) for a in (c.authors or []) if a}
            if a1 and a2 and not (a1 & a2):
                continue
            return c
    return None


def merge_into(p: Paper, rp: RawPaper) -> bool:
    """Fill missing fields from ``rp`` (never overwrite real values with other values). Returns changed."""
    changed = False

    def fill(attr: str, val: object) -> None:
        nonlocal changed
        if val not in (None, "", []) and getattr(p, attr) in (None, "", []):
            setattr(p, attr, val)
            changed = True

    fill("doi", rp.doi.lower() if rp.doi else None)
    fill("arxiv_id", clean_arxiv_id(rp.arxiv_id))
    fill("openalex_id", rp.openalex_id)
    fill("s2_id", rp.s2_id)
    fill("abstract", rp.abstract)
    fill("authors", rp.authors)
    fill("venue", rp.venue)
    fill("url", rp.url)
    fill("pdf_url", rp.pdf_url)
    fill("references", rp.references)
    if rp.published_date and (p.published_date is None or rp.published_date < p.published_date):
        # keep the earliest public date (e.g. arXiv preprint before journal version) -> safer for backtests
        p.published_date = rp.published_date
        p.year = rp.published_date.year
        changed = True
    if rp.citation_count is not None and (p.citation_count is None or rp.citation_count > p.citation_count):
        from rae.db.base import utcnow

        p.citation_count = rp.citation_count
        p.citation_count_at = utcnow()
        changed = True
    if changed and p.abstract:
        p.simhash = paper_simhash(p.title, p.abstract)
    return changed


def new_paper(rp: RawPaper, is_demo: bool = False) -> Paper:
    from rae.db.base import utcnow

    return Paper(
        doi=rp.doi.lower() if rp.doi else None,
        arxiv_id=clean_arxiv_id(rp.arxiv_id),
        openalex_id=rp.openalex_id,
        s2_id=rp.s2_id,
        title=rp.title,
        norm_title=normalize_title(rp.title),
        simhash=paper_simhash(rp.title, rp.abstract),
        abstract=rp.abstract,
        authors=rp.authors,
        venue=rp.venue,
        published_date=rp.published_date,
        year=rp.published_date.year if rp.published_date else None,
        url=rp.url,
        pdf_url=rp.pdf_url,
        citation_count=rp.citation_count,
        citation_count_at=utcnow() if rp.citation_count is not None else None,
        references=rp.references,
        is_demo=is_demo,
    )
