from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rae.api.deps import executor, get_db, get_or_404, require_demo_mode
from rae.api.schemas import DomainIn, ExtractIn, IngestIn, JobOut, PipelineIn
from rae.config import get_settings
from rae.db.models import Domain, DomainPaper, Element, Paper, PaperSource
from rae.jobs.runner import create_job, run_job

router = APIRouter(tags=["corpus"])


def launch(s: Session, kind: str, params: dict, sync: bool) -> JobOut:
    j = create_job(s, kind, params)
    if sync:
        j = run_job(j.id)
    else:
        executor().submit(j.id)
    return JobOut.model_validate(j)


def domain_out(s: Session, d: Domain) -> dict:
    n = s.scalar(select(func.count()).select_from(DomainPaper).where(DomainPaper.domain_id == d.id,
                                                                     DomainPaper.excluded.is_(None)))
    n_ex = s.scalar(select(func.count()).select_from(DomainPaper).where(DomainPaper.domain_id == d.id,
                                                                        DomainPaper.excluded.is_not(None)))
    return {"id": d.id, "name": d.name, "description": d.description, "queries": d.queries,
            "is_demo": d.is_demo, "n_papers": n, "n_excluded": n_ex}


@router.get("/domains")
def list_domains(include_demo: bool | None = None, s: Session = Depends(get_db)) -> list[dict]:
    show_demo = include_demo if include_demo is not None else get_settings().mode == "demo"
    q = select(Domain) if show_demo else select(Domain).where(Domain.is_demo.is_(False))
    return [domain_out(s, d) for d in s.scalars(q)]


@router.post("/domains", status_code=201)
def create_domain(body: DomainIn, s: Session = Depends(get_db)) -> dict:
    from rae.ingest.service import get_or_create_domain

    d = get_or_create_domain(s, body.name, body.description, body.queries)
    s.commit()
    return domain_out(s, d)


@router.get("/domains/{domain_id}")
def get_domain(domain_id: int, s: Session = Depends(get_db)) -> dict:
    return domain_out(s, get_or_404(s, Domain, domain_id))


@router.post("/domains/{domain_id}/ingest", response_model=JobOut)
def ingest(domain_id: int, body: IngestIn, sync: bool = False, s: Session = Depends(get_db)) -> JobOut:
    get_or_404(s, Domain, domain_id)
    return launch(s, "ingest", {"domain_id": domain_id, **body.model_dump(mode="json")}, sync)


@router.get("/domains/{domain_id}/coverage")
def coverage(domain_id: int, s: Session = Depends(get_db)) -> dict:
    from rae.analytics.views import coverage as cov

    get_or_404(s, Domain, domain_id)
    return cov(s, domain_id)


@router.post("/domains/{domain_id}/extract", response_model=JobOut)
def extract(domain_id: int, body: ExtractIn, sync: bool = False, s: Session = Depends(get_db)) -> JobOut:
    get_or_404(s, Domain, domain_id)
    return launch(s, "extract", {"domain_id": domain_id, **body.model_dump()}, sync)


@router.post("/domains/{domain_id}/pipeline", response_model=JobOut)
def pipeline(domain_id: int, body: PipelineIn, sync: bool = False, s: Session = Depends(get_db)) -> JobOut:
    get_or_404(s, Domain, domain_id)
    return launch(s, "pipeline", {"domain_id": domain_id, **body.model_dump(mode="json")}, sync)


@router.get("/domains/{domain_id}/papers")
def list_papers(domain_id: int, limit: int = Query(50, le=500), offset: int = 0, q: str | None = None,
                s: Session = Depends(get_db)) -> list[dict]:
    stmt = (select(Paper).join(DomainPaper, DomainPaper.paper_id == Paper.id)
            .where(DomainPaper.domain_id == domain_id, DomainPaper.excluded.is_(None))
            .order_by(Paper.published_date.desc()))
    if q:
        stmt = stmt.where(Paper.title.ilike(f"%{q}%"))
    return [{"id": p.id, "title": p.title, "published_date": p.published_date, "venue": p.venue, "url": p.url,
             "doi": p.doi, "arxiv_id": p.arxiv_id, "is_demo": p.is_demo}
            for p in s.scalars(stmt.offset(offset).limit(limit))]


@router.get("/papers/{paper_id}")
def get_paper(paper_id: int, s: Session = Depends(get_db)) -> dict:
    p = get_or_404(s, Paper, paper_id)
    els = s.scalars(select(Element).where(Element.paper_id == p.id).order_by(Element.type)).all()
    return {
        "id": p.id, "title": p.title, "abstract": p.abstract, "authors": p.authors, "published_date": p.published_date,
        "venue": p.venue, "doi": p.doi, "arxiv_id": p.arxiv_id, "openalex_id": p.openalex_id, "s2_id": p.s2_id,
        "url": p.url, "pdf_url": p.pdf_url, "citation_count": p.citation_count, "citation_count_at": p.citation_count_at,
        "fulltext_status": p.fulltext_status, "is_demo": p.is_demo,
        "sources": [{"source": x.source, "source_id": x.source_id, "fetched_at": x.fetched_at}
                    for x in s.scalars(select(PaperSource).where(PaperSource.paper_id == p.id))],
        "elements": [{"id": e.id, "type": e.type, "text": e.text, "concept_id": e.concept_id, "evidence": e.evidence,
                      "field": e.field, "char_start": e.char_start, "char_end": e.char_end, "polarity": e.polarity,
                      "confidence": e.confidence, "extractor": f"{e.extractor}@{e.extractor_version}"} for e in els],
    }


@router.post("/demo/seed", dependencies=[Depends(require_demo_mode)])
def seed_demo(n_per_year: int = 60, extract: bool = True, s: Session = Depends(get_db)) -> dict:
    from rae.demo.data import seed_demo as seed
    from rae.extract.service import run_extraction

    d, st = seed(s, n_per_year=n_per_year)
    ex = run_extraction(s, d.id, "rule") if extract else None
    return {"domain": domain_out(s, d), "ingest": st.__dict__, "extract": ex,
            "warning": "SYNTHETIC DEMO DATA - not real papers"}
