from datetime import date

from sqlalchemy import func, select

from rae.db.models import DomainPaper, IngestCursor, Paper, PaperSource
from rae.ingest.service import get_or_create_domain, ingest
from rae.sources.base import FetchPage, RawPaper


class FakeSource:
    """In-memory source with deterministic paging."""

    name = "fake"

    def __init__(self, papers):
        self.papers = papers
        self.calls = []

    def fetch_page(self, query, cursor, page_size, since=None, until=None):
        self.calls.append((cursor, page_size, since))
        pool = [p for p in self.papers if since is None or (p.published_date and p.published_date >= since)]
        start = (cursor or {}).get("start", 0)
        chunk = pool[start : start + page_size]
        nxt = start + len(chunk)
        return FetchPage(chunk, {"start": nxt} if nxt < len(pool) else None)


def rp(i, **kw):
    base = dict(source="fake", source_id=f"f{i}", title=f"Test paper number {i} about robots",
                abstract=f"Abstract {i}.", published_date=date(2024, 1, 1 + i % 27))
    base.update(kw)
    return RawPaper(**base)


def test_dedup_across_ids_and_titles(db):
    d = get_or_create_domain(db, "t")
    src = FakeSource([
        rp(1, doi="10.1/ABC"),
        rp(2, source_id="x2", doi="10.1/abc", title="different title but same doi"),  # same DOI
        rp(3, arxiv_id="2401.00001v2"),
        rp(4, source_id="x4", arxiv_id="2401.00001", title="Other title"),  # same arXiv id (version stripped)
        rp(5, title="A Very Specific Title About Grippers"),
        rp(6, source_id="x6", title="a very specific title about GRIPPERS!"),  # same normalised title
        rp(7, abstract=None),  # skipped: no abstract
    ])
    st = ingest(db, d, src, "q", max_papers=100, page_size=3)
    assert st.inserted == 3 and st.skipped_no_abstract == 1
    assert db.scalar(select(func.count()).select_from(Paper)) == 3
    assert db.scalar(select(func.count()).select_from(PaperSource)) == 6  # provenance kept for every hit


def test_merge_fills_missing_fields_and_keeps_earliest_date(db):
    d = get_or_create_domain(db, "t")
    ingest(db, d, FakeSource([rp(1, doi="10.1/x", published_date=date(2024, 5, 1), venue=None)]), "q")
    ingest(db, d, FakeSource([rp(1, source_id="o1", doi="10.1/x", published_date=date(2024, 2, 1),
                                 venue="Venue", citation_count=4)]), "q2")
    p = db.scalars(select(Paper)).one()
    assert p.venue == "Venue" and p.published_date == date(2024, 2, 1) and p.citation_count == 4


def test_backfill_resumes_from_cursor(db):
    d = get_or_create_domain(db, "t")
    src = FakeSource([rp(i) for i in range(10)])
    st1 = ingest(db, d, src, "q", max_papers=4, page_size=2)
    assert st1.inserted == 4
    cur = db.scalars(select(IngestCursor)).one()
    assert cur.state["backfill_cursor"] == {"start": 4}
    st2 = ingest(db, d, src, "q", max_papers=100, page_size=2)
    assert st2.inserted == 6
    assert db.scalars(select(IngestCursor)).one().state["backfill_done"] is True
    assert ingest(db, d, src, "q").fetched == 0  # nothing more to backfill


def test_partial_page_is_refetched_not_skipped(db):
    d = get_or_create_domain(db, "t")
    src = FakeSource([rp(i) for i in range(6)])
    ingest(db, d, src, "q", max_papers=3, page_size=4)  # stops mid-page
    ingest(db, d, src, "q", max_papers=100, page_size=4)
    assert db.scalar(select(func.count()).select_from(DomainPaper)) == 6


def test_update_mode_uses_latest_date(db):
    d = get_or_create_domain(db, "t")
    old = [rp(i, published_date=date(2023, 1, 1 + i)) for i in range(3)]
    src = FakeSource(old)
    ingest(db, d, src, "q")
    src.papers = old + [rp(10, published_date=date(2024, 6, 1))]
    st = ingest(db, d, src, "q", mode="update")
    assert st.inserted == 1
    assert src.calls[-1][2] == date(2022, 12, 31)  # latest seen 2023-01-03 minus 3 days overlap


def test_near_duplicate_requires_shared_authors(db):
    d = get_or_create_domain(db, "t")
    a = rp(1, title="Diffusion policy for dexterous manipulation of cloth (part 1)", authors=["Ann Lee"])
    b = rp(2, title="Diffusion policy for dexterous manipulation of cloth (part 2)", authors=["Bo Chen"])
    c = rp(3, title="Diffusion policy for dexterous manipulation of cloth (part 3)", authors=["Ann Lee"])
    st = ingest(db, d, FakeSource([a, b, c]), "q")
    assert st.inserted == 2  # c is a near-duplicate of a (same authors); b is a different paper


def test_windows_have_separate_cursors_and_report_totals(db):
    d = get_or_create_domain(db, "t")
    src = FakeSource([rp(i) for i in range(5)])
    ingest(db, d, src, "q", since=date(2024, 1, 1), until=date(2024, 1, 31))
    ingest(db, d, src, "q", since=date(2024, 2, 1), until=date(2024, 2, 28))
    keys = sorted(c.query for c in db.scalars(select(IngestCursor)))
    assert keys == ["q @[2024-01-01..2024-01-31]", "q @[2024-02-01..2024-02-28]"]


def test_coverage_view(db):
    from rae.analytics.views import coverage

    d = get_or_create_domain(db, "t")
    ingest(db, d, FakeSource([rp(1, venue="ICRA"), rp(2)]), "q")
    c = coverage(db, d.id)
    assert c["papers"] == 2 and c["top_venues"]["ICRA"] == 1 and c["per_month"]


def test_relevance_rule_at_ingest_and_prune(db):
    from rae.ingest.service import Relevance, apply_relevance, set_relevance

    r = Relevance(any=["dexterous", "multi-finger*", "robotic hand"], context=["hand*", "grasp*", "manipulat*"],
                  exclude=["HEMT"], strong=["dexterous"])
    assert r.ok("Dexterous in-hand manipulation", None)
    assert r.reason("Multi-finger GaN HEMT layout", "transistor with multi-finger gates") == "excluded"
    assert r.reason("Dexterity in surgery", "surgeon dexterity") == "no_any"  # no 'any' term on word boundary
    assert r.ok("PANDORA: diffusion policy learning for dexterous piano playing", None)  # strong term
    assert r.reason("Multi-fingered gates", "a layout study") == "no_context"
    assert r.ok("A robotic hand-wrist device", "for grasping")  # hyphen after a match is fine
    d = get_or_create_domain(db, "dex")
    ingest(db, d, FakeSource([rp(1, title="Dexterous hand control"), rp(2, title="Something unrelated")]), "q0")
    set_relevance(db, d, ["dexterous"], ["hand"])
    st = ingest(db, d, FakeSource([rp(3, title="Dexterous hand grasp"), rp(4, title="Stock prices")]), "q")
    assert st.inserted == 2 and st.linked == 1 and st.skipped_offtopic == 1  # off-topic kept as an excluded link
    res = apply_relevance(db, d, dry_run=True)
    assert (res["checked"], res["offtopic"], res["kept"], res["newly_excluded"]) == (4, 2, 2, 1)

    def active():
        return db.scalar(select(func.count()).select_from(DomainPaper).where(
            DomainPaper.domain_id == d.id, DomainPaper.excluded.is_(None)))

    apply_relevance(db, d)
    assert active() == 2
    from rae.core.corpus import CorpusView

    assert len(CorpusView.load(db, d.id).papers) == 2
    set_relevance(db, d, ["dexterous", "stock"])  # loosen: the excluded paper comes back without a refetch
    assert apply_relevance(db, d)["restored"] == 1 and active() == 3
