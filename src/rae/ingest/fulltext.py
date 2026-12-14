"""Full-text retrieval and parsing (open-access PDFs only, e.g. arXiv)."""

from __future__ import annotations

import io
import logging
import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from rae.db.models import Paper
from rae.sources.http import CachedHttp

log = logging.getLogger(__name__)

SECTION_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|related work|background|method(?:s|ology)?|approach|"
    r"experiments?|results|evaluation|discussion|limitations|conclusions?)\s*$",
    re.I | re.M,
)


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader  # optional dependency: pip install .[fulltext]

    reader = PdfReader(io.BytesIO(data))
    parts = [(pg.extract_text() or "") for pg in reader.pages]
    text = "\n".join(parts)
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line breaks
    return re.sub(r"[ \t]+", " ", text)


def split_sections(text: str) -> dict[str, str]:
    marks = [(m.start(), m.group(1).lower()) for m in SECTION_RE.finditer(text)]
    if not marks:
        return {"body": text}
    out: dict[str, str] = {}
    for i, (start, name) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        out.setdefault(name, text[start:end].strip())
    return out


def fetch_fulltext(s: Session, paper_ids: list[int] | None = None, limit: int = 50,
                   http: CachedHttp | None = None) -> dict[str, int]:
    http = http or CachedHttp(min_interval_s=3.0)
    q = select(Paper).where(Paper.fulltext_status == "none", Paper.pdf_url.is_not(None), Paper.is_demo.is_(False))
    if paper_ids:
        q = q.where(Paper.id.in_(paper_ids))
    stats = {"ok": 0, "failed": 0}
    for p in s.scalars(q.limit(limit)).all():
        try:
            p.fulltext = pdf_to_text(http.get(p.pdf_url))[:400_000]
            p.fulltext_status = "ok" if p.fulltext.strip() else "failed"
            stats["ok" if p.fulltext_status == "ok" else "failed"] += 1
        except Exception as e:  # network / parse errors are recorded, not fatal
            log.warning("fulltext failed for paper %s: %s", p.id, e)
            p.fulltext_status = "failed"
            stats["failed"] += 1
        s.commit()
    return stats
