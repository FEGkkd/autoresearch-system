from __future__ import annotations

from collections.abc import Iterator

from fastapi import HTTPException
from sqlalchemy.orm import Session

from rae.config import get_settings
from rae.db.session import get_sessionmaker
from rae.jobs.runner import Executor

_executor: Executor | None = None


def get_db() -> Iterator[Session]:
    s = get_sessionmaker()()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def executor() -> Executor:
    global _executor
    if _executor is None:
        _executor = Executor(workers=2)
    return _executor


def require_demo_mode() -> None:
    if get_settings().mode != "demo":
        raise HTTPException(403, "Demo data is disabled in real mode. Start with RAE_MODE=demo to use synthetic data.")


def get_or_404(s: Session, model, id_: int):
    obj = s.get(model, id_)
    if obj is None:
        raise HTTPException(404, f"{model.__name__} {id_} not found")
    return obj
