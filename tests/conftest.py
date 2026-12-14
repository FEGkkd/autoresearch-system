from __future__ import annotations

import pytest

from rae.config import reset_settings_cache
from rae.db.session import init_db, reset_engines, session_scope


@pytest.fixture(autouse=True)
def tmp_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RAE_DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("RAE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RAE_MODE", "demo")
    monkeypatch.setenv("RAE_LLM_PROVIDER", "none")
    monkeypatch.setenv("RAE_HTTP_BACKOFF_S", "0")
    reset_settings_cache()
    reset_engines()
    init_db()
    yield tmp_path
    reset_engines()
    reset_settings_cache()


@pytest.fixture
def db():
    with session_scope() as s:
        yield s


@pytest.fixture
def demo_domain(db):
    from rae.demo.data import seed_demo
    from rae.extract.service import run_extraction

    d, _ = seed_demo(db, n_per_year=40)
    run_extraction(db, d.id, "rule")
    return d
