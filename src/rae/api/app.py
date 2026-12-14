"""FastAPI application. OpenAPI docs at /docs (Swagger) and /redoc."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from rae import __version__
from rae.api.routers import analysis, corpus, evaluation, system
from rae.db.session import init_db
from rae.jobs.runner import mark_interrupted

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    mark_interrupted()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Research Alpha Engine",
        version=__version__,
        description="Data-driven research-topic selection: ingest -> extract (with evidence) -> paradigms -> "
                    "knowledge graph -> gaps -> combinatorial topics -> scoring -> backtests.",
        lifespan=lifespan,
    )
    for r in (system.router, corpus.router, analysis.router, evaluation.router):
        app.include_router(r, prefix="/api")

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
