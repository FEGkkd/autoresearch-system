FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    RAE_DATA_DIR=/data RAE_CACHE_DIR=/data/cache RAE_DATABASE_URL=sqlite:////data/rae.db

WORKDIR /app
COPY pyproject.toml README.md alembic.ini ./
COPY src ./src
RUN pip install ".[all]" && useradd -m -u 1000 rae && mkdir -p /data && chown rae /data
USER rae
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["sh", "-c", "rae init-db && uvicorn rae.api.app:app --host 0.0.0.0 --port 8000"]
