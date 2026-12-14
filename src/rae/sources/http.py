"""HTTP client with retries, exponential backoff, polite rate limiting and an on-disk response cache."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from rae.config import get_settings

log = logging.getLogger(__name__)


class HttpError(RuntimeError):
    def __init__(self, msg: str, delay: float | None = None) -> None:
        super().__init__(msg)
        self.delay = delay


class CachedHttp:
    def __init__(
        self,
        min_interval_s: float = 0.0,
        cache_dir: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        headers: dict[str, str] | None = None,
        use_cache: bool = True,
    ) -> None:
        s = get_settings()
        self.min_interval_s = min_interval_s
        self.cache_dir = (cache_dir or s.cache_dir) / "http"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.max_retries = s.http_max_retries
        self.backoff = s.http_backoff_s
        h = {"User-Agent": s.user_agent}
        h.update(headers or {})
        self.client = httpx.Client(timeout=s.http_timeout_s, transport=transport, headers=h, follow_redirects=True)
        self._lock = threading.Lock()
        self._last = 0.0
        self.stats = {"requests": 0, "cache_hits": 0, "retries": 0}

    def _key(self, url: str, params: dict[str, Any] | None) -> Path:
        raw = url + "?" + json.dumps(params or {}, sort_keys=True, default=str)
        return self.cache_dir / (hashlib.sha256(raw.encode()).hexdigest() + ".bin")

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def get(self, url: str, params: dict[str, Any] | None = None, cache: bool | None = None) -> bytes:
        use_cache = self.use_cache if cache is None else cache
        path = self._key(url, params)
        if use_cache and path.exists():
            self.stats["cache_hits"] += 1
            return path.read_bytes()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                self.stats["requests"] += 1
                r = self.client.get(url, params=params)
                if r.status_code == 429 or r.status_code >= 500:
                    retry_after = r.headers.get("retry-after")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff * 2**attempt
                    raise HttpError(f"HTTP {r.status_code} from {url}", delay=delay)
                if r.status_code >= 400:
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code} for {url}", request=r.request, response=r)
                body = r.content
                if use_cache:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(body)
                    tmp.replace(path)
                return body
            except httpx.HTTPStatusError:
                raise
            except (HttpError, httpx.TransportError) as e:
                last_exc = e
                if attempt >= self.max_retries:
                    break
                self.stats["retries"] += 1
                delay = getattr(e, "delay", None) or self.backoff * 2**attempt
                log.warning("GET %s failed (%s); retry %d in %.1fs", url, e, attempt + 1, delay)
                time.sleep(delay)
        raise HttpError(f"GET {url} failed after {self.max_retries + 1} attempts: {last_exc}")

    def get_json(self, url: str, params: dict[str, Any] | None = None, cache: bool | None = None) -> Any:
        return json.loads(self.get(url, params, cache))
