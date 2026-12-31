"""Persistent SQLite WAL HTTP cache, token-bucket rate limiter, and polite httpx client."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from config import (
    CROSSREF_BIB_RATE,
    CROSSREF_JOURNAL_RATE,
    HTTP_CACHE_PATH,
    HTTP_TIMEOUT_SECONDS,
    OPENALEX_RATE,
    REPEC_RATE,
    USER_AGENT,
)
from models import ProviderStats

logger = logging.getLogger(__name__)

CACHEABLE_STATUS_CODES: frozenset[int] = frozenset({200, 404, 410})
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def canonicalize_url(url: str) -> str:
    """Normalize scheme/host to lowercase and sort query parameters deterministically.

    Preserves the URL path verbatim (critical for URL-quoted DOI paths like %28/%29).
    """
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    if parts.query:
        query_pairs = parse_qsl(parts.query, keep_blank_values=True)
        query_pairs.sort(key=lambda kv: (kv[0], kv[1]))
        query = urlencode(query_pairs, doseq=True)
    else:
        query = ""
    return urlunsplit((scheme, netloc, parts.path, query, ""))


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CachedHttpResponse:
    url: str
    status_code: int
    headers: dict[str, str]
    body: bytes
    from_cache: bool
    fetched_at: str

    def json(self) -> object:
        return json.loads(self.body.decode("utf-8"))

    def text(self, encoding: str = "utf-8") -> str:
        return self.body.decode(encoding, errors="replace")


class SQLiteHttpCache:
    """Thread-safe persistent SQLite WAL HTTP cache storing raw upstream responses."""

    def __init__(self, db_path: Path = HTTP_CACHE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA busy_timeout = 30000;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS http_cache (
                    method        TEXT NOT NULL,
                    url           TEXT NOT NULL,
                    status_code   INTEGER NOT NULL,
                    headers_json  TEXT NOT NULL,
                    body          BLOB NOT NULL,
                    body_sha256   TEXT NOT NULL,
                    fetched_at    TEXT NOT NULL,
                    source_tag    TEXT NOT NULL,
                    elapsed_ms    INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (method, url)
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_http_cache_source_tag ON http_cache(source_tag);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_http_cache_status ON http_cache(status_code);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_http_cache_fetched_at ON http_cache(fetched_at);"
            )
            self._conn.commit()

    def get(self, method: str, url: str) -> CachedHttpResponse | None:
        key_url = canonicalize_url(url)
        key_method = method.upper()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT status_code, headers_json, body, fetched_at
                FROM http_cache
                WHERE method = ? AND url = ?
                """,
                (key_method, key_url),
            ).fetchone()
        if row is None:
            return None
        status_code, headers_json, body, fetched_at = row
        return CachedHttpResponse(
            url=key_url,
            status_code=int(status_code),
            headers=json.loads(headers_json),
            body=bytes(body),
            from_cache=True,
            fetched_at=str(fetched_at),
        )

    def put(
        self,
        method: str,
        url: str,
        status_code: int,
        headers: dict[str, str],
        body: bytes,
        source_tag: str,
        elapsed_ms: int,
    ) -> str:
        """Persist only deterministic status codes (200, 404, 410)."""
        fetched_at = _utc_now_iso()
        if status_code not in CACHEABLE_STATUS_CODES:
            return fetched_at
        key_url = canonicalize_url(url)
        key_method = method.upper()
        body_sha256 = hashlib.sha256(body).hexdigest()
        headers_json = json.dumps(
            {k.lower(): v for k, v in headers.items()}, sort_keys=True
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO http_cache (
                    method, url, status_code, headers_json, body,
                    body_sha256, fetched_at, source_tag, elapsed_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_method,
                    key_url,
                    int(status_code),
                    headers_json,
                    sqlite3.Binary(body),
                    body_sha256,
                    fetched_at,
                    source_tag,
                    int(elapsed_ms),
                ),
            )
            self._conn.commit()
        return fetched_at

    def count_by_source(self) -> dict[str, dict[int, int]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_tag, status_code, COUNT(*) FROM http_cache GROUP BY 1, 2"
            ).fetchall()
        out: dict[str, dict[int, int]] = {}
        for source_tag, status_code, count in rows:
            out.setdefault(str(source_tag), {})[int(status_code)] = int(count)
        return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class TokenBucket:
    """Thread-safe token-bucket rate limiter with optional temporary 429 cooldown."""

    def __init__(
        self,
        rate_per_sec: float,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base_rate = max(0.1, rate_per_sec)
        self._sleep_fn = sleep_fn
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._next_allowed = 0.0
        self._cooldown_until = 0.0

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._time_fn()
                effective_rate = (
                    self._base_rate * 0.5 if now < self._cooldown_until else self._base_rate
                )
                interval = 1.0 / effective_rate
                if now >= self._next_allowed:
                    self._next_allowed = now + interval
                    return
                wait_s = self._next_allowed - now
            self._sleep_fn(wait_s)

    def notify_rate_limited(self, cooldown_seconds: float = 15.0) -> None:
        with self._lock:
            self._cooldown_until = max(
                self._cooldown_until, self._time_fn() + cooldown_seconds
            )


class PoliteHttpClient:
    """Cached, rate-limited, retrying HTTP client for Crossref, IDEAS/RePEc, and OpenAlex."""

    def __init__(
        self,
        cache: SQLiteHttpCache,
        httpx_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_retries: int = 6,
        disable_rate_limit: bool = False,
    ) -> None:
        self.cache = cache
        self._owns_client = httpx_client is None
        self._client = httpx_client or httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept": "application/json, text/html;q=0.9"},
            timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            follow_redirects=True,
        )
        self._sleep_fn = sleep_fn
        self._max_retries = max_retries
        self._disable_rate_limit = disable_rate_limit

        self._buckets: dict[str, TokenBucket] = {
            "crossref_journal": TokenBucket(CROSSREF_JOURNAL_RATE, sleep_fn=sleep_fn),
            "crossref_nber": TokenBucket(CROSSREF_JOURNAL_RATE, sleep_fn=sleep_fn),
            "crossref_work": TokenBucket(CROSSREF_BIB_RATE, sleep_fn=sleep_fn),
            "crossref_bib": TokenBucket(CROSSREF_BIB_RATE, sleep_fn=sleep_fn),
            "openalex_work": TokenBucket(OPENALEX_RATE, sleep_fn=sleep_fn),
            "repec_items": TokenBucket(REPEC_RATE, sleep_fn=sleep_fn),
            "repec_journals": TokenBucket(REPEC_RATE, sleep_fn=sleep_fn),
        }

        self._stats_lock = threading.Lock()
        self._stats: dict[str, ProviderStats] = {
            "crossref": ProviderStats(),
            "repec": ProviderStats(),
            "openalex": ProviderStats(credits_used=0),
        }

    @staticmethod
    def _provider_from_source_tag(source_tag: str) -> str:
        if source_tag.startswith("crossref"):
            return "crossref"
        if source_tag.startswith("repec"):
            return "repec"
        return "openalex"

    def _record_stat(self, provider: str, field: str, delta: int = 1) -> None:
        with self._stats_lock:
            stats = self._stats.setdefault(provider, ProviderStats())
            current = getattr(stats, field)
            setattr(stats, field, (current or 0) + delta)

    def _record_max_stat(self, provider: str, field: str, value: int) -> None:
        with self._stats_lock:
            stats = self._stats.setdefault(provider, ProviderStats())
            current = getattr(stats, field)
            setattr(stats, field, max(current or 0, value))

    def get_provider_stats(self) -> dict[str, ProviderStats]:
        with self._stats_lock:
            return {k: v.model_copy(deep=True) for k, v in self._stats.items()}

    def _compute_backoff(
        self, provider: str, attempt: int, retry_after_header: str | None
    ) -> float:
        if provider == "openalex" and retry_after_header:
            try:
                ra = float(retry_after_header)
                if 0.0 < ra <= 30.0:
                    return ra + random.uniform(0.0, 0.5)
            except ValueError:
                pass
        base = 2.0 if provider == "crossref" else 1.5
        return min(60.0, base * (2 ** attempt) + random.uniform(0.0, 0.8))

    def get(
        self,
        url: str,
        *,
        source_tag: str,
        headers: dict[str, str] | None = None,
    ) -> CachedHttpResponse:
        """GET URL using SQLite cache first; on miss, rate-limit and retry 429/5xx/timeouts."""
        canonical = canonicalize_url(url)
        provider = self._provider_from_source_tag(source_tag)

        cached = self.cache.get("GET", canonical)
        if cached is not None:
            self._record_stat(provider, "cache_hits")
            if cached.status_code == 404:
                self._record_stat(provider, "http_404")
            return cached

        self._record_stat(provider, "cache_misses")
        bucket = self._buckets.get(source_tag)
        req_headers = {"User-Agent": USER_AGENT}
        if headers:
            req_headers.update(headers)

        last_exc: Exception | None = None
        last_status: int | None = None

        for attempt in range(self._max_retries):
            if bucket is not None and not self._disable_rate_limit:
                bucket.acquire()

            t0 = time.monotonic()
            try:
                resp = self._client.get(canonical, headers=req_headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    delay = self._compute_backoff(provider, attempt, None)
                    logger.warning(
                        "Transient HTTP error (%s) on %s (attempt %d/%d); sleeping %.2fs",
                        exc,
                        canonical,
                        attempt + 1,
                        self._max_retries,
                        delay,
                    )
                    self._sleep_fn(delay)
                    continue
                self._record_stat(provider, "errors")
                raise

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            self._record_stat(provider, "requests_live")
            status = resp.status_code
            last_status = status
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}

            if provider == "openalex":
                credits_raw = resp_headers.get("x-ratelimit-credits-used")
                if credits_raw is not None:
                    try:
                        self._record_max_stat(provider, "credits_used", int(float(credits_raw)))
                    except ValueError:
                        pass

            if status in RETRYABLE_STATUS_CODES:
                if status == 429:
                    self._record_stat(provider, "http_429_retries")
                    if bucket is not None:
                        bucket.notify_rate_limited(15.0)
                if attempt + 1 < self._max_retries:
                    delay = self._compute_backoff(
                        provider, attempt, resp_headers.get("retry-after")
                    )
                    logger.warning(
                        "HTTP %d from %s (%s) attempt %d/%d; sleeping %.2fs",
                        status,
                        provider,
                        source_tag,
                        attempt + 1,
                        self._max_retries,
                        delay,
                    )
                    self._sleep_fn(delay)
                    continue
                self._record_stat(provider, "errors")
                return CachedHttpResponse(
                    url=canonical,
                    status_code=status,
                    headers=resp_headers,
                    body=resp.content,
                    from_cache=False,
                    fetched_at=_utc_now_iso(),
                )

            if status == 404:
                self._record_stat(provider, "http_404")
            elif status >= 400 and status not in CACHEABLE_STATUS_CODES:
                self._record_stat(provider, "errors")

            fetched_at = self.cache.put(
                method="GET",
                url=canonical,
                status_code=status,
                headers=resp_headers,
                body=resp.content,
                source_tag=source_tag,
                elapsed_ms=elapsed_ms,
            )
            return CachedHttpResponse(
                url=canonical,
                status_code=status,
                headers=resp_headers,
                body=resp.content,
                from_cache=False,
                fetched_at=fetched_at,
            )

        self._record_stat(provider, "errors")
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to fetch {canonical} after {self._max_retries} attempts (status={last_status})")

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
