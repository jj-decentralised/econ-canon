"""Self-contained SQLite WAL HTTP cache, dataset snapshot registry, and polite httpx client."""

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
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from models import AuditProviderStats

logger = logging.getLogger(__name__)

MAILTO_EMAIL = "research@decentralised.co"
USER_AGENT = f"EconCanonAudit/1.0 (https://decentralised.co; mailto:{MAILTO_EMAIL})"

CACHEABLE_STATUS_CODES: frozenset[int] = frozenset({200, 404, 410})
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

DEFAULT_PROVIDER_RATES: dict[str, float] = {
    "crossref_work": 5.5,
    "crossref_search": 1.05,
    "openalex": 6.0,
    "repec_ejw": 2.5,
    "i4r": 2.0,
}


class OfflineCacheMissError(RuntimeError):
    """Raised when --offline is active and a requested URL is absent from the SQLite cache."""


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted strictly as YYYY-MM-DDTHH:MM:SSZ."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonicalize_url(url: str) -> str:
    """Normalize scheme/host to lowercase and sort query parameters deterministically.

    Preserves parts.path verbatim so percent-encoded DOI segments (%2F, %28, %29, %3C, %3E,
    %3A, %3B) are never unquoted or altered.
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


@dataclass(frozen=True)
class CachedHttpResponse:
    url: str
    status_code: int
    headers: dict[str, str]
    body: bytes
    from_cache: bool
    fetched_at: str

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))

    def text(self, encoding: str = "utf-8") -> str:
        return self.body.decode(encoding, errors="replace")


@dataclass(frozen=True)
class DatasetSnapshot:
    dataset_name: str
    url: str
    local_path: str
    http_status: int
    etag: str | None
    byte_size: int
    body_sha256: str
    row_count: int
    fetched_at: str


class AuditCache:
    """Thread-safe persistent SQLite WAL cache for HTTP responses and bulk dataset snapshots."""

    def __init__(self, db_path: Path) -> None:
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
                    method          TEXT NOT NULL,
                    url             TEXT NOT NULL,
                    http_status     INTEGER NOT NULL,
                    headers_json    TEXT NOT NULL,
                    body            BLOB NOT NULL,
                    body_sha256     TEXT NOT NULL,
                    fetched_at      TEXT NOT NULL,
                    source_provider TEXT NOT NULL,
                    elapsed_ms      INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (method, url)
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_cache_provider ON http_cache(source_provider);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_cache_status ON http_cache(http_status);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_cache_fetched ON http_cache(fetched_at);"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_snapshots (
                    dataset_name    TEXT PRIMARY KEY,
                    url             TEXT NOT NULL,
                    local_path      TEXT NOT NULL,
                    http_status     INTEGER NOT NULL,
                    etag            TEXT,
                    byte_size       INTEGER NOT NULL,
                    body_sha256     TEXT NOT NULL,
                    row_count       INTEGER NOT NULL,
                    fetched_at      TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def get(self, method: str, url: str) -> CachedHttpResponse | None:
        key_url = canonicalize_url(url)
        key_method = method.upper()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT http_status, headers_json, body, fetched_at
                FROM http_cache
                WHERE method = ? AND url = ?
                """,
                (key_method, key_url),
            ).fetchone()
        if row is None:
            return None
        http_status, headers_json, body, fetched_at = row
        return CachedHttpResponse(
            url=key_url,
            status_code=int(http_status),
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
        source_provider: str,
        elapsed_ms: int,
    ) -> str:
        """Persist only deterministic status codes ({200, 404, 410})."""
        fetched_at = utc_now_iso()
        if status_code not in CACHEABLE_STATUS_CODES:
            return fetched_at
        key_url = canonicalize_url(url)
        key_method = method.upper()
        body_sha256 = hashlib.sha256(body).hexdigest()
        headers_json = json.dumps({k.lower(): v for k, v in headers.items()}, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO http_cache (
                    method, url, http_status, headers_json, body,
                    body_sha256, fetched_at, source_provider, elapsed_ms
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
                    source_provider,
                    int(elapsed_ms),
                ),
            )
            self._conn.commit()
        return fetched_at

    def get_dataset_snapshot(self, dataset_name: str) -> DatasetSnapshot | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT dataset_name, url, local_path, http_status, etag,
                       byte_size, body_sha256, row_count, fetched_at
                FROM dataset_snapshots
                WHERE dataset_name = ?
                """,
                (dataset_name,),
            ).fetchone()
        if row is None:
            return None
        return DatasetSnapshot(
            dataset_name=str(row[0]),
            url=str(row[1]),
            local_path=str(row[2]),
            http_status=int(row[3]),
            etag=str(row[4]) if row[4] is not None else None,
            byte_size=int(row[5]),
            body_sha256=str(row[6]),
            row_count=int(row[7]),
            fetched_at=str(row[8]),
        )

    def put_dataset_snapshot(self, snapshot: DatasetSnapshot) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO dataset_snapshots (
                    dataset_name, url, local_path, http_status, etag,
                    byte_size, body_sha256, row_count, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.dataset_name,
                    snapshot.url,
                    snapshot.local_path,
                    int(snapshot.http_status),
                    snapshot.etag,
                    int(snapshot.byte_size),
                    snapshot.body_sha256,
                    int(snapshot.row_count),
                    snapshot.fetched_at,
                ),
            )
            self._conn.commit()

    def get_latest_timestamp(self) -> str | None:
        """Return the latest ISO-8601 UTC timestamp across http_cache and dataset_snapshots."""
        with self._lock:
            row1 = self._conn.execute("SELECT MAX(fetched_at) FROM http_cache").fetchone()
            row2 = self._conn.execute("SELECT MAX(fetched_at) FROM dataset_snapshots").fetchone()
        candidates = [
            str(r[0]) for r in (row1, row2) if r is not None and r[0] is not None and str(r[0])
        ]
        return max(candidates) if candidates else None

    def count_by_provider(self) -> dict[str, dict[int, int]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_provider, http_status, COUNT(*) FROM http_cache GROUP BY 1, 2"
            ).fetchall()
        out: dict[str, dict[int, int]] = {}
        for provider, status_code, count in rows:
            out.setdefault(str(provider), {})[int(status_code)] = int(count)
        return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class TokenBucket:
    """Thread-safe polite rate limiter with temporary half-rate cooldown on HTTP 429."""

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
            self._cooldown_until = max(self._cooldown_until, self._time_fn() + cooldown_seconds)


class PoliteHttpClient:
    """SQLite-cached, per-provider rate-limited, retrying HTTP client with offline replay."""

    def __init__(
        self,
        cache: AuditCache,
        httpx_client: httpx.Client | None = None,
        offline: bool = False,
        disable_rate_limit: bool = False,
        max_retries: int = 8,
        sleep_fn: Callable[[float], None] = time.sleep,
        provider_rates: dict[str, float] | None = None,
    ) -> None:
        self.cache = cache
        self.offline = offline
        self.disable_rate_limit = disable_rate_limit
        self.max_retries = max_retries
        self._sleep_fn = sleep_fn
        self._owns_client = httpx_client is None
        self._client = httpx_client or httpx.Client(
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            },
            timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=15.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            follow_redirects=True,
        )
        rates = dict(DEFAULT_PROVIDER_RATES)
        if provider_rates:
            rates.update(provider_rates)
        self._buckets: dict[str, TokenBucket] = {
            name: TokenBucket(rate, sleep_fn=sleep_fn) for name, rate in rates.items()
        }
        self._stats_lock = threading.Lock()
        self._stats: dict[str, AuditProviderStats] = {}

    def _get_bucket(self, provider: str) -> TokenBucket:
        with self._stats_lock:
            bucket = self._buckets.get(provider)
            if bucket is None:
                bucket = TokenBucket(2.0, sleep_fn=self._sleep_fn)
                self._buckets[provider] = bucket
            return bucket

    def _record_stat(self, provider: str, **increments: int) -> None:
        with self._stats_lock:
            stats = self._stats.get(provider)
            if stats is None:
                stats = AuditProviderStats()
                self._stats[provider] = stats
            for field_name, delta in increments.items():
                setattr(stats, field_name, getattr(stats, field_name) + delta)

    def get_provider_stats(self) -> dict[str, AuditProviderStats]:
        with self._stats_lock:
            return {
                k: v.model_copy(deep=True)
                for k, v in sorted(self._stats.items(), key=lambda kv: kv[0])
            }

    def get(
        self,
        url: str,
        provider: str,
        headers: dict[str, str] | None = None,
    ) -> CachedHttpResponse:
        """Fetch URL from SQLite cache or upstream with polite pacing & retry/backoff."""
        key_url = canonicalize_url(url)
        cached = self.cache.get("GET", key_url)
        if cached is not None:
            self._record_stat(
                provider,
                cache_hits=1,
                http_404=1 if cached.status_code == 404 else 0,
            )
            return cached

        self._record_stat(provider, cache_misses=1)
        if self.offline:
            raise OfflineCacheMissError(f"Offline cache miss for provider={provider} url={key_url}")

        bucket = self._get_bucket(provider)
        last_exc: Exception | None = None
        last_status: int | None = None
        last_body: bytes = b""
        last_headers: dict[str, str] = {}

        for attempt in range(self.max_retries + 1):
            if not self.disable_rate_limit:
                bucket.acquire()
            t0 = time.monotonic()
            try:
                resp = self._client.get(key_url, headers=headers)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self._record_stat(provider, requests_live=1)
                status = resp.status_code
                resp_headers = dict(resp.headers.items())
                body = resp.content
                last_status = status
                last_body = body
                last_headers = resp_headers

                if status in CACHEABLE_STATUS_CODES:
                    fetched_at = self.cache.put(
                        method="GET",
                        url=key_url,
                        status_code=status,
                        headers=resp_headers,
                        body=body,
                        source_provider=provider,
                        elapsed_ms=elapsed_ms,
                    )
                    if status == 404:
                        self._record_stat(provider, http_404=1)
                    return CachedHttpResponse(
                        url=key_url,
                        status_code=status,
                        headers={k.lower(): v for k, v in resp_headers.items()},
                        body=body,
                        from_cache=False,
                        fetched_at=fetched_at,
                    )

                if status in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    if status == 429:
                        self._record_stat(provider, http_429_retries=1)
                        bucket.notify_rate_limited(15.0)
                    wait_s = self._compute_backoff(attempt, resp_headers.get("retry-after"))
                    logger.warning(
                        "Retryable HTTP %d for %s (%s) attempt %d/%d; sleeping %.2fs",
                        status,
                        provider,
                        key_url[:100],
                        attempt + 1,
                        self.max_retries,
                        wait_s,
                    )
                    self._sleep_fn(wait_s)
                    continue

                self._record_stat(provider, errors=1)
                return CachedHttpResponse(
                    url=key_url,
                    status_code=status,
                    headers={k.lower(): v for k, v in resp_headers.items()},
                    body=body,
                    from_cache=False,
                    fetched_at=utc_now_iso(),
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                self._record_stat(provider, requests_live=1)
                if attempt < self.max_retries:
                    wait_s = self._compute_backoff(attempt, None)
                    logger.warning(
                        "Network error (%s) for %s (%s) attempt %d/%d; sleeping %.2fs",
                        type(exc).__name__,
                        provider,
                        key_url[:100],
                        attempt + 1,
                        self.max_retries,
                        wait_s,
                    )
                    self._sleep_fn(wait_s)
                    continue
                self._record_stat(provider, errors=1)
                raise

        self._record_stat(provider, errors=1)
        if last_exc is not None:
            raise last_exc
        return CachedHttpResponse(
            url=key_url,
            status_code=last_status or 500,
            headers={k.lower(): v for k, v in last_headers.items()},
            body=last_body,
            from_cache=False,
            fetched_at=utc_now_iso(),
        )

    @staticmethod
    def _compute_backoff(attempt: int, retry_after_raw: str | None) -> float:
        if retry_after_raw:
            try:
                ra = float(retry_after_raw.strip())
                if 0.0 < ra <= 60.0:
                    return ra + random.uniform(0.1, 0.5)
            except ValueError:
                pass
        return min(60.0, 2.0 * (2**attempt) + random.uniform(0.0, 0.8))

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
