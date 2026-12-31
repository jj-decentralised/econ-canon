"""Atomic disk cache, thread/process-safe fetch registry, and polite HTTP helpers.

All 8 provider adapters share this module so writes to `data/raw/macro/` are crash-safe,
concurrent reads during Wave 2 (`M3.2`..`M3.4`) are 100% lock-free and read-only, and
`ECON_CANON_OFFLINE=1` strictly forbids network traffic and disk mutations.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from replications.config import get_raw_macro_dir
from replications.schemas import DataSourceMeta

USER_AGENT = "EconCanonReplications/1.0"

_REGISTRY_THREAD_LOCK = threading.RLock()


class CacheMissError(RuntimeError):
    """Raised when `ECON_CANON_OFFLINE=1` / `offline_only=True` hits an uncached asset."""


class ProviderFetchError(RuntimeError):
    """Raised when an upstream data provider request fails or returns an error payload."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def is_offline_mode(offline_only: bool | None = None) -> bool:
    """Return True if offline-only cache enforcement is active."""
    if offline_only is not None:
        return bool(offline_only)
    env_val = os.environ.get("ECON_CANON_OFFLINE", "").strip().lower()
    return env_val in {"1", "true", "yes", "on"}


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write `data` atomically via same-directory temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass


def atomic_write_text(
    target_path: Path,
    text: str,
    encoding: str = "utf-8",
) -> None:
    """Write UTF-8 text atomically to `target_path`."""
    atomic_write_bytes(target_path, text.encode(encoding))


class RateLimiter:
    """Thread-safe monotonic minimum-interval rate limiter."""

    def __init__(self, min_interval_seconds: float) -> None:
        self._min_interval = max(0.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._last_ts: float = 0.0

    def wait(self) -> None:
        if self._min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_ts
            if self._last_ts > 0.0 and elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_ts = time.monotonic()


# Per-provider polite rate limiters & concurrency caps
FRED_LIMITER = RateLimiter(0.55)  # <= 1.82 req/s (strictly <= 2 req/s)
IMF_LIMITER = RateLimiter(0.35)
BIS_LIMITER = RateLimiter(0.35)
OWID_LIMITER = RateLimiter(0.25)
ACADEMIC_LIMITER = RateLimiter(0.25)
WORLDBANK_SEMAPHORE = threading.Semaphore(4)


class RegistryStore:
    """Thread-safe & process-safe store for `data/raw/macro/fetch_registry.json`.

    - Read paths (`load_all`, `get`, `read_cached`) are 100% read-only and lock-free,
      so parallel Wave 2 workers (`M3.2`/`M3.3`/`M3.4`) never touch lock files or mutate disk.
    - Write path (`put`) acquires both a process-local `threading.RLock` and a POSIX
      `fcntl.flock(LOCK_EX)` on `.fetch_registry.lock`, then replaces the JSON atomically.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._explicit_cache_dir = cache_dir

    @property
    def cache_dir(self) -> Path:
        if self._explicit_cache_dir is not None:
            return self._explicit_cache_dir
        return get_raw_macro_dir()

    @property
    def registry_path(self) -> Path:
        return self.cache_dir / "fetch_registry.json"

    @property
    def lock_path(self) -> Path:
        return self.cache_dir / ".fetch_registry.lock"

    def resolve_raw_path(self, raw_relpath: str) -> Path:
        return self.cache_dir / raw_relpath

    def load_all(self) -> dict[str, dict[str, Any]]:
        """Read the full registry dict without creating or locking any files."""
        path = self.registry_path
        if not path.is_file():
            return {}
        raw_text = path.read_text(encoding="utf-8")
        if not raw_text.strip():
            return {}
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object in {path}, got {type(parsed).__name__}")
        return parsed

    def get(self, key: str) -> DataSourceMeta | None:
        """Pure read-only lookup of a single validated `DataSourceMeta` entry."""
        entry = self.load_all().get(key)
        if entry is None:
            return None
        return DataSourceMeta.model_validate(entry)

    def read_cached(self, key: str) -> tuple[bytes, DataSourceMeta] | None:
        """Pure read-only cache check validating disk existence, size, and SHA-256."""
        meta = self.get(key)
        if meta is None:
            return None
        raw_file = self.resolve_raw_path(meta.raw_path)
        if not raw_file.is_file():
            return None
        data = raw_file.read_bytes()
        if len(data) != meta.byte_size or sha256_bytes(data) != meta.sha256:
            return None
        return data, meta

    def put(self, key: str, meta: DataSourceMeta) -> DataSourceMeta:
        """Atomically persist `meta` under `key` with thread + POSIX file locking."""
        validated = DataSourceMeta.model_validate(meta)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with _REGISTRY_THREAD_LOCK:
            with open(self.lock_path, "a+", encoding="utf-8") as lock_handle:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                try:
                    existing = self.load_all()
                    existing[key] = validated.model_dump(mode="json")
                    serialized = json.dumps(
                        existing,
                        sort_keys=True,
                        indent=2,
                        allow_nan=False,
                        ensure_ascii=False,
                    )
                    atomic_write_text(self.registry_path, serialized + "\n")
                finally:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        return validated


def _retry_sleep(attempt: int, retry_after: str | None = None) -> None:
    if retry_after:
        try:
            delay = max(0.25, min(60.0, float(retry_after.strip())))
            time.sleep(delay)
            return
        except ValueError:
            pass
    delay = (0.8 * (2**attempt)) + random.uniform(0.05, 0.35)
    time.sleep(min(30.0, delay))


def fetch_bytes_httpx(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    limiter: RateLimiter | None = None,
    semaphore: threading.Semaphore | None = None,
    max_retries: int = 4,
    follow_redirects: bool = True,
    retry_on_statuses: tuple[int, ...] = (429, 500, 502, 503, 504),
) -> tuple[bytes, str]:
    """Fetch raw bytes via `httpx` with polite throttling, redirects, and exponential backoff."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    last_error: Exception | None = None
    last_status: int | None = None

    for attempt in range(max_retries + 1):
        if limiter is not None:
            limiter.wait()

        if semaphore is not None:
            semaphore.acquire()
        try:
            with httpx.Client(
                follow_redirects=follow_redirects,
                timeout=timeout,
                http2=False,
            ) as client:
                resp = client.get(url, headers=req_headers)
            last_status = resp.status_code
            if resp.status_code == 200:
                return resp.content, str(resp.url)

            if resp.status_code in retry_on_statuses and attempt < max_retries:
                _retry_sleep(attempt, resp.headers.get("Retry-After"))
                continue

            raise ProviderFetchError(
                f"HTTP {resp.status_code} fetching {url}",
                status_code=resp.status_code,
            )
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            last_error = exc
            if attempt < max_retries:
                _retry_sleep(attempt)
                continue
            raise ProviderFetchError(
                f"Network error fetching {url}: {exc}",
                status_code=last_status,
            ) from exc
        finally:
            if semaphore is not None:
                semaphore.release()

    raise ProviderFetchError(
        f"Failed fetching {url} after {max_retries + 1} attempts: {last_error}",
        status_code=last_status,
    )


def fetch_bytes_urllib(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    limiter: RateLimiter | None = None,
    semaphore: threading.Semaphore | None = None,
    max_retries: int = 4,
    retry_on_statuses: tuple[int, ...] = (429, 500, 502, 503, 504),
) -> tuple[bytes, str]:
    """Fetch raw bytes via stdlib `urllib.request` (Akamai-safe fallback for IMF DataMapper)."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    last_error: Exception | None = None
    last_status: int | None = None

    for attempt in range(max_retries + 1):
        if limiter is not None:
            limiter.wait()

        if semaphore is not None:
            semaphore.acquire()
        try:
            req = urllib.request.Request(url, headers=req_headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                last_status = int(status)
                data = resp.read()
                final_url = resp.geturl()
                if last_status == 200:
                    return data, str(final_url)
                raise ProviderFetchError(
                    f"HTTP {last_status} fetching {url}",
                    status_code=last_status,
                )
        except urllib.error.HTTPError as exc:
            last_error = exc
            last_status = int(exc.code)
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code in retry_on_statuses and attempt < max_retries:
                _retry_sleep(attempt, retry_after)
                continue
            raise ProviderFetchError(
                f"HTTP {exc.code} fetching {url}: {exc.reason}",
                status_code=int(exc.code),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < max_retries:
                _retry_sleep(attempt)
                continue
            raise ProviderFetchError(
                f"Network error fetching {url}: {exc}",
                status_code=last_status,
            ) from exc
        finally:
            if semaphore is not None:
                semaphore.release()

    raise ProviderFetchError(
        f"Failed fetching {url} after {max_retries + 1} attempts: {last_error}",
        status_code=last_status,
    )


__all__ = [
    "ACADEMIC_LIMITER",
    "BIS_LIMITER",
    "CacheMissError",
    "FRED_LIMITER",
    "IMF_LIMITER",
    "OWID_LIMITER",
    "ProviderFetchError",
    "RateLimiter",
    "RegistryStore",
    "USER_AGENT",
    "WORLDBANK_SEMAPHORE",
    "atomic_write_bytes",
    "atomic_write_text",
    "fetch_bytes_httpx",
    "fetch_bytes_urllib",
    "is_offline_mode",
    "sha256_bytes",
    "utc_now_iso",
]
