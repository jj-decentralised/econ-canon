"""FRED direct keyless CSV adapter (`https://fred.stlouisfed.org/graph/fredgraph.csv`)."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from replications.providers.cache import (
    FRED_LIMITER,
    USER_AGENT,
    CacheMissError,
    ProviderFetchError,
    RegistryStore,
    atomic_write_bytes,
    fetch_bytes_httpx,
    is_offline_mode,
    sha256_bytes,
    utc_now_iso,
)
from replications.schemas import DataSourceMeta

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def _parse_fred_csv(raw_bytes: bytes, series_id: str) -> pd.Series:
    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        na_values=["", "."],
        keep_default_na=True,
    )
    if df.shape[1] < 2:
        raise ProviderFetchError(
            f"Unexpected FRED CSV layout for {series_id}: columns={list(df.columns)}"
        )

    date_col = str(df.columns[0])
    val_col = series_id if series_id in df.columns else str(df.columns[1])

    dates = pd.to_datetime(df[date_col], errors="coerce")
    values = pd.to_numeric(df[val_col], errors="coerce").astype(float)

    valid_dates = dates.notna()
    series = pd.Series(
        values.loc[valid_dates].to_numpy(dtype=float),
        index=pd.DatetimeIndex(dates.loc[valid_dates], name="date"),
        name=series_id,
        dtype=float,
    )
    series = series.sort_index()
    if series.dropna().empty:
        raise ProviderFetchError(f"FRED series {series_id!r} returned zero valid numeric values")
    return series


def get_series(
    series_id: str,
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.Series, DataSourceMeta]:
    """Fetch (or load from cache) a FRED time series as a DatetimeIndex float Series.

    Sends `Accept: text/csv, */*` (required to avoid Akamai tarpit timeouts), throttles
    live requests to <= 2 req/s, and preserves missing observations (`.` / `""`) as `NaN`.
    """
    sid = series_id.strip()
    if not sid:
        raise ValueError("series_id must be non-empty")

    store = RegistryStore(cache_dir=cache_dir)
    key = f"FRED:{sid}"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_fred_csv(raw_bytes, sid), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    url = FRED_CSV_URL.format(series_id=sid)
    raw_bytes, _ = fetch_bytes_httpx(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/csv, */*"},
        timeout=30.0,
        limiter=FRED_LIMITER,
        max_retries=4,
        follow_redirects=True,
    )
    series = _parse_fred_csv(raw_bytes, sid)
    valid = series.dropna()

    raw_relpath = f"fred/{sid}.csv"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="FRED",
        series_id=sid,
        url=url,
        fetched_at=utc_now_iso(),
        sha256=sha256_bytes(raw_bytes),
        raw_path=raw_relpath,
        byte_size=len(raw_bytes),
        start_date=valid.index.min().strftime("%Y-%m-%d"),
        end_date=valid.index.max().strftime("%Y-%m-%d"),
        observation_count=int(len(valid)),
    )
    store.put(key, meta)
    return series, meta


__all__ = ["FRED_CSV_URL", "get_series"]
