"""IMF DataMapper REST API v1 adapter (`https://www.imf.org/external/datamapper/api/v1/`).

Implements Akamai-safe headers (`User-Agent: EconCanonReplications/1.0`, `Accept: application/json`,
`Connection: close`) with automatic stdlib `urllib.request` fallback on HTTP 403, explicitly
indexes `payload["values"][indicator]` (ignoring spurious empty `""` sibling keys), and
caches `/api/v1/countries` (241 canonical ISO3 countries) for clean aggregate filtering.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from replications.providers.cache import (
    IMF_LIMITER,
    USER_AGENT,
    CacheMissError,
    ProviderFetchError,
    RegistryStore,
    atomic_write_bytes,
    fetch_bytes_httpx,
    fetch_bytes_urllib,
    is_offline_mode,
    sha256_bytes,
    utc_now_iso,
)
from replications.schemas import DataSourceMeta

IMF_COUNTRIES_URL = "https://www.imf.org/external/datamapper/api/v1/countries"
IMF_INDICATOR_URL = "https://www.imf.org/external/datamapper/api/v1/{indicator}"

_IMF_PREFER_URLLIB = False


def _fetch_imf_bytes(url: str) -> bytes:
    """Fetch IMF DataMapper JSON bytes with Akamai-compatible headers & urllib fallback."""
    global _IMF_PREFER_URLLIB

    if not _IMF_PREFER_URLLIB:
        try:
            raw_bytes, _ = fetch_bytes_httpx(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                    "Connection": "close",
                },
                timeout=30.0,
                limiter=IMF_LIMITER,
                max_retries=2,
                follow_redirects=True,
            )
            return raw_bytes
        except ProviderFetchError as exc:
            if exc.status_code != 403:
                raise
            _IMF_PREFER_URLLIB = True

    raw_bytes, _ = fetch_bytes_urllib(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
        timeout=30.0,
        limiter=IMF_LIMITER,
        max_retries=4,
    )
    return raw_bytes


def _parse_countries_meta(raw_bytes: bytes) -> dict[str, str]:
    payload = json.loads(raw_bytes.decode("utf-8"))
    countries_obj = payload.get("countries")
    if not isinstance(countries_obj, dict) or not countries_obj:
        raise ProviderFetchError("IMF /api/v1/countries payload missing 'countries' mapping")
    out: dict[str, str] = {}
    for code, info in countries_obj.items():
        clean_code = str(code).strip()
        if not clean_code:
            continue
        if isinstance(info, dict):
            label = str(info.get("label") or clean_code).strip()
        else:
            label = str(info).strip()
        out[clean_code] = label
    return out


def get_countries_meta(
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[dict[str, str], DataSourceMeta]:
    """Fetch (or load from cache) the canonical 241 IMF ISO3 countries dictionary."""
    store = RegistryStore(cache_dir=cache_dir)
    key = "IMF:_countries_meta"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_countries_meta(raw_bytes), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    raw_bytes = _fetch_imf_bytes(IMF_COUNTRIES_URL)
    countries = _parse_countries_meta(raw_bytes)
    now_iso = utc_now_iso()
    today = now_iso[:10]

    raw_relpath = "imf/_countries_meta.json"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="IMF",
        series_id="_countries_meta",
        url=IMF_COUNTRIES_URL,
        fetched_at=now_iso,
        sha256=sha256_bytes(raw_bytes),
        raw_path=raw_relpath,
        byte_size=len(raw_bytes),
        start_date=today,
        end_date=today,
        observation_count=int(len(countries)),
    )
    store.put(key, meta)
    return countries, meta


def filter_countries_only(
    df: pd.DataFrame,
    *,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> pd.DataFrame:
    """Filter an IMF indicator DataFrame to the 241 canonical IMF countries (strips `AFQ`, `OAE`, etc.)."""
    if "iso3" not in df.columns:
        raise ValueError("DataFrame must contain an 'iso3' column")
    countries, _ = get_countries_meta(cache_dir=cache_dir, offline_only=offline_only)
    valid_codes = set(countries.keys())
    return df.loc[df["iso3"].astype(str).isin(valid_codes)].reset_index(drop=True).copy()


def _parse_imf_indicator(raw_bytes: bytes, indicator: str) -> pd.DataFrame:
    payload = json.loads(raw_bytes.decode("utf-8"))
    values_root = payload.get("values")
    if not isinstance(values_root, dict) or indicator not in values_root:
        available = list(values_root.keys()) if isinstance(values_root, dict) else []
        raise ProviderFetchError(
            f"IMF payload for {indicator!r} missing exact values key (found {available})"
        )

    geo_map = values_root[indicator]
    if not isinstance(geo_map, dict):
        raise ProviderFetchError(f"IMF values[{indicator!r}] is not a dict")

    rows: list[dict[str, Any]] = []
    for geo_code, year_map in geo_map.items():
        geo = str(geo_code).strip()
        if not geo or not isinstance(year_map, dict):
            continue
        for year_str, val_raw in year_map.items():
            if val_raw is None:
                continue
            try:
                year = int(year_str)
                val = float(val_raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            rows.append({"iso3": geo, "year": year, "value": val})

    if not rows:
        raise ProviderFetchError(f"IMF indicator {indicator!r} produced zero valid observations")

    df = pd.DataFrame(rows, columns=["iso3", "year", "value"])
    df["year"] = df["year"].astype(int)
    df["value"] = df["value"].astype(float)
    return df.sort_values(["iso3", "year"]).reset_index(drop=True)


def get_indicator(
    indicator: str,
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) an IMF DataMapper indicator as tidy `[iso3, year, value]`.

    Preserves exact case (e.g. `Privatedebt_all`), ignores spurious `""` keys inside
    `payload["values"]`, and caches the full multi-country JSON payload once on disk.
    Note: WEO and Fiscal Monitor series include projections through 2031; slice years
    explicitly in study modules as required.
    """
    ind = indicator.strip()
    if not ind:
        raise ValueError("indicator must be non-empty")

    store = RegistryStore(cache_dir=cache_dir)
    key = f"IMF:{ind}"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_imf_indicator(raw_bytes, ind), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    url = IMF_INDICATOR_URL.format(indicator=ind)
    raw_bytes = _fetch_imf_bytes(url)
    df = _parse_imf_indicator(raw_bytes, ind)

    raw_relpath = f"imf/{ind}.json"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="IMF",
        series_id=ind,
        url=url,
        fetched_at=utc_now_iso(),
        sha256=sha256_bytes(raw_bytes),
        raw_path=raw_relpath,
        byte_size=len(raw_bytes),
        start_date=str(int(df["year"].min())),
        end_date=str(int(df["year"].max())),
        observation_count=int(len(df)),
    )
    store.put(key, meta)
    return df, meta


__all__ = [
    "IMF_COUNTRIES_URL",
    "IMF_INDICATOR_URL",
    "filter_countries_only",
    "get_countries_meta",
    "get_indicator",
]
