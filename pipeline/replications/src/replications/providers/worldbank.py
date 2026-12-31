"""World Bank Indicators API v2 adapter (`https://api.worldbank.org/v2/`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from replications.providers.cache import (
    USER_AGENT,
    WORLDBANK_SEMAPHORE,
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

WB_COUNTRY_META_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
WB_INDICATOR_URL = (
    "https://api.worldbank.org/v2/country/{countries}/indicator/{indicator}"
    "?format=json&per_page={per_page}&date={date_range}"
)


def _validate_wb_payload(payload: Any, context: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate World Bank v2 JSON structure and reject API error payloads (e.g. id 120/175)."""
    if not isinstance(payload, list) or len(payload) == 0:
        raise ProviderFetchError(f"Malformed World Bank payload for {context}: {type(payload).__name__}")
    first = payload[0]
    if isinstance(first, dict) and "message" in first:
        raise ProviderFetchError(f"World Bank API error for {context}: {first['message']!r}")
    if len(payload) < 2 or not isinstance(first, dict) or not isinstance(payload[1], list):
        raise ProviderFetchError(
            f"World Bank API returned missing data array for {context}: {first!r}"
        )
    return first, payload[1]


def _fetch_paginated_wb_json(base_url: str, context: str) -> bytes:
    """Fetch page 1..N from World Bank API v2 under concurrency<=4 and merge records."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    raw_p1, _ = fetch_bytes_httpx(
        f"{base_url}&page=1",
        headers=headers,
        timeout=35.0,
        semaphore=WORLDBANK_SEMAPHORE,
        max_retries=4,
        follow_redirects=True,
    )
    meta_p1, records_p1 = _validate_wb_payload(json.loads(raw_p1.decode("utf-8")), context)
    total_pages = int(meta_p1.get("pages", 1))
    all_records: list[dict[str, Any]] = list(records_p1)

    for page in range(2, total_pages + 1):
        raw_pn, _ = fetch_bytes_httpx(
            f"{base_url}&page={page}",
            headers=headers,
            timeout=35.0,
            semaphore=WORLDBANK_SEMAPHORE,
            max_retries=4,
            follow_redirects=True,
        )
        _, records_pn = _validate_wb_payload(
            json.loads(raw_pn.decode("utf-8")), f"{context} (page {page}/{total_pages})"
        )
        all_records.extend(records_pn)

    merged_meta = dict(meta_p1)
    merged_meta["page"] = 1
    merged_meta["pages"] = total_pages
    merged_meta["fetched_record_count"] = len(all_records)
    return json.dumps([merged_meta, all_records], ensure_ascii=False).encode("utf-8")


def _parse_countries_meta(raw_bytes: bytes) -> pd.DataFrame:
    _, records = _validate_wb_payload(json.loads(raw_bytes.decode("utf-8")), "_countries_meta")
    rows: list[dict[str, Any]] = []
    for rec in records:
        iso3 = str(rec.get("id") or "").strip()
        if not iso3:
            continue
        region_obj = rec.get("region") or {}
        income_obj = rec.get("incomeLevel") or {}
        region_id = str(region_obj.get("id") or "").strip()
        rows.append(
            {
                "iso3": iso3,
                "iso2": str(rec.get("iso2Code") or "").strip(),
                "name": str(rec.get("name") or "").strip(),
                "region_id": region_id,
                "region": str(region_obj.get("value") or "").strip(),
                "income_level_id": str(income_obj.get("id") or "").strip(),
                "income_level": str(income_obj.get("value") or "").strip(),
                "is_aggregate": region_id == "NA",
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ProviderFetchError("World Bank countries metadata returned zero rows")
    return df.sort_values("iso3").reset_index(drop=True)


def get_countries_meta(
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) World Bank country metadata distinguishing 217 real countries."""
    store = RegistryStore(cache_dir=cache_dir)
    key = "World Bank:_countries_meta"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_countries_meta(raw_bytes), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    raw_bytes = _fetch_paginated_wb_json(WB_COUNTRY_META_URL, "_countries_meta")
    df = _parse_countries_meta(raw_bytes)
    now_iso = utc_now_iso()
    today = now_iso[:10]

    raw_relpath = "worldbank/_countries_meta.json"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="World Bank",
        series_id="_countries_meta",
        url=WB_COUNTRY_META_URL,
        fetched_at=now_iso,
        sha256=sha256_bytes(raw_bytes),
        raw_path=raw_relpath,
        byte_size=len(raw_bytes),
        start_date=today,
        end_date=today,
        observation_count=int(len(df)),
    )
    store.put(key, meta)
    return df, meta


def filter_countries_only(
    df: pd.DataFrame,
    *,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> pd.DataFrame:
    """Filter a World Bank indicator DataFrame to the exact 217 real countries (`region.id != 'NA'`)."""
    if "iso3" not in df.columns:
        raise ValueError("DataFrame must contain an 'iso3' column")
    meta_df, _ = get_countries_meta(cache_dir=cache_dir, offline_only=offline_only)
    real_iso3 = set(meta_df.loc[~meta_df["is_aggregate"], "iso3"].astype(str))
    return df.loc[df["iso3"].astype(str).isin(real_iso3)].reset_index(drop=True).copy()


def _parse_indicator_payload(
    raw_bytes: bytes,
    indicator: str,
    *,
    dropna: bool = True,
) -> pd.DataFrame:
    _, records = _validate_wb_payload(json.loads(raw_bytes.decode("utf-8")), indicator)
    rows: list[dict[str, Any]] = []
    for rec in records:
        year_raw = rec.get("date")
        try:
            year = int(year_raw)
        except (TypeError, ValueError):
            continue
        val_raw = rec.get("value")
        if val_raw is None:
            if dropna:
                continue
            val = np.nan
        else:
            try:
                val = float(val_raw)
            except (TypeError, ValueError):
                if dropna:
                    continue
                val = np.nan
            if dropna and not np.isfinite(val):
                continue

        iso3 = str(rec.get("countryiso3code") or "").strip()
        country_obj = rec.get("country") or {}
        country_name = str(country_obj.get("value") or "").strip()
        rows.append(
            {
                "iso3": iso3,
                "country": country_name,
                "year": year,
                "value": val,
            }
        )

    if not rows:
        raise ProviderFetchError(f"World Bank indicator {indicator!r} yielded zero valid observations")

    df = pd.DataFrame(rows, columns=["iso3", "country", "year", "value"])
    df["year"] = df["year"].astype(int)
    df["value"] = df["value"].astype(float)
    return df.sort_values(["iso3", "year"]).reset_index(drop=True)


def get_indicator(
    indicator: str,
    countries: str = "all",
    date_range: str = "1960:2026",
    *,
    per_page: int = 20000,
    dropna: bool = True,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) a World Bank v2 indicator as tidy `[iso3, country, year, value]`.

    Handles multi-page pagination cleanly when `pages > 1`, enforces concurrency <= 4 and
    timeout >= 35s, and rejects WB JSON error payloads (`id: 120/175`).
    """
    ind = indicator.strip()
    if not ind:
        raise ValueError("indicator must be non-empty")

    store = RegistryStore(cache_dir=cache_dir)
    key = f"World Bank:{ind}:{countries}:{date_range}"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_indicator_payload(raw_bytes, ind, dropna=dropna), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    url = WB_INDICATOR_URL.format(
        countries=countries,
        indicator=ind,
        per_page=int(per_page),
        date_range=date_range,
    )
    raw_bytes = _fetch_paginated_wb_json(url, ind)
    df_non_null = _parse_indicator_payload(raw_bytes, ind, dropna=True)

    safe_countries = countries.replace(";", "_")
    safe_range = date_range.replace(":", "_")
    raw_relpath = f"worldbank/{ind}_{safe_countries}_{safe_range}.json"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="World Bank",
        series_id=ind,
        url=url,
        fetched_at=utc_now_iso(),
        sha256=sha256_bytes(raw_bytes),
        raw_path=raw_relpath,
        byte_size=len(raw_bytes),
        start_date=str(int(df_non_null["year"].min())),
        end_date=str(int(df_non_null["year"].max())),
        observation_count=int(len(df_non_null)),
    )
    store.put(key, meta)
    result_df = df_non_null if dropna else _parse_indicator_payload(raw_bytes, ind, dropna=False)
    return result_df, meta


__all__ = [
    "WB_COUNTRY_META_URL",
    "WB_INDICATOR_URL",
    "filter_countries_only",
    "get_countries_meta",
    "get_indicator",
]
