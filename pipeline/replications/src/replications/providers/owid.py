"""Our World in Data (OWID) Grapher CSV adapter."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from replications.providers.cache import (
    OWID_LIMITER,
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

OWID_GRAPHER_URL = (
    "https://ourworldindata.org/grapher/{slug}.csv"
    "?v=1&csvType=full&useColumnShortNames=true"
)


def _parse_owid_csv(raw_bytes: bytes, slug: str) -> pd.DataFrame:
    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        na_values=[""],
        keep_default_na=False,
        low_memory=False,
    )
    if df.empty or df.shape[1] < 4:
        raise ProviderFetchError(
            f"Unexpected OWID CSV layout for {slug!r}: shape={df.shape}, cols={list(df.columns)}"
        )

    rename_map: dict[str, str] = {}
    for col in df.columns[:3]:
        low = str(col).strip().lower()
        if low in {"entity", "code", "year"} and col != low:
            rename_map[col] = low
    if rename_map:
        df = df.rename(columns=rename_map)

    for required in ("entity", "code", "year"):
        if required not in df.columns:
            raise ProviderFetchError(
                f"OWID CSV for {slug!r} missing required column {required!r}"
            )

    years = pd.to_numeric(df["year"], errors="coerce")
    df = df.loc[years.notna()].copy()
    df["year"] = years.loc[years.notna()].astype(int)
    df["entity"] = df["entity"].astype(str)
    df["code"] = df["code"].where(df["code"].notna(), "").astype(str)

    # Coerce ONLY genuinely numeric columns; preserve categorical/string columns such as
    # `owid_region` and `regime_row_owid` cleanly without wiping them to NaN!
    for col in df.columns:
        if col in {"entity", "code", "year"}:
            continue
        non_null = df[col].dropna()
        if non_null.empty:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            continue
        coerced = pd.to_numeric(non_null, errors="coerce")
        if bool(coerced.notna().all()):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    if df.empty:
        raise ProviderFetchError(f"OWID chart {slug!r} yielded zero valid rows")
    return df.reset_index(drop=True)


def filter_countries_only(df: pd.DataFrame) -> pd.DataFrame:
    """Filter an OWID DataFrame to ISO-3 country rows (strips `OWID_*` aggregates & blank codes)."""
    if "code" not in df.columns:
        raise ValueError("DataFrame must contain a 'code' column")
    mask = df["code"].astype("string").str.fullmatch(r"[A-Z]{3}", na=False)
    return df.loc[mask].reset_index(drop=True).copy()


def get_chart(
    slug: str,
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) an OWID Grapher CSV with `follow_redirects=True`.

    Preserves lowercase `entity`, `code`, `year`, coerces numeric metric columns to float,
    and preserves string/categorical columns (`owid_region`, `regime_row_owid`) untouched.
    """
    clean_slug = slug.strip()
    if not clean_slug:
        raise ValueError("slug must be non-empty")

    store = RegistryStore(cache_dir=cache_dir)
    key = f"OWID:{clean_slug}"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_owid_csv(raw_bytes, clean_slug), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    url = OWID_GRAPHER_URL.format(slug=clean_slug)
    raw_bytes, _ = fetch_bytes_httpx(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/csv, */*"},
        timeout=30.0,
        limiter=OWID_LIMITER,
        max_retries=4,
        follow_redirects=True,
    )
    df = _parse_owid_csv(raw_bytes, clean_slug)

    raw_relpath = f"owid/{clean_slug}.csv"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="OWID",
        series_id=clean_slug,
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


__all__ = ["OWID_GRAPHER_URL", "filter_countries_only", "get_chart"]
