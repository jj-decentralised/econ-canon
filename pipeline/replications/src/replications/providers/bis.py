"""BIS Bulk CSV ZIP adapter (`https://data.bis.org/static/bulk/{FLOW}_csv_col.zip`)."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from replications.providers.cache import (
    BIS_LIMITER,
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

BIS_BULK_URL = "https://data.bis.org/static/bulk/{flow}_csv_col.zip"

_TIME_COL_RE = re.compile(r"^(\d{4}(?:-(?:Q[1-4]|\d{2}(?:-\d{2})?))?)$")
_FREQ_TIME_RE: dict[str, re.Pattern[str]] = {
    "A": re.compile(r"^\d{4}$"),
    "Q": re.compile(r"^\d{4}-Q[1-4]$"),
    "M": re.compile(r"^\d{4}-\d{2}$"),
    "D": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
}


def _period_to_timestamp(period: str) -> pd.Timestamp:
    """Convert BIS period string (`YYYY`, `YYYY-Q#`, `YYYY-MM`, `YYYY-MM-DD`) to Timestamp."""
    p = str(period).strip()
    if len(p) == 4 and p.isdigit():
        return pd.Timestamp(year=int(p), month=1, day=1)
    if len(p) == 7 and p[4:6] == "-Q":
        year = int(p[:4])
        quarter = int(p[6])
        month = (quarter - 1) * 3 + 1
        return pd.Timestamp(year=year, month=month, day=1)
    if len(p) == 7 and p[4] == "-":
        return pd.Timestamp(year=int(p[:4]), month=int(p[5:7]), day=1)
    return pd.Timestamp(p)


def _extract_csv_bytes_from_zip(raw_zip: bytes, flow: str) -> bytes:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ProviderFetchError(f"BIS ZIP for {flow} contains no CSV file")
            return zf.read(csv_names[0])
    except zipfile.BadZipFile as exc:
        raise ProviderFetchError(f"Invalid BIS ZIP archive for {flow}: {exc}") from exc


def _parse_bis_zip(raw_zip: bytes, flow: str) -> tuple[pd.DataFrame, list[str]]:
    csv_bytes = _extract_csv_bytes_from_zip(raw_zip, flow)
    first_nl = csv_bytes.find(b"\n")
    header_line = (csv_bytes[:first_nl] if first_nl != -1 else csv_bytes).decode("utf-8-sig")
    headers = next(csv.reader([header_line]))

    time_cols = [col for col in headers if _TIME_COL_RE.match(col)]
    meta_cols = [col for col in headers if not _TIME_COL_RE.match(col)]
    if not time_cols:
        raise ProviderFetchError(f"BIS flow {flow} CSV has no recognizable time columns")

    # Keep metadata columns strictly as strings with keep_default_na=False so ISO-2 'NA'
    # (Namibia) is never silently coerced to NaN, while recognizing empty strings and
    # BIS literal 'NaN'/'nan' tokens as missing values.
    dtype_map: dict[str, type] = {col: str for col in meta_cols}
    df = pd.read_csv(
        io.BytesIO(csv_bytes),
        encoding="utf-8-sig",
        dtype=dtype_map,
        na_values=["", "NaN", "nan"],
        keep_default_na=False,
        low_memory=False,
    )
    # Guarantee zero time columns remain string-typed if any non-numeric sentinel occurs.
    non_num_time_cols = [
        col for col in time_cols if not pd.api.types.is_numeric_dtype(df[col].dtype)
    ]
    for col in non_num_time_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, time_cols


def get_flow(
    flow: str,
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) a BIS bulk CSV ZIP flow as a wide DataFrame.

    Note: Flows such as `WS_CBPOL`, `WS_EER`, `WS_LONG_CPI`, and `WS_CBTA` contain multiple
    frequencies (`FREQ`) in one table. Always pass `freq=...` (or pre-filter `df["FREQ"]`)
    before calling `melt_bis_time_cols(df, freq=...)`.
    """
    flow_id = flow.strip()
    if not flow_id:
        raise ValueError("flow must be non-empty")

    store = RegistryStore(cache_dir=cache_dir)
    key = f"BIS:{flow_id}"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_zip, meta = cached
            df, _ = _parse_bis_zip(raw_zip, flow_id)
            return df, meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    url = BIS_BULK_URL.format(flow=flow_id)
    raw_zip, _ = fetch_bytes_httpx(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/zip, */*"},
        timeout=60.0,
        limiter=BIS_LIMITER,
        max_retries=4,
        follow_redirects=True,
    )
    df, time_cols = _parse_bis_zip(raw_zip, flow_id)

    time_block = df.loc[:, time_cols]
    time_vals = time_block.to_numpy(dtype=float, na_value=np.nan)
    finite_mask = time_block.notna().to_numpy(dtype=bool) & np.isfinite(time_vals)
    col_counts = finite_mask.sum(axis=0)
    obs_count = int(col_counts.sum())
    if obs_count <= 0:
        raise ProviderFetchError(f"BIS flow {flow_id} parsed zero valid observations")

    active_cols = [col for col, cnt in zip(time_cols, col_counts) if int(cnt) > 0]
    active_sorted = sorted(active_cols, key=_period_to_timestamp)

    raw_relpath = f"bis/{flow_id}_csv_col.zip"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_zip)

    meta = DataSourceMeta(
        provider="BIS",
        series_id=flow_id,
        url=url,
        fetched_at=utc_now_iso(),
        sha256=sha256_bytes(raw_zip),
        raw_path=raw_relpath,
        byte_size=len(raw_zip),
        start_date=active_sorted[0],
        end_date=active_sorted[-1],
        observation_count=obs_count,
    )
    store.put(key, meta)
    return df, meta


def melt_bis_time_cols(
    df: pd.DataFrame,
    freq: str | None = None,
) -> pd.DataFrame:
    """Melt wide BIS CSV time columns into long `[...meta_cols, period, date, value]`.

    Filters by `FREQ` and restricts to matching time columns BEFORE melting so multi-frequency
    flows like `WS_CBPOL` (30,923 cols) and `WS_EER` (16,541 cols) stay fast and lean.
    """
    work = df
    target_freq: str | None = None

    if freq is not None:
        target_freq = freq.strip().upper()
        if target_freq not in _FREQ_TIME_RE:
            raise ValueError(
                f"Unsupported BIS freq={freq!r}; expected one of {sorted(_FREQ_TIME_RE)}"
            )
        if "FREQ" not in work.columns:
            raise ValueError("DataFrame does not contain a 'FREQ' column for frequency filtering")
        work = work.loc[work["FREQ"] == target_freq].copy()
    elif "FREQ" in work.columns and not work.empty:
        unique_freqs = [
            str(v).strip().upper()
            for v in work["FREQ"].dropna().unique().tolist()
            if str(v).strip().upper() in _FREQ_TIME_RE
        ]
        if len(unique_freqs) == 1:
            target_freq = unique_freqs[0]

    id_vars = [col for col in work.columns if not _TIME_COL_RE.match(str(col))]
    pattern = _FREQ_TIME_RE[target_freq] if target_freq is not None else _TIME_COL_RE
    value_vars = [col for col in work.columns if pattern.match(str(col))]

    if work.empty or not value_vars:
        return pd.DataFrame(columns=[*id_vars, "period", "date", "value"])

    melted = work.loc[:, [*id_vars, *value_vars]].melt(
        id_vars=id_vars,
        value_vars=value_vars,
        var_name="period",
        value_name="value",
    )
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
    melted_vals = melted["value"].to_numpy(dtype=float, na_value=np.nan)
    melted = melted.loc[melted["value"].notna() & np.isfinite(melted_vals)].copy()

    if melted.empty:
        return pd.DataFrame(columns=[*id_vars, "period", "date", "value"])

    unique_periods = melted["period"].unique().tolist()
    ts_map = {str(p): _period_to_timestamp(str(p)) for p in unique_periods}
    melted["date"] = melted["period"].astype(str).map(ts_map)
    melted["value"] = melted["value"].astype(float)

    return melted.loc[:, [*id_vars, "period", "date", "value"]].reset_index(drop=True)


__all__ = ["BIS_BULK_URL", "get_flow", "melt_bis_time_cols"]
