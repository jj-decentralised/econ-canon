"""Open academic dataset adapters: Kenneth French, Robert Shiller, and JST Macrohistory R6."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from replications.providers.cache import (
    ACADEMIC_LIMITER,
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

KenFrenchDataset = Literal["ff3", "ff5", "mom"]

KEN_FRENCH_URLS: dict[KenFrenchDataset, tuple[str, str]] = {
    "ff3": (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip",
        "academic/F-F_Research_Data_Factors_CSV.zip",
    ),
    "ff5": (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip",
        "academic/F-F_Research_Data_5_Factors_2x3_CSV.zip",
    ),
    "mom": (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip",
        "academic/F-F_Momentum_Factor_CSV.zip",
    ),
}

SHILLER_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
JST_XLSX_URL = "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx"

_MONTHLY_ROW_RE = re.compile(r"^\s*(\d{6})\s*,(.*)$")
_KF_MISSING_SENTINELS = (-99.99, -999.0, -99.9)
_JST_STRING_COLS = frozenset({"country", "iso", "peg_type", "peg_base"})


def _parse_ken_french_csv_text(text: str, *, as_decimal: bool = False) -> pd.DataFrame:
    """Parse ONLY the monthly `YYYYMM` table from a Ken French CSV file.

    Stops cleanly before the Annual Factors section, strips header/cell whitespace,
    replaces Ken French missing sentinels (`-99.99`, `-999`, `-99.9`) with `NaN`, and
    optionally converts percentage points per month to decimal returns (`as_decimal=True`).
    """
    lines = text.splitlines()
    first_data_idx: int | None = None
    for idx, line in enumerate(lines):
        if _MONTHLY_ROW_RE.match(line):
            first_data_idx = idx
            break

    if first_data_idx is None:
        raise ProviderFetchError("Ken French CSV missing monthly YYYYMM table rows")

    # Locate the header row immediately preceding the first monthly row
    header_cols: list[str] | None = None
    for back in range(first_data_idx - 1, -1, -1):
        cand = lines[back].strip()
        if "," in cand:
            parts = [p.strip() for p in lines[back].split(",")]
            # First column is blank date column; remaining are factor column names
            header_cols = [p for p in parts[1:] if p]
            break

    if not header_cols:
        raise ProviderFetchError("Could not locate factor column headers in Ken French CSV")

    records: list[dict[str, object]] = []
    for line in lines[first_data_idx:]:
        m = _MONTHLY_ROW_RE.match(line)
        if not m:
            # Stop immediately at first blank line / 'Annual Factors' header
            break
        ym = m.group(1)
        raw_vals = [cell.strip() for cell in m.group(2).split(",")]
        if len(raw_vals) < len(header_cols):
            continue
        year = int(ym[:4])
        month = int(ym[4:6])
        row: dict[str, object] = {
            "date": pd.Timestamp(year=year, month=month, day=1),
            "year_month": ym,
        }
        for col, cell in zip(header_cols, raw_vals):
            try:
                val = float(cell)
            except ValueError:
                val = np.nan
            if np.isfinite(val) and any(
                np.isclose(val, sentinel, atol=1e-6) for sentinel in _KF_MISSING_SENTINELS
            ):
                val = np.nan
            elif np.isfinite(val) and as_decimal:
                val = val / 100.0
            row[col] = val
        records.append(row)

    if not records:
        raise ProviderFetchError("Ken French monthly section produced zero rows")

    df = pd.DataFrame(records)
    for col in header_cols:
        df[col] = df[col].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def _parse_ken_french_zip(raw_zip: bytes, dataset: str, *, as_decimal: bool = False) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ProviderFetchError(f"Ken French ZIP for {dataset} contains no CSV")
            raw_csv = zf.read(csv_names[0])
    except zipfile.BadZipFile as exc:
        raise ProviderFetchError(f"Invalid Ken French ZIP for {dataset}: {exc}") from exc

    try:
        text = raw_csv.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_csv.decode("latin-1")
    return _parse_ken_french_csv_text(text, as_decimal=as_decimal)


def get_ken_french(
    dataset: KenFrenchDataset,
    as_decimal: bool = False,
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) monthly Kenneth French factor returns (`ff3`, `ff5`, `mom`).

    Units & Conventions:
    - Raw Kenneth French CSV returns are expressed in **percentage points per month**
      (e.g., `2.89` means `+2.89%` monthly return, NOT `0.0289`).
    - By default (`as_decimal=False`), factor columns preserve raw monthly `%` units.
      Pass `as_decimal=True` to divide all factor columns by `100.0` (e.g., `0.0289`).
    - Parses strictly the monthly `YYYYMM` table (stopping before Annual Factors), sets
      `date` to month-start `YYYY-MM-01` (`pd.Timestamp`), retains `year_month` (`YYYYMM`),
      and converts missing sentinels (`-99.99`, `-999`, `-99.9`) to `NaN`.
    """
    if dataset not in KEN_FRENCH_URLS:
        raise ValueError(
            f"Unsupported Ken French dataset={dataset!r}; expected one of {sorted(KEN_FRENCH_URLS)}"
        )

    url, raw_relpath = KEN_FRENCH_URLS[dataset]
    store = RegistryStore(cache_dir=cache_dir)
    key = f"Ken French:{dataset}"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_zip, meta = cached
            return _parse_ken_french_zip(raw_zip, dataset, as_decimal=as_decimal), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    raw_zip, _ = fetch_bytes_httpx(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/zip, */*"},
        timeout=60.0,
        limiter=ACADEMIC_LIMITER,
        max_retries=4,
        follow_redirects=True,
    )
    df = _parse_ken_french_zip(raw_zip, dataset, as_decimal=as_decimal)

    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_zip)
    meta = DataSourceMeta(
        provider="Ken French",
        series_id=dataset,
        url=url,
        fetched_at=utc_now_iso(),
        sha256=sha256_bytes(raw_zip),
        raw_path=raw_relpath,
        byte_size=len(raw_zip),
        start_date=df["date"].min().strftime("%Y-%m-%d"),
        end_date=df["date"].max().strftime("%Y-%m-%d"),
        observation_count=int(len(df)),
    )
    store.put(key, meta)
    return df, meta


def _parse_shiller_csv(raw_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        na_values=[""],
        keep_default_na=True,
    )
    if "Date" not in df.columns or df.empty:
        raise ProviderFetchError("Shiller S&P 500 CSV missing 'Date' column or empty")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.loc[df["Date"].notna()].copy()
    for col in df.columns:
        if col == "Date":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    return df.sort_values("Date").reset_index(drop=True)


def get_shiller(
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) Robert Shiller's monthly US S&P 500 / CAPE dataset (1871–2026).

    Preserves exact 10 columns (`Date`, `SP500`, `Dividend`, `Earnings`, `Consumer Price Index`,
    `Long Interest Rate`, `Real Price`, `Real Dividend`, `Real Earnings`, `PE10`), keeping
    leading `PE10` blanks (1871–1880) and trailing `Dividend`/`Earnings` blanks cleanly as `NaN`.
    `Long Interest Rate` is in percentage points (e.g., `5.07` = `5.07%`).
    """
    store = RegistryStore(cache_dir=cache_dir)
    key = "Shiller:sp500"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_shiller_csv(raw_bytes), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    raw_bytes, _ = fetch_bytes_httpx(
        SHILLER_CSV_URL,
        headers={"User-Agent": USER_AGENT, "Accept": "text/csv, */*"},
        timeout=30.0,
        limiter=ACADEMIC_LIMITER,
        max_retries=4,
        follow_redirects=True,
    )
    df = _parse_shiller_csv(raw_bytes)

    raw_relpath = "academic/shiller_sp500.csv"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="Shiller",
        series_id="sp500",
        url=SHILLER_CSV_URL,
        fetched_at=utc_now_iso(),
        sha256=sha256_bytes(raw_bytes),
        raw_path=raw_relpath,
        byte_size=len(raw_bytes),
        start_date=df["Date"].min().strftime("%Y-%m-%d"),
        end_date=df["Date"].max().strftime("%Y-%m-%d"),
        observation_count=int(len(df)),
    )
    store.put(key, meta)
    return df, meta


def _parse_jst_xlsx(raw_bytes: bytes) -> pd.DataFrame:
    df = pd.read_excel(
        io.BytesIO(raw_bytes),
        sheet_name="Sheet1",
        engine="openpyxl",
    )
    if df.empty or "year" not in df.columns or "iso" not in df.columns:
        raise ProviderFetchError("JST Macrohistory R6 workbook missing required 'year'/'iso' columns")

    df = df.loc[df["year"].notna()].copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    for col in df.columns:
        if col == "year" or col in _JST_STRING_COLS:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    return df.sort_values(["iso", "year"]).reset_index(drop=True)


def get_jst(
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    offline_only: bool | None = None,
) -> tuple[pd.DataFrame, DataSourceMeta]:
    """Fetch (or load from cache) the Jordà-Schularick-Taylor Macrohistory Database R6 (1870–2020).

    Follows the 302 download redirect automatically and parses `Sheet1` (2,718 rows × 59 cols
    across 18 advanced economies) via `openpyxl`.

    CRITICAL Mixed-Unit Conventions (verified against USA 2018):
    - **DECIMAL ratios / returns** (multiply by `100` to obtain `%`):
      `debtgdp` (e.g. `1.054` = `105.4%` of GDP), `eq_tr`, `housing_tr`, `bond_tr`, `bill_rate`,
      `capital_tr`, `risky_tr`, `safe_tr`, `eq_capgain`, `eq_div_rtn`, `housing_capgain`,
      `housing_rent_rtn`, `housing_rent_yd`, `bond_rate`.
    - **PERCENTAGE POINTS** (already in `%`):
      `stir` (e.g. `1.83` = `1.83%`), `ltrate` (e.g. `2.91` = `2.91%`), `unemp` (`3.8956` = `3.90%`).
    - **Country Identifier**: Always filter by `iso` (`USA`, `GBR`, `DEU`, ...) because `country`
      uses `'UK'` (for `GBR`) and `'USA'`.
    """
    store = RegistryStore(cache_dir=cache_dir)
    key = "JST Macrohistory:JSTdatasetR6"

    if not force:
        cached = store.read_cached(key)
        if cached is not None:
            raw_bytes, meta = cached
            return _parse_jst_xlsx(raw_bytes), meta

    if is_offline_mode(offline_only):
        raise CacheMissError(f"Offline mode active and cache miss for {key}")

    raw_bytes, _ = fetch_bytes_httpx(
        JST_XLSX_URL,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
        timeout=60.0,
        limiter=ACADEMIC_LIMITER,
        max_retries=4,
        follow_redirects=True,
    )
    df = _parse_jst_xlsx(raw_bytes)

    raw_relpath = "academic/JSTdatasetR6.xlsx"
    atomic_write_bytes(store.resolve_raw_path(raw_relpath), raw_bytes)

    meta = DataSourceMeta(
        provider="JST Macrohistory",
        series_id="JSTdatasetR6",
        url=JST_XLSX_URL,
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
    "JST_XLSX_URL",
    "KEN_FRENCH_URLS",
    "KenFrenchDataset",
    "SHILLER_CSV_URL",
    "get_jst",
    "get_ken_french",
    "get_shiller",
]
