"""4-Regime Macroeconomic Evolution Synthesis (`data/generated/evolution.json`).

Computes 100% of annual series (`1950–2026`), regime summary statistics, pinned
callouts, constant-scale small-multiple panels, and the 9-theme replication verdict
scorecard directly from the prefetched offline cache (`replications.providers.*`)
and the 70 validated `ReplicationDetail` records. Zero hardcoded numbers, zero
synthetic series, zero forward-filling across missing observations (Craft Law #7).

Usage:
    PYTHONDONTWRITEBYTECODE=1 ECON_CANON_OFFLINE=1 .venv/bin/python -m replications.build_evolution
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from replications import config, schemas
from replications.providers import academic, bis, fred, imf, owid, worldbank
from replications.providers.cache import atomic_write_text
from replications.schemas import (
    EvolutionData,
    MacroRegime,
    ParallelBand,
    RegimeId,
    RegimeKeyStat,
    ReplicationDetail,
    SmallMultipleGroup,
    SmallMultiplePanel,
    ThemeScorecardRow,
    YearCallout,
    YearValuePoint,
)

START_YEAR: int = 1950
END_YEAR: int = 2026
CANONICAL_YEARS: tuple[int, ...] = tuple(range(START_YEAR, END_YEAR + 1))

DEFAULT_GENERATED_DIR: Path = config.REPO_ROOT / "data" / "generated"
DEFAULT_CORPUS_PATH: Path = config.REPO_ROOT / "data" / "intermediate" / "corpus_1000.json"

_MINUS = "\u2212"
_EN_DASH = "\u2013"
_TIMES = "\u00d7"

# Canonical 4 regimes (`1950–2026`, contiguous; labels <= 22 chars for DcoParallelBands)
_REGIME_FEATURED_REPS: dict[RegimeId, tuple[str, ...]] = {
    "pre-1980": (
        "rep-01-solow-tfp-growth",
        "rep-10-phillips-curve-inflation-unemployment",
        "rep-11-friedman-expectations-phillips-curve",
        "rep-17-hamilton-oil-shocks-macroeconomy",
        "rep-26-kuznets-inverted-u-inequality-curve",
    ),
    "great-moderation": (
        "rep-12-taylor-rule-monetary-policy",
        "rep-16-stock-watson-great-moderation",
        "rep-27-piketty-saez-top-income-shares",
        "rep-44-campbell-shiller-cape-return-predictability",
        "rep-60-frankel-romer-trade-causes-growth",
    ),
    "gfc-zlb": (
        "rep-19-reinhart-rogoff-debt-growth-threshold",
        "rep-20-blanchard-public-debt-low-rates",
        "rep-34-schularick-taylor-credit-booms",
        "rep-36-mian-sufi-verner-household-debt",
        "rep-40-adrian-boyarchenko-giannone-vulnerable-growth",
    ),
    "post-covid": (
        "rep-09-fernald-gordon-productivity-slowdown",
        "rep-28-karabarbounis-neiman-labour-share",
        "rep-51-blanchard-diamond-beveridge-curve",
        "rep-61-autor-dorn-hanson-china-syndrome",
        "rep-66-nordhaus-carbon-energy-intensity-decoupling",
    ),
}


# ---------------------------------------------------------------------------
# Numeric Hygiene & Editorial Formatting Helpers
# ---------------------------------------------------------------------------


def _round_clean(val: float, digits: int = 2) -> float:
    """Round a finite float and normalise signed `-0.0` to `0.0`."""
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float encountered in evolution synthesis: {val!r}")
    r = round(f, digits)
    return 0.0 if r == 0.0 else r


def _fmt_num(val: float, digits: int = 1) -> str:
    """Format a finite number using true Unicode minus (−) and zero `-0.0`."""
    r = _round_clean(val, digits)
    if r < 0.0:
        return f"{_MINUS}{abs(r):.{digits}f}"
    return f"{r:.{digits}f}"


def _series_to_year_map(series: pd.Series) -> dict[int, float]:
    """Convert an integer-year-indexed Series to `{year: float}`, dropping NaNs cleanly."""
    out: dict[int, float] = {}
    for yr_raw, val_raw in series.dropna().items():
        yr = int(yr_raw)
        val = float(val_raw)
        if START_YEAR <= yr <= END_YEAR and math.isfinite(val):
            out[yr] = val
    return out


def _build_year_points(year_map: Mapping[int, float]) -> list[YearValuePoint]:
    """Project `{year: value}` onto the canonical `1950..2026` grid with honest `None` gaps."""
    return [
        YearValuePoint(
            year=yr,
            value=_round_clean(year_map[yr], 2) if yr in year_map else None,
        )
        for yr in CANONICAL_YEARS
    ]


def _pin_callouts(
    points: Sequence[YearValuePoint],
    callout_specs: Sequence[tuple[int, str]],
) -> list[YearCallout]:
    """Pin callouts strictly onto finite plotted `(year, value)` coordinates."""
    pt_map = {pt.year: pt.value for pt in points}
    callouts: list[YearCallout] = []
    for yr, label_template in callout_specs:
        val = pt_map.get(yr)
        if val is None or not math.isfinite(val):
            raise ValueError(
                f"Cannot pin callout at year={yr}: no finite plotted value in band"
            )
        label = label_template.format(v=_fmt_num(val, 1))
        if len(label) > 26:
            raise ValueError(
                f"Callout label exceeds DcoParallelBands 26-char ceiling ({len(label)}): {label!r}"
            )
        callouts.append(YearCallout(year=yr, value=val, label=label))
    return callouts


def _window_mean(year_map: Mapping[int, float], start: int, end: int) -> float:
    vals = [year_map[yr] for yr in range(start, end + 1) if yr in year_map]
    if not vals:
        raise ValueError(f"No observations found in regime window {start}–{end}")
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Read-Only M1 Corpus Slug Resolver
# ---------------------------------------------------------------------------


def _load_corpus_doi_to_slug(corpus_path: Path | None) -> dict[str, str]:
    """Load read-only `doi -> slug` mapping from `corpus_1000.json` if present."""
    if corpus_path is None:
        return {}
    path = Path(corpus_path)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in corpus file {path}")
    mapping: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        doi = str(item.get("doi") or "").strip().lower()
        slug = str(item.get("slug") or "").strip()
        if doi and slug:
            mapping[doi] = slug
    return mapping


# ---------------------------------------------------------------------------
# Live-Cached Provider Series Computations (Zero Hardcoding, Zero Fabrication)
# ---------------------------------------------------------------------------


def _fred_annual_mean(series_id: str) -> pd.Series:
    ser, _ = fred.get_series(series_id)
    valid = ser.dropna()
    return valid.groupby(valid.index.year).mean()


def _bis_us_credit_annual(bis_ws_tc: pd.DataFrame, sector: str) -> dict[int, float]:
    """Extract quarterly BIS `WS_TC` credit-to-GDP (`% of GDP`) for US sector `P` or `H`."""
    sub = bis_ws_tc.loc[
        (bis_ws_tc["FREQ"] == "Q")
        & (bis_ws_tc["BORROWERS_CTY"] == "US")
        & (bis_ws_tc["TC_BORROWERS"] == sector)
        & (bis_ws_tc["TC_LENDERS"] == "A")
        & (bis_ws_tc["VALUATION"] == "M")
        & (bis_ws_tc["TC_ADJUST"] == "A")
        & (bis_ws_tc["UNIT_TYPE"] == "770")
    ]
    if sub.empty:
        raise ValueError(f"BIS WS_TC missing US sector={sector!r} series")
    melted = bis.melt_bis_time_cols(sub, freq="Q")
    annual = melted.groupby(melted["date"].dt.year)["value"].mean()
    return _series_to_year_map(annual)


def _ken_french_rolling_10yr_cagr(dataset: str, column: str) -> dict[int, float]:
    """Compute exact 120-month (10-year) trailing compounded annualised rate at year-end."""
    df, _ = academic.get_ken_french(dataset)  # type: ignore[arg-type]
    valid = df.dropna(subset=[column]).sort_values("date").copy()
    gross = 1.0 + (valid[column].to_numpy(dtype=float) / 100.0)
    gross_ser = pd.Series(gross, index=valid["date"])
    roll120 = (
        gross_ser.rolling(window=120, min_periods=120).apply(np.prod, raw=True) ** (12.0 / 120.0)
        - 1.0
    ) * 100.0
    by_year = roll120.dropna().groupby(roll120.dropna().index.year).last()
    return _series_to_year_map(by_year)


def _compute_all_macro_series() -> dict[str, dict[int, float] | float]:
    """Compute every required macro series and regime metric strictly from cached providers."""
    # 1. FRED CPI inflation (annual mean YoY %)
    cpi_ann = _fred_annual_mean("CPIAUCSL")
    cpi_yoy_map = _series_to_year_map(cpi_ann.pct_change() * 100.0)

    # 2. FRED Federal funds rate (annual mean %)
    ff_map = _series_to_year_map(_fred_annual_mean("FEDFUNDS"))

    # 3. FRED Real GDP quarterly annualised volatility & 10-yr rolling growth CAGR
    gdpc1_raw, _ = fred.get_series("GDPC1")
    gdpc1_valid = gdpc1_raw.dropna()
    gdp_q_ann = ((gdpc1_valid / gdpc1_valid.shift(1)) ** 4 - 1.0) * 100.0
    vol_pre = float(
        gdp_q_ann.loc[
            (gdp_q_ann.index.year >= 1950) & (gdp_q_ann.index.year <= 1983)
        ]
        .dropna()
        .std(ddof=1)
    )
    vol_gm = float(
        gdp_q_ann.loc[
            (gdp_q_ann.index.year >= 1984) & (gdp_q_ann.index.year <= 2007)
        ]
        .dropna()
        .std(ddof=1)
    )
    gdpc1_ann = gdpc1_valid.groupby(gdpc1_valid.index.year).mean()
    gdp_10yr_map = _series_to_year_map(((gdpc1_ann / gdpc1_ann.shift(10)) ** 0.1 - 1.0) * 100.0)

    # 4. FRED US r - g spread (GS10 annual mean minus nominal GDP YoY %)
    gs10_ann = _fred_annual_mean("GS10")
    ngdp_ann = _fred_annual_mean("GDP")
    ngdp_yoy = ngdp_ann.pct_change() * 100.0
    rg_spread_map = _series_to_year_map((gs10_ann - ngdp_yoy).dropna())

    # 5. FRED Labour productivity 10-yr rolling CAGR
    ophnfb_ann = _fred_annual_mean("OPHNFB")
    ophnfb_10yr_map = _series_to_year_map(
        ((ophnfb_ann / ophnfb_ann.shift(10)) ** 0.1 - 1.0) * 100.0
    )

    # 6. FRED Labour share of GDP (% of GDP), participation rates, manufacturing job share, top 1% wealth
    labsh_map = _series_to_year_map(_fred_annual_mean("LABSHPUSA156NRUG") * 100.0)
    female_lfpr_map = _series_to_year_map(_fred_annual_mean("LNS11300002"))
    male_lfpr_map = _series_to_year_map(_fred_annual_mean("LNS11300001"))

    manemp, _ = fred.get_series("MANEMP")
    payems, _ = fred.get_series("PAYEMS")
    mfg_df = pd.concat([manemp.rename("m"), payems.rename("p")], axis=1).dropna()
    mfg_share = (mfg_df["m"] / mfg_df["p"]) * 100.0
    mfg_share_map = _series_to_year_map(mfg_share.groupby(mfg_share.index.year).mean())

    wealth_top1_map = _series_to_year_map(_fred_annual_mean("WFRBST01134"))

    # 7. IMF General Government Debt (% of GDP, USA)
    imf_debt_df, _ = imf.get_indicator("GG_DEBT_GDP")
    imf_us_debt = imf_debt_df.loc[imf_debt_df["iso3"] == "USA"].set_index("year")["value"]
    us_debt_map = _series_to_year_map(imf_us_debt)

    # 8. BIS Total Credit to Private Non-Financial & Household Sectors (% of GDP, USA)
    bis_ws_tc, _ = bis.get_flow("WS_TC")
    us_priv_credit_map = _bis_us_credit_annual(bis_ws_tc, "P")
    us_hh_debt_map = _bis_us_credit_annual(bis_ws_tc, "H")

    # 9. OWID / WID US Top 1% Pre-Tax Income Share (un-extrapolated series)
    owid_top1_df, _ = owid.get_chart("income-share-top-1-before-tax-wid-extrapolations")
    owid_col = "share_top_1__welfare_type_before_tax__extrapolated_no"
    owid_us_top1 = owid_top1_df.loc[owid_top1_df["code"] == "USA"].set_index("year")[owid_col]
    us_top1_income_map = _series_to_year_map(owid_us_top1)

    # 10. Shiller S&P 500 CAPE (PE10 annual mean)
    shiller_df, _ = academic.get_shiller()
    sh_valid = shiller_df.dropna(subset=["PE10"])
    cape_map = _series_to_year_map(sh_valid.groupby(sh_valid["Date"].dt.year)["PE10"].mean())

    # 11. World Bank indicators (US domestic financial credit, World trade <=2024, World urban, World agri)
    wb_fin_df, _ = worldbank.get_indicator("FS.AST.PRVT.GD.ZS")
    wb_fin_us_map = _series_to_year_map(
        wb_fin_df.loc[wb_fin_df["iso3"] == "USA"].set_index("year")["value"]
    )

    # Clip World Bank NE.TRD.GNFS.ZS WLD at <= 2024 to avoid the 2025 missing-USA/JPN composition jump
    wb_trd_df, _ = worldbank.get_indicator("NE.TRD.GNFS.ZS")
    wb_trd_wld = wb_trd_df.loc[
        (wb_trd_df["iso3"] == "WLD") & (wb_trd_df["year"] <= 2024)
    ].set_index("year")["value"]
    wb_trade_wld_map = _series_to_year_map(wb_trd_wld)

    wb_urb_df, _ = worldbank.get_indicator("SP.URB.TOTL.IN.ZS")
    wb_urb_wld_map = _series_to_year_map(
        wb_urb_df.loc[wb_urb_df["iso3"] == "WLD"].set_index("year")["value"]
    )

    wb_agr_df, _ = worldbank.get_indicator("SL.AGR.EMPL.ZS")
    wb_agr_wld_map = _series_to_year_map(
        wb_agr_df.loc[wb_agr_df["iso3"] == "WLD"].set_index("year")["value"]
    )

    # 12. Ken French factors (compounded annual Mkt-RF for GFC/ZLB mean + 120-month rolling CAGRs)
    kf3_df, _ = academic.get_ken_french("ff3")
    kf3_valid = kf3_df.dropna(subset=["Mkt-RF"]).copy()
    kf3_valid["year"] = kf3_valid["date"].dt.year
    mkt_rf_annual_comp = kf3_valid.groupby("year")["Mkt-RF"].apply(
        lambda s: float((np.prod(1.0 + s.to_numpy(dtype=float) / 100.0) - 1.0) * 100.0)
    )
    mkt_rf_annual_map = _series_to_year_map(mkt_rf_annual_comp)
    kf_mkt_10yr_map = _ken_french_rolling_10yr_cagr("ff3", "Mkt-RF")
    kf_hml_10yr_map = _ken_french_rolling_10yr_cagr("ff3", "HML")
    kf_mom_10yr_map = _ken_french_rolling_10yr_cagr("mom", "Mom")

    # 13. JST Macrohistory R6 US real housing total return 10-yr rolling CAGR
    jst_df, _ = academic.get_jst()
    jst_us = jst_df.loc[jst_df["iso"] == "USA"].sort_values("year").set_index("year")
    jst_infl = jst_us["cpi"].pct_change()
    real_housing_factor = (1.0 + jst_us["housing_tr"]) / (1.0 + jst_infl)
    jst_housing_10yr = (
        real_housing_factor.rolling(window=10, min_periods=10).apply(np.prod, raw=True) ** 0.1
        - 1.0
    ) * 100.0
    jst_housing_10yr_map = _series_to_year_map(jst_housing_10yr)

    return {
        "cpi_yoy": cpi_yoy_map,
        "fedfunds": ff_map,
        "gdp_vol_pre": vol_pre,
        "gdp_vol_gm": vol_gm,
        "gdp_10yr": gdp_10yr_map,
        "rg_spread": rg_spread_map,
        "ophnfb_10yr": ophnfb_10yr_map,
        "labsh_us": labsh_map,
        "female_lfpr_us": female_lfpr_map,
        "male_lfpr_us": male_lfpr_map,
        "mfg_share_us": mfg_share_map,
        "wealth_top1_us": wealth_top1_map,
        "us_public_debt": us_debt_map,
        "us_priv_credit": us_priv_credit_map,
        "us_hh_debt": us_hh_debt_map,
        "us_top1_income": us_top1_income_map,
        "sp500_cape": cape_map,
        "wb_fin_us": wb_fin_us_map,
        "wb_trade_wld": wb_trade_wld_map,
        "wb_urb_wld": wb_urb_wld_map,
        "wb_agr_wld": wb_agr_wld_map,
        "mkt_rf_annual": mkt_rf_annual_map,
        "kf_mkt_10yr": kf_mkt_10yr_map,
        "kf_hml_10yr": kf_hml_10yr_map,
        "kf_mom_10yr": kf_mom_10yr_map,
        "jst_housing_10yr": jst_housing_10yr_map,
    }


# ---------------------------------------------------------------------------
# Public Synthesis Builder & Writer
# ---------------------------------------------------------------------------


def _build_theme_scorecard(
    replications: Sequence[ReplicationDetail],
) -> list[ThemeScorecardRow]:
    """Aggregate exact 9-theme replication verdicts dynamically in `CANONICAL_THEMES` order."""
    by_theme: dict[str, dict[str, int]] = {
        theme: {
            "confirmed": 0,
            "partial": 0,
            "regime_shifted": 0,
            "refuted": 0,
            "data_revised": 0,
        }
        for theme in config.CANONICAL_THEMES
    }
    verdict_field_map = {
        "Confirmed": "confirmed",
        "Partially Confirmed / Attenuated": "partial",
        "Regime Shifted / Evolved": "regime_shifted",
        "Refuted / Reversed": "refuted",
        "Data Revised / Method Contested": "data_revised",
    }
    for rep in replications:
        bucket = by_theme[rep.theme]
        bucket[verdict_field_map[rep.verdict]] += 1

    rows: list[ThemeScorecardRow] = []
    for theme in config.CANONICAL_THEMES:
        counts = by_theme[theme]
        total = sum(counts.values())
        rows.append(
            ThemeScorecardRow(
                theme=theme,
                total=total,
                confirmed=counts["confirmed"],
                partial=counts["partial"],
                regime_shifted=counts["regime_shifted"],
                refuted=counts["refuted"],
                data_revised=counts["data_revised"],
            )
        )
    return rows


def build_evolution(
    replications: Sequence[ReplicationDetail],
    *,
    corpus_path: Path | None = DEFAULT_CORPUS_PATH,
    generated_at: str | None = None,
) -> EvolutionData:
    """Synthesize and strictly validate `EvolutionData` from live cached data & 70 replications."""
    details = [ReplicationDetail.model_validate(item) for item in replications]
    if len(details) != len(config.STUDY_REGISTRY):
        raise ValueError(
            f"build_evolution requires all {len(config.STUDY_REGISTRY)} replications, got {len(details)}"
        )

    rep_by_slug: dict[str, ReplicationDetail] = {d.slug: d for d in details}
    if len(rep_by_slug) != len(details):
        raise ValueError("Duplicate replication slugs supplied to build_evolution")

    doi_to_paper_slug = _load_corpus_doi_to_slug(corpus_path)

    def _require_rep(slug: str) -> ReplicationDetail:
        if slug not in rep_by_slug:
            raise ValueError(f"Referenced replication slug not found in 70-study set: {slug!r}")
        return rep_by_slug[slug]

    def _resolve_featured_papers(rep_slugs: Sequence[str]) -> list[str]:
        if not doi_to_paper_slug:
            return []
        paper_slugs: list[str] = []
        seen: set[str] = set()
        for rslug in rep_slugs:
            doi = _require_rep(rslug).paper_doi.lower()
            pslug = doi_to_paper_slug.get(doi)
            if not pslug:
                raise ValueError(
                    f"Featured replication {rslug!r} DOI {doi!r} missing from corpus {corpus_path}"
                )
            if pslug not in seen:
                seen.add(pslug)
                paper_slugs.append(pslug)
        return paper_slugs

    macro = _compute_all_macro_series()
    cpi_yoy: dict[int, float] = macro["cpi_yoy"]  # type: ignore[assignment]
    fedfunds: dict[int, float] = macro["fedfunds"]  # type: ignore[assignment]
    gdp_vol_pre: float = macro["gdp_vol_pre"]  # type: ignore[assignment]
    gdp_vol_gm: float = macro["gdp_vol_gm"]  # type: ignore[assignment]
    gdp_10yr: dict[int, float] = macro["gdp_10yr"]  # type: ignore[assignment]
    rg_spread: dict[int, float] = macro["rg_spread"]  # type: ignore[assignment]
    ophnfb_10yr: dict[int, float] = macro["ophnfb_10yr"]  # type: ignore[assignment]
    labsh_us: dict[int, float] = macro["labsh_us"]  # type: ignore[assignment]
    female_lfpr_us: dict[int, float] = macro["female_lfpr_us"]  # type: ignore[assignment]
    male_lfpr_us: dict[int, float] = macro["male_lfpr_us"]  # type: ignore[assignment]
    mfg_share_us: dict[int, float] = macro["mfg_share_us"]  # type: ignore[assignment]
    wealth_top1_us: dict[int, float] = macro["wealth_top1_us"]  # type: ignore[assignment]
    us_public_debt: dict[int, float] = macro["us_public_debt"]  # type: ignore[assignment]
    us_priv_credit: dict[int, float] = macro["us_priv_credit"]  # type: ignore[assignment]
    us_hh_debt: dict[int, float] = macro["us_hh_debt"]  # type: ignore[assignment]
    us_top1_income: dict[int, float] = macro["us_top1_income"]  # type: ignore[assignment]
    sp500_cape: dict[int, float] = macro["sp500_cape"]  # type: ignore[assignment]
    wb_fin_us: dict[int, float] = macro["wb_fin_us"]  # type: ignore[assignment]
    wb_trade_wld: dict[int, float] = macro["wb_trade_wld"]  # type: ignore[assignment]
    wb_urb_wld: dict[int, float] = macro["wb_urb_wld"]  # type: ignore[assignment]
    wb_agr_wld: dict[int, float] = macro["wb_agr_wld"]  # type: ignore[assignment]
    mkt_rf_annual: dict[int, float] = macro["mkt_rf_annual"]  # type: ignore[assignment]
    kf_mkt_10yr: dict[int, float] = macro["kf_mkt_10yr"]  # type: ignore[assignment]
    kf_hml_10yr: dict[int, float] = macro["kf_hml_10yr"]  # type: ignore[assignment]
    kf_mom_10yr: dict[int, float] = macro["kf_mom_10yr"]  # type: ignore[assignment]
    jst_housing_10yr: dict[int, float] = macro["jst_housing_10yr"]  # type: ignore[assignment]

    # Regime summary means (100% live-computed from cached datasets)
    cpi_pre = _window_mean(cpi_yoy, 1950, 1983)
    ff_pre = _window_mean(fedfunds, 1954, 1983)
    debt_pre = _window_mean(us_public_debt, 1950, 1983)

    cpi_gm = _window_mean(cpi_yoy, 1984, 2007)
    ff_gm = _window_mean(fedfunds, 1984, 2007)
    cape_gm = _window_mean(sp500_cape, 1984, 2007)

    cpi_gfc = _window_mean(cpi_yoy, 2008, 2019)
    ff_gfc = _window_mean(fedfunds, 2008, 2019)
    debt_gfc = _window_mean(us_public_debt, 2008, 2019)
    erp_gfc = _window_mean(mkt_rf_annual, 2008, 2019)

    cpi_post = _window_mean(cpi_yoy, 2020, 2026)
    ff_post = _window_mean(fedfunds, 2020, 2026)
    debt_post = _window_mean(us_public_debt, 2020, 2024)
    rg_post = _window_mean(rg_spread, 2020, 2026)

    # -----------------------------------------------------------------------
    # 1. Exact 4 Canonical Macro Regimes (1950–2026, contiguous)
    # -----------------------------------------------------------------------
    regimes: list[MacroRegime] = [
        MacroRegime(
            id="pre-1980",
            label="Pre-1980 Stagflation",
            years=f"1950{_EN_DASH}1983",
            start_year=1950,
            end_year=1983,
            editorial_thesis=(
                f"Post-war expansion gave way to the 1970s stagflation shock as US CPI inflation "
                f"averaged {_fmt_num(cpi_pre, 1)}% and peaked at {_fmt_num(cpi_yoy[1980], 1)}% in "
                f"1980, whilst quarterly annualised real GDP volatility stood at "
                f"{_fmt_num(gdp_vol_pre, 1)} percentage points. General government debt declined "
                f"towards a post-war trough of {_fmt_num(us_public_debt[1981], 1)}% of GDP in 1981 "
                f"as Paul Volcker raised the federal funds rate to an annual peak of "
                f"{_fmt_num(fedfunds[1981], 1)}% to re-anchor inflation expectations."
            ),
            key_stats=[
                RegimeKeyStat(label="Mean US CPI inflation", value=_fmt_num(cpi_pre, 1), unit="%"),
                RegimeKeyStat(
                    label="US GDP growth volatility", value=_fmt_num(gdp_vol_pre, 1), unit="pp"
                ),
                RegimeKeyStat(label="Mean federal funds rate", value=_fmt_num(ff_pre, 1), unit="%"),
                RegimeKeyStat(
                    label="Mean US public debt", value=_fmt_num(debt_pre, 1), unit="% of GDP"
                ),
            ],
            featured_replication_slugs=list(_REGIME_FEATURED_REPS["pre-1980"]),
            featured_paper_slugs=_resolve_featured_papers(_REGIME_FEATURED_REPS["pre-1980"]),
        ),
        MacroRegime(
            id="great-moderation",
            label="Great Moderation",
            years=f"1984{_EN_DASH}2007",
            start_year=1984,
            end_year=2007,
            editorial_thesis=(
                f"Credible inflation targeting and structural change halved quarterly US real GDP "
                f"volatility from {_fmt_num(gdp_vol_pre, 1)} to {_fmt_num(gdp_vol_gm, 1)} "
                f"percentage points, whilst average US CPI inflation moderated to "
                f"{_fmt_num(cpi_gm, 1)}% and the federal funds rate averaged {_fmt_num(ff_gm, 1)}%. "
                f"Beneath macroeconomic stability, financialisation accelerated: the S&P 500 CAPE "
                f"multiple averaged {_fmt_num(cape_gm, 1)}{_TIMES} (peaking at "
                f"{_fmt_num(sp500_cape[1999], 1)}{_TIMES} in 1999) as private non-financial credit "
                f"climbed towards its pre-crisis peak."
            ),
            key_stats=[
                RegimeKeyStat(label="Mean US CPI inflation", value=_fmt_num(cpi_gm, 1), unit="%"),
                RegimeKeyStat(
                    label="US GDP growth volatility", value=_fmt_num(gdp_vol_gm, 1), unit="pp"
                ),
                RegimeKeyStat(label="Mean federal funds rate", value=_fmt_num(ff_gm, 1), unit="%"),
                RegimeKeyStat(
                    label="Mean S&P 500 CAPE", value=_fmt_num(cape_gm, 1), unit=_TIMES
                ),
            ],
            featured_replication_slugs=list(_REGIME_FEATURED_REPS["great-moderation"]),
            featured_paper_slugs=_resolve_featured_papers(_REGIME_FEATURED_REPS["great-moderation"]),
        ),
        MacroRegime(
            id="gfc-zlb",
            label="GFC & Zero Lower Bound",
            years=f"2008{_EN_DASH}2019",
            start_year=2008,
            end_year=2019,
            editorial_thesis=(
                f"The 2008 Global Financial Crisis broke the credit super-cycle as US private credit "
                f"peaked at {_fmt_num(us_priv_credit[2008], 1)}% of GDP, pushing annual CPI "
                f"inflation to {_fmt_num(cpi_yoy[2009], 1)}% in 2009 and keeping the federal funds "
                f"rate at a {_fmt_num(ff_gfc, 1)}% mean across the era. Secular stagnation and "
                f"unconventional monetary policy coincided with general government debt averaging "
                f"{_fmt_num(debt_gfc, 1)}% of GDP alongside an annualised US equity risk premium "
                f"of {_fmt_num(erp_gfc, 1)}%."
            ),
            key_stats=[
                RegimeKeyStat(label="Mean US CPI inflation", value=_fmt_num(cpi_gfc, 1), unit="%"),
                RegimeKeyStat(label="Mean federal funds rate", value=_fmt_num(ff_gfc, 1), unit="%"),
                RegimeKeyStat(
                    label="Mean US public debt", value=_fmt_num(debt_gfc, 1), unit="% of GDP"
                ),
                RegimeKeyStat(
                    label="Mean equity risk premium", value=_fmt_num(erp_gfc, 1), unit="%/yr"
                ),
            ],
            featured_replication_slugs=list(_REGIME_FEATURED_REPS["gfc-zlb"]),
            featured_paper_slugs=_resolve_featured_papers(_REGIME_FEATURED_REPS["gfc-zlb"]),
        ),
        MacroRegime(
            id="post-covid",
            label="Post-COVID 2020s",
            years=f"2020{_EN_DASH}2026",
            start_year=2020,
            end_year=2026,
            editorial_thesis=(
                f"Pandemic fiscal expansion and supply shocks lifted US general government debt to "
                f"a {_fmt_num(us_public_debt[2020], 1)}% of GDP peak in 2020 (averaging "
                f"{_fmt_num(debt_post, 1)}% over 2020{_EN_DASH}2024) and pushed CPI inflation to "
                f"{_fmt_num(cpi_yoy[2022], 1)}% in 2022 before disinflation brought the "
                f"2020{_EN_DASH}2026 mean to {_fmt_num(cpi_post, 1)}% (incorporating year-to-date "
                f"2026 releases). Rapid tightening lifted the federal funds rate to a "
                f"{_fmt_num(fedfunds[2024], 1)}% annual average in 2024, yet nominal growth kept "
                f"the 2020{_EN_DASH}2026 US interest-growth spread (r {_MINUS} g) at "
                f"{_fmt_num(rg_post, 1)} percentage points."
            ),
            key_stats=[
                RegimeKeyStat(label="Mean US CPI inflation", value=_fmt_num(cpi_post, 1), unit="%"),
                RegimeKeyStat(
                    label="Mean federal funds rate", value=_fmt_num(ff_post, 1), unit="%"
                ),
                RegimeKeyStat(
                    label="Mean US public debt", value=_fmt_num(debt_post, 1), unit="% of GDP"
                ),
                RegimeKeyStat(
                    label=f"Mean US r {_MINUS} g spread", value=_fmt_num(rg_post, 1), unit="pp"
                ),
            ],
            featured_replication_slugs=list(_REGIME_FEATURED_REPS["post-covid"]),
            featured_paper_slugs=_resolve_featured_papers(_REGIME_FEATURED_REPS["post-covid"]),
        ),
    ]

    # -----------------------------------------------------------------------
    # 2. Exact 6 Single-Source Parallel Bands (`1950–2026`, 77 annual points)
    # -----------------------------------------------------------------------
    band_specs: list[
        tuple[str, str, str, str, str, Mapping[int, float], tuple[tuple[int, str], ...]]
    ] = [
        (
            "us-cpi-inflation",
            "US CPI inflation",
            "%",
            "FRED (CPIAUCSL)",
            "rep-10-phillips-curve-inflation-unemployment",
            cpi_yoy,
            (
                (1980, "Volcker peak {v}%"),
                (2009, "2009 CPI {v}%"),
                (2022, "Post-COVID {v}%"),
            ),
        ),
        (
            "us-fed-funds",
            "US federal funds rate",
            "%",
            "FRED (FEDFUNDS)",
            "rep-12-taylor-rule-monetary-policy",
            fedfunds,
            (
                (1981, "Volcker peak {v}%"),
                (2014, "Zero lower bound {v}%"),
                (2024, "2024 peak {v}%"),
            ),
        ),
        (
            "us-public-debt",
            "US general government debt",
            "% of GDP",
            "IMF Global Debt (GG_DEBT_GDP)",
            "rep-19-reinhart-rogoff-debt-growth-threshold",
            us_public_debt,
            (
                (1981, "Post-war low {v}%"),
                (2020, "COVID peak {v}%"),
            ),
        ),
        (
            "us-private-credit",
            "US private non-financial credit",
            "% of GDP",
            "BIS Total Credit (WS_TC)",
            "rep-34-schularick-taylor-credit-booms",
            us_priv_credit,
            (
                (1951, "Post-war base {v}%"),
                (2008, "GFC peak {v}%"),
                (2026, "2026 ratio {v}%"),
            ),
        ),
        (
            "us-top1-income",
            "US top 1% pre-tax income share",
            "%",
            "OWID / WID (Top 1% share)",
            "rep-27-piketty-saez-top-income-shares",
            us_top1_income,
            (
                (1978, "Compression low {v}%"),
                (2022, "Modern high {v}%"),
            ),
        ),
        (
            "sp500-cape",
            "S&P 500 CAPE valuation ratio",
            _TIMES,
            "Shiller (PE10)",
            "rep-44-campbell-shiller-cape-return-predictability",
            sp500_cape,
            (
                (1982, f"Stagflation low {{v}}{_TIMES}"),
                (1999, f"Dot-com peak {{v}}{_TIMES}"),
                (2026, f"2026 ratio {{v}}{_TIMES}"),
            ),
        ),
    ]

    parallel_bands: list[ParallelBand] = []
    for bid, title, unit, prov_attr, linked_slug, year_map, c_specs in band_specs:
        _require_rep(linked_slug)
        if len(title) > 48:
            raise ValueError(f"ParallelBand title exceeds 48 chars: {title!r}")
        if len(prov_attr) > 36:
            raise ValueError(f"ParallelBand provider_attribution exceeds 36 chars: {prov_attr!r}")
        pts = _build_year_points(year_map)
        callouts = _pin_callouts(pts, c_specs)
        parallel_bands.append(
            ParallelBand(
                id=bid,
                title=title,
                unit=unit,
                provider_attribution=prov_attr,
                linked_replication_slug=linked_slug,
                points=pts,
                callouts=callouts,
            )
        )

    # -----------------------------------------------------------------------
    # 3. Exact 3 Constant-Scale Small Multiples Groups (2x3 = 18 Unique Panels)
    # -----------------------------------------------------------------------
    group_specs: list[
        tuple[
            str,
            str,
            str,
            str,
            tuple[float, float],
            tuple[tuple[str, str, Mapping[int, float]], ...],
        ]
    ] = [
        (
            "balance-sheet-gdp-shares",
            "Balance-sheet leverage and structural shares of GDP",
            f"Six flagship macroeconomic ratios on a locked 0{_EN_DASH}240% of GDP vertical scale, 1950{_EN_DASH}2026",
            "% of GDP",
            (0.0, 240.0),
            (
                ("US public debt", "rep-19-reinhart-rogoff-debt-growth-threshold", us_public_debt),
                ("US private credit", "rep-34-schularick-taylor-credit-booms", us_priv_credit),
                ("US household debt", "rep-36-mian-sufi-verner-household-debt", us_hh_debt),
                (
                    "US domestic financial credit",
                    "rep-08-king-levine-finance-growth-nexus",
                    wb_fin_us,
                ),
                (
                    "US labour share of GDP",
                    "rep-28-karabarbounis-neiman-labour-share",
                    labsh_us,
                ),
                (
                    "World trade openness",
                    "rep-60-frankel-romer-trade-causes-growth",
                    wb_trade_wld,
                ),
            ),
        ),
        (
            "rolling-10yr-returns-growth",
            "Rolling 10-year asset premia versus real economic growth",
            f"Trailing 10-year annualised compound rates on a locked {_MINUS}10 to +20%/yr scale, 1950{_EN_DASH}2026",
            "%/yr",
            (-10.0, 20.0),
            (
                (
                    "US equity risk premium",
                    "rep-42-mehra-prescott-equity-premium-puzzle",
                    kf_mkt_10yr,
                ),
                (
                    "Value factor (HML)",
                    "rep-45-fama-french-size-value-factors",
                    kf_hml_10yr,
                ),
                (
                    "Momentum factor (UMD)",
                    "rep-46-jegadeesh-titman-momentum-factor",
                    kf_mom_10yr,
                ),
                (
                    "US real housing return",
                    "rep-48-jorda-rate-of-return-on-everything",
                    jst_housing_10yr,
                ),
                (
                    "US real GDP growth",
                    "rep-16-stock-watson-great-moderation",
                    gdp_10yr,
                ),
                (
                    "US labour productivity",
                    "rep-09-fernald-gordon-productivity-slowdown",
                    ophnfb_10yr,
                ),
            ),
        ),
        (
            "labour-demographic-shares",
            "Labour participation, deindustrialisation and urban transition",
            f"Six secular workforce and structural shares on a locked 0{_EN_DASH}100% vertical scale, 1950{_EN_DASH}2026",
            "%",
            (0.0, 100.0),
            (
                (
                    "US female participation",
                    "rep-52-goldin-female-labour-force-participation",
                    female_lfpr_us,
                ),
                (
                    "US male participation",
                    "rep-56-abraham-kearney-male-participation-decline",
                    male_lfpr_us,
                ),
                (
                    "US manufacturing job share",
                    "rep-61-autor-dorn-hanson-china-syndrome",
                    mfg_share_us,
                ),
                (
                    "World urban population",
                    "rep-69-henderson-lucas-urbanisation-growth",
                    wb_urb_wld,
                ),
                (
                    "World agriculture job share",
                    "rep-67-herrendorf-structural-transformation",
                    wb_agr_wld,
                ),
                (
                    "US top 1% wealth share",
                    "rep-33-saez-zucman-us-wealth-inequality",
                    wealth_top1_us,
                ),
            ),
        ),
    ]

    small_multiples: list[SmallMultipleGroup] = []
    for gid, title, subtitle, y_unit, shared_domain, panel_defs in group_specs:
        lo, hi = shared_domain
        seen_panel_slugs: set[str] = set()
        panels: list[SmallMultiplePanel] = []
        for label, linked_slug, year_map in panel_defs:
            if len(label) > 40:
                raise ValueError(f"SmallMultiplePanel label exceeds 40 chars: {label!r}")
            if linked_slug in seen_panel_slugs:
                raise ValueError(
                    f"Duplicate linked_replication_slug {linked_slug!r} in group {gid!r}"
                )
            seen_panel_slugs.add(linked_slug)
            rep = _require_rep(linked_slug)
            pts = _build_year_points(year_map)
            finite_vals = [pt.value for pt in pts if pt.value is not None]
            if not finite_vals:
                raise ValueError(f"Panel {label!r} in group {gid!r} produced zero finite values")
            pmin, pmax = min(finite_vals), max(finite_vals)
            if pmin < lo or pmax > hi:
                raise ValueError(
                    f"Panel {label!r} values [{pmin}, {pmax}] breach locked shared_domain "
                    f"[{lo}, {hi}] in group {gid!r}"
                )
            panels.append(
                SmallMultiplePanel(
                    label=label,
                    verdict=rep.verdict,
                    linked_replication_slug=linked_slug,
                    points=pts,
                )
            )
        small_multiples.append(
            SmallMultipleGroup(
                id=gid,
                title=title,
                subtitle=subtitle,
                y_unit=y_unit,
                shared_domain=shared_domain,
                panels=panels,
            )
        )

    # -----------------------------------------------------------------------
    # 4. Dynamic 9-Theme Scorecard & Deterministic Timestamp
    # -----------------------------------------------------------------------
    theme_scorecard = _build_theme_scorecard(details)
    if sum(row.total for row in theme_scorecard) != len(details):
        raise ValueError("Theme scorecard total does not match replication count")

    resolved_generated_at = (
        generated_at
        if generated_at is not None
        else max(ds.fetched_at for d in details for ds in d.data_sources)
    )

    return EvolutionData.model_validate(
        {
            "generated_at": resolved_generated_at,
            "regimes": regimes,
            "parallel_bands": parallel_bands,
            "small_multiples": small_multiples,
            "theme_scorecard": theme_scorecard,
        }
    )


def write_evolution(
    replications: Sequence[ReplicationDetail],
    *,
    out_path: Path | None = None,
    corpus_path: Path | None = DEFAULT_CORPUS_PATH,
    generated_at: str | None = None,
) -> tuple[EvolutionData, Path]:
    """Build, validate, and atomically write `evolution.json`."""
    target = Path(out_path) if out_path is not None else DEFAULT_GENERATED_DIR / "evolution.json"
    evo = build_evolution(
        replications,
        corpus_path=corpus_path,
        generated_at=generated_at,
    )
    payload = schemas.dump_strict_json(evo, indent=2) + "\n"
    atomic_write_text(target, payload)
    return evo, target


def _load_details_from_generated_dir(generated_dir: Path) -> list[ReplicationDetail]:
    rep_dir = generated_dir / "replications"
    if not rep_dir.is_dir():
        raise FileNotFoundError(f"Replications directory does not exist: {rep_dir}")
    details: list[ReplicationDetail] = []
    for rep_id in sorted(config.STUDY_REGISTRY.keys(), key=lambda r: int(r.split("-")[1])):
        slug = config.STUDY_REGISTRY[rep_id].slug
        path = rep_dir / f"{slug}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing replication artifact for {rep_id}: {path}")
        details.append(ReplicationDetail.model_validate_json(path.read_text(encoding="utf-8")))
    return details


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build data/generated/evolution.json from cached macro data and 70 replications."
    )
    parser.add_argument(
        "--generated-dir",
        type=Path,
        default=DEFAULT_GENERATED_DIR,
        help="Generated data directory containing replications/<slug>.json (default: data/generated)",
    )
    parser.add_argument(
        "--corpus-path",
        type=str,
        default=str(DEFAULT_CORPUS_PATH),
        help="Read-only path to corpus_1000.json for featured_paper_slugs resolution, or 'none'",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for evolution.json (default: <generated-dir>/evolution.json)",
    )
    args = parser.parse_args(argv)

    generated_dir = Path(args.generated_dir)
    out_path = Path(args.out) if args.out is not None else generated_dir / "evolution.json"
    corpus_path: Path | None = (
        None if str(args.corpus_path).strip().lower() == "none" else Path(args.corpus_path)
    )

    try:
        details = _load_details_from_generated_dir(generated_dir)
        evo, written = write_evolution(
            details,
            out_path=out_path,
            corpus_path=corpus_path,
        )
    except Exception as exc:
        print(f"BUILD EVOLUTION FAILED: {exc}", file=sys.stderr)
        return 1

    total_panels = sum(len(g.panels) for g in evo.small_multiples)
    print(
        f"EVOLUTION BUILT: {written} "
        f"(regimes={len(evo.regimes)}, bands={len(evo.parallel_bands)}, "
        f"groups={len(evo.small_multiples)}, panels={total_panels}, "
        f"scorecard_total={sum(r.total for r in evo.theme_scorecard)})"
    )
    return 0


__all__ = [
    "CANONICAL_YEARS",
    "DEFAULT_CORPUS_PATH",
    "DEFAULT_GENERATED_DIR",
    "END_YEAR",
    "START_YEAR",
    "build_evolution",
    "main",
    "write_evolution",
]

if __name__ == "__main__":
    raise SystemExit(main())
