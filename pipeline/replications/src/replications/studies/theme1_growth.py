"""Theme 1 Empirical Replications — Growth, Convergence & Institutions (`REP-01`..`REP-09`).

All 9 flagship studies execute strictly offline against the frozen M3.1 raw macro
cache (`ECON_CANON_OFFLINE=1`) using genuine econometric estimators from
`replications.stats` and deterministic classification via `stats.classify_verdict`.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scipy_stats

from replications import config, schemas, stats
from replications.providers import fred, owid, worldbank
from replications.schemas import (
    ChartCallout,
    ChartPoint,
    ChartSeries,
    ChartSpec,
    DataSourceRecord,
    PeriodStats,
    RegimeMarker,
    ReplicationDetail,
    ReplicationStatistics,
    ReplicationVerdict,
    SparklinePoint,
    StructuralBreakTest,
)

DEFAULT_OUTPUT_DIR: Path = config.REPO_ROOT / "data" / "generated" / "replications"

# MRW (1992, Section II) major hydrocarbon-rent states excluded from non-oil sample
_MRW_OIL_ISOS: frozenset[str] = frozenset(
    {
        "KWT",
        "QAT",
        "ARE",
        "SAU",
        "BHR",
        "OMN",
        "BRN",
        "GAB",
        "IRQ",
        "IRN",
        "LBY",
        "VEN",
        "GNQ",
        "AGO",
        "NGA",
    }
)

# Frontier OECD-17 economies for Jones (1995) scale-effects & Fernald/Gordon checks
_OECD_17_ISOS: tuple[str, ...] = (
    "USA",
    "DEU",
    "GBR",
    "JPN",
    "FRA",
    "ITA",
    "CAN",
    "AUS",
    "NLD",
    "SWE",
    "CHE",
    "BEL",
    "ESP",
    "AUT",
    "DNK",
    "FIN",
    "NOR",
)


# ---------------------------------------------------------------------------
# Internal Helpers (Zero Side Effects, Strict Schema & Atomic Write Hygiene)
# ---------------------------------------------------------------------------


def _clip_p(p: float | None) -> float | None:
    if p is None:
        return None
    val = float(p)
    if not math.isfinite(val):
        return None
    return float(min(1.0, max(0.0, val)))


_ASCII_MINUS_RE = re.compile(r"(?<![A-Za-z0-9/])-(?=\d)")


def _unicode_minus(text: str) -> str:
    """Convert numeric ASCII hyphens to true Unicode minus (U+2212) while keeping dates/IDs."""
    return _ASCII_MINUS_RE.sub("\u2212", text)


def _fmt_num(val: float, decimals: int = 2, signed: bool = False, suffix: str = "") -> str:
    clean = 0.0 if abs(round(float(val), decimals)) == 0.0 else float(val)
    raw = f"{clean:+.{decimals}f}" if signed else f"{clean:.{decimals}f}"
    return f"{raw.replace('-', '\u2212')}{suffix}"


def _pt_y(points: Sequence[ChartPoint], x: str) -> float:
    """Return exact rounded finite ChartPoint.y matching x so callouts land with zero error."""
    for pt in points:
        if pt.x == x and pt.y is not None:
            return float(pt.y)
    raise ValueError(f"No finite plotted point found for callout x={x!r}")


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _clean_float(val: Any, decimals: int | None = None) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return round(fval, decimals) if decimals is not None else fval


def _delta_metrics(orig_est: float, mod_est: float) -> tuple[float, float | None]:
    delta_abs = float(mod_est - orig_est)
    if abs(orig_est) > 1e-9:
        delta_pct: float | None = float((delta_abs / abs(orig_est)) * 100.0)
    else:
        delta_pct = None
    return delta_abs, delta_pct


def _build_detail(
    *,
    rep_id: str,
    original_window: str,
    modern_window: str,
    metric_name: str,
    metric_unit: str,
    orig_stats: PeriodStats,
    mod_stats: PeriodStats,
    break_test: StructuralBreakTest,
    verdict: ReplicationVerdict,
    verdict_rationale: str,
    headline_takeaway: str,
    methodology_summary: str,
    evolution_narrative: str,
    chart_spec: ChartSpec,
    sparkline_points: Sequence[dict[str, Any]],
    data_sources: Sequence[DataSourceRecord],
) -> ReplicationDetail:
    meta = config.STUDY_REGISTRY[rep_id]
    if orig_stats.window != original_window or mod_stats.window != modern_window:
        raise ValueError(
            f"{rep_id}: top-level windows ({original_window!r}, {modern_window!r}) must match "
            f"statistics windows ({orig_stats.window!r}, {mod_stats.window!r})"
        )

    sources_list = list(data_sources)
    providers = list(dict.fromkeys(ds.provider for ds in sources_list))
    series_ids = list(dict.fromkeys(f"{ds.provider}:{ds.series_id}" for ds in sources_list))
    data_as_of = max(ds.fetched_at[:10] for ds in sources_list)

    orig_est = float(orig_stats.estimate)
    mod_est = float(mod_stats.estimate)
    delta_abs, delta_pct = _delta_metrics(orig_est, mod_est)

    sparkline = [
        SparklinePoint(x=str(pt["x"]), y=round(float(pt["y"]), 4))
        for pt in sparkline_points
    ]

    norm_chart_spec = chart_spec.model_copy(
        update={
            "regime_markers": [
                m.model_copy(update={"label": _unicode_minus(m.label)})
                for m in chart_spec.regime_markers
            ],
            "callouts": [
                c.model_copy(
                    update={
                        "title": _unicode_minus(c.title),
                        "subtitle": _unicode_minus(c.subtitle),
                    }
                )
                for c in chart_spec.callouts
            ],
        }
    )

    return ReplicationDetail.model_validate(
        {
            "id": meta.id,
            "slug": meta.slug,
            "title": meta.title,
            "paper_title": meta.paper_title,
            "paper_authors": meta.paper_authors,
            "paper_year": meta.paper_year,
            "paper_doi": meta.paper_doi,
            "paper_slug": None,
            "theme": meta.theme,
            "replication_scope": meta.replication_scope,
            "providers": providers,
            "series_ids": series_ids,
            "original_window": original_window,
            "modern_window": modern_window,
            "metric_name": metric_name,
            "metric_unit": metric_unit,
            "original_estimate": orig_est,
            "modern_estimate": mod_est,
            "delta_abs": delta_abs,
            "delta_pct": delta_pct,
            "p_value_modern": mod_stats.p_value,
            "verdict": verdict,
            "verdict_rationale": _unicode_minus(verdict_rationale),
            "headline_takeaway": _unicode_minus(headline_takeaway),
            "sparkline": sparkline,
            "data_as_of": data_as_of,
            "original_claim": meta.original_claim,
            "methodology_summary": _unicode_minus(methodology_summary),
            "scope_caveat": meta.scope_caveat,
            "statistics": ReplicationStatistics(
                original=orig_stats,
                modern=mod_stats,
                structural_break_test=break_test,
            ),
            "chart_spec": norm_chart_spec,
            "evolution_narrative": _unicode_minus(evolution_narrative),
            "data_sources": sources_list,
        }
    )


def _atomic_write_detail(detail: ReplicationDetail, out_dir: Path) -> Path:
    validated = ReplicationDetail.model_validate(detail)
    payload = schemas.dump_strict_json(validated, indent=2) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    target_path = out_dir / f"{validated.slug}.json"
    tmp_path = out_dir / f".{validated.slug}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return target_path


def _solow_tfp_share_stats(
    g_y: np.ndarray, g_a: np.ndarray
) -> dict[str, float]:
    """Compute cumulative log-growth TFP share (%) and Delta-method SE/p-value."""
    n = len(g_y)
    mean_y = float(np.mean(g_y))
    mean_a = float(np.mean(g_a))
    share = 100.0 * mean_a / mean_y
    cov_mat = np.cov(g_a, g_y, ddof=1) / float(n)
    var_a = float(cov_mat[0, 0])
    var_y = float(cov_mat[1, 1])
    cov_ay = float(cov_mat[0, 1])
    var_share = (
        var_a / (mean_y**2)
        + (mean_a**2) * var_y / (mean_y**4)
        - 2.0 * mean_a * cov_ay / (mean_y**3)
    )
    se = 100.0 * math.sqrt(max(0.0, var_share))
    t_stat = share / se if se > 0.0 else math.inf
    p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n - 1)) if math.isfinite(t_stat) else 0.0
    return {
        "share": share,
        "se": se,
        "p_value": float(min(1.0, max(0.0, p_val))),
        "g_y": mean_y,
        "g_a": mean_a,
        "g_cap": mean_y - mean_a,
        "n": float(n),
    }


def _pim_capital_series(
    inv_annual: pd.Series, delta: float = 0.06, g0: float = 0.03
) -> pd.Series:
    """Perpetual Inventory Method real capital stock K_t = (1 - delta) K_{t-1} + I_t."""
    inv_clean = inv_annual.dropna().sort_index()
    vals = inv_clean.to_numpy(dtype=float)
    k = np.empty(len(vals), dtype=float)
    k[0] = vals[0] / (g0 + delta)
    for idx in range(1, len(vals)):
        k[idx] = (1.0 - delta) * k[idx - 1] + vals[idx]
    return pd.Series(k, index=inv_clean.index, name="K_pim")


def _olkin_finn_r2_se(r2: float, n: int, k: int) -> float:
    """Asymptotic Olkin-Finn (1995) standard error of OLS R-squared."""
    num = 4.0 * r2 * ((1.0 - r2) ** 2) * ((n - k - 1) ** 2)
    den = (n**2 - 1.0) * (n + 3.0)
    return math.sqrt(max(0.0, num / den))


def _model_f_pvalue(r2: float, n: int, k: int) -> float:
    if r2 >= 1.0:
        return 0.0
    f_stat = (r2 / float(k)) / ((1.0 - r2) / float(n - k - 1))
    return float(min(1.0, max(0.0, scipy_stats.f.sf(f_stat, dfn=k, dfd=n - k - 1))))


def _wb_period_mean(
    df: pd.DataFrame, start_yr: int, end_yr: int, col: str = "value"
) -> pd.Series:
    sub = df.loc[(df["year"] >= start_yr) & (df["year"] <= end_yr) & df[col].notna()]
    return sub.groupby("iso3")[col].mean()


def _wb_year_slice(df: pd.DataFrame, year: int, col: str = "value") -> pd.Series:
    sub = df.loc[(df["year"] == year) & df[col].notna()]
    return sub.set_index("iso3")[col]


# ---------------------------------------------------------------------------
# REP-01 — Solow (1957): TFP Share of US Labour Productivity Growth
# ---------------------------------------------------------------------------


def run_rep_01() -> ReplicationDetail:
    owid_raw, owid_meta = owid.get_chart("capital-intensity-vs-labor-productivity")
    gdpc1, gdpc1_meta = fred.get_series("GDPC1")
    gpdic1, gpdic1_meta = fred.get_series("GPDIC1")
    ophnfb, ophnfb_meta = fred.get_series("OPHNFB")
    pwt_us, pwt_us_meta = fred.get_series("RTFPNAUSA632NRUG")

    # 1. Original 1910–1949 window via OWID Bergeaud-Cette-Lecat (USA)
    owid_usa = owid.filter_countries_only(owid_raw)
    owid_usa = owid_usa.loc[owid_usa["code"] == "USA"].sort_values("year").copy()
    k_col = "capital_intensity__bergeaud__cette__and_lecat__2016"
    y_col = "labor_productivity__bergeaud__cette__and_lecat__2016"
    owid_usa = owid_usa.loc[owid_usa[k_col].notna() & owid_usa[y_col].notna()].copy()
    owid_usa = owid_usa.loc[(owid_usa[k_col] > 0) & (owid_usa[y_col] > 0)].copy()
    owid_usa["year_diff"] = owid_usa["year"].diff()
    owid_usa["g_y"] = 100.0 * np.log(owid_usa[y_col]).diff()
    owid_usa["g_k"] = 100.0 * np.log(owid_usa[k_col]).diff()
    owid_usa.loc[owid_usa["year_diff"] != 1, ["g_y", "g_k"]] = np.nan
    owid_usa["g_a"] = owid_usa["g_y"] - (1.0 / 3.0) * owid_usa["g_k"]
    owid_ts = owid_usa.set_index("year")[["g_y", "g_k", "g_a"]].dropna()

    orig_df = owid_ts.loc[(owid_ts.index >= 1910) & (owid_ts.index <= 1949)]
    orig_res = _solow_tfp_share_stats(
        orig_df["g_y"].to_numpy(dtype=float),
        orig_df["g_a"].to_numpy(dtype=float),
    )

    owid_50_73 = owid_ts.loc[(owid_ts.index >= 1950) & (owid_ts.index <= 1973)]
    owid_95_15 = owid_ts.loc[(owid_ts.index >= 1995) & (owid_ts.index <= 2015)]

    # 2. Modern 1995–2026 window via FRED annualised PIM (alpha = 1/3, delta = 0.06)
    gdp_a = gdpc1.resample("YE").mean()
    gdp_a.index = gdp_a.index.year
    inv_a = gpdic1.resample("YE").mean()
    inv_a.index = inv_a.index.year
    oph_a = ophnfb.resample("YE").mean()
    oph_a.index = oph_a.index.year

    fred_df = pd.concat(
        [gdp_a.rename("gdp"), inv_a.rename("inv"), oph_a.rename("oph")],
        axis=1,
        sort=True,
    ).dropna()

    def _pim_growth_frame(delta_val: float) -> pd.DataFrame:
        k_stock = _pim_capital_series(fred_df["inv"], delta=delta_val, g0=0.03)
        k_per_hr = k_stock * fred_df["oph"] / fred_df["gdp"]
        out = pd.DataFrame(index=fred_df.index)
        out["g_y"] = 100.0 * np.log(fred_df["oph"]).diff()
        out["g_k"] = 100.0 * np.log(k_per_hr).diff()
        out["g_a"] = out["g_y"] - (1.0 / 3.0) * out["g_k"]
        return out.dropna()

    pim_06 = _pim_growth_frame(0.06)
    pim_05 = _pim_growth_frame(0.05)
    pim_08 = _pim_growth_frame(0.08)

    mod_df = pim_06.loc[(pim_06.index >= 1995) & (pim_06.index <= 2026)]
    mod_res = _solow_tfp_share_stats(
        mod_df["g_y"].to_numpy(dtype=float),
        mod_df["g_a"].to_numpy(dtype=float),
    )

    mod_05 = pim_05.loc[(pim_05.index >= 1995) & (pim_05.index <= 2026)]
    mod_08 = pim_08.loc[(pim_08.index >= 1995) & (pim_08.index <= 2026)]
    share_d05 = 100.0 * float(mod_05["g_a"].mean() / mod_05["g_y"].mean())
    share_d08 = 100.0 * float(mod_08["g_a"].mean() / mod_08["g_y"].mean())

    # 3. Quality-adjusted PWT TFP cross-check (ends 2023)
    pwt_a = pwt_us.dropna().copy()
    pwt_a.index = pwt_a.index.year
    pwt_g = (100.0 * np.log(pwt_a).diff()).dropna()
    pwt_55_73 = pwt_g.loc[(pwt_g.index >= 1955) & (pwt_g.index <= 1973)]
    oph_55_73 = pim_06.loc[(pim_06.index >= 1955) & (pim_06.index <= 1973), "g_y"]
    pwt_95_23 = pwt_g.loc[(pwt_g.index >= 1995) & (pwt_g.index <= 2023)]
    oph_95_23 = pim_06.loc[(pim_06.index >= 1995) & (pim_06.index <= 2023), "g_y"]
    pwt_share_55_73 = 100.0 * float(pwt_55_73.mean() / oph_55_73.mean())
    pwt_share_95_23 = 100.0 * float(pwt_95_23.mean() / oph_95_23.mean())

    # Overlap validation correlation (1955–2015)
    ov_idx = owid_ts.index.intersection(pim_06.index)
    ov_idx = ov_idx[(ov_idx >= 1955) & (ov_idx <= 2015)]
    pim_owid_corr = float(
        np.corrcoef(owid_ts.loc[ov_idx, "g_a"], pim_06.loc[ov_idx, "g_a"])[0, 1]
    )

    brk = stats.chow_welch_break_test(
        orig_res["share"],
        orig_res["se"],
        int(orig_res["n"]),
        mod_res["share"],
        mod_res["se"],
        int(mod_res["n"]),
        break_year=1995,
    )
    verdict = stats.classify_verdict(
        orig_res["share"],
        mod_res["share"],
        mod_res["p_value"],
        brk["p_value"],
    )

    # 4. Spliced 10-year rolling series 1919..2026 (PWT strictly None for 1919..1963 & 2024..2026)
    spliced_a = pd.concat(
        [
            owid_ts.loc[(owid_ts.index >= 1910) & (owid_ts.index <= 1954), "g_a"],
            pim_06.loc[(pim_06.index >= 1955) & (pim_06.index <= 2026), "g_a"],
        ]
    ).sort_index()
    spliced_y = pd.concat(
        [
            owid_ts.loc[(owid_ts.index >= 1910) & (owid_ts.index <= 1954), "g_y"],
            pim_06.loc[(pim_06.index >= 1955) & (pim_06.index <= 2026), "g_y"],
        ]
    ).sort_index()

    roll_a = spliced_a.rolling(10).mean()
    roll_y = spliced_y.rolling(10).mean()
    roll_pwt = pwt_g.rolling(10).mean()

    years = list(range(1919, 2027))
    focal_pts = [ChartPoint(x=str(yr), y=_clean_float(roll_a.get(yr), 4)) for yr in years]
    base_pts = [ChartPoint(x=str(yr), y=_clean_float(roll_y.get(yr), 4)) for yr in years]
    pwt_pts = [
        ChartPoint(
            x=str(yr),
            y=_clean_float(roll_pwt.get(yr), 4) if 1964 <= yr <= 2023 else None,
        )
        for yr in years
    ]

    peak_yr = int(roll_a.loc[1919:1949].idxmax())
    peak_val = float(roll_a.loc[peak_yr])
    end_val = float(roll_a.loc[2026])

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="10-year rolling TFP & labour productivity growth",
        y_unit="% per year",
        zero_baseline=True,
        original_window_band=("1919", "1949"),
        regime_markers=[
            RegimeMarker(x="1949", label="End of Solow window"),
            RegimeMarker(x="1973", label="Post-war slowdown"),
            RegimeMarker(x="1995", label="ICT boom"),
            RegimeMarker(x="2005", label="Post-2005 slowdown"),
        ],
        callouts=[
            ChartCallout(
                x=str(peak_yr),
                y=_pt_y(focal_pts, str(peak_yr)),
                title=f"Solow era peak ({peak_val:.2f}%/yr)",
                subtitle=f"TFP supplied {orig_res['share']:.1f}% of 1910–1949 growth",
            ),
            ChartCallout(
                x="2026",
                y=_pt_y(focal_pts, "2026"),
                title=f"Modern 10-yr TFP ({end_val:.2f}%/yr)",
                subtitle=f"TFP share fell to {mod_res['share']:.1f}% in 1995–2026",
            ),
        ],
        series=[
            ChartSeries(
                id="us_solow_tfp_10y",
                label="US Solow residual TFP growth (10-yr rolling, OWID/FRED-PIM)",
                role="focal",
                points=focal_pts,
            ),
            ChartSeries(
                id="us_oph_10y",
                label="US output-per-hour growth (10-yr rolling)",
                role="baseline",
                points=base_pts,
            ),
            ChartSeries(
                id="us_pwt_tfp_10y",
                label="Quality-adjusted PWT TFP growth (1964–2023)",
                role="context",
                points=pwt_pts,
            ),
        ],
    )

    spark_raw = [{"x": pt.x, "y": pt.y} for pt in focal_pts if pt.y is not None]
    sparkline = stats.downsample_sparkline(spark_raw, target_n=18)

    orig_stats = PeriodStats(
        window="1910–1949",
        n_obs=int(orig_res["n"]),
        estimate=orig_res["share"],
        std_error=orig_res["se"],
        p_value=orig_res["p_value"],
        r_squared=None,
        extra={
            "g_y_pct": round(orig_res["g_y"], 4),
            "g_tfp_pct": round(orig_res["g_a"], 4),
            "g_cap_pct": round(orig_res["g_cap"], 4),
            "owid_1950_1973_share_pct": round(
                100.0 * float(owid_50_73["g_a"].mean() / owid_50_73["g_y"].mean()), 2
            ),
            "pwt_1955_1973_share_pct": round(pwt_share_55_73, 2),
        },
    )
    mod_stats = PeriodStats(
        window="1995–2026",
        n_obs=int(mod_res["n"]),
        estimate=mod_res["share"],
        std_error=mod_res["se"],
        p_value=mod_res["p_value"],
        r_squared=None,
        extra={
            "g_y_pct": round(mod_res["g_y"], 4),
            "g_tfp_pct": round(mod_res["g_a"], 4),
            "g_cap_pct": round(mod_res["g_cap"], 4),
            "owid_1995_2015_share_pct": round(
                100.0 * float(owid_95_15["g_a"].mean() / owid_95_15["g_y"].mean()), 2
            ),
            "pwt_1995_2023_share_pct": round(pwt_share_95_23, 2),
            "pwt_1995_2023_g_tfp_pct": round(float(pwt_95_23.mean()), 4),
            "pim_delta_005_share_pct": round(share_d05, 2),
            "pim_delta_008_share_pct": round(share_d08, 2),
            "pim_owid_overlap_corr": round(pim_owid_corr, 4),
        },
    )

    data_sources = [
        owid_meta.to_source_record(
            label="OWID US capital intensity & labour productivity (Bergeaud-Cette-Lecat)",
            transformation="Filtered to USA; annual log differences 1910–1949 with alpha = 1/3 Cobb-Douglas residual",
        ),
        gdpc1_meta.to_source_record(
            label="FRED US real GDP (GDPC1)",
            transformation="Quarterly resampled to annual mean (YE) for implied capital-per-hour denominator",
        ),
        gpdic1_meta.to_source_record(
            label="FRED US real gross private domestic investment (GPDIC1)",
            transformation="Annual mean (YE) accumulated via Perpetual Inventory Method (delta = 0.06, g0 = 0.03)",
        ),
        ophnfb_meta.to_source_record(
            label="FRED US nonfarm business output per hour (OPHNFB)",
            transformation="Annual mean (YE); log-difference labour productivity growth 1995–2026",
        ),
        pwt_us_meta.to_source_record(
            label="FRED Penn World Table US TFP index (RTFPNAUSA632NRUG)",
            transformation="Annual log-difference quality-adjusted TFP cross-check (1955–2023; null 2024–2026)",
        ),
    ]

    verdict_rationale = (
        f"The US Solow TFP share dropped from {orig_res['share']:.1f}% in 1910–1949 "
        f"to {mod_res['share']:.1f}% in 1995–2026 (ratio {mod_res['share'] / orig_res['share']:.2f} "
        f"outside the 0.65–1.35 confirmation band), with a statistically significant Welch "
        f"structural break (t = {brk['statistic']:.2f}, p = {_fmt_p(brk['p_value'])})."
    )

    evolution_narrative = (
        f"Robert Solow's 1957 growth accounting famously attributed more than four-fifths of early "
        f"twentieth-century US output-per-worker growth to the disembodied technology residual rather "
        f"than capital accumulation. Replicating Solow's Cobb–Douglas decomposition (α = 1/3) on the "
        f"historical Bergeaud–Cette–Lecat USA series over 1910–1949 reproduces his headline figure "
        f"closely: labour productivity expanded at {orig_res['g_y']:.2f}% per year, of which "
        f"{orig_res['g_a']:.2f} percentage points—or {orig_res['share']:.1f}% (SE {orig_res['se']:.1f}pp)—"
        f"stemmed from total factor productivity and just {orig_res['g_cap']:.2f} percentage points "
        f"from capital deepening.\n\n"
        f"Over the modern 1995–2026 era, the arithmetic of American growth looks markedly different. "
        f"Using FRED nonfarm output per hour and a Perpetual Inventory Method capital stock constructed "
        f"from real private domestic investment (verified across depreciation rates δ ∈ {{0.05, 0.06, 0.08}}, "
        f"yielding {share_d05:.1f}%–{share_d08:.1f}%, and tracking the OWID TFP series at r = {pim_owid_corr:.3f} "
        f"over 1955–2015), output per hour grew at {mod_res['g_y']:.2f}% per year while the Solow residual "
        f"contributed {mod_res['g_a']:.2f} percentage points—cutting the TFP share to {mod_res['share']:.1f}% "
        f"(SE {mod_res['se']:.1f}pp, Welch break p = {_fmt_p(brk['p_value'])}). Capital deepening—particularly "
        f"in software, servers, and intellectual property products—now accounts for slightly more than half "
        f"of US labour productivity gains.\n\n"
        f"Quality-adjusted Penn World Table TFP data (which conclude in 2023 and remain uninterpolated for "
        f"2024–2026) reinforce this structural shift even more starkly: once workforce educational attainment "
        f"and capital composition are separated from raw residuals, pure US TFP averaged {float(pwt_95_23.mean()):.2f}% "
        f"per year in 1995–2023, or {pwt_share_95_23:.1f}% of output-per-hour growth compared with "
        f"{pwt_share_55_73:.1f}% during 1955–1973. Technological progress remains vital, yet modern growth "
        f"is far more embodied in tangible and intangible capital investment than in Solow's pre-war sample."
    )

    return _build_detail(
        rep_id="REP-01",
        original_window="1910–1949",
        modern_window="1995–2026",
        metric_name="TFP share of US labour productivity growth",
        metric_unit="%",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Solow residual fell from four-fifths to half of growth",
        methodology_summary=(
            "Standard Cobb-Douglas Solow (1957) growth accounting (alpha = 1/3) comparing "
            "1910–1949 USA log-growth shares on OWID Bergeaud-Cette-Lecat against 1995–2026 "
            "FRED Perpetual Inventory Method (GDPC1, GPDIC1, OPHNFB; delta = 0.06) and PWT "
            "RTFPNAUSA632NRUG (1955–2023, strictly null 2024–2026). Standard errors via bivariate "
            "Delta method and split-sample Welch break test."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-02 — Barro (1991): Conditional vs Unconditional β-Convergence
# ---------------------------------------------------------------------------


def run_rep_02() -> ReplicationDetail:
    mad_raw, mad_meta = owid.get_chart("gdp-per-capita-maddison-project-database")
    gdp_raw, gdp_meta = worldbank.get_indicator("NY.GDP.PCAP.KD")
    sec_raw, sec_meta = worldbank.get_indicator("SE.SEC.ENRR")
    inv_raw, inv_meta = worldbank.get_indicator("NE.GDI.TOTL.ZS")
    fert_raw, fert_meta = worldbank.get_indicator("SP.DYN.TFRT.IN")

    mad_df = owid.filter_countries_only(mad_raw)
    gdp_df = worldbank.filter_countries_only(gdp_raw)
    sec_df = worldbank.filter_countries_only(sec_raw)
    inv_df = worldbank.filter_countries_only(inv_raw)
    fert_df = worldbank.filter_countries_only(fert_raw)

    def _run_barro_window(
        y_source: str,
        t0: int,
        t1: int,
        sec_t0: int,
        sec_t1: int,
        fert_t1: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if y_source == "maddison":
            y0 = (
                mad_df.loc[mad_df["year"] == t0]
                .set_index("code")["gdp_per_capita"]
                .dropna()
            )
            y1 = (
                mad_df.loc[mad_df["year"] == t1]
                .set_index("code")["gdp_per_capita"]
                .dropna()
            )
        else:
            y0 = _wb_year_slice(gdp_df, t0)
            y1 = _wb_year_slice(gdp_df, t1)

        sec = _wb_period_mean(sec_df, sec_t0, sec_t1)
        inv = _wb_period_mean(inv_df, t0, t1)
        fert = _wb_period_mean(fert_df, t0, fert_t1)

        cs = pd.concat(
            [
                y0.rename("y0"),
                y1.rename("y1"),
                sec.rename("sec"),
                inv.rename("inv"),
                fert.rename("fert"),
            ],
            axis=1,
            sort=True,
        ).dropna()
        cs = cs.loc[(cs["y0"] > 0) & (cs["y1"] > 0) & (cs["fert"] > 0)].copy()
        cs["g"] = (100.0 / float(t1 - t0)) * np.log(cs["y1"] / cs["y0"])
        cs["ln_y0"] = np.log(cs["y0"])
        cs["ln_fert"] = np.log(cs["fert"])

        cond = stats.ols_fit(
            cs["g"], cs[["ln_y0", "sec", "inv", "ln_fert"]], cov_type="HC1"
        )
        uncond = stats.ols_fit(cs["g"], cs["ln_y0"], cov_type="HC1")
        return cond, uncond

    orig_cond, orig_unc = _run_barro_window("maddison", 1960, 1985, 1970, 1975, 1985)
    wb_70_85_cond, wb_70_85_unc = _run_barro_window("wb", 1970, 1985, 1970, 1975, 1985)
    mod_cond, mod_unc = _run_barro_window("wb", 1990, 2025, 1990, 1995, 2024)

    brk = stats.chow_welch_break_test(
        orig_cond["coef"],
        orig_cond["se"],
        orig_cond["nobs"],
        mod_cond["coef"],
        mod_cond["se"],
        mod_cond["nobs"],
        break_year=1990,
    )
    verdict = stats.classify_verdict(
        orig_cond["coef"],
        mod_cond["coef"],
        _clip_p(mod_cond["pvalue"]),
        brk["p_value"],
    )

    # Rolling 15-year forward windows (start years 1960..2010 step 2 -> 26 points)
    roll_years = list(range(1960, 2011, 2))
    cond_pts: list[ChartPoint] = []
    unc_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    for y0 in roll_years:
        y1 = y0 + 15
        src = "maddison" if y0 < 1970 else "wb"
        s_t0 = max(1970, y0)
        s_t1 = min(2025, s_t0 + 5)
        f_t1 = min(2024, y1)
        c_fit, u_fit = _run_barro_window(src, y0, y1, s_t0, s_t1, f_t1)
        cond_pts.append(ChartPoint(x=str(y0), y=round(float(c_fit["coef"]), 4)))
        unc_pts.append(ChartPoint(x=str(y0), y=round(float(u_fit["coef"]), 4)))
        zero_pts.append(ChartPoint(x=str(y0), y=0.0))

    c_1960 = float(cond_pts[0].y or 0.0)
    u_2010 = float(unc_pts[-1].y or 0.0)

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Window start year (15-year forward horizon)",
        y_label="Income convergence slope β",
        y_unit="pp/yr per log GDP",
        zero_baseline=True,
        original_window_band=("1960", "1970"),
        regime_markers=[
            RegimeMarker(x="1970", label="World Bank coverage"),
            RegimeMarker(x="1990", label="Post-Cold War globalisation"),
            RegimeMarker(x="2008", label="Global Financial Crisis"),
        ],
        callouts=[
            ChartCallout(
                x="1960",
                y=_pt_y(cond_pts, "1960"),
                title=f"1960 rolling 15-yr β ({_fmt_num(c_1960, 2)})",
                subtitle=(
                    f"1960–1985 Barro benchmark {_fmt_num(orig_cond['coef'], 2)}; "
                    f"unconditional {_fmt_num(orig_unc['coef'], 2, signed=True)}"
                ),
            ),
            ChartCallout(
                x="2010",
                y=_pt_y(unc_pts, "2010"),
                title=f"Unconditional catch-up ({_fmt_num(u_2010, 2)})",
                subtitle=f"1990–2025 unconditional β turned {_fmt_num(mod_unc['coef'], 2)} (p = {_fmt_p(mod_unc['pvalue'])})",
            ),
        ],
        series=[
            ChartSeries(
                id="barro_cond_beta",
                label="Conditional β-convergence (schooling, investment & fertility)",
                role="focal",
                points=cond_pts,
            ),
            ChartSeries(
                id="barro_uncond_beta",
                label="Unconditional β-convergence (no controls)",
                role="baseline",
                points=unc_pts,
            ),
            ChartSeries(
                id="zero_convergence",
                label="Zero convergence boundary (β = 0)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in cond_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1960–1985",
        n_obs=orig_cond["nobs"],
        estimate=orig_cond["coef"],
        std_error=orig_cond["se"],
        p_value=_clip_p(orig_cond["pvalue"]),
        r_squared=orig_cond["r2"],
        extra={
            "unconditional_beta": round(orig_unc["coef"], 4),
            "unconditional_p": round(orig_unc["pvalue"], 4),
            "wb_1970_1985_cond_beta": round(wb_70_85_cond["coef"], 4),
            "wb_1970_1985_uncond_beta": round(wb_70_85_unc["coef"], 4),
            "wb_1970_1985_n": float(wb_70_85_cond["nobs"]),
        },
    )
    mod_stats = PeriodStats(
        window="1990–2025",
        n_obs=mod_cond["nobs"],
        estimate=mod_cond["coef"],
        std_error=mod_cond["se"],
        p_value=_clip_p(mod_cond["pvalue"]),
        r_squared=mod_cond["r2"],
        extra={
            "unconditional_beta": round(mod_unc["coef"], 4),
            "unconditional_se": round(mod_unc["se"], 4),
            "unconditional_p": round(mod_unc["pvalue"], 6),
            "beta_schooling": round(mod_cond["params"]["sec"], 4),
            "beta_investment": round(mod_cond["params"]["inv"], 4),
            "beta_ln_fertility": round(mod_cond["params"]["ln_fert"], 4),
        },
    )

    data_sources = [
        gdp_meta.to_source_record(
            label="World Bank real GDP per capita (NY.GDP.PCAP.KD)",
            transformation="Filtered to 217 real countries; annualised 1990–2025 log growth and rolling 15-yr horizons",
        ),
        sec_meta.to_source_record(
            label="World Bank secondary school enrolment (SE.SEC.ENRR)",
            transformation="Filtered to real countries; initial multi-year mean (1970–1975 original, 1990–1995 modern)",
        ),
        inv_meta.to_source_record(
            label="World Bank gross capital formation % GDP (NE.GDI.TOTL.ZS)",
            transformation="Filtered to real countries; period-average investment share",
        ),
        fert_meta.to_source_record(
            label="World Bank total fertility rate (SP.DYN.TFRT.IN)",
            transformation="Filtered to real countries; log period-average fertility (clipped to 2024 latest release)",
        ),
        mad_meta.to_source_record(
            label="OWID Maddison Project GDP per capita",
            transformation="Filtered to ISO-3 countries; 1960–1985 historical annualised growth benchmark",
        ),
    ]

    ratio = mod_cond["coef"] / orig_cond["coef"]
    verdict_rationale = (
        f"Conditional β-convergence remains strongly negative and highly significant "
        f"({orig_cond['coef']:.3f} in 1960–1985 vs {mod_cond['coef']:.3f} in 1990–2025, "
        f"p = {_fmt_p(mod_cond['pvalue'])}, retention ratio {ratio:.2f} within 0.65–1.35, "
        f"Welch break p = {_fmt_p(brk['p_value'])})."
    )

    evolution_narrative = (
        f"Robert Barro's landmark 1991 cross-section established a dual empirical regularity: poorer "
        f"countries did not catch up unconditionally between 1960 and 1985, yet once initial human "
        f"capital, investment rates, and demographic pressure were held constant, poorer economies "
        f"grew systematically faster. Re-estimating Barro's specification across {orig_cond['nobs']} "
        f"countries over 1960–1985 reproduces both legs cleanly: unconditional β-convergence is "
        f"statistically indistinguishable from zero ({orig_unc['coef']:+.3f} pp/yr per log GDP unit, "
        f"p = {_fmt_p(orig_unc['pvalue'])}), whereas conditional β stands at {orig_cond['coef']:.3f} "
        f"(SE {orig_cond['se']:.3f}, p = {_fmt_p(orig_cond['pvalue'])}, R² = {orig_cond['r2']:.3f}).\n\n"
        f"Extending the cross-section to {mod_cond['nobs']} countries across 1990–2025 confirms the "
        f"durability of conditional convergence. The conditional slope settles at {mod_cond['coef']:.3f} "
        f"(SE {mod_cond['se']:.3f}, p = {_fmt_p(mod_cond['pvalue'])}, R² = {mod_cond['r2']:.3f}), retaining "
        f"{ratio * 100:.1f}% of its Barro-era magnitude with no statistically significant structural "
        f"break (Welch t = {brk['statistic']:+.2f}, p = {_fmt_p(brk['p_value'])}). Higher investment "
        f"shares and lower fertility continue to anchor long-run steady-state income paths across "
        f"developing and advanced economies alike.\n\n"
        f"The striking post-1990 surprise lies in the unconditional benchmark. Whereas raw catch-up "
        f"failed through the 1960s and 1970s, unconditional β turned sharply negative and highly "
        f"significant over 1990–2025 ({mod_unc['coef']:.3f}, SE {mod_unc['se']:.3f}, "
        f"p = {_fmt_p(mod_unc['pvalue'])}). Broad-based Asian industrialisation, post-Cold War trade "
        f"integration, and global diffusion of basic schooling narrowed cross-country fundamentals "
        f"sufficiently for raw income convergence to emerge alongside Barro's conditional law."
    )

    return _build_detail(
        rep_id="REP-02",
        original_window="1960–1985",
        modern_window="1990–2025",
        metric_name="Conditional β-convergence slope",
        metric_unit="pp/yr per log GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Conditional convergence endures while unconditional catch-up finally emerges",
        methodology_summary=(
            "Cross-country Barro (1991) HC1 OLS of annualised real GDP per capita log growth on "
            "initial log GDP per capita controlling for initial secondary school enrolment (WB "
            "SE.SEC.ENRR 1970–75 / 1990–95), average gross investment % GDP, and log average "
            "fertility rate (clipped to 2024). Compared 1960–1985 (Maddison) against 1990–2025 "
            "(World Bank), plus rolling 15-year cross-sections."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-03 — Mankiw, Romer & Weil (1992): Human-Capital-Augmented Solow R²
# ---------------------------------------------------------------------------


def run_rep_03() -> ReplicationDetail:
    mad_raw, mad_meta = owid.get_chart("gdp-per-capita-maddison-project-database")
    mys_raw, mys_meta = owid.get_chart("average-years-of-schooling-vs-gdp-per-capita")
    ppp_raw, ppp_meta = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    inv_raw, inv_meta = worldbank.get_indicator("NE.GDI.TOTL.ZS")
    sec_raw, sec_meta = worldbank.get_indicator("SE.SEC.ENRR")
    pop_raw, pop_meta = worldbank.get_indicator("SP.POP.GROW")

    mad_df = owid.filter_countries_only(mad_raw)
    mys_df = owid.filter_countries_only(mys_raw)
    ppp_df = worldbank.filter_countries_only(ppp_raw)
    inv_df = worldbank.filter_countries_only(inv_raw)
    sec_df = worldbank.filter_countries_only(sec_raw)
    pop_df = worldbank.filter_countries_only(pop_raw)

    def _fit_mrw(
        year: int,
        y_src: str,
        avg_start: int,
        avg_end: int,
        *,
        exclude_oil: bool = True,
        use_mys: bool = False,
    ) -> dict[str, Any]:
        if y_src == "maddison":
            y_s = (
                mad_df.loc[mad_df["year"] == year]
                .set_index("code")["gdp_per_capita"]
                .dropna()
            )
        else:
            y_s = _wb_year_slice(ppp_df, year)

        sk = _wb_period_mean(inv_df, avg_start, avg_end) / 100.0
        if use_mys:
            sub_m = mys_df.loc[
                (mys_df["year"] >= avg_start)
                & (mys_df["year"] <= avg_end)
                & mys_df["mys__sex_total"].notna()
            ]
            sh = sub_m.groupby("code")["mys__sex_total"].mean()
        else:
            sh = _wb_period_mean(sec_df, max(1970, avg_start), avg_end) / 100.0
        ngd = _wb_period_mean(pop_df, max(1961, avg_start), avg_end) / 100.0 + 0.05

        cs = pd.concat(
            [y_s.rename("y"), sk.rename("sk"), sh.rename("sh"), ngd.rename("ngd")],
            axis=1,
            sort=True,
        ).dropna()
        if exclude_oil:
            cs = cs.loc[~cs.index.isin(_MRW_OIL_ISOS)]
        cs = cs.loc[
            (cs["y"] > 0) & (cs["sk"] > 0) & (cs["sh"] > 0) & (cs["ngd"] > 0)
        ].copy()
        cs["ln_y"] = np.log(cs["y"])
        cs["ln_sk"] = np.log(cs["sk"])
        cs["ln_sh"] = np.log(cs["sh"])
        cs["ln_ngd"] = np.log(cs["ngd"])

        aug = stats.ols_fit(
            cs["ln_y"], cs[["ln_sk", "ln_sh", "ln_ngd"]], cov_type="HC1"
        )
        txt = stats.ols_fit(cs["ln_y"], cs[["ln_sk", "ln_ngd"]], cov_type="HC1")

        # Constrained MRW implied factor shares: ln y ~ ln(sk) - ln(ngd), ln(sh) - ln(ngd)
        cs["d_sk"] = cs["ln_sk"] - cs["ln_ngd"]
        cs["d_sh"] = cs["ln_sh"] - cs["ln_ngd"]
        con = stats.ols_fit(cs["ln_y"], cs[["d_sk", "d_sh"]], cov_type="HC1")
        b1 = float(con["params"]["d_sk"])
        b2 = float(con["params"]["d_sh"])
        denom = 1.0 + b1 + b2
        alpha_imp = b1 / denom if denom > 0 else float("nan")
        beta_imp = b2 / denom if denom > 0 else float("nan")

        r2 = float(aug["r2"])
        nobs = int(aug["nobs"])
        return {
            "r2": r2,
            "se": _olkin_finn_r2_se(r2, nobs, 3),
            "p_value": _model_f_pvalue(r2, nobs, 3),
            "nobs": nobs,
            "textbook_r2": float(txt["r2"]),
            "beta_ln_sk": float(aug["params"]["ln_sk"]),
            "beta_ln_sh": float(aug["params"]["ln_sh"]),
            "beta_ln_ngd": float(aug["params"]["ln_ngd"]),
            "implied_alpha": alpha_imp,
            "implied_beta": beta_imp,
        }

    orig_fit = _fit_mrw(1985, "maddison", 1960, 1985, exclude_oil=True)
    orig_all = _fit_mrw(1985, "maddison", 1960, 1985, exclude_oil=False)
    mod_fit = _fit_mrw(2024, "wb", 1990, 2024, exclude_oil=True)
    mod_all = _fit_mrw(2024, "wb", 1990, 2024, exclude_oil=False)
    mod_2025 = _fit_mrw(2025, "wb", 1990, 2025, exclude_oil=True)
    mad_2022 = _fit_mrw(2022, "maddison", 1990, 2022, exclude_oil=True)
    mys_2024 = _fit_mrw(2024, "wb", 1990, 2024, exclude_oil=True, use_mys=True)

    brk = stats.chow_welch_break_test(
        orig_fit["r2"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["r2"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=1990,
    )
    verdict = stats.classify_verdict(
        orig_fit["r2"],
        mod_fit["r2"],
        mod_fit["p_value"],
        brk["p_value"],
    )

    # Annual cross-sectional R² 1975..2025 (rolling 20-year trailing averages)
    years = list(range(1975, 2026))
    focal_pts: list[ChartPoint] = []
    txt_pts: list[ChartPoint] = []
    mys_pts: list[ChartPoint] = []
    bench_pts: list[ChartPoint] = []

    for yr in years:
        y_src = "maddison" if yr < 1990 else "wb"
        avg_s = max(1960, yr - 20)
        res_yr = _fit_mrw(yr, y_src, avg_s, yr, exclude_oil=True)
        focal_pts.append(ChartPoint(x=str(yr), y=round(res_yr["r2"], 4)))
        txt_pts.append(ChartPoint(x=str(yr), y=round(res_yr["textbook_r2"], 4)))
        if yr >= 1990:
            res_mys = _fit_mrw(yr, "wb", max(1990, yr - 20), yr, exclude_oil=True, use_mys=True)
            mys_pts.append(ChartPoint(x=str(yr), y=round(res_mys["r2"], 4)))
        else:
            mys_pts.append(ChartPoint(x=str(yr), y=None))
        bench_pts.append(ChartPoint(x=str(yr), y=0.78))

    r2_1985_pt = float(next(p.y for p in focal_pts if p.x == "1985") or orig_fit["r2"])
    r2_2024_pt = float(next(p.y for p in focal_pts if p.x == "2024") or mod_fit["r2"])

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Cross-section year",
        y_label="Explained cross-country income variance (R²)",
        y_unit="R²",
        zero_baseline=True,
        original_window_band=("1975", "1985"),
        regime_markers=[
            RegimeMarker(x="1985", label="MRW original cross-section"),
            RegimeMarker(x="1990", label="WB PPP sample start"),
            RegimeMarker(x="2008", label="Global Financial Crisis"),
        ],
        callouts=[
            ChartCallout(
                x="1985",
                y=_pt_y(focal_pts, "1985"),
                title=f"1985 rolling R² ({r2_1985_pt:.2f})",
                subtitle=f"1960–1985 full-window R² = {orig_fit['r2']:.2f} vs textbook {orig_fit['textbook_r2']:.2f}",
            ),
            ChartCallout(
                x="2024",
                y=_pt_y(focal_pts, "2024"),
                title=f"2024 rolling R² ({r2_2024_pt:.2f})",
                subtitle=(
                    f"1990–2024 full-window R² = {mod_fit['r2']:.2f} vs textbook "
                    f"{mod_fit['textbook_r2']:.2f} (n = {mod_fit['nobs']})"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="mrw_augmented_r2",
                label="Human-capital-augmented Solow R² (non-oil sample)",
                role="focal",
                points=focal_pts,
            ),
            ChartSeries(
                id="textbook_solow_r2",
                label="Textbook Solow R² (physical capital & population only)",
                role="baseline",
                points=txt_pts,
            ),
            ChartSeries(
                id="owid_mys_r2",
                label="Augmented Solow R² using OWID mean years of schooling (1990–2025)",
                role="context",
                points=mys_pts,
            ),
            ChartSeries(
                id="mrw_1992_benchmark",
                label="MRW (1992) published benchmark (R² = 0.78)",
                role="threshold",
                points=bench_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in focal_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1960–1985",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["r2"],
        std_error=orig_fit["se"],
        p_value=orig_fit["p_value"],
        r_squared=orig_fit["r2"],
        extra={
            "textbook_solow_r2": round(orig_fit["textbook_r2"], 4),
            "all_countries_r2": round(orig_all["r2"], 4),
            "beta_ln_sk": round(orig_fit["beta_ln_sk"], 4),
            "beta_ln_sh": round(orig_fit["beta_ln_sh"], 4),
            "implied_alpha": _clean_float(orig_fit["implied_alpha"], 3),
            "implied_beta": _clean_float(orig_fit["implied_beta"], 3),
        },
    )
    mod_stats = PeriodStats(
        window="1990–2024",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["r2"],
        std_error=mod_fit["se"],
        p_value=mod_fit["p_value"],
        r_squared=mod_fit["r2"],
        extra={
            "textbook_solow_r2": round(mod_fit["textbook_r2"], 4),
            "all_countries_r2": round(mod_all["r2"], 4),
            "wb_2025_nonoil_r2": round(mod_2025["r2"], 4),
            "maddison_2022_nonoil_r2": round(mad_2022["r2"], 4),
            "owid_mys_2024_nonoil_r2": round(mys_2024["r2"], 4),
            "owid_mys_n": float(mys_2024["nobs"]),
            "beta_ln_sk": round(mod_fit["beta_ln_sk"], 4),
            "beta_ln_sh": round(mod_fit["beta_ln_sh"], 4),
        },
    )

    data_sources = [
        ppp_meta.to_source_record(
            label="World Bank PPP real GDP per capita (NY.GDP.PCAP.PP.KD)",
            transformation="Filtered to real non-oil countries; log GDP per capita 1990–2025 cross-sections",
        ),
        inv_meta.to_source_record(
            label="World Bank gross capital formation % GDP (NE.GDI.TOTL.ZS)",
            transformation="Filtered to real countries; log period-average physical investment share s_k",
        ),
        sec_meta.to_source_record(
            label="World Bank secondary school enrolment (SE.SEC.ENRR)",
            transformation="Filtered to real countries; log period-average human capital proxy s_h (1970–85 / 1990–2024)",
        ),
        pop_meta.to_source_record(
            label="World Bank annual population growth (SP.POP.GROW)",
            transformation="Filtered to real countries; log(n + 0.05) Solow dilution term",
        ),
        mad_meta.to_source_record(
            label="OWID Maddison Project GDP per capita",
            transformation="Filtered to ISO-3 non-oil countries; 1985 historical PPP income benchmark",
        ),
        mys_meta.to_source_record(
            label="OWID mean years of schooling (average-years-of-schooling-vs-gdp-per-capita)",
            transformation="Filtered to ISO-3 non-oil countries; modern human-capital robustness check (1990–2025)",
        ),
    ]

    ratio = mod_fit["r2"] / orig_fit["r2"]
    verdict_rationale = (
        f"The human-capital-augmented Solow model retains {ratio * 100:.1f}% of its explanatory "
        f"power (R² = {orig_fit['r2']:.3f} in 1985 vs {mod_fit['r2']:.3f} in 2024 across "
        f"{mod_fit['nobs']} non-oil countries; model F p = {_fmt_p(mod_fit['p_value'])}, "
        f"Olkin–Finn Welch break p = {_fmt_p(brk['p_value'])})."
    )

    sec_gain_pct = (mod_fit["r2"] / mod_fit["textbook_r2"] - 1.0) * 100.0
    mys_gain_pct = (mys_2024["r2"] / mod_fit["textbook_r2"] - 1.0) * 100.0
    evolution_narrative = (
        f"Mankiw, Romer, and Weil (1992) rescued the neoclassical Solow framework by demonstrating "
        f"that adding a simple schooling proxy lifted explained cross-country income variance from "
        f"roughly half to 78%. Replicating their unconstrained non-oil specification on 1985 Maddison "
        f"PPP incomes and World Bank factor-accumulation averages across {orig_fit['nobs']} economies "
        f"recovers virtually the identical fit: augmented Solow R² reaches {orig_fit['r2']:.3f} "
        f"(SE {orig_fit['se']:.3f}, F-test p = {_fmt_p(orig_fit['p_value'])}), compared with just "
        f"{orig_fit['textbook_r2']:.3f} for the textbook Solow model omitting human capital.\n\n"
        f"Nearly four decades later, across a much broader 2024 World Bank PPP cross-section of "
        f"{mod_fit['nobs']} non-oil economies, the augmented Solow equation still explains "
        f"{mod_fit['r2'] * 100:.1f}% of global log-income dispersion (R² = {mod_fit['r2']:.3f}, "
        f"SE {mod_fit['se']:.3f}, p = {_fmt_p(mod_fit['p_value'])}; 2025 check: {mod_2025['r2']:.3f}; "
        f"Maddison 2022 check: {mad_2022['r2']:.3f}). The modest dip from {orig_fit['r2']:.3f} is "
        f"statistically insignificant at the 5% threshold (Welch t = {_fmt_num(brk['statistic'], 2)}, "
        f"p = {_fmt_p(brk['p_value'])}) and remains comfortably inside the confirmation band.\n\n"
        f"Crucially, human capital does even more of the heavy lifting today than in 1985. While "
        f"textbook physical-capital Solow explanatory power slid from {orig_fit['textbook_r2']:.3f} "
        f"to {mod_fit['textbook_r2']:.3f}, adding secondary schooling lifts explained variance by "
        f"{sec_gain_pct:.0f}% (to R² = {mod_fit['r2']:.3f}, or +{mys_gain_pct:.0f}% to "
        f"R² = {mys_2024['r2']:.3f} using OWID mean years of schooling, n = {mys_2024['nobs']}). "
        f"Global income gaps remain overwhelmingly tied to cumulative education "
        f"and institutional capacity rather than physical investment ratios alone."
    )

    return _build_detail(
        rep_id="REP-03",
        original_window="1960–1985",
        modern_window="1990–2024",
        metric_name="Augmented Solow R² (non-oil sample)",
        metric_unit="R²",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Augmented Solow explains seven-tenths of global income variance",
        methodology_summary=(
            "Unconstrained Mankiw-Romer-Weil (1992) non-oil cross-country HC1 OLS of log PPP "
            "GDP per capita on log investment share, log secondary enrolment share (and OWID "
            "mean years of schooling robustness), and log(n + 0.05). Primary statistic is R² "
            "with Olkin-Finn asymptotic SE, exact model F-test p-value, and split-sample Welch break test."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-04 — Jones (1995) / Romer (1990): R&D Scale Effects & Frontier Growth
# ---------------------------------------------------------------------------


def run_rep_04() -> ReplicationDetail:
    gdp_raw, gdp_meta = worldbank.get_indicator("NY.GDP.PCAP.KD")
    rd_wb_raw, rd_wb_meta = worldbank.get_indicator("GB.XPD.RSDV.GD.ZS")
    pat_raw, pat_meta = worldbank.get_indicator("IP.PAT.RESD")
    rd_owid_raw, rd_owid_meta = owid.get_chart(
        "research-and-development-expenditure-of-gdp"
    )
    tfp_us, tfp_us_meta = fred.get_series("RTFPNAUSA632NRUG")

    gdp_df = worldbank.filter_countries_only(gdp_raw)
    rd_wb_all = worldbank.filter_countries_only(rd_wb_raw)
    # Explicit data-hygiene filter: drop corrupt VEN 2005–2014 redenomination artefact (3.17e10%)
    wb_rd_outliers = int((rd_wb_all["value"] > 15.0).sum())
    rd_wb_df = rd_wb_all.loc[(rd_wb_all["value"] > 0.0) & (rd_wb_all["value"] <= 15.0)].copy()

    pat_df = worldbank.filter_countries_only(pat_raw)
    rd_owid_df = owid.filter_countries_only(rd_owid_raw).rename(
        columns={"code": "iso3", "gb_xpd_rsdv_gd_zs": "rd_pct"}
    )

    # 1. OECD-17 consecutive annual GDP per capita growth panel
    oecd = gdp_df.loc[gdp_df["iso3"].isin(_OECD_17_ISOS)].sort_values(["iso3", "year"]).copy()
    oecd["yr_diff"] = oecd.groupby("iso3")["year"].diff()
    oecd["gr"] = 100.0 * np.log(oecd["value"]).groupby(oecd["iso3"]).diff()
    oecd.loc[oecd["yr_diff"] != 1, "gr"] = np.nan
    oecd = oecd.dropna(subset=["gr"]).copy()
    oecd["t"] = oecd["year"].astype(float)

    oecd_orig = oecd.loc[(oecd["year"] >= 1961) & (oecd["year"] <= 1988)].copy()
    oecd_mod = oecd.loc[(oecd["year"] >= 1996) & (oecd["year"] <= 2024)].copy()

    fe_orig = stats.panel_fe_ols(
        oecd_orig, "gr", "t", entity_col="iso3", time_col=None, cluster_entity=True
    )
    fe_mod = stats.panel_fe_ols(
        oecd_mod, "gr", "t", entity_col="iso3", time_col=None, cluster_entity=True
    )

    # 2. Supporting R&D & Patent scale-effects diagnostics
    oecd_rd = pd.merge(
        oecd_mod[["iso3", "year", "gr"]],
        rd_owid_df[["iso3", "year", "rd_pct"]].dropna(),
        on=["iso3", "year"],
        how="inner",
    )
    fe_rd = stats.panel_fe_ols(
        oecd_rd, "gr", "rd_pct", entity_col="iso3", time_col=None, cluster_entity=True
    )

    oecd_rd_mean = (
        rd_owid_df.loc[rd_owid_df["iso3"].isin(_OECD_17_ISOS)]
        .groupby("year")["rd_pct"]
        .mean()
    )
    us_rd_series = (
        rd_owid_df.loc[rd_owid_df["iso3"] == "USA"]
        .set_index("year")["rd_pct"]
        .dropna()
    )
    oecd_pat = (
        pat_df.loc[pat_df["iso3"].isin(_OECD_17_ISOS)]
        .groupby("year")["value"]
        .sum()
    )

    # US PWT TFP growth on US R&D % GDP (1996–2023)
    tfp_a = tfp_us.dropna().copy()
    tfp_a.index = tfp_a.index.year
    tfp_g = (100.0 * np.log(tfp_a).diff()).dropna()
    us_tfp_rd = pd.concat(
        [tfp_g.rename("tfp_g"), us_rd_series.rename("rd")], axis=1, sort=True
    ).dropna()
    us_tfp_rd = us_tfp_rd.loc[(us_tfp_rd.index >= 1996) & (us_tfp_rd.index <= 2023)]
    us_tfp_rd_fit = stats.ols_fit(us_tfp_rd["tfp_g"], us_tfp_rd["rd"], cov_type="HC1")

    # Cleaned cross-country conditional R&D growth regressions (1996–2010 vs 2011–2024)
    def _cs_rd_growth(t0: int, t1: int) -> dict[str, Any]:
        y0 = _wb_year_slice(gdp_df, t0)
        y1 = _wb_year_slice(gdp_df, t1)
        rd_m = _wb_period_mean(rd_wb_df, t0, t1)
        cs = pd.concat(
            [y0.rename("y0"), y1.rename("y1"), rd_m.rename("rd")],
            axis=1,
            sort=True,
        ).dropna()
        cs = cs.loc[(cs["y0"] > 0) & (cs["y1"] > 0)].copy()
        cs["g"] = (100.0 / float(t1 - t0)) * np.log(cs["y1"] / cs["y0"])
        cs["ln_y0"] = np.log(cs["y0"])
        return stats.ols_fit(cs["g"], cs[["rd", "ln_y0"]], cov_type="HC1")

    cs_rd_1 = _cs_rd_growth(1996, 2010)
    cs_rd_2 = _cs_rd_growth(2011, 2024)

    brk = stats.chow_welch_break_test(
        fe_orig["coef"],
        fe_orig["se"],
        fe_orig["nobs"],
        fe_mod["coef"],
        fe_mod["se"],
        fe_mod["nobs"],
        break_year=1996,
    )
    verdict = stats.classify_verdict(
        fe_orig["coef"],
        fe_mod["coef"],
        _clip_p(fe_mod["pvalue"]),
        brk["p_value"],
    )

    # 3. Single-%-axis "scissors" chart 1965..2024
    oecd_mean_gr = oecd.groupby("year")["gr"].mean().sort_index()
    oecd_roll5 = oecd_mean_gr.rolling(5).mean()
    tfp_roll5 = tfp_g.rolling(5).mean()

    years = list(range(1965, 2025))
    focal_pts = [ChartPoint(x=str(yr), y=_clean_float(oecd_roll5.get(yr), 4)) for yr in years]
    tfp_pts = [
        ChartPoint(
            x=str(yr),
            y=_clean_float(tfp_roll5.get(yr), 4) if yr <= 2023 else None,
        )
        for yr in years
    ]
    oecd_rd_pts = [
        ChartPoint(
            x=str(yr),
            y=_clean_float(oecd_rd_mean.get(yr), 4) if 1996 <= yr <= 2023 else None,
        )
        for yr in years
    ]
    us_rd_pts = [
        ChartPoint(
            x=str(yr),
            y=_clean_float(us_rd_series.get(yr), 4) if 1996 <= yr <= 2023 else None,
        )
        for yr in years
    ]

    rd_1996 = float(oecd_rd_mean.loc[1996])
    rd_2023 = float(oecd_rd_mean.loc[2023])
    us_rd_1996 = float(us_rd_series.loc[1996])
    us_rd_2023 = float(us_rd_series.loc[2023])
    pat_1980_k = float(oecd_pat.loc[1980]) / 1000.0
    pat_2024_k = float(oecd_pat.loc[2024]) / 1000.0

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Growth rate & R&D intensity",
        y_unit="%",
        zero_baseline=True,
        original_window_band=("1965", "1988"),
        regime_markers=[
            RegimeMarker(x="1973", label="End of post-war boom"),
            RegimeMarker(x="1988", label="End of Jones sample"),
            RegimeMarker(x="1996", label="Modern R&D panel start"),
            RegimeMarker(x="2008", label="Global Financial Crisis"),
        ],
        callouts=[
            ChartCallout(
                x="1970",
                y=_pt_y(focal_pts, "1970"),
                title=f"OECD-17 growth ({float(oecd_roll5.loc[1970]):.2f}%/yr)",
                subtitle=f"1961–1988 trend: {_fmt_num(fe_orig['coef'], 3)} pp/yr²",
            ),
            ChartCallout(
                x="2023",
                y=_pt_y(us_rd_pts, "2023"),
                title=f"US R&D reaches {us_rd_2023:.2f}% GDP",
                subtitle=f"OECD-17 R&D climbed {rd_1996:.2f}% → {rd_2023:.2f}% with falling growth",
            ),
        ],
        series=[
            ChartSeries(
                id="oecd17_gdppc_growth_5y",
                label="OECD-17 real GDP per capita growth (5-yr rolling mean, %)",
                role="focal",
                points=focal_pts,
            ),
            ChartSeries(
                id="us_pwt_tfp_5y",
                label="US PWT TFP growth (5-yr rolling mean, ends 2023)",
                role="baseline",
                points=tfp_pts,
            ),
            ChartSeries(
                id="oecd17_rd_pct_gdp",
                label="OECD-17 mean R&D expenditure (% of GDP, 1996–2023)",
                role="context",
                points=oecd_rd_pts,
            ),
            ChartSeries(
                id="us_rd_pct_gdp",
                label="US R&D expenditure (% of GDP, 1996–2023)",
                role="context",
                points=us_rd_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in focal_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1961–1988",
        n_obs=fe_orig["nobs"],
        estimate=fe_orig["coef"],
        std_error=fe_orig["se"],
        p_value=_clip_p(fe_orig["pvalue"]),
        r_squared=fe_orig["r2_within"],
        extra={
            "n_countries": float(fe_orig["n_entities"]),
            "us_pwt_tfp_mean_1955_1988": round(
                float(tfp_g.loc[(tfp_g.index >= 1955) & (tfp_g.index <= 1988)].mean()), 4
            ),
            "oecd17_patents_1980_k": round(pat_1980_k, 1),
        },
    )
    mod_stats = PeriodStats(
        window="1996–2024",
        n_obs=fe_mod["nobs"],
        estimate=fe_mod["coef"],
        std_error=fe_mod["se"],
        p_value=_clip_p(fe_mod["pvalue"]),
        r_squared=fe_mod["r2_within"],
        extra={
            "n_countries": float(fe_mod["n_entities"]),
            "oecd17_fe_growth_on_rd_beta": round(fe_rd["coef"], 4),
            "oecd17_fe_growth_on_rd_p": round(fe_rd["pvalue"], 6),
            "oecd17_rd_1996_pct": round(rd_1996, 3),
            "oecd17_rd_2023_pct": round(rd_2023, 3),
            "us_rd_1996_pct": round(us_rd_1996, 3),
            "us_rd_2023_pct": round(us_rd_2023, 3),
            "oecd17_patents_2024_k": round(pat_2024_k, 1),
            "us_tfp_on_rd_beta": round(us_tfp_rd_fit["coef"], 4),
            "us_tfp_on_rd_p": round(us_tfp_rd_fit["pvalue"], 4),
            "cs_rd_1996_2010_beta": round(cs_rd_1["coef"], 4),
            "cs_rd_2011_2024_beta": round(cs_rd_2["coef"], 4),
            "wb_rd_outliers_dropped": float(wb_rd_outliers),
            "wb_rd_cleaned_max_pct": round(float(rd_wb_df["value"].max()), 3),
        },
    )

    data_sources = [
        gdp_meta.to_source_record(
            label="World Bank real GDP per capita (NY.GDP.PCAP.KD)",
            transformation="Filtered to OECD-17 frontier economies; consecutive annual log growth 1961–2024",
        ),
        rd_wb_meta.to_source_record(
            label="World Bank R&D expenditure % GDP (GB.XPD.RSDV.GD.ZS)",
            transformation=(
                f"Filtered to real countries and 0 < value <= 15.0 (dropped {wb_rd_outliers} "
                "corrupt Venezuela redenomination rows up to 3.17e10%)"
            ),
        ),
        pat_meta.to_source_record(
            label="World Bank resident patent applications (IP.PAT.RESD)",
            transformation="Filtered to OECD-17 economies; aggregate frontier patenting volume 1980–2024",
        ),
        rd_owid_meta.to_source_record(
            label="OWID R&D expenditure % GDP (research-and-development-expenditure-of-gdp)",
            transformation="Filtered to OECD-17 countries; annual R&D share 1996–2023 for within-country FE check",
        ),
        tfp_us_meta.to_source_record(
            label="FRED Penn World Table US TFP index (RTFPNAUSA632NRUG)",
            transformation="Annual log growth 1955–2023 (null in 2024) for US frontier productivity cross-check",
        ),
    ]

    ratio = fe_mod["coef"] / fe_orig["coef"]
    verdict_rationale = (
        f"Jones's (1995) refutation of scale effects is confirmed: frontier OECD-17 real GDP per "
        f"capita growth continued trending downward ({fe_orig['coef']:.4f} pp/yr² in 1961–1988 vs "
        f"{fe_mod['coef']:.4f} pp/yr² in 1996–2024, p = {_fmt_p(fe_mod['pvalue'])}, ratio {ratio:.2f}, "
        f"Welch break p = {_fmt_p(brk['p_value'])}) even as R&D intensity and patenting surged."
    )

    evolution_narrative = (
        f"First-generation endogenous growth models predicted that expanding the share of resources "
        f"devoted to research and development would permanently accelerate frontier growth. Charles "
        f"Jones (1995) punctured that scale-effect prediction by noting that post-war OECD economies "
        f"poured steadily more scientists and funding into R&D while aggregate productivity growth "
        f"failed to accelerate. Replicating Jones's frontier test across 17 advanced OECD economies "
        f"with country fixed effects and entity-clustered standard errors shows a negative growth "
        f"trend of {fe_orig['coef']:.4f} percentage points per year squared over 1961–1988 "
        f"(SE {fe_orig['se']:.4f}, p = {_fmt_p(fe_orig['pvalue'])}, n = {fe_orig['nobs']}).\n\n"
        f"Over 1996–2024, the same scissors pattern intensified. Mean OECD-17 R&D expenditure climbed "
        f"from {rd_1996:.2f}% to {rd_2023:.2f}% of GDP—with US R&D rising from {us_rd_1996:.2f}% to "
        f"{us_rd_2023:.2f}%—while annual OECD-17 resident patent applications nearly doubled from "
        f"{pat_1980_k:.1f}k in 1980 to {pat_2024_k:.1f}k in 2024. Yet frontier per-capita growth "
        f"continued trending negatively at {fe_mod['coef']:.4f} pp/yr² (SE {fe_mod['se']:.4f}, "
        f"p = {_fmt_p(fe_mod['pvalue'])}, Welch break p = {_fmt_p(brk['p_value'])}), and within-country "
        f"OECD-17 fixed-effects regressions of growth on R&D intensity yield a negative coefficient "
        f"({fe_rd['coef']:.2f}, p = {_fmt_p(fe_rd['pvalue'])}); US PWT TFP growth likewise shows no "
        f"positive response to rising US R&D ({us_tfp_rd_fit['coef']:+.2f}, p = {_fmt_p(us_tfp_rd_fit['pvalue'])}).\n\n"
        f"Hygiene checks on World Bank R&D series (GB.XPD.RSDV.GD.ZS) also flagged {wb_rd_outliers} "
        f"corrupt Venezuela redenomination entries exceeding 15% of GDP (up to 3.17×10¹⁰%), which were "
        f"filtered out prior to cross-country verification (cleaned max {float(rd_wb_df['value'].max()):.2f}%). "
        f"While higher R&D remains positively associated with cross-country catch-up in 2011–2024 "
        f"(β = {cs_rd_2['coef']:+.3f}), at the technological frontier ideas are indeed getting harder "
        f"to find—vindicating semi-endogenous growth theory."
    )

    return _build_detail(
        rep_id="REP-04",
        original_window="1961–1988",
        modern_window="1996–2024",
        metric_name="OECD-17 frontier growth time trend",
        metric_unit="pp/yr²",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Surging R&D intensity still fails to lift frontier growth",
        methodology_summary=(
            "One-way country fixed-effects OLS (entity-clustered SEs) of consecutive annual real "
            "GDP per capita growth on a linear time trend across 17 frontier OECD economies "
            "(1961–1988 vs 1996–2024), paired with within-country R&D % GDP regressions, US PWT "
            "TFP checks, and cleaned global WB R&D cross-sections (excluding corrupt GB.XPD.RSDV.GD.ZS > 15%)."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-05 — Acemoglu, Naidu, Restrepo & Robinson (2019): Democracy & Growth
# ---------------------------------------------------------------------------


def run_rep_05() -> ReplicationDetail:
    reg_raw, reg_meta = owid.get_chart("political-regime")
    vdem_raw, vdem_meta = owid.get_chart("electoral-democracy-index")
    mad_raw, mad_meta = owid.get_chart("gdp-per-capita-maddison-project-database")
    gdp_raw, gdp_meta = worldbank.get_indicator("NY.GDP.PCAP.KD")

    reg_df = owid.filter_countries_only(reg_raw)[["code", "year", "regime_row_owid"]].copy()
    dem_labels = {"Electoral democracy", "Liberal democracy"}
    aut_labels = {"Closed autocracy", "Electoral autocracy"}
    reg_df = reg_df.loc[reg_df["regime_row_owid"].isin(dem_labels | aut_labels)].copy()
    reg_df["dem"] = reg_df["regime_row_owid"].isin(dem_labels).astype(float)

    vdem_df = owid.filter_countries_only(vdem_raw)[
        ["code", "year", "electdem_vdem__estimate_best"]
    ].dropna().copy()
    vdem_df["dem_vdem"] = (vdem_df["electdem_vdem__estimate_best"] >= 0.5).astype(float)

    gdp_df = (
        worldbank.filter_countries_only(gdp_raw)
        .rename(columns={"iso3": "code"})[["code", "year", "value"]]
        .dropna()
        .copy()
    )
    gdp_df = gdp_df.loc[gdp_df["value"] > 0].copy()
    gdp_df["y"] = 100.0 * np.log(gdp_df["value"])

    mad_df = (
        owid.filter_countries_only(mad_raw)[["code", "year", "gdp_per_capita"]]
        .dropna()
        .copy()
    )
    mad_df = mad_df.loc[mad_df["gdp_per_capita"] > 0].copy()
    mad_df["y"] = 100.0 * np.log(mad_df["gdp_per_capita"])

    def _prepare_lp_panel(y_panel: pd.DataFrame, d_panel: pd.DataFrame, d_col: str) -> pd.DataFrame:
        p = pd.merge(
            y_panel[["code", "year", "y"]],
            d_panel[["code", "year", d_col]].rename(columns={d_col: "dem"}),
            on=["code", "year"],
            how="inner",
        ).sort_values(["code", "year"]).reset_index(drop=True)
        g = p.groupby("code")
        p["yr_l1"] = g["year"].shift(1)
        p["yr_l4"] = g["year"].shift(4)
        p["dem_l1"] = g["dem"].shift(1)
        for lag in range(1, 5):
            p[f"y_l{lag}"] = g["y"].shift(lag)
        p["consec_pre"] = (p["year"] - p["yr_l1"] == 1) & (p["year"] - p["yr_l4"] == 4)
        p["trans"] = ((p["dem"] == 1.0) & (p["dem_l1"] == 0.0) & (p["year"] - p["yr_l1"] == 1)).astype(float)
        return p

    panel_wb = _prepare_lp_panel(gdp_df, reg_df, "dem")
    panel_vdem = _prepare_lp_panel(gdp_df, vdem_df, "dem_vdem")
    panel_mad = _prepare_lp_panel(mad_df, reg_df, "dem")

    def _estimate_lp_horizon(
        panel: pd.DataFrame,
        h: int,
        start_yr: int,
        end_yr: int,
        *,
        include_lags: bool = True,
    ) -> dict[str, float]:
        # Build target y_{t+h} - y_{t-1} via exact year join (guarantees no missing-year shift jumps)
        target_tbl = panel[["code", "year", "y"]].copy()
        target_tbl["year"] = target_tbl["year"] - h
        target_tbl = target_tbl.rename(columns={"y": "y_target"})

        sub = panel.loc[
            (panel["year"] >= start_yr)
            & (panel["year"] <= end_yr)
            & (panel["dem_l1"] == 0.0)
            & panel["consec_pre"]
        ].copy()
        sub = pd.merge(sub, target_tbl, on=["code", "year"], how="inner")
        sub["dy"] = sub["y_target"] - sub["y_l1"]

        req_cols = ["dy", "trans"] + (["y_l1", "y_l2", "y_l3", "y_l4"] if include_lags else [])
        sub = sub.dropna(subset=req_cols).reset_index(drop=True)
        n_trans = int((sub["trans"] == 1.0).sum())
        if len(sub) < 10 or n_trans < 2:
            return {"coef": float("nan"), "se": float("nan"), "p_value": float("nan"), "r2": float("nan"), "nobs": float(len(sub)), "n_trans": float(n_trans)}

        yr_dummies = pd.get_dummies(sub["year"], prefix="yr", drop_first=True, dtype=float)
        x_base = sub[["trans"] + (["y_l1", "y_l2", "y_l3", "y_l4"] if include_lags else [])]
        X = sm.add_constant(pd.concat([x_base, yr_dummies], axis=1, sort=False), has_constant="add")
        res = sm.OLS(sub["dy"].to_numpy(dtype=float), X.to_numpy(dtype=float)).fit(
            cov_type="cluster",
            cov_kwds={"groups": sub["code"].to_numpy()},
        )
        # trans is index 1 after const
        coef = float(res.params[1])
        se = float(res.bse[1])
        pval = float(res.pvalues[1])
        return {
            "coef": coef,
            "se": se,
            "p_value": float(min(1.0, max(0.0, pval))),
            "r2": float(res.rsquared),
            "nobs": float(int(res.nobs)),
            "n_trans": float(n_trans),
        }

    orig_h20 = _estimate_lp_horizon(panel_wb, 20, 1960, 2000, include_lags=True)
    orig_full_h20 = _estimate_lp_horizon(panel_wb, 20, 1960, 2010, include_lags=True)
    mod_h20 = _estimate_lp_horizon(panel_wb, 20, 2001, 2025, include_lags=True)
    mod_h10 = _estimate_lp_horizon(panel_wb, 10, 2001, 2025, include_lags=True)
    mod_h15 = _estimate_lp_horizon(panel_wb, 15, 2001, 2025, include_lags=True)
    vdem_orig = _estimate_lp_horizon(panel_vdem, 20, 1960, 2000, include_lags=True)
    mad_orig = _estimate_lp_horizon(panel_mad, 20, 1960, 2000, include_lags=True)

    # Dynamic 4-lag TWFE cross-check via stats.panel_fe_ols
    twfe_orig_df = panel_wb.loc[
        (panel_wb["year"] >= 1960) & (panel_wb["year"] <= 2010) & panel_wb["consec_pre"]
    ].dropna(subset=["y", "dem", "y_l1", "y_l2", "y_l3", "y_l4"])
    twfe_mod_df = panel_wb.loc[
        (panel_wb["year"] >= 2001) & (panel_wb["year"] <= 2025) & panel_wb["consec_pre"]
    ].dropna(subset=["y", "dem", "y_l1", "y_l2", "y_l3", "y_l4"])

    twfe_orig = stats.panel_fe_ols(
        twfe_orig_df, "y", ["dem", "y_l1", "y_l2", "y_l3", "y_l4"], entity_col="code", time_col="year"
    )
    twfe_mod = stats.panel_fe_ols(
        twfe_mod_df, "y", ["dem", "y_l1", "y_l2", "y_l3", "y_l4"], entity_col="code", time_col="year"
    )
    orig_lr_denom = 1.0 - sum(twfe_orig["params"][f"y_l{i}"] for i in range(1, 5))
    mod_lr_denom = 1.0 - sum(twfe_mod["params"][f"y_l{i}"] for i in range(1, 5))
    twfe_orig_lr = twfe_orig["coef"] / orig_lr_denom if abs(orig_lr_denom) > 1e-6 else float("nan")
    twfe_mod_lr = twfe_mod["coef"] / mod_lr_denom if abs(mod_lr_denom) > 1e-6 else float("nan")

    brk = stats.chow_welch_break_test(
        orig_h20["coef"],
        orig_h20["se"],
        int(orig_h20["nobs"]),
        mod_h20["coef"],
        mod_h20["se"],
        int(mod_h20["nobs"]),
        break_year=2001,
    )
    verdict = stats.classify_verdict(
        orig_h20["coef"],
        mod_h20["coef"],
        mod_h20["p_value"],
        brk["p_value"],
    )

    # Full event-study curve h = -5..+20 (h = -1 anchored at 0.0; pre-trends omit collinear lags)
    horizons = list(range(-5, 21))
    mod_pts: list[ChartPoint] = []
    orig_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    for h in horizons:
        x_lbl = f"+{h}" if h > 0 else str(h)
        if h == -1:
            mod_pts.append(ChartPoint(x=x_lbl, y=0.0))
            orig_pts.append(ChartPoint(x=x_lbl, y=0.0))
        elif h < -1:
            r_o = _estimate_lp_horizon(panel_wb, h, 1960, 2000, include_lags=False)
            r_m = _estimate_lp_horizon(panel_wb, h, 2001, 2025, include_lags=False)
            orig_pts.append(ChartPoint(x=x_lbl, y=_clean_float(r_o["coef"], 4)))
            mod_pts.append(ChartPoint(x=x_lbl, y=_clean_float(r_m["coef"], 4)))
        else:
            r_o = _estimate_lp_horizon(panel_wb, h, 1960, 2000, include_lags=True)
            r_m = _estimate_lp_horizon(panel_wb, h, 2001, 2025, include_lags=True)
            orig_pts.append(ChartPoint(x=x_lbl, y=_clean_float(r_o["coef"], 4)))
            mod_pts.append(ChartPoint(x=x_lbl, y=_clean_float(r_m["coef"], 4)))
        zero_pts.append(ChartPoint(x=x_lbl, y=0.0))

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Years relative to democratisation (h)",
        y_label="Cumulative log GDP per capita effect",
        y_unit="%",
        zero_baseline=True,
        original_window_band=None,
        regime_markers=[
            RegimeMarker(x="0", label="Transition year (t = 0)"),
            RegimeMarker(x="+10", label="10-year horizon"),
        ],
        callouts=[
            ChartCallout(
                x="+10",
                y=_pt_y(mod_pts, "+10"),
                title=f"10-yr modern gain ({_fmt_num(mod_h10['coef'], 1, signed=True)}%)",
                subtitle=f"{int(mod_h10['n_trans'])} modern transitions (p = {_fmt_p(mod_h10['p_value'])})",
            ),
            ChartCallout(
                x="+20",
                y=_pt_y(mod_pts, "+20"),
                title=f"20-yr modern gain ({_fmt_num(mod_h20['coef'], 1, signed=True)}%)",
                subtitle=f"vs {_fmt_num(orig_h20['coef'], 1, signed=True)}% in 1960–2000 ({int(orig_h20['n_trans'])} episodes)",
            ),
        ],
        series=[
            ChartSeries(
                id="anrr_lp_modern",
                label="Modern democratisations (2001–2025, cumulative GDPpc effect)",
                role="focal",
                points=mod_pts,
            ),
            ChartSeries(
                id="anrr_lp_original",
                label="Original-era democratisations (1960–2000, cumulative GDPpc effect)",
                role="baseline",
                points=orig_pts,
            ),
            ChartSeries(
                id="zero_effect",
                label="No-effect baseline (0%)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in mod_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1960–2000",
        n_obs=int(orig_h20["nobs"]),
        estimate=orig_h20["coef"],
        std_error=orig_h20["se"],
        p_value=orig_h20["p_value"],
        r_squared=orig_h20["r2"],
        extra={
            "n_transitions": orig_h20["n_trans"],
            "full_1960_2010_h20_pct": round(orig_full_h20["coef"], 3),
            "full_1960_2010_h20_p": round(orig_full_h20["p_value"], 5),
            "full_1960_2010_transitions": orig_full_h20["n_trans"],
            "vdem_1960_2000_h20_pct": _clean_float(vdem_orig["coef"], 3),
            "maddison_1960_2000_h20_pct": _clean_float(mad_orig["coef"], 3),
            "twfe_sr_1960_2010_pct": round(twfe_orig["coef"], 4),
            "twfe_lr_1960_2010_pct": _clean_float(twfe_orig_lr, 3),
            "twfe_1960_2010_p": round(twfe_orig["pvalue"], 4),
        },
    )
    mod_stats = PeriodStats(
        window="2001–2025",
        n_obs=int(mod_h20["nobs"]),
        estimate=mod_h20["coef"],
        std_error=mod_h20["se"],
        p_value=mod_h20["p_value"],
        r_squared=mod_h20["r2"],
        extra={
            "n_transitions": mod_h20["n_trans"],
            "h10_effect_pct": round(mod_h10["coef"], 3),
            "h10_p_value": round(mod_h10["p_value"], 4),
            "h10_transitions": mod_h10["n_trans"],
            "h15_effect_pct": round(mod_h15["coef"], 3),
            "h15_p_value": round(mod_h15["p_value"], 4),
            "twfe_sr_2001_2025_pct": round(twfe_mod["coef"], 4),
            "twfe_lr_2001_2025_pct": _clean_float(twfe_mod_lr, 3),
            "twfe_2001_2025_p": round(twfe_mod["pvalue"], 4),
        },
    )

    data_sources = [
        reg_meta.to_source_record(
            label="OWID Regimes of the World classification (political-regime)",
            transformation="Filtered to ISO-3 countries; coded Electoral/Liberal democracy = 1 vs autocracy = 0",
        ),
        vdem_meta.to_source_record(
            label="OWID V-Dem electoral democracy index (electoral-democracy-index)",
            transformation="Filtered to ISO-3 countries; threshold >= 0.50 sensitivity check",
        ),
        mad_meta.to_source_record(
            label="OWID Maddison Project GDP per capita",
            transformation="Filtered to ISO-3 countries; historical 100*ln(GDPpc) cross-check",
        ),
        gdp_meta.to_source_record(
            label="World Bank real GDP per capita (NY.GDP.PCAP.KD)",
            transformation="Filtered to real countries; 100*ln(GDPpc) local projection event-study panel 1960–2025",
        ),
    ]

    ratio = mod_h20["coef"] / orig_h20["coef"]
    verdict_rationale = (
        f"The 20-year semiparametric democratisation gain remains positive and significant "
        f"({orig_h20['coef']:+.2f}% in 1960–2000 vs {mod_h20['coef']:+.2f}% in 2001–2025, "
        f"p = {_fmt_p(mod_h20['p_value'])}, Welch break p = {_fmt_p(brk['p_value'])}), but the "
        f"ratio ({ratio:.2f}) lies outside the 0.65–1.35 confirmation band amid wide uncertainty "
        f"on {int(mod_h20['n_trans'])} completed modern 20-year episodes and a weakened dynamic TWFE."
    )

    evolution_narrative = (
        f"Acemoglu, Naidu, Restrepo, and Robinson (2019) challenged decades of scepticism by showing "
        f"that transitions from autocracy to democracy lift real GDP per capita by roughly 20% over "
        f"the subsequent quarter-century. Estimating their Section IV semiparametric local projection "
        f"(controlling for four consecutive pre-transition GDP lags and year fixed effects with "
        f"country-clustered standard errors) across {int(orig_h20['n_trans'])} non-overlapping "
        f"1960–2000 transitions (n = {int(orig_h20['nobs'])}) yields a statistically significant "
        f"20-year cumulative gain of {orig_h20['coef']:+.2f}% (SE {orig_h20['se']:.2f}pp, "
        f"p = {_fmt_p(orig_h20['p_value'])}); extending to ANRR's full 1960–2010 window produces "
        f"{orig_full_h20['coef']:+.2f}% (p = {_fmt_p(orig_full_h20['p_value'])}, "
        f"{int(orig_full_h20['n_trans'])} transitions).\n\n"
        f"Tracking post-2000 transitions through 2025 reveals a nuanced picture that justifies a "
        f"partially confirmed verdict. Across the {int(mod_h20['n_trans'])} twenty-first-century "
        f"democratisations with a complete 20-year post-transition horizon (2001–2005 transitions "
        f"observed through 2021–2025, n = {int(mod_h20['nobs'])}), cumulative GDP per capita stands "
        f"{mod_h20['coef']:+.2f}% higher (SE {mod_h20['se']:.2f}pp, p = {_fmt_p(mod_h20['p_value'])}; "
        f"Welch break p = {_fmt_p(brk['p_value'])}), closely echoing ANRR's ~20% headline benchmark. "
        f"However, intermediate post-2000 horizons with broader transition counts are smaller and "
        f"statistically noisier: {mod_h10['coef']:+.2f}% at 10 years (p = {_fmt_p(mod_h10['p_value'])}, "
        f"{int(mod_h10['n_trans'])} transitions) and {mod_h15['coef']:+.2f}% at 15 years "
        f"(p = {_fmt_p(mod_h15['p_value'])}).\n\n"
        f"Moreover, a parametric four-lag dynamic two-way fixed-effects specification weakens sharply "
        f"after 2000 (short-run effect {twfe_mod['coef']:+.2f}%, p = {_fmt_p(twfe_mod['pvalue'])} vs "
        f"{twfe_orig['coef']:+.2f}% over 1960–2010), reflecting the wave of democratic backsliding and "
        f"fast-growing autocracies during the 2000s–2020s. Democratisation still appears growth-positive "
        f"over two-decade horizons, yet its modern confidence intervals remain substantially wider."
    )

    return _build_detail(
        rep_id="REP-05",
        original_window="1960–2000",
        modern_window="2001–2025",
        metric_name="20-yr cumulative GDP per capita effect of democratisation",
        metric_unit="%",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Long-run democratisation gains persist though dynamic panel weakens",
        methodology_summary=(
            "ANRR (2019, Section IV) semiparametric local projection event study of 100*ln(GDPpc) "
            "on democratisation transitions (OWID political-regime) conditioned on autocracy at t-1, "
            "four consecutive pre-treatment GDP lags, and year fixed effects with country-clustered SEs "
            "(1960–2000 vs 2001–2025 non-overlapping windows), alongside dynamic 4-lag TWFE and V-Dem checks."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-06 — Sachs & Warner (2001): The Curse of Natural Resources
# ---------------------------------------------------------------------------


def run_rep_06() -> ReplicationDetail:
    rents_raw, rents_meta = worldbank.get_indicator("NY.GDP.TOTL.RT.ZS")
    gdp_raw, gdp_meta = worldbank.get_indicator("NY.GDP.PCAP.KD")
    totg_raw, totg_meta = worldbank.get_indicator("NY.GDP.MKTP.KD.ZG")

    rents_df = worldbank.filter_countries_only(rents_raw)
    gdp_df = worldbank.filter_countries_only(gdp_raw)
    totg_df = worldbank.filter_countries_only(totg_raw)

    def _fit_sw(t0: int, t1: int) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
        r0 = _wb_year_slice(rents_df, t0)
        y0 = _wb_year_slice(gdp_df, t0)
        y1 = _wb_year_slice(gdp_df, t1)
        cs = pd.concat(
            [r0.rename("rents"), y0.rename("y0"), y1.rename("y1")],
            axis=1,
            sort=True,
        ).dropna()
        cs = cs.loc[(cs["y0"] > 0) & (cs["y1"] > 0)].copy()
        cs["g"] = (100.0 / float(t1 - t0)) * np.log(cs["y1"] / cs["y0"])
        cs["ln_y0"] = np.log(cs["y0"])
        cond = stats.ols_fit(cs["g"], cs[["rents", "ln_y0"]], cov_type="HC1")
        biv = stats.ols_fit(cs["g"], cs["rents"], cov_type="HC1")
        return cond, biv, cs

    orig_cond, orig_biv, orig_cs = _fit_sw(1970, 1989)
    orig_95, _, _ = _fit_sw(1970, 1995)
    mod_cond, mod_biv, mod_cs = _fit_sw(1996, 2024)
    mod_25, _, _ = _fit_sw(1996, 2025)

    # Total GDP growth cross-check using NY.GDP.MKTP.KD.ZG
    tot_orig = pd.concat(
        [
            _wb_year_slice(rents_df, 1970).rename("rents"),
            _wb_period_mean(totg_df, 1971, 1989).rename("g_tot"),
            np.log(_wb_year_slice(gdp_df, 1970)).rename("ln_y0"),
        ],
        axis=1,
        sort=True,
    ).dropna()
    tot_mod = pd.concat(
        [
            _wb_year_slice(rents_df, 1996).rename("rents"),
            _wb_period_mean(totg_df, 1997, 2024).rename("g_tot"),
            np.log(_wb_year_slice(gdp_df, 1996)).rename("ln_y0"),
        ],
        axis=1,
        sort=True,
    ).dropna()
    tot_fit_orig = stats.ols_fit(tot_orig["g_tot"], tot_orig[["rents", "ln_y0"]], cov_type="HC1")
    tot_fit_mod = stats.ols_fit(tot_mod["g_tot"], tot_mod[["rents", "ln_y0"]], cov_type="HC1")

    brk = stats.chow_welch_break_test(
        orig_cond["coef"],
        orig_cond["se"],
        orig_cond["nobs"],
        mod_cond["coef"],
        mod_cond["se"],
        mod_cond["nobs"],
        break_year=1996,
    )
    chow_f = stats.chow_f_test(
        orig_cs["g"],
        orig_cs[["rents", "ln_y0"]],
        mod_cs["g"],
        mod_cs[["rents", "ln_y0"]],
        break_year=1996,
    )
    verdict = stats.classify_verdict(
        orig_cond["coef"],
        mod_cond["coef"],
        _clip_p(mod_cond["pvalue"]),
        brk["p_value"],
    )

    # Annual rolling 15-year forward cross-sectional slopes 1970..2010 (ends 1985..2025)
    start_years = list(range(1970, 2011))
    cond_pts: list[ChartPoint] = []
    biv_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    for y0 in start_years:
        c_f, b_f, _ = _fit_sw(y0, y0 + 15)
        cond_pts.append(ChartPoint(x=str(y0), y=round(float(c_f["coef"]), 4)))
        biv_pts.append(ChartPoint(x=str(y0), y=round(float(b_f["coef"]), 4)))
        zero_pts.append(ChartPoint(x=str(y0), y=0.0))

    peak_pos_pt = max(cond_pts, key=lambda pt: pt.y if pt.y is not None else -999.0)
    trough_pt = min(cond_pts, key=lambda pt: pt.y if pt.y is not None else 999.0)

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Window start year (15-year forward horizon)",
        y_label="Growth penalty per 1% GDP resource rents",
        y_unit="pp/yr per 1% GDP",
        zero_baseline=True,
        original_window_band=("1970", "1980"),
        regime_markers=[
            RegimeMarker(x="1980", label="Oil shock peak"),
            RegimeMarker(x="1996", label="Commodity supercycle"),
            RegimeMarker(x="2008", label="Post-GFC / oil bust"),
        ],
        callouts=[
            ChartCallout(
                x=trough_pt.x,
                y=float(trough_pt.y or 0.0),
                title=f"Deepest curse ({float(trough_pt.y or 0.0):.3f})",
                subtitle=f"1970–1989 benchmark: {orig_cond['coef']:.3f} (p = {_fmt_p(orig_cond['pvalue'])})",
            ),
            ChartCallout(
                x=peak_pos_pt.x,
                y=float(peak_pos_pt.y or 0.0),
                title=f"Supercycle reversal ({float(peak_pos_pt.y or 0.0):+.3f})",
                subtitle=f"1996–2024 slope vanished to {mod_cond['coef']:.3f} (p = {_fmt_p(mod_cond['pvalue'])})",
            ),
        ],
        series=[
            ChartSeries(
                id="sw_cond_beta",
                label="Resource rents slope β (controlling for initial GDP per capita)",
                role="focal",
                points=cond_pts,
            ),
            ChartSeries(
                id="sw_biv_beta",
                label="Bivariate resource rents slope (no income control)",
                role="baseline",
                points=biv_pts,
            ),
            ChartSeries(
                id="zero_curse",
                label="Zero resource-curse threshold (β = 0)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in cond_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1970–1989",
        n_obs=orig_cond["nobs"],
        estimate=orig_cond["coef"],
        std_error=orig_cond["se"],
        p_value=_clip_p(orig_cond["pvalue"]),
        r_squared=orig_cond["r2"],
        extra={
            "bivariate_beta": round(orig_biv["coef"], 4),
            "bivariate_p": round(orig_biv["pvalue"], 4),
            "window_1970_1995_beta": round(orig_95["coef"], 4),
            "window_1970_1995_p": round(orig_95["pvalue"], 5),
            "total_gdp_growth_beta": round(tot_fit_orig["coef"], 4),
        },
    )
    mod_stats = PeriodStats(
        window="1996–2024",
        n_obs=mod_cond["nobs"],
        estimate=mod_cond["coef"],
        std_error=mod_cond["se"],
        p_value=_clip_p(mod_cond["pvalue"]),
        r_squared=mod_cond["r2"],
        extra={
            "bivariate_beta": round(mod_biv["coef"], 4),
            "bivariate_p": round(mod_biv["pvalue"], 4),
            "window_1996_2025_beta": round(mod_25["coef"], 4),
            "window_1996_2025_p": round(mod_25["pvalue"], 4),
            "total_gdp_growth_beta": round(tot_fit_mod["coef"], 4),
            "chow_f_stat": round(float(chow_f["statistic"] or 0.0), 3),
            "chow_f_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        rents_meta.to_source_record(
            label="World Bank total natural resources rents % GDP (NY.GDP.TOTL.RT.ZS)",
            transformation="Filtered to 217 real countries; initial rents at t0 (1970, 1996, and 1970–2010 rolling starts)",
        ),
        gdp_meta.to_source_record(
            label="World Bank real GDP per capita (NY.GDP.PCAP.KD)",
            transformation="Filtered to real countries; annualised log GDP per capita growth and initial log income control",
        ),
        totg_meta.to_source_record(
            label="World Bank annual real GDP growth (NY.GDP.MKTP.KD.ZG)",
            transformation="Filtered to real countries; aggregate GDP growth robustness check",
        ),
    ]

    verdict_rationale = (
        f"The Sachs–Warner resource-curse slope collapsed from {orig_cond['coef']:.4f} pp/yr per "
        f"1% GDP rents in 1970–1989 (p = {_fmt_p(orig_cond['pvalue'])}) to a statistically null "
        f"{mod_cond['coef']:.4f} in 1996–2024 (p = {_fmt_p(mod_cond['pvalue'])}, |β_mod| < 20% "
        f"of |β_orig| with p > 0.20, Welch break p = {_fmt_p(brk['p_value'])})."
    )

    evolution_narrative = (
        f"Jeffrey Sachs and Andrew Warner (1995, 2001) famously documented an inverse relationship "
        f"between natural resource wealth and subsequent growth across 1970–1989, attributing this "
        f"'resource curse' to Dutch disease, real exchange-rate appreciation, and institutional rent "
        f"seeking. Replicating their regression across {orig_cond['nobs']} countries using World Bank "
        f"initial 1970 natural resource rents (% of GDP) and controlling for initial log GDP per "
        f"capita confirms a sharp, highly significant growth penalty of {orig_cond['coef']:.4f} "
        f"percentage points per year for each percentage point of resource rents (SE {orig_cond['se']:.4f}, "
        f"p = {_fmt_p(orig_cond['pvalue'])}, R² = {orig_cond['r2']:.3f}).\n\n"
        f"In the post-1995 global economy, that universal curse vanishes. Across {mod_cond['nobs']} "
        f"countries over 1996–2024, the conditional resource-rents slope shrinks by more than four-fifths "
        f"to {mod_cond['coef']:.4f} (SE {mod_cond['se']:.4f}, p = {_fmt_p(mod_cond['pvalue'])}; "
        f"bivariate slope {mod_biv['coef']:.4f}, p = {_fmt_p(mod_biv['pvalue'])}), triggering a decisive "
        f"structural break (Welch t = {brk['statistic']:+.2f}, p = {_fmt_p(brk['p_value'])}; Chow F = "
        f"{float(chow_f['statistic'] or 0.0):.2f}, p = {_fmt_p(chow_f['p_value'])}). Extending one "
        f"year further to 2025 or substituting total GDP growth leaves the null intact.\n\n"
        f"Rolling 15-year cross-sections from 1970 through 2010 reveal why Sachs and Warner's result "
        f"was regime-dependent rather than immutable. The 1970s–1980s sample coincided with the post-1980 "
        f"commodity collapse, whereas China's industrialisation sparked a two-decade commodity supercycle "
        f"that pushed the rolling slope slightly positive ({float(peak_pos_pt.y or 0.0):+.3f} starting "
        f"in {peak_pos_pt.x}). Only after the 2014 oil crash did a modest negative drag re-emerge in "
        f"late-starting windows, underscoring that commodity cycles and sovereign-wealth governance—not "
        f"geology alone—determine resource-exporter performance."
    )

    return _build_detail(
        rep_id="REP-06",
        original_window="1970–1989",
        modern_window="1996–2024",
        metric_name="Growth slope on initial natural resource rents",
        metric_unit="pp/yr per 1% GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Resource curse vanished during the commodity supercycle",
        methodology_summary=(
            "Cross-country Sachs-Warner HC1 OLS of annualised real GDP per capita growth on initial "
            "natural resource rents (% GDP, WB NY.GDP.TOTL.RT.ZS) controlling for initial log GDP "
            "per capita (1970–1989 vs 1996–2024), supplemented by rolling 15-year cross-sections "
            "(1970–2010 starts ending 1985–2025) and total GDP growth checks."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-07 — Preston (1975) / Bloom, Canning & Sevilla (2004): Preston Curve
# ---------------------------------------------------------------------------


def run_rep_07() -> ReplicationDetail:
    le_owid_raw, le_owid_meta = owid.get_chart("life-expectancy-vs-gdp-per-capita")
    cm_owid_raw, cm_owid_meta = owid.get_chart("child-mortality-gdp-per-capita")
    le_wb_raw, le_wb_meta = worldbank.get_indicator("SP.DYN.LE00.IN")
    ppp_wb_raw, ppp_wb_meta = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")

    le_owid = owid.filter_countries_only(le_owid_raw)
    cm_owid = owid.filter_countries_only(cm_owid_raw)
    le_wb = worldbank.filter_countries_only(le_wb_raw)
    ppp_wb = worldbank.filter_countries_only(ppp_wb_raw)

    def _fit_preston_owid(year: int) -> tuple[dict[str, Any], pd.DataFrame]:
        sub = le_owid.loc[
            (le_owid["year"] == year)
            & le_owid["life_expectancy_0"].notna()
            & le_owid["gdp_per_capita"].notna()
            & (le_owid["gdp_per_capita"] > 0)
        ].copy()
        sub["ln_gdp"] = np.log(sub["gdp_per_capita"])
        fit = stats.ols_fit(sub["life_expectancy_0"], sub["ln_gdp"], cov_type="HC1")
        pred_10k = float(fit["params"]["const"] + fit["coef"] * math.log(10000.0))
        fit["pred_10k"] = pred_10k
        return fit, sub

    def _fit_preston_wb(year: int) -> dict[str, Any]:
        le_y = _wb_year_slice(le_wb, year)
        gdp_y = _wb_year_slice(ppp_wb, year)
        sub = pd.concat([le_y.rename("le"), gdp_y.rename("gdp")], axis=1, sort=True).dropna()
        sub = sub.loc[sub["gdp"] > 0].copy()
        sub["ln_gdp"] = np.log(sub["gdp"])
        fit = stats.ols_fit(sub["le"], sub["ln_gdp"], cov_type="HC1")
        fit["pred_10k"] = float(fit["params"]["const"] + fit["coef"] * math.log(10000.0))
        return fit

    def _fit_child_mort(year: int) -> dict[str, Any]:
        sub = cm_owid.loc[
            (cm_owid["year"] == year)
            & cm_owid["child_mortality_rate"].notna()
            & cm_owid["gdp_per_capita"].notna()
            & (cm_owid["gdp_per_capita"] > 0)
        ].copy()
        sub["ln_gdp"] = np.log(sub["gdp_per_capita"])
        fit = stats.ols_fit(sub["child_mortality_rate"], sub["ln_gdp"], cov_type="HC1")
        fit["pred_10k"] = float(fit["params"]["const"] + fit["coef"] * math.log(10000.0))
        return fit

    orig_fit, orig_df = _fit_preston_owid(1970)
    owid_1960, _ = _fit_preston_owid(1960)
    owid_1995, _ = _fit_preston_owid(1995)
    mod_fit, mod_df = _fit_preston_owid(2022)
    wb_1990 = _fit_preston_wb(1990)
    wb_2024 = _fit_preston_wb(2024)
    cm_1970 = _fit_child_mort(1970)
    cm_2022 = _fit_child_mort(2022)

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=1995,
    )
    chow_f = stats.chow_f_test(
        orig_df["life_expectancy_0"],
        orig_df["ln_gdp"],
        mod_df["life_expectancy_0"],
        mod_df["ln_gdp"],
        break_year=1995,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Chronological annual Preston semi-log slope 1960..2024 (Maddison ends 2022 -> null 2023-24; WB starts 1990 -> null 1960-89)
    years = list(range(1960, 2025))
    owid_pts: list[ChartPoint] = []
    wb_pts: list[ChartPoint] = []
    bench_pts: list[ChartPoint] = []
    for yr in years:
        if yr <= 2022:
            f_o, _ = _fit_preston_owid(yr)
            owid_pts.append(ChartPoint(x=str(yr), y=round(float(f_o["coef"]), 4)))
        else:
            owid_pts.append(ChartPoint(x=str(yr), y=None))
        if yr >= 1990:
            f_w = _fit_preston_wb(yr)
            wb_pts.append(ChartPoint(x=str(yr), y=round(float(f_w["coef"]), 4)))
        else:
            wb_pts.append(ChartPoint(x=str(yr), y=None))
        bench_pts.append(ChartPoint(x=str(yr), y=round(float(orig_fit["coef"]), 4)))

    upward_shift_10k = mod_fit["pred_10k"] - orig_fit["pred_10k"]
    wb_shift_10k = wb_2024["pred_10k"] - wb_1990["pred_10k"]

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Cross-section year",
        y_label="Preston semi-log slope β (life expectancy per log GDPpc)",
        y_unit="years per log GDP",
        zero_baseline=True,
        original_window_band=("1960", "1990"),
        regime_markers=[
            RegimeMarker(x="1970", label="Preston benchmark"),
            RegimeMarker(x="1995", label="Global vaccine & HIV shift"),
            RegimeMarker(x="2020", label="COVID-19 shock"),
        ],
        callouts=[
            ChartCallout(
                x="1970",
                y=_pt_y(owid_pts, "1970"),
                title=f"1970 Preston slope ({orig_fit['coef']:.2f} yrs)",
                subtitle=f"Predicted LE at $10k GDPpc: {orig_fit['pred_10k']:.1f} years",
            ),
            ChartCallout(
                x="2022",
                y=_pt_y(owid_pts, "2022"),
                title=f"2022 slope flattened ({mod_fit['coef']:.2f} yrs)",
                subtitle=f"LE at $10k rose +{upward_shift_10k:.1f} yrs to {mod_fit['pred_10k']:.1f}",
            ),
        ],
        series=[
            ChartSeries(
                id="preston_slope_owid",
                label="Preston semi-log slope (OWID Maddison PPP, 1960–2022)",
                role="focal",
                points=owid_pts,
            ),
            ChartSeries(
                id="preston_slope_wb",
                label="Preston semi-log slope (World Bank PPP, 1990–2024)",
                role="baseline",
                points=wb_pts,
            ),
            ChartSeries(
                id="preston_1970_benchmark",
                label="1970 Preston slope benchmark",
                role="threshold",
                points=bench_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in owid_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1970",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "pred_le_at_10k_yrs": round(orig_fit["pred_10k"], 2),
            "owid_1960_beta": round(owid_1960["coef"], 3),
            "owid_1960_pred_10k_yrs": round(owid_1960["pred_10k"], 2),
            "owid_1995_beta": round(owid_1995["coef"], 3),
            "owid_1995_pred_10k_yrs": round(owid_1995["pred_10k"], 2),
            "child_mort_1970_slope": round(cm_1970["coef"], 3),
            "child_mort_1970_at_10k_pct": round(cm_1970["pred_10k"], 2),
        },
    )
    mod_stats = PeriodStats(
        window="2022",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "pred_le_at_10k_yrs": round(mod_fit["pred_10k"], 2),
            "upward_shift_at_10k_yrs": round(upward_shift_10k, 2),
            "wb_2024_beta": round(wb_2024["coef"], 3),
            "wb_2024_se": round(wb_2024["se"], 3),
            "wb_2024_r2": round(wb_2024["r2"], 4),
            "wb_2024_n": float(wb_2024["nobs"]),
            "wb_2024_pred_10k_yrs": round(wb_2024["pred_10k"], 2),
            "wb_1990_to_2024_shift_yrs": round(wb_shift_10k, 2),
            "child_mort_2022_slope": round(cm_2022["coef"], 3),
            "child_mort_2022_at_10k_pct": round(cm_2022["pred_10k"], 2),
            "chow_f_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        le_owid_meta.to_source_record(
            label="OWID life expectancy vs Maddison GDP per capita",
            transformation="Filtered to ISO-3 countries; annual semi-log OLS 1960–2022 (null 2023–2024)",
        ),
        cm_owid_meta.to_source_record(
            label="OWID child mortality vs GDP per capita",
            transformation="Filtered to ISO-3 countries; 1970 vs 2022 semi-log child mortality cross-check",
        ),
        le_wb_meta.to_source_record(
            label="World Bank life expectancy at birth (SP.DYN.LE00.IN)",
            transformation="Filtered to 217 real countries; paired with WB PPP GDPpc 1990–2024",
        ),
        ppp_wb_meta.to_source_record(
            label="World Bank PPP real GDP per capita (NY.GDP.PCAP.PP.KD)",
            transformation="Filtered to real countries; log GDP per capita 1990–2024 live cross-check",
        ),
    ]

    ratio = mod_fit["coef"] / orig_fit["coef"]
    verdict_rationale = (
        f"The Preston semi-log slope flattened substantially from {orig_fit['coef']:.2f} years per "
        f"log GDP unit in 1970 to {mod_fit['coef']:.2f} in 2022 (ratio {ratio:.2f} < 0.65, Welch "
        f"break p = {_fmt_p(brk['p_value'])}), while the curve shifted upward by +{upward_shift_10k:.1f} "
        f"years at $10,000 GDP per capita."
    )

    evolution_narrative = (
        f"Samuel Preston (1975) and later Bloom, Canning, and Sevilla (2004) highlighted both the "
        f"tight concave link between national income and longevity and the steady upward drift of "
        f"the curve driven by public-health diffusion. Fitting the semi-log Preston regression on "
        f"harmonised OWID Maddison PPP data in 1970 across {orig_fit['nobs']} countries yields a "
        f"steep slope of {orig_fit['coef']:.2f} years of life expectancy per log-unit increase in "
        f"GDP per capita (SE {orig_fit['se']:.2f}, R² = {orig_fit['r2']:.3f}), predicting "
        f"{orig_fit['pred_10k']:.1f} years of life expectancy at $10,000 GDP per capita.\n\n"
        f"By 2022 on the exact same Maddison PPP base ({mod_fit['nobs']} countries), the Preston "
        f"relationship underwent a profound structural shift. Predicted life expectancy at $10,000 "
        f"GDP per capita surged by +{upward_shift_10k:.1f} years to {mod_fit['pred_10k']:.1f} years "
        f"(and World Bank 2024 PPP data across {wb_2024['nobs']} countries confirms a +{wb_shift_10k:.1f}-year "
        f"upward leap from 1990 to {wb_2024['pred_10k']:.1f} years). Simultaneously, the income slope "
        f"flattened by {(1.0 - ratio) * 100:.1f}% to {mod_fit['coef']:.2f} years per log GDP unit "
        f"(SE {mod_fit['se']:.2f}, Welch break p = {_fmt_p(brk['p_value'])}; World Bank 2024 slope "
        f"{wb_2024['coef']:.2f}, R² = {wb_2024['r2']:.3f}).\n\n"
        f"Child mortality reveals the mechanism behind this regime shift: the semi-log child-mortality "
        f"gradient shrank by more than two-thirds from {cm_1970['coef']:.2f} in 1970 to "
        f"{cm_2022['coef']:.2f} in 2022, with predicted mortality at $10,000 falling from "
        f"{cm_1970['pred_10k']:.1f}% to {cm_2022['pred_10k']:.1f}%. Low-cost immunisation, oral "
        f"rehydration, antibiotics, and clean water decoupled basic survival from high domestic income, "
        f"lifting the global health floor even as richer nations face diminishing longevity returns."
    )

    return _build_detail(
        rep_id="REP-07",
        original_window="1970",
        modern_window="2022",
        metric_name="Preston semi-log slope (life expectancy on ln GDPpc)",
        metric_unit="years per log GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Preston curve shifted seven years higher while flattening",
        methodology_summary=(
            "Cross-sectional semi-log HC1 OLS of life expectancy at birth on log PPP GDP per "
            "capita comparing 1970 vs 2022 on OWID Maddison PPP (consistent PPP base, null in "
            "2023–2024), cross-checked against World Bank SP.DYN.LE00.IN + NY.GDP.PCAP.PP.KD "
            "(1990–2024) and OWID child mortality regressions."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-08 — King & Levine (1993) / Arcand-Berkes-Panizza (2015): Finance & Growth
# ---------------------------------------------------------------------------


def run_rep_08() -> ReplicationDetail:
    cred_raw, cred_meta = worldbank.get_indicator("FS.AST.PRVT.GD.ZS")
    mcap_raw, mcap_meta = worldbank.get_indicator("CM.MKT.LCAP.GD.ZS")
    gdp_raw, gdp_meta = worldbank.get_indicator("NY.GDP.PCAP.KD")

    cred_all = worldbank.filter_countries_only(cred_raw)
    # Explicit data-hygiene filter: drop corrupt SOM (7,600%) / SYR (2,527%) & micro-offshore spikes > 250%
    cred_outliers = int(((cred_all["value"] <= 0.0) | (cred_all["value"] > 250.0)).sum())
    cred_df = cred_all.loc[(cred_all["value"] > 0.0) & (cred_all["value"] <= 250.0)].copy()

    mcap_df = worldbank.filter_countries_only(mcap_raw)
    gdp_df = worldbank.filter_countries_only(gdp_raw)

    def _build_period_panel(start_years: Sequence[int], horizon: int) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for t0 in start_years:
            t1 = t0 + horizon
            c0 = _wb_year_slice(cred_df, t0) / 100.0
            y0 = _wb_year_slice(gdp_df, t0)
            y1 = _wb_year_slice(gdp_df, t1)
            sub = pd.concat(
                [c0.rename("cred"), y0.rename("y0"), y1.rename("y1")],
                axis=1,
                sort=True,
            ).dropna()
            sub = sub.loc[(sub["y0"] > 0) & (sub["y1"] > 0)].copy()
            sub["g"] = (100.0 / float(horizon)) * np.log(sub["y1"] / sub["y0"])
            sub["ln_y0"] = np.log(sub["y0"])
            sub["cred_sq"] = sub["cred"] ** 2
            sub["t0"] = t0
            frames.append(sub.reset_index().rename(columns={"index": "iso3"}))
        return pd.concat(frames, axis=0, ignore_index=True)

    orig_p10 = _build_period_panel([1965, 1975, 1985], 10)
    mod_p10 = _build_period_panel([1995, 2005, 2015], 10)
    orig_p10_alt = _build_period_panel([1960, 1970, 1980], 10)
    orig_p5 = _build_period_panel([1960, 1965, 1970, 1975, 1980, 1985, 1990], 5)
    mod_p5 = _build_period_panel([1995, 2000, 2005, 2010, 2015, 2020], 5)

    orig_lin = stats.ols_fit(orig_p10["g"], orig_p10[["cred", "ln_y0"]], cov_type="HC1")
    mod_lin = stats.ols_fit(mod_p10["g"], mod_p10[["cred", "ln_y0"]], cov_type="HC1")
    mod_quad = stats.ols_fit(
        mod_p10["g"], mod_p10[["cred", "cred_sq", "ln_y0"]], cov_type="HC1"
    )

    orig_lin_alt = stats.ols_fit(
        orig_p10_alt["g"], orig_p10_alt[["cred", "ln_y0"]], cov_type="HC1"
    )
    orig_lin_p5 = stats.ols_fit(orig_p5["g"], orig_p5[["cred", "ln_y0"]], cov_type="HC1")
    mod_quad_p5 = stats.ols_fit(
        mod_p5["g"], mod_p5[["cred", "cred_sq", "ln_y0"]], cov_type="HC1"
    )

    b1_q = float(mod_quad["params"]["cred"])
    b2_q = float(mod_quad["params"]["cred_sq"])
    tp_10y = (-b1_q / (2.0 * b2_q)) * 100.0 if b2_q < 0 else float("nan")
    me_150_10y = b1_q + 2.0 * b2_q * 1.50

    b1_5 = float(mod_quad_p5["params"]["cred"])
    b2_5 = float(mod_quad_p5["params"]["cred_sq"])
    tp_5y = (-b1_5 / (2.0 * b2_5)) * 100.0 if b2_5 < 0 else float("nan")
    me_150_5y = b1_5 + 2.0 * b2_5 * 1.50

    # Market cap control robustness on modern 10-year panel
    mcap_frames: list[pd.DataFrame] = []
    for t0 in [1995, 2005, 2015]:
        t1 = t0 + 10
        sub = pd.concat(
            [
                (_wb_year_slice(cred_df, t0) / 100.0).rename("cred"),
                (_wb_year_slice(mcap_df, t0) / 100.0).rename("mcap"),
                _wb_year_slice(gdp_df, t0).rename("y0"),
                _wb_year_slice(gdp_df, t1).rename("y1"),
            ],
            axis=1,
            sort=True,
        ).dropna()
        sub = sub.loc[(sub["y0"] > 0) & (sub["y1"] > 0)].copy()
        sub["g"] = 10.0 * np.log(sub["y1"] / sub["y0"])
        sub["ln_y0"] = np.log(sub["y0"])
        mcap_frames.append(sub)
    mcap_panel = pd.concat(mcap_frames, axis=0, ignore_index=True)
    mcap_fit = stats.ols_fit(
        mcap_panel["g"], mcap_panel[["mcap", "cred", "ln_y0"]], cov_type="HC1"
    )

    brk = stats.chow_welch_break_test(
        orig_lin["coef"],
        orig_lin["se"],
        orig_lin["nobs"],
        mod_lin["coef"],
        mod_lin["se"],
        mod_lin["nobs"],
        break_year=1995,
    )
    chow_f = stats.chow_f_test(
        orig_p10["g"],
        orig_p10[["cred", "ln_y0"]],
        mod_p10["g"],
        mod_p10[["cred", "ln_y0"]],
        break_year=1995,
    )
    verdict = stats.classify_verdict(
        orig_lin["coef"],
        mod_lin["coef"],
        _clip_p(mod_lin["pvalue"]),
        brk["p_value"],
    )

    # Chart: predicted 10-year real GDPpc growth across initial credit/GDP 10%..220%
    mean_lny_mod = float(mod_p10["ln_y0"].mean())
    mean_lny_orig = float(orig_p10["ln_y0"].mean())
    grid_pct = list(range(10, 221, 10))
    mod_curve_pts: list[ChartPoint] = []
    orig_curve_pts: list[ChartPoint] = []
    for pct in grid_pct:
        c = pct / 100.0
        y_mod = (
            mod_quad["params"]["const"]
            + b1_q * c
            + b2_q * (c**2)
            + mod_quad["params"]["ln_y0"] * mean_lny_mod
        )
        mod_curve_pts.append(ChartPoint(x=f"{pct}%", y=round(float(y_mod), 4)))
        if pct <= 120:
            y_orig = (
                orig_lin["params"]["const"]
                + orig_lin["params"]["cred"] * c
                + orig_lin["params"]["ln_y0"] * mean_lny_orig
            )
            orig_curve_pts.append(ChartPoint(x=f"{pct}%", y=round(float(y_orig), 4)))
        else:
            orig_curve_pts.append(ChartPoint(x=f"{pct}%", y=None))

    peak_grid_pct = int(round(tp_10y / 10.0) * 10)
    peak_grid_pct = max(10, min(220, peak_grid_pct))
    peak_y = float(
        next(pt.y for pt in mod_curve_pts if pt.x == f"{peak_grid_pct}%") or 0.0
    )
    end_y = float(mod_curve_pts[-1].y or 0.0)

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Initial private credit to GDP (%)",
        y_label="Predicted 10-year real GDP per capita growth",
        y_unit="% per year",
        zero_baseline=True,
        original_window_band=None,
        regime_markers=[
            RegimeMarker(
                x=f"{peak_grid_pct}%",
                label=f"Too-much-finance peak (~{tp_10y:.0f}%)",
            )
        ],
        callouts=[
            ChartCallout(
                x=f"{peak_grid_pct}%",
                y=_pt_y(mod_curve_pts, f"{peak_grid_pct}%"),
                title=f"Turning point ({tp_10y:.1f}% GDP)",
                subtitle=f"Quadratic β₂ = {_fmt_num(b2_q, 2)} (p = {_fmt_p(mod_quad['pvalues']['cred_sq'])})",
            ),
            ChartCallout(
                x="220%",
                y=_pt_y(mod_curve_pts, "220%"),
                title=f"Negative drag above {tp_10y:.0f}%",
                subtitle=f"Marginal effect at 150% credit: {_fmt_num(me_150_10y, 2, signed=True)} pp/yr",
            ),
        ],
        series=[
            ChartSeries(
                id="abp_modern_quadratic",
                label=f"Modern quadratic curve (1995–2025, turning point {tp_10y:.0f}% GDP)",
                role="focal",
                points=mod_curve_pts,
            ),
            ChartSeries(
                id="kl_original_linear",
                label="Original King-Levine linear slope (1965–1995, observed 10%–120% support)",
                role="baseline",
                points=orig_curve_pts,
            ),
        ],
    )

    # Rolling 10-year linear slope 1965..2015 (2-year steps -> 26 points) for legible time-series sparkline
    spark_raw: list[dict[str, Any]] = []
    for y0 in range(1965, 2016, 2):
        sub_sp = _build_period_panel([y0], 10)
        if len(sub_sp) >= 15:
            fit_sp = stats.ols_fit(sub_sp["g"], sub_sp[["cred", "ln_y0"]], cov_type="HC1")
            spark_raw.append({"x": str(y0), "y": float(fit_sp["coef"])})
    sparkline = stats.downsample_sparkline(spark_raw, target_n=18)

    orig_stats = PeriodStats(
        window="1965–1995",
        n_obs=orig_lin["nobs"],
        estimate=orig_lin["coef"],
        std_error=orig_lin["se"],
        p_value=_clip_p(orig_lin["pvalue"]),
        r_squared=orig_lin["r2"],
        extra={
            "alt_1960_1990_beta": round(orig_lin_alt["coef"], 4),
            "alt_1960_1990_p": round(orig_lin_alt["pvalue"], 4),
            "panel_5yr_1960_1995_beta": round(orig_lin_p5["coef"], 4),
            "panel_5yr_1960_1995_p": round(orig_lin_p5["pvalue"], 5),
        },
    )
    mod_stats = PeriodStats(
        window="1995–2025",
        n_obs=mod_lin["nobs"],
        estimate=mod_lin["coef"],
        std_error=mod_lin["se"],
        p_value=_clip_p(mod_lin["pvalue"]),
        r_squared=mod_lin["r2"],
        extra={
            "quad_beta1": round(b1_q, 4),
            "quad_beta1_p": round(mod_quad["pvalues"]["cred"], 5),
            "quad_beta2": round(b2_q, 4),
            "quad_beta2_p": round(mod_quad["pvalues"]["cred_sq"], 5),
            "turning_point_10yr_pct": _clean_float(tp_10y, 2),
            "marginal_effect_at_150pct": round(me_150_10y, 4),
            "turning_point_5yr_pct": _clean_float(tp_5y, 2),
            "marginal_effect_5yr_at_150pct": round(me_150_5y, 4),
            "mcap_control_beta": round(mcap_fit["coef"], 4),
            "mcap_control_p": round(mcap_fit["pvalue"], 4),
            "wb_credit_outliers_dropped": float(cred_outliers),
            "wb_credit_cleaned_max_pct": round(float(cred_df["value"].max()), 2),
            "chow_f_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        cred_meta.to_source_record(
            label="World Bank domestic credit to private sector % GDP (FS.AST.PRVT.GD.ZS)",
            transformation=(
                f"Filtered to real countries and 0 < value <= 250.0 (dropped {cred_outliers} "
                "corrupt Somalia/Syria & micro-offshore outlier rows up to 7,600%)"
            ),
        ),
        mcap_meta.to_source_record(
            label="World Bank stock market capitalisation % GDP (CM.MKT.LCAP.GD.ZS)",
            transformation="Filtered to real countries; equity-depth control robustness check",
        ),
        gdp_meta.to_source_record(
            label="World Bank real GDP per capita (NY.GDP.PCAP.KD)",
            transformation="Filtered to real countries; non-overlapping 10-yr and 5-yr annualised log growth",
        ),
    ]

    ratio = mod_lin["coef"] / orig_lin["coef"]
    verdict_rationale = (
        f"The linear finance–growth slope attenuated by {(1.0 - ratio) * 100:.1f}% from "
        f"{orig_lin['coef']:+.3f} pp/yr per 100% GDP private credit in 1965–1995 to "
        f"{mod_lin['coef']:+.3f} in 1995–2025 (Welch break p = {_fmt_p(brk['p_value'])}), "
        f"giving way to a concave quadratic drag past {tp_10y:.1f}% of GDP."
    )

    evolution_narrative = (
        f"Robert King and Ross Levine (1993) revived Schumpeter's view of banking as an engine of "
        f"innovation by showing that deeper private credit ratios strongly forecast faster subsequent "
        f"growth. Replicating their conditional specification across non-overlapping 10-year country "
        f"spells over 1965–1995 (n = {orig_lin['nobs']}, after removing {cred_outliers} World Bank "
        f"currency-artefact rows exceeding 250% of GDP, notably Somalia at 7,600% and Syria at 2,527%) "
        f"confirms a robust positive slope of {orig_lin['coef']:+.2f} percentage points per year per "
        f"100% of GDP in initial private credit (SE {orig_lin['se']:.2f}, p = {_fmt_p(orig_lin['pvalue'])}).\n\n"
        f"Across the modern 1995–2025 panel (n = {mod_lin['nobs']}), that linear payoff shrank by "
        f"{(1.0 - ratio) * 100:.1f}% to {mod_lin['coef']:+.2f} pp/yr (SE {mod_lin['se']:.2f}, "
        f"p = {_fmt_p(mod_lin['pvalue'])}), registering a statistically significant structural break "
        f"(Welch t = {brk['statistic']:.2f}, p = {_fmt_p(brk['p_value'])}; Chow F p = "
        f"{_fmt_p(chow_f['p_value'])}). Adding stock market capitalisation (CM.MKT.LCAP.GD.ZS) "
        f"yields no independent boost (β = {mcap_fit['coef']:+.3f}, p = {_fmt_p(mcap_fit['pvalue'])}).\n\n"
        f"Estimating the Arcand, Berkes, and Panizza (2015) quadratic specification uncovers why the "
        f"linear slope faded: private credit enters positively (β₁ = {b1_q:+.2f}, p = "
        f"{_fmt_p(mod_quad['pvalues']['cred'])}) but its square enters significantly negatively "
        f"(β₂ = {b2_q:.2f}, p = {_fmt_p(mod_quad['pvalues']['cred_sq'])}), producing a 'too much "
        f"finance' turning point at {tp_10y:.1f}% of GDP ({tp_5y:.1f}% on the 5-year panel). Beyond "
        f"that threshold—such as 150% of GDP, where the marginal effect turns {me_150_10y:+.2f} pp/yr—"
        f"credit deepening shifts from productive capital allocation towards real-estate leverage and "
        f"balance-sheet fragility."
    )

    return _build_detail(
        rep_id="REP-08",
        original_window="1965–1995",
        modern_window="1995–2025",
        metric_name="10-yr growth slope on private credit (% GDP)",
        metric_unit="pp/yr per 100% GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway=f"Finance-growth gains invert past {tp_10y:.0f}% private credit",
        methodology_summary=(
            "Non-overlapping 10-year country-period HC1 OLS of annualised real GDP per capita "
            "growth on initial private credit/GDP (cleaned 0 < FS.AST.PRVT.GD.ZS <= 250% removing "
            "corrupt Somalia/Syria & offshore artefacts) controlling for initial log GDPpc "
            "(1965–1995 vs 1995–2025), plus Arcand-Berkes-Panizza quadratic turning-point tests."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-09 — Fernald (2015) / Gordon (2012): Secular Productivity Slowdown
# ---------------------------------------------------------------------------


def run_rep_09() -> ReplicationDetail:
    us_tfp, us_meta = fred.get_series("RTFPNAUSA632NRUG")
    de_tfp, de_meta = fred.get_series("RTFPNADEA632NRUG")
    gb_tfp, gb_meta = fred.get_series("RTFPNAGBA632NRUG")
    jp_tfp, jp_meta = fred.get_series("RTFPNAJPA632NRUG")
    oph, oph_meta = fred.get_series("OPHNFB")
    pwt_lp_raw, pwt_lp_meta = owid.get_chart(
        "labor-productivity-per-hour-pennworldtable"
    )

    g4_map = {"USA": us_tfp, "DEU": de_tfp, "GBR": gb_tfp, "JPN": jp_tfp}
    g4_rows: list[pd.DataFrame] = []
    g4_growth_by_iso: dict[str, pd.Series] = {}

    for iso, ser in g4_map.items():
        s = ser.dropna().copy()
        s.index = s.index.year
        g = (100.0 * np.log(s).diff()).dropna()
        g4_growth_by_iso[iso] = g
        g4_rows.append(
            pd.DataFrame({"iso": iso, "year": g.index.astype(int), "g_tfp": g.to_numpy(dtype=float)})
        )
    g4_df = pd.concat(g4_rows, axis=0, ignore_index=True)

    # Original Fernald (2015) slowdown step: 2005–2012 vs 1955–2004 baseline (G4 country FE, HC1 SEs)
    orig_panel = g4_df.loc[(g4_df["year"] >= 1955) & (g4_df["year"] <= 2012)].copy()
    orig_panel["post"] = (orig_panel["year"] >= 2005).astype(float)
    fe_orig = stats.panel_fe_ols(
        orig_panel, "g_tfp", "post", entity_col="iso", time_col=None, cluster_entity=False
    )

    # Modern post-publication slowdown step: 2013–2023 vs 1955–2004 baseline (G4 country FE, HC1 SEs)
    mod_panel = g4_df.loc[
        ((g4_df["year"] >= 1955) & (g4_df["year"] <= 2004))
        | ((g4_df["year"] >= 2013) & (g4_df["year"] <= 2023))
    ].copy()
    mod_panel["post"] = (mod_panel["year"] >= 2013).astype(float)
    fe_mod = stats.panel_fe_ols(
        mod_panel, "g_tfp", "post", entity_col="iso", time_col=None, cluster_entity=False
    )

    # Full post-2005 (2005–2023 vs 1955–2004)
    full_post = g4_df.loc[(g4_df["year"] >= 1955) & (g4_df["year"] <= 2023)].copy()
    full_post["post"] = (full_post["year"] >= 2005).astype(float)
    fe_full = stats.panel_fe_ols(
        full_post, "g_tfp", "post", entity_col="iso", time_col=None, cluster_entity=False
    )

    # US OPHNFB sub-period annualised quarterly growth
    oph_q_g = (400.0 * np.log(oph.dropna()).diff()).dropna()

    def _oph_mean(y0: int, y1: int) -> float:
        sub = oph_q_g.loc[(oph_q_g.index.year >= y0) & (oph_q_g.index.year <= y1)]
        return float(sub.mean())

    oph_54_73 = _oph_mean(1954, 1973)
    oph_74_94 = _oph_mean(1974, 1994)
    oph_95_04 = _oph_mean(1995, 2004)
    oph_05_19 = _oph_mean(2005, 2019)
    oph_20_26 = _oph_mean(2020, 2026)

    oph_95_26 = oph_q_g.loc[(oph_q_g.index.year >= 1995) & (oph_q_g.index.year <= 2026)]
    oph_post05_fit = stats.ols_fit(
        oph_95_26,
        pd.Series((oph_95_26.index.year >= 2005).astype(float), index=oph_95_26.index, name="post05"),
        cov_type="HAC",
        maxlags=4,
    )

    # OWID OECD-17 PWT labour productivity per hour cross-check
    pwt_lp = owid.filter_countries_only(pwt_lp_raw)
    pwt_lp = pwt_lp.loc[pwt_lp["code"].isin(_OECD_17_ISOS)].sort_values(["code", "year"]).copy()
    pwt_lp["yr_diff"] = pwt_lp.groupby("code")["year"].diff()
    pwt_lp["g_lp"] = 100.0 * np.log(pwt_lp["productivity"]).groupby(pwt_lp["code"]).diff()
    pwt_lp.loc[pwt_lp["yr_diff"] != 1, "g_lp"] = np.nan
    pwt_lp = pwt_lp.dropna(subset=["g_lp"]).copy()

    lp_orig = pwt_lp.loc[(pwt_lp["year"] >= 1955) & (pwt_lp["year"] <= 2012)].copy()
    lp_orig["post"] = (lp_orig["year"] >= 2005).astype(float)
    lp_fe_orig = stats.panel_fe_ols(lp_orig, "g_lp", "post", entity_col="code", cluster_entity=False)

    lp_mod = pwt_lp.loc[
        ((pwt_lp["year"] >= 1955) & (pwt_lp["year"] <= 2004))
        | ((pwt_lp["year"] >= 2013) & (pwt_lp["year"] <= 2023))
    ].copy()
    lp_mod["post"] = (lp_mod["year"] >= 2013).astype(float)
    lp_fe_mod = stats.panel_fe_ols(lp_mod, "g_lp", "post", entity_col="code", cluster_entity=False)

    # Independent post-2005 contrast (2013–2023 vs 2005–2012 G4 FE HC1) avoids double-counting 1955–2004
    post05_panel = g4_df.loc[(g4_df["year"] >= 2005) & (g4_df["year"] <= 2023)].copy()
    post05_panel["post13"] = (post05_panel["year"] >= 2013).astype(float)
    fe_post_contrast = stats.panel_fe_ols(
        post05_panel, "g_tfp", "post13", entity_col="iso", time_col=None, cluster_entity=False
    )
    welch_shared = stats.chow_welch_break_test(
        fe_orig["coef"],
        fe_orig["se"],
        fe_orig["nobs"],
        fe_mod["coef"],
        fe_mod["se"],
        fe_mod["nobs"],
        break_year=2013,
    )
    brk = {
        "test_name": "G4 Country-FE Post-2005 Contrast (2013–2023 vs 2005–2012)",
        "statistic": round(float(fe_post_contrast["coef"] / fe_post_contrast["se"]), 4),
        "p_value": _clip_p(fe_post_contrast["pvalue"]),
        "break_year": 2013,
    }
    verdict = stats.classify_verdict(
        fe_orig["coef"],
        fe_mod["coef"],
        _clip_p(fe_mod["pvalue"]),
        brk["p_value"],
    )

    # Annual 5-year rolling growth 1959..2026 (PWT strictly None for 2024..2026!)
    oph_a = oph.resample("YE").mean()
    oph_a.index = oph_a.index.year
    oph_a_g = (100.0 * np.log(oph_a).diff()).dropna()
    oph_roll5 = oph_a_g.rolling(5).mean()
    g4_roll5 = {iso: s.rolling(5).mean() for iso, s in g4_growth_by_iso.items()}

    years = list(range(1959, 2027))
    focal_pts = [ChartPoint(x=str(yr), y=_clean_float(oph_roll5.get(yr), 4)) for yr in years]

    def _pwt_pts(iso: str) -> list[ChartPoint]:
        r = g4_roll5[iso]
        return [
            ChartPoint(x=str(yr), y=_clean_float(r.get(yr), 4) if yr <= 2023 else None)
            for yr in years
        ]

    ict_peak = float(oph_roll5.loc[2004])
    end_oph = float(oph_roll5.loc[2026])

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="5-year rolling productivity growth",
        y_unit="% per year",
        zero_baseline=True,
        original_window_band=("1959", "2012"),
        regime_markers=[
            RegimeMarker(x="1973", label="Golden age ends"),
            RegimeMarker(x="1995", label="ICT boom"),
            RegimeMarker(x="2005", label="Slowdown onset"),
            RegimeMarker(x="2020", label="Post-COVID / AI"),
        ],
        callouts=[
            ChartCallout(
                x="2004",
                y=_pt_y(focal_pts, "2004"),
                title=f"ICT boom peak ({ict_peak:.2f}%/yr)",
                subtitle=f"G4 TFP slowed {_fmt_num(fe_orig['coef'], 2)} pp/yr in 2005–2012",
            ),
            ChartCallout(
                x="2026",
                y=_pt_y(focal_pts, "2026"),
                title=f"US OPHNFB rebounds ({end_oph:.2f}%/yr)",
                subtitle=f"2013–2023 G4 TFP still {_fmt_num(fe_mod['coef'], 2)} pp/yr below baseline",
            ),
        ],
        series=[
            ChartSeries(
                id="us_ophnfb_5y",
                label="US output per hour (BLS OPHNFB, 5-yr rolling, through 2026)",
                role="focal",
                points=focal_pts,
            ),
            ChartSeries(
                id="us_pwt_tfp_5y",
                label="US PWT TFP growth (5-yr rolling, ends 2023)",
                role="baseline",
                points=_pwt_pts("USA"),
            ),
            ChartSeries(
                id="deu_pwt_tfp_5y",
                label="Germany PWT TFP growth (5-yr rolling, ends 2023)",
                role="context",
                points=_pwt_pts("DEU"),
            ),
            ChartSeries(
                id="gbr_pwt_tfp_5y",
                label="UK PWT TFP growth (5-yr rolling, ends 2023)",
                role="context",
                points=_pwt_pts("GBR"),
            ),
            ChartSeries(
                id="jpn_pwt_tfp_5y",
                label="Japan PWT TFP growth (5-yr rolling, ends 2023)",
                role="context",
                points=_pwt_pts("JPN"),
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in focal_pts if pt.y is not None],
        target_n=18,
    )

    def _iso_mean(iso: str, y0: int, y1: int) -> float:
        s = g4_growth_by_iso[iso]
        return float(s.loc[(s.index >= y0) & (s.index <= y1)].mean())

    orig_stats = PeriodStats(
        window="2005–2012 vs 1955–2004",
        n_obs=fe_orig["nobs"],
        estimate=fe_orig["coef"],
        std_error=fe_orig["se"],
        p_value=_clip_p(fe_orig["pvalue"]),
        r_squared=fe_orig["r2_within"],
        extra={
            "us_oph_1954_1973_pct": round(oph_54_73, 3),
            "us_oph_1974_1994_pct": round(oph_74_94, 3),
            "us_oph_1995_2004_pct": round(oph_95_04, 3),
            "oecd17_lp_slowdown_2005_2012": round(lp_fe_orig["coef"], 3),
            "oecd17_lp_slowdown_2005_2012_p": round(lp_fe_orig["pvalue"], 5),
        },
    )
    mod_stats = PeriodStats(
        window="2013–2023 vs 1955–2004",
        n_obs=fe_mod["nobs"],
        estimate=fe_mod["coef"],
        std_error=fe_mod["se"],
        p_value=_clip_p(fe_mod["pvalue"]),
        r_squared=fe_mod["r2_within"],
        extra={
            "full_2005_2023_slowdown_pp": round(fe_full["coef"], 4),
            "full_2005_2023_p": _clip_p(fe_full["pvalue"]),
            "us_oph_2005_2019_pct": round(oph_05_19, 3),
            "us_oph_2020_2026_pct": round(oph_20_26, 3),
            "us_oph_post2005_vs_ict_pp": round(oph_post05_fit["coef"], 3),
            "us_oph_post2005_vs_ict_p": round(oph_post05_fit["pvalue"], 4),
            "usa_tfp_2005_2023_pct": round(_iso_mean("USA", 2005, 2023), 3),
            "deu_tfp_2005_2023_pct": round(_iso_mean("DEU", 2005, 2023), 3),
            "gbr_tfp_2005_2023_pct": round(_iso_mean("GBR", 2005, 2023), 3),
            "jpn_tfp_2005_2023_pct": round(_iso_mean("JPN", 2005, 2023), 3),
            "oecd17_lp_slowdown_2013_2023": round(lp_fe_mod["coef"], 3),
            "oecd17_lp_slowdown_2013_2023_p": _clip_p(lp_fe_mod["pvalue"]),
            "post_contrast_diff_pp": round(fe_post_contrast["coef"], 4),
            "post_contrast_se": round(fe_post_contrast["se"], 4),
            "welch_shared_baseline_p": _clip_p(welch_shared["p_value"]),
        },
    )

    data_sources = [
        us_meta.to_source_record(
            label="FRED Penn World Table US TFP index (RTFPNAUSA632NRUG)",
            transformation="Annual log growth 1955–2023 (null 2024–2026) in G4 country-FE slowdown test",
        ),
        de_meta.to_source_record(
            label="FRED Penn World Table Germany TFP index (RTFPNADEA632NRUG)",
            transformation="Annual log growth 1955–2023 (null 2024–2026) in G4 country-FE slowdown test",
        ),
        gb_meta.to_source_record(
            label="FRED Penn World Table UK TFP index (RTFPNAGBA632NRUG)",
            transformation="Annual log growth 1955–2023 (null 2024–2026) in G4 country-FE slowdown test",
        ),
        jp_meta.to_source_record(
            label="FRED Penn World Table Japan TFP index (RTFPNAJPA632NRUG)",
            transformation="Annual log growth 1955–2023 (null 2024–2026) in G4 country-FE slowdown test",
        ),
        oph_meta.to_source_record(
            label="FRED US nonfarm business output per hour (OPHNFB)",
            transformation="Quarterly annualised log growth & 5-yr rolling annual mean through 2026",
        ),
        pwt_lp_meta.to_source_record(
            label="OWID PWT labour productivity per hour (labor-productivity-per-hour-pennworldtable)",
            transformation="Filtered to OECD-17 economies; country-FE post-2005 slowdown cross-check 1955–2023",
        ),
    ]

    ratio = fe_mod["coef"] / fe_orig["coef"]
    verdict_rationale = (
        f"The post-2005 G4 TFP slowdown identified by Fernald (2015) and Gordon (2012) persisted "
        f"nearly unchanged after publication ({fe_orig['coef']:.3f} pp/yr in 2005–2012 vs "
        f"{fe_mod['coef']:.3f} pp/yr in 2013–2023 relative to 1955–2004, p = {_fmt_p(fe_mod['pvalue'])}, "
        f"ratio {ratio:.2f}, post-2005 FE contrast p = {_fmt_p(brk['p_value'])})."
    )

    evolution_narrative = (
        f"John Fernald (2015) and Robert Gordon (2012, 2016) argued that advanced-economy "
        f"productivity growth downshifted structurally around 2005—before the Global Financial "
        f"Crisis—once the one-off gains from the 1995–2004 information-technology boom faded. "
        f"Estimating a G4 country fixed-effects step-change regression (USA, Germany, United Kingdom, "
        f"and Japan) on Penn World Table TFP growth confirms their diagnosis on the original "
        f"2005–2012 window: annual TFP growth stepped down by {fe_orig['coef']:.2f} percentage points "
        f"relative to 1955–2004 (SE {fe_orig['se']:.2f}, p = {_fmt_p(fe_orig['pvalue'])}, "
        f"n = {fe_orig['nobs']}).\n\n"
        f"Rather than proving a temporary crisis hangover, the slowdown endured throughout the "
        f"post-publication decade. Over 2013–2023 (the latest PWT release, left explicitly null for "
        f"2024–2026), G4 TFP growth remained {fe_mod['coef']:.2f} percentage points per year below "
        f"the 1955–2004 benchmark (SE {fe_mod['se']:.2f}, p = {_fmt_p(fe_mod['pvalue'])}; independent "
        f"2013–2023 vs 2005–2012 FE contrast p = {_fmt_p(brk['p_value'])}). Across the broader OECD-17 PWT "
        f"labour-productivity panel, the slowdown deepened from {lp_fe_orig['coef']:.2f} pp/yr in "
        f"2005–2012 to {lp_fe_mod['coef']:.2f} pp/yr in 2013–2023 (p = {_fmt_p(lp_fe_mod['pvalue'])}). "
        f"European and Japanese stagnation drove much of the drag: UK TFP averaged "
        f"{_iso_mean('GBR', 2005, 2023):+.2f}% per year and Japan {_iso_mean('JPN', 2005, 2023):+.2f}% "
        f"over 2005–2023.\n\n"
        f"High-frequency US data through 2026 introduce an intriguing transatlantic divergence. While "
        f"US nonfarm output per hour (OPHNFB) slowed from {oph_95_04:.2f}% per year in 1995–2004 "
        f"to {oph_05_19:.2f}% in 2005–2019, it accelerated to {oph_20_26:.2f}% across 2020–2026 "
        f"amid pandemic reallocation and early AI-era capital deployment. Even so, cumulative "
        f"post-2005 US labour productivity growth still trails the 1995–2004 ICT boom by "
        f"{oph_post05_fit['coef']:.2f} pp/yr (p = {_fmt_p(oph_post05_fit['pvalue'])}), keeping "
        f"Fernald and Gordon's secular slowdown firmly confirmed across the G4."
    )

    return _build_detail(
        rep_id="REP-09",
        original_window="2005–2012 vs 1955–2004",
        modern_window="2013–2023 vs 1955–2004",
        metric_name="Post-2005 G4 TFP slowdown step vs 1955–2004",
        metric_unit="pp/yr",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Advanced-economy TFP slowdown persisted despite US post-COVID uptick",
        methodology_summary=(
            "Country fixed-effects OLS (HC1 SEs) of G4 (USA, DEU, GBR, JPN) Penn World Table "
            "annual TFP log growth on a post-2005 step indicator comparing Fernald's 2005–2012 "
            "window against post-publication 2013–2023 (relative to 1955–2004), supplemented by "
            "US BLS OPHNFB sub-periods through 2026 and OWID OECD-17 PWT labour productivity."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# Public Module Entrypoints
# ---------------------------------------------------------------------------


def run_all() -> list[ReplicationDetail]:
    """Execute all 9 Theme 1 empirical replications in canonical order (`REP-01`..`REP-09`)."""
    return [
        run_rep_01(),
        run_rep_02(),
        run_rep_03(),
        run_rep_04(),
        run_rep_05(),
        run_rep_06(),
        run_rep_07(),
        run_rep_08(),
        run_rep_09(),
    ]


def write_all(out_dir: Path | None = None) -> list[Path]:
    """Run all 9 Theme 1 studies and atomically write validated strict JSON files."""
    target_dir = DEFAULT_OUTPUT_DIR if out_dir is None else Path(out_dir)
    details = run_all()
    return [_atomic_write_detail(detail, target_dir) for detail in details]


__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "run_all",
    "run_rep_01",
    "run_rep_02",
    "run_rep_03",
    "run_rep_04",
    "run_rep_05",
    "run_rep_06",
    "run_rep_07",
    "run_rep_08",
    "run_rep_09",
    "write_all",
]
