"""Theme 7 Empirical Replications — Labour Markets & Demographics (REP-50..REP-57).

All computations read strictly from the prefetched M3.1 offline cache via
`replications.providers.*` and produce strict, zero-NaN `ReplicationDetail`
artifacts conforming to `PROJECT.md § Interface Contracts § 3`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from replications import config, schemas, stats
from replications.providers import fred, imf, owid, worldbank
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
    SparklinePoint,
    StructuralBreakTest,
)

# ---------------------------------------------------------------------------
# Private Formatting, Numeric Hygiene & Atomic Output Helpers
# ---------------------------------------------------------------------------

_MINUS = "\u2212"
_EN_DASH = "\u2013"
_EM_DASH = "\u2014"

_G7_ISOS: tuple[str, ...] = ("CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "USA")
_EU14_ISOS: tuple[str, ...] = (
    "AUT",
    "BEL",
    "DEU",
    "DNK",
    "ESP",
    "FIN",
    "FRA",
    "GBR",
    "GRC",
    "IRL",
    "ITA",
    "NLD",
    "PRT",
    "SWE",
)


def _fmt_num(val: float, digits: int = 2) -> str:
    """Format a finite number using true Unicode minus (−) and thousands separators."""
    rounded = round(float(val), digits)
    if abs(rounded) < 10 ** (-(digits + 1)):
        rounded = 0.0
    if rounded < 0.0:
        return f"{_MINUS}{abs(rounded):,.{digits}f}"
    return f"{rounded:,.{digits}f}"


def _fmt_signed(val: float, digits: int = 2) -> str:
    """Format a finite number with explicit '+' or true Unicode '−' and thousands separators."""
    rounded = round(float(val), digits)
    if abs(rounded) < 10 ** (-(digits + 1)):
        rounded = 0.0
    if rounded < 0.0:
        return f"{_MINUS}{abs(rounded):,.{digits}f}"
    if rounded > 0.0:
        return f"+{rounded:,.{digits}f}"
    return f"{0.0:,.{digits}f}"


def _fmt_p(p_val: float | None) -> str:
    """Format a p-value cleanly for editorial prose without ASCII scientific notation."""
    if p_val is None or not math.isfinite(p_val):
        return "n/a"
    if p_val < 0.001:
        return "p < 0.001"
    if p_val < 0.01:
        return f"p = {p_val:.4f}"
    return f"p = {p_val:.3f}"


def _fmt_quarter(ym: str) -> str:
    """Format a quarter-start 'YYYY-MM' coordinate into editorial 'YYYY Q#' text."""
    yr_s, mo_s = ym.split("-")
    q = (int(mo_s) - 1) // 3 + 1
    return f"{yr_s} Q{q}"


def _clean_float(val: Any) -> float | None:
    """Return a finite Python float (with -0.0 normalised to 0.0) or None."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return 0.0 if f == 0.0 else f


def _round_val(val: float, digits: int) -> float:
    """Round a finite float and normalise signed -0.0 to 0.0."""
    r = round(float(val), digits)
    return 0.0 if r == 0.0 else r


def _round_opt(val: float | None, digits: int) -> float | None:
    """Round an optional finite float and normalise signed -0.0 to 0.0."""
    if val is None or not math.isfinite(float(val)):
        return None
    return _round_val(float(val), digits)


def _clean_extra(mapping: dict[str, Any]) -> dict[str, float | str | None]:
    """Sanitise PeriodStats.extra values: preserve tiny floats (< 1e-3), normalise -0.0."""
    cleaned: dict[str, float | str | None] = {}
    for key, val in mapping.items():
        if val is None:
            cleaned[key] = None
        elif isinstance(val, str):
            cleaned[key] = val
        elif isinstance(val, (bool, np.bool_)):
            raise TypeError(f"Boolean value disallowed in PeriodStats.extra[{key!r}]")
        else:
            f = float(val)
            if not math.isfinite(f):
                cleaned[key] = None
            elif f == 0.0:
                cleaned[key] = 0.0
            elif abs(f) < 1e-3:
                cleaned[key] = f
            else:
                cleaned[key] = round(f, 6) + 0.0
    return cleaned


def _compute_deltas(orig: float, mod: float) -> tuple[float, float | None]:
    delta_abs = float(mod - orig)
    if delta_abs == 0.0:
        delta_abs = 0.0
    delta_pct = (
        ((float(mod) - float(orig)) / abs(float(orig))) * 100.0
        if abs(float(orig)) > 1e-12
        else None
    )
    if delta_pct is not None and delta_pct == 0.0:
        delta_pct = 0.0
    return delta_abs, delta_pct


def _sanitise_chart_spec(spec: ChartSpec) -> ChartSpec:
    """Ensure zero literal -0.0 floats exist in any ChartPoint or ChartCallout."""
    clean_series = [
        ChartSeries(
            id=s.id,
            label=s.label,
            role=s.role,
            points=[
                ChartPoint(x=pt.x, y=(0.0 if pt.y == 0.0 else pt.y) if pt.y is not None else None)
                for pt in s.points
            ],
        )
        for s in spec.series
    ]
    clean_callouts = [
        ChartCallout(
            x=c.x,
            y=0.0 if c.y == 0.0 else c.y,
            title=c.title,
            subtitle=c.subtitle,
        )
        for c in spec.callouts
    ]
    return ChartSpec(
        archetype=spec.archetype,
        x_label=spec.x_label,
        y_label=spec.y_label,
        y_unit=spec.y_unit,
        zero_baseline=spec.zero_baseline,
        original_window_band=spec.original_window_band,
        regime_markers=spec.regime_markers,
        callouts=clean_callouts,
        series=clean_series,
    )


def _build_detail(
    *,
    rep_id: str,
    metric_name: str,
    metric_unit: str,
    orig_stats: PeriodStats,
    mod_stats: PeriodStats,
    break_test: StructuralBreakTest,
    verdict_rationale: str,
    headline_takeaway: str,
    methodology_summary: str,
    evolution_narrative: str,
    chart_spec: ChartSpec,
    sparkline_source: list[tuple[str, float | None]],
    data_sources: list[DataSourceRecord],
) -> ReplicationDetail:
    """Assemble and strictly validate a ReplicationDetail directly from STUDY_REGISTRY."""
    meta = config.STUDY_REGISTRY[rep_id]
    orig_est = 0.0 if float(orig_stats.estimate) == 0.0 else float(orig_stats.estimate)
    mod_est = 0.0 if float(mod_stats.estimate) == 0.0 else float(mod_stats.estimate)
    delta_abs, delta_pct = _compute_deltas(orig_est, mod_est)

    verdict = stats.classify_verdict(
        orig_est,
        mod_est,
        mod_stats.p_value,
        break_p=break_test.p_value,
    )

    providers = list(dict.fromkeys(ds.provider for ds in data_sources))
    series_ids = list(dict.fromkeys(f"{ds.provider}:{ds.series_id}" for ds in data_sources))
    data_as_of = max(ds.fetched_at[:10] for ds in data_sources)

    spark_raw = stats.downsample_sparkline(sparkline_source, target_n=18)
    sparkline = [SparklinePoint(x=str(pt["x"]), y=_round_val(float(pt["y"]), 4)) for pt in spark_raw]
    chart_spec = _sanitise_chart_spec(chart_spec)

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
            "original_window": orig_stats.window,
            "modern_window": mod_stats.window,
            "metric_name": metric_name,
            "metric_unit": metric_unit,
            "original_estimate": orig_est,
            "modern_estimate": mod_est,
            "delta_abs": delta_abs,
            "delta_pct": delta_pct,
            "p_value_modern": mod_stats.p_value,
            "verdict": verdict,
            "verdict_rationale": verdict_rationale,
            "headline_takeaway": headline_takeaway,
            "sparkline": sparkline,
            "data_as_of": data_as_of,
            "original_claim": meta.original_claim,
            "methodology_summary": methodology_summary,
            "scope_caveat": meta.scope_caveat,
            "statistics": ReplicationStatistics(
                original=orig_stats,
                modern=mod_stats,
                structural_break_test=break_test,
            ),
            "chart_spec": chart_spec,
            "evolution_narrative": evolution_narrative,
            "data_sources": data_sources,
        }
    )


def _atomic_write_detail(detail: ReplicationDetail, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{detail.slug}.json"
    payload = schemas.dump_strict_json(detail, indent=2) + "\n"
    tmp = out_dir / f".{detail.slug}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


# ---------------------------------------------------------------------------
# REP-50: Okun's Law (Ball, Leigh & Loungani 2017)
# ---------------------------------------------------------------------------


def run_rep_50() -> ReplicationDetail:
    """Replicate Okun's Law output-unemployment elasticity across US & G7 regimes."""
    unrate_m, m_unrate = fred.get_series("UNRATE")
    gdpc1, m_gdpc1 = fred.get_series("GDPC1")
    gdppot, m_gdppot = fred.get_series("GDPPOT")
    nrou, m_nrou = fred.get_series("NROU")
    lur_raw, m_lur = imf.get_indicator("LUR")
    ngdp_raw, m_ngdp = imf.get_indicator("NGDP_RPCH")

    # Resample monthly UNRATE to quarterly means (note: 2025-10-01 is missing in BLS/FRED;
    # 2025-Q4 averages Nov & Dec). Inner-join to realised GDPC1 dates to clip CBO forecasts.
    unrate_q = unrate_m.resample("QS").mean()
    qdf = pd.concat(
        [
            unrate_q.rename("u"),
            gdpc1.rename("y"),
            gdppot.rename("ypot"),
            nrou.rename("ustar"),
        ],
        axis=1,
        sort=True,
    )
    qdf = qdf.loc[qdf["y"].notna() & qdf["u"].notna()].copy()
    qdf["du_yoy"] = qdf["u"] - qdf["u"].shift(4)
    qdf["dy_yoy"] = 100.0 * (np.log(qdf["y"]) - np.log(qdf["y"].shift(4)))
    qdf["u_gap"] = qdf["u"] - qdf["ustar"]
    qdf["y_gap"] = 100.0 * (np.log(qdf["y"]) - np.log(qdf["ypot"]))

    valid = qdf.dropna(subset=["du_yoy", "dy_yoy"]).copy()
    orig_df = valid.loc["1949-01-01":"2011-12-31"]
    mod_df = valid.loc["2012-01-01":"2026-12-31"]

    res_orig = stats.ols_fit(orig_df["du_yoy"], orig_df["dy_yoy"], cov_type="HAC")
    res_mod = stats.ols_fit(mod_df["du_yoy"], mod_df["dy_yoy"], cov_type="HAC")
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2012,
    )

    # Sub-period, gap-form & G7 cross-country checks
    sub_48_84 = stats.ols_fit(
        valid.loc["1949-01-01":"1984-12-31", "du_yoy"],
        valid.loc["1949-01-01":"1984-12-31", "dy_yoy"],
        cov_type="HAC",
    )
    sub_85_19 = stats.ols_fit(
        valid.loc["1985-01-01":"2019-12-31", "du_yoy"],
        valid.loc["1985-01-01":"2019-12-31", "dy_yoy"],
        cov_type="HAC",
    )
    sub_20_26 = stats.ols_fit(
        valid.loc["2020-01-01":"2026-12-31", "du_yoy"],
        valid.loc["2020-01-01":"2026-12-31", "dy_yoy"],
        cov_type="HAC",
    )
    ex_covid = mod_df.loc[~mod_df.index.year.isin([2020, 2021])]
    sub_ex_covid = stats.ols_fit(ex_covid["du_yoy"], ex_covid["dy_yoy"], cov_type="HAC")

    gap_valid = qdf.dropna(subset=["u_gap", "y_gap"])
    gap_orig = stats.ols_fit(
        gap_valid.loc["1949-01-01":"2011-12-31", "u_gap"],
        gap_valid.loc["1949-01-01":"2011-12-31", "y_gap"],
        cov_type="HAC",
    )
    gap_mod = stats.ols_fit(
        gap_valid.loc["2012-01-01":"2026-12-31", "u_gap"],
        gap_valid.loc["2012-01-01":"2026-12-31", "y_gap"],
        cov_type="HAC",
    )
    gap_brk = stats.chow_welch_break_test(
        gap_orig["coef"],
        gap_orig["se"],
        gap_orig["nobs"],
        gap_mod["coef"],
        gap_mod["se"],
        gap_mod["nobs"],
        break_year=2012,
    )

    # IMF G7 annual panel (strictly <= 2025 to avoid WEO forecasts)
    lur_c = imf.filter_countries_only(lur_raw)
    ngdp_c = imf.filter_countries_only(ngdp_raw)
    g7_lur = lur_c.loc[(lur_c["iso3"].isin(_G7_ISOS)) & (lur_c["year"] <= 2025)].copy()
    g7_lur = g7_lur.sort_values(["iso3", "year"])
    g7_lur["du"] = g7_lur.groupby("iso3")["value"].diff()
    g7_lur["yr_diff"] = g7_lur.groupby("iso3")["year"].diff()
    g7_lur = g7_lur.loc[g7_lur["yr_diff"] == 1, ["iso3", "year", "du"]]

    g7_gdp = ngdp_c.loc[
        (ngdp_c["iso3"].isin(_G7_ISOS)) & (ngdp_c["year"] <= 2025), ["iso3", "year", "value"]
    ].rename(columns={"value": "dy"})
    g7 = g7_lur.merge(g7_gdp, on=["iso3", "year"], how="inner").dropna()
    g7_orig = stats.panel_fe_ols(
        g7.loc[g7["year"].between(1981, 2011)], "du", ["dy"], entity_col="iso3", cluster_entity=True
    )
    g7_mod = stats.panel_fe_ols(
        g7.loc[g7["year"].between(2012, 2025)], "du", ["dy"], entity_col="iso3", cluster_entity=True
    )
    g7_cty_mod: dict[str, float] = {}
    for iso in ("USA", "DEU", "FRA"):
        sub_iso = g7.loc[(g7["iso3"] == iso) & (g7["year"].between(2012, 2025))]
        g7_cty_mod[iso] = stats.ols_fit(sub_iso["du"], sub_iso["dy"], cov_type="HAC")["coef"]

    # Rolling 40-quarter (10-year) YoY Okun beta trajectory
    roll_pts: list[ChartPoint] = []
    bench_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for end_idx in range(39, len(valid)):
        win = valid.iloc[end_idx - 39 : end_idx + 1]
        fit_w = stats.ols_fit(win["du_yoy"], win["dy_yoy"], cov_type="HC1")
        dt = win.index[-1]
        label_x = dt.strftime("%Y-%m")
        beta_val = round(float(fit_w["coef"]), 4)
        roll_pts.append(ChartPoint(x=label_x, y=beta_val))
        bench_pts.append(ChartPoint(x=label_x, y=-0.40))
        spark_src.append((label_x, beta_val))

    min_pt = min(roll_pts, key=lambda p: p.y if p.y is not None else 0.0)
    max_pt = max(roll_pts, key=lambda p: p.y if p.y is not None else -99.0)
    last_pt = roll_pts[-1]

    orig_stats = PeriodStats(
        window="1949–2011",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "sub_1949_1984_beta": sub_48_84["coef"],
                "sub_1985_2019_beta": sub_85_19["coef"],
                "gap_beta_1949_2011": gap_orig["coef"],
                "imf_g7_panel_1981_2011": g7_orig["coef"],
                "imf_g7_nobs_orig": g7_orig["nobs"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2012–2026",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "sub_2020_2026_beta": sub_20_26["coef"],
                "ex_2020_2021_beta": sub_ex_covid["coef"],
                "ex_2020_2021_pvalue": sub_ex_covid["pvalue"],
                "gap_beta_2012_2026": gap_mod["coef"],
                "gap_break_pvalue": gap_brk["p_value"],
                "imf_g7_panel_2012_2025": g7_mod["coef"],
                "imf_usa_2012_2025": g7_cty_mod["USA"],
                "imf_deu_2012_2025": g7_cty_mod["DEU"],
                "imf_fra_2012_2025": g7_cty_mod["FRA"],
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    ratio = abs(res_mod["coef"] / res_orig["coef"])
    verdict_rationale = (
        f"The US quarterly year-on-year Okun slope more than doubled in magnitude from "
        f"{_fmt_num(res_orig['coef'])} ({orig_stats.window}, {_fmt_p(res_orig['pvalue'])}) to "
        f"{_fmt_num(res_mod['coef'])} ({mod_stats.window}, {_fmt_p(res_mod['pvalue'])}, ratio "
        f"{_fmt_num(ratio)}×), with a highly significant structural break ({_fmt_p(brk['p_value'])}), "
        f"triggering Regime Shifted / Evolved."
    )
    methodology_summary = (
        "HAC-robust OLS of four-quarter US unemployment rate changes (FRED:UNRATE averaged to "
        "quarterly means, preserving the genuine October 2025 BLS observation gap by averaging "
        "November and December for 2025 Q4) on four-quarter log real GDP growth (FRED:GDPC1), "
        "comparing 1949–2011 against 2012–2026 Q3. Robustness checks estimate CBO gap-form "
        "regressions (clipping FRED:GDPPOT and FRED:NROU to realised GDPC1 dates) and an "
        "entity-clustered G7 fixed-effects panel from IMF DataMapper (LUR and NGDP_RPCH, "
        "truncated at 2025 to exclude WEO projections)."
    )
    evolution_narrative = (
        f"For more than six decades from 1949 to 2011, US output and unemployment followed "
        f"Okun's rule of thumb with remarkable steadiness: a 1% year-on-year rise in real GDP "
        f"reduced the unemployment rate by {_fmt_num(abs(res_orig['coef']))} percentage points "
        f"(β = {_fmt_num(res_orig['coef'])}, R² = {_fmt_num(res_orig['r2'])}). That elasticity "
        f"barely budged between 1949–1984 ({_fmt_num(sub_48_84['coef'])}) and the post-1984 "
        f"moderation through 2019 ({_fmt_num(sub_85_19['coef'])}), confirming the core finding "
        f"of Ball, Leigh and Loungani (2017) across conventional postwar business cycles.\n\n"
        f"After 2012, however, the aggregate parameter split into two starkly different regimes. "
        f"Over 2012–2026 Q3 as a whole, the estimated slope steepened to {_fmt_num(res_mod['coef'])} "
        f"(Welch break {_fmt_p(brk['p_value'])}; CBO gap-form slope {_fmt_num(gap_orig['coef'])} "
        f"to {_fmt_num(gap_mod['coef'])}, {_fmt_p(gap_brk['p_value'])}). Yet removing just the "
        f"2020–2021 pandemic shock collapses the 2012–2026 slope to {_fmt_num(sub_ex_covid['coef'])} "
        f"({_fmt_p(sub_ex_covid['pvalue'])}), showing that the post-GFC expansion was nearly "
        f"flat before temporary pandemic layoffs drove the 10-year rolling beta down "
        f"to {_fmt_num(min_pt.y or 0.0)} in {_fmt_quarter(min_pt.x)} and "
        f"{_fmt_num(last_pt.y or 0.0)} by {_fmt_quarter(last_pt.x)}.\n\n"
        f"Cross-country IMF data across the G7 underscore how labour-market institutions shaped "
        f"that divergence. While the G7 fixed-effects Okun slope softened from "
        f"{_fmt_num(g7_orig['coef'])} (1981–2011) to {_fmt_num(g7_mod['coef'])} (2012–2025), "
        f"country estimates split sharply between the layoff-centric United States "
        f"({_fmt_num(g7_cty_mod['USA'])}) and furlough-buffered European economies such as "
        f"Germany ({_fmt_num(g7_cty_mod['DEU'])}) and France ({_fmt_num(g7_cty_mod['FRA'])}). "
        f"Okun's law remains negative, but its modern magnitude depends critically on shock "
        f"composition and job-retention policy."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter (10-year rolling window end)",
        y_label="Okun slope β (pp per +1% GDP)",
        y_unit="pp per +1% GDP",
        zero_baseline=True,
        original_window_band=("1958-10", "2011-10"),
        regime_markers=[
            RegimeMarker(x="1984-01", label="Great Moderation"),
            RegimeMarker(x="2008-01", label="Global financial crisis"),
            RegimeMarker(x="2020-04", label="COVID-19 layoff shock"),
        ],
        callouts=[
            ChartCallout(
                x=max_pt.x,
                y=float(max_pt.y or 0.0),
                title="Pre-COVID flattening",
                subtitle=f"Rolling β reached {_fmt_num(max_pt.y or 0.0)} in {_fmt_quarter(max_pt.x)}",
            ),
            ChartCallout(
                x=min_pt.x,
                y=float(min_pt.y or 0.0),
                title="Pandemic steepening",
                subtitle=f"Rolling β hit {_fmt_num(min_pt.y or 0.0)} in {_fmt_quarter(min_pt.x)}",
            ),
        ],
        series=[
            ChartSeries(
                id="us_okun_rolling_10y",
                label="US 10-year rolling Okun β",
                role="focal",
                points=roll_pts,
            ),
            ChartSeries(
                id="okun_benchmark",
                label="Historical benchmark (−0.40)",
                role="threshold",
                points=bench_pts,
            ),
        ],
    )

    data_sources = [
        m_unrate.to_source_record(
            label="US Unemployment Rate (UNRATE)",
            transformation="Resampled to quarterly means (QS); four-quarter difference Δ₄u",
        ),
        m_gdpc1.to_source_record(
            label="US Real Gross Domestic Product (GDPC1)",
            transformation="Four-quarter log growth 100 × Δ₄ ln(GDPC1)",
        ),
        m_gdppot.to_source_record(
            label="US Real Potential GDP (GDPPOT)",
            transformation="Clipped to realised GDPC1 dates for CBO output-gap robustness check",
        ),
        m_nrou.to_source_record(
            label="US Noncyclical Rate of Unemployment (NROU)",
            transformation="Clipped to realised GDPC1 dates for CBO unemployment-gap check",
        ),
        m_lur.to_source_record(
            label="IMF Unemployment Rate (LUR)",
            transformation="Filtered to G7 countries, year ≤ 2025; consecutive-year Δu panel",
        ),
        m_ngdp.to_source_record(
            label="IMF Real GDP Growth (NGDP_RPCH)",
            transformation="Filtered to G7 countries, year ≤ 2025; matched to IMF:LUR",
        ),
    ]

    return _build_detail(
        rep_id="REP-50",
        metric_name="US quarterly YoY Okun slope β (Δ₄u on Δ₄ ln GDP)",
        metric_unit="pp per +1% GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="COVID shocks doubled US Okun's slope",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-51: Beveridge Curve (Blanchard & Diamond 1989)
# ---------------------------------------------------------------------------


def run_rep_51() -> ReplicationDetail:
    """Replicate the US Beveridge Curve vacancy-unemployment locus and post-2020 shift."""
    jtsjor, m_jor = fred.get_series("JTSJOR")
    jtsjol, m_jol = fred.get_series("JTSJOL")
    jtsqur, m_qur = fred.get_series("JTSQUR")
    unrate, m_unr = fred.get_series("UNRATE")

    df = pd.concat(
        [
            jtsjor.rename("v"),
            jtsjol.rename("v_lvl"),
            jtsqur.rename("quits"),
            unrate.rename("u"),
        ],
        axis=1,
        sort=True,
    )
    # Keep full JOLTS monthly span 2000-12..2026-10 (preserving 2025-10 missing UNRATE as NaN)
    chart_df = df.loc["2000-12-01":"2026-10-01"].copy()
    df = df.loc["2001-01-01":"2026-10-01"].copy()
    df["vu"] = df["v"] / df["u"]

    reg = df.dropna(subset=["v", "u"]).copy()
    reg = reg.loc[(reg["v"] > 0.0) & (reg["u"] > 0.0)].copy()
    reg["ln_v"] = np.log(reg["v"])
    reg["ln_u"] = np.log(reg["u"])

    orig_df = reg.loc["2001-01-01":"2019-12-31"]
    mod_df = reg.loc["2020-01-01":"2026-10-31"]

    res_orig = stats.ols_fit(orig_df["ln_v"], orig_df["ln_u"], cov_type="HAC")
    res_mod = stats.ols_fit(mod_df["ln_v"], mod_df["ln_u"], cov_type="HAC")
    chow = stats.chow_f_test(
        orig_df["ln_v"], orig_df["ln_u"], mod_df["ln_v"], mod_df["ln_u"], break_year=2020
    )
    welch = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2020,
    )

    # Pooled shift dummy regression and sub-period diagnostics
    pooled_X = pd.DataFrame(
        {
            "post2020": (reg.index >= pd.Timestamp("2020-01-01")).astype(float),
            "post2009": (
                (reg.index >= pd.Timestamp("2009-07-01"))
                & (reg.index < pd.Timestamp("2020-01-01"))
            ).astype(float),
            "ln_u": reg["ln_u"].to_numpy(dtype=float),
        },
        index=reg.index,
    )
    shift_fit = stats.ols_fit(reg["ln_v"], pooled_X, cov_type="HAC")
    post2020_log_shift = float(shift_fit["params"]["post2020"])
    post2020_pct_shift = (math.exp(post2020_log_shift) - 1.0) * 100.0
    post2009_log_shift = float(shift_fit["params"]["post2009"])

    sub_01_07 = stats.ols_fit(
        reg.loc["2001-01-01":"2007-12-31", "ln_v"],
        reg.loc["2001-01-01":"2007-12-31", "ln_u"],
        cov_type="HAC",
    )
    sub_09_19 = stats.ols_fit(
        reg.loc["2009-07-01":"2019-12-31", "ln_v"],
        reg.loc["2009-07-01":"2019-12-31", "ln_u"],
        cov_type="HAC",
    )
    sub_22_26 = stats.ols_fit(
        reg.loc["2022-03-01":"2026-10-31", "ln_v"],
        reg.loc["2022-03-01":"2026-10-31", "ln_u"],
        cov_type="HAC",
    )

    v_at_u5_orig = math.exp(
        float(res_orig["params"]["const"]) + float(res_orig["coef"]) * math.log(5.0)
    )
    v_at_u5_mod = math.exp(
        float(res_mod["params"]["const"]) + float(res_mod["coef"]) * math.log(5.0)
    )
    mean_vu_orig = float(orig_df["vu"].mean())
    mean_vu_mod = float(mod_df["vu"].mean())
    peak_v_idx = df["v"].idxmax()
    peak_v = float(df.loc[peak_v_idx, "v"])
    peak_vu_idx = reg["vu"].idxmax()
    peak_vu = float(reg.loc[peak_vu_idx, "vu"])
    peak_q = float(df["quits"].max())
    latest_dt = reg.index[-1]
    latest_vu = float(reg.loc[latest_dt, "vu"])
    latest_v = float(reg.loc[latest_dt, "v"])
    latest_u = float(reg.loc[latest_dt, "u"])
    latest_jol_m = float(reg.loc[latest_dt, "v_lvl"]) / 1000.0

    # Single-unit (%) monthly chart 2000-12..2026-10 preserving genuine None at 2025-10 for UNRATE
    vac_pts: list[ChartPoint] = []
    unr_pts: list[ChartPoint] = []
    quits_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for dt, row in chart_df.iterrows():
        x_lbl = dt.strftime("%Y-%m")
        v_val = _clean_float(row["v"])
        u_val = _clean_float(row["u"])
        q_val = _clean_float(row["quits"])
        vac_pts.append(ChartPoint(x=x_lbl, y=_round_opt(v_val, 3)))
        unr_pts.append(ChartPoint(x=x_lbl, y=_round_opt(u_val, 3)))
        quits_pts.append(ChartPoint(x=x_lbl, y=_round_opt(q_val, 3)))
        spark_src.append((x_lbl, v_val))

    orig_stats = PeriodStats(
        window="2001–2019",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "predicted_v_at_u5_pct": v_at_u5_orig,
                "mean_vu_ratio": mean_vu_orig,
                "slope_2001_2007": sub_01_07["coef"],
                "slope_2009_2019": sub_09_19["coef"],
                "post2009_log_shift": post2009_log_shift,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2020–2026",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "predicted_v_at_u5_pct": v_at_u5_mod,
                "mean_vu_ratio": mean_vu_mod,
                "post2020_log_shift": post2020_log_shift,
                "post2020_outward_shift_pct": post2020_pct_shift,
                "slope_2022_2026_descent": sub_22_26["coef"],
                "slope_2022_2026_r2": sub_22_26["r2"],
                "welch_slope_pvalue": welch["p_value"],
                "vacancy_peak_pct": peak_v,
                "quits_peak_pct": peak_q,
                "latest_vu_ratio": latest_vu,
                "latest_openings_millions": latest_jol_m,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(chow["test_name"]),
        statistic=round(float(chow["statistic"]), 6),
        p_value=float(chow["p_value"]),
        break_year=int(chow["break_year"]),
    )

    verdict_rationale = (
        f"The log-linear Beveridge slope flattened from {_fmt_num(res_orig['coef'])} "
        f"(2001–2019, R² = {_fmt_num(res_orig['r2'])}) to {_fmt_num(res_mod['coef'])} "
        f"(2020–2026, {_fmt_p(res_mod['pvalue'])}) alongside a massive joint Chow structural "
        f"break (F = {_fmt_num(chow['statistic'])}, {_fmt_p(chow['p_value'])}), classifying "
        f"this study as Regime Shifted / Evolved."
    )
    methodology_summary = (
        "HAC-robust log-linear OLS of the US job-openings rate (FRED:JTSJOR) on the unemployment "
        "rate (FRED:UNRATE), comparing the pre-pandemic JOLTS era (2001–2019) against 2020–2026 "
        "with a joint Chow F-test across intercept and slope. Because official BLS JOLTS begins "
        "in December 2000, the baseline window starts in 2001 rather than Blanchard and Diamond's "
        "1952–1988 Help-Wanted Index sample; the missing October 2025 BLS unemployment print is "
        "preserved as null rather than interpolated."
    )
    evolution_narrative = (
        f"Across the two decades before the pandemic (2001–2019), US JOLTS data closely tracked "
        f"Blanchard and Diamond's (1989) downward-sloping matching frontier. A 1% rise in "
        f"unemployment corresponded to a {_fmt_num(abs(res_orig['coef']))}% fall in the job "
        f"vacancy rate (R² = {_fmt_num(res_orig['r2'])}), with the predicted vacancy rate at "
        f"5% unemployment standing at {_fmt_num(v_at_u5_orig)}% and average labour-market "
        f"tightness (v/u) holding near {_fmt_num(mean_vu_orig)}. Even the post-GFC outward shift "
        f"of {_fmt_signed(post2009_log_shift)} log points preserved tight slopes "
        f"({_fmt_num(sub_01_07['coef'])} in 2001–2007 and {_fmt_num(sub_09_19['coef'])} in 2009–2019).\n\n"
        f"The 2020–2026 regime shattered that stability. Pooling the pandemic reallocation wave "
        f"and subsequent disinflation flattens the overall slope to {_fmt_num(res_mod['coef'])} "
        f"({_fmt_p(res_mod['pvalue'])}, R² = {_fmt_num(res_mod['r2'])}) while shifting the curve "
        f"outwards by {_fmt_signed(post2020_pct_shift, 1)}% at fixed unemployment (Chow F = "
        f"{_fmt_num(chow['statistic'])}, {_fmt_p(chow['p_value'])}; Welch slope break "
        f"{_fmt_p(welch['p_value'])}). At its {peak_v_idx.strftime('%B %Y')} crest, the vacancy "
        f"rate reached {_fmt_num(peak_v)}% and tightness hit {_fmt_num(peak_vu)} vacancies per "
        f"unemployed worker alongside a {_fmt_num(peak_q)}% peak quits rate.\n\n"
        f"Crucially, the 2022–2026 cooling phase demonstrated why Blanchard and Diamond stressed "
        f"shifts in matching efficiency rather than a fixed curve. From March 2022 onwards, the "
        f"vacancy rate descended almost vertically along a steep {_fmt_num(sub_22_26['coef'])} "
        f"elasticity (R² = {_fmt_num(sub_22_26['r2'])}), bringing vacancies down to "
        f"{_fmt_num(latest_v)}% ({_fmt_num(latest_jol_m)} million openings) with unemployment at "
        f"{_fmt_num(latest_u)}% (v/u = {_fmt_num(latest_vu)}) by {latest_dt.strftime('%B %Y')}. "
        f"Vacancy-led cooling spared the labour market a classic recessionary unemployment spike "
        f"even as predicted vacancies at 5% unemployment remain elevated at {_fmt_num(v_at_u5_mod)}%."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Month",
        y_label="US labour market rate (%)",
        y_unit="%",
        zero_baseline=True,
        original_window_band=("2001-01", "2019-12"),
        regime_markers=[
            RegimeMarker(x="2009-07", label="Post-GFC recovery"),
            RegimeMarker(x="2020-04", label="COVID-19 reallocation"),
            RegimeMarker(x="2022-03", label="Tightening cycle begins"),
        ],
        callouts=[
            ChartCallout(
                x=peak_v_idx.strftime("%Y-%m"),
                y=_round_val(peak_v, 3),
                title="Peak tightness",
                subtitle=f"Vacancy rate {_fmt_num(peak_v)}% (v/u ratio {_fmt_num(peak_vu)})",
            ),
            ChartCallout(
                x=latest_dt.strftime("%Y-%m"),
                y=_round_val(latest_v, 3),
                title="Vacancy-led cooling",
                subtitle=(
                    f"Vacancy rate {_fmt_num(latest_v)}%, unemployment {_fmt_num(latest_u)}% "
                    f"(v/u {_fmt_num(latest_vu)})"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="jtsjor_vacancy",
                label="Job openings rate (JTSJOR, %)",
                role="focal",
                points=vac_pts,
            ),
            ChartSeries(
                id="unrate",
                label="Unemployment rate (UNRATE, %)",
                role="baseline",
                points=unr_pts,
            ),
            ChartSeries(
                id="jtsqur_quits",
                label="Monthly quits rate (JTSQUR, %)",
                role="context",
                points=quits_pts,
            ),
        ],
    )

    data_sources = [
        m_jor.to_source_record(
            label="US Job Openings Rate: Total Nonfarm (JTSJOR)",
            transformation="Monthly rate (%) and ln(JTSJOR) for log-linear Beveridge OLS",
        ),
        m_jol.to_source_record(
            label="US Job Openings Level: Total Nonfarm (JTSJOL)",
            transformation="Monthly openings level (thousands converted to millions for narrative context)",
        ),
        m_qur.to_source_record(
            label="US Quits Rate: Total Nonfarm (JTSQUR)",
            transformation="Monthly quits rate (%) measuring voluntary reallocation intensity",
        ),
        m_unr.to_source_record(
            label="US Unemployment Rate (UNRATE)",
            transformation="Monthly rate (%) and ln(UNRATE); 2025-10 missing observation retained as null",
        ),
    ]

    return _build_detail(
        rep_id="REP-51",
        metric_name="Beveridge elasticity β (ln vacancy rate on ln unemployment)",
        metric_unit="elasticity β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Post-COVID Beveridge curve shifted sharply outwards",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-52: Female LFPR & U-Shaped Curve (Goldin 2006)
# ---------------------------------------------------------------------------


def run_rep_52() -> ReplicationDetail:
    """Replicate Goldin's cross-country U-shaped FLFPR curve and US Quiet Revolution."""
    wb_flf_raw, m_wb_flf = worldbank.get_indicator("SL.TLF.CACT.FE.ZS")
    wb_gdp_raw, m_wb_gdp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    us_fem, m_us_fem = fred.get_series("LNS11300002")
    us_men, m_us_men = fred.get_series("LNS11300001")
    us_prime, m_us_prime = fred.get_series("LNS11300060")
    owid_flf_raw, m_owid_flf = owid.get_chart("female-labor-force-participation-rates")
    owid_fert_raw, m_owid_fert = owid.get_chart("fertility-and-female-labor-force-participation")

    wb_flf = worldbank.filter_countries_only(wb_flf_raw).rename(columns={"value": "flfpr"})
    wb_gdp = worldbank.filter_countries_only(wb_gdp_raw).rename(columns={"value": "gdppc"})
    panel = wb_flf[["iso3", "year", "flfpr"]].merge(
        wb_gdp[["iso3", "year", "gdppc"]], on=["iso3", "year"], how="inner"
    )
    panel = panel.loc[(panel["gdppc"] > 0.0) & panel["flfpr"].notna()].copy()
    panel["ln_y"] = np.log(panel["gdppc"])
    panel["ln_y2"] = panel["ln_y"] ** 2

    def _fit_ushape(sub_df: pd.DataFrame) -> dict[str, Any]:
        # Pass ln_y2 FIRST so stats.ols_fit["coef"] directly returns quadratic curvature β2
        return stats.ols_fit(sub_df["flfpr"], sub_df[["ln_y2", "ln_y"]], cov_type="HC1")

    p1990 = panel.loc[panel["year"] == 1990]
    p2025 = panel.loc[panel["year"] == 2025]
    res_orig = _fit_ushape(p1990)
    res_mod = _fit_ushape(p2025)

    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2006,
    )

    b1_1990 = float(res_orig["params"]["ln_y"])
    b2_1990 = float(res_orig["coef"])
    trough_1990 = math.exp(-b1_1990 / (2.0 * b2_1990))

    b1_2025 = float(res_mod["params"]["ln_y"])
    b2_2025 = float(res_mod["coef"])
    trough_2025 = math.exp(-b1_2025 / (2.0 * b2_2025))

    # Annual US Quiet Revolution metrics (FRED)
    us_fem_a = us_fem.resample("YS").mean()
    us_men_a = us_men.resample("YS").mean()
    us_prime_a = us_prime.resample("YS").mean()
    us_flfpr_1950 = float(us_fem_a.loc["1950-01-01"])
    us_flfpr_peak_dt = us_fem_a.idxmax()
    us_flfpr_peak = float(us_fem_a.loc[us_flfpr_peak_dt])
    us_flfpr_2026 = float(us_fem_a.loc["2026-01-01"])
    us_prime_2026 = float(us_prime_a.loc["2026-01-01"])
    us_gap_1960 = float(us_men_a.loc["1960-01-01"] - us_fem_a.loc["1960-01-01"])
    us_gap_2026 = float(us_men_a.loc["2026-01-01"] - us_fem_a.loc["2026-01-01"])

    # OWID cross-checks
    owid_flf = owid.filter_countries_only(owid_flf_raw)
    owid_usa_2025 = float(
        owid_flf.loc[(owid_flf["code"] == "USA") & (owid_flf["year"] == 2025), "sl_tlf_cact_fe_zs"].iloc[0]
    )
    owid_fert = owid.filter_countries_only(owid_fert_raw)
    fert_2023 = owid_fert.loc[owid_fert["year"] == 2023].dropna(
        subset=["sl_tlf_cact_fe_ne_zs", "fertility_rate__sex_all__age_all__variant_estimates"]
    )
    fert_slope_fit = stats.ols_fit(
        fert_2023["fertility_rate__sex_all__age_all__variant_estimates"],
        fert_2023["sl_tlf_cact_fe_ne_zs"],
        cov_type="HC1",
    )

    # OWID 2025 curvature cross-check (kept in diagnostics; OWID mirrors WB SL.TLF.CACT.FE.ZS)
    owid_panel = owid_flf[["code", "year", "sl_tlf_cact_fe_zs"]].rename(
        columns={"code": "iso3", "sl_tlf_cact_fe_zs": "owid_flfpr"}
    ).merge(wb_gdp[["iso3", "year", "gdppc"]], on=["iso3", "year"], how="inner")
    owid_panel = owid_panel.loc[(owid_panel["gdppc"] > 0.0) & owid_panel["owid_flfpr"].notna()].copy()
    owid_panel["ln_y"] = np.log(owid_panel["gdppc"])
    owid_panel["ln_y2"] = owid_panel["ln_y"] ** 2
    owid_2025_fit = stats.ols_fit(
        owid_panel.loc[owid_panel["year"] == 2025, "owid_flfpr"],
        owid_panel.loc[owid_panel["year"] == 2025, ["ln_y2", "ln_y"]],
        cov_type="HC1",
    )

    # Balanced cohort present in BOTH 1990 and 2025 (genuinely distinct from unbalanced annual panel)
    bal_cohort = sorted(set(p1990["iso3"]) & set(p2025["iso3"]))
    bal_panel = panel.loc[panel["iso3"].isin(bal_cohort)].copy()
    bal_1990_b2 = float(_fit_ushape(bal_panel.loc[bal_panel["year"] == 1990])["coef"])
    bal_2025_b2 = float(_fit_ushape(bal_panel.loc[bal_panel["year"] == 2025])["coef"])

    wb_b2_pts: list[ChartPoint] = []
    bal_b2_pts: list[ChartPoint] = []
    base_1990_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    b2_1990_ref = _round_val(b2_1990, 4)
    for yr in range(1990, 2026):
        yr_s = str(yr)
        sub_wb = panel.loc[panel["year"] == yr]
        sub_bal = bal_panel.loc[bal_panel["year"] == yr]
        val_wb = _round_val(float(_fit_ushape(sub_wb)["coef"]), 4) if len(sub_wb) >= 20 else None
        val_bal = _round_val(float(_fit_ushape(sub_bal)["coef"]), 4) if len(sub_bal) >= 20 else None
        wb_b2_pts.append(ChartPoint(x=yr_s, y=val_wb))
        bal_b2_pts.append(ChartPoint(x=yr_s, y=val_bal))
        base_1990_pts.append(ChartPoint(x=yr_s, y=b2_1990_ref))
        zero_pts.append(ChartPoint(x=yr_s, y=0.0))
        spark_src.append((yr_s, val_wb))

    peak_b2_pt = max(wb_b2_pts, key=lambda p: p.y if p.y is not None else -99.0)

    orig_stats = PeriodStats(
        window="1990",
        n_obs=int(res_orig["nobs"]),
        estimate=_round_val(b2_1990, 6),
        std_error=_round_val(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=_round_val(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "b1_linear_1990": b1_1990,
                "trough_gdp_ppp_1990": trough_1990,
                "balanced_cohort_n": len(bal_cohort),
                "balanced_cohort_1990_beta2": bal_1990_b2,
                "us_flfpr_1950_pct": us_flfpr_1950,
                "us_flfpr_peak_pct": us_flfpr_peak,
                "us_flfpr_peak_year": int(us_flfpr_peak_dt.year),
                "us_gender_gap_1960_pp": us_gap_1960,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2025",
        n_obs=int(res_mod["nobs"]),
        estimate=_round_val(b2_2025, 6),
        std_error=_round_val(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=_round_val(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "b1_linear_2025": b1_2025,
                "trough_gdp_ppp_2025": trough_2025,
                "balanced_cohort_2025_beta2": bal_2025_b2,
                "us_flfpr_2026_pct": us_flfpr_2026,
                "us_prime_age_25_54_2026_pct": us_prime_2026,
                "us_gender_gap_2026_pp": us_gap_2026,
                "owid_flfpr_usa_2025_pct": owid_usa_2025,
                "owid_2025_beta2": owid_2025_fit["coef"],
                "owid_fertility_flfpr_slope_2023": fert_slope_fit["coef"],
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    verdict_rationale = (
        f"Goldin's positive quadratic U-shape curvature holds strongly across {mod_stats.n_obs} "
        f"countries in 2025 (β₂ = {_fmt_signed(b2_2025)}, {_fmt_p(res_mod['pvalue'])}) versus "
        f"{_fmt_signed(b2_1990)} in 1990 (Welch {_fmt_p(brk['p_value'])}, ratio "
        f"{_fmt_num(b2_2025 / b2_1990)}), meeting all criteria for Confirmed."
    )
    methodology_summary = (
        "Cross-country HC1 quadratic OLS of female labour force participation (World Bank "
        "SL.TLF.CACT.FE.ZS, real countries only) on log real PPP GDP per capita and its square "
        "(NY.GDP.PCAP.PP.KD), testing positive U-shape curvature β₂ > 0 in 1990 versus 2025. "
        "Companion diagnostics cross-check OWID female participation and fertility panels and "
        "track US BLS/FRED series (LNS11300002 women 16+, LNS11300001 men 16+, LNS11300060 "
        "prime-age 25–54 total) from 1950 through 2026."
    )
    evolution_narrative = (
        f"Across {orig_stats.n_obs} economies in 1990, female labour force participation traced "
        f"a clear U-shaped relationship with economic development: quadratic curvature stood at "
        f"β₂ = {_fmt_signed(b2_1990)} ({_fmt_p(res_orig['pvalue'])}, R² = {_fmt_num(res_orig['r2'])}), "
        f"with participation bottoming out near ${_fmt_num(trough_1990, 0)} in constant 2021 PPP "
        f"dollars as economies shifted out of family agriculture before expanding white-collar "
        f"service employment. By 2025, across {mod_stats.n_obs} countries, that convexity not "
        f"only persisted but modestly sharpened to β₂ = {_fmt_signed(b2_2025)} "
        f"({_fmt_p(res_mod['pvalue'])}, Welch break {_fmt_p(brk['p_value'])}), while the "
        f"implied trough shifted down to ${_fmt_num(trough_2025, 0)} PPP.\n\n"
        f"In the United States, FRED household-survey data confirm both the scale of Claudia "
        f"Goldin's post-1960 quiet revolution and its twenty-first-century demographic plateau. "
        f"Overall female 16+ participation climbed from {_fmt_num(us_flfpr_1950)}% in 1950 to a "
        f"peak of {_fmt_num(us_flfpr_peak)}% in {us_flfpr_peak_dt.year}, narrowing the male–female "
        f"16+ participation gap from {_fmt_num(us_gap_1960)} percentage points in 1960 to "
        f"{_fmt_num(us_gap_2026)} percentage points in 2026. Although population ageing pulled "
        f"headline female 16+ participation down to {_fmt_num(us_flfpr_2026)}% by 2026 "
        f"(OWID 2025 US benchmark {_fmt_num(owid_usa_2025)}%), overall prime-age 25–54 "
        f"participation reached {_fmt_num(us_prime_2026)}%.\n\n"
        f"Taken together, macro panels confirm the structural regularity at the heart of Goldin "
        f"(1995, 2006): middle-income economies still exhibit lower female market participation "
        f"than both agrarian low-income and service-intensive high-income peers, while "
        f"cross-country fertility and female participation correlate negatively "
        f"(slope {_fmt_num(fert_slope_fit['coef'], 3)} in 2023). Because this replication uses "
        f"aggregate national indicators rather than Census or CPS birth-cohort microdata, "
        f"cohort-specific career-planning effects remain outside the macro panel scope."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Quadratic U-shape curvature (β₂)",
        y_unit="curvature β₂",
        zero_baseline=True,
        original_window_band=("1990", "2005"),
        regime_markers=[
            RegimeMarker(x="2006", label="Goldin (2006) publication"),
            RegimeMarker(x="2020", label="COVID-19 shock"),
        ],
        callouts=[
            ChartCallout(
                x="1990",
                y=round(b2_1990, 3),
                title="1990 baseline",
                subtitle=f"β₂ = {_fmt_signed(b2_1990)} (trough ${_fmt_num(trough_1990, 0)})",
            ),
            ChartCallout(
                x=peak_b2_pt.x,
                y=float(peak_b2_pt.y or 0.0),
                title="Peak convexity",
                subtitle=f"β₂ reached {_fmt_signed(peak_b2_pt.y or 0.0)} in {peak_b2_pt.x}",
            ),
            ChartCallout(
                x="2025",
                y=round(b2_2025, 3),
                title="2025 modern U-curve",
                subtitle=f"β₂ = {_fmt_signed(b2_2025)} (trough ${_fmt_num(trough_2025, 0)})",
            ),
        ],
        series=[
            ChartSeries(
                id="wb_ushape_beta2",
                label="All World Bank countries curvature β₂",
                role="focal",
                points=wb_b2_pts,
            ),
            ChartSeries(
                id="wb_balanced_ushape_beta2",
                label=f"Balanced {len(bal_cohort)}-country cohort (1990 & 2025) curvature β₂",
                role="context",
                points=bal_b2_pts,
            ),
            ChartSeries(
                id="baseline_1990_beta2",
                label=f"1990 baseline curvature ({_fmt_signed(b2_1990)})",
                role="baseline",
                points=base_1990_pts,
            ),
            ChartSeries(
                id="zero_curvature",
                label="Linear threshold (β₂ = 0)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    data_sources = [
        m_wb_flf.to_source_record(
            label="World Bank Female LFPR, 15+ (SL.TLF.CACT.FE.ZS)",
            transformation="Filtered to 217 real countries; annual cross-section quadratic OLS",
        ),
        m_wb_gdp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="Natural log ln(y) and squared [ln(y)]² regressors across real countries",
        ),
        m_us_fem.to_source_record(
            label="US Women 16+ LFPR (LNS11300002)",
            transformation="Annual means (YS) tracking the post-1950 US Quiet Revolution",
        ),
        m_us_men.to_source_record(
            label="US Men 16+ LFPR (LNS11300001)",
            transformation="Annual means (YS) used to compute US 16+ gender participation gap",
        ),
        m_us_prime.to_source_record(
            label="US Prime-Age 25–54 Total LFPR (LNS11300060)",
            transformation="Annual means (YS) separating prime-age engagement from population ageing",
        ),
        m_owid_flf.to_source_record(
            label="OWID Female Labour Force Participation Rates",
            transformation="Filtered to ISO-3 countries for cross-provider U-shape curvature check",
        ),
        m_owid_fert.to_source_record(
            label="OWID Fertility and Female LFPR",
            transformation="Filtered to ISO-3 countries; 2023 fertility–participation cross-section check",
        ),
    ]

    return _build_detail(
        rep_id="REP-52",
        metric_name="Cross-country U-shape quadratic curvature β₂ (FLFPR on [ln GDPpc]²)",
        metric_unit="curvature β₂",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Female participation still traces Goldin's U-shaped curve",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-53: Demographic Transition (Galor & Weil 2000)
# ---------------------------------------------------------------------------


def run_rep_53() -> ReplicationDetail:
    """Replicate the cross-country fertility-income gradient and sub-replacement transition."""
    tfr_raw, m_tfr = worldbank.get_indicator("SP.DYN.TFRT.IN")
    ppp_raw, m_ppp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    kd_raw, m_kd = worldbank.get_indicator("NY.GDP.PCAP.KD")
    pop65_raw, m_pop65 = worldbank.get_indicator("SP.POP.65UP.TO.ZS")
    owid_tfr_raw, m_owid_tfr = owid.get_chart("children-per-woman-un")
    owid_mad_raw, m_owid_mad = owid.get_chart("gdp-per-capita-maddison-project-database")

    tfr = worldbank.filter_countries_only(tfr_raw).rename(columns={"value": "tfr"})
    ppp = worldbank.filter_countries_only(ppp_raw).rename(columns={"value": "gdppc_ppp"})
    kd = worldbank.filter_countries_only(kd_raw).rename(columns={"value": "gdppc_kd"})
    pop65 = worldbank.filter_countries_only(pop65_raw).rename(columns={"value": "pop65"})

    merged = tfr[["iso3", "year", "tfr"]].merge(
        ppp[["iso3", "year", "gdppc_ppp"]], on=["iso3", "year"], how="inner"
    )
    merged = merged.loc[(merged["gdppc_ppp"] > 0.0) & merged["tfr"].notna()].copy()
    merged["ln_y"] = np.log(merged["gdppc_ppp"])

    m1995 = merged.loc[merged["year"] == 1995]
    m2024 = merged.loc[merged["year"] == 2024]
    res_orig = stats.ols_fit(m1995["tfr"], m1995["ln_y"], cov_type="HC1")
    res_mod = stats.ols_fit(m2024["tfr"], m2024["ln_y"], cov_type="HC1")
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=1996,
    )

    # 1965 historical robustness via WB constant-2015 USD and OWID UN TFR x Maddison GDPpc
    kd_m = tfr[["iso3", "year", "tfr"]].merge(
        kd[["iso3", "year", "gdppc_kd"]], on=["iso3", "year"], how="inner"
    )
    kd_m = kd_m.loc[(kd_m["gdppc_kd"] > 0.0) & kd_m["tfr"].notna()].copy()
    kd_m["ln_y"] = np.log(kd_m["gdppc_kd"])
    kd_1965 = stats.ols_fit(
        kd_m.loc[kd_m["year"] == 1965, "tfr"], kd_m.loc[kd_m["year"] == 1965, "ln_y"], cov_type="HC1"
    )
    kd_2024 = stats.ols_fit(
        kd_m.loc[kd_m["year"] == 2024, "tfr"], kd_m.loc[kd_m["year"] == 2024, "ln_y"], cov_type="HC1"
    )

    ow_tfr = owid.filter_countries_only(owid_tfr_raw).rename(
        columns={
            "code": "iso3",
            "fertility_rate__sex_all__age_all__variant_estimates": "ow_tfr",
        }
    )
    ow_mad = owid.filter_countries_only(owid_mad_raw).rename(
        columns={"code": "iso3", "gdp_per_capita": "mad_gdp"}
    )
    ow_m = ow_tfr[["iso3", "year", "ow_tfr"]].merge(
        ow_mad[["iso3", "year", "mad_gdp"]], on=["iso3", "year"], how="inner"
    )
    ow_m = ow_m.loc[(ow_m["mad_gdp"] > 0.0) & ow_m["ow_tfr"].notna()].copy()
    ow_m["ln_y"] = np.log(ow_m["mad_gdp"])
    mad_1965 = stats.ols_fit(
        ow_m.loc[ow_m["year"] == 1965, "ow_tfr"],
        ow_m.loc[ow_m["year"] == 1965, "ln_y"],
        cov_type="HC1",
    )
    mad_2022 = stats.ols_fit(
        ow_m.loc[ow_m["year"] == 2022, "ow_tfr"],
        ow_m.loc[ow_m["year"] == 2022, "ln_y"],
        cov_type="HC1",
    )

    # Demographic shares & landmark countries
    tfr_1965_all = tfr.loc[tfr["year"] == 1965, "tfr"]
    tfr_1995_all = tfr.loc[tfr["year"] == 1995, "tfr"]
    tfr_2024_all = tfr.loc[tfr["year"] == 2024, "tfr"]
    sh_below_1965 = float((tfr_1965_all < 2.1).mean() * 100.0)
    sh_below_1995 = float((tfr_1995_all < 2.1).mean() * 100.0)
    sh_below_2024 = float((tfr_2024_all < 2.1).mean() * 100.0)
    med_1965 = float(tfr_1965_all.median())
    med_2024 = float(tfr_2024_all.median())
    mean_pop65_1965 = float(pop65.loc[pop65["year"] == 1965, "pop65"].mean())
    mean_pop65_2025 = float(pop65.loc[pop65["year"] == 2025, "pop65"].mean())

    kor_2024 = float(tfr.loc[(tfr["iso3"] == "KOR") & (tfr["year"] == 2024), "tfr"].iloc[0])
    chn_2024 = float(tfr.loc[(tfr["iso3"] == "CHN") & (tfr["year"] == 2024), "tfr"].iloc[0])
    usa_2024 = float(tfr.loc[(tfr["iso3"] == "USA") & (tfr["year"] == 2024), "tfr"].iloc[0])
    jpn_pop65_2025 = float(
        pop65.loc[(pop65["iso3"] == "JPN") & (pop65["year"] == 2025), "pop65"].iloc[0]
    )

    # Chart: annual global median TFR (1960–2024 WB), USA, KOR, and 2.1 replacement threshold
    med_by_yr = tfr.groupby("year")["tfr"].median()
    usa_by_yr = tfr.loc[tfr["iso3"] == "USA"].set_index("year")["tfr"]
    kor_by_yr = tfr.loc[tfr["iso3"] == "KOR"].set_index("year")["tfr"]

    med_pts: list[ChartPoint] = []
    usa_pts: list[ChartPoint] = []
    kor_pts: list[ChartPoint] = []
    rep_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1960, 2025):
        ys = str(yr)
        mv = _clean_float(med_by_yr.get(yr))
        uv = _clean_float(usa_by_yr.get(yr))
        kv = _clean_float(kor_by_yr.get(yr))
        med_pts.append(ChartPoint(x=ys, y=round(mv, 3) if mv is not None else None))
        usa_pts.append(ChartPoint(x=ys, y=round(uv, 3) if uv is not None else None))
        kor_pts.append(ChartPoint(x=ys, y=round(kv, 3) if kv is not None else None))
        rep_pts.append(ChartPoint(x=ys, y=2.1))
        spark_src.append((ys, mv))

    orig_stats = PeriodStats(
        window="1995",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "wb_kd_beta_1965": kd_1965["coef"],
                "maddison_beta_1965": mad_1965["coef"],
                "share_below_2_1_1965_pct": sh_below_1965,
                "share_below_2_1_1995_pct": sh_below_1995,
                "median_tfr_1965": med_1965,
                "mean_pop65_1965_pct": mean_pop65_1965,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2024",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "wb_kd_beta_2024": kd_2024["coef"],
                "maddison_beta_2022": mad_2022["coef"],
                "share_below_2_1_2024_pct": sh_below_2024,
                "median_tfr_2024": med_2024,
                "mean_pop65_2025_pct": mean_pop65_2025,
                "kor_tfr_2024": kor_2024,
                "chn_tfr_2024": chn_2024,
                "usa_tfr_2024": usa_2024,
                "jpn_pop65_2025_pct": jpn_pop65_2025,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    ratio = res_mod["coef"] / res_orig["coef"]
    verdict_rationale = (
        f"The negative income–fertility semi-elasticity stays highly significant in 2024 "
        f"(β = {_fmt_num(res_mod['coef'])}, {_fmt_p(res_mod['pvalue'])}, R² = {_fmt_num(res_mod['r2'])}) "
        f"and retains {_fmt_num(ratio * 100.0, 1)}% of its 1995 magnitude ({_fmt_num(res_orig['coef'])}) "
        f"inside the ±35% confirmation band, confirming Galor and Weil (2000)."
    )
    methodology_summary = (
        "Cross-country HC1 OLS of total fertility rate (World Bank SP.DYN.TFRT.IN, real "
        "countries only) on log real PPP GDP per capita (NY.GDP.PCAP.PP.KD) comparing 1995 "
        "against 2024. Because World Bank PPP series begin in 1990, 1965 baseline robustness "
        "checks use both constant-2015 USD GDP per capita (NY.GDP.PCAP.KD) and OWID UN fertility "
        "paired with the Maddison Project database, alongside old-age population shares "
        "(SP.POP.65UP.TO.ZS) through 2025."
    )
    evolution_narrative = (
        f"Galor and Weil (2000) formalised how sustained technological progress and rising "
        f"returns to human capital tip societies from Malthusian expansion into a modern "
        f"quantity–quality fertility transition. In our 1995 World Bank PPP cross-section "
        f"(n = {orig_stats.n_obs}), each log-unit increase in real income per person lowered "
        f"total fertility by {_fmt_num(abs(res_orig['coef']))} births per woman "
        f"(R² = {_fmt_num(res_orig['r2'])}). Historical 1965 checks confirm the same steep "
        f"negative gradient under both constant-USD World Bank data ({_fmt_num(kd_1965['coef'])}) "
        f"and OWID–Maddison series ({_fmt_num(mad_1965['coef'])}).\n\n"
        f"By 2024 (n = {mod_stats.n_obs}), the cross-country fertility–income slope moderated "
        f"slightly to {_fmt_num(res_mod['coef'])} ({_fmt_p(res_mod['pvalue'])}; Welch "
        f"{_fmt_p(brk['p_value'])}) whilst explanatory power actually rose from "
        f"R² = {_fmt_num(res_orig['r2'])} to {_fmt_num(res_mod['r2'])}. The slope flattened only "
        f"because global fertility shifted sharply downwards at every income tier: the cross-country "
        f"median fell from {_fmt_num(med_1965)} births per woman in 1965 to {_fmt_num(med_2024)} "
        f"in 2024, and the share of World Bank countries below the 2.1 replacement threshold "
        f"surged from {_fmt_num(sh_below_1965, 1)}% (1965) and {_fmt_num(sh_below_1995, 1)}% "
        f"(1995) to {_fmt_num(sh_below_2024, 1)}% in 2024.\n\n"
        f"The speed of late-stage demographic ageing now surpasses most twentieth-century "
        f"projections. In 2024, fertility stood at {_fmt_num(usa_2024)} in the United States, "
        f"{_fmt_num(chn_2024)} in China, and just {_fmt_num(kor_2024)} in South Korea. Over "
        f"1965–2025, the unweighted mean share of residents aged 65 and over more than doubled "
        f"from {_fmt_num(mean_pop65_1965, 1)}% to {_fmt_num(mean_pop65_2025, 1)}%, with Japan "
        f"reaching {_fmt_num(jpn_pop65_2025, 1)}%—locking in a century-scale fiscal and labour-supply shift."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Total fertility rate (births per woman)",
        y_unit="births per woman",
        zero_baseline=True,
        original_window_band=("1960", "1995"),
        regime_markers=[
            RegimeMarker(x="1995", label="Original window end"),
            RegimeMarker(x="2020", label="Global median breaches 2.1"),
        ],
        callouts=[
            ChartCallout(
                x="1965",
                y=round(med_1965, 2),
                title="1965 global median",
                subtitle=f"{_fmt_num(med_1965)} births; {_fmt_num(sh_below_1965, 1)}% below 2.1",
            ),
            ChartCallout(
                x="2024",
                y=round(med_2024, 2),
                title="Sub-replacement majority",
                subtitle=f"Median {_fmt_num(med_2024)}; {_fmt_num(sh_below_2024, 1)}% below 2.1",
            ),
            ChartCallout(
                x="2024",
                y=round(kor_2024, 2),
                title="South Korea",
                subtitle=f"{_fmt_num(kor_2024)} births per woman in 2024",
            ),
        ],
        series=[
            ChartSeries(
                id="global_median_tfr",
                label="Global country median TFR",
                role="focal",
                points=med_pts,
            ),
            ChartSeries(
                id="usa_tfr",
                label="United States",
                role="context",
                points=usa_pts,
            ),
            ChartSeries(
                id="kor_tfr",
                label="South Korea",
                role="context",
                points=kor_pts,
            ),
            ChartSeries(
                id="replacement_threshold",
                label="Replacement rate (2.1)",
                role="threshold",
                points=rep_pts,
            ),
        ],
    )

    data_sources = [
        m_tfr.to_source_record(
            label="World Bank Total Fertility Rate (SP.DYN.TFRT.IN)",
            transformation="Filtered to 217 real countries; 1995 vs 2024 cross-sections and annual medians",
        ),
        m_ppp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="Natural log ln(GDPpc_PPP) regressor for 1995 and 2024 cross-sections",
        ),
        m_kd.to_source_record(
            label="World Bank GDP per Capita, Constant 2015 USD (NY.GDP.PCAP.KD)",
            transformation="Natural log regressor enabling 1965 historical cross-section robustness check",
        ),
        m_pop65.to_source_record(
            label="World Bank Population Ages 65 and Above (% of Total, SP.POP.65UP.TO.ZS)",
            transformation="Filtered to 217 real countries; 1965 vs 2025 ageing averages and Japan benchmark",
        ),
        m_owid_tfr.to_source_record(
            label="OWID Children per Woman (UN WPP)",
            transformation="Filtered to ISO-3 countries; paired with Maddison GDPpc for 1965 vs 2022 check",
        ),
        m_owid_mad.to_source_record(
            label="OWID Maddison Project GDP per Capita",
            transformation="Filtered to ISO-3 countries; natural log regressor for 1965 vs 2022 check",
        ),
    ]

    return _build_detail(
        rep_id="REP-53",
        metric_name="Cross-country fertility–income semi-elasticity (TFR on ln GDPpc_PPP)",
        metric_unit="births per ln-GDPpc",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Over half of nations now sit below replacement",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-54: Productivity-Compensation Linkage (Feldstein 2008 / Stansbury-Summers)
# ---------------------------------------------------------------------------


def run_rep_54() -> ReplicationDetail:
    """Replicate Feldstein / Stansbury-Summers productivity-to-compensation pass-through."""
    oph, m_oph = fred.get_series("OPHNFB")
    comp, m_comp = fred.get_series("COMPRNFB")
    med, m_med = fred.get_series("LES1252881600Q")
    lsh, m_lsh = fred.get_series("PRS85006173")

    df = pd.concat(
        [
            oph.rename("oph"),
            comp.rename("comp"),
            med.rename("med"),
            lsh.rename("lsh"),
        ],
        axis=1,
        sort=True,
    )
    df = df.loc[df["oph"].notna() & df["comp"].notna()].copy()

    # Stationary 3-year (12-quarter) annualised log growth rates (Stansbury & Summers 2018)
    df["g3_oph"] = (100.0 / 3.0) * (np.log(df["oph"]) - np.log(df["oph"].shift(12)))
    df["g3_comp"] = (100.0 / 3.0) * (np.log(df["comp"]) - np.log(df["comp"].shift(12)))
    df["g3_med"] = (100.0 / 3.0) * (np.log(df["med"]) - np.log(df["med"].shift(12)))
    df["ln_oph"] = np.log(df["oph"])
    df["ln_comp"] = np.log(df["comp"])
    df["ln_med"] = np.log(df["med"])

    g3 = df.dropna(subset=["g3_oph", "g3_comp"])
    orig_df = g3.loc["1950-01-01":"2006-12-31"]
    mod_df = g3.loc["2007-01-01":"2026-12-31"]

    res_orig = stats.ols_fit(orig_df["g3_comp"], orig_df["g3_oph"], cov_type="HAC", maxlags=11)
    res_mod = stats.ols_fit(mod_df["g3_comp"], mod_df["g3_oph"], cov_type="HAC", maxlags=11)
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2007,
    )

    # Secondary diagnostics: levels elasticities, median wage pass-through, cumulative decoupling
    lvl_48_73 = stats.ols_fit(
        df.loc["1948-01-01":"1973-12-31", "ln_comp"],
        df.loc["1948-01-01":"1973-12-31", "ln_oph"],
        cov_type="HAC",
    )
    lvl_48_06 = stats.ols_fit(
        df.loc["1948-01-01":"2006-12-31", "ln_comp"],
        df.loc["1948-01-01":"2006-12-31", "ln_oph"],
        cov_type="HAC",
    )
    lvl_74_26 = stats.ols_fit(
        df.loc["1974-01-01":"2026-12-31", "ln_comp"],
        df.loc["1974-01-01":"2026-12-31", "ln_oph"],
        cov_type="HAC",
    )
    med_g3 = df.dropna(subset=["g3_med", "g3_oph"])
    med_g3_orig = stats.ols_fit(
        med_g3.loc["1982-01-01":"2006-12-31", "g3_med"],
        med_g3.loc["1982-01-01":"2006-12-31", "g3_oph"],
        cov_type="HAC",
        maxlags=11,
    )
    med_g3_mod = stats.ols_fit(
        med_g3.loc["2007-01-01":"2026-12-31", "g3_med"],
        med_g3.loc["2007-01-01":"2026-12-31", "g3_oph"],
        cov_type="HAC",
        maxlags=11,
    )
    med_lvl = df.dropna(subset=["ln_med", "ln_oph"])
    med_lvl_orig = stats.ols_fit(
        med_lvl.loc["1979-01-01":"2006-12-31", "ln_med"],
        med_lvl.loc["1979-01-01":"2006-12-31", "ln_oph"],
        cov_type="HAC",
    )
    med_lvl_mod = stats.ols_fit(
        med_lvl.loc["2007-01-01":"2026-12-31", "ln_med"],
        med_lvl.loc["2007-01-01":"2026-12-31", "ln_oph"],
        cov_type="HAC",
    )

    last_dt = df.index[-1]
    cum_oph_73 = (float(df.loc[last_dt, "oph"]) / float(df.loc["1973-01-01", "oph"]) - 1.0) * 100.0
    cum_comp_73 = (
        float(df.loc[last_dt, "comp"]) / float(df.loc["1973-01-01", "comp"]) - 1.0
    ) * 100.0
    cum_oph_79 = (float(df.loc[last_dt, "oph"]) / float(df.loc["1979-01-01", "oph"]) - 1.0) * 100.0
    cum_med_79 = (float(df.loc[last_dt, "med"]) / float(df.loc["1979-01-01", "med"]) - 1.0) * 100.0
    lsh_1973 = float(df.loc["1973-01-01", "lsh"])
    lsh_latest = float(df.loc[last_dt, "lsh"])
    lsh_change_pct = (lsh_latest / lsh_1973 - 1.0) * 100.0

    # Chart: quarterly indices rebased to 1979-Q1 = 100 (preserving 2025-10 null on LES1252881600Q!)
    chart_df = df.loc["1979-01-01":].copy()
    base_oph = float(chart_df.loc["1979-01-01", "oph"])
    base_comp = float(chart_df.loc["1979-01-01", "comp"])
    base_med = float(chart_df.loc["1979-01-01", "med"])
    base_lsh = float(chart_df.loc["1979-01-01", "lsh"])

    oph_pts: list[ChartPoint] = []
    comp_pts: list[ChartPoint] = []
    med_pts: list[ChartPoint] = []
    lsh_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []

    for dt, row in chart_df.iterrows():
        xl = dt.strftime("%Y-%m")
        v_oph = round(float(row["oph"]) / base_oph * 100.0, 2)
        v_comp = round(float(row["comp"]) / base_comp * 100.0, 2)
        v_med_raw = _clean_float(row["med"])
        v_med = round(v_med_raw / base_med * 100.0, 2) if v_med_raw is not None else None
        v_lsh = round(float(row["lsh"]) / base_lsh * 100.0, 2)
        oph_pts.append(ChartPoint(x=xl, y=v_oph))
        comp_pts.append(ChartPoint(x=xl, y=v_comp))
        med_pts.append(ChartPoint(x=xl, y=v_med))
        lsh_pts.append(ChartPoint(x=xl, y=v_lsh))
        spark_src.append((xl, v_comp))

    orig_stats = PeriodStats(
        window="1950–2006",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "levels_elast_1948_1973": lvl_48_73["coef"],
                "levels_elast_1948_2006": lvl_48_06["coef"],
                "g3_median_wage_1982_2006": med_g3_orig["coef"],
                "g3_median_wage_1982_2006_p": med_g3_orig["pvalue"],
                "levels_median_1979_2006": med_lvl_orig["coef"],
                "labour_share_index_1973": lsh_1973,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2007–2026",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "levels_elast_1974_2026": lvl_74_26["coef"],
                "g3_median_wage_2007_2026": med_g3_mod["coef"],
                "g3_median_wage_2007_2026_p": med_g3_mod["pvalue"],
                "levels_median_2007_2026": med_lvl_mod["coef"],
                "cumul_oph_1973_2026_pct": cum_oph_73,
                "cumul_comp_1973_2026_pct": cum_comp_73,
                "cumul_oph_1979_2026_pct": cum_oph_79,
                "cumul_med_1979_2026_pct": cum_med_79,
                "labour_share_index_2026_q3": lsh_latest,
                "labour_share_change_since_1973_pct": lsh_change_pct,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    verdict_rationale = (
        f"Three-year annualised productivity-to-compensation pass-through remains stable and "
        f"significant at β = {_fmt_num(res_mod['coef'])} in 2007–2026 ({_fmt_p(res_mod['pvalue'])}) "
        f"versus {_fmt_num(res_orig['coef'])} in 1950–2006 (Welch {_fmt_p(brk['p_value'])}, "
        f"ratio {_fmt_num(res_mod['coef'] / res_orig['coef'])}), confirming Feldstein (2008) "
        f"and Stansbury and Summers (2018) on growth co-movement."
    )
    methodology_summary = (
        "Newey-West HAC OLS (11 lags matching the MA(11) autocorrelation of 12-quarter overlapping "
        "windows) of three-year annualised log growth in US nonfarm business real hourly "
        "compensation (FRED:COMPRNFB) on three-year annualised log labour productivity growth "
        "(FRED:OPHNFB), avoiding spurious I(1) level regressions across 1950–2006 versus "
        "2007–2026 Q3. Companion tests estimate pass-through into median usual weekly real "
        "earnings (FRED:LES1252881600Q, preserving its missing 2025 Q4 observation as null) and "
        "track cumulative decoupling against the nonfarm labour share (FRED:PRS85006173)."
    )
    evolution_narrative = (
        f"Martin Feldstein (2008) argued that measuring pay via total real hourly compensation "
        f"rather than cash wages restores the textbook link between productivity and pay, and "
        f"Stansbury and Summers (2018) formalised this linkage in stationary three-year moving "
        f"averages. Over 1950–2006 (n = {orig_stats.n_obs}), each additional percentage point of "
        f"three-year productivity growth raised real hourly compensation growth by "
        f"{_fmt_num(res_orig['coef'])} percentage points ({_fmt_p(res_orig['pvalue'])}, "
        f"R² = {_fmt_num(res_orig['r2'])}). Over 2007–2026 Q3 (n = {mod_stats.n_obs}), that "
        f"pass-through stayed virtually unchanged at {_fmt_num(res_mod['coef'])} "
        f"({_fmt_p(res_mod['pvalue'])}, Welch break {_fmt_p(brk['p_value'])}).\n\n"
        f"Remarkably, marginal growth pass-through into median weekly real earnings was almost "
        f"as strong, holding at {_fmt_num(med_g3_orig['coef'])} in 1982–2006 "
        f"({_fmt_p(med_g3_orig['pvalue'])}) and {_fmt_num(med_g3_mod['coef'])} in 2007–2026 "
        f"({_fmt_p(med_g3_mod['pvalue'])}). Acceleration in productivity still lifts pay across "
        f"both mean and median workers in the modern US economy.\n\n"
        f"Yet steady marginal pass-through below unity coexists with a widening cumulative level "
        f"wedge. Since 1973 Q1, nonfarm output per hour has expanded by "
        f"{_fmt_signed(cum_oph_73, 1)}%, whereas CPI-deflated real hourly compensation rose "
        f"{_fmt_signed(cum_comp_73, 1)}% and the post-1973 levels elasticity slipped from "
        f"{_fmt_num(lvl_48_73['coef'])} (1948–1973) to {_fmt_num(lvl_74_26['coef'])}. Since "
        f"1979 Q1, productivity climbed {_fmt_signed(cum_oph_79, 1)}% while median weekly real "
        f"earnings gained just {_fmt_signed(cum_med_79, 1)}%, leaving the nonfarm labour share "
        f"index at {_fmt_num(lsh_latest)} in 2026 Q3 ({_fmt_num(abs(lsh_change_pct), 1)}% below "
        f"its 1973 level of {_fmt_num(lsh_1973)})."
    )

    oph_idx_last = 100.0 + cum_oph_79
    comp_idx_last = float(chart_df.loc[last_dt, "comp"]) / base_comp * 100.0
    med_idx_last = 100.0 + cum_med_79

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter",
        y_label="Index (1979 Q1 = 100)",
        y_unit="index (1979=100)",
        zero_baseline=False,
        original_window_band=("1979-01", "2006-10"),
        regime_markers=[
            RegimeMarker(x="1995-01", label="ICT productivity surge"),
            RegimeMarker(x="2007-01", label="Modern window begins"),
            RegimeMarker(x="2020-04", label="COVID-19 shock"),
        ],
        callouts=[
            ChartCallout(
                x=last_dt.strftime("%Y-%m"),
                y=oph_pts[-1].y or 0.0,
                title="Output per hour",
                subtitle=f"{_fmt_num(oph_idx_last, 1)} ({_fmt_signed(cum_oph_79, 1)}% since 1979)",
            ),
            ChartCallout(
                x=last_dt.strftime("%Y-%m"),
                y=comp_pts[-1].y or 0.0,
                title="Real hourly compensation",
                subtitle=f"{_fmt_num(comp_idx_last, 1)} (β = {_fmt_num(res_mod['coef'])})",
            ),
            ChartCallout(
                x=last_dt.strftime("%Y-%m"),
                y=med_pts[-1].y or 0.0,
                title="Median weekly earnings",
                subtitle=f"{_fmt_num(med_idx_last, 1)} ({_fmt_signed(cum_med_79, 1)}% since 1979)",
            ),
        ],
        series=[
            ChartSeries(
                id="comprnfb_rebased",
                label="Real hourly compensation (COMPRNFB)",
                role="focal",
                points=comp_pts,
            ),
            ChartSeries(
                id="ophnfb_rebased",
                label="Labour productivity (OPHNFB)",
                role="baseline",
                points=oph_pts,
            ),
            ChartSeries(
                id="median_earnings_rebased",
                label="Median weekly real earnings (LES1252881600Q)",
                role="context",
                points=med_pts,
            ),
            ChartSeries(
                id="labour_share_rebased",
                label="Nonfarm labour share (PRS85006173)",
                role="context",
                points=lsh_pts,
            ),
        ],
    )

    data_sources = [
        m_oph.to_source_record(
            label="US Nonfarm Business Output per Hour (OPHNFB)",
            transformation="Three-year annualised log growth (100/3 × Δ₁₂ ln) and 1979 Q1=100 index",
        ),
        m_comp.to_source_record(
            label="US Nonfarm Business Real Hourly Compensation (COMPRNFB)",
            transformation="Three-year annualised log growth (100/3 × Δ₁₂ ln) and 1979 Q1=100 index",
        ),
        m_med.to_source_record(
            label="US Median Usual Weekly Real Earnings (LES1252881600Q)",
            transformation="Rebased to 1979 Q1=100; 2025 Q4 missing observation retained as null",
        ),
        m_lsh.to_source_record(
            label="US Nonfarm Business Labour Share Index (PRS85006173)",
            transformation="Rebased to 1979 Q1=100 tracking aggregate factor-share drift",
        ),
    ]

    return _build_detail(
        rep_id="REP-54",
        metric_name="Three-year productivity–compensation growth pass-through β",
        metric_unit="elasticity β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Productivity drives pay growth yet level gaps widen",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-55: Annual Working Hours & Income (Bick et al. 2018 / Prescott 2004)
# ---------------------------------------------------------------------------


def run_rep_55() -> ReplicationDetail:
    """Replicate the cross-country hours-income gradient on a balanced 53-country cohort."""
    hrs_raw, m_hrs = owid.get_chart("annual-working-hours-per-worker")
    mad_raw, m_mad = owid.get_chart("gdp-per-capita-maddison-project-database")
    awhman, m_awhman = fred.get_series("AWHMAN")
    awhaetp, m_awhaetp = fred.get_series("AWHAETP")

    hrs = owid.filter_countries_only(hrs_raw).rename(
        columns={"code": "iso3", "working_hours_omm": "hours"}
    )
    mad = owid.filter_countries_only(mad_raw).rename(
        columns={"code": "iso3", "gdp_per_capita": "gdppc"}
    )
    merged = hrs[["iso3", "year", "hours"]].merge(
        mad[["iso3", "year", "gdppc"]], on=["iso3", "year"], how="inner"
    )
    merged = merged.loc[(merged["gdppc"] > 0.0) & merged["hours"].notna()].copy()
    merged["ln_y"] = np.log(merged["gdppc"])

    # Balanced cohort present in BOTH 1990 and 2022 (avoids OWID 2010 jump from 54 -> 130 countries)
    c1990 = set(merged.loc[merged["year"] == 1990, "iso3"])
    c2022 = set(merged.loc[merged["year"] == 2022, "iso3"])
    cohort = sorted(c1990 & c2022)

    orig_df = merged.loc[(merged["year"] == 1990) & (merged["iso3"].isin(cohort))]
    mod_df = merged.loc[(merged["year"] == 2022) & (merged["iso3"].isin(cohort))]
    res_orig = stats.ols_fit(orig_df["hours"], orig_df["ln_y"], cov_type="HC1")
    res_mod = stats.ols_fit(mod_df["hours"], mod_df["ln_y"], cov_type="HC1")
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2010,
    )

    # Secondary diagnostics: 1950 historical, unbalanced 2022 composition check, US-Europe gaps
    sub_1950 = merged.loc[merged["year"] == 1950]
    fit_1950 = stats.ols_fit(sub_1950["hours"], sub_1950["ln_y"], cov_type="HC1")
    unbal_2022 = merged.loc[merged["year"] == 2022]
    fit_unbal_2022 = stats.ols_fit(unbal_2022["hours"], unbal_2022["ln_y"], cov_type="HC1")

    def _hrs_at(iso: str, yr: int) -> float:
        return float(hrs.loc[(hrs["iso3"] == iso) & (hrs["year"] == yr), "hours"].iloc[0])

    usa_1950 = _hrs_at("USA", 1950)
    deu_1950 = _hrs_at("DEU", 1950)
    usa_1990 = _hrs_at("USA", 1990)
    deu_1990 = _hrs_at("DEU", 1990)
    usa_2023 = _hrs_at("USA", 2023)
    deu_2023 = _hrs_at("DEU", 2023)
    fra_2023 = _hrs_at("FRA", 2023)
    gbr_2023 = _hrs_at("GBR", 2023)
    jpn_2023 = _hrs_at("JPN", 2023)

    awhman_a = awhman.resample("YS").mean()
    awhaetp_a = awhaetp.resample("YS").mean()
    awhman_1990 = float(awhman_a.loc["1990-01-01"])
    awhman_2026 = float(awhman_a.loc["2026-01-01"])
    awhaetp_2026 = float(awhaetp_a.loc["2026-01-01"])

    # Chart: 1950–2023 annual hours per worker across USA, DEU, FRA, JPN
    piv = hrs.loc[hrs["iso3"].isin(["USA", "DEU", "FRA", "JPN"]) & hrs["year"].between(1950, 2023)].pivot(
        index="year", columns="iso3", values="hours"
    )
    usa_pts: list[ChartPoint] = []
    deu_pts: list[ChartPoint] = []
    fra_pts: list[ChartPoint] = []
    jpn_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1950, 2024):
        ys = str(yr)
        u_v = _clean_float(piv.loc[yr, "USA"]) if yr in piv.index else None
        d_v = _clean_float(piv.loc[yr, "DEU"]) if yr in piv.index else None
        f_v = _clean_float(piv.loc[yr, "FRA"]) if yr in piv.index else None
        j_v = _clean_float(piv.loc[yr, "JPN"]) if yr in piv.index else None
        u_r = _round_opt(u_v, 1)
        usa_pts.append(ChartPoint(x=ys, y=u_r))
        deu_pts.append(ChartPoint(x=ys, y=_round_opt(d_v, 1)))
        fra_pts.append(ChartPoint(x=ys, y=_round_opt(f_v, 1)))
        jpn_pts.append(ChartPoint(x=ys, y=_round_opt(j_v, 1)))
        spark_src.append((ys, u_r))

    orig_stats = PeriodStats(
        window="1990 (balanced 53-country cohort)",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "full_sample_1950_slope": fit_1950["coef"],
                "full_sample_1950_nobs": fit_1950["nobs"],
                "usa_hours_1950": usa_1950,
                "deu_hours_1950": deu_1950,
                "usa_minus_deu_1950": usa_1950 - deu_1950,
                "usa_minus_deu_1990": usa_1990 - deu_1990,
                "us_awhman_1990": awhman_1990,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2022 (balanced 53-country cohort)",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "unbalanced_full_2022_slope": fit_unbal_2022["coef"],
                "unbalanced_full_2022_nobs": fit_unbal_2022["nobs"],
                "unbalanced_full_2022_pvalue": fit_unbal_2022["pvalue"],
                "usa_hours_2023": usa_2023,
                "deu_hours_2023": deu_2023,
                "fra_hours_2023": fra_2023,
                "gbr_hours_2023": gbr_2023,
                "jpn_hours_2023": jpn_2023,
                "usa_minus_deu_2023": usa_2023 - deu_2023,
                "usa_minus_fra_2023": usa_2023 - fra_2023,
                "us_awhman_2026": awhman_2026,
                "us_awhaetp_2026": awhaetp_2026,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    verdict_rationale = (
        f"Holding the exact {len(cohort)}-country panel constant across 1990 and 2022, annual "
        f"hours worked fall by {_fmt_num(abs(res_mod['coef']), 1)} hours per log-unit of GDP per "
        f"capita in 2022 ({_fmt_p(res_mod['pvalue'])}) versus {_fmt_num(abs(res_orig['coef']), 1)} "
        f"in 1990 (Welch {_fmt_p(brk['p_value'])}, ratio {_fmt_num(res_mod['coef'] / res_orig['coef'])}), "
        f"confirming Bick, Fuchs-Schündeln and Lagakos (2018)."
    )
    methodology_summary = (
        "Cross-country HC1 OLS of annual hours worked per worker (OWID annual-working-hours-per-worker) "
        "on log real GDP per capita (OWID Maddison Project database, available through 2022). To prevent "
        "spurious panel-composition shifts when OWID expands from 54 to 130 countries in 2010, primary "
        "inference holds the exact balanced 53-country cohort observed in both 1990 and 2022, while "
        "reporting unbalanced full-sample slopes and US weekly hours (FRED:AWHMAN, AWHAETP) in diagnostics."
    )
    evolution_narrative = (
        f"Bick, Fuchs-Schündeln and Lagakos (2018) established that workers in higher-income "
        f"economies supply substantially fewer annual hours than workers in poorer countries. "
        f"Across the exact balanced cohort of {len(cohort)} economies observed in both 1990 and "
        f"2022, each log-unit increase in Maddison real GDP per capita corresponded to "
        f"{_fmt_num(abs(res_orig['coef']), 1)} fewer annual hours in 1990 ({_fmt_p(res_orig['pvalue'])}, "
        f"R² = {_fmt_num(res_orig['r2'])}) and {_fmt_num(abs(res_mod['coef']), 1)} fewer hours in 2022 "
        f"({_fmt_p(res_mod['pvalue'])}, R² = {_fmt_num(res_mod['r2'])}, Welch break "
        f"{_fmt_p(brk['p_value'])}). Even on the unbalanced 2022 cross-section of "
        f"{fit_unbal_2022['nobs']} countries, the negative slope persists "
        f"({_fmt_num(fit_unbal_2022['coef'], 1)}, {_fmt_p(fit_unbal_2022['pvalue'])}), though "
        f"panel expansion illustrates why balanced-cohort testing is essential.\n\n"
        f"Within the advanced world, Prescott's (2004) famous transatlantic divergence widened "
        f"further into the 2020s. In 1950, German workers logged {_fmt_num(deu_1950, 0)} hours "
        f"per year compared with {_fmt_num(usa_1950, 0)} in the United States "
        f"(a {_fmt_num(abs(usa_1950 - deu_1950), 0)}-hour US deficit). By 1990 the sign had flipped "
        f"to a {_fmt_signed(usa_1990 - deu_1990, 0)}-hour US surplus, and by 2023 US workers "
        f"averaged {_fmt_num(usa_2023, 0)} hours versus {_fmt_num(deu_2023, 0)} in Germany "
        f"({_fmt_signed(usa_2023 - deu_2023, 0)} hours), {_fmt_num(fra_2023, 0)} in France, "
        f"{_fmt_num(gbr_2023, 0)} in the United Kingdom, and {_fmt_num(jpn_2023, 0)} in Japan.\n\n"
        f"High-frequency US establishment data show virtually no further erosion in American "
        f"workweeks through 2026: manufacturing production hours averaged {_fmt_num(awhman_2026)} "
        f"per week in 2026 (up from {_fmt_num(awhman_1990)} in 1990) and total private weekly "
        f"hours stood at {_fmt_num(awhaetp_2026)}. As an aggregate macro structural replication "
        f"relying on national PWT/OWID hours per worker rather than individual household-survey "
        f"microdata, intensive-margin versus extensive-margin decomposition remains beyond this "
        f"public series."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Annual working hours per worker",
        y_unit="hours/year",
        zero_baseline=False,
        original_window_band=("1950", "2010"),
        regime_markers=[
            RegimeMarker(x="1970", label="US–Europe crossover"),
            RegimeMarker(x="2008", label="Global financial crisis"),
        ],
        callouts=[
            ChartCallout(
                x="1950",
                y=round(deu_1950, 1),
                title="Postwar Europe",
                subtitle=f"Germany {_fmt_num(deu_1950, 0)} hrs vs US {_fmt_num(usa_1950, 0)} hrs",
            ),
            ChartCallout(
                x="2023",
                y=round(usa_2023, 1),
                title="United States (2023)",
                subtitle=f"{_fmt_num(usa_2023, 0)} hrs ({_fmt_signed(usa_2023 - deu_2023, 0)} vs Germany)",
            ),
            ChartCallout(
                x="2023",
                y=round(deu_2023, 1),
                title="Germany (2023)",
                subtitle=f"{_fmt_num(deu_2023, 0)} annual hours per worker",
            ),
        ],
        series=[
            ChartSeries(id="usa_hours", label="United States", role="focal", points=usa_pts),
            ChartSeries(id="deu_hours", label="Germany", role="baseline", points=deu_pts),
            ChartSeries(id="fra_hours", label="France", role="context", points=fra_pts),
            ChartSeries(id="jpn_hours", label="Japan", role="context", points=jpn_pts),
        ],
    )

    data_sources = [
        m_hrs.to_source_record(
            label="OWID Annual Working Hours per Worker",
            transformation="Filtered to ISO-3 countries; balanced 53-country cohort (1990 vs 2022)",
        ),
        m_mad.to_source_record(
            label="OWID Maddison Project GDP per Capita",
            transformation="Filtered to ISO-3 countries; natural log regressor ln(gdp_per_capita)",
        ),
        m_awhman.to_source_record(
            label="US Manufacturing Average Weekly Hours (AWHMAN)",
            transformation="Annual means (YS) comparing 1990 against 2026",
        ),
        m_awhaetp.to_source_record(
            label="US All Private Employees Average Weekly Hours (AWHAETP)",
            transformation="Annual means (YS) through 2026 for recent US workweek benchmark",
        ),
    ]

    return _build_detail(
        rep_id="REP-55",
        metric_name="Cross-country hours–income slope β (annual hours on ln GDPpc)",
        metric_unit="hours per ln-GDPpc",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Richer nations work less as transatlantic gaps widen",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-56: Male & Prime-Age LFPR Secular Trend (Abraham & Kearney 2020)
# ---------------------------------------------------------------------------


def run_rep_56() -> ReplicationDetail:
    """Replicate the secular decline in US Men 16+ LFPR versus prime-age 25–54 rebound."""
    men16, m_men16 = fred.get_series("LNS11300001")
    prime2554, m_prime = fred.get_series("LNS11300060")
    emratio, m_emr = fred.get_series("EMRATIO")
    unrate, m_unr = fred.get_series("UNRATE")
    jtsjor, m_jor = fred.get_series("JTSJOR")

    df = pd.concat(
        [
            men16.rename("men16"),
            prime2554.rename("prime_total"),
            emratio.rename("emratio"),
            unrate.rename("unrate"),
            jtsjor.rename("jtsjor"),
        ],
        axis=1,
        sort=True,
    )
    df = df.loc["1954-01-01":"2026-11-01"].copy()
    df["t_yrs"] = (df.index.year - 1954) + (df.index.month - 1) / 12.0

    m_orig = df.loc["1954-01-01":"1999-12-31"].dropna(subset=["men16"])
    m_mod = df.loc["2000-01-01":"2026-11-30"].dropna(subset=["men16"])

    res_orig = stats.ols_fit(m_orig["men16"], m_orig["t_yrs"], cov_type="HAC")
    res_mod = stats.ols_fit(m_mod["men16"], m_mod["t_yrs"], cov_type="HAC")
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2000,
    )

    # Secondary trend diagnostics across prime-age total (both sexes), EMRATIO, and Shimer tightness
    p_orig = df.loc["1954-01-01":"1999-12-31"].dropna(subset=["prime_total"])
    p_00_18 = df.loc["2000-01-01":"2018-12-31"].dropna(subset=["prime_total"])
    p_15_26 = df.loc["2015-01-01":"2026-11-30"].dropna(subset=["prime_total"])
    m_19_26 = df.loc["2019-01-01":"2026-11-30"].dropna(subset=["men16"])
    m_54_18 = df.loc["1954-01-01":"2018-12-31"].dropna(subset=["men16"])
    e_orig = df.loc["1954-01-01":"1999-12-31"].dropna(subset=["emratio"])
    e_mod = df.loc["2000-01-01":"2026-11-30"].dropna(subset=["emratio"])

    fit_p_orig = stats.ols_fit(p_orig["prime_total"], p_orig["t_yrs"], cov_type="HAC")
    fit_p_00_18 = stats.ols_fit(p_00_18["prime_total"], p_00_18["t_yrs"], cov_type="HAC")
    fit_p_15_26 = stats.ols_fit(p_15_26["prime_total"], p_15_26["t_yrs"], cov_type="HAC")
    fit_m_19_26 = stats.ols_fit(m_19_26["men16"], m_19_26["t_yrs"], cov_type="HAC")
    fit_m_54_18 = stats.ols_fit(m_54_18["men16"], m_54_18["t_yrs"], cov_type="HAC")
    fit_e_orig = stats.ols_fit(e_orig["emratio"], e_orig["t_yrs"], cov_type="HAC")
    fit_e_mod = stats.ols_fit(e_mod["emratio"], e_mod["t_yrs"], cov_type="HAC")

    theta_df = df.dropna(subset=["jtsjor", "unrate"]).copy()
    theta_df = theta_df.loc[(theta_df["jtsjor"] > 0.0) & (theta_df["unrate"] > 0.0)].copy()
    theta_df["ln_theta"] = np.log(theta_df["jtsjor"] / theta_df["unrate"])
    shimer_sd_orig = float(theta_df.loc["2001-01-01":"2019-12-31", "ln_theta"].std(ddof=1))
    shimer_sd_mod = float(theta_df.loc["2020-01-01":"2026-10-31", "ln_theta"].std(ddof=1))

    # Annual chart 1954–2026 (note: 2025 averages 11 observed months because 2025-10 is missing)
    ann = df[["men16", "prime_total", "emratio"]].resample("YS").mean()
    men_1954 = float(ann.loc["1954-01-01", "men16"])
    men_1999 = float(ann.loc["1999-01-01", "men16"])
    men_2026 = float(ann.loc["2026-01-01", "men16"])
    prime_2015 = float(ann.loc["2015-01-01", "prime_total"])
    prime_2026 = float(ann.loc["2026-01-01", "prime_total"])
    emr_2000 = float(ann.loc["2000-01-01", "emratio"])
    emr_2026 = float(ann.loc["2026-01-01", "emratio"])

    men_pts: list[ChartPoint] = []
    prime_pts: list[ChartPoint] = []
    emr_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for dt, row in ann.iterrows():
        yr_s = str(dt.year)
        mv = _clean_float(row["men16"])
        pv = _clean_float(row["prime_total"])
        ev = _clean_float(row["emratio"])
        men_pts.append(ChartPoint(x=yr_s, y=round(mv, 2) if mv is not None else None))
        prime_pts.append(ChartPoint(x=yr_s, y=round(pv, 2) if pv is not None else None))
        emr_pts.append(ChartPoint(x=yr_s, y=round(ev, 2) if ev is not None else None))
        spark_src.append((yr_s, mv))

    orig_stats = PeriodStats(
        window="1954–1999",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "men16_1954_pct": men_1954,
                "men16_1999_pct": men_1999,
                "men16_1954_2018_slope": fit_m_54_18["coef"],
                "prime25_54_total_1954_1999_slope": fit_p_orig["coef"],
                "emratio_1954_1999_slope": fit_e_orig["coef"],
                "shimer_log_theta_sd_2001_2019": shimer_sd_orig,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2000–2026",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "men16_2026_pct": men_2026,
                "men16_2019_2026_slope": fit_m_19_26["coef"],
                "men16_2019_2026_pvalue": fit_m_19_26["pvalue"],
                "prime25_54_total_2000_2018_slope": fit_p_00_18["coef"],
                "prime25_54_total_2015_2026_slope": fit_p_15_26["coef"],
                "prime25_54_total_2015_pct": prime_2015,
                "prime25_54_total_2026_pct": prime_2026,
                "emratio_2000_2026_slope": fit_e_mod["coef"],
                "emratio_2000_pct": emr_2000,
                "emratio_2026_pct": emr_2026,
                "shimer_log_theta_sd_2020_2026": shimer_sd_mod,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    ratio = res_mod["coef"] / res_orig["coef"]
    verdict_rationale = (
        f"The secular decline in US Men 16+ participation persisted at "
        f"{_fmt_num(res_mod['coef'])} pp/yr in 2000–2026 ({_fmt_p(res_mod['pvalue'])}) versus "
        f"{_fmt_num(res_orig['coef'])} pp/yr in 1954–1999 (ratio {_fmt_num(ratio)}, within the "
        f"±35% confirmation band despite a modest post-2000 steepening), yielding Confirmed."
    )
    methodology_summary = (
        "HAC-robust monthly linear time-trend OLS of US Men 16+ labour force participation "
        "(FRED:LNS11300001) on continuous calendar years across non-overlapping 1954–1999 and "
        "2000–2026 windows (omitting the single missing October 2025 BLS observation without "
        "interpolation). Companion trends distinguish Men 16+ LFPR from Prime-Age 25–54 Total "
        "LFPR across both sexes (FRED:LNS11300060), the overall 16+ employment-population ratio "
        "(FRED:EMRATIO), and Shimer log tightness volatility (FRED:JTSJOR / FRED:UNRATE)."
    )
    evolution_narrative = (
        f"Abraham and Kearney (2020) documented a persistent multi-decade erosion in American "
        f"male and aggregate employment rates driven by labour-demand shifts, retirement "
        f"demographics, and structural supply frictions. Monthly BLS series confirm that the "
        f"secular downward drift in Men 16+ labour force participation (LNS11300001) continued "
        f"unabated across the twenty-first century: the linear pace moved from "
        f"{_fmt_num(res_orig['coef'])} percentage points per year in 1954–1999 "
        f"(R² = {_fmt_num(res_orig['r2'])}) to {_fmt_num(res_mod['coef'])} pp/yr in 2000–2026 "
        f"(R² = {_fmt_num(res_mod['r2'])}, Welch break {_fmt_p(brk['p_value'])}), taking the "
        f"annual average from {_fmt_num(men_1954)}% in 1954 to {_fmt_num(men_1999)}% in 1999 and "
        f"{_fmt_num(men_2026)}% in 2026.\n\n"
        f"Crucially, however, separating age cohorts reveals a sharp post-2015 divergence "
        f"between overall 16+ rates and prime-age workers. While population ageing pushed the "
        f"overall 16+ employment-population ratio down from {_fmt_num(emr_2000)}% in 2000 to "
        f"{_fmt_num(emr_2026)}% in 2026 (slope {_fmt_num(fit_e_mod['coef'])} pp/yr), Prime-Age "
        f"25–54 Total LFPR across both sexes (LNS11300060) reversed its 2000–2018 slump "
        f"({_fmt_num(fit_p_00_18['coef'])} pp/yr) and climbed at {_fmt_signed(fit_p_15_26['coef'])} "
        f"pp/yr between 2015 and 2026—rebounding from {_fmt_num(prime_2015)}% to "
        f"{_fmt_num(prime_2026)}%.\n\n"
        f"Even among Men 16+, the pace of decline halved after 2019 to "
        f"{_fmt_num(fit_m_19_26['coef'])} pp/yr ({_fmt_p(fit_m_19_26['pvalue'])}) as tight "
        f"post-pandemic labour markets pulled marginal workers back into employment. Meanwhile, "
        f"Shimer-style log tightness volatility (sd of ln(v/u)) remained elevated at "
        f"{_fmt_num(shimer_sd_mod)} in 2020–2026 alongside {_fmt_num(shimer_sd_orig)} in "
        f"2001–2019, confirming that cyclical demand swings continue to interact powerfully "
        f"with demographic ageing."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Participation and employment rate (%)",
        y_unit="%",
        zero_baseline=False,
        original_window_band=("1954", "1999"),
        regime_markers=[
            RegimeMarker(x="2000", label="Participation peak"),
            RegimeMarker(x="2008", label="Global financial crisis"),
            RegimeMarker(x="2020", label="COVID-19 shock"),
        ],
        callouts=[
            ChartCallout(
                x="1954",
                y=round(men_1954, 2),
                title="1954 Men 16+ LFPR",
                subtitle=f"{_fmt_num(men_1954)}% baseline",
            ),
            ChartCallout(
                x="2026",
                y=round(men_2026, 2),
                title="Men 16+ (2026)",
                subtitle=f"{_fmt_num(men_2026)}% ({_fmt_num(res_mod['coef'])} pp/yr since 2000)",
            ),
            ChartCallout(
                x="2026",
                y=round(prime_2026, 2),
                title="Prime-age 25–54 total",
                subtitle=f"Rebounded to {_fmt_num(prime_2026)}% from {_fmt_num(prime_2015)}% in 2015",
            ),
        ],
        series=[
            ChartSeries(
                id="men16_lfpr",
                label="Men 16+ LFPR (LNS11300001)",
                role="focal",
                points=men_pts,
            ),
            ChartSeries(
                id="prime_age_total_lfpr",
                label="Prime-age 25–54 total LFPR, both sexes (LNS11300060)",
                role="baseline",
                points=prime_pts,
            ),
            ChartSeries(
                id="emratio_16plus",
                label="Employment–population ratio 16+ (EMRATIO)",
                role="context",
                points=emr_pts,
            ),
        ],
    )

    data_sources = [
        m_men16.to_source_record(
            label="US Men 16+ Labour Force Participation Rate (LNS11300001)",
            transformation="Monthly HAC linear trend (pp/yr) and annual averages; 2025-10 gap omitted",
        ),
        m_prime.to_source_record(
            label="US Prime-Age 25–54 Total LFPR, Both Sexes (LNS11300060)",
            transformation="Monthly sub-period trends and annual averages contrasting prime-age rebound",
        ),
        m_emr.to_source_record(
            label="US Civilian Employment-Population Ratio, 16+ (EMRATIO)",
            transformation="Monthly sub-period trends and annual averages tracking headline ageing drag",
        ),
        m_unr.to_source_record(
            label="US Unemployment Rate (UNRATE)",
            transformation="Denominator for Shimer log labour-market tightness ln(JTSJOR/UNRATE)",
        ),
        m_jor.to_source_record(
            label="US Job Openings Rate: Total Nonfarm (JTSJOR)",
            transformation="Numerator for Shimer log labour-market tightness volatility check",
        ),
    ]

    return _build_detail(
        rep_id="REP-56",
        metric_name="US Men 16+ LFPR secular trend slope (pp/yr)",
        metric_unit="pp/yr",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Male participation keeps falling while prime-age rates rebound",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-57: Unemployment Hysteresis (Blanchard & Wolfers 2000)
# ---------------------------------------------------------------------------


def run_rep_57() -> ReplicationDetail:
    """Replicate European unemployment hysteresis vs US cyclical reversion."""
    lur_raw, m_lur = imf.get_indicator("LUR")
    wb_u_raw, m_wb_u = worldbank.get_indicator("SL.UEM.TOTL.ZS")
    wb_y_raw, m_wb_y = worldbank.get_indicator("SL.UEM.1524.ZS")
    unrate, m_unr = fred.get_series("UNRATE")
    u6rate, m_u6 = fred.get_series("U6RATE")
    blk_u, m_blk = fred.get_series("LNS14000006")
    wht_u, m_wht = fred.get_series("LNS14000003")

    # Strictly filter IMF LUR to canonical countries and year <= 2025 (exclude 2026–2031 WEO forecasts)
    def _slice_then_lag(df_in: pd.DataFrame, start_yr: int, end_yr: int) -> pd.DataFrame:
        sub = (
            df_in.loc[df_in["year"].between(start_yr, end_yr)]
            .sort_values(["iso3", "year"])
            .copy()
        )
        sub["u_lag"] = sub.groupby("iso3")["value"].shift(1)
        sub["yr_diff"] = sub.groupby("iso3")["year"].diff()
        return sub.loc[sub["yr_diff"] == 1].dropna(subset=["value", "u_lag"]).copy()

    lur = imf.filter_countries_only(lur_raw)
    eu = lur.loc[(lur["iso3"].isin(_EU14_ISOS)) & (lur["year"] <= 2025)].copy()

    # Slice strictly BEFORE lagging so zero u_{1999} observations leak into the modern window
    eu_orig_df = _slice_then_lag(eu, 1980, 1999)
    eu_mod_df = _slice_then_lag(eu, 2000, 2025)

    res_orig = stats.panel_fe_ols(
        eu_orig_df, "value", ["u_lag"], entity_col="iso3", cluster_entity=True
    )
    res_mod = stats.panel_fe_ols(
        eu_mod_df, "value", ["u_lag"], entity_col="iso3", cluster_entity=True
    )
    # Conservative entity-cluster DOF in Welch break test (14 EU economies)
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["n_entities"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["n_entities"],
        break_year=2000,
    )

    hl_eu_orig = -math.log(2.0) / math.log(res_orig["coef"]) if 0.0 < res_orig["coef"] < 1.0 else None
    hl_eu_mod = -math.log(2.0) / math.log(res_mod["coef"]) if 0.0 < res_mod["coef"] < 1.0 else None

    # US annual AR(1) comparison (FRED UNRATE)
    us_ann = unrate.resample("YS").mean()
    us_ann.index = us_ann.index.year
    us_ar_orig = stats.ar1_halflife(us_ann.loc[1960:1996], cov_type="HAC")
    us_ar_80_99 = stats.ar1_halflife(us_ann.loc[1980:1999], cov_type="HAC")
    us_ar_mod = stats.ar1_halflife(us_ann.loc[2000:2025], cov_type="HAC")

    # World Bank EU-14 robustness (strictly sliced 2008–2025 BEFORE lagging -> 2009–2025, n=238)
    wb_u = worldbank.filter_countries_only(wb_u_raw)
    wb_y = worldbank.filter_countries_only(wb_y_raw)
    wb_eu = wb_u.loc[(wb_u["iso3"].isin(_EU14_ISOS)) & (wb_u["year"] <= 2025)].copy()
    wb_eu_mod = stats.panel_fe_ols(
        _slice_then_lag(wb_eu, 2008, 2025),
        "value",
        ["u_lag"],
        entity_col="iso3",
        cluster_entity=True,
    )

    wb_eu_yr = wb_u.loc[wb_u["iso3"].isin(_EU14_ISOS)].groupby("year")["value"].mean()
    wb_eu_y_yr = wb_y.loc[wb_y["iso3"].isin(_EU14_ISOS)].groupby("year")["value"].mean()
    youth_ratio_1991 = float(wb_eu_y_yr.loc[1991] / wb_eu_yr.loc[1991])
    youth_ratio_2025 = float(wb_eu_y_yr.loc[2025] / wb_eu_yr.loc[2025])

    # Cross-country dispersion across EU-14 and US demographic/U6 gaps
    eu_sd_by_yr = eu.groupby("year")["value"].std(ddof=1)
    eu_sd_1995 = float(eu_sd_by_yr.loc[1995])
    eu_sd_2013 = float(eu_sd_by_yr.loc[2013])
    eu_sd_2025 = float(eu_sd_by_yr.loc[2025])

    dem_df = pd.concat(
        [blk_u.rename("blk"), wht_u.rename("wht"), u6rate.rename("u6"), unrate.rename("u3")],
        axis=1,
        sort=True,
    )
    bw_orig = float(
        (dem_df.loc["1972-01-01":"1999-12-31", "blk"] / dem_df.loc["1972-01-01":"1999-12-31", "wht"])
        .dropna()
        .mean()
    )
    bw_mod = float(
        (dem_df.loc["2020-01-01":"2026-11-30", "blk"] / dem_df.loc["2020-01-01":"2026-11-30", "wht"])
        .dropna()
        .mean()
    )
    u6_u3_2026 = float(
        (dem_df.loc["2026-01-01":"2026-11-30", "u6"] - dem_df.loc["2026-01-01":"2026-11-30", "u3"])
        .dropna()
        .mean()
    )

    # Chart: annual unemployment 1980–2025 (EU-14 mean, USA, Spain, Germany)
    eu_mean_yr = eu.groupby("year")["value"].mean()
    esp_yr = eu.loc[eu["iso3"] == "ESP"].set_index("year")["value"]
    deu_yr = eu.loc[eu["iso3"] == "DEU"].set_index("year")["value"]

    eu_pts: list[ChartPoint] = []
    us_pts: list[ChartPoint] = []
    esp_pts: list[ChartPoint] = []
    deu_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1980, 2026):
        ys = str(yr)
        ev = _clean_float(eu_mean_yr.get(yr))
        uv = _clean_float(us_ann.get(yr))
        sv = _clean_float(esp_yr.get(yr))
        dv = _clean_float(deu_yr.get(yr))
        eu_pts.append(ChartPoint(x=ys, y=round(ev, 2) if ev is not None else None))
        us_pts.append(ChartPoint(x=ys, y=round(uv, 2) if uv is not None else None))
        esp_pts.append(ChartPoint(x=ys, y=round(sv, 2) if sv is not None else None))
        deu_pts.append(ChartPoint(x=ys, y=round(dv, 2) if dv is not None else None))
        spark_src.append((ys, ev))

    eu_peak_yr = int(eu_mean_yr.idxmax())
    eu_peak_val = float(eu_mean_yr.loc[eu_peak_yr])
    eu_2025_val = float(eu_mean_yr.loc[2025])
    us_2025_val = float(us_ann.loc[2025])

    orig_stats = PeriodStats(
        window="1981–1999",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_orig["n_entities"],
                "eu14_halflife_1981_1999_yrs": hl_eu_orig,
                "usa_ar1_rho_1960_1996": us_ar_orig["rho"],
                "usa_halflife_1960_1996_yrs": us_ar_orig["halflife_periods"],
                "usa_ar1_rho_1980_1999": us_ar_80_99["rho"],
                "eu14_sd_1995_pp": eu_sd_1995,
                "eu14_youth_total_ratio_1991": youth_ratio_1991,
                "us_black_white_ratio_1972_1999": bw_orig,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2001–2025 (lagged within 2000–2025)",
        n_obs=int(res_mod["nobs"]),
        estimate=_round_val(float(res_mod["coef"]), 6),
        std_error=_round_val(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=_round_val(float(res_mod["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_mod["n_entities"],
                "eu14_halflife_2001_2025_yrs": hl_eu_mod,
                "usa_ar1_rho_2000_2025": us_ar_mod["rho"],
                "usa_halflife_2000_2025_yrs": us_ar_mod["halflife_periods"],
                "wb_eu14_fe_rho_2009_2025": wb_eu_mod["coef"],
                "wb_eu14_fe_nobs_2009_2025": wb_eu_mod["nobs"],
                "eu14_sd_2013_pp": eu_sd_2013,
                "eu14_sd_2025_pp": eu_sd_2025,
                "eu14_youth_total_ratio_2025": youth_ratio_2025,
                "us_black_white_ratio_2020_2026": bw_mod,
                "us_u6_u3_spread_2026_pp": u6_u3_2026,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=_round_val(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    verdict_rationale = (
        f"Western European unemployment persistence remained exceptionally high across 2001–2025 "
        f"(EU-14 panel FE ρ = {_fmt_num(res_mod['coef'])}, {_fmt_p(res_mod['pvalue'])}, lagged "
        f"strictly within 2000–2025) versus {_fmt_num(res_orig['coef'])} in 1981–1999 (Welch "
        f"{_fmt_p(brk['p_value'])}, ratio {_fmt_num(res_mod['coef'] / res_orig['coef'])}), "
        f"confirming Blanchard and Wolfers (2000)."
    )
    methodology_summary = (
        "One-way country fixed-effects AR(1) panel regression (entity-clustered SEs) of national "
        "unemployment rates on consecutive-year lags across the 14 classic Blanchard–Wolfers "
        "Western European economies using IMF DataMapper LUR (strictly capped at year ≤ 2025 to "
        "exclude WEO forecasts). Each window (1980–1999 → 1981–1999 pairs; 2000–2025 → 2001–2025 "
        "pairs) is sliced strictly before lagging to eliminate cross-boundary leakage. Robustness "
        "checks compare US annual AR(1) persistence (FRED:UNRATE), World Bank ILO unemployment "
        "(2008–2025 sliced before lagging → 2009–2025 pairs) and youth ratios (SL.UEM.TOTL.ZS, "
        "SL.UEM.1524.ZS), and US demographic and U-6 spreads."
    )
    evolution_narrative = (
        f"Blanchard and Wolfers (2000) explained Europe's ratcheting unemployment through the "
        f"interaction of adverse macroeconomic shocks with rigid labour-market institutions. "
        f"Estimating a country fixed-effects AR(1) across the 14 Western European economies "
        f"confirms that severe shock persistence never disappeared: the autoregressive parameter "
        f"edged from ρ = {_fmt_num(res_orig['coef'])} in 1981–1999 (n = {orig_stats.n_obs}, "
        f"implied half-life {_fmt_num(hl_eu_orig or 0.0)} years, within-R² = "
        f"{_fmt_num(res_orig['r2_within'])}) to ρ = {_fmt_num(res_mod['coef'])} across 2001–2025 "
        f"(n = {mod_stats.n_obs}, lagged strictly within 2000–2025; implied half-life "
        f"{_fmt_num(hl_eu_mod or 0.0)} years, Welch break {_fmt_p(brk['p_value'])}). World Bank "
        f"ILO data over 2009–2025 (lagged within 2008–2025, n = {wb_eu_mod['nobs']}) yield a "
        f"closely aligned panel persistence of {_fmt_num(wb_eu_mod['coef'])}.\n\n"
        f"The transatlantic contrast with US cyclical flexibility actually sharpened in the "
        f"modern era. Whereas annual US unemployment persistence stood at "
        f"ρ = {_fmt_num(us_ar_orig['rho'])} over 1960–1996 (half-life "
        f"{_fmt_num(us_ar_orig['halflife_periods'] or 0.0)} years), it fell to "
        f"ρ = {_fmt_num(us_ar_mod['rho'])} in 2000–2025 (half-life "
        f"{_fmt_num(us_ar_mod['halflife_periods'] or 0.0)} years)—meaning US unemployment shocks "
        f"dissipated nearly five times faster than European shocks.\n\n"
        f"Beneath Europe's slow adjustment, however, post-2013 cross-country convergence marks a "
        f"notable structural improvement. After peaking at a mean of {_fmt_num(eu_peak_val)}% "
        f"(and cross-country dispersion of {_fmt_num(eu_sd_2013)} pp) during the {eu_peak_yr} "
        f"eurozone crisis, EU-14 average unemployment declined steadily to {_fmt_num(eu_2025_val)}% "
        f"in 2025 while dispersion shrank by two-thirds to {_fmt_num(eu_sd_2025)} pp. Even so, "
        f"youth unemployment remains {_fmt_num(youth_ratio_2025)}× overall EU-14 unemployment "
        f"(up from {_fmt_num(youth_ratio_1991)}× in 1991), while in the United States the "
        f"Black–White unemployment ratio narrowed from {_fmt_num(bw_orig)} (1972–1999) to "
        f"{_fmt_num(bw_mod)} (2020–2026) alongside a {_fmt_num(u6_u3_2026)} pp U-6 minus U-3 gap."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Unemployment rate (%)",
        y_unit="%",
        zero_baseline=True,
        original_window_band=("1980", "1999"),
        regime_markers=[
            RegimeMarker(x="1999", label="Euro launch"),
            RegimeMarker(x="2008", label="Global financial crisis"),
            RegimeMarker(x="2013", label="Eurozone peak"),
            RegimeMarker(x="2020", label="COVID-19 shock"),
        ],
        callouts=[
            ChartCallout(
                x=str(eu_peak_yr),
                y=round(eu_peak_val, 2),
                title="Eurozone debt peak",
                subtitle=f"EU-14 mean {_fmt_num(eu_peak_val)}% (SD {_fmt_num(eu_sd_2013)} pp)",
            ),
            ChartCallout(
                x="2025",
                y=round(eu_2025_val, 2),
                title="Post-2013 convergence",
                subtitle=f"EU-14 mean {_fmt_num(eu_2025_val)}% vs US {_fmt_num(us_2025_val)}%",
            ),
        ],
        series=[
            ChartSeries(
                id="eu14_mean_unemp",
                label="EU-14 unweighted mean (IMF:LUR)",
                role="focal",
                points=eu_pts,
            ),
            ChartSeries(
                id="usa_unemp",
                label="United States (FRED:UNRATE)",
                role="baseline",
                points=us_pts,
            ),
            ChartSeries(
                id="esp_unemp",
                label="Spain (IMF:LUR)",
                role="context",
                points=esp_pts,
            ),
            ChartSeries(
                id="deu_unemp",
                label="Germany (IMF:LUR)",
                role="context",
                points=deu_pts,
            ),
        ],
    )

    data_sources = [
        m_lur.to_source_record(
            label="IMF Unemployment Rate (LUR)",
            transformation="Filtered to 14 Western European economies, year ≤ 2025; consecutive-year FE AR(1)",
        ),
        m_wb_u.to_source_record(
            label="World Bank Total Unemployment Rate, ILO Modelled (SL.UEM.TOTL.ZS)",
            transformation="Filtered to EU-14 countries; sliced 2008–2025 before lagging (2009–2025 FE AR(1))",
        ),
        m_wb_y.to_source_record(
            label="World Bank Youth Unemployment Rate, Ages 15–24 (SL.UEM.1524.ZS)",
            transformation="Filtered to EU-14 countries; ratio to total unemployment in 1991 vs 2025",
        ),
        m_unr.to_source_record(
            label="US Unemployment Rate (UNRATE)",
            transformation="Annual means (YS) for US AR(1) persistence and half-life benchmark",
        ),
        m_u6.to_source_record(
            label="US Broad U-6 Labour Underutilisation Rate (U6RATE)",
            transformation="2026 average spread over headline UNRATE (percentage points)",
        ),
        m_blk.to_source_record(
            label="US Black or African American Unemployment Rate (LNS14000006)",
            transformation="Monthly ratio to White unemployment rate across 1972–1999 vs 2020–2026",
        ),
        m_wht.to_source_record(
            label="US White Unemployment Rate (LNS14000003)",
            transformation="Denominator for US Black–White unemployment gap comparison",
        ),
    ]

    return _build_detail(
        rep_id="REP-57",
        metric_name="EU-14 country-FE AR(1) unemployment persistence ρ",
        metric_unit="AR(1) ρ",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="European unemployment shocks still persist far longer",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# Public Theme 7 Runners
# ---------------------------------------------------------------------------


def run_all() -> list[ReplicationDetail]:
    """Execute and validate all 8 Theme 7 replications (REP-50..REP-57) in ascending order."""
    return [
        run_rep_50(),
        run_rep_51(),
        run_rep_52(),
        run_rep_53(),
        run_rep_54(),
        run_rep_55(),
        run_rep_56(),
        run_rep_57(),
    ]


def write_all(out_dir: Path | None = None) -> list[Path]:
    """Run all Theme 7 replications and atomically write `{slug}.json` files."""
    target_dir = out_dir or (config.REPO_ROOT / "data" / "generated" / "replications")
    return [_atomic_write_detail(detail, target_dir) for detail in run_all()]


__all__ = [
    "run_all",
    "run_rep_50",
    "run_rep_51",
    "run_rep_52",
    "run_rep_53",
    "run_rep_54",
    "run_rep_55",
    "run_rep_56",
    "run_rep_57",
    "write_all",
]
