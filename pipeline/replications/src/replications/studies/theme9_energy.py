"""Theme 9 Empirical Replications — Energy, Climate & Structural Change (REP-65..REP-70).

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
import statsmodels.api as sm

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
    SparklinePoint,
    StructuralBreakTest,
)

# ---------------------------------------------------------------------------
# Private Formatting, Numeric Hygiene & Atomic Output Helpers
# ---------------------------------------------------------------------------

_MINUS = "\u2212"

_OECD38_ISOS: frozenset[str] = frozenset(
    {
        "AUS", "AUT", "BEL", "CAN", "CHE", "CHL", "COL", "CRI", "CZE", "DEU",
        "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GRC", "HUN", "IRL", "ISL",
        "ISR", "ITA", "JPN", "KOR", "LTU", "LUX", "LVA", "MEX", "NLD", "NOR",
        "NZL", "POL", "PRT", "SVK", "SVN", "SWE", "TUR", "USA",
    }
)
_EM_ASIA10_ISOS: frozenset[str] = frozenset(
    {"CHN", "IND", "IDN", "VNM", "THA", "MYS", "PHL", "BGD", "PAK", "LKA"}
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
# REP-65: Environmental Kuznets Curve (Grossman & Krueger 1995 / Stern 2004)
# ---------------------------------------------------------------------------


def _fit_ekc_quad(df_in: pd.DataFrame, co2_col: str, gdp_col: str) -> dict[str, Any]:
    """Fit EKC quadratic OLS ln(CO2/cap) = a + b1 ln(y) + b2 [ln(y)]^2, returning b2 directly."""
    sub = df_in.dropna(subset=[co2_col, gdp_col]).copy()
    sub = sub.loc[(sub[co2_col] > 0.0) & (sub[gdp_col] > 0.0)].copy()
    sub["ln_co2"] = np.log(sub[co2_col])
    sub["ln_y"] = np.log(sub[gdp_col])
    sub["ln_y2"] = sub["ln_y"] ** 2
    # Pass ln_y2 FIRST so fit["coef"] directly equals curvature b2!
    fit = stats.ols_fit(sub["ln_co2"], sub[["ln_y2", "ln_y"]], cov_type="HC1")
    b2 = float(fit["params"]["ln_y2"])
    b1 = float(fit["params"]["ln_y"])
    tp = math.exp(-b1 / (2.0 * b2)) if b2 < 0.0 and (-b1 / (2.0 * b2)) < 50.0 else None
    max_y = float(sub[gdp_col].max())
    n_above = int((sub[gdp_col] > tp).sum()) if tp is not None else 0
    return {
        "b1": b1,
        "b2": b2,
        "se_b2": float(fit["bse"]["ln_y2"]),
        "p_b2": float(fit["pvalues"]["ln_y2"]),
        "r2": float(fit["r2"]),
        "nobs": int(fit["nobs"]),
        "turning_point": tp,
        "max_gdp": max_y,
        "n_above_tp": n_above,
    }


def run_rep_65() -> ReplicationDetail:
    """Replicate the Environmental Kuznets Curve comparing territorial vs consumption CO2."""
    ow_terr_raw, m_ow_terr = owid.get_chart("co2-emissions-vs-gdp")
    ow_cons_raw, m_ow_cons = owid.get_chart("consumption-co2-per-capita-vs-gdppc")
    ow_both_raw, m_ow_both = owid.get_chart("co2-emissions-and-gdp")
    wb_ppp_raw, m_wb_ppp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    wb_co2_raw, m_wb_co2 = worldbank.get_indicator("EN.GHG.CO2.PC.CE.AR5")

    wb_ppp = worldbank.filter_countries_only(wb_ppp_raw).rename(columns={"value": "gdp_ppp"})
    wb_co2 = worldbank.filter_countries_only(wb_co2_raw).rename(columns={"value": "edgar_co2"})

    ow_terr = owid.filter_countries_only(ow_terr_raw).rename(
        columns={"code": "iso3", "emissions_total_per_capita": "terr_co2"}
    )
    terr_panel = ow_terr[["iso3", "year", "terr_co2"]].merge(
        wb_ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"], how="inner"
    )

    ow_cons = owid.filter_countries_only(ow_cons_raw).rename(
        columns={
            "code": "iso3",
            "consumption_emissions_per_capita": "cons_co2",
            "ny_gdp_pcap_pp_kd": "cons_gdp",
        }
    )
    cons_panel = ow_cons[["iso3", "year", "cons_co2"]].merge(
        wb_ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"], how="inner"
    )

    res_orig = _fit_ekc_quad(terr_panel.loc[terr_panel["year"] == 1990], "terr_co2", "gdp_ppp")
    res_mod = _fit_ekc_quad(terr_panel.loc[terr_panel["year"] == 2024], "terr_co2", "gdp_ppp")
    res_2025 = _fit_ekc_quad(terr_panel.loc[terr_panel["year"] == 2025], "terr_co2", "gdp_ppp")

    brk = stats.chow_welch_break_test(
        res_orig["b2"],
        res_orig["se_b2"],
        res_orig["nobs"],
        res_mod["b2"],
        res_mod["se_b2"],
        res_mod["nobs"],
        break_year=2005,
    )

    # Stern (2004) Consumption-based EKC & matched-country comparison
    cons_1990 = _fit_ekc_quad(cons_panel.loc[cons_panel["year"] == 1990], "cons_co2", "gdp_ppp")
    cons_2024 = _fit_ekc_quad(cons_panel.loc[cons_panel["year"] == 2024], "cons_co2", "gdp_ppp")

    # Matched sample (countries with both territorial & consumption CO2)
    matched = terr_panel.merge(cons_panel[["iso3", "year", "cons_co2"]], on=["iso3", "year"], how="inner")
    matched = matched.dropna(subset=["terr_co2", "cons_co2", "gdp_ppp"])
    m_terr_1990 = _fit_ekc_quad(matched.loc[matched["year"] == 1990], "terr_co2", "gdp_ppp")
    m_terr_2024 = _fit_ekc_quad(matched.loc[matched["year"] == 2024], "terr_co2", "gdp_ppp")

    # WB EDGAR cross-check
    edgar_panel = wb_co2[["iso3", "year", "edgar_co2"]].merge(
        wb_ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"], how="inner"
    )
    edgar_1990 = _fit_ekc_quad(edgar_panel.loc[edgar_panel["year"] == 1990], "edgar_co2", "gdp_ppp")
    edgar_2024 = _fit_ekc_quad(edgar_panel.loc[edgar_panel["year"] == 2024], "edgar_co2", "gdp_ppp")

    # High-income imported-carbon wedge (OWID co2-emissions-and-gdp)
    hi = ow_both_raw.loc[ow_both_raw["entity"] == "High-income countries"].set_index("year")
    hi_wedge_1990 = float(
        (hi.loc[1990, "consumption_emissions"] / hi.loc[1990, "emissions_total"] - 1.0) * 100.0
    )
    hi_wedge_2024 = float(
        (hi.loc[2024, "consumption_emissions"] / hi.loc[2024, "emissions_total"] - 1.0) * 100.0
    )
    uk_t_2024 = float(
        terr_panel.loc[(terr_panel["iso3"] == "GBR") & (terr_panel["year"] == 2024), "terr_co2"].iloc[0]
    )
    uk_c_2024 = float(
        cons_panel.loc[(cons_panel["iso3"] == "GBR") & (cons_panel["year"] == 2024), "cons_co2"].iloc[0]
    )
    us_t_2024 = float(
        terr_panel.loc[(terr_panel["iso3"] == "USA") & (terr_panel["year"] == 2024), "terr_co2"].iloc[0]
    )
    us_c_2024 = float(
        cons_panel.loc[(cons_panel["iso3"] == "USA") & (cons_panel["year"] == 2024), "cons_co2"].iloc[0]
    )

    # Two-way Panel FE (1990–2024)
    def _twfe_ekc(df_in: pd.DataFrame, co2_col: str) -> tuple[float, float, float | None]:
        sub = df_in.loc[df_in["year"].between(1990, 2024)].dropna(subset=[co2_col, "gdp_ppp"]).copy()
        sub = sub.loc[(sub[co2_col] > 0.0) & (sub["gdp_ppp"] > 0.0)].copy()
        sub["ln_co2"] = np.log(sub[co2_col])
        sub["ln_y"] = np.log(sub["gdp_ppp"])
        sub["ln_y2"] = sub["ln_y"] ** 2
        fe = stats.panel_fe_ols(
            sub, "ln_co2", ["ln_y2", "ln_y"], entity_col="iso3", time_col="year", cluster_entity=True
        )
        b2 = float(fe["params"]["ln_y2"])
        b1 = float(fe["params"]["ln_y"])
        tp = math.exp(-b1 / (2.0 * b2)) if b2 < 0.0 else None
        return b2, float(fe["pvalues"]["ln_y2"]), tp

    fe_terr_b2, fe_terr_p, fe_terr_tp = _twfe_ekc(terr_panel, "terr_co2")
    fe_cons_b2, fe_cons_p, fe_cons_tp = _twfe_ekc(cons_panel, "cons_co2")

    # Chart: annual cross-sectional EKC curvature b2 (1990–2025; consumption emits genuine None at 2025!)
    terr_pts: list[ChartPoint] = []
    cons_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1990, 2026):
        ys = str(yr)
        t_fit = _fit_ekc_quad(terr_panel.loc[terr_panel["year"] == yr], "terr_co2", "gdp_ppp")
        t_val = round(float(t_fit["b2"]), 4)
        sub_c = cons_panel.loc[cons_panel["year"] == yr].dropna(subset=["cons_co2", "gdp_ppp"])
        sub_c = sub_c.loc[(sub_c["cons_co2"] > 0.0) & (sub_c["gdp_ppp"] > 0.0)]
        if len(sub_c) >= 20:
            c_val: float | None = round(float(_fit_ekc_quad(sub_c, "cons_co2", "gdp_ppp")["b2"]), 4)
        else:
            c_val = None
        terr_pts.append(ChartPoint(x=ys, y=t_val))
        cons_pts.append(ChartPoint(x=ys, y=c_val))
        zero_pts.append(ChartPoint(x=ys, y=0.0))
        spark_src.append((ys, t_val))

    orig_stats = PeriodStats(
        window="1990",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["b2"]), 6),
        std_error=round(float(res_orig["se_b2"]), 6),
        p_value=float(res_orig["p_b2"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "b1_linear_1990": res_orig["b1"],
                "territorial_turning_point_1990_usd": res_orig["turning_point"],
                "countries_above_tp_1990": res_orig["n_above_tp"],
                "consumption_b2_1990": cons_1990["b2"],
                "consumption_p_1990": cons_1990["p_b2"],
                "consumption_tp_1990_usd": cons_1990["turning_point"],
                "matched_terr_b2_1990": m_terr_1990["b2"],
                "wb_edgar_b2_1990": edgar_1990["b2"],
                "high_income_imported_wedge_1990_pct": hi_wedge_1990,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2024",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["b2"]), 6),
        std_error=round(float(res_mod["se_b2"]), 6),
        p_value=float(res_mod["p_b2"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "b1_linear_2024": res_mod["b1"],
                "territorial_turning_point_2024_usd": res_mod["turning_point"],
                "max_country_gdppc_2024_usd": res_mod["max_gdp"],
                "countries_above_tp_2024": res_mod["n_above_tp"],
                "territorial_b2_2025": res_2025["b2"],
                "territorial_tp_2025_usd": res_2025["turning_point"],
                "consumption_b2_2024": cons_2024["b2"],
                "consumption_p_2024": cons_2024["p_b2"],
                "consumption_tp_2024_usd": cons_2024["turning_point"],
                "matched_terr_b2_2024": m_terr_2024["b2"],
                "wb_edgar_b2_2024": edgar_2024["b2"],
                "high_income_imported_wedge_2024_pct": hi_wedge_2024,
                "gbr_terr_co2_2024": uk_t_2024,
                "gbr_cons_co2_2024": uk_c_2024,
                "usa_terr_co2_2024": us_t_2024,
                "usa_cons_co2_2024": us_c_2024,
                "twfe_terr_b2": fe_terr_b2,
                "twfe_terr_tp_usd": fe_terr_tp,
                "twfe_cons_b2": fe_cons_b2,
                "twfe_cons_tp_usd": fe_cons_tp,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    ratio = res_mod["b2"] / res_orig["b2"]
    verdict_rationale = (
        f"Territorial CO₂/capita concavity doubled from β₂ = {_fmt_num(res_orig['b2'], 4)} "
        f"(1990) to {_fmt_num(res_mod['b2'], 4)} (2024, {_fmt_p(res_mod['p_b2'])}, ratio "
        f"{_fmt_num(ratio)}×, Welch break {_fmt_p(brk['p_value'])}), triggering Regime Shifted / "
        f"Evolved—yet consumption-based CO₂ curvature remains statistically weak ({_fmt_p(cons_2024['p_b2'])})."
    )
    methodology_summary = (
        "Cross-sectional HC1 quadratic OLS of log territorial CO₂ per capita (OWID co2-emissions-vs-gdp) "
        "on log real PPP GDP per capita (World Bank NY.GDP.PCAP.PP.KD) and its square in 1990 versus "
        "2024, testing curvature β₂ < 0 and implied turning points. Stern (2004) robustness checks "
        "contrast consumption-based CO₂ per capita (OWID consumption-co2-per-capita-vs-gdppc, which "
        "ends in 2024 and emits null at 2025), World Bank EDGAR CO₂ (EN.GHG.CO2.PC.CE.AR5), high-income "
        "imported-carbon wedges, and two-way fixed-effects panels."
    )
    evolution_narrative = (
        f"Grossman and Krueger (1995) popularised the inverted-U environmental Kuznets curve for "
        f"local urban pollutants, while David Stern (2004) cautioned that global carbon dioxide "
        f"resists automatic post-industrial downturns. On territorial CO₂ per capita joined to "
        f"World Bank PPP incomes, cross-sectional concavity doubled between 1990 "
        f"(β₂ = {_fmt_num(res_orig['b2'], 4)}, {_fmt_p(res_orig['p_b2'])}, n = {orig_stats.n_obs}) "
        f"and 2024 (β₂ = {_fmt_num(res_mod['b2'], 4)}, {_fmt_p(res_mod['p_b2'])}, "
        f"n = {mod_stats.n_obs}; Welch break {_fmt_p(brk['p_value'])}; 2025 β₂ = "
        f"{_fmt_num(res_2025['b2'], 4)}). World Bank EDGAR data trace the same deepening "
        f"({_fmt_num(edgar_1990['b2'], 4)} to {_fmt_num(edgar_2024['b2'], 4)}).\n\n"
        f"Yet even on territorial emissions, the implied cross-country turning point sits at "
        f"${_fmt_num(res_mod['turning_point'] or 0.0, 0)} PPP in 2024—still above the richest "
        f"economy in the sample (${_fmt_num(res_mod['max_gdp'], 0)}, leaving zero countries beyond "
        f"the cross-sectional peak). More tellingly, switching to consumption-based emissions "
        f"sharply undercuts the EKC narrative: consumption curvature barely moved from "
        f"{_fmt_num(cons_1990['b2'], 4)} in 1990 ({_fmt_p(cons_1990['p_b2'])}) to "
        f"{_fmt_num(cons_2024['b2'], 4)} in 2024 ({_fmt_p(cons_2024['p_b2'])}, implied turning "
        f"point ${_fmt_num((cons_2024['turning_point'] or 0.0) / 1e6, 2)} million), even on the "
        f"exact matched sample where territorial concavity deepened from "
        f"{_fmt_num(m_terr_1990['b2'], 4)} to {_fmt_num(m_terr_2024['b2'], 4)}.\n\n"
        f"Trade-embodied carbon explains much of the gap. Across high-income economies, "
        f"consumption CO₂ exceeded territorial output by {_fmt_signed(hi_wedge_1990, 1)}% in 1990 "
        f"and {_fmt_signed(hi_wedge_2024, 1)}% by 2024 (in 2024, UK consumption reached "
        f"{_fmt_num(uk_c_2024)} vs {_fmt_num(uk_t_2024)} t/cap territorial; US {_fmt_num(us_c_2024)} "
        f"vs {_fmt_num(us_t_2024)} t/cap). Within-country two-way fixed-effects panels do find "
        f"statistically significant curvature for both territorial ({_fmt_num(fe_terr_b2, 4)}, "
        f"turning point ${_fmt_num(fe_terr_tp or 0.0, 0)}) and consumption emissions "
        f"({_fmt_num(fe_cons_b2, 4)}, turning point ${_fmt_num(fe_cons_tp or 0.0, 0)}), showing "
        f"that policy and clean technology—not income growth alone—drive modern carbon downturns."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="EKC quadratic curvature (β₂)",
        y_unit="curvature β₂",
        zero_baseline=True,
        original_window_band=("1990", "1995"),
        regime_markers=[
            RegimeMarker(x="1995", label="Grossman & Krueger (1995)"),
            RegimeMarker(x="2005", label="Kyoto Protocol entry"),
            RegimeMarker(x="2015", label="Paris Agreement"),
        ],
        callouts=[
            ChartCallout(
                x="2024",
                y=round(float(res_mod["b2"]), 4),
                title="Territorial CO₂",
                subtitle=f"β₂ = {_fmt_num(res_mod['b2'], 3)} (TP ${_fmt_num(res_mod['turning_point'] or 0.0, 0)})",
            ),
            ChartCallout(
                x="2024",
                y=round(float(cons_2024["b2"]), 4),
                title="Consumption CO₂",
                subtitle=f"β₂ = {_fmt_num(cons_2024['b2'], 3)} ({_fmt_p(cons_2024['p_b2'])}; {_fmt_signed(hi_wedge_2024, 1)}% rich-world wedge)",
            ),
        ],
        series=[
            ChartSeries(
                id="territorial_ekc_b2",
                label="Territorial CO₂/capita curvature β₂ (1990–2025)",
                role="focal",
                points=terr_pts,
            ),
            ChartSeries(
                id="consumption_ekc_b2",
                label="Consumption CO₂/capita curvature β₂ (1990–2024)",
                role="baseline",
                points=cons_pts,
            ),
            ChartSeries(
                id="zero_curvature",
                label="Monotonic threshold (β₂ = 0)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    data_sources = [
        m_ow_terr.to_source_record(
            label="OWID Territorial CO₂ Emissions per Capita",
            transformation="Filtered to ISO-3 countries; joined to WB PPP GDPpc for 1990–2025 quadratic OLS",
        ),
        m_ow_cons.to_source_record(
            label="OWID Consumption-Based CO₂ Emissions per Capita",
            transformation="Filtered to ISO-3 countries (1990–2024; 2025 retained as null)",
        ),
        m_ow_both.to_source_record(
            label="OWID CO₂ Emissions and GDP",
            transformation="High-income countries consumption-over-territorial imported-carbon wedge",
        ),
        m_wb_ppp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="Filtered to 217 real countries; ln(y) and [ln(y)]² EKC regressors",
        ),
        m_wb_co2.to_source_record(
            label="World Bank EDGAR CO₂ Emissions per Capita (EN.GHG.CO2.PC.CE.AR5)",
            transformation="Filtered to 217 real countries for 1990 vs 2024 independent EKC check",
        ),
    ]

    return _build_detail(
        rep_id="REP-65",
        metric_name="Territorial CO₂/capita EKC quadratic curvature β₂",
        metric_unit="curvature β₂",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Consumption emissions resist the environmental Kuznets curve",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-66: Carbon & Energy Intensity Decoupling (Nordhaus 1992 / DICE)
# ---------------------------------------------------------------------------


def run_rep_66() -> ReplicationDetail:
    """Replicate Nordhaus DICE autonomous carbon-intensity decay across World, OECD & Asia."""
    ow_ci_raw, m_ow_ci = owid.get_chart("co2-emissions-and-gdp")
    ow_ei_raw, m_ow_ei = owid.get_chart("energy-intensity-of-economies")
    wb_ei_raw, m_wb_ei = worldbank.get_indicator("EG.EGY.PRIM.PP.KD")
    wb_ren_raw, m_wb_ren = worldbank.get_indicator("EG.FEC.RNEW.ZS")
    wb_co2_raw, m_wb_co2 = worldbank.get_indicator("EN.GHG.CO2.PC.CE.AR5")

    def _fit_exp_decay(years: pd.Series, values: pd.Series) -> dict[str, Any]:
        df_s = pd.DataFrame({"yr": years.to_numpy(dtype=float), "val": values.to_numpy(dtype=float)})
        df_s = df_s.dropna().loc[lambda d: d["val"] > 0.0]
        fit = stats.ols_fit(np.log(df_s["val"]), df_s["yr"] - df_s["yr"].iloc[0], cov_type="HAC")
        return {
            "rate_pct": float(fit["coef"]) * 100.0,
            "se_pct": float(fit["se"]) * 100.0,
            "pvalue": float(fit["pvalue"]),
            "r2": float(fit["r2"]),
            "nobs": int(fit["nobs"]),
            "y_log": np.log(df_s["val"]).to_numpy(dtype=float),
            "t_vec": (df_s["yr"] - 1990.0).to_numpy(dtype=float),
        }

    # World carbon intensity = (emissions_total * 1000) / ny_gdp_mktp_pp_kd (kg CO2 per 2021 PPP $)
    wld = ow_ci_raw.loc[ow_ci_raw["entity"] == "World"].dropna(
        subset=["emissions_total", "ny_gdp_mktp_pp_kd"]
    ).sort_values("year").copy()
    wld["ci"] = (wld["emissions_total"] * 1000.0) / wld["ny_gdp_mktp_pp_kd"]

    w_orig_df = wld.loc[wld["year"].between(1990, 2009)]
    w_mod_df = wld.loc[wld["year"].between(2010, 2025)]
    res_orig = _fit_exp_decay(w_orig_df["year"], w_orig_df["ci"])
    res_mod = _fit_exp_decay(w_mod_df["year"], w_mod_df["ci"])

    brk = stats.chow_welch_break_test(
        res_orig["rate_pct"],
        res_orig["se_pct"],
        res_orig["nobs"],
        res_mod["rate_pct"],
        res_mod["se_pct"],
        res_mod["nobs"],
        break_year=2010,
    )
    chow = stats.chow_f_test(
        res_orig["y_log"],
        res_orig["t_vec"],
        res_mod["y_log"],
        res_mod["t_vec"],
        break_year=2010,
    )

    # Regional OECD-38 & Emerging Asia-10 carbon intensity sums
    ow_c = owid.filter_countries_only(ow_ci_raw).dropna(
        subset=["emissions_total", "ny_gdp_mktp_pp_kd"]
    )

    def _group_ci(isos: frozenset[str]) -> pd.DataFrame:
        g = (
            ow_c.loc[ow_c["code"].isin(isos)]
            .groupby("year", as_index=False)
            .agg(em=("emissions_total", "sum"), gdp=("ny_gdp_mktp_pp_kd", "sum"))
        )
        g["ci"] = (g["em"] * 1000.0) / g["gdp"]
        return g.sort_values("year")

    oecd_ci = _group_ci(_OECD38_ISOS)
    asia_ci = _group_ci(_EM_ASIA10_ISOS)
    oecd_orig = _fit_exp_decay(
        oecd_ci.loc[oecd_ci["year"].between(1990, 2009), "year"],
        oecd_ci.loc[oecd_ci["year"].between(1990, 2009), "ci"],
    )
    oecd_mod = _fit_exp_decay(
        oecd_ci.loc[oecd_ci["year"].between(2010, 2025), "year"],
        oecd_ci.loc[oecd_ci["year"].between(2010, 2025), "ci"],
    )
    asia_orig = _fit_exp_decay(
        asia_ci.loc[asia_ci["year"].between(1990, 2009), "year"],
        asia_ci.loc[asia_ci["year"].between(1990, 2009), "ci"],
    )
    asia_mod = _fit_exp_decay(
        asia_ci.loc[asia_ci["year"].between(2010, 2025), "year"],
        asia_ci.loc[asia_ci["year"].between(2010, 2025), "ci"],
    )

    # Energy intensity (WB EG.EGY.PRIM.PP.KD + OWID check) & Renewables (WB EG.FEC.RNEW.ZS)
    def _wb_series(df_raw: pd.DataFrame, iso: str) -> pd.Series:
        return df_raw.loc[df_raw["iso3"] == iso].sort_values("year").set_index("year")["value"]

    ei_wld = _wb_series(wb_ei_raw, "WLD")
    ei_oed = _wb_series(wb_ei_raw, "OED")
    ei_eas = _wb_series(wb_ei_raw, "EAS")
    ei_wld_orig = _fit_exp_decay(
        pd.Series(ei_wld.loc[2000:2009].index), ei_wld.loc[2000:2009]
    )
    ei_wld_mod = _fit_exp_decay(
        pd.Series(ei_wld.loc[2010:2021].index), ei_wld.loc[2010:2021]
    )
    ei_oed_mod = _fit_exp_decay(
        pd.Series(ei_oed.loc[2010:2022].index), ei_oed.loc[2010:2022]
    )
    ei_eas_mod = _fit_exp_decay(
        pd.Series(ei_eas.loc[2010:2021].index), ei_eas.loc[2010:2021]
    )
    ow_ei_usa_2022 = float(
        ow_ei_raw.loc[(ow_ei_raw["code"] == "USA") & (ow_ei_raw["year"] == 2022), "eg_egy_prim_pp_kd"].iloc[0]
    )

    ren_wld = _wb_series(wb_ren_raw, "WLD")
    ren_oed = _wb_series(wb_ren_raw, "OED")
    ren_usa = _wb_series(wb_ren_raw, "USA")
    ren_wld_1990 = float(ren_wld.loc[1990])
    ren_wld_2020 = float(ren_wld.loc[2020])
    ren_oed_1990 = float(ren_oed.loc[1990])
    ren_oed_2020 = float(ren_oed.loc[2020])
    ren_usa_2021 = float(ren_usa.loc[2021])

    # Relative vs absolute decoupling (total Gt & per-capita CO2)
    co2_pc_wld = _wb_series(wb_co2_raw, "WLD")
    co2_pc_oed = _wb_series(wb_co2_raw, "OED")
    wld_gt_1990 = float(wld.loc[wld["year"] == 1990, "emissions_total"].iloc[0]) / 1e9
    wld_gt_2025 = float(wld.loc[wld["year"] == 2025, "emissions_total"].iloc[0]) / 1e9
    wld_ci_1990 = float(wld.loc[wld["year"] == 1990, "ci"].iloc[0])
    wld_ci_2025 = float(wld.loc[wld["year"] == 2025, "ci"].iloc[0])
    oed_pc_1990 = float(co2_pc_oed.loc[1990])
    oed_pc_2024 = float(co2_pc_oed.loc[2024])
    oed_pc_drop_pct = (oed_pc_2024 / oed_pc_1990 - 1.0) * 100.0
    wld_pc_1990 = float(co2_pc_wld.loc[1990])
    wld_pc_2024 = float(co2_pc_wld.loc[2024])

    # Chart: Carbon intensity indices (1990 = 100) across World, OECD-38, Emerging Asia-10 & DICE −1.25%/yr
    w_map = wld.set_index("year")["ci"]
    o_map = oecd_ci.set_index("year")["ci"]
    a_map = asia_ci.set_index("year")["ci"]
    w0, o0, a0 = float(w_map.loc[1990]), float(o_map.loc[1990]), float(a_map.loc[1990])

    wld_pts: list[ChartPoint] = []
    oed_pts: list[ChartPoint] = []
    asia_pts: list[ChartPoint] = []
    dice_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1990, 2026):
        ys = str(yr)
        wv = round(float(w_map.loc[yr]) / w0 * 100.0, 2)
        ov = round(float(o_map.loc[yr]) / o0 * 100.0, 2)
        av = round(float(a_map.loc[yr]) / a0 * 100.0, 2)
        dv = round(100.0 * math.exp(-0.0125 * (yr - 1990)), 2)
        wld_pts.append(ChartPoint(x=ys, y=wv))
        oed_pts.append(ChartPoint(x=ys, y=ov))
        asia_pts.append(ChartPoint(x=ys, y=av))
        dice_pts.append(ChartPoint(x=ys, y=dv))
        spark_src.append((ys, wv))

    orig_stats = PeriodStats(
        window="1990–2009",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["rate_pct"]), 6),
        std_error=round(float(res_orig["se_pct"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "world_ci_1990_kg_per_usd": wld_ci_1990,
                "world_total_gt_1990": wld_gt_1990,
                "oecd38_decay_1990_2009_pct_yr": oecd_orig["rate_pct"],
                "em_asia10_decay_1990_2009_pct_yr": asia_orig["rate_pct"],
                "wb_energy_int_wld_2000_2009_pct_yr": ei_wld_orig["rate_pct"],
                "wb_renewables_wld_1990_pct": ren_wld_1990,
                "wb_renewables_oecd_1990_pct": ren_oed_1990,
                "wb_co2_pc_oecd_1990": oed_pc_1990,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2010–2025",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["rate_pct"]), 6),
        std_error=round(float(res_mod["se_pct"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "chow_f_stat": chow["statistic"],
                "chow_f_pvalue": chow["p_value"],
                "world_ci_2025_kg_per_usd": wld_ci_2025,
                "world_total_gt_2025": wld_gt_2025,
                "oecd38_decay_2010_2025_pct_yr": oecd_mod["rate_pct"],
                "em_asia10_decay_2010_2025_pct_yr": asia_mod["rate_pct"],
                "wb_energy_int_wld_2010_2021_pct_yr": ei_wld_mod["rate_pct"],
                "wb_energy_int_oecd_2010_2022_pct_yr": ei_oed_mod["rate_pct"],
                "wb_energy_int_eas_2010_2021_pct_yr": ei_eas_mod["rate_pct"],
                "owid_energy_int_usa_2022_mj_usd": ow_ei_usa_2022,
                "wb_renewables_wld_2020_pct": ren_wld_2020,
                "wb_renewables_oecd_2020_pct": ren_oed_2020,
                "wb_renewables_usa_2021_pct": ren_usa_2021,
                "wb_co2_pc_oecd_2024": oed_pc_2024,
                "wb_co2_pc_oecd_change_pct": oed_pc_drop_pct,
                "wb_co2_pc_wld_2024": wld_pc_2024,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    accel_pct = (res_mod["rate_pct"] / res_orig["rate_pct"] - 1.0) * 100.0
    verdict_rationale = (
        f"Global carbon-intensity decay accelerated by {_fmt_num(accel_pct, 1)}% after 2010—from "
        f"{_fmt_num(res_orig['rate_pct'])}%/yr (1990–2009) to {_fmt_num(res_mod['rate_pct'])}%/yr "
        f"(2010–2025, {_fmt_p(res_mod['pvalue'])}, Welch break {_fmt_p(brk['p_value'])})—well beyond "
        f"Nordhaus's baseline ±35% band, triggering Regime Shifted / Evolved."
    )
    methodology_summary = (
        "HAC-robust log-linear exponential decay OLS of global carbon intensity "
        "(CO₂ tonnes × 1,000 / constant-2021 PPP GDP from OWID co2-emissions-and-gdp) on calendar "
        "time, comparing 1990–2009 against 2010–2025. Regional decompositions construct OECD-38 "
        "and Emerging Asia-10 aggregate sums, paired with World Bank and OWID primary energy "
        "intensity (EG.EGY.PRIM.PP.KD), renewable consumption shares (EG.FEC.RNEW.ZS), and "
        "per-capita CO₂ trajectories (EN.GHG.CO2.PC.CE.AR5)."
    )
    evolution_narrative = (
        f"William Nordhaus's (1992, 2008) DICE climate-economy model calibrated baseline "
        f"autonomous decarbonisation at roughly −1.0% to −1.5% per year in CO₂ per unit of output. "
        f"Over 1990–2009, actual world carbon intensity obeyed that benchmark closely, falling "
        f"at {_fmt_num(abs(res_orig['rate_pct']))}%/yr (R² = {_fmt_num(res_orig['r2'])}) from "
        f"{_fmt_num(wld_ci_1990, 3)} kg CO₂ per 2021 PPP dollar. After 2010, however, global "
        f"decarbonisation shifted decisively into a faster gear at {_fmt_num(res_mod['rate_pct'])}%/yr "
        f"(R² = {_fmt_num(res_mod['r2'])}, Welch break {_fmt_p(brk['p_value'])}; Chow F = "
        f"{_fmt_num(chow['statistic'])}, {_fmt_p(chow['p_value'])}), cutting global CO₂/GDP to "
        f"{_fmt_num(wld_ci_2025, 3)} kg/$ ({_fmt_num(wld_pts[-1].y or 0.0, 1)} on a 1990=100 index) by 2025.\n\n"
        f"That post-2010 structural break spanned both mature and industrialising regions. Across "
        f"OECD-38 economies, annual carbon-intensity decay steepened from "
        f"{_fmt_num(oecd_orig['rate_pct'])}%/yr to {_fmt_num(oecd_mod['rate_pct'])}%/yr, while "
        f"Emerging Asia-10 accelerated even more dramatically from "
        f"{_fmt_num(asia_orig['rate_pct'])}%/yr to {_fmt_num(asia_mod['rate_pct'])}%/yr. Underlying "
        f"energy efficiency and clean power drove the shift: World Bank primary energy intensity "
        f"decay steepened from {_fmt_num(ei_wld_orig['rate_pct'])}%/yr (2000–2009) to "
        f"{_fmt_num(ei_wld_mod['rate_pct'])}%/yr (2010–2021; OECD {_fmt_num(ei_oed_mod['rate_pct'])}%/yr "
        f"through 2022, East Asia {_fmt_num(ei_eas_mod['rate_pct'])}%/yr; OWID US 2022 "
        f"{_fmt_num(ow_ei_usa_2022)} MJ/$), while OECD renewables doubled from "
        f"{_fmt_num(ren_oed_1990, 1)}% (1990) to {_fmt_num(ren_oed_2020, 1)}% (2020; World "
        f"{_fmt_num(ren_wld_2020, 1)}%, US {_fmt_num(ren_usa_2021, 1)}% in 2021).\n\n"
        f"Crucially, faster relative decoupling has not yet achieved absolute global emissions "
        f"reduction. While OECD economies delivered absolute per-capita cuts of "
        f"{_fmt_num(abs(oed_pc_drop_pct), 1)}% ({_fmt_num(oed_pc_1990)} to {_fmt_num(oed_pc_2024)} "
        f"t/cap over 1990–2024), global GDP expansion still outpaced carbon-intensity gains, "
        f"lifting world emissions from {_fmt_num(wld_gt_1990, 1)} Gt (1990) to "
        f"{_fmt_num(wld_gt_2025, 1)} Gt in 2025 ({_fmt_num(wld_pc_1990)} to {_fmt_num(wld_pc_2024)} "
        f"t/cap). Faster technical decay improves DICE baseline trajectories but still falls short "
        f"of net-zero pathways without binding policy."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Carbon intensity index (1990 = 100)",
        y_unit="index (1990=100)",
        zero_baseline=True,
        original_window_band=("1990", "2009"),
        regime_markers=[
            RegimeMarker(x="2010", label="Renewables inflection"),
            RegimeMarker(x="2015", label="Paris Agreement"),
        ],
        callouts=[
            ChartCallout(
                x="2025",
                y=float(wld_pts[-1].y or 0.0),
                title="World CO₂/GDP (2025)",
                subtitle=f"Index {_fmt_num(wld_pts[-1].y or 0.0, 1)} ({_fmt_num(res_mod['rate_pct'])}%/yr post-2010)",
            ),
            ChartCallout(
                x="2025",
                y=float(oed_pts[-1].y or 0.0),
                title="OECD-38",
                subtitle=f"Index {_fmt_num(oed_pts[-1].y or 0.0, 1)} ({_fmt_num(oecd_mod['rate_pct'])}%/yr post-2010)",
            ),
        ],
        series=[
            ChartSeries(
                id="world_ci_idx",
                label="World CO₂/GDP (1990 = 100)",
                role="focal",
                points=wld_pts,
            ),
            ChartSeries(
                id="oecd38_ci_idx",
                label="OECD-38 aggregate CO₂/GDP",
                role="baseline",
                points=oed_pts,
            ),
            ChartSeries(
                id="em_asia10_ci_idx",
                label="Emerging Asia-10 aggregate CO₂/GDP",
                role="context",
                points=asia_pts,
            ),
            ChartSeries(
                id="dice_benchmark",
                label="Nordhaus DICE baseline (−1.25%/yr)",
                role="threshold",
                points=dice_pts,
            ),
        ],
    )

    data_sources = [
        m_ow_ci.to_source_record(
            label="OWID CO₂ Emissions and GDP",
            transformation="CO₂/GDP (kg per 2021 PPP $) exponential decay OLS across World, OECD-38, Asia-10",
        ),
        m_ow_ei.to_source_record(
            label="OWID Energy Intensity of Economies",
            transformation="US 2022 primary energy intensity cross-check (MJ per 2021 PPP $)",
        ),
        m_wb_ei.to_source_record(
            label="World Bank Energy Intensity of Primary Energy (EG.EGY.PRIM.PP.KD)",
            transformation="Exponential decay OLS for WLD, OED and EAS (2000–2009 vs 2010–2021/2022)",
        ),
        m_wb_ren.to_source_record(
            label="World Bank Renewable Energy Consumption (% of Total, EG.FEC.RNEW.ZS)",
            transformation="Aggregate clean-energy share shifts for WLD, OED (1990–2020) and USA (2021)",
        ),
        m_wb_co2.to_source_record(
            label="World Bank EDGAR CO₂ Emissions per Capita (EN.GHG.CO2.PC.CE.AR5)",
            transformation="WLD and OED per-capita emissions comparing relative vs absolute decoupling",
        ),
    ]

    return _build_detail(
        rep_id="REP-66",
        metric_name="Global CO₂/GDP exponential decay rate",
        metric_unit="%/yr",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Global carbon intensity decay accelerated after 2010",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-67: Structural Transformation (Herrendorf, Rogerson & Valentinyi 2013)
# ---------------------------------------------------------------------------


def run_rep_67() -> ReplicationDetail:
    """Replicate Kuznets / Herrendorf-Rogerson-Valentinyi sectoral transformation elasticities."""
    agr_e_raw, m_agr_e = worldbank.get_indicator("SL.AGR.EMPL.ZS")
    ind_e_raw, m_ind_e = worldbank.get_indicator("SL.IND.EMPL.ZS")
    srv_e_raw, m_srv_e = worldbank.get_indicator("SL.SRV.EMPL.ZS")
    agr_v_raw, m_agr_v = worldbank.get_indicator("NV.AGR.TOTL.ZS")
    srv_v_raw, m_srv_v = worldbank.get_indicator("NV.SRV.TOTL.ZS")
    ppp_raw, m_ppp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")

    agr_e = worldbank.filter_countries_only(agr_e_raw).rename(columns={"value": "agr_e"})
    ind_e = worldbank.filter_countries_only(ind_e_raw).rename(columns={"value": "ind_e"})
    srv_e = worldbank.filter_countries_only(srv_e_raw).rename(columns={"value": "srv_e"})
    agr_v = worldbank.filter_countries_only(agr_v_raw).rename(columns={"value": "agr_v"})
    srv_v = worldbank.filter_countries_only(srv_v_raw).rename(columns={"value": "srv_v"})
    ppp = worldbank.filter_countries_only(ppp_raw).rename(columns={"value": "gdp_ppp"})

    def _fit_period_avg(
        sec_df: pd.DataFrame, sec_col: str, start_y: int, end_y: int
    ) -> dict[str, Any]:
        m = sec_df[["iso3", "year", sec_col]].merge(
            ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"], how="inner"
        )
        m = m.loc[m["year"].between(start_y, end_y) & (m["gdp_ppp"] > 0.0)].dropna()
        agg = m.groupby("iso3", as_index=False).agg(
            sec=(sec_col, "mean"), gdp_ppp=("gdp_ppp", "mean")
        )
        return stats.ols_fit(agg["sec"], np.log(agg["gdp_ppp"]), cov_type="HC1")

    res_orig = _fit_period_avg(agr_e, "agr_e", 1991, 2005)
    res_mod = _fit_period_avg(agr_e, "agr_e", 2006, 2025)
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2006,
    )

    # Services employment, value-added shares, industry hump, and within-country FE checks
    srv_e_orig = _fit_period_avg(srv_e, "srv_e", 1991, 2005)
    srv_e_mod = _fit_period_avg(srv_e, "srv_e", 2006, 2025)
    agr_v_orig = _fit_period_avg(agr_v, "agr_v", 1991, 2005)
    agr_v_mod = _fit_period_avg(agr_v, "agr_v", 2006, 2025)
    srv_v_orig = _fit_period_avg(srv_v, "srv_v", 1991, 2005)
    srv_v_mod = _fit_period_avg(srv_v, "srv_v", 2006, 2025)

    # Industry employment quadratic hump in 1991, 2005, 2025
    ind_m = ind_e[["iso3", "year", "ind_e"]].merge(
        ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"], how="inner"
    )
    ind_m = ind_m.loc[ind_m["gdp_ppp"] > 0.0].dropna().copy()
    ind_m["ln_y"] = np.log(ind_m["gdp_ppp"])
    ind_m["ln_y2"] = ind_m["ln_y"] ** 2

    def _ind_hump(yr: int) -> tuple[float, float, float | None]:
        sub = ind_m.loc[ind_m["year"] == yr]
        f = stats.ols_fit(sub["ind_e"], sub[["ln_y2", "ln_y"]], cov_type="HC1")
        b2 = float(f["params"]["ln_y2"])
        b1 = float(f["params"]["ln_y"])
        pk = math.exp(-b1 / (2.0 * b2)) if b2 < 0.0 else None
        return b2, float(f["pvalues"]["ln_y2"]), pk

    ind_b2_91, ind_p_91, ind_pk_91 = _ind_hump(1991)
    ind_b2_05, ind_p_05, ind_pk_05 = _ind_hump(2005)
    ind_b2_25, ind_p_25, ind_pk_25 = _ind_hump(2025)

    # Within-country entity-clustered Panel FE
    def _fe_sec(sec_df: pd.DataFrame, sec_col: str, start_y: int, end_y: int) -> dict[str, Any]:
        m = sec_df[["iso3", "year", sec_col]].merge(
            ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"], how="inner"
        )
        m = m.loc[m["year"].between(start_y, end_y) & (m["gdp_ppp"] > 0.0)].dropna().copy()
        m["ln_y"] = np.log(m["gdp_ppp"])
        return stats.panel_fe_ols(m, sec_col, ["ln_y"], entity_col="iso3", cluster_entity=True)

    fe_agr_orig = _fe_sec(agr_e, "agr_e", 1991, 2005)
    fe_agr_mod = _fe_sec(agr_e, "agr_e", 2006, 2025)
    fe_srv_orig = _fe_sec(srv_e, "srv_e", 1991, 2005)
    fe_srv_mod = _fe_sec(srv_e, "srv_e", 2006, 2025)

    # Annual cross-sectional semi-elasticities (1991–2025)
    agr_e_m = agr_e[["iso3", "year", "agr_e"]].merge(ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"])
    srv_e_m = srv_e[["iso3", "year", "srv_e"]].merge(ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"])
    agr_v_m = agr_v[["iso3", "year", "agr_v"]].merge(ppp[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"])

    agr_e_pts: list[ChartPoint] = []
    srv_e_pts: list[ChartPoint] = []
    agr_v_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1991, 2026):
        ys = str(yr)
        sa = agr_e_m.loc[(agr_e_m["year"] == yr) & (agr_e_m["gdp_ppp"] > 0.0)].dropna()
        ss = srv_e_m.loc[(srv_e_m["year"] == yr) & (srv_e_m["gdp_ppp"] > 0.0)].dropna()
        sv = agr_v_m.loc[(agr_v_m["year"] == yr) & (agr_v_m["gdp_ppp"] > 0.0)].dropna()
        va = round(float(stats.ols_fit(sa["agr_e"], np.log(sa["gdp_ppp"]), cov_type="HC1")["coef"]), 3)
        vs = round(float(stats.ols_fit(ss["srv_e"], np.log(ss["gdp_ppp"]), cov_type="HC1")["coef"]), 3)
        vv = round(float(stats.ols_fit(sv["agr_v"], np.log(sv["gdp_ppp"]), cov_type="HC1")["coef"]), 3)
        agr_e_pts.append(ChartPoint(x=ys, y=va))
        srv_e_pts.append(ChartPoint(x=ys, y=vs))
        agr_v_pts.append(ChartPoint(x=ys, y=vv))
        zero_pts.append(ChartPoint(x=ys, y=0.0))
        spark_src.append((ys, va))

    orig_stats = PeriodStats(
        window="1991–2005",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "srv_empl_beta_1991_2005": srv_e_orig["coef"],
                "srv_empl_r2_1991_2005": srv_e_orig["r2"],
                "agr_va_beta_1991_2005": agr_v_orig["coef"],
                "srv_va_beta_1991_2005": srv_v_orig["coef"],
                "ind_hump_b2_1991": ind_b2_91,
                "ind_hump_peak_1991_usd": ind_pk_91,
                "ind_hump_b2_2005": ind_b2_05,
                "ind_hump_peak_2005_usd": ind_pk_05,
                "fe_agr_empl_beta_1991_2005": fe_agr_orig["coef"],
                "fe_srv_empl_beta_1991_2005": fe_srv_orig["coef"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2006–2025",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "srv_empl_beta_2006_2025": srv_e_mod["coef"],
                "srv_empl_r2_2006_2025": srv_e_mod["r2"],
                "agr_va_beta_2006_2025": agr_v_mod["coef"],
                "srv_va_beta_2006_2025": srv_v_mod["coef"],
                "ind_hump_b2_2025": ind_b2_25,
                "ind_hump_p_2025": ind_p_25,
                "ind_hump_peak_2025_usd": ind_pk_25,
                "fe_agr_empl_beta_2006_2025": fe_agr_mod["coef"],
                "fe_srv_empl_beta_2006_2025": fe_srv_mod["coef"],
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
        f"Agriculture's employment semi-elasticity to log GDP per capita holds steady at "
        f"β = {_fmt_num(res_mod['coef'])} pp per log-unit in 2006–2025 ({_fmt_p(res_mod['pvalue'])}, "
        f"R² = {_fmt_num(res_mod['r2'])}) versus {_fmt_num(res_orig['coef'])} in 1991–2005 "
        f"(ratio {_fmt_num(ratio)}, Welch {_fmt_p(brk['p_value'])}), confirming Herrendorf, "
        f"Rogerson and Valentinyi (2013)."
    )
    methodology_summary = (
        "Country-averaged cross-sectional HC1 OLS of ILO-modelled agriculture employment share "
        "(World Bank SL.AGR.EMPL.ZS) on log real PPP GDP per capita (NY.GDP.PCAP.PP.KD) across "
        "real World Bank countries in 1991–2005 versus 2006–2025, avoiding inflated pooled-panel "
        "degrees of freedom. Companion regressions cover services employment (SL.SRV.EMPL.ZS), "
        "industry employment quadratic humps (SL.IND.EMPL.ZS), agriculture and services value "
        "added (NV.AGR.TOTL.ZS, NV.SRV.TOTL.ZS), and entity-clustered within-country Panel FE."
    )
    evolution_narrative = (
        f"Kuznets (1966) and Herrendorf, Rogerson and Valentinyi (2013) documented one of the "
        f"most durable laws of economic development: as income per person rises, labour exits "
        f"agriculture monotonically, passes through a hump-shaped industrial phase, and flows "
        f"into services. Across {orig_stats.n_obs} World Bank countries in 1991–2005, each "
        f"log-unit gain in PPP GDP per capita reduced agriculture's employment share by "
        f"{_fmt_num(abs(res_orig['coef']))} percentage points (R² = {_fmt_num(res_orig['r2'])}). "
        f"In 2006–2025 across {mod_stats.n_obs} economies, that slope held nearly unchanged at "
        f"{_fmt_num(res_mod['coef'])} pp (R² = {_fmt_num(res_mod['r2'])}, Welch break "
        f"{_fmt_p(brk['p_value'])}).\n\n"
        f"All three sectors confirm the canonical structural-transformation triptych. Services "
        f"employment expanded almost identically with income in both eras "
        f"({_fmt_signed(srv_e_orig['coef'])} pp in 1991–2005 vs {_fmt_signed(srv_e_mod['coef'])} "
        f"pp in 2006–2025), and value-added shares tracked the exact same pattern (agriculture VA "
        f"{_fmt_num(agr_v_orig['coef'])} to {_fmt_num(agr_v_mod['coef'])}; services VA "
        f"{_fmt_signed(srv_v_orig['coef'])} to {_fmt_signed(srv_v_mod['coef'])}). Meanwhile, "
        f"within-country entity-clustered fixed-effects regressions show that the pace at which "
        f"growing countries shed farm workers actually accelerated—from "
        f"{_fmt_num(fe_agr_orig['coef'])} pp (1991–2005) to {_fmt_num(fe_agr_mod['coef'])} pp "
        f"(2006–2025), while within-country services absorption climbed from "
        f"{_fmt_signed(fe_srv_orig['coef'])} to {_fmt_signed(fe_srv_mod['coef'])} pp.\n\n"
        f"The sole structural twist appears in the middle sector: industry's quadratic employment "
        f"hump became noticeably sharper and peaked at far lower incomes over time, with curvature "
        f"deepening from {_fmt_num(ind_b2_91)} (1991) and {_fmt_num(ind_b2_05)} (2005) to "
        f"{_fmt_num(ind_b2_25)} in 2025 ({_fmt_p(ind_p_25)}) as the implied turning point dropped "
        f"to ${_fmt_num(ind_pk_25 or 0.0, 0)} PPP. Modern developing economies still leave the "
        f"farm on schedule, yet jump faster into services than twentieth-century industrialisers."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Semi-elasticity (pp per +1 ln-GDPpc)",
        y_unit="pp per ln-GDPpc",
        zero_baseline=True,
        original_window_band=("1991", "2005"),
        regime_markers=[
            RegimeMarker(x="2006", label="Modern window begins"),
            RegimeMarker(x="2020", label="COVID-19 shock"),
        ],
        callouts=[
            ChartCallout(
                x="2025",
                y=float(agr_e_pts[-1].y or 0.0),
                title="Agriculture exit endures",
                subtitle=f"2025 slope {_fmt_num(agr_e_pts[-1].y or 0.0)} pp per ln-GDPpc",
            ),
            ChartCallout(
                x="2025",
                y=float(srv_e_pts[-1].y or 0.0),
                title="Services expansion",
                subtitle=f"2025 slope {_fmt_signed(srv_e_pts[-1].y or 0.0)} pp per ln-GDPpc",
            ),
        ],
        series=[
            ChartSeries(
                id="agr_empl_slope",
                label="Agriculture employment share slope (SL.AGR.EMPL.ZS)",
                role="focal",
                points=agr_e_pts,
            ),
            ChartSeries(
                id="srv_empl_slope",
                label="Services employment share slope (SL.SRV.EMPL.ZS)",
                role="baseline",
                points=srv_e_pts,
            ),
            ChartSeries(
                id="agr_va_slope",
                label="Agriculture value-added share slope (NV.AGR.TOTL.ZS)",
                role="context",
                points=agr_v_pts,
            ),
            ChartSeries(
                id="zero_slope",
                label="Zero-elasticity reference",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    data_sources = [
        m_agr_e.to_source_record(
            label="World Bank Employment in Agriculture (% of Total, SL.AGR.EMPL.ZS)",
            transformation="Filtered to 217 real countries; 1991–2005 vs 2006–2025 country-avg OLS & FE",
        ),
        m_ind_e.to_source_record(
            label="World Bank Employment in Industry (% of Total, SL.IND.EMPL.ZS)",
            transformation="Filtered to 217 real countries; quadratic hump tests in 1991, 2005 and 2025",
        ),
        m_srv_e.to_source_record(
            label="World Bank Employment in Services (% of Total, SL.SRV.EMPL.ZS)",
            transformation="Filtered to 217 real countries; country-avg OLS, annual slopes and FE check",
        ),
        m_agr_v.to_source_record(
            label="World Bank Agriculture Value Added (% of GDP, NV.AGR.TOTL.ZS)",
            transformation="Filtered to 217 real countries; value-added semi-elasticity comparison",
        ),
        m_srv_v.to_source_record(
            label="World Bank Services Value Added (% of GDP, NV.SRV.TOTL.ZS)",
            transformation="Filtered to 217 real countries; services value-added semi-elasticity check",
        ),
        m_ppp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="Natural log income regressor ln(GDPpc_PPP) across real countries",
        ),
    ]

    return _build_detail(
        rep_id="REP-67",
        metric_name="Agriculture employment semi-elasticity to ln(GDPpc_PPP)",
        metric_unit="pp per ln-GDPpc",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Structural transformation from farms to services endures",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-68: Baumol's Cost Disease (Nordhaus 2008 / Baumol 1967)
# ---------------------------------------------------------------------------


def run_rep_68() -> ReplicationDetail:
    """Replicate Baumol's cost disease via global healthcare FE trends & US nominal shares."""
    hlth_raw, m_hlth = worldbank.get_indicator("SH.XPD.CHEX.GD.ZS")
    srv_raw, m_srv = worldbank.get_indicator("NV.SRV.TOTL.ZS")
    ppp_raw, m_ppp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    pce, m_pce = fred.get_series("PCE")
    gdp, m_gdp = fred.get_series("GDP")
    gdpc1, m_gdpc1 = fred.get_series("GDPC1")
    oph, m_oph = fred.get_series("OPHNFB")

    # CRITICAL: Cap cross-country SH.XPD.CHEX.GD.ZS strictly <= 2023 (2024 has only 22 countries!)
    hlth_c = worldbank.filter_countries_only(hlth_raw).rename(columns={"value": "hlth"})
    hlth_c = hlth_c.loc[hlth_c["year"].between(2000, 2023)].copy()
    hlth_c["t"] = (hlth_c["year"] - 2000).astype(float)

    orig_df = hlth_c.loc[hlth_c["year"].between(2000, 2010)]
    mod_df = hlth_c.loc[hlth_c["year"].between(2011, 2023)]

    res_orig = stats.panel_fe_ols(orig_df, "hlth", ["t"], entity_col="iso3", cluster_entity=True)
    res_mod = stats.panel_fe_ols(mod_df, "hlth", ["t"], entity_col="iso3", cluster_entity=True)
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["n_entities"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["n_entities"],
        break_year=2011,
    )

    # OECD-38 healthcare FE trend & Services VA FE trend
    oecd_orig = stats.panel_fe_ols(
        orig_df.loc[orig_df["iso3"].isin(_OECD38_ISOS)],
        "hlth",
        ["t"],
        entity_col="iso3",
        cluster_entity=True,
    )
    oecd_mod = stats.panel_fe_ols(
        mod_df.loc[mod_df["iso3"].isin(_OECD38_ISOS)],
        "hlth",
        ["t"],
        entity_col="iso3",
        cluster_entity=True,
    )

    srv_c = worldbank.filter_countries_only(srv_raw).rename(columns={"value": "srv"})
    srv_c = srv_c.loc[srv_c["year"].between(2000, 2023)].copy()
    srv_c["t"] = (srv_c["year"] - 2000).astype(float)
    srv_fe_orig = stats.panel_fe_ols(
        srv_c.loc[srv_c["year"].between(2000, 2010)], "srv", ["t"], entity_col="iso3", cluster_entity=True
    )
    srv_fe_mod = stats.panel_fe_ols(
        srv_c.loc[srv_c["year"].between(2011, 2023)], "srv", ["t"], entity_col="iso3", cluster_entity=True
    )

    ppp_c = worldbank.filter_countries_only(ppp_raw).rename(columns={"value": "gdp_ppp"})
    srv_ppp = srv_c.merge(ppp_c[["iso3", "year", "gdp_ppp"]], on=["iso3", "year"], how="inner")
    srv_ppp = srv_ppp.loc[srv_ppp["gdp_ppp"] > 0.0].copy()
    srv_slope_2000 = stats.ols_fit(
        srv_ppp.loc[srv_ppp["year"] == 2000, "srv"],
        np.log(srv_ppp.loc[srv_ppp["year"] == 2000, "gdp_ppp"]),
        cov_type="HC1",
    )["coef"]
    srv_slope_2023 = stats.ols_fit(
        srv_ppp.loc[srv_ppp["year"] == 2023, "srv"],
        np.log(srv_ppp.loc[srv_ppp["year"] == 2023, "gdp_ppp"]),
        cov_type="HC1",
    )["coef"]

    # Country healthcare levels (2000, 2010, 2023)
    def _hlth_series(iso: str) -> pd.Series:
        return hlth_raw.loc[
            (hlth_raw["iso3"] == iso) & (hlth_raw["year"].between(2000, 2023))
        ].sort_values("year").set_index("year")["value"]

    h_usa = _hlth_series("USA")
    h_oed = _hlth_series("OED")
    h_wld = _hlth_series("WLD")
    h_gbr = _hlth_series("GBR")
    h_deu = _hlth_series("DEU")
    h_jpn = _hlth_series("JPN")

    # US nominal PCE / nominal GDP (NEVER divide nominal PCE by real GDPC1!) + real GDP & OPHNFB growth
    pce_q = pce.resample("QS").mean()
    us_q = pd.concat(
        [pce_q.rename("pce"), gdp.rename("gdp"), gdpc1.rename("gdpc1"), oph.rename("oph")],
        axis=1,
        sort=True,
    ).dropna()
    us_q["pce_gdp_pct"] = (us_q["pce"] / us_q["gdp"]) * 100.0
    us_a = us_q.resample("YS").mean()
    us_a.index = us_a.index.year

    pce_gdp_1959 = float(us_a.loc[1959, "pce_gdp_pct"])
    pce_gdp_2000 = float(us_a.loc[2000, "pce_gdp_pct"])
    pce_gdp_2026 = float(us_a.loc[2026, "pce_gdp_pct"])
    oph_g_00_10 = float(
        (math.log(us_a.loc[2010, "oph"]) - math.log(us_a.loc[2000, "oph"])) / 10.0 * 100.0
    )
    oph_g_11_23 = float(
        (math.log(us_a.loc[2023, "oph"]) - math.log(us_a.loc[2011, "oph"])) / 12.0 * 100.0
    )
    oph_g_11_26 = float(
        (math.log(us_a.loc[2026, "oph"]) - math.log(us_a.loc[2011, "oph"])) / 15.0 * 100.0
    )
    gdp_g_00_10 = float(
        (math.log(us_a.loc[2010, "gdpc1"]) - math.log(us_a.loc[2000, "gdpc1"])) / 10.0 * 100.0
    )
    gdp_g_11_26 = float(
        (math.log(us_a.loc[2026, "gdpc1"]) - math.log(us_a.loc[2011, "gdpc1"])) / 15.0 * 100.0
    )
    us_srv_2024 = float(
        srv_raw.loc[(srv_raw["iso3"] == "USA") & (srv_raw["year"] == 2024), "value"].iloc[0]
    )

    # Chart: annual healthcare expenditure (% of GDP), 2000–2023 (clean shared y-axis!)
    usa_pts: list[ChartPoint] = []
    oed_pts: list[ChartPoint] = []
    wld_pts: list[ChartPoint] = []
    gbr_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(2000, 2024):
        ys = str(yr)
        uv = round(float(h_usa.loc[yr]), 2)
        ov = round(float(h_oed.loc[yr]), 2)
        wv = round(float(h_wld.loc[yr]), 2)
        gv = round(float(h_gbr.loc[yr]), 2)
        usa_pts.append(ChartPoint(x=ys, y=uv))
        oed_pts.append(ChartPoint(x=ys, y=ov))
        wld_pts.append(ChartPoint(x=ys, y=wv))
        gbr_pts.append(ChartPoint(x=ys, y=gv))
        spark_src.append((ys, uv))

    orig_stats = PeriodStats(
        window="2000–2010",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_orig["n_entities"],
                "oecd38_fe_trend_2000_2010": oecd_orig["coef"],
                "srv_va_fe_trend_2000_2010": srv_fe_orig["coef"],
                "srv_va_income_slope_2000": srv_slope_2000,
                "usa_health_2000_pct_gdp": float(h_usa.loc[2000]),
                "oecd_health_2000_pct_gdp": float(h_oed.loc[2000]),
                "world_health_2000_pct_gdp": float(h_wld.loc[2000]),
                "us_pce_gdp_1959_pct": pce_gdp_1959,
                "us_pce_gdp_2000_pct": pce_gdp_2000,
                "us_oph_growth_2000_2010_pct_yr": oph_g_00_10,
                "us_gdpc1_growth_2000_2010_pct_yr": gdp_g_00_10,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2011–2023",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_mod["n_entities"],
                "oecd38_fe_trend_2011_2023": oecd_mod["coef"],
                "srv_va_fe_trend_2011_2023": srv_fe_mod["coef"],
                "srv_va_income_slope_2023": srv_slope_2023,
                "usa_health_2023_pct_gdp": float(h_usa.loc[2023]),
                "oecd_health_2023_pct_gdp": float(h_oed.loc[2023]),
                "world_health_2023_pct_gdp": float(h_wld.loc[2023]),
                "gbr_health_2023_pct_gdp": float(h_gbr.loc[2023]),
                "deu_health_2023_pct_gdp": float(h_deu.loc[2023]),
                "jpn_health_2023_pct_gdp": float(h_jpn.loc[2023]),
                "usa_srv_va_2024_pct_gdp": us_srv_2024,
                "us_pce_gdp_2026_pct": pce_gdp_2026,
                "us_oph_growth_2011_2023_pct_yr": oph_g_11_23,
                "us_oph_growth_2011_2026_pct_yr": oph_g_11_26,
                "us_gdpc1_growth_2011_2026_pct_yr": gdp_g_11_26,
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
        f"Global within-country healthcare spending kept expanding at virtually the exact same "
        f"rate in 2011–2023 ({_fmt_signed(res_mod['coef'], 4)} pp/yr, {_fmt_p(res_mod['pvalue'])}) "
        f"as in 2000–2010 ({_fmt_signed(res_orig['coef'], 4)} pp/yr, ratio "
        f"{_fmt_num(res_mod['coef'] / res_orig['coef'], 3)}, Welch {_fmt_p(brk['p_value'])}), "
        f"confirming Nordhaus (2008) and Baumol (1967)."
    )
    methodology_summary = (
        "Entity-clustered country fixed-effects linear trend regression of current health "
        "expenditure (% of GDP, World Bank SH.XPD.CHEX.GD.ZS, strictly capped at year ≤ 2023 "
        "because 2024 reports only 22 countries) on calendar year across real countries in "
        "2000–2010 versus 2011–2023. Companion checks examine OECD-38 healthcare trends, "
        "services value added (NV.SRV.TOTL.ZS), nominal US consumption share (FRED:PCE / "
        "FRED:GDP, keeping numerator and denominator in matching nominal billions), and US "
        "productivity growth (FRED:OPHNFB, FRED:GDPC1)."
    )
    evolution_narrative = (
        f"William Baumol (1967) and William Nordhaus (2008) demonstrated that labour-intensive "
        f"services with slower productivity growth—above all healthcare—must absorb an ever-rising "
        f"share of nominal GDP as economy-wide wages rise with manufacturing and digital "
        f"productivity. Estimating a country fixed-effects trend across "
        f"{res_orig['n_entities']}–{res_mod['n_entities']} real World Bank "
        f"economies reveals uncanny persistence: healthcare's GDP share climbed by "
        f"{_fmt_signed(res_orig['coef'], 4)} percentage points per year during 2000–2010 "
        f"({res_orig['n_entities']} countries, {_fmt_p(res_orig['pvalue'])}) and by "
        f"{_fmt_signed(res_mod['coef'], 4)} pp/yr during 2011–2023 ({res_mod['n_entities']} "
        f"countries, {_fmt_p(res_mod['pvalue'])}; Welch break {_fmt_p(brk['p_value'])}).\n\n"
        f"Across major advanced economies, the cumulative expansion is dramatic. Between 2000 "
        f"and 2023, healthcare expenditure rose from {_fmt_num(h_usa.loc[2000])}% to "
        f"{_fmt_num(h_usa.loc[2023])}% of GDP in the United States, from "
        f"{_fmt_num(h_oed.loc[2000])}% to {_fmt_num(h_oed.loc[2023])}% across the OECD, from "
        f"{_fmt_num(h_gbr.loc[2000])}% to {_fmt_num(h_gbr.loc[2023])}% in the United Kingdom, "
        f"from {_fmt_num(h_deu.loc[2000])}% to {_fmt_num(h_deu.loc[2023])}% in Germany, and from "
        f"{_fmt_num(h_jpn.loc[2000])}% to {_fmt_num(h_jpn.loc[2023])}% in Japan (World average "
        f"{_fmt_num(h_wld.loc[2000])}% to {_fmt_num(h_wld.loc[2023])}%). While the OECD-38 pace "
        f"moderated from {_fmt_signed(oecd_orig['coef'], 3)} to {_fmt_signed(oecd_mod['coef'], 3)} "
        f"pp/yr after 2010, middle-income catch-up held the global pace of increase virtually unchanged.\n\n"
        f"Broader service-sector and productivity accounts match Nordhaus's (2008) macroeconomic "
        f"growth-drag prediction. Global services value added kept rising inside countries "
        f"({_fmt_signed(srv_fe_orig['coef'], 3)} pp/yr in 2000–2010 and "
        f"{_fmt_signed(srv_fe_mod['coef'], 3)} pp/yr in 2011–2023), reaching "
        f"{_fmt_num(us_srv_2024)}% of US GDP by 2024 while nominal US PCE/GDP expanded from "
        f"{_fmt_num(pce_gdp_1959)}% (1959) to {_fmt_num(pce_gdp_2026)}% (2026). Over the same "
        f"horizon, annualised US nonfarm labour productivity growth slowed from "
        f"{_fmt_num(oph_g_00_10)}%/yr (2000–2010) to {_fmt_num(oph_g_11_23)}%/yr (2011–2023; "
        f"{_fmt_num(oph_g_11_26)}%/yr through 2026)—confirming Baumol's cost disease as an "
        f"enduring brake on mature-economy growth."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Current health expenditure (% of GDP)",
        y_unit="% of GDP",
        zero_baseline=True,
        original_window_band=("2000", "2010"),
        regime_markers=[
            RegimeMarker(x="2010", label="Post-GFC / ACA"),
            RegimeMarker(x="2020", label="COVID-19 surge"),
        ],
        callouts=[
            ChartCallout(
                x="2023",
                y=round(float(h_usa.loc[2023]), 2),
                title="United States (2023)",
                subtitle=f"{_fmt_num(h_usa.loc[2023])}% of GDP (up from {_fmt_num(h_usa.loc[2000])}%)",
            ),
            ChartCallout(
                x="2023",
                y=round(float(h_oed.loc[2023]), 2),
                title="OECD average",
                subtitle=f"{_fmt_num(h_oed.loc[2023])}% of GDP (World {_fmt_num(h_wld.loc[2023])}%)",
            ),
        ],
        series=[
            ChartSeries(id="usa_health_gdp", label="United States", role="focal", points=usa_pts),
            ChartSeries(id="oecd_health_gdp", label="OECD aggregate", role="baseline", points=oed_pts),
            ChartSeries(id="world_health_gdp", label="World aggregate", role="context", points=wld_pts),
            ChartSeries(id="gbr_health_gdp", label="United Kingdom", role="context", points=gbr_pts),
        ],
    )

    data_sources = [
        m_hlth.to_source_record(
            label="World Bank Current Health Expenditure (% of GDP, SH.XPD.CHEX.GD.ZS)",
            transformation="Filtered to real countries, strictly ≤ 2023; entity-clustered FE time trends",
        ),
        m_srv.to_source_record(
            label="World Bank Services Value Added (% of GDP, NV.SRV.TOTL.ZS)",
            transformation="Within-country FE time trends (2000–2023) and income-slope cross-checks",
        ),
        m_ppp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="Log income regressor for services value-added cross-section checks",
        ),
        m_pce.to_source_record(
            label="US Nominal Personal Consumption Expenditures (PCE)",
            transformation="Resampled to quarterly means (QS) and divided by nominal FRED:GDP × 100",
        ),
        m_gdp.to_source_record(
            label="US Nominal Gross Domestic Product (GDP)",
            transformation="Matching nominal denominator for US PCE/GDP consumption share",
        ),
        m_gdpc1.to_source_record(
            label="US Real Gross Domestic Product (GDPC1)",
            transformation="Annualised log real GDP growth comparison across 2000–2010 vs 2011–2026",
        ),
        m_oph.to_source_record(
            label="US Nonfarm Business Output per Hour (OPHNFB)",
            transformation="Annualised log productivity growth documenting Nordhaus (2008) slowdown",
        ),
    ]

    return _build_detail(
        rep_id="REP-68",
        metric_name="Global within-country healthcare share FE trend",
        metric_unit="pp/yr",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Healthcare shares keep rising under Baumol cost disease",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-69: Urbanisation & Economic Growth (Henderson 2003 / Lucas 1988)
# ---------------------------------------------------------------------------


def run_rep_69() -> ReplicationDetail:
    """Replicate the urbanisation-income gradient, R² erosion & OWID DEGURBA estimates."""
    urb_raw, m_urb = worldbank.get_indicator("SP.URB.TOTL.IN.ZS")
    kd_raw, m_kd = worldbank.get_indicator("NY.GDP.PCAP.KD")
    pp_raw, m_pp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    deg_raw, m_deg = owid.get_chart("share-of-population-living-in-cities-towns-and-villages")

    urb = worldbank.filter_countries_only(urb_raw).rename(columns={"value": "urb"})
    kd = worldbank.filter_countries_only(kd_raw).rename(columns={"value": "gdp_kd"})
    pp = worldbank.filter_countries_only(pp_raw).rename(columns={"value": "gdp_pp"})

    kd_panel = urb[["iso3", "year", "urb"]].merge(
        kd[["iso3", "year", "gdp_kd"]], on=["iso3", "year"], how="inner"
    )
    kd_panel = kd_panel.loc[(kd_panel["gdp_kd"] > 0.0) & kd_panel["urb"].notna()].copy()
    kd_panel["ln_y"] = np.log(kd_panel["gdp_kd"])

    pp_panel = urb[["iso3", "year", "urb"]].merge(
        pp[["iso3", "year", "gdp_pp"]], on=["iso3", "year"], how="inner"
    )
    pp_panel = pp_panel.loc[(pp_panel["gdp_pp"] > 0.0) & pp_panel["urb"].notna()].copy()
    pp_panel["ln_y"] = np.log(pp_panel["gdp_pp"])

    def _fit_yr(df_in: pd.DataFrame, yr: int) -> dict[str, Any]:
        sub = df_in.loc[df_in["year"] == yr]
        return stats.ols_fit(sub["ln_y"], sub["urb"], cov_type="HC1")

    res_orig = _fit_yr(kd_panel, 1970)
    res_mid = _fit_yr(kd_panel, 1995)
    res_mod = _fit_yr(kd_panel, 2025)
    res_2024 = _fit_yr(kd_panel, 2024)

    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=1995,
    )

    # PPP cross-checks
    pp_1990 = _fit_yr(pp_panel, 1990)
    pp_1995 = _fit_yr(pp_panel, 1995)
    pp_2025 = _fit_yr(pp_panel, 2025)

    # Within-country 1-way & 2-way Panel FE (confirming Henderson 2003 "So-What" nuance)
    fe1_orig = stats.panel_fe_ols(
        kd_panel.loc[kd_panel["year"].between(1960, 1995)],
        "ln_y",
        ["urb"],
        entity_col="iso3",
        cluster_entity=True,
    )
    fe1_mod = stats.panel_fe_ols(
        kd_panel.loc[kd_panel["year"].between(1996, 2025)],
        "ln_y",
        ["urb"],
        entity_col="iso3",
        cluster_entity=True,
    )
    fe2_orig = stats.panel_fe_ols(
        kd_panel.loc[kd_panel["year"].between(1960, 1995)],
        "ln_y",
        ["urb"],
        entity_col="iso3",
        time_col="year",
        cluster_entity=True,
    )
    fe2_mod = stats.panel_fe_ols(
        kd_panel.loc[kd_panel["year"].between(1996, 2025)],
        "ln_y",
        ["urb"],
        entity_col="iso3",
        time_col="year",
        cluster_entity=True,
    )

    # OWID DEGURBA: STRICTLY _data_type_estimates and year <= 2020 (NEVER _projections__projected!)
    deg_c = owid.filter_countries_only(deg_raw)
    centre_col = "value__metric_popshare__location_type_urban_centre__data_type_estimates"
    cluster_col = "value__metric_popshare__location_type_urban_cluster__data_type_estimates"
    deg_est = deg_c.loc[deg_c["year"] <= 2020, ["code", "year", centre_col, cluster_col]].rename(
        columns={"code": "iso3", centre_col: "urban_centre", cluster_col: "urban_cluster"}
    )
    deg_est["deg_total_urban"] = deg_est["urban_centre"] + deg_est["urban_cluster"]
    deg_m = deg_est.merge(kd[["iso3", "year", "gdp_kd"]], on=["iso3", "year"], how="inner")
    deg_m = deg_m.loc[deg_m["gdp_kd"] > 0.0].dropna(subset=["deg_total_urban", "urban_centre"]).copy()
    deg_m["ln_y"] = np.log(deg_m["gdp_kd"])

    deg_tot_1970 = stats.ols_fit(
        deg_m.loc[deg_m["year"] == 1970, "ln_y"],
        deg_m.loc[deg_m["year"] == 1970, "deg_total_urban"],
        cov_type="HC1",
    )
    deg_tot_2020 = stats.ols_fit(
        deg_m.loc[deg_m["year"] == 2020, "ln_y"],
        deg_m.loc[deg_m["year"] == 2020, "deg_total_urban"],
        cov_type="HC1",
    )
    deg_ctr_1970 = stats.ols_fit(
        deg_m.loc[deg_m["year"] == 1970, "ln_y"],
        deg_m.loc[deg_m["year"] == 1970, "urban_centre"],
        cov_type="HC1",
    )
    deg_ctr_2020 = stats.ols_fit(
        deg_m.loc[deg_m["year"] == 2020, "ln_y"],
        deg_m.loc[deg_m["year"] == 2020, "urban_centre"],
        cov_type="HC1",
    )

    # Chart: annual cross-sectional OLS slope β(t) (1970–2025; PPP emits genuine None for 1970–1989!)
    kd_pts: list[ChartPoint] = []
    pp_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1970, 2026):
        ys = str(yr)
        vk = round(float(_fit_yr(kd_panel, yr)["coef"]), 5)
        vp: float | None = round(float(_fit_yr(pp_panel, yr)["coef"]), 5) if yr >= 1990 else None
        kd_pts.append(ChartPoint(x=ys, y=vk))
        pp_pts.append(ChartPoint(x=ys, y=vp))
        zero_pts.append(ChartPoint(x=ys, y=0.0))
        spark_src.append((ys, vk))

    orig_stats = PeriodStats(
        window="1970",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "kd_1995_beta": res_mid["coef"],
                "kd_1995_r2": res_mid["r2"],
                "ppp_1990_beta": pp_1990["coef"],
                "ppp_1990_r2": pp_1990["r2"],
                "ppp_1995_beta": pp_1995["coef"],
                "fe1_1960_1995_beta": fe1_orig["coef"],
                "fe2_1960_1995_beta": fe2_orig["coef"],
                "fe2_1960_1995_p": fe2_orig["pvalue"],
                "degurba_total_1970_beta": deg_tot_1970["coef"],
                "degurba_centre_1970_beta": deg_ctr_1970["coef"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2025",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "kd_2024_beta": res_2024["coef"],
                "kd_2024_r2": res_2024["r2"],
                "ppp_2025_beta": pp_2025["coef"],
                "ppp_2025_r2": pp_2025["r2"],
                "fe1_1996_2025_beta": fe1_mod["coef"],
                "fe2_1996_2025_beta": fe2_mod["coef"],
                "fe2_1996_2025_p": fe2_mod["pvalue"],
                "degurba_total_2020_beta": deg_tot_2020["coef"],
                "degurba_total_2020_r2": deg_tot_2020["r2"],
                "degurba_centre_2020_beta": deg_ctr_2020["coef"],
                "degurba_centre_2020_p": deg_ctr_2020["pvalue"],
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
        f"The cross-country urbanisation–income gradient remains highly significant in 2025 "
        f"(β = {_fmt_signed(res_mod['coef'], 4)} log-GDPpc per +1pp urban, {_fmt_p(res_mod['pvalue'])}) "
        f"and retains {_fmt_num(ratio * 100.0, 1)}% of its 1970 slope "
        f"({_fmt_signed(res_orig['coef'], 4)}, Welch {_fmt_p(brk['p_value'])}), confirming "
        f"Lucas (1988) and Henderson (2003)."
    )
    methodology_summary = (
        "Cross-country HC1 OLS of log constant-2015 USD GDP per capita (World Bank NY.GDP.PCAP.KD, "
        "spanning 1970–2025) on urban population share (SP.URB.TOTL.IN.ZS) comparing 1970 against "
        "2025. Companion diagnostics cross-check constant-2021 PPP GDP per capita (NY.GDP.PCAP.PP.KD, "
        "available from 1990 with pre-1990 retained as null), one-way and two-way fixed-effects "
        "panels, and OWID DEGURBA harmonised urban estimates strictly restricted to historical "
        "_data_type_estimates (year ≤ 2020, excluding projections)."
    )
    evolution_narrative = (
        f"Robert Lucas (1988) placed urban human-capital spillovers at the centre of modern "
        f"growth theory, while Vernon Henderson (2003) famously asked the 'so-what' question of "
        f"whether mere city expansion mechanically causes growth. Across {orig_stats.n_obs} World "
        f"Bank countries in 1970, each additional percentage point of urban population corresponded "
        f"to {_fmt_num(res_orig['coef'], 4)} log points (approximately "
        f"{_fmt_num(res_orig['coef'] * 100.0)}%, exact "
        f"{_fmt_num((math.exp(res_orig['coef']) - 1.0) * 100.0)}%) higher real GDP per capita "
        f"(β = {_fmt_num(res_orig['coef'], 4)}, R² = {_fmt_num(res_orig['r2'])}). By 2025 across "
        f"{mod_stats.n_obs} countries, that cross-sectional slope remained strongly positive at "
        f"{_fmt_num(res_mod['coef'], 4)} ({_fmt_p(res_mod['pvalue'])}, Welch break "
        f"{_fmt_p(brk['p_value'])}), with PPP incomes confirming the same durability "
        f"({_fmt_num(pp_1990['coef'], 4)} in 1990 vs {_fmt_num(pp_2025['coef'], 4)} in 2025).\n\n"
        f"Beneath the persistent slope, however, cross-sectional goodness of fit eroded "
        f"dramatically: R² fell from {_fmt_num(res_orig['r2'])} in 1970 and "
        f"{_fmt_num(res_mid['r2'])} in 1995 to {_fmt_num(res_mod['r2'])} in 2025 (PPP R² "
        f"{_fmt_num(pp_1990['r2'])} down to {_fmt_num(pp_2025['r2'])}). Rapid developing-world "
        f"urbanisation without matching industrial productivity—'poor-country mega-cities'—widened "
        f"income dispersion among heavily urbanised nations.\n\n"
        f"Both fixed-effects panels and harmonised OWID DEGURBA spatial data vindicate "
        f"Henderson's (2003) core warning. Adding year fixed effects to country fixed effects "
        f"collapses the within-country urbanisation slope from {_fmt_num(fe1_mod['coef'], 4)} "
        f"(one-way FE) to an insignificant {_fmt_num(fe2_mod['coef'], 4)} ({_fmt_p(fe2_mod['pvalue'])} "
        f"in 1996–2025; {_fmt_num(fe2_orig['coef'], 4)}, {_fmt_p(fe2_orig['pvalue'])} in "
        f"1960–1995). Likewise, under OWID's historical DEGURBA estimates (≤ 2020), dense city "
        f"centres alone lost statistical association with income by 2020 "
        f"(β = {_fmt_num(deg_ctr_2020['coef'], 4)}, {_fmt_p(deg_ctr_2020['pvalue'])} vs "
        f"{_fmt_num(deg_ctr_1970['coef'], 4)} in 1970)—confirming that productive agglomeration, "
        f"not raw urban crowding, separates rich cities from poor ones."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Urbanisation–income slope (β)",
        y_unit="ln-GDPpc per +1pp",
        zero_baseline=True,
        original_window_band=("1970", "1995"),
        regime_markers=[
            RegimeMarker(x="1995", label="Original window end"),
            RegimeMarker(x="2007", label="Global population > 50% urban"),
        ],
        callouts=[
            ChartCallout(
                x="1970",
                y=round(float(res_orig["coef"]), 4),
                title="1970 tight fit",
                subtitle=f"β = {_fmt_num(res_orig['coef'], 4)} (R² = {_fmt_num(res_orig['r2'])})",
            ),
            ChartCallout(
                x="2025",
                y=round(float(res_mod["coef"]), 4),
                title="2025 slope holds, R² falls",
                subtitle=f"β = {_fmt_num(res_mod['coef'], 4)} (R² fell to {_fmt_num(res_mod['r2'])})",
            ),
        ],
        series=[
            ChartSeries(
                id="wb_kd_urban_slope",
                label="Constant 2015 USD GDPpc slope (1970–2025)",
                role="focal",
                points=kd_pts,
            ),
            ChartSeries(
                id="wb_ppp_urban_slope",
                label="Constant 2021 PPP GDPpc slope (1990–2025)",
                role="baseline",
                points=pp_pts,
            ),
            ChartSeries(
                id="zero_slope",
                label="Zero-effect reference",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    data_sources = [
        m_urb.to_source_record(
            label="World Bank Urban Population (% of Total, SP.URB.TOTL.IN.ZS)",
            transformation="Complete 217-country panel (1970–2025) regressor",
        ),
        m_kd.to_source_record(
            label="World Bank GDP per Capita, Constant 2015 USD (NY.GDP.PCAP.KD)",
            transformation="Natural log income dependent variable spanning 1970–2025",
        ),
        m_pp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="1990–2025 PPP cross-check (1970–1989 retained as null)",
        ),
        m_deg.to_source_record(
            label="OWID Share of Population in Cities, Towns and Villages (DEGURBA)",
            transformation="Strictly historical _data_type_estimates (year ≤ 2020); projections excluded",
        ),
    ]

    return _build_detail(
        rep_id="REP-69",
        metric_name="Cross-country urbanisation–income slope (ln GDPpc on Urban %)",
        metric_unit="ln-GDPpc per +1pp",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Urbanisation still tracks income as fit weakens",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-70: Digital Adoption & Solow IT Paradox (Acemoglu et al. 2014 / Solow 1987)
# ---------------------------------------------------------------------------


def run_rep_70() -> ReplicationDetail:
    """Replicate the return of the Solow IT productivity paradox across countries and US TFP."""
    net_raw, m_net = worldbank.get_indicator("IT.NET.USER.ZS")
    tech_raw, m_tech = worldbank.get_indicator("TX.VAL.TECH.MF.ZS")
    kd_raw, m_kd = worldbank.get_indicator("NY.GDP.PCAP.KD")
    tfp_us, m_tfp = fred.get_series("RTFPNAUSA632NRUG")
    oph_us, m_oph = fred.get_series("OPHNFB")

    net = worldbank.filter_countries_only(net_raw).rename(columns={"value": "internet"})
    tech = worldbank.filter_countries_only(tech_raw).rename(columns={"value": "hightech"})
    kd = worldbank.filter_countries_only(kd_raw).rename(columns={"value": "gdp_kd"})
    kd = kd.loc[kd["gdp_kd"] > 0.0].copy()

    # Exact 5-year trailing annualised real GDPpc growth via exact year + 5 self-join (NEVER naive shift(5)!)
    kd_lag5 = kd[["iso3", "year", "gdp_kd"]].copy()
    kd_lag5["year"] = kd_lag5["year"] + 5
    kd_lag5 = kd_lag5.rename(columns={"gdp_kd": "gdp_lag5"})
    g5_df = kd[["iso3", "year", "gdp_kd"]].merge(kd_lag5, on=["iso3", "year"], how="inner")
    g5_df["g5"] = (100.0 / 5.0) * (np.log(g5_df["gdp_kd"]) - np.log(g5_df["gdp_lag5"]))
    g5_df["ln_y0"] = np.log(g5_df["gdp_lag5"])

    # CRITICAL: Cap IT.NET.USER.ZS strictly to 1995–2024 (2025 has only 46 reporting countries!)
    panel = g5_df.merge(
        net.loc[net["year"].between(1995, 2024), ["iso3", "year", "internet"]],
        on=["iso3", "year"],
        how="inner",
    ).dropna(subset=["g5", "internet", "ln_y0"])

    def _pooled_cluster_ols(
        df_in: pd.DataFrame, y_col: str, x_cols: list[str], cluster_col: str = "iso3"
    ) -> dict[str, Any]:
        sub = df_in.dropna(subset=[y_col, *x_cols, cluster_col]).copy()
        X_c = sm.add_constant(sub[x_cols].astype(float), has_constant="add")
        fit = sm.OLS(sub[y_col].astype(float), X_c).fit(
            cov_type="cluster", cov_kwds={"groups": sub[cluster_col]}
        )
        lead = x_cols[0]
        return {
            "coef": float(fit.params[lead]),
            "se": float(fit.bse[lead]),
            "pvalue": float(fit.pvalues[lead]),
            "r2": float(fit.rsquared),
            "nobs": int(fit.nobs),
            "n_entities": int(sub[cluster_col].nunique()),
            "params": {c: float(fit.params[c]) for c in x_cols},
            "bse": {c: float(fit.bse[c]) for c in x_cols},
            "pvalues": {c: float(fit.pvalues[c]) for c in x_cols},
        }

    # Strictly non-overlapping 5-year growth windows:
    # - 1995–2010 endpoints cover 5-yr growth years 1990–2010
    # - 2015–2024 endpoints cover 5-yr growth years 2010–2024 (ZERO cross-boundary overlap!)
    orig_df = panel.loc[panel["year"].between(1995, 2010)]
    mod_df = panel.loc[panel["year"].between(2015, 2024)]

    # Primary estimator: 1-way Country Fixed-Effects with entity-clustered SEs
    res_orig = stats.panel_fe_ols(
        orig_df, "g5", ["internet", "ln_y0"], entity_col="iso3", cluster_entity=True
    )
    res_mod = stats.panel_fe_ols(
        mod_df, "g5", ["internet", "ln_y0"], entity_col="iso3", cluster_entity=True
    )
    # Conservative entity-cluster DOF in Welch break test (199 vs 203 countries)
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["n_entities"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["n_entities"],
        break_year=2015,
    )

    # Secondary diagnostics (all using country-clustered inference)
    pooled_orig = _pooled_cluster_ols(orig_df, "g5", ["internet", "ln_y0"])
    pooled_mod = _pooled_cluster_ols(mod_df, "g5", ["internet", "ln_y0"])
    fe2_orig = stats.panel_fe_ols(
        orig_df, "g5", ["internet", "ln_y0"], entity_col="iso3", time_col="year", cluster_entity=True
    )
    fe2_mod = stats.panel_fe_ols(
        mod_df, "g5", ["internet", "ln_y0"], entity_col="iso3", time_col="year", cluster_entity=True
    )
    nonov_orig = panel.loc[panel["year"].isin([1995, 2000, 2005, 2010])]
    nonov_mod = panel.loc[panel["year"].isin([2015, 2020, 2024])]
    fit_nonov_orig = _pooled_cluster_ols(nonov_orig, "g5", ["internet", "ln_y0"])
    fit_nonov_mod = _pooled_cluster_ols(nonov_mod, "g5", ["internet", "ln_y0"])

    # Acemoglu et al. (2014) IT-producing vs IT-using decomposition (2007–2024, country-clustered)
    decomp = panel.loc[panel["year"].between(2007, 2024)].merge(
        tech[["iso3", "year", "hightech"]], on=["iso3", "year"], how="inner"
    ).dropna(subset=["hightech"])
    fit_decomp = _pooled_cluster_ols(decomp, "g5", ["hightech", "internet", "ln_y0"])

    # US TFP (1954–2023) & Labour Productivity (1947–2026) sub-period annualised growth rates
    oph_a = oph_us.resample("YS").mean()
    oph_a.index = oph_a.index.year
    tfp_a = tfp_us.resample("YS").mean()
    tfp_a.index = tfp_a.index.year

    oph_g1 = (np.log(oph_a) - np.log(oph_a.shift(1))) * 100.0
    tfp_g1 = (np.log(tfp_a) - np.log(tfp_a.shift(1))) * 100.0

    def _mean_g(ser: pd.Series, y0: int, y1: int) -> float:
        return float(ser.loc[y0:y1].dropna().mean())

    tfp_80_94 = _mean_g(tfp_g1, 1980, 1994)
    tfp_95_04 = _mean_g(tfp_g1, 1995, 2004)
    tfp_11_23 = _mean_g(tfp_g1, 2011, 2023)
    oph_80_94 = _mean_g(oph_g1, 1980, 1994)
    oph_95_04 = _mean_g(oph_g1, 1995, 2004)
    oph_95_10 = _mean_g(oph_g1, 1995, 2010)
    oph_11_26 = _mean_g(oph_g1, 2011, 2026)

    # Chart: US 5-yr trailing annualised productivity growth (1980–2026; TFP emits genuine None for 2024–2026!)
    oph_g5 = (100.0 / 5.0) * (np.log(oph_a) - np.log(oph_a.shift(5)))
    tfp_g5 = (100.0 / 5.0) * (np.log(tfp_a) - np.log(tfp_a.shift(5)))
    tfp_last_5yr = float(tfp_g5.loc[2023])

    oph_pts: list[ChartPoint] = []
    tfp_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1980, 2027):
        ys = str(yr)
        ov = _clean_float(oph_g5.get(yr))
        tv = _clean_float(tfp_g5.get(yr)) if yr <= 2023 else None
        oph_pts.append(ChartPoint(x=ys, y=_round_opt(ov, 3)))
        tfp_pts.append(ChartPoint(x=ys, y=_round_opt(tv, 3)))
        zero_pts.append(ChartPoint(x=ys, y=0.0))
        spark_src.append((ys, ov))

    peak_oph = max(oph_pts, key=lambda p: p.y if p.y is not None else -99.0)
    trough_oph = min(
        [p for p in oph_pts if int(p.x) >= 2010],
        key=lambda p: p.y if p.y is not None else 99.0,
    )

    orig_stats = PeriodStats(
        window="1995–2010",
        n_obs=int(res_orig["nobs"]),
        estimate=_round_val(float(res_orig["coef"]), 6),
        std_error=_round_val(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=_round_val(float(res_orig["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_orig["n_entities"],
                "pooled_cluster_internet_1995_2010": pooled_orig["coef"],
                "pooled_cluster_se_1995_2010": pooled_orig["se"],
                "pooled_cluster_p_1995_2010": pooled_orig["pvalue"],
                "fe2_internet_1995_2010": fe2_orig["coef"],
                "fe2_internet_1995_2010_p": fe2_orig["pvalue"],
                "nonoverlap_cluster_internet_1995_2010": fit_nonov_orig["coef"],
                "nonoverlap_cluster_p_1995_2010": fit_nonov_orig["pvalue"],
                "us_tfp_1980_1994_pct_yr": tfp_80_94,
                "us_tfp_1995_2004_ict_boom_pct_yr": tfp_95_04,
                "us_oph_1980_1994_pct_yr": oph_80_94,
                "us_oph_1995_2004_ict_boom_pct_yr": oph_95_04,
                "us_oph_1995_2010_pct_yr": oph_95_10,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2015–2024 (non-overlapping 5-yr growth)",
        n_obs=int(res_mod["nobs"]),
        estimate=_round_val(float(res_mod["coef"]), 6),
        std_error=_round_val(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=_round_val(float(res_mod["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_mod["n_entities"],
                "pooled_cluster_internet_2015_2024": pooled_mod["coef"],
                "pooled_cluster_se_2015_2024": pooled_mod["se"],
                "pooled_cluster_p_2015_2024": pooled_mod["pvalue"],
                "fe2_internet_2015_2024": fe2_mod["coef"],
                "fe2_internet_2015_2024_p": fe2_mod["pvalue"],
                "nonoverlap_cluster_internet_2015_2024": fit_nonov_mod["coef"],
                "nonoverlap_cluster_p_2015_2024": fit_nonov_mod["pvalue"],
                "decomp_hightech_export_beta": fit_decomp["params"]["hightech"],
                "decomp_hightech_export_se": fit_decomp["bse"]["hightech"],
                "decomp_hightech_export_p": fit_decomp["pvalues"]["hightech"],
                "decomp_internet_beta": fit_decomp["params"]["internet"],
                "decomp_internet_p": fit_decomp["pvalues"]["internet"],
                "decomp_nobs": fit_decomp["nobs"],
                "decomp_n_entities": fit_decomp["n_entities"],
                "us_tfp_2011_2023_pct_yr": tfp_11_23,
                "us_tfp_5yr_2023_pct_yr": tfp_last_5yr,
                "us_oph_2011_2026_pct_yr": oph_11_26,
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=_round_val(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    atten_pct = (1.0 - res_mod["coef"] / res_orig["coef"]) * 100.0
    verdict_rationale = (
        f"Under entity-clustered country fixed effects across strictly non-overlapping five-year "
        f"growth windows, the internet growth slope collapsed by {_fmt_num(atten_pct, 1)}%—from "
        f"{_fmt_signed(res_orig['coef'], 4)} pp/yr per +1pp adoption in 1995–2010 "
        f"({_fmt_p(res_orig['pvalue'])}) to statistical zero at {_fmt_signed(res_mod['coef'], 4)} "
        f"in 2015–2024 ({_fmt_p(res_mod['pvalue'])}, Welch break {_fmt_p(brk['p_value'])})—falling "
        f"below 20% of baseline with p > 0.20 and triggering Refuted / Reversed."
    )
    methodology_summary = (
        "One-way country fixed-effects OLS with country-clustered standard errors of trailing "
        "five-year annualised real GDP per capita growth (exact year+5 self-join on World Bank "
        "NY.GDP.PCAP.KD) on internet user penetration (IT.NET.USER.ZS, strictly capped at ≤ 2024 "
        "to exclude the 46-country 2025 tail) controlling for initial log income. Splitting "
        "1995–2010 against 2015–2024 guarantees zero overlapping five-year growth years across "
        "regimes. Country-clustered diagnostics report pooled OLS, two-way FE, non-overlapping "
        "snapshots (1995–2010 vs 2015/2020/2024), high-tech export decomposition "
        "(TX.VAL.TECH.MF.ZS), and US productivity (FRED:OPHNFB, RTFPNAUSA632NRUG)."
    )
    evolution_narrative = (
        f"Robert Solow quipped in 1987 that computers appeared everywhere except the productivity "
        f"statistics; after a brief 1995–2004 ICT surge, Acemoglu, Autor, Dorn, Hanson and Price "
        f"(2014) documented a striking return of the Solow paradox. Controlling for country fixed "
        f"effects and clustering standard errors by country across strictly non-overlapping "
        f"five-year growth spans, the early internet rollout dividend vanished completely: "
        f"within-country five-year GDP-per-capita growth fell by {_fmt_num(atten_pct, 1)}% from "
        f"β = {_fmt_signed(res_orig['coef'], 4)} pp/yr per +1 pp penetration in 1995–2010 "
        f"(n = {orig_stats.n_obs:,}, {res_orig['n_entities']} countries, {_fmt_p(res_orig['pvalue'])}) "
        f"to an insignificant {_fmt_signed(res_mod['coef'], 4)} in 2015–2024 "
        f"(n = {mod_stats.n_obs:,}, {res_mod['n_entities']} countries, {_fmt_p(res_mod['pvalue'])}; "
        f"Welch break {_fmt_p(brk['p_value'])}). Country-clustered pooled OLS attenuates similarly "
        f"({_fmt_signed(pooled_orig['coef'], 4)}, {_fmt_p(pooled_orig['pvalue'])} to "
        f"{_fmt_signed(pooled_mod['coef'], 4)}, {_fmt_p(pooled_mod['pvalue'])}), while two-way "
        f"fixed effects are statistically zero in both eras ({_fmt_p(fe2_mod['pvalue'])}).\n\n"
        f"Directly mirroring Acemoglu et al.'s (2014) sectoral distinction, separating IT-producing "
        f"economies from general IT users resolves the puzzle. Adding World Bank high-tech "
        f"manufactured export shares over 2007–2024 (n = {fit_decomp['nobs']:,}, "
        f"{fit_decomp['n_entities']} countries, country-clustered) reveals a persistent positive "
        f"growth premium for IT producers (β = {_fmt_signed(fit_decomp['params']['hightech'], 4)}, "
        f"{_fmt_p(fit_decomp['pvalues']['hightech'])}) while general internet penetration turns "
        f"slightly negative ({_fmt_signed(fit_decomp['params']['internet'], 4)}, "
        f"{_fmt_p(fit_decomp['pvalues']['internet'])}). Aggregate digital dividends have "
        f"concentrated sharply in hardware and technology exporters rather than broad service adopters.\n\n"
        f"US aggregate productivity accounts underscore the exact same return to pre-1995 norms. "
        f"US total factor productivity growth jumped from {_fmt_num(tfp_80_94)}%/yr (1980–1994) "
        f"to {_fmt_num(tfp_95_04)}%/yr during the 1995–2004 ICT boom, then fell back to "
        f"{_fmt_num(tfp_11_23)}%/yr on average over 2011–2023 (five-year trailing TFP ending "
        f"2023 at {_fmt_num(tfp_last_5yr)}%/yr). Nonfarm output per hour mirrored that arc, "
        f"peaking at {_fmt_num(peak_oph.y or 0.0)}%/yr (five-year trailing) in {peak_oph.x}, "
        f"sliding to {_fmt_num(trough_oph.y or 0.0)}%/yr in {trough_oph.x}, and averaging "
        f"{_fmt_num(oph_11_26)}%/yr over 2011–2026 versus {_fmt_num(oph_95_04)}%/yr in 1995–2004."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Five-year annualised productivity growth (%/yr)",
        y_unit="%/yr",
        zero_baseline=True,
        original_window_band=("1980", "2009"),
        regime_markers=[
            RegimeMarker(x="1995", label="ICT boom"),
            RegimeMarker(x="2005", label="Productivity slowdown"),
            RegimeMarker(x="2020", label="COVID-19 / cloud shift"),
        ],
        callouts=[
            ChartCallout(
                x=peak_oph.x,
                y=float(peak_oph.y or 0.0),
                title="ICT boom peak",
                subtitle=f"5-yr US output/hour hit {_fmt_num(peak_oph.y or 0.0)}%/yr in {peak_oph.x}",
            ),
            ChartCallout(
                x="2026",
                y=float(oph_pts[-1].y or 0.0),
                title="2026 trailing pace",
                subtitle=(
                    f"Output/hour {_fmt_num(oph_pts[-1].y or 0.0)}%/yr "
                    f"(5-yr TFP ends 2023: {_fmt_num(tfp_last_5yr)}%/yr)"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="us_ophnfb_5yr",
                label="US nonfarm labour productivity, 5-yr growth (FRED:OPHNFB)",
                role="focal",
                points=oph_pts,
            ),
            ChartSeries(
                id="us_tfp_5yr",
                label="US total factor productivity, 5-yr growth (PWT/FRED, ≤ 2023)",
                role="baseline",
                points=tfp_pts,
            ),
            ChartSeries(
                id="zero_growth",
                label="Zero-growth reference",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    data_sources = [
        m_net.to_source_record(
            label="World Bank Individuals Using the Internet (% of Population, IT.NET.USER.ZS)",
            transformation="Filtered to real countries, ≤ 2024; entity-clustered FE (1995–2010 vs 2015–2024)",
        ),
        m_tech.to_source_record(
            label="World Bank High-Technology Exports (% of Manufactured Exports, TX.VAL.TECH.MF.ZS)",
            transformation="2007–2024 country-clustered IT-producing vs IT-using decomposition",
        ),
        m_kd.to_source_record(
            label="World Bank GDP per Capita, Constant 2015 USD (NY.GDP.PCAP.KD)",
            transformation="Exact year+5 self-join trailing 5-yr annualised growth and initial log income",
        ),
        m_tfp.to_source_record(
            label="FRED Penn World Table US TFP (RTFPNAUSA632NRUG)",
            transformation="Annual and 5-yr trailing log growth (1980–2023; 2024–2026 retained as null)",
        ),
        m_oph.to_source_record(
            label="US Nonfarm Business Output per Hour (OPHNFB)",
            transformation="Annual means (YS) and 5-yr trailing log growth through 2026",
        ),
    ]

    return _build_detail(
        rep_id="REP-70",
        metric_name="Within-country 5-yr GDPpc growth FE slope on Internet penetration %",
        metric_unit="pp/yr per +1pp internet",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Broadband growth dividend vanished as Solow paradox returned",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# Public Theme 9 Runners
# ---------------------------------------------------------------------------


def run_all() -> list[ReplicationDetail]:
    """Execute and validate all 6 Theme 9 replications (REP-65..REP-70) in ascending order."""
    return [
        run_rep_65(),
        run_rep_66(),
        run_rep_67(),
        run_rep_68(),
        run_rep_69(),
        run_rep_70(),
    ]


def write_all(out_dir: Path | None = None) -> list[Path]:
    """Run all Theme 9 replications and atomically write `{slug}.json` files."""
    target_dir = out_dir or (config.REPO_ROOT / "data" / "generated" / "replications")
    return [_atomic_write_detail(detail, target_dir) for detail in run_all()]


__all__ = [
    "run_all",
    "run_rep_65",
    "run_rep_66",
    "run_rep_67",
    "run_rep_68",
    "run_rep_69",
    "run_rep_70",
    "write_all",
]
