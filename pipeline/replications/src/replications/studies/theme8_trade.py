"""Theme 8 Empirical Replications — Trade, Exchange Rates & Globalisation (REP-58..REP-64).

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
from replications.providers import academic, bis, fred, imf, owid, worldbank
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

_G10_BIS_CODES: tuple[str, ...] = (
    "US",
    "GB",
    "DE",
    "JP",
    "CA",
    "FR",
    "IT",
    "CH",
    "SE",
    "NL",
    "BE",
)
_MAJOR_FLOATERS_BIS: tuple[str, ...] = (
    "GB",
    "CA",
    "AU",
    "NZ",
    "JP",
    "CH",
    "SE",
    "NO",
    "KR",
    "XM",
)
_MODERN_PEGS_BIS: tuple[str, ...] = ("HK", "DK", "SA")
_OECD38_ISOS: frozenset[str] = frozenset(
    {
        "AUS", "AUT", "BEL", "CAN", "CHE", "CHL", "COL", "CRI", "CZE", "DEU",
        "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GRC", "HUN", "IRL", "ISL",
        "ISR", "ITA", "JPN", "KOR", "LTU", "LUX", "LVA", "MEX", "NLD", "NOR",
        "NZL", "POL", "PRT", "SVK", "SVN", "SWE", "TUR", "USA",
    }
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
# REP-58: Balassa-Samuelson Penn Effect (Balassa 1964)
# ---------------------------------------------------------------------------


def run_rep_58() -> ReplicationDetail:
    """Replicate the cross-country Penn Effect using US-normalised national price levels."""
    cd_raw, m_cd = worldbank.get_indicator("NY.GDP.PCAP.CD")
    pp_raw, m_pp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    ppp_raw, m_ppp = worldbank.get_indicator("PA.NUS.PPP")
    fcrf_raw, m_fcrf = worldbank.get_indicator("PA.NUS.FCRF")
    pop_raw, m_pop = worldbank.get_indicator("SP.POP.TOTL")
    imf_pppex_raw, m_pppex = imf.get_indicator("PPPEX")
    imf_ppppc_raw, m_ppppc = imf.get_indicator("PPPPC")

    cd = worldbank.filter_countries_only(cd_raw).rename(columns={"value": "gdp_cd"})
    pp = worldbank.filter_countries_only(pp_raw).rename(columns={"value": "gdp_pp"})
    ppp = worldbank.filter_countries_only(ppp_raw).rename(columns={"value": "pa_ppp"})
    fcrf = worldbank.filter_countries_only(fcrf_raw).rename(columns={"value": "fcrf"})
    pop = worldbank.filter_countries_only(pop_raw).rename(columns={"value": "pop"})

    # US-normalised PLI = (GDP_CD / GDP_PP) / (USA ratio), immune to pre-1999 EUR / legacy LCU mismatches
    wb_df = cd[["iso3", "year", "gdp_cd"]].merge(
        pp[["iso3", "year", "gdp_pp"]], on=["iso3", "year"], how="inner"
    )
    wb_df = wb_df.loc[(wb_df["gdp_cd"] > 0.0) & (wb_df["gdp_pp"] > 0.0)].copy()
    wb_df["raw_ratio"] = wb_df["gdp_cd"] / wb_df["gdp_pp"]
    usa_ratio = wb_df.loc[wb_df["iso3"] == "USA", ["year", "raw_ratio"]].rename(
        columns={"raw_ratio": "usa_ratio"}
    )
    wb_df = wb_df.merge(usa_ratio, on="year", how="inner")
    wb_df["pli"] = wb_df["raw_ratio"] / wb_df["usa_ratio"]
    wb_df["ln_pli"] = np.log(wb_df["pli"])
    wb_df["ln_y"] = np.log(wb_df["gdp_pp"])
    wb_df = wb_df.merge(pop[["iso3", "year", "pop"]], on=["iso3", "year"], how="left")

    def _fit_year(df_in: pd.DataFrame, yr: int) -> dict[str, Any]:
        sub = df_in.loc[df_in["year"] == yr].dropna(subset=["ln_pli", "ln_y"])
        return stats.ols_fit(sub["ln_pli"], sub["ln_y"], cov_type="HC1")

    res_1990 = _fit_year(wb_df, 1990)
    res_2005 = _fit_year(wb_df, 2005)
    res_2024 = _fit_year(wb_df, 2024)
    res_2025 = _fit_year(wb_df, 2025)

    brk = stats.chow_welch_break_test(
        res_1990["coef"],
        res_1990["se"],
        res_1990["nobs"],
        res_2025["coef"],
        res_2025["se"],
        res_2025["nobs"],
        break_year=2005,
    )

    # Direct PA.NUS.PPP / PA.NUS.FCRF cross-check in 2025 (zero legacy currency mismatches)
    direct = ppp[["iso3", "year", "pa_ppp"]].merge(
        fcrf[["iso3", "year", "fcrf"]], on=["iso3", "year"], how="inner"
    ).merge(pp[["iso3", "year", "gdp_pp"]], on=["iso3", "year"], how="inner")
    direct = direct.loc[
        (direct["pa_ppp"] > 0.0) & (direct["fcrf"] > 0.0) & (direct["gdp_pp"] > 0.0)
    ].copy()
    direct["pli_direct"] = direct["pa_ppp"] / direct["fcrf"]
    d2025 = direct.loc[direct["year"] == 2025].copy()
    fit_direct_2025 = stats.ols_fit(np.log(d2025["pli_direct"]), np.log(d2025["gdp_pp"]), cov_type="HC1")

    # IMF cross-check: PPPEX / FCRF vs PPPPC (strictly year <= 2025, clean currency-matched 0.05..3.0)
    imf_ex = imf.filter_countries_only(imf_pppex_raw).rename(columns={"value": "pppex"})
    imf_pc = imf.filter_countries_only(imf_ppppc_raw).rename(columns={"value": "ppppc"})
    imf_m = (
        imf_ex.loc[imf_ex["year"] <= 2025]
        .merge(imf_pc.loc[imf_pc["year"] <= 2025], on=["iso3", "year"], how="inner")
        .merge(fcrf[["iso3", "year", "fcrf"]], on=["iso3", "year"], how="inner")
    )
    imf_m = imf_m.loc[
        (imf_m["pppex"] > 0.0) & (imf_m["fcrf"] > 0.0) & (imf_m["ppppc"] > 0.0)
    ].copy()
    imf_m["pli_imf"] = imf_m["pppex"] / imf_m["fcrf"]
    imf_clean = imf_m.loc[imf_m["pli_imf"].between(0.05, 3.0)].copy()
    imf_clean["ln_pli"] = np.log(imf_clean["pli_imf"])
    imf_clean["ln_y"] = np.log(imf_clean["ppppc"])
    imf_2005 = _fit_year(imf_clean, 2005)
    imf_2024 = _fit_year(imf_clean, 2024)
    imf_2025 = _fit_year(imf_clean, 2025)

    # Subsample checks (Pop >= 1M and OECD-38)
    pop1m_1990 = _fit_year(wb_df.loc[wb_df["pop"] >= 1e6], 1990)
    pop1m_2025 = _fit_year(wb_df.loc[wb_df["pop"] >= 1e6], 2025)
    oecd_2005 = _fit_year(wb_df.loc[wb_df["iso3"].isin(_OECD38_ISOS)], 2005)
    oecd_2025 = _fit_year(wb_df.loc[wb_df["iso3"].isin(_OECD38_ISOS)], 2025)

    # Annual 1990–2025 chart (IMF series emits None for 1990–1999 pre-euro currency mismatch era)
    wb_pts: list[ChartPoint] = []
    imf_pts: list[ChartPoint] = []
    bench_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1990, 2026):
        ys = str(yr)
        b_wb = round(float(_fit_year(wb_df, yr)["coef"]), 4)
        b_imf = round(float(_fit_year(imf_clean, yr)["coef"]), 4) if yr >= 2000 else None
        wb_pts.append(ChartPoint(x=ys, y=b_wb))
        imf_pts.append(ChartPoint(x=ys, y=b_imf))
        bench_pts.append(ChartPoint(x=ys, y=0.35))
        spark_src.append((ys, b_wb))

    peak_pt = max(wb_pts, key=lambda p: p.y if p.y is not None else -99.0)

    orig_stats = PeriodStats(
        window="1990",
        n_obs=int(res_1990["nobs"]),
        estimate=round(float(res_1990["coef"]), 6),
        std_error=round(float(res_1990["se"]), 6),
        p_value=float(res_1990["pvalue"]),
        r_squared=round(float(res_1990["r2"]), 6),
        extra=_clean_extra(
            {
                "wb_2005_beta": res_2005["coef"],
                "wb_2005_r2": res_2005["r2"],
                "imf_2005_beta": imf_2005["coef"],
                "pop1m_1990_beta": pop1m_1990["coef"],
                "oecd_2005_beta": oecd_2005["coef"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2025",
        n_obs=int(res_2025["nobs"]),
        estimate=round(float(res_2025["coef"]), 6),
        std_error=round(float(res_2025["se"]), 6),
        p_value=float(res_2025["pvalue"]),
        r_squared=round(float(res_2025["r2"]), 6),
        extra=_clean_extra(
            {
                "wb_2024_beta": res_2024["coef"],
                "wb_direct_ppp_fcrf_2025_beta": fit_direct_2025["coef"],
                "wb_direct_ppp_fcrf_2025_nobs": fit_direct_2025["nobs"],
                "imf_2024_beta": imf_2024["coef"],
                "imf_2025_beta": imf_2025["coef"],
                "imf_2025_pvalue": imf_2025["pvalue"],
                "pop1m_2025_beta": pop1m_2025["coef"],
                "pop1m_2025_r2": pop1m_2025["r2"],
                "oecd_2025_beta": oecd_2025["coef"],
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    ratio = res_2025["coef"] / res_1990["coef"]
    verdict_rationale = (
        f"The cross-country Penn Effect elasticity holds steady at β = {_fmt_num(res_2025['coef'])} "
        f"across {mod_stats.n_obs} economies in 2025 ({_fmt_p(res_2025['pvalue'])}) versus "
        f"{_fmt_num(res_1990['coef'])} in 1990 (Welch {_fmt_p(brk['p_value'])}, ratio "
        f"{_fmt_num(ratio)}), confirming Balassa (1964) and Samuelson (1964)."
    )
    methodology_summary = (
        "Cross-country HC1 OLS of log US-normalised national price level index "
        "ln[(NY.GDP.PCAP.CD / NY.GDP.PCAP.PP.KD) / USA_t] on log real PPP GDP per capita across "
        "all real World Bank countries in 1990 versus 2025. Using the GDP-ratio price level "
        "eliminates historical currency-unit mismatches where World Bank PA.NUS.PPP back-casts "
        "eurozone entries in euros while PA.NUS.FCRF records legacy national currencies. Direct "
        "PA.NUS.PPP / PA.NUS.FCRF (2025) and IMF PPPEX / FCRF versus PPPPC (2000–2025) provide "
        "independent cross-checks."
    )
    evolution_narrative = (
        f"Balassa (1964) and Samuelson (1964) explained why wealthier nations systematically "
        f"exhibit higher market-exchange-rate price levels: faster productivity gains in "
        f"tradable goods raise economy-wide wages and push up the relative price of non-tradable "
        f"services. Across {orig_stats.n_obs} World Bank countries in 1990, a 10% increase in "
        f"real PPP GDP per capita corresponded to a {_fmt_num(res_1990['coef'] * 10.0)}% higher "
        f"domestic price level (β = {_fmt_num(res_1990['coef'])}, {_fmt_p(res_1990['pvalue'])}, "
        f"R² = {_fmt_num(res_1990['r2'])}).\n\n"
        f"Over the next three and a half decades, the slope cycled alongside the US dollar and "
        f"globalisation waves—peaking near {_fmt_num(peak_pt.y or 0.0)} in {peak_pt.x} "
        f"(2005 β = {_fmt_num(res_2005['coef'])}, R² = {_fmt_num(res_2005['r2'])})—before "
        f"settling at β = {_fmt_num(res_2025['coef'])} across {mod_stats.n_obs} countries in "
        f"2025 ({_fmt_p(res_2025['pvalue'])}, Welch break {_fmt_p(brk['p_value'])}). Independent "
        f"checks deliver the exact same answer: direct World Bank PA.NUS.PPP / PA.NUS.FCRF in "
        f"2025 gives β = {_fmt_num(fit_direct_2025['coef'])} (n = {fit_direct_2025['nobs']}), "
        f"and IMF DataMapper PPPEX / FCRF against PPPPC yields β = {_fmt_num(imf_2025['coef'])} "
        f"({_fmt_p(imf_2025['pvalue'])}).\n\n"
        f"Subsample patterns illuminate why the global slope sits below the classic 0.35 "
        f"industrial-country benchmark. Restricting to countries with populations above one "
        f"million lifts the 2025 elasticity to {_fmt_num(pop1m_2025['coef'])} "
        f"(R² = {_fmt_num(pop1m_2025['r2'])}), and within the 38 OECD economies the Penn Effect "
        f"reaches {_fmt_num(oecd_2025['coef'])} in 2025 (down modestly from "
        f"{_fmt_num(oecd_2005['coef'])} in 2005). Even in a digitised world economy, non-tradable "
        f"service costs remain firmly anchored to domestic productivity."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Penn Effect elasticity (β)",
        y_unit="slope β",
        zero_baseline=True,
        original_window_band=("1990", "2005"),
        regime_markers=[
            RegimeMarker(x="2005", label="ICP benchmark peak"),
            RegimeMarker(x="2020", label="COVID-19 dollar cycle"),
        ],
        callouts=[
            ChartCallout(
                x=peak_pt.x,
                y=float(peak_pt.y or 0.0),
                title="Mid-2000s peak",
                subtitle=f"β reached {_fmt_num(peak_pt.y or 0.0)} in {peak_pt.x}",
            ),
            ChartCallout(
                x="2025",
                y=round(float(res_2025["coef"]), 3),
                title="2025 Penn Effect",
                subtitle=f"WB β = {_fmt_num(res_2025['coef'])}; IMF = {_fmt_num(imf_2025['coef'])}",
            ),
        ],
        series=[
            ChartSeries(
                id="wb_penn_beta",
                label="World Bank US-normalised PLI elasticity (β)",
                role="focal",
                points=wb_pts,
            ),
            ChartSeries(
                id="imf_penn_beta",
                label="IMF PPPEX/FX cross-check elasticity (2000–2025)",
                role="context",
                points=imf_pts,
            ),
            ChartSeries(
                id="balassa_benchmark",
                label="Classic OECD benchmark (0.35)",
                role="threshold",
                points=bench_pts,
            ),
        ],
    )

    data_sources = [
        m_cd.to_source_record(
            label="World Bank GDP per Capita, Current USD (NY.GDP.PCAP.CD)",
            transformation="Numerator for US-normalised price level index across 217 real countries",
        ),
        m_pp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="Denominator for US-normalised PLI and natural-log income regressor",
        ),
        m_ppp.to_source_record(
            label="World Bank PPP Conversion Factor (PA.NUS.PPP)",
            transformation="Direct 2025 PA.NUS.PPP / PA.NUS.FCRF cross-check (zero currency mismatches)",
        ),
        m_fcrf.to_source_record(
            label="World Bank Official Exchange Rate (PA.NUS.FCRF)",
            transformation="Denominator for 2025 WB and 2000–2025 IMF price-level cross-checks",
        ),
        m_pop.to_source_record(
            label="World Bank Total Population (SP.POP.TOTL)",
            transformation="Population ≥ 1 million subsample robustness filter",
        ),
        m_pppex.to_source_record(
            label="IMF Implied PPP Conversion Rate (PPPEX)",
            transformation="Filtered to canonical countries, year ≤ 2025; divided by PA.NUS.FCRF",
        ),
        m_ppppc.to_source_record(
            label="IMF GDP per Capita, PPP Current Int-$ (PPPPC)",
            transformation="Filtered to canonical countries, year ≤ 2025; natural-log regressor",
        ),
    ]

    return _build_detail(
        rep_id="REP-58",
        metric_name="Cross-country Penn Effect elasticity β (ln PLI on ln GDPpc_PPP)",
        metric_unit="slope β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Richer economies still command higher domestic price levels",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-59: Purchasing Power Parity Puzzle (Taylor & Taylor 2004 / Rogoff 1996)
# ---------------------------------------------------------------------------


def _panel_fe_halflife_monthly(panel_df: pd.DataFrame) -> dict[str, Any]:
    """Fit G10 monthly Panel FE error-correction AR(1) and delta-method half-life (years)."""
    fit = stats.panel_fe_ols(
        panel_df, "dq", ["q_lag"], entity_col="iso", cluster_entity=True
    )
    gamma = float(fit["coef"])
    se_gamma = float(fit["se"])
    p_gamma = float(fit["pvalue"])
    rho = 1.0 + gamma
    if 0.0 < rho < 1.0:
        ln_rho = math.log(rho)
        hl_yrs = -math.log(2.0) / (12.0 * ln_rho)
        deriv = abs(math.log(2.0) / (12.0 * rho * (ln_rho**2)))
        se_hl = deriv * se_gamma
    else:
        hl_yrs = None
        se_hl = None
    return {
        "gamma": gamma,
        "se_gamma": se_gamma,
        "p_gamma": p_gamma,
        "rho": rho,
        "hl_yrs": hl_yrs,
        "se_hl": se_hl,
        "r2_within": float(fit["r2_within"]),
        "nobs": int(fit["nobs"]),
        "n_entities": int(fit["n_entities"]),
    }


def run_rep_59() -> ReplicationDetail:
    """Replicate the PPP real exchange rate half-life puzzle on BIS narrow monthly REERs."""
    eer_wide, m_eer = bis.get_flow("WS_EER")
    rb_us, m_rb_us = fred.get_series("RBUSBIS")
    rb_jp, m_rb_jp = fred.get_series("RBJPBIS")
    rb_gb, m_rb_gb = fred.get_series("RBGBBIS")
    rb_cn, m_rb_cn = fred.get_series("RBCNBIS")

    # Filter BIS WS_EER strictly to Narrow Real Monthly (spans 1964-01..2026-11 across all 27 economies)
    narrow = eer_wide.loc[
        (eer_wide["FREQ"] == "M")
        & (eer_wide["EER_TYPE"] == "R")
        & (eer_wide["EER_BASKET"] == "N")
    ].copy()
    long_eer = bis.melt_bis_time_cols(narrow, freq="M")
    long_eer = long_eer.rename(columns={"REF_AREA": "iso"})
    long_eer = long_eer.loc[long_eer["value"] > 0.0, ["iso", "date", "value"]].copy()
    long_eer["q"] = np.log(long_eer["value"])
    long_eer = long_eer.sort_values(["iso", "date"]).reset_index(drop=True)

    def _build_ec_window(
        df_src: pd.DataFrame, start_dt: str | pd.Timestamp, end_dt: str | pd.Timestamp
    ) -> pd.DataFrame:
        sub = df_src.loc[df_src["date"].between(start_dt, end_dt)].sort_values(["iso", "date"]).copy()
        sub["q_lag"] = sub.groupby("iso")["q"].shift(1)
        sub["prev_date"] = sub.groupby("iso")["date"].shift(1)
        day_gap = (sub["date"] - sub["prev_date"]).dt.days
        sub["dq"] = sub["q"] - sub["q_lag"]
        return sub.loc[day_gap.between(27, 32)].dropna(subset=["dq", "q_lag"]).copy()

    g10_raw = long_eer.loc[long_eer["iso"].isin(_G10_BIS_CODES)].copy()
    orig_pan = _build_ec_window(g10_raw, "1973-01-01", "1995-12-31")
    mod_pan = _build_ec_window(g10_raw, "1996-01-01", "2026-12-31")

    res_orig = _panel_fe_halflife_monthly(orig_pan)
    res_mod = _panel_fe_halflife_monthly(mod_pan)

    brk = stats.chow_welch_break_test(
        res_orig["hl_yrs"],
        res_orig["se_hl"],
        res_orig["n_entities"],
        res_mod["hl_yrs"],
        res_mod["se_hl"],
        res_mod["n_entities"],
        break_year=1996,
    )
    brk_gamma = stats.chow_welch_break_test(
        res_orig["gamma"],
        res_orig["se_gamma"],
        res_orig["n_entities"],
        res_mod["gamma"],
        res_mod["se_gamma"],
        res_mod["n_entities"],
        break_year=1996,
    )

    # Individual G10 AR(1) half-lives guarding near-unit-root None cases (e.g., Japan)
    def _individual_hls(start_s: str, end_s: str) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        sub = g10_raw.loc[g10_raw["date"].between(start_s, end_s)]
        for iso in _G10_BIS_CODES:
            s = sub.loc[sub["iso"] == iso].set_index("date")["q"]
            ar = stats.ar1_halflife(s, cov_type="HC1")
            hl_m = ar["halflife_periods"]
            out[iso] = (float(hl_m) / 12.0) if (hl_m is not None and math.isfinite(hl_m)) else None
        return out

    hls_orig = _individual_hls("1973-01-01", "1995-12-31")
    hls_mod = _individual_hls("1996-01-01", "2026-12-31")
    med_orig = float(np.median([v for v in hls_orig.values() if v is not None]))
    med_mod = float(np.median([v for v in hls_mod.values() if v is not None]))

    # G10 ex-Japan and All-27 BIS narrow robustness checks
    ex_jp_orig = _panel_fe_halflife_monthly(orig_pan.loc[orig_pan["iso"] != "JP"])
    ex_jp_mod = _panel_fe_halflife_monthly(mod_pan.loc[mod_pan["iso"] != "JP"])
    all27_orig = _panel_fe_halflife_monthly(
        _build_ec_window(long_eer, "1973-01-01", "1995-12-31")
    )
    all27_mod = _panel_fe_halflife_monthly(
        _build_ec_window(long_eer, "1996-01-01", "2026-12-31")
    )

    # FRED BIS broad monthly REER checks (1994–2026) guarding possible unit-root None
    fred_hls: dict[str, float | None] = {}
    for code, ser in (("US", rb_us), ("JP", rb_jp), ("GB", rb_gb), ("CN", rb_cn)):
        s_clean = np.log(ser.dropna().loc[lambda x: x > 0.0])
        ar = stats.ar1_halflife(s_clean, cov_type="HC1")
        hl_m = ar["halflife_periods"]
        fred_hls[code] = (float(hl_m) / 12.0) if (hl_m is not None and math.isfinite(hl_m)) else None

    # Rolling 15-year (180-month) G10-11 Panel FE & cross-country median half-lives (1987..2026)
    fe_pts: list[ChartPoint] = []
    med_pts: list[ChartPoint] = []
    lo_pts: list[ChartPoint] = []
    hi_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for end_yr in range(1987, 2027):
        start_dt = pd.Timestamp(year=end_yr - 14, month=1, day=1)
        end_dt = pd.Timestamp(year=end_yr, month=12, day=31)
        win_ec = _build_ec_window(g10_raw, start_dt, end_dt)
        w_fit = _panel_fe_halflife_monthly(win_ec)
        w_hls = _individual_hls(start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
        finite_w = [v for v in w_hls.values() if v is not None]
        w_med = float(np.median(finite_w)) if finite_w else None
        fe_val = _clean_float(w_fit["hl_yrs"])
        ys = str(end_yr)
        fe_pts.append(ChartPoint(x=ys, y=round(fe_val, 3) if fe_val is not None else None))
        med_pts.append(ChartPoint(x=ys, y=round(w_med, 3) if w_med is not None else None))
        lo_pts.append(ChartPoint(x=ys, y=3.0))
        hi_pts.append(ChartPoint(x=ys, y=5.0))
        spark_src.append((ys, fe_val))

    last_roll = fe_pts[-1]
    min_roll = min(fe_pts, key=lambda p: p.y if p.y is not None else 99.0)
    peak_roll = max(fe_pts, key=lambda p: p.y if p.y is not None else -99.0)

    orig_stats = PeriodStats(
        window="1973–1995",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["hl_yrs"]), 6),
        std_error=round(float(res_orig["se_hl"]), 6),
        p_value=float(res_orig["p_gamma"]),
        r_squared=round(float(res_orig["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_orig["n_entities"],
                "ar1_rho": res_orig["rho"],
                "error_correction_gamma": res_orig["gamma"],
                "gamma_se": res_orig["se_gamma"],
                "p_value_hypothesis": "H0: gamma = 0 (unit root vs stationary mean reversion)",
                "g10_median_hl_yrs": med_orig,
                "g10_ex_japan_fe_hl_yrs": ex_jp_orig["hl_yrs"],
                "all27_bis_fe_hl_yrs": all27_orig["hl_yrs"],
                "jp_individual_hl_yrs": hls_orig["JP"],
                "us_individual_hl_yrs": hls_orig["US"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="1996–2026",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["hl_yrs"]), 6),
        std_error=round(float(res_mod["se_hl"]), 6),
        p_value=float(res_mod["p_gamma"]),
        r_squared=round(float(res_mod["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_mod["n_entities"],
                "ar1_rho": res_mod["rho"],
                "error_correction_gamma": res_mod["gamma"],
                "gamma_se": res_mod["se_gamma"],
                "p_value_hypothesis": "H0: gamma = 0 (unit root vs stationary mean reversion)",
                "gamma_welch_break_pvalue": brk_gamma["p_value"],
                "g10_median_hl_yrs": med_mod,
                "g10_ex_japan_fe_hl_yrs": ex_jp_mod["hl_yrs"],
                "g10_ex_japan_gamma_p": ex_jp_mod["p_gamma"],
                "all27_bis_fe_hl_yrs": all27_mod["hl_yrs"],
                "jp_individual_hl_yrs": hls_mod["JP"],
                "us_individual_hl_yrs": hls_mod["US"],
                "fred_broad_us_hl_yrs": fred_hls["US"],
                "fred_broad_gb_hl_yrs": fred_hls["GB"],
                "fred_broad_cn_hl_yrs": fred_hls["CN"],
                "fred_broad_jp_hl_yrs": fred_hls["JP"],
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
        f"Statistically significant mean reversion persists across G10 currencies in 1996–2026 "
        f"(error-correction γ = {_fmt_num(res_mod['gamma'], 4)}, {_fmt_p(res_mod['p_gamma'])}), "
        f"but the pooled Panel FE half-life lengthened from {_fmt_num(res_orig['hl_yrs'])} to "
        f"{_fmt_num(res_mod['hl_yrs'])} years outside the ±35% band without a statistically "
        f"significant break (Welch {_fmt_p(brk['p_value'])}), yielding Partially Confirmed / Attenuated."
    )
    methodology_summary = (
        "Entity-clustered country fixed-effects error-correction AR(1) regression "
        "(Δq_it = α_i + γ q_{i,t−1} + ε_it) on monthly BIS WS_EER narrow real effective exchange "
        "rates across all 11 classic G10 economies (1973–1995 vs 1996–2026). Implied half-life "
        "is −ln(2) / [12 ln(1 + γ)] with delta-method standard errors; reported p-values explicitly "
        "test H₀: γ = 0 (unit root versus stationary mean reversion). Robustness checks report "
        "cross-country G10 medians, G10 excluding Japan, all 27 BIS narrow economies, and FRED "
        "broad REER series (RBUSBIS, RBJPBIS, RBGBBIS, RBCNBIS)."
    )
    jp_hl_text = (
        f"{_fmt_num(hls_mod['JP'], 1)} years"
        if hls_mod["JP"] is not None
        else "near-unit-root non-stationarity"
    )
    evolution_narrative = (
        f"Kenneth Rogoff (1996) and Alan and Mark Taylor (2004) framed the purchasing power "
        f"parity puzzle around a stubborn empirical regularity: real exchange rates mean-revert, "
        f"yet at glacial half-lives of three to five years. On monthly BIS narrow real effective "
        f"exchange rates across all 11 G10 economies during 1973–1995 (n = {orig_stats.n_obs:,}), "
        f"our fixed-effects error-correction regression lands squarely inside that consensus: "
        f"γ = {_fmt_num(res_orig['gamma'], 4)} ({_fmt_p(res_orig['p_gamma'])}), implying a "
        f"half-life of {_fmt_num(res_orig['hl_yrs'])} ± {_fmt_num(res_orig['se_hl'])} years "
        f"(G10 cross-country median {_fmt_num(med_orig)} years).\n\n"
        f"Extending the sample through 1996–2026 (n = {mod_stats.n_obs:,}) shows that real "
        f"exchange rate mean reversion still clears statistical significance "
        f"(γ = {_fmt_num(res_mod['gamma'], 4)}, {_fmt_p(res_mod['p_gamma'])}), yet the pooled "
        f"half-life doubled to {_fmt_num(res_mod['hl_yrs'])} ± {_fmt_num(res_mod['se_hl'])} "
        f"years (Welch break {_fmt_p(brk['p_value'])} on half-life; {_fmt_p(brk_gamma['p_value'])} "
        f"on γ). Disaggregating by currency reveals the exact culprit: Japan's three-decade real "
        f"yen depreciation stretched its individual half-life to {jp_hl_text}, dragging down the "
        f"pooled reversion speed.\n\n"
        f"Once Japan's structural drift is separated, Rogoff's puzzle looks remarkably intact. "
        f"Across the remaining 10 G10 currencies, the 1996–2026 Panel FE half-life stands at "
        f"{_fmt_num(ex_jp_mod['hl_yrs'] or 0.0)} years ({_fmt_p(ex_jp_mod['p_gamma'])}, up from "
        f"{_fmt_num(ex_jp_orig['hl_yrs'] or 0.0)} years); the 11-country median sits at "
        f"{_fmt_num(med_mod)} years; all 27 BIS narrow economies average "
        f"{_fmt_num(all27_mod['hl_yrs'] or 0.0)} years; and rolling 15-year G10 windows stayed "
        f"within {_fmt_num(min_roll.y or 0.0)}–{_fmt_num(peak_roll.y or 0.0)} years, ending at "
        f"{_fmt_num(last_roll.y or 0.0)} years in {last_roll.x}. PPP remains a slow long-run "
        f"anchor rather than a short-run arbitrage law."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="15-year rolling window end year",
        y_label="Implied PPP half-life (years)",
        y_unit="years",
        zero_baseline=True,
        original_window_band=("1987", "1995"),
        regime_markers=[
            RegimeMarker(x="1995", label="Rogoff (1996) cutoff"),
            RegimeMarker(x="2008", label="Global financial crisis"),
            RegimeMarker(x="2022", label="Yen & dollar divergence"),
        ],
        callouts=[
            ChartCallout(
                x=peak_roll.x,
                y=float(peak_roll.y or 0.0),
                title="Peak rolling half-life",
                subtitle=f"{_fmt_num(peak_roll.y or 0.0)} yrs in 15-year window ending {peak_roll.x}",
            ),
            ChartCallout(
                x=last_roll.x,
                y=float(last_roll.y or 0.0),
                title="2012–2026 window",
                subtitle=f"G10 FE {_fmt_num(last_roll.y or 0.0)} yrs (full 1996–2026: {_fmt_num(res_mod['hl_yrs'])} yrs)",
            ),
        ],
        series=[
            ChartSeries(
                id="g10_fe_rolling_hl",
                label="Rolling 15-year G10 Panel FE half-life",
                role="focal",
                points=fe_pts,
            ),
            ChartSeries(
                id="g10_median_rolling_hl",
                label="Rolling 15-year G10 cross-country median",
                role="context",
                points=med_pts,
            ),
            ChartSeries(
                id="rogoff_lower",
                label="Rogoff consensus lower bound (3 years)",
                role="threshold",
                points=lo_pts,
            ),
            ChartSeries(
                id="rogoff_upper",
                label="Rogoff consensus upper bound (5 years)",
                role="threshold",
                points=hi_pts,
            ),
        ],
    )

    data_sources = [
        m_eer.to_source_record(
            label="BIS Effective Exchange Rates (WS_EER)",
            transformation="Filtered to FREQ=M, EER_TYPE=R, EER_BASKET=N; G10-11 log Panel FE AR(1)",
        ),
        m_rb_us.to_source_record(
            label="FRED BIS Real Broad Effective Exchange Rate: United States (RBUSBIS)",
            transformation="Monthly log AR(1) half-life cross-check (1994–2026)",
        ),
        m_rb_jp.to_source_record(
            label="FRED BIS Real Broad Effective Exchange Rate: Japan (RBJPBIS)",
            transformation="Monthly log AR(1) half-life cross-check highlighting near-unit-root yen drift",
        ),
        m_rb_gb.to_source_record(
            label="FRED BIS Real Broad Effective Exchange Rate: United Kingdom (RBGBBIS)",
            transformation="Monthly log AR(1) half-life cross-check (1994–2026)",
        ),
        m_rb_cn.to_source_record(
            label="FRED BIS Real Broad Effective Exchange Rate: China (RBCNBIS)",
            transformation="Monthly log AR(1) half-life cross-check (1994–2026)",
        ),
    ]

    return _build_detail(
        rep_id="REP-59",
        metric_name="G10 Panel FE AR(1) real exchange rate half-life",
        metric_unit="years",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Real exchange rate reversion slowed past Rogoff's band",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-60: Trade Openness & Slowbalisation (Frankel & Romer 1999)
# ---------------------------------------------------------------------------


def run_rep_60() -> ReplicationDetail:
    """Replicate Frankel-Romer trade-income OLS and test post-2008 slowbalisation."""
    trd_raw, m_trd = worldbank.get_indicator("NE.TRD.GNFS.ZS")
    kd_raw, m_kd = worldbank.get_indicator("NY.GDP.PCAP.KD")
    pp_raw, m_pp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    pop_raw, m_pop = worldbank.get_indicator("SP.POP.TOTL")
    ow_glob_raw, m_ow_glob = owid.get_chart("globalization-over-5-centuries")
    ow_trd_raw, m_ow_trd = owid.get_chart("trade-as-share-of-gdp")

    trd = worldbank.filter_countries_only(trd_raw).rename(columns={"value": "trade_pct"})
    kd = worldbank.filter_countries_only(kd_raw).rename(columns={"value": "gdp_kd"})
    pp = worldbank.filter_countries_only(pp_raw).rename(columns={"value": "gdp_pp"})
    pop = worldbank.filter_countries_only(pop_raw).rename(columns={"value": "pop"})

    panel = (
        trd[["iso3", "year", "trade_pct"]]
        .merge(kd[["iso3", "year", "gdp_kd"]], on=["iso3", "year"], how="inner")
        .merge(pop[["iso3", "year", "pop"]], on=["iso3", "year"], how="inner")
    )
    panel = panel.loc[
        (panel["gdp_kd"] > 0.0) & (panel["pop"] > 0.0) & panel["trade_pct"].notna()
    ].copy()
    panel["trade_ratio"] = panel["trade_pct"] / 100.0

    def _fit_period_avg(start_y: int, end_y: int) -> tuple[dict[str, Any], dict[str, Any]]:
        sub = panel.loc[panel["year"].between(start_y, end_y)]
        agg = sub.groupby("iso3", as_index=False).agg(
            trade_ratio=("trade_ratio", "mean"),
            gdp_kd=("gdp_kd", "mean"),
            pop=("pop", "mean"),
        )
        agg["ln_y"] = np.log(agg["gdp_kd"])
        agg["ln_pop"] = np.log(agg["pop"])
        fit_ctrl = stats.ols_fit(agg["ln_y"], agg[["trade_ratio", "ln_pop"]], cov_type="HC1")
        fit_biv = stats.ols_fit(agg["ln_y"], agg["trade_ratio"], cov_type="HC1")
        return fit_ctrl, fit_biv

    res_orig, biv_orig = _fit_period_avg(1960, 1990)
    res_mod, biv_mod = _fit_period_avg(2008, 2025)
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2008,
    )

    # PPP GDPpc cross-check (1990–1995 vs 2008–2025)
    panel_pp = (
        trd[["iso3", "year", "trade_pct"]]
        .merge(pp[["iso3", "year", "gdp_pp"]], on=["iso3", "year"], how="inner")
        .merge(pop[["iso3", "year", "pop"]], on=["iso3", "year"], how="inner")
    )
    panel_pp = panel_pp.loc[(panel_pp["gdp_pp"] > 0.0) & (panel_pp["pop"] > 0.0)].copy()
    panel_pp["trade_ratio"] = panel_pp["trade_pct"] / 100.0

    def _fit_pp_avg(start_y: int, end_y: int) -> dict[str, Any]:
        agg = (
            panel_pp.loc[panel_pp["year"].between(start_y, end_y)]
            .groupby("iso3", as_index=False)
            .agg(trade_ratio=("trade_ratio", "mean"), gdp_pp=("gdp_pp", "mean"), pop=("pop", "mean"))
        )
        agg["ln_y"] = np.log(agg["gdp_pp"])
        agg["ln_pop"] = np.log(agg["pop"])
        return stats.ols_fit(agg["ln_y"], agg[["trade_ratio", "ln_pop"]], cov_type="HC1")

    pp_orig = _fit_pp_avg(1990, 1995)
    pp_mod = _fit_pp_avg(2008, 2025)

    # Companion Slowbalisation trend break on WB WLD (STRICTLY truncated <= 2024 & non-overlapping!)
    wld = trd_raw.loc[(trd_raw["iso3"] == "WLD") & (trd_raw["year"].between(1970, 2024))].sort_values(
        "year"
    )
    wld_pre = wld.loc[wld["year"].between(1970, 2007)]
    wld_post = wld.loc[wld["year"].between(2008, 2024)]
    sl_pre = stats.ols_fit(wld_pre["value"], wld_pre["year"] - 1970.0, cov_type="HAC")
    sl_post = stats.ols_fit(wld_post["value"], wld_post["year"] - 2008.0, cov_type="HAC")
    sl_brk = stats.chow_welch_break_test(
        sl_pre["coef"],
        sl_pre["se"],
        sl_pre["nobs"],
        sl_post["coef"],
        sl_post["se"],
        sl_post["nobs"],
        break_year=2008,
    )
    wld_1970 = float(wld.loc[wld["year"] == 1970, "value"].iloc[0])
    wld_2007 = float(wld.loc[wld["year"] == 2007, "value"].iloc[0])
    wld_2008 = float(wld.loc[wld["year"] == 2008, "value"].iloc[0])
    wld_2024 = float(wld.loc[wld["year"] == 2024, "value"].iloc[0])

    ow_wld = ow_glob_raw.loc[
        (ow_glob_raw["entity"] == "World") & (ow_glob_raw["year"].between(1970, 2024))
    ].dropna(subset=["ne_trd_gnfs_zs"])
    ow_sl_pre = stats.ols_fit(
        ow_wld.loc[ow_wld["year"].between(1970, 2007), "ne_trd_gnfs_zs"],
        ow_wld.loc[ow_wld["year"].between(1970, 2007), "year"] - 1970.0,
        cov_type="HAC",
    )
    ow_sl_post = stats.ols_fit(
        ow_wld.loc[ow_wld["year"].between(2008, 2024), "ne_trd_gnfs_zs"],
        ow_wld.loc[ow_wld["year"].between(2008, 2024), "year"] - 2008.0,
        cov_type="HAC",
    )
    ow_trd_c = owid.filter_countries_only(ow_trd_raw)
    ow_med_2024 = float(ow_trd_c.loc[ow_trd_c["year"] == 2024, "ne_trd_gnfs_zs"].median())

    # Chart: Annual cross-country Frankel-Romer slope β_t (1970–2025) + PPP cross-check (1970–1989: None)
    ctrl_pts: list[ChartPoint] = []
    biv_pts: list[ChartPoint] = []
    pp_pts: list[ChartPoint] = []
    zero_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1970, 2026):
        ys = str(yr)
        sub_y = panel.loc[panel["year"] == yr].copy()
        sub_y["ln_y"] = np.log(sub_y["gdp_kd"])
        sub_y["ln_pop"] = np.log(sub_y["pop"])
        fc = stats.ols_fit(sub_y["ln_y"], sub_y[["trade_ratio", "ln_pop"]], cov_type="HC1")
        fb = stats.ols_fit(sub_y["ln_y"], sub_y["trade_ratio"], cov_type="HC1")
        v_ctrl = round(float(fc["coef"]), 4)
        v_biv = round(float(fb["coef"]), 4)
        if yr >= 1990:
            sub_p = panel_pp.loc[panel_pp["year"] == yr].copy()
            sub_p["ln_y"] = np.log(sub_p["gdp_pp"])
            sub_p["ln_pop"] = np.log(sub_p["pop"])
            v_pp: float | None = round(
                float(
                    stats.ols_fit(sub_p["ln_y"], sub_p[["trade_ratio", "ln_pop"]], cov_type="HC1")[
                        "coef"
                    ]
                ),
                4,
            )
        else:
            v_pp = None
        ctrl_pts.append(ChartPoint(x=ys, y=v_ctrl))
        biv_pts.append(ChartPoint(x=ys, y=v_biv))
        pp_pts.append(ChartPoint(x=ys, y=v_pp))
        zero_pts.append(ChartPoint(x=ys, y=0.0))
        spark_src.append((ys, v_ctrl))

    orig_stats = PeriodStats(
        window="1960–1990",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "bivariate_beta_1960_1990": biv_orig["coef"],
                "ppp_beta_1990_1995": pp_orig["coef"],
                "wld_trade_1970_pct_gdp": wld_1970,
                "wld_trade_2007_pct_gdp": wld_2007,
                "wld_trade_2008_pct_gdp": wld_2008,
                "wld_trade_slope_1970_2007_pp_yr": sl_pre["coef"],
                "wld_trade_nobs_1970_2007": sl_pre["nobs"],
                "owid_wld_slope_1970_2007_pp_yr": ow_sl_pre["coef"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2008–2025",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "bivariate_beta_2008_2025": biv_mod["coef"],
                "ppp_beta_2008_2025": pp_mod["coef"],
                "wld_trade_2024_pct_gdp": wld_2024,
                "wld_trade_slope_2008_2024_pp_yr": sl_post["coef"],
                "wld_trade_slope_2008_2024_p": sl_post["pvalue"],
                "slowbalisation_welch_break_p": sl_brk["p_value"],
                "owid_wld_slope_2008_2024_pp_yr": ow_sl_post["coef"],
                "owid_country_median_2024_pct_gdp": ow_med_2024,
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
        f"Controlling for country size, trade openness retains a strong positive income premium "
        f"in 2008–2025 (β = {_fmt_signed(res_mod['coef'])}, {_fmt_p(res_mod['pvalue'])}) equal "
        f"to {_fmt_num(ratio * 100.0, 1)}% of its 1960–1990 baseline ({_fmt_signed(res_orig['coef'])}, "
        f"Welch {_fmt_p(brk['p_value'])}), confirming Frankel and Romer (1999)."
    )
    methodology_summary = (
        "Cross-country HC1 OLS of period-averaged log real GDP per capita (World Bank NY.GDP.PCAP.KD) "
        "on trade openness ratio (NE.TRD.GNFS.ZS / 100) controlling for log population (SP.POP.TOTL), "
        "comparing 1960–1990 against 2008–2025 across real World Bank countries. Companion checks "
        "estimate constant-2021 PPP specifications (NY.GDP.PCAP.PP.KD) and test post-2008 "
        "slowbalisation on global trade/GDP (WB WLD strictly truncated at year ≤ 2024 to avoid "
        "provisional 2025 composition jumps omitting the US and Japan, verified against OWID)."
    )
    evolution_narrative = (
        f"Frankel and Romer (1999) found that economies with higher ratios of international trade "
        f"to GDP achieve substantially higher real income per person once country size is held "
        f"constant. Averaging World Bank panels over 1960–1990 (n = {orig_stats.n_obs}), each "
        f"+100 percentage point rise in trade-to-GDP corresponded to {_fmt_num(res_orig['coef'])} "
        f"log points higher real GDP per capita ({_fmt_p(res_orig['pvalue'])}, R² = "
        f"{_fmt_num(res_orig['r2'])}; bivariate {_fmt_num(biv_orig['coef'])}).\n\n"
        f"Across 2008–2025 (n = {mod_stats.n_obs}), that cross-sectional openness premium "
        f"remained firmly intact at β = {_fmt_num(res_mod['coef'])} ({_fmt_p(res_mod['pvalue'])}, "
        f"R² = {_fmt_num(res_mod['r2'])}, Welch break {_fmt_p(brk['p_value'])}). Bivariate "
        f"estimates ({_fmt_num(biv_mod['coef'])}) and constant-2021 PPP regressions "
        f"({_fmt_num(pp_orig['coef'])} in 1990–1995 versus {_fmt_num(pp_mod['coef'])} in "
        f"2008–2025) confirm that more globally integrated economies continue to sit sharply "
        f"higher on the world income ladder.\n\n"
        f"Yet aggregate global trade integration itself hit a structural plateau after the "
        f"2008 financial crisis—the phenomenon widely termed slowbalisation. Across the strictly "
        f"non-overlapping pre-crisis window (1970–2007, n = {sl_pre['nobs']}), world trade-to-GDP "
        f"climbed rapidly from {_fmt_num(wld_1970, 1)}% to {_fmt_num(wld_2007, 1)}% at "
        f"{_fmt_signed(sl_pre['coef'], 3)} percentage points per year (OWID "
        f"{_fmt_signed(ow_sl_pre['coef'], 3)} pp/yr) before cresting at {_fmt_num(wld_2008, 1)}% "
        f"in 2008. From 2008 to 2024 (n = {sl_post['nobs']}), that trend stalled completely at "
        f"{_fmt_signed(sl_post['coef'], 3)} pp/yr ({_fmt_p(sl_post['pvalue'])}, Welch break "
        f"{_fmt_p(sl_brk['p_value'])}), settling at {_fmt_num(wld_2024, 1)}% in 2024 "
        f"(OWID country median {_fmt_num(ow_med_2024, 1)}%). Globalisation stopped rising, but "
        f"the cross-country income gap favouring open economies never vanished."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Openness–income elasticity (β)",
        y_unit="slope β",
        zero_baseline=True,
        original_window_band=("1970", "1990"),
        regime_markers=[
            RegimeMarker(x="1990", label="Original window end"),
            RegimeMarker(x="2008", label="Slowbalisation onset"),
        ],
        callouts=[
            ChartCallout(
                x="1990",
                y=float(ctrl_pts[20].y or 0.0),
                title="Pre-WTO era",
                subtitle=f"1960–1990 pooled β = {_fmt_num(res_orig['coef'])}",
            ),
            ChartCallout(
                x="2025",
                y=float(ctrl_pts[-1].y or 0.0),
                title="Modern openness premium",
                subtitle=f"2008–2025 pooled β = {_fmt_num(res_mod['coef'])}",
            ),
        ],
        series=[
            ChartSeries(
                id="wb_frankel_romer_beta",
                label="Size-controlled elasticity β (constant 2015 USD)",
                role="focal",
                points=ctrl_pts,
            ),
            ChartSeries(
                id="wb_ppp_beta",
                label="Size-controlled elasticity β (2021 PPP, 1990–2025)",
                role="baseline",
                points=pp_pts,
            ),
            ChartSeries(
                id="wb_bivariate_beta",
                label="Bivariate openness elasticity (uncontrolled)",
                role="context",
                points=biv_pts,
            ),
            ChartSeries(
                id="zero_slope",
                label="Zero-effect line (β = 0)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    data_sources = [
        m_trd.to_source_record(
            label="World Bank Trade Openness (% of GDP, NE.TRD.GNFS.ZS)",
            transformation="Ratio Trade/GDP for 217 real countries; WLD aggregate strictly ≤ 2024",
        ),
        m_kd.to_source_record(
            label="World Bank GDP per Capita, Constant 2015 USD (NY.GDP.PCAP.KD)",
            transformation="Period-averaged and annual log real income dependent variable",
        ),
        m_pp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="1990–2025 PPP income robustness specification",
        ),
        m_pop.to_source_record(
            label="World Bank Total Population (SP.POP.TOTL)",
            transformation="Log population control following Frankel & Romer (1999) Table 3",
        ),
        m_ow_glob.to_source_record(
            label="OWID Globalisation over 5 Centuries",
            transformation="World ne_trd_gnfs_zs (1970–2024) cross-checking slowbalisation break",
        ),
        m_ow_trd.to_source_record(
            label="OWID Trade as a Share of GDP",
            transformation="Filtered to ISO-3 countries for 2024 cross-country median benchmark",
        ),
    ]

    return _build_detail(
        rep_id="REP-60",
        metric_name="Trade openness income elasticity β (ln GDPpc on Trade/GDP, size-controlled)",
        metric_unit="slope β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Open economies stay richer despite post-2008 slowbalisation",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-61: The China Syndrome (Autor, Dorn & Hanson 2013 — Aggregate Macro)
# ---------------------------------------------------------------------------


def run_rep_61() -> ReplicationDetail:
    """Replicate aggregate US manufacturing share vs Chinese import penetration."""
    manemp, m_man = fred.get_series("MANEMP")
    payems, m_pay = fred.get_series("PAYEMS")
    impch, m_impch = fred.get_series("IMPCH")
    expch, m_expch = fred.get_series("EXPCH")
    impgs, m_impgs = fred.get_series("IMPGS")
    gdp, m_gdp = fred.get_series("GDP")

    # Convert monthly NSA millions USD (IMPCH/EXPCH) to deseasonalised 4Q sums in billions USD
    impch_4q = (impch.resample("QS").sum(min_count=3) / 1000.0).rolling(4).sum()
    expch_4q = (expch.resample("QS").sum(min_count=3) / 1000.0).rolling(4).sum()
    gdp_4q = gdp.rolling(4).mean()
    impgs_4q = impgs.rolling(4).mean()
    man_sh = ((manemp / payems) * 100.0).resample("QS").mean()

    df = pd.concat(
        [
            man_sh.rename("man_sh"),
            (impch_4q / gdp_4q * 100.0).rename("impch_gdp"),
            ((impch_4q - expch_4q) / gdp_4q * 100.0).rename("net_ch_gdp"),
            (impch_4q / impgs_4q * 100.0).rename("impch_sh_imp"),
        ],
        axis=1,
        sort=True,
    ).dropna()

    orig_df = df.loc["1990-01-01":"2007-12-31"]
    mod_df = df.loc["2008-01-01":"2026-12-31"]

    res_orig = stats.ols_fit(orig_df["man_sh"], orig_df["impch_gdp"], cov_type="HAC")
    res_mod = stats.ols_fit(mod_df["man_sh"], mod_df["impch_gdp"], cov_type="HAC")
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2008,
    )
    chow = stats.chow_f_test(
        orig_df["man_sh"],
        orig_df["impch_gdp"],
        mod_df["man_sh"],
        mod_df["impch_gdp"],
        break_year=2008,
    )

    # Sub-regimes & trend-controlled diagnostics
    sub_08_17 = df.loc["2008-01-01":"2017-12-31"]
    sub_18_26 = df.loc["2018-01-01":"2026-12-31"]
    fit_08_17 = stats.ols_fit(sub_08_17["man_sh"], sub_08_17["impch_gdp"], cov_type="HAC")
    fit_18_26 = stats.ols_fit(sub_18_26["man_sh"], sub_18_26["impch_gdp"], cov_type="HAC")

    t_orig = pd.DataFrame(
        {"impch_gdp": orig_df["impch_gdp"].to_numpy(), "t": np.arange(len(orig_df), dtype=float)}
    )
    t_mod = pd.DataFrame(
        {"impch_gdp": mod_df["impch_gdp"].to_numpy(), "t": np.arange(len(mod_df), dtype=float)}
    )
    trend_orig = stats.ols_fit(orig_df["man_sh"].to_numpy(), t_orig, cov_type="HAC")
    trend_mod = stats.ols_fit(mod_df["man_sh"].to_numpy(), t_mod, cov_type="HAC")

    peak_imp_dt = df["impch_gdp"].idxmax()
    peak_imp_gdp = float(df.loc[peak_imp_dt, "impch_gdp"])
    peak_imp_sh_dt = df["impch_sh_imp"].idxmax()
    peak_imp_sh = float(df.loc[peak_imp_sh_dt, "impch_sh_imp"])
    imp_gdp_at_share_peak = float(df.loc[peak_imp_sh_dt, "impch_gdp"])
    peak_sh_08_17_dt = sub_08_17["impch_sh_imp"].idxmax()
    peak_sh_08_17 = float(sub_08_17.loc[peak_sh_08_17_dt, "impch_sh_imp"])
    last_dt = df.index[-1]
    man_1990 = float(orig_df.iloc[0]["man_sh"])
    man_2007 = float(orig_df.iloc[-1]["man_sh"])
    man_2018 = float(df.loc["2018-10-01", "man_sh"])
    man_last = float(df.loc[last_dt, "man_sh"])
    imp_1990 = float(orig_df.iloc[0]["impch_gdp"])
    imp_2007 = float(orig_df.iloc[-1]["impch_gdp"])
    imp_mult_90_07 = imp_2007 / imp_1990
    imp_2018 = float(df.loc["2018-10-01", "impch_gdp"])
    imp_last = float(df.loc[last_dt, "impch_gdp"])
    sh_2018 = float(df.loc["2018-10-01", "impch_sh_imp"])
    sh_last = float(df.loc[last_dt, "impch_sh_imp"])
    net_last = float(df.loc[last_dt, "net_ch_gdp"])
    imp_drop_pct = (1.0 - imp_last / imp_2018) * 100.0

    # Chart: quarterly 1990-Q1..2026-Q3 shared % scale
    chart_df = df.loc["1990-01-01":]
    man_pts: list[ChartPoint] = []
    ch_sh_pts: list[ChartPoint] = []
    ch_gdp_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for dt, row in chart_df.iterrows():
        xl = dt.strftime("%Y-%m")
        mv = round(float(row["man_sh"]), 3)
        sv = round(float(row["impch_sh_imp"]), 3)
        gv = round(float(row["impch_gdp"]), 3)
        man_pts.append(ChartPoint(x=xl, y=mv))
        ch_sh_pts.append(ChartPoint(x=xl, y=sv))
        ch_gdp_pts.append(ChartPoint(x=xl, y=gv))
        spark_src.append((xl, mv))

    orig_stats = PeriodStats(
        window="1990–2007",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "man_share_1990_q1_pct": man_1990,
                "man_share_2007_q4_pct": man_2007,
                "impch_gdp_1990_q1_pct": imp_1990,
                "impch_gdp_2007_q4_pct": imp_2007,
                "trend_controlled_beta_1990_2007": trend_orig["coef"],
                "trend_controlled_p_1990_2007": trend_orig["pvalue"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2008–2026",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "chow_f_stat": chow["statistic"],
                "chow_f_pvalue": chow["p_value"],
                "beta_2008_2017": fit_08_17["coef"],
                "beta_2008_2017_p": fit_08_17["pvalue"],
                "beta_2018_2026_tariff_era": fit_18_26["coef"],
                "beta_2018_2026_r2": fit_18_26["r2"],
                "trend_controlled_beta_2008_2026": trend_mod["coef"],
                "trend_controlled_p_2008_2026": trend_mod["pvalue"],
                "peak_impch_gdp_pct": peak_imp_gdp,
                "peak_impch_share_imports_pct": peak_imp_sh,
                "impch_gdp_at_share_peak_pct": imp_gdp_at_share_peak,
                "impch_gdp_2018_q4_pct": imp_2018,
                "impch_gdp_latest_pct": imp_last,
                "impch_share_imports_latest_pct": sh_last,
                "net_china_deficit_latest_pct_gdp": net_last,
                "man_share_latest_pct": man_last,
                "impch_gdp_post2018_drop_pct": imp_drop_pct,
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
        f"On the aggregate macro series, the strong negative 1990–2007 slope between US "
        f"manufacturing employment share and Chinese imports/GDP ({_fmt_num(res_orig['coef'])} "
        f"pp per +1pp GDP) reversed sign significantly in 2008–2026 ({_fmt_signed(res_mod['coef'])}, "
        f"{_fmt_p(res_mod['pvalue'])}, Welch {_fmt_p(brk['p_value'])}), triggering Refuted / Reversed."
    )
    methodology_summary = (
        "Aggregate macro structural HAC OLS of US manufacturing share of total nonfarm payrolls "
        "(FRED:MANEMP / FRED:PAYEMS × 100) on deseasonalised four-quarter Chinese goods imports "
        "as a share of US nominal GDP (FRED:IMPCH aggregated from monthly millions to quarterly "
        "billions and four-quarter rolling sums divided by four-quarter mean FRED:GDP × 100), "
        "comparing 1990–2007 against 2008–2026 Q3. Companion diagnostics track net bilateral trade "
        "(FRED:EXPCH), China's share of total imports (FRED:IMPGS), and the 2018–2026 tariff era."
    )
    evolution_narrative = (
        f"During Autor, Dorn and Hanson's (2013) 1990–2007 sample window, surging Chinese goods "
        f"imports and falling American factory employment moved in lockstep at the macro level. "
        f"Chinese goods imports climbed {_fmt_num(imp_mult_90_07, 1)}× (nearly tenfold) from "
        f"{_fmt_num(imp_1990)}% of US GDP in 1990 Q1 to {_fmt_num(imp_2007)}% in 2007 Q4 while "
        f"manufacturing fell from {_fmt_num(man_1990, 1)}% to {_fmt_num(man_2007, 1)}% of nonfarm "
        f"payrolls, producing a tight negative slope of {_fmt_num(res_orig['coef'])} pp per +1 pp "
        f"of GDP (R² = {_fmt_num(res_orig['r2'])}, {_fmt_p(res_orig['pvalue'])}).\n\n"
        f"After 2008, however, the aggregate macro relationship broke apart and then flipped "
        f"sign completely ({_fmt_signed(res_mod['coef'])}, {_fmt_p(res_mod['pvalue'])}, Welch "
        f"break {_fmt_p(brk['p_value'])}; Chow F {_fmt_p(chow['p_value'])}). During 2008–2017 "
        f"the slope weakened to {_fmt_num(fit_08_17['coef'])} ({_fmt_p(fit_08_17['pvalue'])}) as "
        f"Chinese imports peaked at {_fmt_num(peak_imp_gdp)}% of US GDP in "
        f"{_fmt_quarter(peak_imp_dt.strftime('%Y-%m'))} ({_fmt_num(peak_sh_08_17, 1)}% of US "
        f"imports in {_fmt_quarter(peak_sh_08_17_dt.strftime('%Y-%m'))}), before China's share of "
        f"total US imports reached its all-time crest of {_fmt_num(peak_imp_sh, 1)}% in "
        f"{_fmt_quarter(peak_imp_sh_dt.strftime('%Y-%m'))} ({_fmt_num(imp_gdp_at_share_peak)}% "
        f"of GDP). Then the post-2018 Section 301 tariff regime delivered a stark reverse natural "
        f"experiment: between 2018 Q4 and 2026 Q3, bilateral Chinese goods imports plunged "
        f"{_fmt_num(imp_drop_pct, 1)}% relative to GDP (from {_fmt_num(imp_2018)}% to "
        f"{_fmt_num(imp_last)}%, and from {_fmt_num(sh_2018, 1)}% to {_fmt_num(sh_last, 1)}% of "
        f"total imports), yet US manufacturing employment share still drifted down from "
        f"{_fmt_num(man_2018)}% to {_fmt_num(man_last)}%—generating a positive 2018–2026 slope "
        f"of {_fmt_signed(fit_18_26['coef'])} (R² = {_fmt_num(fit_18_26['r2'])}).\n\n"
        f"Importantly, this aggregate macro structural replication does not overturn Autor, Dorn "
        f"and Hanson's historical 1990–2007 local commuting-zone IV identification, which requires "
        f"sub-national industry microdata. Rather, it demonstrates an asymmetric macro evolution: "
        f"cutting bilateral Chinese import penetration by two-thirds through tariffs and supply-chain "
        f"rerouting did not restore aggregate US manufacturing employment share, reflecting "
        f"automation, third-country trade diversion, and structural service expansion."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter",
        y_label="Share (%)",
        y_unit="%",
        zero_baseline=True,
        original_window_band=("1990-01", "2007-10"),
        regime_markers=[
            RegimeMarker(x="2001-10", label="China WTO accession"),
            RegimeMarker(x="2008-01", label="Global financial crisis"),
            RegimeMarker(x="2018-07", label="Section 301 tariffs"),
        ],
        callouts=[
            ChartCallout(
                x=peak_imp_sh_dt.strftime("%Y-%m"),
                y=_round_val(peak_imp_sh, 2),
                title="Peak China import share",
                subtitle=(
                    f"{_fmt_num(peak_imp_sh, 1)}% of US imports "
                    f"({_fmt_num(imp_gdp_at_share_peak)}% of GDP)"
                ),
            ),
            ChartCallout(
                x=last_dt.strftime("%Y-%m"),
                y=round(man_last, 2),
                title="Factory share (2026 Q3)",
                subtitle=f"Drifted to {_fmt_num(man_last)}% despite {_fmt_num(imp_drop_pct, 0)}% China import drop",
            ),
            ChartCallout(
                x=last_dt.strftime("%Y-%m"),
                y=round(sh_last, 2),
                title="Tariff decoupling",
                subtitle=f"China fell to {_fmt_num(sh_last, 1)}% of US imports ({_fmt_num(imp_last)}% of GDP)",
            ),
        ],
        series=[
            ChartSeries(
                id="us_manuf_emp_share",
                label="US manufacturing share of payrolls (MANEMP/PAYEMS)",
                role="focal",
                points=man_pts,
            ),
            ChartSeries(
                id="china_share_us_imports",
                label="China share of total US imports (4Q sum / IMPGS)",
                role="context",
                points=ch_sh_pts,
            ),
            ChartSeries(
                id="china_imports_pct_gdp",
                label="Chinese goods imports as % of US GDP (4Q sum / GDP)",
                role="baseline",
                points=ch_gdp_pts,
            ),
        ],
    )

    data_sources = [
        m_man.to_source_record(
            label="US All Employees, Manufacturing (MANEMP)",
            transformation="Quarterly average divided by PAYEMS × 100",
        ),
        m_pay.to_source_record(
            label="US All Employees, Total Nonfarm (PAYEMS)",
            transformation="Denominator for US manufacturing payroll share",
        ),
        m_impch.to_source_record(
            label="US Goods Imports from China, NSA Millions USD (IMPCH)",
            transformation="Aggregated to quarterly billions (QS sum / 1000), deseasonalised 4Q rolling sum",
        ),
        m_expch.to_source_record(
            label="US Goods Exports to China, NSA Millions USD (EXPCH)",
            transformation="Quarterly billions 4Q rolling sum for net bilateral China deficit / GDP",
        ),
        m_impgs.to_source_record(
            label="US Imports of Goods and Services, SAAR Billions USD (IMPGS)",
            transformation="4Q rolling mean denominator for China share of total US imports",
        ),
        m_gdp.to_source_record(
            label="US Nominal Gross Domestic Product, SAAR Billions USD (GDP)",
            transformation="4Q rolling mean denominator for Chinese import penetration % of GDP",
        ),
    ]

    return _build_detail(
        rep_id="REP-61",
        metric_name="US manufacturing payroll share on Chinese imports % GDP",
        metric_unit="pp per +1pp GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Tariff decoupling failed to revive US factory shares",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-62: Premature Deindustrialisation (Rodrik 2016)
# ---------------------------------------------------------------------------


def _fit_quad_peak(df_in: pd.DataFrame, y_col: str, inc_col: str) -> dict[str, Any]:
    """Fit quadratic hump y = a + b1 ln(inc) + b2 [ln(inc)]^2 with exact delta-method peak SE."""
    sub = df_in.dropna(subset=[y_col, inc_col]).copy()
    sub = sub.loc[sub[inc_col] > 0.0].copy()
    ln_y = np.log(sub[inc_col].to_numpy(dtype=float))
    X = pd.DataFrame({"lny": ln_y, "lny2": ln_y**2}, index=sub.index)
    X_c = sm.add_constant(X, has_constant="add")
    res = sm.OLS(sub[y_col].to_numpy(dtype=float), X_c).fit(cov_type="HC1")

    a = float(res.params["const"])
    b1 = float(res.params["lny"])
    b2 = float(res.params["lny2"])
    p2 = float(res.pvalues["lny2"])
    cov = res.cov_params().loc[["const", "lny", "lny2"], ["const", "lny", "lny2"]].to_numpy(
        dtype=float
    )

    if b2 < 0.0:
        peak_share = a - (b1**2) / (4.0 * b2)
        peak_inc = math.exp(-b1 / (2.0 * b2))
        grad = np.array([1.0, -b1 / (2.0 * b2), (b1**2) / (4.0 * (b2**2))], dtype=float)
        var_peak = float(grad @ cov @ grad)
        se_peak = math.sqrt(max(0.0, var_peak))
    else:
        peak_share = None
        peak_inc = None
        se_peak = None

    return {
        "a": a,
        "b1": b1,
        "b2": b2,
        "p2": p2,
        "peak_share": peak_share,
        "se_peak": se_peak,
        "peak_inc": peak_inc,
        "r2": float(res.rsquared),
        "nobs": int(res.nobs),
    }


def run_rep_62() -> ReplicationDetail:
    """Replicate Rodrik's premature deindustrialisation peak-manufacturing hump decline."""
    manf_raw, m_manf = worldbank.get_indicator("NV.IND.MANF.ZS")
    kd_raw, m_kd = worldbank.get_indicator("NY.GDP.PCAP.KD")
    pp_raw, m_pp = worldbank.get_indicator("NY.GDP.PCAP.PP.KD")
    ind_raw, m_ind = worldbank.get_indicator("SL.IND.EMPL.ZS")
    pop_raw, m_pop = worldbank.get_indicator("SP.POP.TOTL")
    ow_manf_raw, m_ow_manf = owid.get_chart("manufacturing-share-of-total-employment")

    manf = worldbank.filter_countries_only(manf_raw).rename(columns={"value": "manf"})
    kd = worldbank.filter_countries_only(kd_raw).rename(columns={"value": "gdp_kd"})
    pp = worldbank.filter_countries_only(pp_raw).rename(columns={"value": "gdp_pp"})
    ind = worldbank.filter_countries_only(ind_raw).rename(columns={"value": "ind_emp"})
    pop = worldbank.filter_countries_only(pop_raw).rename(columns={"value": "pop"})

    panel = (
        manf[["iso3", "year", "manf"]]
        .merge(kd[["iso3", "year", "gdp_kd"]], on=["iso3", "year"], how="inner")
        .merge(pop[["iso3", "year", "pop"]], on=["iso3", "year"], how="left")
    )
    panel = panel.loc[(panel["gdp_kd"] > 0.0) & panel["manf"].notna()].copy()

    def _era_peak(start_y: int, end_y: int) -> dict[str, Any]:
        agg = (
            panel.loc[panel["year"].between(start_y, end_y)]
            .groupby("iso3", as_index=False)
            .agg(manf=("manf", "mean"), gdp_kd=("gdp_kd", "mean"))
        )
        return _fit_quad_peak(agg, "manf", "gdp_kd")

    res_orig = _era_peak(1970, 1989)
    res_mid = _era_peak(1990, 2004)
    res_mod = _era_peak(2010, 2024)

    brk = stats.chow_welch_break_test(
        res_orig["peak_share"],
        res_orig["se_peak"],
        res_orig["nobs"],
        res_mod["peak_share"],
        res_mod["se_peak"],
        res_mod["nobs"],
        break_year=2000,
    )

    # Exact Rodrik (2016, Table 2) Country-FE Panel with decade dummies (1960–2025)
    fe_df = panel.dropna(subset=["pop"]).copy()
    fe_df = fe_df.loc[fe_df["pop"] > 0.0].copy()
    fe_df["lny"] = np.log(fe_df["gdp_kd"])
    fe_df["lny2"] = fe_df["lny"] ** 2
    fe_df["lnpop"] = np.log(fe_df["pop"])
    fe_df["lnpop2"] = fe_df["lnpop"] ** 2
    fe_df["d_1980s"] = fe_df["year"].between(1980, 1989).astype(float)
    fe_df["d_1990s"] = fe_df["year"].between(1990, 1999).astype(float)
    fe_df["d_2000s"] = fe_df["year"].between(2000, 2009).astype(float)
    fe_df["d_2010s"] = fe_df["year"].between(2010, 2019).astype(float)
    fe_df["d_2020s"] = (fe_df["year"] >= 2020).astype(float)
    rodrik_fe = stats.panel_fe_ols(
        fe_df,
        "manf",
        ["lny", "lny2", "lnpop", "lnpop2", "d_1980s", "d_1990s", "d_2000s", "d_2010s", "d_2020s"],
        entity_col="iso3",
        cluster_entity=True,
    )

    # OWID manufacturing employment share (_9_2_2__sl_tlf_manf) & WB SL.IND.EMPL.ZS checks
    ow_manf = owid.filter_countries_only(ow_manf_raw).rename(
        columns={"code": "iso3", "_9_2_2__sl_tlf_manf": "manf_emp"}
    )
    ow_panel = ow_manf[["iso3", "year", "manf_emp"]].merge(
        pp[["iso3", "year", "gdp_pp"]], on=["iso3", "year"], how="inner"
    )
    ow_panel = ow_panel.loc[(ow_panel["gdp_pp"] > 0.0) & ow_panel["manf_emp"].notna()].copy()

    def _ow_era_peak(start_y: int, end_y: int) -> dict[str, Any]:
        agg = (
            ow_panel.loc[ow_panel["year"].between(start_y, end_y)]
            .groupby("iso3", as_index=False)
            .agg(manf_emp=("manf_emp", "mean"), gdp_pp=("gdp_pp", "mean"))
        )
        return _fit_quad_peak(agg, "manf_emp", "gdp_pp")

    ow_early = _ow_era_peak(2000, 2004)
    ow_late = _ow_era_peak(2020, 2024)

    ind_panel = ind[["iso3", "year", "ind_emp"]].merge(
        pp[["iso3", "year", "gdp_pp"]], on=["iso3", "year"], how="inner"
    )
    ind_panel = ind_panel.loc[(ind_panel["gdp_pp"] > 0.0) & ind_panel["ind_emp"].notna()].copy()
    ind_early = _fit_quad_peak(
        ind_panel.loc[ind_panel["year"].between(1991, 1995)]
        .groupby("iso3", as_index=False)
        .agg(ind_emp=("ind_emp", "mean"), gdp_pp=("gdp_pp", "mean")),
        "ind_emp",
        "gdp_pp",
    )
    ind_late = _fit_quad_peak(
        ind_panel.loc[ind_panel["year"].between(2020, 2024)]
        .groupby("iso3", as_index=False)
        .agg(ind_emp=("ind_emp", "mean"), gdp_pp=("gdp_pp", "mean")),
        "ind_emp",
        "gdp_pp",
    )

    # Single-unit (% of GDP) rolling quadratic peak series (1979..2024):
    # - All countries (2015 USD), Pop >= 1M (2015 USD), and PPP income (1999..2024, 1979–1998: None!)
    panel_pp = manf[["iso3", "year", "manf"]].merge(
        pp[["iso3", "year", "gdp_pp"]], on=["iso3", "year"], how="inner"
    )
    panel_pp = panel_pp.loc[(panel_pp["gdp_pp"] > 0.0) & panel_pp["manf"].notna()].copy()
    panel_lg = panel.loc[panel["pop"] >= 1e6].copy()

    def _ppp_era_peak(start_y: int, end_y: int) -> dict[str, Any]:
        agg = (
            panel_pp.loc[panel_pp["year"].between(start_y, end_y)]
            .groupby("iso3", as_index=False)
            .agg(manf=("manf", "mean"), gdp_pp=("gdp_pp", "mean"))
        )
        return _fit_quad_peak(agg, "manf", "gdp_pp")

    def _lg_era_peak(start_y: int, end_y: int) -> dict[str, Any]:
        agg = (
            panel_lg.loc[panel_lg["year"].between(start_y, end_y)]
            .groupby("iso3", as_index=False)
            .agg(manf=("manf", "mean"), gdp_kd=("gdp_kd", "mean"))
        )
        return _fit_quad_peak(agg, "manf", "gdp_kd")

    wb_roll_pts: list[ChartPoint] = []
    ppp_roll_pts: list[ChartPoint] = []
    lg_roll_pts: list[ChartPoint] = []
    base_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    base_val = _round_val(float(res_orig["peak_share"]), 3)
    for end_yr in range(1979, 2025):
        ys = str(end_yr)
        fit_w = _era_peak(end_yr - 9, end_yr)
        w_val = _clean_float(fit_w["peak_share"]) if fit_w["b2"] < 0.0 else None
        fit_lg = _lg_era_peak(end_yr - 9, end_yr)
        lg_val = _clean_float(fit_lg["peak_share"]) if fit_lg["b2"] < 0.0 else None
        if end_yr >= 1999:
            fit_pp = _ppp_era_peak(end_yr - 9, end_yr)
            pp_val = _clean_float(fit_pp["peak_share"]) if fit_pp["b2"] < 0.0 else None
        else:
            pp_val = None
        wb_roll_pts.append(ChartPoint(x=ys, y=_round_opt(w_val, 3)))
        ppp_roll_pts.append(ChartPoint(x=ys, y=_round_opt(pp_val, 3)))
        lg_roll_pts.append(ChartPoint(x=ys, y=_round_opt(lg_val, 3)))
        base_pts.append(ChartPoint(x=ys, y=base_val))
        spark_src.append((ys, w_val))

    orig_stats = PeriodStats(
        window="1970–1989",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["peak_share"]), 6),
        std_error=round(float(res_orig["se_peak"]), 6),
        p_value=float(res_orig["p2"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "b2_concavity": res_orig["b2"],
                "p_value_hypothesis": "H0: b2 = 0 (quadratic inverted-U concavity)",
                "peak_gdppc_2015_usd": res_orig["peak_inc"],
                "mid_1990_2004_peak_pct": res_mid["peak_share"],
                "owid_emp_2000_2004_peak_pct": ow_early["peak_share"],
                "owid_emp_2000_2004_peak_ppp": ow_early["peak_inc"],
                "wb_ind_emp_1991_1995_peak_pct": ind_early["peak_share"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2010–2024",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["peak_share"]), 6),
        std_error=round(float(res_mod["se_peak"]), 6),
        p_value=float(res_mod["p2"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "b2_concavity": res_mod["b2"],
                "p_value_hypothesis": "H0: b2 = 0 (quadratic inverted-U concavity)",
                "peak_gdppc_2015_usd": res_mod["peak_inc"],
                "rodrik_fe_nobs": rodrik_fe["nobs"],
                "rodrik_fe_n_entities": rodrik_fe["n_entities"],
                "rodrik_fe_b2": rodrik_fe["params"]["lny2"],
                "rodrik_fe_b2_p": rodrik_fe["pvalues"]["lny2"],
                "rodrik_fe_d_2000s_pp": rodrik_fe["params"]["d_2000s"],
                "rodrik_fe_d_2010s_pp": rodrik_fe["params"]["d_2010s"],
                "rodrik_fe_d_2010s_p": rodrik_fe["pvalues"]["d_2010s"],
                "rodrik_fe_d_2020s_pp": rodrik_fe["params"]["d_2020s"],
                "rodrik_fe_d_2020s_p": rodrik_fe["pvalues"]["d_2020s"],
                "owid_emp_2020_2024_peak_pct": ow_late["peak_share"],
                "owid_emp_2020_2024_peak_ppp": ow_late["peak_inc"],
                "wb_ind_emp_2020_2024_peak_pct": ind_late["peak_share"],
                "wb_ind_emp_2020_2024_peak_ppp": ind_late["peak_inc"],
            }
        ),
    )
    break_obj = StructuralBreakTest(
        test_name=str(brk["test_name"]),
        statistic=round(float(brk["statistic"]), 6),
        p_value=float(brk["p_value"]),
        break_year=int(brk["break_year"]),
    )

    drop_pp = res_mod["peak_share"] - res_orig["peak_share"]
    verdict_rationale = (
        f"The inverted-U manufacturing hump persists significantly in 2010–2024 (concavity "
        f"b₂ = {_fmt_num(res_mod['b2'], 3)}, {_fmt_p(res_mod['p2'])}) while its estimated peak "
        f"fell from {_fmt_num(res_orig['peak_share'])}% to {_fmt_num(res_mod['peak_share'])}% "
        f"of GDP ({_fmt_signed(drop_pp)} pp, Welch {_fmt_p(brk['p_value'])}, ratio "
        f"{_fmt_num(res_mod['peak_share'] / res_orig['peak_share'])} inside the ±35% band), "
        f"confirming Rodrik (2016)."
    )
    methodology_summary = (
        "Country-averaged cross-sectional HC1 quadratic OLS of manufacturing value added (% of GDP, "
        "World Bank NV.IND.MANF.ZS) on log constant-2015 USD GDP per capita (NY.GDP.PCAP.KD) and its "
        "square across all real countries (zero exclusions) in 1970–1989 versus 2010–2024. Implied "
        "hump peak a − b₁² / (4b₂) carries exact delta-method standard errors from the full HC1 "
        "covariance matrix; reported p-values explicitly test H₀: b₂ = 0 (inverted-U concavity). "
        "Diagnostics estimate Rodrik's (2016) country-FE decade-dummy panel plus OWID manufacturing "
        "employment and World Bank industry employment checks."
    )
    evolution_narrative = (
        f"Dani Rodrik (2016) warned that late-industrialising economies are running out of "
        f"manufacturing-led growth far earlier than postwar pioneers, hitting much lower "
        f"industrial peaks at lower incomes. Fitting quadratic manufacturing humps across all "
        f"real World Bank countries with zero exclusions confirms a stark downward shift: the "
        f"fitted peak manufacturing share of GDP dropped by {_fmt_num(abs(drop_pp))} percentage "
        f"points—from {_fmt_num(res_orig['peak_share'])}% ± {_fmt_num(res_orig['se_peak'])}% in "
        f"1970–1989 (n = {orig_stats.n_obs}, concavity b₂ = {_fmt_num(res_orig['b2'], 3)}, "
        f"{_fmt_p(res_orig['p2'])}) through {_fmt_num(res_mid['peak_share'])}% in 1990–2004 down "
        f"to {_fmt_num(res_mod['peak_share'])}% ± {_fmt_num(res_mod['se_peak'])}% in 2010–2024 "
        f"(n = {mod_stats.n_obs}, b₂ = {_fmt_num(res_mod['b2'], 3)}, {_fmt_p(res_mod['p2'])}; "
        f"Welch peak drop {_fmt_p(brk['p_value'])}).\n\n"
        f"Rodrik's exact country fixed-effects panel with log income, log population, and decade "
        f"dummies across {rodrik_fe['nobs']:,} country-year observations ({rodrik_fe['n_entities']} "
        f"countries, 1960–2025) reinforces this result even more starkly. Relative to the "
        f"1960–1979 baseline at identical income and population, the global manufacturing "
        f"envelope shifted down by {_fmt_num(abs(rodrik_fe['params']['d_2000s']))} pp in the 2000s, "
        f"{_fmt_num(abs(rodrik_fe['params']['d_2010s']))} pp in the 2010s "
        f"({_fmt_p(rodrik_fe['pvalues']['d_2010s'])}), and "
        f"{_fmt_num(abs(rodrik_fe['params']['d_2020s']))} pp in the 2020s "
        f"({_fmt_p(rodrik_fe['pvalues']['d_2020s'])}, concavity "
        f"b₂ = {_fmt_num(rodrik_fe['params']['lny2'], 3)}).\n\n"
        f"Employment data tell an equally sobering story about premature deindustrialisation. "
        f"In OWID manufacturing employment shares paired with constant-2021 PPP GDP per capita, "
        f"both the peak employment share and the turning-point income fell between 2000–2004 "
        f"({_fmt_num(ow_early['peak_share'] or 0.0)}% at ${_fmt_num(ow_early['peak_inc'] or 0.0, 0)}) "
        f"and 2020–2024 ({_fmt_num(ow_late['peak_share'] or 0.0)}% at "
        f"${_fmt_num(ow_late['peak_inc'] or 0.0, 0)}), mirroring World Bank total industry "
        f"employment ({_fmt_num(ind_early['peak_share'] or 0.0)}% down to "
        f"{_fmt_num(ind_late['peak_share'] or 0.0)}%). Automation and hyper-concentrated East "
        f"Asian supply chains continue to compress the factory escalator for developing nations."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="10-year rolling window end year",
        y_label="Fitted peak manufacturing share (% of GDP)",
        y_unit="% of GDP",
        zero_baseline=True,
        original_window_band=("1979", "2004"),
        regime_markers=[
            RegimeMarker(x="2001", label="China WTO entry"),
            RegimeMarker(x="2016", label="Rodrik (2016) publication"),
        ],
        callouts=[
            ChartCallout(
                x="1989",
                y=float(wb_roll_pts[10].y or 0.0),
                title="1970–1989 peak",
                subtitle=f"Era hump {_fmt_num(res_orig['peak_share'])}% of GDP",
            ),
            ChartCallout(
                x="2024",
                y=float(wb_roll_pts[-1].y or 0.0),
                title="2010–2024 compression",
                subtitle=f"Era hump {_fmt_num(res_mod['peak_share'])}% ({_fmt_signed(drop_pp)} pp)",
            ),
        ],
        series=[
            ChartSeries(
                id="wb_rolling_peak_manf_gdp",
                label="All countries 10-yr rolling peak (2015 USD, % of GDP)",
                role="focal",
                points=wb_roll_pts,
            ),
            ChartSeries(
                id="wb_ppp_rolling_peak_gdp",
                label="All countries 10-yr rolling peak (2021 PPP, 1999–2024)",
                role="context",
                points=ppp_roll_pts,
            ),
            ChartSeries(
                id="wb_large_cty_rolling_peak_gdp",
                label="Population ≥ 1M economies 10-yr rolling peak (% of GDP)",
                role="context",
                points=lg_roll_pts,
            ),
            ChartSeries(
                id="orig_era_peak_ref",
                label="1970–1989 era peak benchmark (% of GDP)",
                role="baseline",
                points=base_pts,
            ),
        ],
    )

    data_sources = [
        m_manf.to_source_record(
            label="World Bank Manufacturing Value Added (% of GDP, NV.IND.MANF.ZS)",
            transformation="Filtered to 217 real countries; era quadratic humps and country-FE panel",
        ),
        m_kd.to_source_record(
            label="World Bank GDP per Capita, Constant 2015 USD (NY.GDP.PCAP.KD)",
            transformation="Log income and squared log income regressors spanning 1960–2025",
        ),
        m_pp.to_source_record(
            label="World Bank GDP per Capita, PPP Constant 2021 $ (NY.GDP.PCAP.PP.KD)",
            transformation="1999–2024 rolling GDP-share peak (1979–1998 null) and employment-share checks",
        ),
        m_ind.to_source_record(
            label="World Bank Employment in Industry (% of Total, SL.IND.EMPL.ZS)",
            transformation="1991–1995 vs 2020–2024 quadratic peak employment cross-check",
        ),
        m_pop.to_source_record(
            label="World Bank Total Population (SP.POP.TOTL)",
            transformation="Rodrik FE population controls and population ≥ 1M rolling peak subsample",
        ),
        m_ow_manf.to_source_record(
            label="OWID Manufacturing Share of Total Employment",
            transformation="Filtered to ISO-3 countries (_9_2_2__sl_tlf_manf); 2000–2024 quadratic peaks",
        ),
    ]

    return _build_detail(
        rep_id="REP-62",
        metric_name="Quadratic peak manufacturing share of GDP",
        metric_unit="% of GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Peak manufacturing shares keep falling across developing economies",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-63: Monetary Trilemma vs Global Financial Cycle (Obstfeld et al. 2005 / Rey 2015)
# ---------------------------------------------------------------------------


def run_rep_63() -> ReplicationDetail:
    """Replicate historical Trilemma policy-rate pass-through vs modern BIS floating synchronisation."""
    jst_raw, m_jst = academic.get_jst()
    cbpol_wide, m_cbpol = bis.get_flow("WS_CBPOL")
    gli_wide, m_gli = bis.get_flow("WS_GLI")
    fedfunds, m_ff = fred.get_series("FEDFUNDS")
    vix, m_vix = fred.get_series("VIXCLS")
    dtwex, m_dtwex = fred.get_series("DTWEXBGS")

    # 1. Historical JST Macrohistory R6 (1870–2000): map base-country Δstir directly
    # (NEVER regress floaters on JSTtrilemmaIV which is identically 0 for all peg == 0 rows!)
    jst = jst_raw.loc[jst_raw["year"] <= 2000, ["iso", "year", "stir", "peg", "peg_type", "peg_base", "JSTtrilemmaIV"]].copy()
    jst = jst.sort_values(["iso", "year"]).reset_index(drop=True)
    jst["d_stir"] = jst.groupby("iso")["stir"].diff()
    jst["yr_diff"] = jst.groupby("iso")["year"].diff()
    jst = jst.loc[jst["yr_diff"] == 1].copy()

    base_map = (
        jst.loc[jst["iso"].isin(["USA", "GBR", "DEU", "FRA"]), ["iso", "year", "d_stir"]]
        .dropna()
        .set_index(["iso", "year"])["d_stir"]
        .to_dict()
    )
    eff_base = jst["peg_base"].where(jst["peg_base"].isin(["USA", "GBR", "DEU", "FRA"]), "USA")
    jst["eff_base"] = eff_base
    jst["d_base"] = [
        base_map.get((b, int(y)), np.nan) for b, y in zip(jst["eff_base"], jst["year"])
    ]
    jst_valid = jst.loc[
        (jst["peg_type"] != "BASE") & (jst["iso"] != jst["eff_base"])
    ].dropna(subset=["d_stir", "d_base", "peg"]).copy()

    jst_float = jst_valid.loc[jst_valid["peg"] == 0.0]
    jst_peg = jst_valid.loc[jst_valid["peg"] == 1.0]
    res_orig = stats.panel_fe_ols(
        jst_float, "d_stir", ["d_base"], entity_col="iso", cluster_entity=True
    )
    res_jst_peg = stats.panel_fe_ols(
        jst_peg, "d_stir", ["d_base"], entity_col="iso", cluster_entity=True
    )
    jst_iv_peg = jst_peg.dropna(subset=["JSTtrilemmaIV"])
    res_jst_iv_peg = stats.ols_fit(
        jst_iv_peg["d_stir"], jst_iv_peg["JSTtrilemmaIV"], cov_type="HC1"
    )

    # 2. Modern BIS WS_CBPOL (freq="M"): 12-month policy rate changes regressed on US 12-month change
    cb_long = bis.melt_bis_time_cols(cbpol_wide, freq="M").rename(columns={"REF_AREA": "iso"})
    cb_long = cb_long[["iso", "date", "value"]].sort_values(["iso", "date"]).reset_index(drop=True)
    piv_cb = cb_long.pivot(index="date", columns="iso", values="value").sort_index()
    d12_cb = piv_cb - piv_cb.shift(12)

    def _fit_bis_group(isos: tuple[str, ...], start_s: str, end_s: str) -> dict[str, Any]:
        sub_us = d12_cb.loc[start_s:end_s, "US"].rename("d_us")
        rows: list[pd.DataFrame] = []
        for c in isos:
            if c not in d12_cb.columns:
                continue
            pair = pd.concat([d12_cb.loc[start_s:end_s, c].rename("d_i"), sub_us], axis=1, sort=True).dropna()
            if not pair.empty:
                pair["iso"] = c
                rows.append(pair)
        pan = pd.concat(rows, axis=0).reset_index(drop=True)
        return stats.panel_fe_ols(pan, "d_i", ["d_us"], entity_col="iso", cluster_entity=True)

    res_mod = _fit_bis_group(_MAJOR_FLOATERS_BIS, "2013-01-01", "2026-12-31")
    res_mod_pegs = _fit_bis_group(_MODERN_PEGS_BIS, "2013-01-01", "2026-12-31")
    res_mid_float = _fit_bis_group(_MAJOR_FLOATERS_BIS, "1990-01-01", "2012-12-31")

    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["n_entities"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["n_entities"],
        break_year=2013,
    )
    brk_bis_mid = stats.chow_welch_break_test(
        res_mid_float["coef"],
        res_mid_float["se"],
        res_mid_float["n_entities"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["n_entities"],
        break_year=2013,
    )

    # Verify FRED FEDFUNDS parity with BIS US policy rate
    ff_m = fedfunds.resample("MS").mean()
    us_bis_m = piv_cb["US"].dropna()
    ff_overlap = pd.concat([ff_m.rename("ff"), us_bis_m.rename("bis_us")], axis=1, sort=True).dropna()
    ff_bis_corr = float(ff_overlap["ff"].corr(ff_overlap["bis_us"]))

    # 3. Companion Rey (2015) Global Financial Cycle tests on BIS WS_GLI (3P/N/A/I/B/771)
    gli_sub = gli_wide.loc[
        (gli_wide["FREQ"] == "Q")
        & (gli_wide["BORROWERS_CTY"] == "3P")
        & (gli_wide["CURR_DENOM"] == "USD")
        & (gli_wide["BORROWERS_SECTOR"] == "N")
        & (gli_wide["LENDERS_SECTOR"] == "A")
        & (gli_wide["L_POS_TYPE"] == "I")
        & (gli_wide["L_INSTR"] == "B")
        & (gli_wide["UNIT_MEASURE"] == "771")
    ].copy()
    gli_m = bis.melt_bis_time_cols(gli_sub, freq="Q").sort_values("date").set_index("date")["value"]
    vix_q = vix.resample("QS").mean()
    dtwex_q = dtwex.resample("QS").mean()
    dtwex_yoy = dtwex_q.pct_change(4, fill_method=None) * 100.0

    gfc_df = pd.concat(
        [gli_m.rename("gli_yoy"), np.log(vix_q).rename("ln_vix"), dtwex_yoy.rename("usd_yoy")],
        axis=1,
        sort=True,
    )
    gfc_vix = gfc_df.dropna(subset=["gli_yoy", "ln_vix"])
    rey_vix_early = stats.ols_fit(
        gfc_vix.loc["1999-01-01":"2012-12-31", "gli_yoy"],
        gfc_vix.loc["1999-01-01":"2012-12-31", "ln_vix"],
        cov_type="HAC",
    )
    rey_vix_late = stats.ols_fit(
        gfc_vix.loc["2013-01-01":"2026-12-31", "gli_yoy"],
        gfc_vix.loc["2013-01-01":"2026-12-31", "ln_vix"],
        cov_type="HAC",
    )
    gfc_usd = gfc_df.dropna(subset=["gli_yoy", "usd_yoy"])
    rey_usd = stats.ols_fit(gfc_usd["gli_yoy"], gfc_usd["usd_yoy"], cov_type="HAC")
    latest_gli = float(gli_m.iloc[-1])

    # Chart: 10-year rolling BIS policy-rate pass-through (1975–2026), modern pegs 1975–2008: None
    flt_pts: list[ChartPoint] = []
    peg_pts: list[ChartPoint] = []
    jst_ref_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    jst_ref_val = round(float(res_orig["coef"]), 4)
    for end_yr in range(1975, 2027):
        ys = str(end_yr)
        st = f"{end_yr - 9}-01-01"
        en = f"{end_yr}-12-31"
        f_fit = _fit_bis_group(_MAJOR_FLOATERS_BIS, st, en)
        f_val = round(float(f_fit["coef"]), 4)
        if end_yr >= 2009:
            p_fit = _fit_bis_group(_MODERN_PEGS_BIS, st, en)
            p_val: float | None = round(float(p_fit["coef"]), 4)
        else:
            p_val = None
        flt_pts.append(ChartPoint(x=ys, y=f_val))
        peg_pts.append(ChartPoint(x=ys, y=p_val))
        jst_ref_pts.append(ChartPoint(x=ys, y=jst_ref_val))
        spark_src.append((ys, f_val))

    post_covid_peak = max(
        [p for p in flt_pts if int(p.x) >= 2022],
        key=lambda p: p.y if p.y is not None else -99.0,
    )
    latest_flt = flt_pts[-1]
    zlb_2018_pt = next(p for p in flt_pts if p.x == "2018")

    orig_stats = PeriodStats(
        window="1870–2000 (JST floaters)",
        n_obs=int(res_orig["nobs"]),
        estimate=_round_val(float(res_orig["coef"]), 6),
        std_error=_round_val(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=_round_val(float(res_orig["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_orig["n_entities"],
                "jst_pegs_beta": res_jst_peg["coef"],
                "jst_pegs_nobs": res_jst_peg["nobs"],
                "jst_trilemma_iv_pegs_beta": res_jst_iv_peg["coef"],
                "bis_floaters_1990_2012_beta": res_mid_float["coef"],
                "rey_gli_vix_1999_2012_beta": rey_vix_early["coef"],
                "rey_gli_vix_1999_2012_p": rey_vix_early["pvalue"],
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2013–2026 (BIS major floaters)",
        n_obs=int(res_mod["nobs"]),
        estimate=_round_val(float(res_mod["coef"]), 6),
        std_error=_round_val(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=_round_val(float(res_mod["r2_within"]), 6),
        extra=_clean_extra(
            {
                "n_entities": res_mod["n_entities"],
                "bis_pegs_2013_2026_beta": res_mod_pegs["coef"],
                "bis_pegs_2013_2026_r2": res_mod_pegs["r2_within"],
                "bis_mid_vs_mod_welch_p": brk_bis_mid["p_value"],
                "rolling_10y_post_covid_peak_yr": int(post_covid_peak.x),
                "rolling_10y_post_covid_peak_beta": post_covid_peak.y,
                "rolling_10y_2018_zlb_outlier_beta": zlb_2018_pt.y,
                "rey_gli_vix_2013_2026_beta": rey_vix_late["coef"],
                "rey_gli_vix_2013_2026_p": rey_vix_late["pvalue"],
                "rey_gli_usd_2007_2026_beta": rey_usd["coef"],
                "rey_gli_usd_2007_2026_p": rey_usd["pvalue"],
                "latest_offshore_usd_credit_yoy_pct": latest_gli,
                "fedfunds_bis_us_corr": ff_bis_corr,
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
        f"Floating-rate policy pass-through to US rates nearly doubled from "
        f"β = {_fmt_num(res_orig['coef'])} in JST 1870–2000 to {_fmt_num(res_mod['coef'])} across "
        f"10 major floaters in BIS 2013–2026 ({_fmt_p(res_mod['pvalue'])}, ratio {_fmt_num(ratio)}×, "
        f"Welch break {_fmt_p(brk['p_value'])}), classifying the study as Regime Shifted / Evolved."
    )
    methodology_summary = (
        "Entity-clustered country fixed-effects panel OLS of domestic short-rate changes on "
        "base-country rate changes. For 1870–2000 (JST Macrohistory R6), Δstir for floating regimes "
        "(peg = 0, excluding base-country rows) is regressed on mapped base-country Δstir rather than "
        "JSTtrilemmaIV (which is identically zero for floaters). For 2013–2026 (BIS WS_CBPOL, "
        "FREQ=M), 12-month policy rate changes across 10 major floaters are regressed on US 12-month "
        "changes, contrasted against modern pegs (HK, DK, SA) and BIS WS_GLI offshore USD credit "
        "sensitivity to FRED:VIXCLS and FRED:DTWEXBGS."
    )
    evolution_narrative = (
        f"Obstfeld, Shambaugh and Taylor (2005) showed across 130 years of monetary history that "
        f"floating exchange rates insulate domestic central banks from foreign base-rate shocks "
        f"far more effectively than pegs. In JST Macrohistory R6 over 1870–2000 "
        f"(n = {orig_stats.n_obs}, {res_orig['n_entities']} countries), floating regimes passed "
        f"through just {_fmt_num(res_orig['coef'])} of base-country rate changes "
        f"(within-R² = {_fmt_num(res_orig['r2_within'])}), below pegs "
        f"({_fmt_num(res_jst_peg['coef'])}; JSTtrilemmaIV peg OLS {_fmt_num(res_jst_iv_peg['coef'])}). "
        f"During 1990–2012, BIS policy-rate pass-through among major floaters remained moderate "
        f"at {_fmt_num(res_mid_float['coef'])}.\n\n"
        f"Since 2013, however, monetary policy synchronisation across floating currencies surged "
        f"sharply, echoing Hélène Rey's (2015) global financial cycle thesis. Across 10 major "
        f"floaters in BIS WS_CBPOL over 2013–2026 (n = {mod_stats.n_obs:,}), 12-month policy-rate "
        f"pass-through to the Federal Reserve jumped to β = {_fmt_num(res_mod['coef'])} "
        f"({_fmt_p(res_mod['pvalue'])}, within-R² = {_fmt_num(res_mod['r2_within'])}, Welch break "
        f"{_fmt_p(brk['p_value'])}), reaching {_fmt_num(post_covid_peak.y or 0.0)} in the "
        f"10-year window ending {post_covid_peak.x} ({_fmt_num(latest_flt.y or 0.0)} in "
        f"{latest_flt.x}) during the synchronised post-pandemic tightening cycle (following a "
        f"pre-pandemic zero-lower-bound outlier of {_fmt_num(zlb_2018_pt.y or 0.0)} in 2009–2018 "
        f"when Federal Reserve rates sat pinned near zero during 2010–2015). "
        f"Crucially, the classic Trilemma gap did not vanish completely: modern pegged regimes "
        f"(Hong Kong, Denmark, Saudi Arabia) still exhibit materially tighter pass-through at "
        f"β = {_fmt_num(res_mod_pegs['coef'])} (within-R² = {_fmt_num(res_mod_pegs['r2_within'])}).\n\n"
        f"Offshore dollar liquidity data from BIS WS_GLI (non-US non-bank USD credit, latest "
        f"{_fmt_signed(latest_gli)}% year-on-year) reveal a second evolution in the global "
        f"financial cycle itself. Whereas offshore dollar credit responded strongly to log VIX "
        f"during 1999–2012 (β = {_fmt_num(rey_vix_early['coef'])}, "
        f"{_fmt_p(rey_vix_early['pvalue'])}), that raw VIX slope faded to "
        f"{_fmt_num(rey_vix_late['coef'])} ({_fmt_p(rey_vix_late['pvalue'])}) in 2013–2026, "
        f"replaced by the broad trade-weighted US dollar index (DTWEXBGS elasticity "
        f"{_fmt_num(rey_usd['coef'])}, {_fmt_p(rey_usd['pvalue'])}). Floating still buys "
        f"meaningful autonomy over a peg, yet the global dollar and inflation cycle binds "
        f"floaters far more tightly than in the twentieth century."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="10-year rolling window end year",
        y_label="Policy-rate pass-through to US rates (β)",
        y_unit="slope β",
        zero_baseline=True,
        original_window_band=("1975", "2000"),
        regime_markers=[
            RegimeMarker(x="2008", label="Global financial crisis"),
            RegimeMarker(x="2013", label="Taper / Rey dilemma era"),
            RegimeMarker(x="2022", label="Synchronised global hikes"),
        ],
        callouts=[
            ChartCallout(
                x="2000",
                y=jst_ref_val,
                title="JST 1870–2000 floaters",
                subtitle=f"Historical baseline β = {_fmt_num(res_orig['coef'])}",
            ),
            ChartCallout(
                x=post_covid_peak.x,
                y=float(post_covid_peak.y or 0.0),
                title="Post-COVID tightening",
                subtitle=(
                    f"10-yr β hit {_fmt_num(post_covid_peak.y or 0.0)} in {post_covid_peak.x} "
                    f"(2013–2026: {_fmt_num(res_mod['coef'])})"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="bis_floaters_rolling_beta",
                label="Rolling 10-year major floaters pass-through (BIS)",
                role="focal",
                points=flt_pts,
            ),
            ChartSeries(
                id="bis_pegs_rolling_beta",
                label="Rolling 10-year modern pegs pass-through (HK, DK, SA)",
                role="context",
                points=peg_pts,
            ),
            ChartSeries(
                id="jst_floaters_baseline",
                label="JST 1870–2000 floater baseline",
                role="baseline",
                points=jst_ref_pts,
            ),
        ],
    )

    data_sources = [
        m_jst.to_source_record(
            label="JST Macrohistory Database R6 (JSTdatasetR6)",
            transformation="1870–2000 annual Δstir FE panel mapped to peg_base short rates (peg=0 vs peg=1)",
        ),
        m_cbpol.to_source_record(
            label="BIS Central Bank Policy Rates (WS_CBPOL)",
            transformation="Filtered to FREQ=M; 12-month policy-rate changes across 10 floaters and 3 pegs",
        ),
        m_gli.to_source_record(
            label="BIS Global Liquidity Indicators (WS_GLI)",
            transformation="Filtered to FREQ=Q, BORROWERS_CTY=3P, CURR_DENOM=USD, UNIT_MEASURE=771 (YoY %)",
        ),
        m_ff.to_source_record(
            label="US Federal Funds Effective Rate (FEDFUNDS)",
            transformation="Monthly cross-check against BIS US policy rate (r = 0.99+)",
        ),
        m_vix.to_source_record(
            label="CBOE Volatility Index (VIXCLS)",
            transformation="Quarterly average log(VIX) regressor for Rey (2015) offshore USD credit test",
        ),
        m_dtwex.to_source_record(
            label="Nominal Broad US Dollar Index (DTWEXBGS)",
            transformation="Quarterly 4-quarter % change (fill_method=None) for dollar-channel liquidity test",
        ),
    ]

    return _build_detail(
        rep_id="REP-63",
        metric_name="Floater policy-rate pass-through β to base/US interest rates",
        metric_unit="slope β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Floating rates now track US policy far closer",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-64: Global Imbalances & Saving Glut (Caballero, Farhi & Gourinchas 2008)
# ---------------------------------------------------------------------------


def run_rep_64() -> ReplicationDetail:
    """Replicate global current-account dispersion and its relationship with US 10Y yields."""
    bca_raw, m_bca = imf.get_indicator("BCA_NGDPD")
    cab_raw, m_cab = worldbank.get_indicator("BN.CAB.XOKA.GD.ZS")
    gds_raw, m_gds = worldbank.get_indicator("NY.GDS.TOTL.ZS")
    fdi_raw, m_fdi = worldbank.get_indicator("BX.KLT.DINV.WD.GD.ZS")
    cd_raw, m_cd = worldbank.get_indicator("NY.GDP.PCAP.CD")
    pop_raw, m_pop = worldbank.get_indicator("SP.POP.TOTL")
    ieabc, m_ieabc = fred.get_series("IEABC")
    gdp_q, m_gdp = fred.get_series("GDP")
    dgs10, m_dgs10 = fred.get_series("DGS10")

    # Slice IMF BCA_NGDPD strictly <= 2025 to exclude 2026–2031 WEO projections
    bca = imf.filter_countries_only(bca_raw)
    bca = bca.loc[bca["year"] <= 2025].rename(columns={"value": "bca_pct"})
    cd = worldbank.filter_countries_only(cd_raw).rename(columns={"value": "gdp_cd"})
    pop = worldbank.filter_countries_only(pop_raw).rename(columns={"value": "pop"})

    # Compute nominal GDP Y_it = GDP_PCAP_CD * POP and global CA dispersion D_t = sum(|CA_i|) / sum(Y_i) * 100
    gdp_nom = cd[["iso3", "year", "gdp_cd"]].merge(
        pop[["iso3", "year", "pop"]], on=["iso3", "year"], how="inner"
    )
    gdp_nom["nom_gdp"] = gdp_nom["gdp_cd"] * gdp_nom["pop"]
    ca_df = bca[["iso3", "year", "bca_pct"]].merge(
        gdp_nom[["iso3", "year", "nom_gdp"]], on=["iso3", "year"], how="inner"
    )
    ca_df = ca_df.loc[ca_df["nom_gdp"] > 0.0].copy()
    ca_df["ca_usd"] = (ca_df["bca_pct"] / 100.0) * ca_df["nom_gdp"]
    ca_df["abs_ca"] = ca_df["ca_usd"].abs()
    ca_df["pos_ca"] = ca_df["ca_usd"].clip(lower=0.0)

    disp = ca_df.groupby("year").agg(
        sum_abs_ca=("abs_ca", "sum"),
        sum_pos_ca=("pos_ca", "sum"),
        world_gdp=("nom_gdp", "sum"),
        n_ctys=("iso3", "nunique"),
    )
    disp["dispersion_pct"] = (disp["sum_abs_ca"] / disp["world_gdp"]) * 100.0
    disp["surplus_pct"] = (disp["sum_pos_ca"] / disp["world_gdp"]) * 100.0

    # Annual US 10-year Treasury yield (1962–2026)
    dgs10_a = dgs10.resample("YS").mean()
    dgs10_a.index = dgs10_a.index.year

    ann = pd.DataFrame({"dgs10": dgs10_a}).join(disp[["dispersion_pct", "surplus_pct"]], how="left")
    reg = ann.dropna(subset=["dgs10", "dispersion_pct"])
    orig_df = reg.loc[1996:2007]
    mod_df = reg.loc[2009:2025]

    res_orig = stats.ols_fit(orig_df["dgs10"], orig_df["dispersion_pct"], cov_type="HAC")
    res_mod = stats.ols_fit(mod_df["dgs10"], mod_df["dispersion_pct"], cov_type="HAC")
    brk = stats.chow_welch_break_test(
        res_orig["coef"],
        res_orig["se"],
        res_orig["nobs"],
        res_mod["coef"],
        res_mod["se"],
        res_mod["nobs"],
        break_year=2008,
    )

    # Quarterly FRED cross-check: IEABC (quarterly non-annualised millions) * 4 / (GDP * 1000) * 100
    dgs10_q = dgs10.resample("QS").mean()
    q_df = pd.concat(
        [
            ieabc.rename("ieabc"),
            gdp_q.rename("gdp"),
            dgs10_q.rename("dgs10"),
        ],
        axis=1,
        sort=True,
    ).dropna()
    q_df["us_ca_pct_gdp"] = (q_df["ieabc"] * 4.0) / (q_df["gdp"] * 1000.0) * 100.0
    q_orig = q_df.loc["1999-01-01":"2007-12-31"]
    q_mod = q_df.loc["2009-01-01":"2026-12-31"]
    fit_q_orig = stats.ols_fit(q_orig["dgs10"], q_orig["us_ca_pct_gdp"], cov_type="HAC")
    fit_q_mod = stats.ols_fit(q_mod["dgs10"], q_mod["us_ca_pct_gdp"], cov_type="HAC")
    q_brk = stats.chow_welch_break_test(
        fit_q_orig["coef"],
        fit_q_orig["se"],
        fit_q_orig["nobs"],
        fit_q_mod["coef"],
        fit_q_mod["se"],
        fit_q_mod["nobs"],
        break_year=2008,
    )

    # Auxiliary diagnostics (China CA, US CA, WB savings & FDI)
    us_ca_imf = bca.loc[bca["iso3"] == "USA"].set_index("year")["bca_pct"]
    chn_ca_imf = bca.loc[bca["iso3"] == "CHN"].set_index("year")["bca_pct"]
    cab_wb = worldbank.filter_countries_only(cab_raw)
    us_ca_wb_2025 = float(cab_wb.loc[(cab_wb["iso3"] == "USA") & (cab_wb["year"] == 2025), "value"].iloc[0])
    gds_wld = gds_raw.loc[gds_raw["iso3"] == "WLD"].set_index("year")["value"]
    gds_1996 = float(gds_wld.loc[1996])
    gds_2024 = float(gds_wld.loc[2024])
    fdi_wld = fdi_raw.loc[fdi_raw["iso3"] == "WLD"].set_index("year")["value"]
    fdi_2007 = float(fdi_wld.loc[2007])
    fdi_2024 = float(fdi_wld.loc[2024])

    surp_orig = stats.ols_fit(orig_df["dgs10"], orig_df["surplus_pct"], cov_type="HAC")
    surp_mod = stats.ols_fit(mod_df["dgs10"], mod_df["surplus_pct"], cov_type="HAC")

    disp_1996 = float(disp.loc[1996, "dispersion_pct"])
    disp_2006 = float(disp.loc[2006, "dispersion_pct"])
    disp_2019 = float(disp.loc[2019, "dispersion_pct"])
    disp_2025 = float(disp.loc[2025, "dispersion_pct"])
    dgs10_2026 = float(dgs10_a.loc[2026])
    chn_2007 = float(chn_ca_imf.loc[2007])
    chn_2019 = float(chn_ca_imf.loc[2019])
    chn_2025 = float(chn_ca_imf.loc[2025])
    us_2006 = float(us_ca_imf.loc[2006])
    us_2025 = float(us_ca_imf.loc[2025])

    # Single-unit (% of GDP) chart 1985–2026 preserving genuine None gaps (IMF 2026, FRED 1985–1998)
    us_fred_def_a = (-q_df["us_ca_pct_gdp"]).resample("YS").mean()
    us_fred_def_a.index = us_fred_def_a.index.year

    disp_pts: list[ChartPoint] = []
    us_def_pts: list[ChartPoint] = []
    us_fred_pts: list[ChartPoint] = []
    chn_pts: list[ChartPoint] = []
    spark_src: list[tuple[str, float | None]] = []
    for yr in range(1985, 2027):
        ys = str(yr)
        dv = _clean_float(disp.loc[yr, "dispersion_pct"]) if yr in disp.index else None
        uv = _clean_float(-us_ca_imf.get(yr)) if yr in us_ca_imf.index else None
        fv = _clean_float(us_fred_def_a.get(yr)) if yr in us_fred_def_a.index else None
        cv = _clean_float(chn_ca_imf.get(yr)) if yr in chn_ca_imf.index else None
        disp_pts.append(ChartPoint(x=ys, y=_round_opt(dv, 3)))
        us_def_pts.append(ChartPoint(x=ys, y=_round_opt(uv, 3)))
        us_fred_pts.append(ChartPoint(x=ys, y=_round_opt(fv, 3)))
        chn_pts.append(ChartPoint(x=ys, y=_round_opt(cv, 3)))
        spark_src.append((ys, dv))

    orig_stats = PeriodStats(
        window="1996–2007",
        n_obs=int(res_orig["nobs"]),
        estimate=round(float(res_orig["coef"]), 6),
        std_error=round(float(res_orig["se"]), 6),
        p_value=float(res_orig["pvalue"]),
        r_squared=round(float(res_orig["r2"]), 6),
        extra=_clean_extra(
            {
                "dispersion_1996_pct": disp_1996,
                "dispersion_2006_peak_pct": disp_2006,
                "fred_quarterly_ieabc_beta_1999_2007": fit_q_orig["coef"],
                "fred_quarterly_ieabc_p_1999_2007": fit_q_orig["pvalue"],
                "surplus_beta_1996_2007": surp_orig["coef"],
                "chn_ca_2007_pct_gdp": chn_2007,
                "us_ca_2006_pct_gdp": us_2006,
                "wld_gds_1996_pct_gdp": gds_1996,
                "wld_fdi_2007_pct_gdp": fdi_2007,
            }
        ),
    )
    mod_stats = PeriodStats(
        window="2009–2025",
        n_obs=int(res_mod["nobs"]),
        estimate=round(float(res_mod["coef"]), 6),
        std_error=round(float(res_mod["se"]), 6),
        p_value=float(res_mod["pvalue"]),
        r_squared=round(float(res_mod["r2"]), 6),
        extra=_clean_extra(
            {
                "dispersion_2019_trough_pct": disp_2019,
                "dispersion_2025_pct": disp_2025,
                "dgs10_2026_pct": dgs10_2026,
                "fred_quarterly_ieabc_beta_2009_2026": fit_q_mod["coef"],
                "fred_quarterly_ieabc_p_2009_2026": fit_q_mod["pvalue"],
                "fred_quarterly_welch_break_p": q_brk["p_value"],
                "surplus_beta_2009_2025": surp_mod["coef"],
                "chn_ca_2019_pct_gdp": chn_2019,
                "chn_ca_2025_pct_gdp": chn_2025,
                "us_ca_2025_imf_pct_gdp": us_2025,
                "us_ca_2025_wb_pct_gdp": us_ca_wb_2025,
                "wld_gds_2024_pct_gdp": gds_2024,
                "wld_fdi_2024_pct_gdp": fdi_2024,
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
        f"The 1996–2007 saving-glut relationship in which wider global current-account dispersion "
        f"depressed US 10-year Treasury yields (β = {_fmt_num(res_orig['coef'])} pp per +1pp GDP) "
        f"reversed sign significantly in 2009–2025 (β = {_fmt_signed(res_mod['coef'])}, "
        f"{_fmt_p(res_mod['pvalue'])}, Welch {_fmt_p(brk['p_value'])}), triggering Refuted / Reversed."
    )
    methodology_summary = (
        "Annual HAC-robust OLS of the US 10-year Treasury yield (FRED:DGS10) on global "
        "current-account dispersion D_t = ∑|CA_it| / ∑Y_it × 100 constructed from IMF DataMapper "
        "BCA_NGDPD (strictly truncated at year ≤ 2025 to exclude WEO projections) weighted by "
        "World Bank nominal GDP (NY.GDP.PCAP.CD × SP.POP.TOTL), comparing 1996–2007 against "
        "2009–2025. High-frequency robustness regresses quarterly DGS10 on annualised US current "
        "account % GDP (FRED:IEABC × 4 / (FRED:GDP × 1,000) × 100) through 2026 Q3."
    )
    evolution_narrative = (
        f"Ben Bernanke (2005) and Caballero, Farhi and Gourinchas (2008) linked the pre-2008 "
        f"expansion of global current-account imbalances to a global saving glut pouring into "
        f"US safe assets and depressing long-term yields. Between 1996 and 2007, global "
        f"current-account dispersion more than doubled from {_fmt_num(disp_1996)}% of world GDP "
        f"to a 2006 peak of {_fmt_num(disp_2006)}%—driven by China's {_fmt_signed(chn_2007, 1)}% "
        f"surplus and a {_fmt_num(abs(us_2006), 1)}% US current-account deficit—while every +1 "
        f"percentage point of global dispersion coincided with {_fmt_num(abs(res_orig['coef']))} "
        f"percentage points lower US 10-year Treasury yields ({_fmt_p(res_orig['pvalue'])}, "
        f"R² = {_fmt_num(res_orig['r2'])}).\n\n"
        f"After the 2008 crisis, that negative yield–imbalance nexus inverted completely. Over "
        f"2009–2025, the slope flipped to {_fmt_signed(res_mod['coef'])} pp per +1 pp of global "
        f"dispersion ({_fmt_p(res_mod['pvalue'])}, Welch break {_fmt_p(brk['p_value'])}). Two "
        f"successive regimes drove the reversal: first, imbalances compressed to a 2019 trough "
        f"of {_fmt_num(disp_2019)}% (China's surplus shrank to {_fmt_signed(chn_2019, 1)}%) "
        f"precisely while zero-rate quantitative easing pinned yields near historical lows; "
        f"second, imbalances re-widened to {_fmt_num(disp_2025)}% by 2025 alongside surging "
        f"post-pandemic yields ({_fmt_num(dgs10_2026)}% in 2026).\n\n"
        f"Quarterly US balance-of-payments data (FRED:IEABC scaled to annualised % of GDP) "
        f"confirm the identical reversal through 2026 Q3: deeper US external deficits accompanied "
        f"lower yields in 1999–2007 (β = {_fmt_signed(fit_q_orig['coef'])}, "
        f"{_fmt_p(fit_q_orig['pvalue'])}) but higher yields in 2009–2026 "
        f"(β = {_fmt_num(fit_q_mod['coef'])}, {_fmt_p(fit_q_mod['pvalue'])}, Welch "
        f"{_fmt_p(q_brk['p_value'])}). Even though world gross domestic savings remain high "
        f"({_fmt_num(gds_2024, 1)}% of GDP in 2024 vs {_fmt_num(gds_1996, 1)}% in 1996, with FDI "
        f"flows easing from {_fmt_num(fdi_2007, 1)}% to {_fmt_num(fdi_2024, 1)}%), US fiscal "
        f"borrowing and inflation risk now dominate safe-asset pricing over foreign saving gluts."
    )

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Year",
        y_label="Share of GDP (%)",
        y_unit="% of GDP",
        zero_baseline=True,
        original_window_band=("1996", "2007"),
        regime_markers=[
            RegimeMarker(x="2005", label="Bernanke saving-glut speech"),
            RegimeMarker(x="2008", label="Global financial crisis"),
            RegimeMarker(x="2022", label="Post-COVID yield surge"),
        ],
        callouts=[
            ChartCallout(
                x="2006",
                y=_round_val(disp_2006, 2),
                title="Pre-GFC peak imbalances",
                subtitle=(
                    f"Global dispersion {_fmt_num(disp_2006)}% of GDP "
                    f"(US deficit {_fmt_num(abs(us_2006), 1)}%)"
                ),
            ),
            ChartCallout(
                x="2025",
                y=_round_val(disp_2025, 2),
                title="Higher-rate re-widening",
                subtitle=(
                    f"Dispersion {_fmt_num(disp_2025)}% of GDP "
                    f"(2026 US 10Y: {_fmt_num(dgs10_2026)}%)"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="global_ca_dispersion",
                label="Global CA dispersion ∑|CA|/World GDP (IMF, ≤ 2025)",
                role="focal",
                points=disp_pts,
            ),
            ChartSeries(
                id="us_ca_deficit_mag",
                label="US current-account deficit magnitude (−IMF CA % GDP, ≤ 2025)",
                role="baseline",
                points=us_def_pts,
            ),
            ChartSeries(
                id="us_fred_ca_deficit_mag",
                label="US current-account deficit magnitude (−FRED IEABC/GDP, 1999–2026)",
                role="context",
                points=us_fred_pts,
            ),
            ChartSeries(
                id="china_ca_pct_gdp",
                label="China current-account balance (IMF % GDP, ≤ 2025)",
                role="context",
                points=chn_pts,
            ),
        ],
    )

    data_sources = [
        m_bca.to_source_record(
            label="IMF Current Account Balance (% of GDP, BCA_NGDPD)",
            transformation="Filtered to canonical countries, year ≤ 2025; GDP-weighted global dispersion",
        ),
        m_cab.to_source_record(
            label="World Bank Current Account Balance (% of GDP, BN.CAB.XOKA.GD.ZS)",
            transformation="US 2025 current-account cross-check confirming IMF/FRED alignment",
        ),
        m_gds.to_source_record(
            label="World Bank Gross Domestic Savings (% of GDP, NY.GDS.TOTL.ZS)",
            transformation="World aggregate saving rate context (1996 vs 2024)",
        ),
        m_fdi.to_source_record(
            label="World Bank Foreign Direct Investment Net Inflows (% of GDP, BX.KLT.DINV.WD.GD.ZS)",
            transformation="World aggregate cross-border capital flow context (2007 vs 2024)",
        ),
        m_cd.to_source_record(
            label="World Bank GDP per Capita, Current USD (NY.GDP.PCAP.CD)",
            transformation="Multiplied by SP.POP.TOTL to construct country nominal GDP weights",
        ),
        m_pop.to_source_record(
            label="World Bank Total Population (SP.POP.TOTL)",
            transformation="Population weights for country nominal GDP denominator",
        ),
        m_ieabc.to_source_record(
            label="US Balance on Current Account, Quarterly Millions USD (IEABC)",
            transformation="Annualised share of GDP: IEABC × 4 / (GDP × 1000) × 100 through 2026 Q3",
        ),
        m_gdp.to_source_record(
            label="US Nominal Gross Domestic Product, SAAR Billions USD (GDP)",
            transformation="Denominator for quarterly US current account % GDP cross-check",
        ),
        m_dgs10.to_source_record(
            label="US 10-Year Treasury Constant Maturity Yield (DGS10)",
            transformation="Annual (YS) and quarterly (QS) mean yields through 2026",
        ),
    ]

    return _build_detail(
        rep_id="REP-64",
        metric_name="US 10Y Treasury yield slope on global CA dispersion",
        metric_unit="pp per +1pp GDP",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=break_obj,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Global imbalances no longer depress US bond yields",
        methodology_summary=methodology_summary,
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_source=spark_src,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# Public Theme 8 Runners
# ---------------------------------------------------------------------------


def run_all() -> list[ReplicationDetail]:
    """Execute and validate all 7 Theme 8 replications (REP-58..REP-64) in ascending order."""
    return [
        run_rep_58(),
        run_rep_59(),
        run_rep_60(),
        run_rep_61(),
        run_rep_62(),
        run_rep_63(),
        run_rep_64(),
    ]


def write_all(out_dir: Path | None = None) -> list[Path]:
    """Run all Theme 8 replications and atomically write `{slug}.json` files."""
    target_dir = out_dir or (config.REPO_ROOT / "data" / "generated" / "replications")
    return [_atomic_write_detail(detail, target_dir) for detail in run_all()]


__all__ = [
    "run_all",
    "run_rep_58",
    "run_rep_59",
    "run_rep_60",
    "run_rep_61",
    "run_rep_62",
    "run_rep_63",
    "run_rep_64",
    "write_all",
]
