"""Theme 2 Empirical Replications — Inflation, Monetary Policy & Cycles (`REP-10`..`REP-18`).

All 9 flagship studies execute strictly offline against the frozen M3.1 raw macro
cache (`ECON_CANON_OFFLINE=1`) using genuine econometric estimators from
`replications.stats`, zero-warning `pandas==3.1.2` alignment (`sort=True`,
`fill_method=None`, `QS`/`MS`), and deterministic classification via
`stats.classify_verdict`.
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
from scipy import stats as scipy_stats

from replications import config, schemas, stats
from replications.providers import academic, bis, fred, worldbank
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


# ---------------------------------------------------------------------------
# Internal Helpers (Zero Side Effects, Zero Forward-Fill, Atomic Writes)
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


def _ts_to_quarter_label(ts: pd.Timestamp) -> str:
    q = (int(ts.month) - 1) // 3 + 1
    return f"{int(ts.year)}-Q{q}"


def _ts_to_month_label(ts: pd.Timestamp) -> str:
    return f"{int(ts.year):04d}-{int(ts.month):02d}"


def _series_to_quarter_points(
    series: pd.Series, index_dates: Sequence[pd.Timestamp], decimals: int = 4
) -> list[ChartPoint]:
    out: list[ChartPoint] = []
    for dt in index_dates:
        raw = series.get(dt, np.nan)
        out.append(ChartPoint(x=_ts_to_quarter_label(dt), y=_clean_float(raw, decimals)))
    return out


def _series_to_month_points(
    series: pd.Series, index_dates: Sequence[pd.Timestamp], decimals: int = 4
) -> list[ChartPoint]:
    out: list[ChartPoint] = []
    for dt in index_dates:
        raw = series.get(dt, np.nan)
        out.append(ChartPoint(x=_ts_to_month_label(dt), y=_clean_float(raw, decimals)))
    return out


def _hanley_mcneil_se(auroc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) exact asymptotic standard error for ROC AUC."""
    q1 = auroc / (2.0 - auroc)
    q2 = (2.0 * (auroc**2)) / (1.0 + auroc)
    num = auroc * (1.0 - auroc) + (n_pos - 1) * (q1 - auroc**2) + (n_neg - 1) * (q2 - auroc**2)
    return math.sqrt(max(0.0, num / float(n_pos * n_neg)))


def _mann_whitney_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    y_int = np.asarray(y_bin, dtype=int)
    n1 = int(np.sum(y_int == 1))
    n0 = int(np.sum(y_int == 0))
    ranks = scipy_stats.rankdata(np.asarray(scores, dtype=float), method="average")
    return float(np.clip((float(np.sum(ranks[y_int == 1])) - n1 * (n1 + 1) / 2.0) / float(n1 * n0), 0.0, 1.0))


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


# ---------------------------------------------------------------------------
# REP-10 — Phillips (1958) & Samuelson-Solow (1960): Phillips Curve
# ---------------------------------------------------------------------------


def run_rep_10() -> ReplicationDetail:
    unrate, unrate_meta = fred.get_series("UNRATE")
    nrou, nrou_meta = fred.get_series("NROU")
    cpilf, cpilf_meta = fred.get_series("CPILFESL")
    cpiau, cpiau_meta = fred.get_series("CPIAUCSL")
    pce, pce_meta = fred.get_series("PCEPILFE")
    bis_cpi_raw, bis_cpi_meta = bis.get_flow("WS_LONG_CPI")

    # Resample to quarter-start (QS) and inner-align to clip NROU projections (2036)
    unrate_q = unrate.resample("QS").mean()
    u_gap_q = (unrate_q - nrou).dropna()
    pi_core_q = cpilf.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    pi_cpi_q = cpiau.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    pi_pce_q = pce.resample("QS").mean().pct_change(4, fill_method=None) * 100.0

    df = pd.concat(
        [
            pi_core_q.rename("pi_core"),
            pi_core_q.shift(1).rename("pi_core_l1"),
            pi_cpi_q.rename("pi_cpi"),
            pi_pce_q.rename("pi_pce"),
            u_gap_q.rename("u_gap"),
        ],
        axis=1,
        sort=True,
    )

    core_df = df[["pi_core", "u_gap", "pi_core_l1"]].dropna()
    orig_df = core_df.loc["1958-01-01":"1979-12-31"]
    mod_df = core_df.loc["1984-01-01":"2026-12-31"]
    gm_df = core_df.loc["1984-01-01":"2019-12-31"]
    cov_df = core_df.loc["2020-01-01":"2026-12-31"]

    orig_fit = stats.ols_fit(
        orig_df["pi_core"], orig_df[["u_gap", "pi_core_l1"]], cov_type="HAC", maxlags=4
    )
    mod_fit = stats.ols_fit(
        mod_df["pi_core"], mod_df[["u_gap", "pi_core_l1"]], cov_type="HAC", maxlags=4
    )
    gm_fit = stats.ols_fit(
        gm_df["pi_core"], gm_df[["u_gap", "pi_core_l1"]], cov_type="HAC", maxlags=4
    )
    cov_fit = stats.ols_fit(
        cov_df["pi_core"], cov_df[["u_gap", "pi_core_l1"]], cov_type="HAC", maxlags=4
    )

    # Level Phillips curve diagnostics across sub-regimes
    lvl_58_69 = stats.ols_fit(
        core_df.loc["1958-01-01":"1969-12-31", "pi_core"],
        core_df.loc["1958-01-01":"1969-12-31", "u_gap"],
        cov_type="HAC",
        maxlags=4,
    )
    lvl_58_79 = stats.ols_fit(orig_df["pi_core"], orig_df["u_gap"], cov_type="HAC", maxlags=4)
    lvl_gm = stats.ols_fit(gm_df["pi_core"], gm_df["u_gap"], cov_type="HAC", maxlags=4)
    lvl_cov = stats.ols_fit(cov_df["pi_core"], cov_df["u_gap"], cov_type="HAC", maxlags=4)

    pce_df = df[["pi_pce", "u_gap"]].dropna()
    pce_60_69 = stats.ols_fit(
        pce_df.loc["1960-01-01":"1969-12-31", "pi_pce"],
        pce_df.loc["1960-01-01":"1969-12-31", "u_gap"],
        cov_type="HAC",
        maxlags=4,
    )
    pce_gm = stats.ols_fit(
        pce_df.loc["1984-01-01":"2019-12-31", "pi_pce"],
        pce_df.loc["1984-01-01":"2019-12-31", "u_gap"],
        cov_type="HAC",
        maxlags=4,
    )
    pce_cov = stats.ols_fit(
        pce_df.loc["2020-01-01":"2026-12-31", "pi_pce"],
        pce_df.loc["2020-01-01":"2026-12-31", "u_gap"],
        cov_type="HAC",
        maxlags=4,
    )

    # BIS WS_LONG_CPI G4 international inflation context
    bis_sub = bis_cpi_raw.loc[
        (bis_cpi_raw["FREQ"] == "M")
        & (bis_cpi_raw["UNIT_MEASURE"] == "771")
        & (bis_cpi_raw["REF_AREA"].isin({"US", "GB", "XM", "JP"}))
    ]
    bis_m = bis.melt_bis_time_cols(bis_sub, freq="M")
    bis_gb_57_79 = float(
        bis_m.loc[
            (bis_m["REF_AREA"] == "GB")
            & (bis_m["date"] >= "1957-01-01")
            & (bis_m["date"] <= "1979-12-31"),
            "value",
        ].mean()
    )
    bis_us_57_79 = float(
        bis_m.loc[
            (bis_m["REF_AREA"] == "US")
            & (bis_m["date"] >= "1957-01-01")
            & (bis_m["date"] <= "1979-12-31"),
            "value",
        ].mean()
    )
    bis_peaks: dict[str, float] = {}
    for code in ("US", "GB", "XM", "JP"):
        sub_c = bis_m.loc[(bis_m["REF_AREA"] == code) & (bis_m["date"] >= "2021-01-01"), "value"]
        bis_peaks[code] = float(sub_c.max())

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=1984,
    )
    chow_f = stats.chow_f_test(
        orig_df["pi_core"],
        orig_df[["u_gap", "pi_core_l1"]],
        mod_df["pi_core"],
        mod_df[["u_gap", "pi_core_l1"]],
        break_year=1984,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Rolling 10-year (40-quarter) level Phillips curve slopes (Core CPI & Core PCE)
    roll_core: dict[pd.Timestamp, float] = {}
    for i in range(39, len(core_df)):
        win = core_df.iloc[i - 39 : i + 1]
        fit_w = stats.ols_fit(win["pi_core"], win["u_gap"], cov_type="nonrobust")
        roll_core[core_df.index[i]] = float(fit_w["coef"])
    roll_core_s = pd.Series(roll_core).sort_index()

    roll_pce: dict[pd.Timestamp, float] = {}
    for i in range(39, len(pce_df)):
        win = pce_df.iloc[i - 39 : i + 1]
        fit_w = stats.ols_fit(win["pi_pce"], win["u_gap"], cov_type="nonrobust")
        roll_pce[pce_df.index[i]] = float(fit_w["coef"])
    roll_pce_s = pd.Series(roll_pce).sort_index()

    q_dates = list(roll_core_s.index)
    focal_pts = _series_to_quarter_points(roll_core_s, q_dates, 4)
    pce_pts = _series_to_quarter_points(roll_pce_s, q_dates, 4)
    zero_pts = [ChartPoint(x=_ts_to_quarter_label(dt), y=0.0) for dt in q_dates]

    stag_peak_dt = pd.Timestamp(roll_core_s.loc["1975-01-01":"1985-12-31"].idxmax())
    stag_peak_val = float(roll_core_s.loc[stag_peak_dt])
    end_dt = q_dates[-1]
    end_val = float(roll_core_s.loc[end_dt])

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter (10-year trailing window end)",
        y_label="Rolling 10-yr level Core CPI Phillips slope",
        y_unit="pp per 1pp u-gap",
        zero_baseline=True,
        original_window_band=(_ts_to_quarter_label(q_dates[0]), "1979-Q4"),
        regime_markers=[
            RegimeMarker(x="1973-Q4", label="1970s stagflation"),
            RegimeMarker(x="1984-Q1", label="Great Moderation"),
            RegimeMarker(x="2020-Q1", label="Post-COVID shock"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_quarter_label(stag_peak_dt),
                y=_pt_y(focal_pts, _ts_to_quarter_label(stag_peak_dt)),
                title=f"Stagflation sign flip ({_fmt_num(stag_peak_val, 2, signed=True)})",
                subtitle="Unanchored 1970s supply shocks inverted level slope",
            ),
            ChartCallout(
                x=_ts_to_quarter_label(end_dt),
                y=_pt_y(focal_pts, _ts_to_quarter_label(end_dt)),
                title=f"Post-COVID level slope ({_fmt_num(end_val, 2)})",
                subtitle=f"2020–2026 dynamic slope {_fmt_num(cov_fit['coef'], 3)} vs {_fmt_num(gm_fit['coef'], 3)} (1984–2019)",
            ),
        ],
        series=[
            ChartSeries(
                id="phillips_roll10_core_cpi",
                label="Rolling 10-yr level Core CPI Phillips slope (US)",
                role="focal",
                points=focal_pts,
            ),
            ChartSeries(
                id="phillips_roll10_core_pce",
                label="Rolling 10-yr level Core PCE Phillips slope (US, starts 1970-Q1)",
                role="context",
                points=pce_pts,
            ),
            ChartSeries(
                id="zero_slope",
                label="Vertical / flat Phillips curve (β = 0)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in focal_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1958–1979",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "lagged_pi_rho": round(orig_fit["params"]["pi_core_l1"], 4),
            "level_slope_1958_1969": round(lvl_58_69["coef"], 4),
            "level_slope_1958_1969_p": round(lvl_58_69["pvalue"], 5),
            "level_slope_1958_1979": round(lvl_58_79["coef"], 4),
            "core_pce_level_1960_1969": round(pce_60_69["coef"], 4),
            "bis_gb_cpi_mean_1957_1979": round(bis_gb_57_79, 2),
            "bis_us_cpi_mean_1957_1979": round(bis_us_57_79, 2),
        },
    )
    mod_stats = PeriodStats(
        window="1984–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "lagged_pi_rho": round(mod_fit["params"]["pi_core_l1"], 4),
            "great_mod_1984_2019_beta": round(gm_fit["coef"], 4),
            "great_mod_1984_2019_p": round(gm_fit["pvalue"], 4),
            "great_mod_level_beta": round(lvl_gm["coef"], 4),
            "great_mod_pce_level_beta": round(pce_gm["coef"], 4),
            "post_covid_2020_2026_beta": round(cov_fit["coef"], 4),
            "post_covid_2020_2026_p": round(cov_fit["pvalue"], 4),
            "post_covid_level_beta": round(lvl_cov["coef"], 4),
            "post_covid_pce_level_beta": round(pce_cov["coef"], 4),
            "bis_post2021_peak_us_pct": round(bis_peaks["US"], 2),
            "bis_post2021_peak_gb_pct": round(bis_peaks["GB"], 2),
            "bis_post2021_peak_xm_pct": round(bis_peaks["XM"], 2),
            "bis_post2021_peak_jp_pct": round(bis_peaks["JP"], 2),
            "chow_f_p": _clip_p(chow_f["p_value"]),
            "bls_missing_oct_2025_obs": "2025-10-01",
        },
    )

    data_sources = [
        unrate_meta.to_source_record(
            label="FRED US unemployment rate (UNRATE)",
            transformation="Resampled to quarterly mean (QS) without forward-filling genuine 2025-10-01 BLS gap",
        ),
        nrou_meta.to_source_record(
            label="FRED CBO natural rate of unemployment (NROU)",
            transformation="Inner-joined to realised UNRATE quarters (clips projections beyond 2026-10-01)",
        ),
        cpilf_meta.to_source_record(
            label="FRED US Core CPI excluding food & energy (CPILFESL)",
            transformation="Quarterly mean (QS) 4-quarter YoY % with fill_method=None (preserves 2025-10-01 gap)",
        ),
        cpiau_meta.to_source_record(
            label="FRED US Headline CPI (CPIAUCSL)",
            transformation="Quarterly mean (QS) 4-quarter YoY % with fill_method=None",
        ),
        pce_meta.to_source_record(
            label="FRED US Core PCE price index (PCEPILFE)",
            transformation="Quarterly mean (QS) 4-quarter YoY % cross-check",
        ),
        bis_cpi_meta.to_source_record(
            label="BIS Long CPI historical inflation (WS_LONG_CPI)",
            transformation="Filtered FREQ=='M', UNIT_MEASURE=='771' (YoY %) across US, GB, XM, JP",
        ),
    ]

    flatten_pct = (1.0 - abs(mod_fit["coef"] / orig_fit["coef"])) * 100.0
    verdict_rationale = (
        f"The lagged-inflation Core CPI Phillips curve flattened by {flatten_pct:.1f}% from "
        f"β = {orig_fit['coef']:.4f} in 1958–1979 to {mod_fit['coef']:.4f} in 1984–2026 "
        f"(p = {_fmt_p(mod_fit['pvalue'])}, Welch break p = {_fmt_p(brk['p_value'])}; Chow F "
        f"p = {_fmt_p(chow_f['p_value'])}), before re-steepening sharply after 2020."
    )

    evolution_narrative = (
        f"A. W. Phillips (1958) and Samuelson and Solow (1960) documented a steep inverse trade-off "
        f"between slack and inflation that anchored post-war Keynesian stabilisation policy. Because "
        f"1970s stagflation shifted inflation upward while unemployment rose—inverting a naive "
        f"level regression over 1958–1979 to {lvl_58_79['coef']:+.2f} despite a steep "
        f"{lvl_58_69['coef']:.2f} slope in 1958–1969—estimating a dynamic Phillips curve controlling "
        f"for lagged Core CPI inflation cleanly recovers the historical slope: over 1958–1979 "
        f"(n = {orig_fit['nobs']}), each 1 percentage point of unemployment gap cut Core CPI "
        f"inflation by {orig_fit['coef']:.3f} percentage points per quarter (SE {orig_fit['se']:.3f}, "
        f"p = {_fmt_p(orig_fit['pvalue'])}, R² = {orig_fit['r2']:.3f}).\n\n"
        f"Across the modern 1984–2026 monetary regime (n = {mod_fit['nobs']}), that slope flattened "
        f"by {flatten_pct:.1f}% to {mod_fit['coef']:.3f} (SE {mod_fit['se']:.3f}, p = "
        f"{_fmt_p(mod_fit['pvalue'])}), registering a decisive structural break (Welch t = "
        f"{brk['statistic']:+.2f}, p = {_fmt_p(brk['p_value'])}; Chow F p = {_fmt_p(chow_f['p_value'])}). "
        f"During the 1984–2019 Great Moderation alone, credible inflation targeting rendered the "
        f"Phillips curve statistically flat ({gm_fit['coef']:.3f}, p = {_fmt_p(gm_fit['pvalue'])}; "
        f"Core PCE level slope {pce_gm['coef']:.3f}), decoupling core prices from domestic labour slack.\n\n"
        f"The 2020–2026 post-pandemic shock then revealed the curve's non-linearity. As BIS long CPI "
        f"inflation surged to peaks of {bis_peaks['US']:.1f}% in the US, {bis_peaks['GB']:.1f}% in the "
        f"UK, and {bis_peaks['XM']:.1f}% in the Euro Area amidst historic labour-market tightness, the "
        f"US dynamic Phillips slope re-steepened nearly fourfold to {cov_fit['coef']:.3f} "
        f"(p = {_fmt_p(cov_fit['pvalue'])}; level Core CPI {lvl_cov['coef']:.3f}, Core PCE "
        f"{pce_cov['coef']:.3f}). Rather than vanishing permanently, the Phillips curve lies dormant "
        f"under anchored expectations and wakes violently at capacity constraints."
    )

    return _build_detail(
        rep_id="REP-10",
        original_window="1958–1979",
        modern_window="1984–2026",
        metric_name="Phillips curve unemployment-gap slope β",
        metric_unit="pp per 1pp u-gap",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Phillips curve flattened after 1984 then re-steepened post-2020",
        methodology_summary=(
            "Quarterly HAC OLS (maxlags=4) of Core CPI YoY inflation (CPILFESL) on unemployment gap "
            "(UNRATE minus CBO NROU clipped to realised dates) and lagged Core CPI across 1958–1979 "
            "vs 1984–2026 (sub-regimes 1984–2019 & 2020–2026), cross-checked with Core PCE and BIS "
            "WS_LONG_CPI (G4). Note: genuine BLS 2025-10-01 gap preserved without forward-fill."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-11 — Friedman (1977) & Lucas (1973): Expectations-Augmented Phillips Curve
# ---------------------------------------------------------------------------


def run_rep_11() -> ReplicationDetail:
    cpiau, cpiau_meta = fred.get_series("CPIAUCSL")
    mich, mich_meta = fred.get_series("MICH")
    exp10, exp10_meta = fred.get_series("EXPINF10YR")
    t10yie, t10yie_meta = fred.get_series("T10YIE")
    unrate, unrate_meta = fred.get_series("UNRATE")
    nrou, nrou_meta = fred.get_series("NROU")

    # Quarterly estimation panel (QS)
    pi_cpi_q = cpiau.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    mich_q = mich.resample("QS").mean()
    exp10_q = exp10.resample("QS").mean()
    t10yie_q = t10yie.resample("QS").mean()
    u_gap_q = (unrate.resample("QS").mean() - nrou).dropna()

    qdf = pd.concat(
        [
            pi_cpi_q.rename("pi"),
            mich_q.rename("pi_e"),
            mich_q.shift(1).rename("pi_e_l1"),
            mich_q.shift(4).rename("pi_e_l4"),
            exp10_q.rename("exp10"),
            t10yie_q.rename("t10yie"),
            u_gap_q.rename("u_gap"),
        ],
        axis=1,
        sort=True,
    )

    main_df = qdf[["pi", "pi_e", "u_gap"]].dropna()
    orig_df = main_df.loc["1978-01-01":"1999-12-31"]
    mod_df = main_df.loc["2000-01-01":"2026-12-31"]

    orig_fit = stats.ols_fit(
        orig_df["pi"], orig_df[["pi_e", "u_gap"]], cov_type="HAC", maxlags=4
    )
    mod_fit = stats.ols_fit(
        mod_df["pi"], mod_df[["pi_e", "u_gap"]], cov_type="HAC", maxlags=4
    )

    # Test H0: gamma = 1 (Friedman unity pass-through)
    t_gamma_1 = (mod_fit["coef"] - 1.0) / mod_fit["se"]
    p_gamma_1 = float(2.0 * scipy_stats.norm.sf(abs(t_gamma_1)))

    # Lagged ex-ante and 10-year expectations sensitivities
    l4_df = qdf[["pi", "pi_e_l4", "u_gap"]].dropna()
    l4_orig = stats.ols_fit(
        l4_df.loc["1978-01-01":"1999-12-31", "pi"],
        l4_df.loc["1978-01-01":"1999-12-31", ["pi_e_l4", "u_gap"]],
        cov_type="HAC",
        maxlags=4,
    )
    l4_mod = stats.ols_fit(
        l4_df.loc["2000-01-01":"2026-12-31", "pi"],
        l4_df.loc["2000-01-01":"2026-12-31", ["pi_e_l4", "u_gap"]],
        cov_type="HAC",
        maxlags=4,
    )
    l1_df = qdf[["pi", "pi_e_l1", "u_gap"]].dropna()
    l1_mod = stats.ols_fit(
        l1_df.loc["2000-01-01":"2026-12-31", "pi"],
        l1_df.loc["2000-01-01":"2026-12-31", ["pi_e_l1", "u_gap"]],
        cov_type="HAC",
        maxlags=4,
    )
    e10_df = qdf[["pi", "exp10", "u_gap"]].dropna()
    e10_orig = stats.ols_fit(
        e10_df.loc["1982-01-01":"1999-12-31", "pi"],
        e10_df.loc["1982-01-01":"1999-12-31", ["exp10", "u_gap"]],
        cov_type="HAC",
        maxlags=4,
    )
    e10_mod19 = stats.ols_fit(
        e10_df.loc["2000-01-01":"2019-12-31", "pi"],
        e10_df.loc["2000-01-01":"2019-12-31", ["exp10", "u_gap"]],
        cov_type="HAC",
        maxlags=4,
    )
    e10_mod26 = stats.ols_fit(
        e10_df.loc["2000-01-01":"2026-12-31", "pi"],
        e10_df.loc["2000-01-01":"2026-12-31", ["exp10", "u_gap"]],
        cov_type="HAC",
        maxlags=4,
    )

    sd_mich_orig = float(orig_df["pi_e"].std(ddof=1))
    sd_mich_mod = float(mod_df["pi_e"].std(ddof=1))
    sd_exp10_orig = float(qdf.loc["1982-01-01":"1999-12-31", "exp10"].dropna().std(ddof=1))
    sd_exp10_mod = float(qdf.loc["2000-01-01":"2026-12-31", "exp10"].dropna().std(ddof=1))
    t10_sub = qdf.loc["2003-01-01":"2026-12-31", "t10yie"].dropna()

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=2000,
    )
    chow_f = stats.chow_f_test(
        orig_df["pi"],
        orig_df[["pi_e", "u_gap"]],
        mod_df["pi"],
        mod_df[["pi_e", "u_gap"]],
        break_year=2000,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Monthly chart 1978-01..2026-11: explicitly preserves BLS 2025-10 & 2026-10 NaN -> None!
    pi_cpi_m = cpiau.pct_change(12, fill_method=None) * 100.0
    t10yie_m = t10yie.resample("MS").mean()
    m_dates = list(pd.date_range("1978-01-01", "2026-11-01", freq="MS"))

    cpi_pts = _series_to_month_points(pi_cpi_m, m_dates, 3)
    mich_pts = _series_to_month_points(mich, m_dates, 3)
    exp10_pts = _series_to_month_points(exp10, m_dates, 3)
    t10_pts = _series_to_month_points(t10yie_m, m_dates, 3)
    target_pts = [ChartPoint(x=_ts_to_month_label(dt), y=2.0) for dt in m_dates]

    peak_1980_dt = pd.Timestamp(pi_cpi_m.loc["1978-01-01":"1985-12-31"].idxmax())
    peak_2022_dt = pd.Timestamp(pi_cpi_m.loc["2020-01-01":"2026-11-01"].idxmax())

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Month",
        y_label="Realised & expected US inflation",
        y_unit="% YoY",
        zero_baseline=True,
        original_window_band=("1978-01", "1999-12"),
        regime_markers=[
            RegimeMarker(x="1982-01", label="Volcker disinflation"),
            RegimeMarker(x="2000-01", label="Anchored expectations era"),
            RegimeMarker(x="2022-06", label="Post-COVID inflation peak"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_month_label(peak_1980_dt),
                y=_pt_y(cpi_pts, _ts_to_month_label(peak_1980_dt)),
                title=f"1980 CPI peak ({float(pi_cpi_m.loc[peak_1980_dt]):.1f}%)",
                subtitle=f"1978–1999 pass-through γ = {orig_fit['coef']:.2f}",
            ),
            ChartCallout(
                x=_ts_to_month_label(peak_2022_dt),
                y=_pt_y(cpi_pts, _ts_to_month_label(peak_2022_dt)),
                title=f"2022 CPI surge ({float(pi_cpi_m.loc[peak_2022_dt]):.1f}%)",
                subtitle=f"10-yr expectations stayed anchored near {float(exp10.loc[peak_2022_dt]):.1f}%",
            ),
        ],
        series=[
            ChartSeries(
                id="us_cpi_yoy_monthly",
                label="US Headline CPI YoY (monthly, null at 2025-10 & 2026-10 BLS gap)",
                role="focal",
                points=cpi_pts,
            ),
            ChartSeries(
                id="mich_1yr_exp",
                label="University of Michigan 1-yr expected inflation (MICH)",
                role="baseline",
                points=mich_pts,
            ),
            ChartSeries(
                id="cleveland_10yr_exp",
                label="Cleveland Fed 10-yr expected inflation (EXPINF10YR, starts 1982)",
                role="context",
                points=exp10_pts,
            ),
            ChartSeries(
                id="tips_10yr_breakeven",
                label="10-yr TIPS breakeven inflation (T10YIE, starts 2003)",
                role="context",
                points=t10_pts,
            ),
            ChartSeries(
                id="fed_target_2pct",
                label="Federal Reserve 2% inflation target",
                role="threshold",
                points=target_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in cpi_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1978–1999",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "beta_u_gap": round(orig_fit["params"]["u_gap"], 4),
            "sd_mich_pp": round(sd_mich_orig, 3),
            "sd_expinf10yr_pp": round(sd_exp10_orig, 3),
            "lag4_mich_gamma": round(l4_orig["coef"], 4),
            "expinf10yr_gamma_1982_1999": round(e10_orig["coef"], 4),
        },
    )
    mod_stats = PeriodStats(
        window="2000–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "beta_u_gap": round(mod_fit["params"]["u_gap"], 4),
            "t_stat_gamma_eq_1": round(t_gamma_1, 3),
            "p_val_gamma_eq_1": round(p_gamma_1, 4),
            "sd_mich_pp": round(sd_mich_mod, 3),
            "sd_expinf10yr_pp": round(sd_exp10_mod, 3),
            "t10yie_mean_2003_2026_pct": round(float(t10_sub.mean()), 3),
            "t10yie_sd_2003_2026_pp": round(float(t10_sub.std(ddof=1)), 3),
            "lag4_mich_gamma": round(l4_mod["coef"], 4),
            "lag4_mich_p": round(l4_mod["pvalue"], 4),
            "lag1_mich_gamma": round(l1_mod["coef"], 4),
            "expinf10yr_gamma_2000_2019": round(e10_mod19["coef"], 4),
            "expinf10yr_gamma_2000_2026": round(e10_mod26["coef"], 4),
            "chow_f_full_vector_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        cpiau_meta.to_source_record(
            label="FRED US Headline CPI (CPIAUCSL)",
            transformation="12-month YoY % (fill_method=None, preserving 2025-10 & 2026-10 nulls) and quarterly QS YoY %",
        ),
        mich_meta.to_source_record(
            label="FRED University of Michigan 1-yr inflation expectations (MICH)",
            transformation="Quarterly mean (QS) primary expectations regressor (1978–2026)",
        ),
        exp10_meta.to_source_record(
            label="FRED Cleveland Fed 10-yr expected inflation (EXPINF10YR)",
            transformation="Quarterly mean (QS) long-horizon anchoring & pass-through check (1982–2026)",
        ),
        t10yie_meta.to_source_record(
            label="FRED 10-yr TIPS breakeven inflation rate (T10YIE)",
            transformation="Daily resampled to monthly (MS) and quarterly (QS) market expectations (2003–2026)",
        ),
        unrate_meta.to_source_record(
            label="FRED US unemployment rate (UNRATE)",
            transformation="Quarterly mean (QS) slack control without forward-fill on 2025-10-01 gap",
        ),
        nrou_meta.to_source_record(
            label="FRED CBO natural rate of unemployment (NROU)",
            transformation="Inner-joined to UNRATE quarters (clips post-2026 projections)",
        ),
    ]

    ratio = mod_fit["coef"] / orig_fit["coef"]
    verdict_rationale = (
        f"Expected inflation pass-through remains strong, significant, and close to unity "
        f"(γ = {orig_fit['coef']:.3f} in 1978–1999 vs {mod_fit['coef']:.3f} in 2000–2026, "
        f"p = {_fmt_p(mod_fit['pvalue'])}, retention ratio {ratio:.2f} within 0.65–1.35, "
        f"Welch break p = {_fmt_p(brk['p_value'])}; fails to reject H₀: γ = 1 at p = {p_gamma_1:.2f})."
    )

    evolution_narrative = (
        f"Milton Friedman (1968, 1977) and Robert Lucas (1973) transformed macroeconomics by "
        f"showing that any permanent attempt to exploit a static Phillips trade-off embeds itself "
        f"one-for-one into inflation expectations, rendering the long-run Phillips curve vertical. "
        f"Estimating the quarterly expectations-augmented Phillips curve on Michigan one-year "
        f"inflation expectations (MICH) and the CBO unemployment gap across 1978–1999 (n = "
        f"{orig_fit['nobs']}) yields a massive pass-through coefficient of γ = {orig_fit['coef']:.3f} "
        f"(SE {orig_fit['se']:.3f}, p = {_fmt_p(orig_fit['pvalue'])}, R² = {orig_fit['r2']:.3f}).\n\n"
        f"Over 2000–2026 (n = {mod_fit['nobs']}), Friedman's core expectations channel holds intact. "
        f"The modern pass-through slope is γ = {mod_fit['coef']:.3f} (SE {mod_fit['se']:.3f}, "
        f"p = {_fmt_p(mod_fit['pvalue'])}, R² = {mod_fit['r2']:.3f})—retaining {ratio * 100:.1f}% "
        f"of the original estimate with no structural break on γ (Welch t = {brk['statistic']:+.2f}, "
        f"p = {_fmt_p(brk['p_value'])}) and failing to reject exact unity pass-through (t = "
        f"{t_gamma_1:+.2f}, p = {p_gamma_1:.2f}). Notably, controlling for modern expectations also "
        f"restores a clean negative unemployment-gap slope of {mod_fit['params']['u_gap']:.3f}.\n\n"
        f"The major post-2000 institutional evolution is tighter expectation anchoring. Standard "
        f"deviation fell by {(1.0 - sd_mich_mod / sd_mich_orig) * 100:.0f}% on MICH "
        f"({sd_mich_orig:.2f}pp to {sd_mich_mod:.2f}pp) and by {(1.0 - sd_exp10_mod / sd_exp10_orig) * 100:.0f}% "
        f"on 10-year EXPINF10YR ({sd_exp10_orig:.2f}pp to {sd_exp10_mod:.2f}pp), while market "
        f"breakevens (T10YIE) averaged {float(t10_sub.mean()):.2f}% with just {float(t10_sub.std(ddof=1)):.2f}pp "
        f"volatility. Because long-run expectations barely budged during the 2022 inflation surge, "
        f"four-quarter-lagged ex-ante MICH ({l4_mod['coef']:.2f}) and 10-year EXPINF10YR "
        f"({e10_mod26['coef']:.2f}) absorb less short-run supply noise—precisely the payoff of "
        f"credible central bank anchoring."
    )

    return _build_detail(
        rep_id="REP-11",
        original_window="1978–1999",
        modern_window="2000–2026",
        metric_name="Inflation expectations pass-through γ",
        metric_unit="slope γ",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Expected inflation still passes strongly into realised CPI",
        methodology_summary=(
            "Quarterly HAC OLS (maxlags=4) of Headline CPI YoY inflation on Michigan 1-yr expected "
            "inflation (MICH) and CBO unemployment gap across 1978–1999 vs 2000–2026, paired with "
            "ex-ante 4Q-lagged MICH, 10-yr EXPINF10YR, and T10YIE anchoring variance checks. Monthly "
            "CPI series strictly preserves genuine 2025-10 & 2026-10 nulls."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-12 — Taylor (1993) & Clarida-Galí-Gertler (2000): Taylor Rule
# ---------------------------------------------------------------------------


def run_rep_12() -> ReplicationDetail:
    ff, ff_meta = fred.get_series("FEDFUNDS")
    pce, pce_meta = fred.get_series("PCEPILFE")
    gdpc1, gdpc1_meta = fred.get_series("GDPC1")
    gdppot, gdppot_meta = fred.get_series("GDPPOT")
    cbpol_raw, cbpol_meta = bis.get_flow("WS_CBPOL")

    ff_q = ff.resample("QS").mean()
    pi_pce_q = pce.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    # Inner-aligned output gap clips CBO GDPPOT projections beyond realised GDPC1 (2026-07-01)
    y_gap_q = ((gdpc1 - gdppot) / gdppot * 100.0).dropna()
    taylor93_q = 2.0 + pi_pce_q + 0.5 * (pi_pce_q - 2.0) + 0.5 * y_gap_q

    df = pd.concat(
        [
            ff_q.rename("ff"),
            ff_q.shift(1).rename("ff_l1"),
            pi_pce_q.rename("pi"),
            y_gap_q.rename("y_gap"),
            taylor93_q.rename("taylor93"),
        ],
        axis=1,
        sort=True,
    ).dropna(subset=["ff", "pi", "y_gap", "taylor93"])
    df["dev"] = df["ff"] - df["taylor93"]

    pre_volcker = df.loc["1960-01-01":"1979-12-31"]
    orig_df = df.loc["1980-01-01":"2007-12-31"]
    t87_92 = df.loc["1987-01-01":"1992-12-31"]
    t87_07 = df.loc["1987-01-01":"2007-12-31"]
    mod_df = df.loc["2008-01-01":"2026-12-31"]
    zlb_df = df.loc["2008-01-01":"2019-12-31"]
    cov_df = df.loc["2020-01-01":"2026-12-31"]

    orig_fit = stats.ols_fit(orig_df["ff"], orig_df[["pi", "y_gap"]], cov_type="HAC", maxlags=4)
    mod_fit = stats.ols_fit(mod_df["ff"], mod_df[["pi", "y_gap"]], cov_type="HAC", maxlags=4)
    pre_fit = stats.ols_fit(pre_volcker["ff"], pre_volcker[["pi", "y_gap"]], cov_type="HAC", maxlags=4)
    t87_92_fit = stats.ols_fit(t87_92["ff"], t87_92[["pi", "y_gap"]], cov_type="HAC", maxlags=4)
    t87_07_fit = stats.ols_fit(t87_07["ff"], t87_07[["pi", "y_gap"]], cov_type="HAC", maxlags=4)
    zlb_fit = stats.ols_fit(zlb_df["ff"], zlb_df[["pi", "y_gap"]], cov_type="HAC", maxlags=4)
    cov_fit = stats.ols_fit(cov_df["ff"], cov_df[["pi", "y_gap"]], cov_type="HAC", maxlags=4)

    # Inertial Clarida-Galí-Gertler check on 2008–2026
    cgg_df = mod_df.dropna(subset=["ff_l1"])
    cgg_fit = stats.ols_fit(
        cgg_df["ff"], cgg_df[["pi", "y_gap", "ff_l1"]], cov_type="HAC", maxlags=4
    )
    cgg_rho = float(cgg_fit["params"]["ff_l1"])
    cgg_lr_beta = float(cgg_fit["params"]["pi"] / (1.0 - cgg_rho)) if cgg_rho < 0.999 else float("nan")

    rmse_orig = float(np.sqrt(np.mean(orig_df["dev"] ** 2)))
    rmse_t87_92 = float(np.sqrt(np.mean(t87_92["dev"] ** 2)))
    rmse_mod = float(np.sqrt(np.mean(mod_df["dev"] ** 2)))
    rmse_zlb = float(np.sqrt(np.mean(zlb_df["dev"] ** 2)))
    rmse_cov = float(np.sqrt(np.mean(cov_df["dev"] ** 2)))
    worst_dev_dt = pd.Timestamp(cov_df["dev"].idxmin())
    worst_dev_val = float(cov_df.loc[worst_dev_dt, "dev"])

    # BIS WS_CBPOL G4 cross-check
    bis_sub = cbpol_raw.loc[
        (cbpol_raw["FREQ"] == "M") & (cbpol_raw["REF_AREA"].isin({"US", "XM", "GB", "JP"}))
    ]
    bis_m = bis.melt_bis_time_cols(bis_sub, freq="M")
    bis_q_series: dict[str, pd.Series] = {}
    bis_latest: dict[str, float] = {}
    bis_peaks: dict[str, float] = {}
    for code in ("US", "XM", "GB", "JP"):
        sc = bis_m.loc[bis_m["REF_AREA"] == code].set_index("date")["value"].sort_index()
        bis_q_series[code] = sc.resample("QS").mean()
        bis_latest[code] = float(sc.iloc[-1])
        bis_peaks[code] = float(sc.loc["2020-01-01":].max())

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=2008,
    )
    chow_f = stats.chow_f_test(
        orig_df["ff"],
        orig_df[["pi", "y_gap"]],
        mod_df["ff"],
        mod_df[["pi", "y_gap"]],
        break_year=2008,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Chart 1960-Q1..2026-Q3 (single % policy rate y-axis)
    q_dates = list(df.index)
    ff_pts = _series_to_quarter_points(df["ff"], q_dates, 3)
    t93_pts = _series_to_quarter_points(df["taylor93"], q_dates, 3)
    xm_pts = _series_to_quarter_points(bis_q_series["XM"], q_dates, 3)
    gb_pts = _series_to_quarter_points(bis_q_series["GB"], q_dates, 3)

    volcker_dt = pd.Timestamp(df.loc["1979-01-01":"1984-12-31", "ff"].idxmax())

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter",
        y_label="Policy interest rate vs Taylor (1993) prescription",
        y_unit="%",
        zero_baseline=True,
        original_window_band=("1980-Q1", "2007-Q4"),
        regime_markers=[
            RegimeMarker(x="1980-Q1", label="Volcker regime"),
            RegimeMarker(x="2008-Q4", label="Zero lower bound"),
            RegimeMarker(x="2022-Q1", label="Delayed liftoff"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_quarter_label(volcker_dt),
                y=_pt_y(ff_pts, _ts_to_quarter_label(volcker_dt)),
                title=f"Volcker peak ({float(df.loc[volcker_dt, 'ff']):.1f}%)",
                subtitle=f"1980–2007 β_π = {orig_fit['coef']:.2f} (Taylor Principle held)",
            ),
            ChartCallout(
                x=_ts_to_quarter_label(worst_dev_dt),
                y=_pt_y(t93_pts, _ts_to_quarter_label(worst_dev_dt)),
                title=f"Taylor-93 peak ({float(df.loc[worst_dev_dt, 'taylor93']):.2f}%)",
                subtitle=f"Fed funds {float(df.loc[worst_dev_dt, 'ff']):.2f}% trailed by {abs(worst_dev_val):.1f} pp",
            ),
        ],
        series=[
            ChartSeries(
                id="us_fedfunds",
                label="US Effective Federal Funds Rate (FEDFUNDS)",
                role="focal",
                points=ff_pts,
            ),
            ChartSeries(
                id="taylor93_rule",
                label="Canonical Taylor (1993) prescription (Core PCE & CBO gap)",
                role="baseline",
                points=t93_pts,
            ),
            ChartSeries(
                id="bis_xm_cbpol",
                label="Euro Area policy rate (BIS WS_CBPOL, starts 1999)",
                role="context",
                points=xm_pts,
            ),
            ChartSeries(
                id="bis_gb_cbpol",
                label="UK Bank Rate (BIS WS_CBPOL)",
                role="context",
                points=gb_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in ff_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1980–2007",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "beta_y_gap": round(orig_fit["params"]["y_gap"], 4),
            "taylor93_rmse_pp": round(rmse_orig, 3),
            "mean_dev_pp": round(float(orig_df["dev"].mean()), 3),
            "pre_volcker_1960_1979_beta_pi": round(pre_fit["coef"], 4),
            "exact_1987_1992_beta_pi": round(t87_92_fit["coef"], 4),
            "exact_1987_1992_rmse_pp": round(rmse_t87_92, 3),
            "greenspan_1987_2007_beta_pi": round(t87_07_fit["coef"], 4),
        },
    )
    mod_stats = PeriodStats(
        window="2008–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "beta_y_gap": round(mod_fit["params"]["y_gap"], 4),
            "taylor93_rmse_pp": round(rmse_mod, 3),
            "mean_dev_pp": round(float(mod_df["dev"].mean()), 3),
            "zlb_2008_2019_beta_pi": round(zlb_fit["coef"], 4),
            "zlb_2008_2019_rmse_pp": round(rmse_zlb, 3),
            "post_covid_2020_2026_beta_pi": round(cov_fit["coef"], 4),
            "post_covid_2020_2026_rmse_pp": round(rmse_cov, 3),
            "peak_2022_shortfall_pp": round(worst_dev_val, 3),
            "inertial_cgg_rho": round(cgg_rho, 4),
            "inertial_cgg_longrun_beta_pi": _clean_float(cgg_lr_beta, 3),
            "bis_latest_us_pct": round(bis_latest["US"], 2),
            "bis_latest_xm_pct": round(bis_latest["XM"], 2),
            "bis_latest_gb_pct": round(bis_latest["GB"], 2),
            "bis_latest_jp_pct": round(bis_latest["JP"], 2),
            "chow_f_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        ff_meta.to_source_record(
            label="FRED Effective Federal Funds Rate (FEDFUNDS)",
            transformation="Monthly resampled to quarterly mean (QS) through 2026-Q3",
        ),
        pce_meta.to_source_record(
            label="FRED US Core PCE price index (PCEPILFE)",
            transformation="Quarterly mean (QS) 4-quarter YoY % inflation",
        ),
        gdpc1_meta.to_source_record(
            label="FRED US real GDP (GDPC1)",
            transformation="Quarterly level paired with GDPPOT for % output gap through 2026-Q3",
        ),
        gdppot_meta.to_source_record(
            label="FRED CBO real potential GDP (GDPPOT)",
            transformation="Inner-joined to GDPC1 (strictly clips 2026-Q4..2036 projections)",
        ),
        cbpol_meta.to_source_record(
            label="BIS Central Bank Policy Rates (WS_CBPOL)",
            transformation="Filtered FREQ=='M' across US, XM, GB, JP; resampled quarterly (QS) for G4 comparison",
        ),
    ]

    verdict_rationale = (
        f"Static Taylor Principle adherence collapsed after 2008: β_π fell from {orig_fit['coef']:.3f} "
        f"in 1980–2007 (p = {_fmt_p(orig_fit['pvalue'])}) to a statistically null {mod_fit['coef']:.3f} "
        f"in 2008–2026 (p = {_fmt_p(mod_fit['pvalue'])}; |β_mod| < 20% of |β_orig| with p > 0.20, "
        f"Welch break p = {_fmt_p(brk['p_value'])})."
    )

    evolution_narrative = (
        f"John Taylor (1993) and Clarida, Galí, and Gertler (2000) codified the hallmark of modern "
        f"monetary stability: raising nominal policy rates more than one-for-one with inflation "
        f"(β_π > 1, the Taylor Principle) while leaning moderately against output gaps. Estimating the "
        f"static Taylor rule on quarterly Federal Funds, Core PCE inflation, and the CBO output gap "
        f"confirms the Volcker–Greenspan triumph: after a pre-1980 violation (β_π = {pre_fit['coef']:.2f}), "
        f"the 1980–2007 response surged to β_π = {orig_fit['coef']:.2f} (SE {orig_fit['se']:.2f}, "
        f"p = {_fmt_p(orig_fit['pvalue'])}, R² = {orig_fit['r2']:.3f}; exact 1987–1992 Taylor window: "
        f"β_π = {t87_92_fit['coef']:.2f}, RMSE = {rmse_t87_92:.2f}pp).\n\n"
        f"Since 2008, the static contemporaneous Taylor rule has broken down. Across 2008–2026 "
        f"(n = {mod_fit['nobs']}), the estimated inflation response collapses to β_π = {mod_fit['coef']:.2f} "
        f"(SE {mod_fit['se']:.2f}, p = {_fmt_p(mod_fit['pvalue'])}, Welch break p = {_fmt_p(brk['p_value'])}; "
        f"Chow F p = {_fmt_p(chow_f['p_value'])}), while the root-mean-square deviation from Taylor's "
        f"1993 prescription nearly doubles from {rmse_orig:.2f}pp to {rmse_mod:.2f}pp. Two distinct "
        f"forces drove the breakdown: a decade pinned at the zero lower bound ({zlb_fit['coef']:.2f} "
        f"in 2008–2019), followed by the Federal Reserve's delayed response to post-COVID inflation, "
        f"when actual rates trailed Taylor-93 by a record {abs(worst_dev_val):.2f} percentage points "
        f"in {_ts_to_quarter_label(worst_dev_dt)}.\n\n"
        f"Yet central banks did not abandon inflation control altogether; rather, reaction functions "
        f"became highly inertial and forward-guided. Adding a lagged policy-rate term over 2008–2026 "
        f"reveals extreme smoothing (ρ = {cgg_rho:.3f}) with an implied long-run inflation response "
        f"of β_π = {cgg_lr_beta:.2f} as BIS policy rates climbed to peaks of {bis_peaks['US']:.2f}% "
        f"(US), {bis_peaks['GB']:.2f}% (UK), and {bis_peaks['XM']:.2f}% (Euro Area) before easing "
        f"to {bis_latest['US']:.2f}% (US), {bis_latest['GB']:.2f}% (UK), and {bis_latest['XM']:.2f}% "
        f"(Euro Area) by late 2026."
    )

    return _build_detail(
        rep_id="REP-12",
        original_window="1980–2007",
        modern_window="2008–2026",
        metric_name="Taylor rule inflation response β_π",
        metric_unit="slope β_π",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Zero lower bound broke static Taylor rule adherence",
        methodology_summary=(
            "Quarterly HAC OLS (maxlags=4) of FEDFUNDS on Core PCE YoY inflation (PCEPILFE) and "
            "CBO output gap (GDPC1 vs GDPPOT clipped to 2026-Q3) comparing Volcker-Greenspan "
            "1980–2007 (plus exact 1987–1992 Taylor window) against 2008–2026, paired with inertial "
            "Clarida-Galí-Gertler smoothing and BIS WS_CBPOL G4 cross-checks."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-13 — Friedman-Schwartz (1963) / Lucas (1980, 1996): Quantity Theory
# ---------------------------------------------------------------------------


def run_rep_13() -> ReplicationDetail:
    m2sl, m2sl_meta = fred.get_series("M2SL")
    m2v, m2v_meta = fred.get_series("M2V")
    cpiau, cpiau_meta = fred.get_series("CPIAUCSL")
    gdpc1, gdpc1_meta = fred.get_series("GDPC1")
    wb_m_raw, wb_m_meta = worldbank.get_indicator("FM.LBL.BMNY.ZG")
    wb_pi_raw, wb_pi_meta = worldbank.get_indicator("FP.CPI.TOTL.ZG")
    wb_y_raw, wb_y_meta = worldbank.get_indicator("NY.GDP.MKTP.KD.ZG")

    # 1. US low-frequency 5-year (20-quarter) rolling average Lucas (1980) test
    dm2_q = m2sl.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    dy_q = gdpc1.pct_change(4, fill_method=None) * 100.0
    pi_q = cpiau.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    ex_m_q = dm2_q - dy_q

    qdf = pd.concat(
        [pi_q.rename("pi"), ex_m_q.rename("ex_m"), dm2_q.rename("dm2")],
        axis=1,
        sort=True,
    ).dropna()
    roll5 = qdf[["pi", "ex_m"]].rolling(20).mean().dropna()

    orig_df = roll5.loc["1964-01-01":"1990-12-31"]
    mod_df = roll5.loc["1991-01-01":"2026-12-31"]
    mod_pre20 = roll5.loc["1991-01-01":"2019-12-31"]

    orig_fit = stats.ols_fit(orig_df["pi"], orig_df["ex_m"], cov_type="HAC", maxlags=8)
    mod_fit = stats.ols_fit(mod_df["pi"], mod_df["ex_m"], cov_type="HAC", maxlags=8)
    pre20_fit = stats.ols_fit(mod_pre20["pi"], mod_pre20["ex_m"], cov_type="HAC", maxlags=8)

    m2v_orig = m2v.loc["1959-01-01":"1990-12-31"].dropna()
    m2v_mod = m2v.loc["1991-01-01":"2026-12-31"].dropna()
    m2_peak_2020 = float(dm2_q.loc["2020-01-01":"2022-12-31"].max())

    # 2. World Bank cross-country continuously compounded long-run Quantity Theory check
    wb_m = worldbank.filter_countries_only(wb_m_raw)[["iso3", "year", "value"]].rename(columns={"value": "dm"})
    wb_pi = worldbank.filter_countries_only(wb_pi_raw)[["iso3", "year", "value"]].rename(columns={"value": "pi"})
    wb_y = worldbank.filter_countries_only(wb_y_raw)[["iso3", "year", "value"]].rename(columns={"value": "dy"})
    wb_all = wb_m.merge(wb_pi, on=["iso3", "year"]).merge(wb_y, on=["iso3", "year"]).dropna()
    wb_all = wb_all.loc[(wb_all["dm"] > -95.0) & (wb_all["pi"] > -95.0) & (wb_all["dy"] > -95.0)].copy()
    wb_all["l_dm"] = 100.0 * np.log1p(wb_all["dm"] / 100.0)
    wb_all["l_pi"] = 100.0 * np.log1p(wb_all["pi"] / 100.0)
    wb_all["l_dy"] = 100.0 * np.log1p(wb_all["dy"] / 100.0)
    wb_all["l_ex"] = wb_all["l_dm"] - wb_all["l_dy"]

    def _wb_qtm(y0: int, y1: int, max_pi: float | None = None) -> dict[str, Any]:
        sub = wb_all.loc[(wb_all["year"] >= y0) & (wb_all["year"] <= y1)]
        grp = sub.groupby("iso3").agg(n=("l_pi", "count"), pi=("l_pi", "mean"), ex=("l_ex", "mean"))
        grp = grp.loc[grp["n"] >= 5]
        if max_pi is not None:
            grp = grp.loc[grp["pi"] < max_pi]
        return stats.ols_fit(grp["pi"], grp["ex"], cov_type="HC1")

    wb_orig_fit = _wb_qtm(1965, 1990)
    wb_mod_fit = _wb_qtm(1991, 2025)
    wb_low_fit = _wb_qtm(1991, 2025, max_pi=10.0)

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=1991,
    )
    chow_f = stats.chow_f_test(
        orig_df["pi"], orig_df["ex_m"], mod_df["pi"], mod_df["ex_m"], break_year=1991
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Chart 1964-Q4..2026-Q3 (single % YoY 5-yr rolling average axis)
    q_dates = list(roll5.index)
    pi_pts = _series_to_quarter_points(roll5["pi"], q_dates, 3)
    ex_pts = _series_to_quarter_points(roll5["ex_m"], q_dates, 3)
    zero_pts = [ChartPoint(x=_ts_to_quarter_label(dt), y=0.0) for dt in q_dates]

    ex_peak_2020_dt = pd.Timestamp(roll5.loc["2020-01-01":, "ex_m"].idxmax())
    pi_peak_1981_dt = pd.Timestamp(roll5.loc["1975-01-01":"1985-12-31", "pi"].idxmax())

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter (5-year rolling average)",
        y_label="5-year US inflation vs excess M2 money growth",
        y_unit="% per year",
        zero_baseline=True,
        original_window_band=(_ts_to_quarter_label(q_dates[0]), "1990-Q4"),
        regime_markers=[
            RegimeMarker(x="1991-Q1", label="M2 velocity break"),
            RegimeMarker(x="2008-Q4", label="QE reserves era"),
            RegimeMarker(x="2020-Q2", label="Reg D & COVID M2 surge"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_quarter_label(pi_peak_1981_dt),
                y=_pt_y(pi_pts, _ts_to_quarter_label(pi_peak_1981_dt)),
                title=f"1982 CPI 5-yr peak ({float(roll5.loc[pi_peak_1981_dt, 'pi']):.1f}%)",
                subtitle=f"1964–1990 β = {orig_fit['coef']:.2f}; M2 velocity SD just {float(m2v_orig.std(ddof=1)):.3f}",
            ),
            ChartCallout(
                x=_ts_to_quarter_label(ex_peak_2020_dt),
                y=_pt_y(ex_pts, _ts_to_quarter_label(ex_peak_2020_dt)),
                title=f"Post-2020 excess M2 ({float(roll5.loc[ex_peak_2020_dt, 'ex_m']):.1f}%)",
                subtitle=(
                    f"US 1991–2026 β broke to {_fmt_num(mod_fit['coef'], 2, signed=True)}; "
                    f"WB {wb_mod_fit['nobs']}-cty β = {wb_mod_fit['coef']:.2f}"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="us_cpi_5y_ma",
                label="US CPI inflation (5-yr rolling mean)",
                role="focal",
                points=pi_pts,
            ),
            ChartSeries(
                id="us_excess_m2_5y_ma",
                label="US excess M2 growth (ΔM2 − ΔReal GDP, 5-yr rolling mean)",
                role="baseline",
                points=ex_pts,
            ),
            ChartSeries(
                id="zero_line",
                label="Zero growth baseline",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in pi_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1964–1990",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "m2v_mean": round(float(m2v_orig.mean()), 3),
            "m2v_sd": round(float(m2v_orig.std(ddof=1)), 4),
            "m2v_cv": round(float(m2v_orig.std(ddof=1) / m2v_orig.mean()), 4),
            "wb_crosscountry_1965_1990_beta": round(wb_orig_fit["coef"], 4),
            "wb_crosscountry_1965_1990_r2": round(wb_orig_fit["r2"], 4),
            "wb_crosscountry_1965_1990_n": float(wb_orig_fit["nobs"]),
        },
    )
    mod_stats = PeriodStats(
        window="1991–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "m2v_mean": round(float(m2v_mod.mean()), 3),
            "m2v_sd": round(float(m2v_mod.std(ddof=1)), 4),
            "m2v_cv": round(float(m2v_mod.std(ddof=1) / m2v_mod.mean()), 4),
            "us_1991_2019_ex_covid_beta": round(pre20_fit["coef"], 4),
            "m2_yoy_peak_2020_2021_pct": round(m2_peak_2020, 2),
            "wb_crosscountry_1991_2025_beta": round(wb_mod_fit["coef"], 4),
            "wb_crosscountry_1991_2025_r2": round(wb_mod_fit["r2"], 4),
            "wb_crosscountry_1991_2025_n": float(wb_mod_fit["nobs"]),
            "wb_low_inflation_subset_beta": round(wb_low_fit["coef"], 4),
            "wb_low_inflation_subset_n": float(wb_low_fit["nobs"]),
            "chow_f_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        m2sl_meta.to_source_record(
            label="FRED US M2 money stock (M2SL)",
            transformation="Quarterly mean (QS) YoY % growth minus GDPC1 YoY %, smoothed over 20 quarters (notes May 2020 Reg D shift)",
        ),
        m2v_meta.to_source_record(
            label="FRED Velocity of M2 money stock (M2V)",
            transformation="Quarterly velocity dispersion (SD & CV) 1959–1990 vs 1991–2026",
        ),
        cpiau_meta.to_source_record(
            label="FRED US Headline CPI (CPIAUCSL)",
            transformation="Quarterly mean (QS) YoY % with fill_method=None, 20-quarter rolling average",
        ),
        gdpc1_meta.to_source_record(
            label="FRED US real GDP (GDPC1)",
            transformation="4-quarter YoY % real output growth subtracted from M2 growth",
        ),
        wb_m_meta.to_source_record(
            label="World Bank broad money growth % (FM.LBL.BMNY.ZG)",
            transformation="Filtered to real countries; continuously compounded log growth 100*ln(1+g/100) for cross-country QTM",
        ),
        wb_pi_meta.to_source_record(
            label="World Bank CPI inflation % (FP.CPI.TOTL.ZG)",
            transformation="Filtered to real countries; continuously compounded log inflation 1965–2025",
        ),
        wb_y_meta.to_source_record(
            label="World Bank real GDP growth % (NY.GDP.MKTP.KD.ZG)",
            transformation="Filtered to real countries; continuously compounded log real output growth",
        ),
    ]

    verdict_rationale = (
        f"Low-frequency US excess M2 pass-through broke down completely after 1990 "
        f"(β = {orig_fit['coef']:+.3f} in 1964–1990 vs {mod_fit['coef']:+.3f} in 1991–2026, "
        f"p = {_fmt_p(mod_fit['pvalue'])}, Welch break p = {_fmt_p(brk['p_value'])}) as M2 "
        f"velocity volatility quintupled, even though cross-country monetary neutrality holds globally."
    )

    evolution_narrative = (
        f"Milton Friedman, Anna Schwartz (1963), and Robert Lucas (1980, 1996) elevated the quantity "
        f"theory of money to a pillar of monetary economics: once short-run noise is filtered out, "
        f"excess money growth moves one-for-one with inflation provided money velocity stays stable. "
        f"Applying a Lucas-style 20-quarter moving-average filter to US M2 growth minus real GDP "
        f"growth over 1964–1990 (n = {orig_fit['nobs']}) reproduces that textbook relationship "
        f"vividly: β = {orig_fit['coef']:+.3f} (SE {orig_fit['se']:.3f}, p = {_fmt_p(orig_fit['pvalue'])}, "
        f"R² = {orig_fit['r2']:.3f}), underpinned by remarkably calm M2 velocity (mean "
        f"{float(m2v_orig.mean()):.2f}, SD {float(m2v_orig.std(ddof=1)):.3f}).\n\n"
        f"After 1990, financial innovation, interest-bearing reserves, quantitative easing, and the "
        f"Federal Reserve's May 2020 Regulation D reclassification of savings deposits shattered US "
        f"velocity stability. M2 velocity standard deviation jumped more than fivefold to "
        f"{float(m2v_mod.std(ddof=1)):.3f} (plunging to {float(m2v_mod.min()):.2f} during 2020 as "
        f"M2 YoY growth spiked to {m2_peak_2020:.1f}%). Consequently, the 1991–2026 US low-frequency "
        f"slope turned slightly negative at β = {mod_fit['coef']:+.3f} (SE {mod_fit['se']:.3f}, "
        f"p = {_fmt_p(mod_fit['pvalue'])}, Welch break p = {_fmt_p(brk['p_value'])}; Chow F p = "
        f"{_fmt_p(chow_f['p_value'])})—and was already broken before COVID ({pre20_fit['coef']:+.3f} "
        f"across 1991–2019).\n\n"
        f"Yet declaring the quantity theory dead worldwide would misread the evidence. Across our "
        f"World Bank cross-country panel using continuously compounded log growth to guard against "
        f"hyperinflation distortion, long-run excess broad-money growth still maps virtually "
        f"one-for-one into inflation: β = {wb_orig_fit['coef']:.3f} (n = {wb_orig_fit['nobs']}, "
        f"R² = {wb_orig_fit['r2']:.3f}) in 1965–1990 and β = {wb_mod_fit['coef']:.3f} "
        f"(n = {wb_mod_fit['nobs']}, R² = {wb_mod_fit['r2']:.3f}) in 1991–2025—falling to "
        f"{wb_low_fit['coef']:.3f} among low-inflation economies (<10%). Monetary aggregates lose "
        f"signal inside low-inflation, reserve-abundant financial systems, yet remain decisive across "
        f"broad monetary regimes."
    )

    return _build_detail(
        rep_id="REP-13",
        original_window="1964–1990",
        modern_window="1991–2026",
        metric_name="5-year US excess M2 pass-through β",
        metric_unit="slope β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="US money velocity broke while global neutrality survived",
        methodology_summary=(
            f"Lucas (1980) 20-quarter rolling average HAC OLS (maxlags=8) of US CPI YoY inflation on "
            f"excess M2 growth (ΔM2 − ΔReal GDP) across 1964–1990 vs 1991–2026, paired with FRED M2V "
            f"velocity dispersion and World Bank cross-country continuously compounded log-growth "
            f"regressions ({wb_orig_fit['nobs']}–{wb_mod_fit['nobs']} countries)."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-14 — Fisher (1930) / Fama (1975) / Mishkin (1992): The Fisher Effect
# ---------------------------------------------------------------------------


def run_rep_14() -> ReplicationDetail:
    tb3, tb3_meta = fred.get_series("TB3MS")
    gs10, gs10_meta = fred.get_series("GS10")
    cpiau, cpiau_meta = fred.get_series("CPIAUCSL")
    dfii10, dfii10_meta = fred.get_series("DFII10")
    t10yie, t10yie_meta = fred.get_series("T10YIE")
    jst_raw, jst_meta = academic.get_jst()

    tb3_q = tb3.resample("QS").mean()
    gs10_q = gs10.resample("QS").mean()
    pi_q = cpiau.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    dfii10_q = dfii10.resample("QS").mean()

    qdf = pd.concat(
        [
            tb3_q.rename("tb3"),
            gs10_q.rename("gs10"),
            pi_q.rename("pi"),
            dfii10_q.rename("dfii10"),
        ],
        axis=1,
        sort=True,
    )
    main_df = qdf[["tb3", "gs10", "pi"]].dropna()
    main_df["real_short"] = main_df["tb3"] - main_df["pi"]

    orig_df = main_df.loc["1953-01-01":"1990-12-31"]
    mod_df = main_df.loc["2008-01-01":"2026-12-31"]
    sub_53_79 = main_df.loc["1953-01-01":"1979-12-31"]
    sub_80_07 = main_df.loc["1980-01-01":"2007-12-31"]

    orig_fit = stats.ols_fit(orig_df["tb3"], orig_df["pi"], cov_type="HAC", maxlags=4)
    mod_fit = stats.ols_fit(mod_df["tb3"], mod_df["pi"], cov_type="HAC", maxlags=4)
    fit_53_79 = stats.ols_fit(sub_53_79["tb3"], sub_53_79["pi"], cov_type="HAC", maxlags=4)
    fit_80_07 = stats.ols_fit(sub_80_07["tb3"], sub_80_07["pi"], cov_type="HAC", maxlags=4)
    gs10_orig = stats.ols_fit(orig_df["gs10"], orig_df["pi"], cov_type="HAC", maxlags=4)
    gs10_mod = stats.ols_fit(mod_df["gs10"], mod_df["pi"], cov_type="HAC", maxlags=4)

    ar1_orig = stats.ar1_halflife(orig_df["real_short"])
    ar1_mod = stats.ar1_halflife(mod_df["real_short"])

    # Ex-ante market Fisher check: monthly GS10 on T10YIE (2003–2026)
    exante_df = pd.concat(
        [gs10.rename("gs10"), t10yie.resample("MS").mean().rename("t10yie")],
        axis=1,
        sort=True,
    ).dropna()
    exante_fit = stats.ols_fit(exante_df["gs10"], exante_df["t10yie"], cov_type="HAC", maxlags=6)

    # JST 18-country panel FE check (1953–1990 vs 1991–2020 & 2008–2020)
    jst = jst_raw.sort_values(["iso", "year"]).copy()
    jst["yr_diff"] = jst.groupby("iso")["year"].diff()
    jst["pi"] = jst.groupby("iso")["cpi"].pct_change(fill_method=None) * 100.0
    jst.loc[jst["yr_diff"] != 1, "pi"] = np.nan
    jst_c = jst.loc[(jst["year"] >= 1953) & jst["pi"].notna() & (jst["pi"].abs() < 40.0)].copy()
    jst_orig = stats.panel_fe_ols(
        jst_c.loc[jst_c["year"] <= 1990], "stir", ["pi"], entity_col="iso"
    )
    jst_mod91 = stats.panel_fe_ols(
        jst_c.loc[jst_c["year"] >= 1991], "stir", ["pi"], entity_col="iso"
    )
    jst_mod08 = stats.panel_fe_ols(
        jst_c.loc[jst_c["year"] >= 2008], "stir", ["pi"], entity_col="iso"
    )

    # Chow F-test captures BOTH real-rate intercept collapse (+1.30% -> -1.10%) and slope halving
    chow_f = stats.chow_f_test(
        orig_df["tb3"], orig_df["pi"], mod_df["tb3"], mod_df["pi"], break_year=2008
    )
    welch_brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=2008,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        chow_f["p_value"],
    )

    # Chart 1953-Q2..2026-Q4 (single % axis)
    q_dates = list(main_df.index)
    tb3_pts = _series_to_quarter_points(main_df["tb3"], q_dates, 3)
    pi_pts = _series_to_quarter_points(main_df["pi"], q_dates, 3)
    gs10_pts = _series_to_quarter_points(main_df["gs10"], q_dates, 3)
    dfii_pts = _series_to_quarter_points(dfii10_q, q_dates, 3)

    peak_tb3_dt = pd.Timestamp(main_df["tb3"].idxmax())
    latest_dt = q_dates[-1]

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter",
        y_label="Nominal yields, TIPS real yield & CPI inflation",
        y_unit="%",
        zero_baseline=True,
        original_window_band=("1953-Q2", "1990-Q4"),
        regime_markers=[
            RegimeMarker(x="1980-Q1", label="Volcker real-rate peak"),
            RegimeMarker(x="2008-Q4", label="Zero lower bound"),
            RegimeMarker(x="2022-Q1", label="Rate normalisation"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_quarter_label(peak_tb3_dt),
                y=_pt_y(tb3_pts, _ts_to_quarter_label(peak_tb3_dt)),
                title=f"Volcker T-bill peak ({float(main_df.loc[peak_tb3_dt, 'tb3']):.1f}%)",
                subtitle=f"1953–1990 Fisher β = {orig_fit['coef']:.2f} (real rate +{float(orig_df['real_short'].mean()):.2f}%)",
            ),
            ChartCallout(
                x=_ts_to_quarter_label(latest_dt),
                y=_pt_y(tb3_pts, _ts_to_quarter_label(latest_dt)),
                title=f"{_ts_to_quarter_label(latest_dt)} T-bill ({float(main_df.loc[latest_dt, 'tb3']):.2f}%)",
                subtitle=(
                    f"Post-2008 Fisher β halved to {mod_fit['coef']:.2f}; "
                    f"ex-post real rate {_fmt_num(float(mod_df['real_short'].mean()), 2, signed=True)}%"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="us_tb3ms_q",
                label="3-month US Treasury bill yield (TB3MS)",
                role="focal",
                points=tb3_pts,
            ),
            ChartSeries(
                id="us_cpi_yoy_q",
                label="US Headline CPI inflation (YoY %)",
                role="baseline",
                points=pi_pts,
            ),
            ChartSeries(
                id="us_gs10_q",
                label="10-year US Treasury yield (GS10)",
                role="context",
                points=gs10_pts,
            ),
            ChartSeries(
                id="us_dfii10_q",
                label="10-year TIPS real yield (DFII10, starts 2003)",
                role="context",
                points=dfii_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in tb3_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1953–1990",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "real_short_rate_mean_pct": round(float(orig_df["real_short"].mean()), 3),
            "real_short_rate_sd_pct": round(float(orig_df["real_short"].std(ddof=1)), 3),
            "real_short_rate_ar1_rho": round(ar1_orig["rho"], 4),
            "sub_1953_1979_beta": round(fit_53_79["coef"], 4),
            "sub_1980_2007_beta": round(fit_80_07["coef"], 4),
            "gs10_orig_beta": round(gs10_orig["coef"], 4),
            "jst_18ae_1953_1990_stir_beta": round(jst_orig["coef"], 4),
        },
    )
    mod_stats = PeriodStats(
        window="2008–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "real_short_rate_mean_pct": round(float(mod_df["real_short"].mean()), 3),
            "real_short_rate_sd_pct": round(float(mod_df["real_short"].std(ddof=1)), 3),
            "real_short_rate_ar1_rho": round(ar1_mod["rho"], 4),
            "gs10_mod_beta": round(gs10_mod["coef"], 4),
            "gs10_mod_p": round(gs10_mod["pvalue"], 4),
            "exante_gs10_on_t10yie_beta": round(exante_fit["coef"], 4),
            "exante_gs10_on_t10yie_p": round(exante_fit["pvalue"], 5),
            "dfii10_latest_pct": round(float(dfii10.dropna().iloc[-1]), 3),
            "jst_18ae_1991_2020_stir_beta": round(jst_mod91["coef"], 4),
            "jst_18ae_2008_2020_stir_beta": round(jst_mod08["coef"], 4),
            "welch_slope_p": _clip_p(welch_brk["p_value"]),
        },
    )

    data_sources = [
        tb3_meta.to_source_record(
            label="FRED 3-month Treasury bill secondary market rate (TB3MS)",
            transformation="Quarterly mean (QS) dependent variable in Fisher OLS 1953–2026",
        ),
        gs10_meta.to_source_record(
            label="FRED 10-year Treasury constant maturity yield (GS10)",
            transformation="Quarterly mean (QS) long-bond Fisher & monthly ex-ante T10YIE cross-check",
        ),
        cpiau_meta.to_source_record(
            label="FRED US Headline CPI (CPIAUCSL)",
            transformation="Quarterly mean (QS) 4-quarter YoY % inflation with fill_method=None",
        ),
        dfii10_meta.to_source_record(
            label="FRED 10-year TIPS real yield (DFII10)",
            transformation="Daily resampled to quarterly mean (QS) 2003–2026 real-rate anchor",
        ),
        t10yie_meta.to_source_record(
            label="FRED 10-year TIPS breakeven inflation (T10YIE)",
            transformation="Daily resampled to monthly mean (MS) ex-ante Fisher cross-check 2003–2026",
        ),
        jst_meta.to_source_record(
            label="JST Macrohistory R6 18-country rates & CPI (JSTdatasetR6)",
            transformation="Entity fixed-effects panel OLS of stir on annual CPI inflation (|pi| < 40%) across 18 AEs",
        ),
    ]

    verdict_rationale = (
        f"Short-term US Fisher pass-through fell by {(1.0 - mod_fit['coef'] / orig_fit['coef']) * 100:.1f}% "
        f"from β = {orig_fit['coef']:.3f} in 1953–1990 to {mod_fit['coef']:.3f} in 2008–2026 "
        f"(p = {_fmt_p(mod_fit['pvalue'])}) alongside a massive real-rate intercept collapse "
        f"(+{float(orig_df['real_short'].mean()):.2f}% to {float(mod_df['real_short'].mean()):.2f}%; "
        f"Chow F = {float(chow_f['statistic'] or 0.0):.1f}, p = {_fmt_p(chow_f['p_value'])})."
    )

    evolution_narrative = (
        f"Irving Fisher (1930), Eugene Fama (1975), and Frederic Mishkin (1992) established that "
        f"nominal yields rise alongside inflation to preserve real returns, with Mishkin showing "
        f"that the Fisher effect appears most vividly when inflation and rates share common stochastic "
        f"trends. Over Mishkin's 1953–1990 US quarterly sample (n = {orig_fit['nobs']}), three-month "
        f"Treasury bill yields moved strongly with CPI inflation (β = {orig_fit['coef']:.3f}, SE "
        f"{orig_fit['se']:.3f}, p = {_fmt_p(orig_fit['pvalue'])}, R² = {orig_fit['r2']:.3f}; "
        f"1980–2007 sub-regime β = {fit_80_07['coef']:.3f}), keeping average ex-post real short "
        f"rates positive at +{float(orig_df['real_short'].mean()):.2f}%.\n\n"
        f"Across 2008–2026 (n = {mod_fit['nobs']}), the post-GFC zero lower bound and rapid "
        f"2021–2023 inflation surge shifted both the slope and intercept of the Fisher equation. "
        f"Short-term pass-through more than halved to β = {mod_fit['coef']:.3f} (SE {mod_fit['se']:.3f}, "
        f"p = {_fmt_p(mod_fit['pvalue'])}, R² = {mod_fit['r2']:.3f}), while 10-year Treasury "
        f"pass-through on realised CPI weakened further to {gs10_mod['coef']:.3f} (p = "
        f"{_fmt_p(gs10_mod['pvalue'])}). Ex-post real T-bill returns averaged "
        f"{float(mod_df['real_short'].mean()):+.2f}%, driving an overwhelming structural break "
        f"(Chow F = {float(chow_f['statistic'] or 0.0):.1f}, p = {_fmt_p(chow_f['p_value'])}).\n\n"
        f"Two modern cross-checks confirm Mishkin's deeper insight that regime shifts—not the "
        f"extinction of Fisherian pricing—explain the attenuation. First, regressing 10-year Treasury "
        f"yields on market-implied 10-year breakeven expectations (T10YIE, 2003–2026) recovers "
        f"a strong ex-ante Fisher slope of β = {exante_fit['coef']:.2f} (p = {_fmt_p(exante_fit['pvalue'])}), "
        f"with 10-year TIPS real yields normalising up to {float(dfii10.dropna().iloc[-1]):+.2f}% by "
        f"late 2026. Second, across the 18-country JST Macrohistory panel, short-rate Fisher "
        f"pass-through remained positive ({jst_mod08['coef']:.2f} in 2008–2020 vs {jst_orig['coef']:.2f} "
        f"in 1953–1990), confirming that Fisher's law survives in ex-ante expectations even when "
        f"zero-rate floors sever short-run realised pass-through."
    )

    return _build_detail(
        rep_id="REP-14",
        original_window="1953–1990",
        modern_window="2008–2026",
        metric_name="Fisher pass-through slope β (3M T-bill on CPI)",
        metric_unit="slope β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(chow_f),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Zero-rate regimes halved short-term Fisher pass-through after 2008",
        methodology_summary=(
            "Quarterly HAC OLS (maxlags=4) of 3-month Treasury bill yield (TB3MS) on CPI YoY "
            "inflation comparing Mishkin's 1953–1990 window against 2008–2026 with exact Chow "
            "F-test for joint real-rate and slope shift, cross-checked against GS10, ex-ante "
            "T10YIE/DFII10, and JST 18-country fixed-effects panels."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-15 — Estrella & Mishkin (1998): Yield Curve Recession Predictor
# ---------------------------------------------------------------------------


def run_rep_15() -> ReplicationDetail:
    gs10, gs10_meta = fred.get_series("GS10")
    tb3, tb3_meta = fred.get_series("TB3MS")
    usrec, usrec_meta = fred.get_series("USREC")
    t10y3m, t10y3m_meta = fred.get_series("T10Y3M")
    t10y2y, t10y2y_meta = fred.get_series("T10Y2Y")
    recpro, recpro_meta = fred.get_series("RECPROUSM156N")

    # Continuous monthly 10Y-3M spread starting 1953-04 (T10Y3M starts only 1982!)
    spread_m = (gs10 - tb3).dropna()
    df_m = pd.concat(
        [spread_m.rename("spread"), usrec.shift(-12).rename("y_lead12"), usrec.rename("usrec")],
        axis=1,
        sort=True,
    )
    est_df = df_m[["spread", "y_lead12"]].dropna()

    orig_df = est_df.loc["1959-01-01":"1995-12-31"]
    mod_df = est_df.loc["1996-01-01":"2026-12-31"]  # realised outcomes end 2025-11
    pre22_df = est_df.loc["1996-01-01":"2021-12-31"]

    orig_fit = stats.probit_logit_auroc(orig_df["y_lead12"], orig_df["spread"], model="probit")
    mod_fit = stats.probit_logit_auroc(mod_df["y_lead12"], mod_df["spread"], model="probit")
    pre22_fit = stats.probit_logit_auroc(pre22_df["y_lead12"], pre22_df["spread"], model="probit")

    # Out-of-sample AUROC applying 1959–1995 Probit parameters to 1996–2025 predictors
    b0_orig = orig_fit["params"]["const"]
    b1_orig = orig_fit["coef"]
    oos_probs = scipy_stats.norm.cdf(b0_orig + b1_orig * mod_df["spread"].to_numpy(dtype=float))
    oos_auroc = _mann_whitney_auroc(mod_df["y_lead12"].to_numpy(dtype=int), oos_probs)

    n1_o = int((orig_df["y_lead12"] == 1).sum())
    n0_o = int((orig_df["y_lead12"] == 0).sum())
    n1_m = int((mod_df["y_lead12"] == 1).sum())
    n0_m = int((mod_df["y_lead12"] == 0).sum())
    hm_se_o = _hanley_mcneil_se(orig_fit["auroc"], n1_o, n0_o)
    hm_se_m = _hanley_mcneil_se(mod_fit["auroc"], n1_m, n0_m)
    auroc_welch = stats.chow_welch_break_test(
        orig_fit["auroc"], hm_se_o, orig_fit["nobs"], mod_fit["auroc"], hm_se_m, mod_fit["nobs"], 1996
    )

    # 2022–2024 prolonged false-positive inversion audit
    sp_22_25 = spread_m.loc["2022-01-01":"2025-12-31"]
    inv_months_22_24 = int((spread_m.loc["2022-01-01":"2024-12-31"] < 0.0).sum())
    trough_dt = pd.Timestamp(sp_22_25.idxmin())
    trough_val = float(sp_22_25.loc[trough_dt])
    peak_2023_prob_pct = float(100.0 * scipy_stats.norm.cdf(b0_orig + b1_orig * trough_val))
    usrec_22_26_months = int((usrec.loc["2022-01-01":"2026-11-01"] == 1.0).sum())

    t10y2y_m = t10y2y.resample("MS").mean()
    t10y2y_inv_22_24 = int((t10y2y_m.loc["2022-01-01":"2024-12-31"] < 0.0).sum())
    t10y3m_m = t10y3m.resample("MS").mean()
    t10y3m_corr = float(
        pd.concat([spread_m.rename("a"), t10y3m_m.rename("b")], axis=1, sort=True)
        .dropna()
        .corr()
        .iloc[0, 1]
    )
    recpro_peak_22_26 = float(recpro.loc["2022-01-01":].max())

    # Quarterly cross-check
    q_sp = spread_m.resample("QS").mean()
    q_rec = (usrec.resample("QS").max() > 0.0).astype(float)
    q_est = pd.concat([q_sp.rename("sp"), q_rec.shift(-4).rename("y4")], axis=1, sort=True).dropna()
    q_orig = stats.probit_logit_auroc(
        q_est.loc["1959-01-01":"1995-12-31", "y4"], q_est.loc["1959-01-01":"1995-12-31", "sp"], model="probit"
    )
    q_mod = stats.probit_logit_auroc(
        q_est.loc["1996-01-01":"2026-12-31", "y4"], q_est.loc["1996-01-01":"2026-12-31", "sp"], model="probit"
    )

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=1996,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Chart 1959-Q1..2026-Q4 (single pp yield-spread y-axis)
    q_sp_full = spread_m.resample("QS").mean().loc["1959-01-01":"2026-12-31"]
    q_2y_full = t10y2y.resample("QS").mean()
    q_dates = list(q_sp_full.index)

    sp_pts = _series_to_quarter_points(q_sp_full, q_dates, 3)
    y2_pts = _series_to_quarter_points(q_2y_full, q_dates, 3)
    zero_pts = [ChartPoint(x=_ts_to_quarter_label(dt), y=0.0) for dt in q_dates]

    q_trough_23 = pd.Timestamp(q_sp_full.loc["2022-01-01":"2024-12-31"].idxmin())
    q_trough_81 = pd.Timestamp(q_sp_full.loc["1978-01-01":"1983-12-31"].idxmin())

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter",
        y_label="US Treasury yield-curve spread (10Y − 3M & 10Y − 2Y)",
        y_unit="pp",
        zero_baseline=True,
        original_window_band=("1959-Q1", "1995-Q4"),
        regime_markers=[
            RegimeMarker(x="2001-Q1", label="2001 recession"),
            RegimeMarker(x="2008-Q1", label="2008 GFC"),
            RegimeMarker(x="2020-Q1", label="2020 COVID"),
            RegimeMarker(x="2023-Q2", label="2022–24 false positive"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_quarter_label(q_trough_81),
                y=_pt_y(sp_pts, _ts_to_quarter_label(q_trough_81)),
                title=f"Volcker inversion ({_fmt_num(float(q_sp_full.loc[q_trough_81]), 2)} pp)",
                subtitle=f"1959–1995 Probit AUROC = {orig_fit['auroc']:.3f}",
            ),
            ChartCallout(
                x=_ts_to_quarter_label(q_trough_23),
                y=_pt_y(sp_pts, _ts_to_quarter_label(q_trough_23)),
                title=f"2023-Q2 spread ({_fmt_num(float(q_sp_full.loc[q_trough_23]), 2)} pp)",
                subtitle=(
                    f"{inv_months_22_24}-month inversion ({trough_dt.strftime('%b %Y')} trough "
                    f"{_fmt_num(trough_val, 2)} pp), {usrec_22_26_months} recessions; "
                    f"AUROC {mod_fit['auroc']:.3f}"
                ),
            ),
        ],
        series=[
            ChartSeries(
                id="us_spread_10y3m",
                label="10-year minus 3-month Treasury spread (GS10 − TB3MS)",
                role="focal",
                points=sp_pts,
            ),
            ChartSeries(
                id="us_spread_10y2y",
                label="10-year minus 2-year Treasury spread (T10Y2Y, starts 1976)",
                role="context",
                points=y2_pts,
            ),
            ChartSeries(
                id="inversion_threshold",
                label="Yield-curve inversion threshold (0.0 pp)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in sp_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1959–1995",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["pseudo_r2"],
        extra={
            "auroc": round(orig_fit["auroc"], 4),
            "hanley_mcneil_se": round(hm_se_o, 4),
            "gini_2auc_minus_1": round(2.0 * orig_fit["auroc"] - 1.0, 4),
            "n_recession_months": float(n1_o),
            "quarterly_auroc": round(q_orig["auroc"], 4),
        },
    )
    mod_stats = PeriodStats(
        window="1996–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["pseudo_r2"],
        extra={
            "auroc": round(mod_fit["auroc"], 4),
            "oos_auroc": round(oos_auroc, 4),
            "hanley_mcneil_se": round(hm_se_m, 4),
            "auroc_welch_break_p": _clip_p(auroc_welch["p_value"]),
            "gini_2auc_minus_1": round(2.0 * mod_fit["auroc"] - 1.0, 4),
            "n_recession_months": float(n1_m),
            "pre_2022_1996_2021_coef": round(pre22_fit["coef"], 4),
            "pre_2022_1996_2021_auroc": round(pre22_fit["auroc"], 4),
            "inversion_2022_2024_months": float(inv_months_22_24),
            "inversion_2022_2024_recession_months": float(usrec_22_26_months),
            "inversion_trough_pp": round(trough_val, 3),
            "peak_2023_implied_rec_prob_pct": round(peak_2023_prob_pct, 2),
            "t10y2y_inversion_months_2022_2024": float(t10y2y_inv_22_24),
            "t10y3m_overlap_corr": round(t10y3m_corr, 4),
            "recpro_peak_2022_2026_pct": round(recpro_peak_22_26, 2),
            "quarterly_auroc": round(q_mod["auroc"], 4),
        },
    )

    data_sources = [
        gs10_meta.to_source_record(
            label="FRED 10-year Treasury constant maturity yield (GS10)",
            transformation="Monthly yield used to construct continuous 1953–2026 10Y-3M spread (GS10 − TB3MS)",
        ),
        tb3_meta.to_source_record(
            label="FRED 3-month Treasury bill rate (TB3MS)",
            transformation="Subtracted from GS10 for continuous monthly & quarterly 10Y-3M yield spread",
        ),
        usrec_meta.to_source_record(
            label="FRED NBER US recession indicator (USREC)",
            transformation="Led 12 months forward (t + 12) for Estrella-Mishkin 4-quarter Probit target",
        ),
        t10y3m_meta.to_source_record(
            label="FRED 10Y minus 3M daily spread (T10Y3M)",
            transformation="Daily resampled to monthly (MS) cross-check against GS10 − TB3MS (1982–2026)",
        ),
        t10y2y_meta.to_source_record(
            label="FRED 10Y minus 2Y daily spread (T10Y2Y)",
            transformation="Daily resampled to monthly/quarterly (MS/QS) secondary inversion tracker (1976–2026)",
        ),
        recpro_meta.to_source_record(
            label="FRED Chauvet-Piger smoothed recession probabilities (RECPROUSM156N)",
            transformation="Modern 2022–2026 recession confirmation cross-check",
        ),
    ]

    slope_drop_pct = (1.0 - mod_fit["coef"] / orig_fit["coef"]) * 100.0
    verdict_rationale = (
        f"The 12-month-ahead Probit yield-spread slope halved from β = {orig_fit['coef']:.3f} "
        f"(AUROC {orig_fit['auroc']:.3f}) in 1959–1995 to β = {mod_fit['coef']:.3f} (AUROC "
        f"{mod_fit['auroc']:.3f}) in 1996–2026 (drop {slope_drop_pct:.1f}%, Welch break "
        f"p = {_fmt_p(brk['p_value'])}; Hanley–McNeil AUROC break p = {_fmt_p(auroc_welch['p_value'])}), "
        f"driven by the {inv_months_22_24}-month 2022–2024 false-positive inversion."
    )

    evolution_narrative = (
        f"Arturo Estrella and Frederic Mishkin (1998) established the 10-year minus 3-month "
        f"Treasury spread as macroeconomics' most celebrated recession indicator. Re-estimating their "
        f"12-month-ahead monthly Probit on continuous GS10 − TB3MS and NBER recession dates over "
        f"1959–1995 (n = {orig_fit['nobs']}, {n1_o} recession months) replicates their headline "
        f"benchmark with remarkable fidelity: the Probit slope is β = {orig_fit['coef']:.3f} "
        f"(SE {orig_fit['se']:.3f}, p = {_fmt_p(orig_fit['pvalue'])}, McFadden pseudo-R² = "
        f"{orig_fit['pseudo_r2']:.3f}) and ROC discrimination reaches AUROC = {orig_fit['auroc']:.3f}.\n\n"
        f"Extending the sample through 1996–2026 (predictors through November 2025 with realised "
        f"recession outcomes through November 2026, n = {mod_fit['nobs']}, {n1_m} recession months) "
        f"uncovers a sharp structural degradation. Although the spread remains statistically "
        f"significant (β = {mod_fit['coef']:.3f}, SE {mod_fit['se']:.3f}, p = "
        f"{_fmt_p(mod_fit['pvalue'])}), its Probit sensitivity dropped by {slope_drop_pct:.1f}% "
        f"(Welch break p = {_fmt_p(brk['p_value'])}) and AUROC slid from {orig_fit['auroc']:.3f} "
        f"to {mod_fit['auroc']:.3f} (out-of-sample {oos_auroc:.3f}; Hanley–McNeil p = "
        f"{_fmt_p(auroc_welch['p_value'])}), cutting excess Gini discrimination (2×AUROC − 1) by "
        f"{(1.0 - (2 * mod_fit['auroc'] - 1) / (2 * orig_fit['auroc'] - 1)) * 100:.1f}%.\n\n"
        f"Sub-sample decomposition isolates the exact culprit: through 2021, the signal barely "
        f"deteriorated (1996–2021 β = {pre22_fit['coef']:.3f}, AUROC = {pre22_fit['auroc']:.3f}), "
        f"cleanly anticipating 2001, 2008, and 2020. It was the historic 2022–2024 inversion—"
        f"{inv_months_22_24} consecutive inverted months on 10Y−3M ({t10y2y_inv_22_24} on T10Y2Y), "
        f"troughing at {trough_val:.2f}pp in {_ts_to_month_label(trough_dt)} with a "
        f"{peak_2023_prob_pct:.1f}% original-model recession probability yet {usrec_22_26_months} "
        f"NBER recession months through late 2026—that broke the indicator's spotless record. Fixed-rate "
        f"pandemic mortgage locking, fiscal deficits, and rapid disinflation allowed the US economy "
        f"to absorb severe short-rate tightening without contracting."
    )

    return _build_detail(
        rep_id="REP-15",
        original_window="1959–1995",
        modern_window="1996–2026",
        metric_name="Probit yield-spread slope β (12m ahead)",
        metric_unit="probit β",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Historic 2022–2024 inversion weakened yield-curve recession signal",
        methodology_summary=(
            "Estrella-Mishkin (1998) monthly Probit predicting NBER USREC 12 months ahead from "
            "continuous GS10 − TB3MS spread (1959–1995 vs 1996–2026, realised predictors through "
            "2025-11) with Mann-Whitney AUROC, Hanley-McNeil SE, 1996–2021 pre-inversion split, "
            "and T10Y3M/T10Y2Y/RECPROUSM156N diagnostics."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-16 — Stock & Watson (2002): Business Cycle Volatility & Great Moderation
# ---------------------------------------------------------------------------


def run_rep_16() -> ReplicationDetail:
    gdpc1, gdpc1_meta = fred.get_series("GDPC1")
    indpro, indpro_meta = fred.get_series("INDPRO")
    cpiau, cpiau_meta = fred.get_series("CPIAUCSL")

    gdp_g = (400.0 * np.log(gdpc1).diff(1)).dropna()
    ip_g = (400.0 * np.log(indpro.resample("QS").mean()).diff(1)).dropna()
    pi_g = (cpiau.resample("QS").mean().pct_change(4, fill_method=None) * 100.0).dropna()
    yoy_gdp = (100.0 * np.log(gdpc1).diff(4)).dropna()

    pre_mod = gdp_g.loc["1953-01-01":"1983-12-31"]
    orig_gm = gdp_g.loc["1984-01-01":"2002-12-31"]
    full_gm = gdp_g.loc["1984-01-01":"2007-12-31"]
    mod_all = gdp_g.loc["2008-01-01":"2026-12-31"]
    mod_08_19 = gdp_g.loc["2008-01-01":"2019-12-31"]
    mod_20_26 = gdp_g.loc["2020-01-01":"2026-12-31"]
    covid_q = pd.DatetimeIndex(["2020-04-01", "2020-07-01"])
    mod_ex_cov = mod_all.drop(index=covid_q, errors="ignore")

    sd_pre = float(pre_mod.std(ddof=1))
    sd_orig = float(orig_gm.std(ddof=1))
    sd_full_gm = float(full_gm.std(ddof=1))
    sd_mod = float(mod_all.std(ddof=1))
    sd_ex_cov = float(mod_ex_cov.std(ddof=1))

    se_orig = sd_orig / math.sqrt(2.0 * (len(orig_gm) - 1))
    se_mod = sd_mod / math.sqrt(2.0 * (len(mod_all) - 1))

    # Exact two-sided variance-ratio F-test: 1984–2002 vs 1953–1983, and 2008–2026 vs 1984–2002
    def _var_ratio_f(s1: pd.Series, s2: pd.Series) -> tuple[float, float]:
        v1 = float(s1.var(ddof=1))
        v2 = float(s2.var(ddof=1))
        f_stat = v2 / v1
        df1 = len(s2) - 1
        df2 = len(s1) - 1
        p_two = 2.0 * min(float(scipy_stats.f.cdf(f_stat, df1, df2)), float(scipy_stats.f.sf(f_stat, df1, df2)))
        return f_stat, float(min(1.0, max(0.0, p_two)))

    f_orig_vs_pre, p_orig_vs_pre = _var_ratio_f(pre_mod, orig_gm)
    f_mod_vs_orig, p_mod_vs_orig = _var_ratio_f(orig_gm, mod_all)
    _, p_ex_cov_vs_pre = _var_ratio_f(pre_mod, mod_ex_cov)
    _, p_levene_ex_cov = scipy_stats.levene(full_gm.to_numpy(), mod_ex_cov.to_numpy(), center="median")

    # INDPRO & CPI cross-checks
    ip_pre = float(ip_g.loc["1953-01-01":"1983-12-31"].std(ddof=1))
    ip_gm = float(ip_g.loc["1984-01-01":"2007-12-31"].std(ddof=1))
    ip_mod = float(ip_g.loc["2008-01-01":"2026-12-31"].std(ddof=1))
    ip_mod_ex = float(ip_g.loc["2008-01-01":"2026-12-31"].drop(index=covid_q, errors="ignore").std(ddof=1))
    pi_pre = float(pi_g.loc["1953-01-01":"1983-12-31"].std(ddof=1))
    pi_gm = float(pi_g.loc["1984-01-01":"2007-12-31"].std(ddof=1))
    pi_mod = float(pi_g.loc["2008-01-01":"2026-12-31"].std(ddof=1))

    brk = StructuralBreakTest(
        test_name="Two-Sided Variance-Ratio F-Test (2008–2026 vs 1984–2002)",
        statistic=round(f_mod_vs_orig, 4),
        p_value=_clip_p(p_mod_vs_orig),
        break_year=2008,
    )
    verdict = stats.classify_verdict(
        sd_orig,
        sd_mod,
        _clip_p(p_mod_vs_orig),
        _clip_p(p_mod_vs_orig),
    )

    # Chart 1957-Q1..2026-Q3: Rolling 10-yr (40-quarter) GDP growth SD vs ex-COVID SD
    roll_sd = gdp_g.rolling(40).std(ddof=1).loc["1957-01-01":"2026-12-31"]
    gdp_ex_cov = gdp_g.copy()
    gdp_ex_cov.loc[gdp_ex_cov.index.isin(covid_q)] = np.nan
    roll_sd_ex = gdp_ex_cov.rolling(40, min_periods=36).std(ddof=1).loc["1957-01-01":"2026-12-31"]

    q_dates = list(roll_sd.index)
    focal_pts = _series_to_quarter_points(roll_sd, q_dates, 3)
    ex_pts = _series_to_quarter_points(roll_sd_ex, q_dates, 3)
    pre_pts = [ChartPoint(x=_ts_to_quarter_label(dt), y=round(sd_pre, 3)) for dt in q_dates]

    trough_dt = pd.Timestamp(roll_sd.loc["1990-01-01":"2020-01-01"].idxmin())
    spike_dt = pd.Timestamp(roll_sd.loc["2020-01-01":].idxmax())

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter (10-year trailing window end)",
        y_label="10-year rolling real GDP growth standard deviation",
        y_unit="% annualised",
        zero_baseline=True,
        original_window_band=("1984-Q1", "2002-Q4"),
        regime_markers=[
            RegimeMarker(x="1984-Q1", label="Great Moderation start"),
            RegimeMarker(x="2008-Q1", label="Global Financial Crisis"),
            RegimeMarker(x="2020-Q2", label="COVID-19 lockdown shock"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_quarter_label(trough_dt),
                y=_pt_y(focal_pts, _ts_to_quarter_label(trough_dt)),
                title=f"Moderation trough ({float(roll_sd.loc[trough_dt]):.2f}%)",
                subtitle=f"1984–2002 SD fell {(1.0 - sd_orig / sd_pre) * 100:.1f}% vs 1953–1983",
            ),
            ChartCallout(
                x=_ts_to_quarter_label(spike_dt),
                y=_pt_y(focal_pts, _ts_to_quarter_label(spike_dt)),
                title=f"COVID tail spike ({float(roll_sd.loc[spike_dt]):.2f}%)",
                subtitle=f"Ex-2020Q2/Q3 SD stayed calm at {sd_ex_cov:.2f}%",
            ),
        ],
        series=[
            ChartSeries(
                id="gdp_roll10_sd",
                label="US real GDP growth 10-yr rolling SD (all quarters)",
                role="focal",
                points=focal_pts,
            ),
            ChartSeries(
                id="gdp_roll10_sd_ex_covid",
                label="US real GDP growth 10-yr rolling SD (excluding 2020-Q2/Q3)",
                role="baseline",
                points=ex_pts,
            ),
            ChartSeries(
                id="pre_1984_sd_benchmark",
                label=f"Pre-1984 volatility benchmark ({sd_pre:.2f}%)",
                role="threshold",
                points=pre_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in focal_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1984–2002",
        n_obs=int(len(orig_gm)),
        estimate=sd_orig,
        std_error=se_orig,
        p_value=_clip_p(p_orig_vs_pre),
        r_squared=None,
        extra={
            "pre_moderation_1953_1983_sd": round(sd_pre, 3),
            "sd_ratio_vs_1953_1983": round(sd_orig / sd_pre, 4),
            "great_mod_1984_2007_sd": round(sd_full_gm, 3),
            "indpro_1953_1983_sd": round(ip_pre, 3),
            "indpro_1984_2007_sd": round(ip_gm, 3),
            "cpi_1953_1983_sd": round(pi_pre, 3),
            "cpi_1984_2007_sd": round(pi_gm, 3),
            "yoy_gdp_1984_2007_sd": round(float(yoy_gdp.loc["1984-01-01":"2007-12-31"].std(ddof=1)), 3),
        },
    )
    mod_stats = PeriodStats(
        window="2008–2026",
        n_obs=int(len(mod_all)),
        estimate=sd_mod,
        std_error=se_mod,
        p_value=_clip_p(p_mod_vs_orig),
        r_squared=None,
        extra={
            "ex_covid_2008_2026_sd": round(sd_ex_cov, 3),
            "ex_covid_vs_1953_1983_f_p": _clip_p(p_ex_cov_vs_pre),
            "levene_ex_covid_vs_1984_2007_p": round(float(p_levene_ex_cov), 4),
            "sub_2008_2019_sd": round(float(mod_08_19.std(ddof=1)), 3),
            "sub_2020_2026_sd": round(float(mod_20_26.std(ddof=1)), 3),
            "covid_2020q2_growth_pct": round(float(gdp_g.loc["2020-04-01"]), 2),
            "covid_2020q3_growth_pct": round(float(gdp_g.loc["2020-07-01"]), 2),
            "indpro_2008_2026_sd": round(ip_mod, 3),
            "indpro_2008_2026_ex_covid_sd": round(ip_mod_ex, 3),
            "cpi_2008_2026_sd": round(pi_mod, 3),
            "yoy_gdp_2008_2026_sd": round(float(yoy_gdp.loc["2008-01-01":"2026-12-31"].std(ddof=1)), 3),
        },
    )

    data_sources = [
        gdpc1_meta.to_source_record(
            label="FRED US real GDP (GDPC1)",
            transformation="Annualised quarterly log growth 400*Δln(GDPC1) and 40-quarter rolling SD through 2026-Q3",
        ),
        indpro_meta.to_source_record(
            label="FRED US Industrial Production Index (INDPRO)",
            transformation="Quarterly mean (QS) annualised log growth SD cross-check",
        ),
        cpiau_meta.to_source_record(
            label="FRED US Headline CPI (CPIAUCSL)",
            transformation="Quarterly mean (QS) YoY % inflation volatility cross-check (fill_method=None)",
        ),
    ]

    verdict_rationale = (
        f"Headline US quarterly GDP growth volatility surged {sd_mod / sd_orig:.2f}× from "
        f"{sd_orig:.2f}% in 1984–2002 to {sd_mod:.2f}% in 2008–2026 (Variance-Ratio F = "
        f"{f_mod_vs_orig:.2f}, p = {_fmt_p(p_mod_vs_orig)}), though removing the two pandemic "
        f"lockdown quarters (2020-Q2/Q3) restores tranquil Great Moderation volatility ({sd_ex_cov:.2f}%)."
    )

    evolution_narrative = (
        f"James Stock and Mark Watson (2002) documented one of the defining stylised facts of "
        f"modern macroeconomics: starting in 1984, US real GDP growth volatility fell roughly in "
        f"half. Recomputing annualised quarterly log real GDP growth (400 × Δln GDPC1) reproduces "
        f"their finding to the decimal: the standard deviation dropped {(1.0 - sd_orig / sd_pre) * 100:.1f}% "
        f"from {sd_pre:.2f}% over 1953–1983 (n = {len(pre_mod)}) to {sd_orig:.2f}% over 1984–2002 "
        f"(n = {len(orig_gm)}, Variance-Ratio F p = {_fmt_p(p_orig_vs_pre)}), and eased further to "
        f"{sd_full_gm:.2f}% through 2007 alongside a parallel drop in industrial production volatility "
        f"({ip_pre:.2f}% to {ip_gm:.2f}%).\n\n"
        f"On headline statistics across 2008–2026 (n = {len(mod_all)}), the Great Moderation appears "
        f"to have ended violently: quarterly real GDP growth volatility vaulted to {sd_mod:.2f}%—"
        f"{sd_mod / sd_orig:.2f}× the 1984–2002 era and even above the 1953–1983 pre-moderation "
        f"benchmark (Variance-Ratio F = {f_mod_vs_orig:.2f}, p = {_fmt_p(p_mod_vs_orig)}). Industrial "
        f"production volatility mirrored the jump, rebounding to {ip_mod:.2f}%.\n\n"
        f"Decomposition, however, reveals a critical structural subtlety: the post-2008 turbulence "
        f"is overwhelmingly a story of rare, exogenous fat-tail shocks rather than a return to "
        f"1970s-style cyclical stop-go instability. Two extraordinary pandemic lockdown quarters—"
        f"2020-Q2 ({float(gdp_g.loc['2020-04-01']):+.1f}%) and 2020-Q3 ({float(gdp_g.loc['2020-07-01']):+.1f}%)—"
        f"drive almost the entire variance spike. Excluding just those two quarters lowers 2008–2026 "
        f"GDP volatility to {sd_ex_cov:.2f}%, still {(1.0 - sd_ex_cov / sd_pre) * 100:.1f}% calmer "
        f"than 1953–1983 (F p = {_fmt_p(p_ex_cov_vs_pre)}) and statistically indistinguishable from "
        f"1984–2007 on a robust Levene median test (p = {float(p_levene_ex_cov):.3f}). The baseline "
        f"business cycle stayed moderated, punctuated by extreme systemic tail events."
    )

    return _build_detail(
        rep_id="REP-16",
        original_window="1984–2002",
        modern_window="2008–2026",
        metric_name="Quarterly real GDP growth standard deviation",
        metric_unit="% annualised",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=brk,
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Extreme shocks disrupted Great Moderation while baseline stayed calm",
        methodology_summary=(
            "Stock-Watson (2002) annualised quarterly log real GDP growth SD (400*Δln GDPC1) "
            "comparing 1984–2002 (benchmarked vs 1953–1983) against 2008–2026 via exact two-sided "
            "Variance-Ratio F-tests, Brown-Forsythe Levene tests, explicit 2020-Q2/Q3 COVID outlier "
            "decomposition, and INDPRO / CPIAUCSL cross-checks."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-17 — Hamilton (1983) & Kilian (2009): Oil Shocks & US Output
# ---------------------------------------------------------------------------


def run_rep_17() -> ReplicationDetail:
    wti, wti_meta = fred.get_series("WTISPLC")
    mcoil, mcoil_meta = fred.get_series("MCOILWTICO")
    gdpc1, gdpc1_meta = fred.get_series("GDPC1")
    cpiau, cpiau_meta = fred.get_series("CPIAUCSL")
    usrec, usrec_meta = fred.get_series("USREC")

    wti_q = wti.resample("QS").mean()
    log_oil = 100.0 * np.log(wti_q)
    # Hamilton (1996) 4-quarter & Hamilton (2003) 12-quarter Net Oil Price Increases
    max_prev4 = log_oil.shift(1).rolling(4).max()
    nopi4 = (log_oil - max_prev4).clip(lower=0.0)
    max_prev12 = log_oil.shift(1).rolling(12).max()
    nopi12 = (log_oil - max_prev12).clip(lower=0.0)

    y_fwd4 = 100.0 * (np.log(gdpc1.shift(-4)) - np.log(gdpc1))
    dy0 = 400.0 * np.log(gdpc1).diff(1)

    df = pd.concat(
        [
            y_fwd4.rename("y_fwd4"),
            nopi4.rename("nopi4"),
            nopi12.rename("nopi12"),
            dy0.rename("dy0"),
            wti_q.rename("wti"),
        ],
        axis=1,
        sort=True,
    )
    main_df = df[["y_fwd4", "nopi4", "dy0"]].dropna()

    orig_df = main_df.loc["1948-01-01":"1980-12-31"]
    sub_48_85 = main_df.loc["1948-01-01":"1985-12-31"]
    mid_df = main_df.loc["1986-01-01":"2009-12-31"]
    mod_df = main_df.loc["2010-01-01":"2026-12-31"]  # realised predictors end 2025-Q3

    orig_fit = stats.ols_fit(orig_df["y_fwd4"], orig_df[["nopi4", "dy0"]], cov_type="HAC", maxlags=4)
    fit_48_85 = stats.ols_fit(sub_48_85["y_fwd4"], sub_48_85[["nopi4", "dy0"]], cov_type="HAC", maxlags=4)
    mid_fit = stats.ols_fit(mid_df["y_fwd4"], mid_df[["nopi4", "dy0"]], cov_type="HAC", maxlags=4)
    mod_fit = stats.ols_fit(mod_df["y_fwd4"], mod_df[["nopi4", "dy0"]], cov_type="HAC", maxlags=4)

    # NOPI-12Q check
    n12_df = df[["y_fwd4", "nopi12", "dy0"]].dropna()
    n12_orig = stats.ols_fit(
        n12_df.loc["1949-01-01":"1980-12-31", "y_fwd4"],
        n12_df.loc["1949-01-01":"1980-12-31", ["nopi12", "dy0"]],
        cov_type="HAC",
        maxlags=4,
    )
    n12_mod = stats.ols_fit(
        n12_df.loc["2010-01-01":"2026-12-31", "y_fwd4"],
        n12_df.loc["2010-01-01":"2026-12-31", ["nopi12", "dy0"]],
        cov_type="HAC",
        maxlags=4,
    )

    # Post-war recession incidence check (1948–1980): share of recession onsets preceded by NOPI4 > 0
    rec_q = (usrec.resample("QS").max() > 0.0).astype(int)
    rec_starts = rec_q.loc[(rec_q == 1) & (rec_q.shift(1) == 0)].index
    rec_48_80 = [dt for dt in rec_starts if pd.Timestamp("1948-01-01") <= dt <= pd.Timestamp("1980-12-31")]
    preceded_cnt = 0
    for dt in rec_48_80:
        win = nopi4.loc[dt - pd.DateOffset(months=12) : dt]
        if float(win.max()) > 0.0:
            preceded_cnt += 1

    # Overlap correlation between WTISPLC & MCOILWTICO (1986–2026) and oil-CPI pass-through
    wti_mcoil_corr = float(
        pd.concat([wti.rename("a"), mcoil.rename("b")], axis=1, sort=True).dropna().corr().iloc[0, 1]
    )
    pi_q = cpiau.resample("QS").mean().pct_change(4, fill_method=None) * 100.0
    cpi_oil_mod = pd.concat([pi_q.rename("pi"), nopi4.rename("nopi4")], axis=1, sort=True).dropna().loc["2010-01-01":]
    cpi_oil_fit = stats.ols_fit(cpi_oil_mod["pi"], cpi_oil_mod["nopi4"], cov_type="HAC", maxlags=4)

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=2010,
    )
    chow_f = stats.chow_f_test(
        orig_df["y_fwd4"],
        orig_df[["nopi4", "dy0"]],
        mod_df["y_fwd4"],
        mod_df[["nopi4", "dy0"]],
        break_year=2010,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Chart: Rolling 12-year (48-quarter) Hamilton NOPI-4Q -> 4Q GDP slope starting post-1973 OPEC
    # market pricing (1974-Q1..2025-Q3) to avoid pre-1973 fixed-price denominator distortion
    roll_beta: dict[pd.Timestamp, float] = {}
    for i in range(47, len(main_df)):
        dt_end = main_df.index[i]
        if dt_end < pd.Timestamp("1974-01-01"):
            continue
        win = main_df.iloc[i - 47 : i + 1]
        if int((win["nopi4"] > 0.0).sum()) >= 6 and float(win["nopi4"].std()) > 1.0:
            fit_w = stats.ols_fit(win["y_fwd4"], win[["nopi4", "dy0"]], cov_type="nonrobust")
            roll_beta[dt_end] = float(fit_w["coef"])
    roll_s = pd.Series(roll_beta).sort_index()
    q_dates = list(roll_s.index)

    focal_pts = _series_to_quarter_points(roll_s, q_dates, 4)
    zero_pts = [ChartPoint(x=_ts_to_quarter_label(dt), y=0.0) for dt in q_dates]

    trough_dt = pd.Timestamp(roll_s.loc["1974-01-01":"1985-12-31"].idxmin())
    end_dt = q_dates[-1]
    trough_x = _ts_to_quarter_label(trough_dt)
    end_x = _ts_to_quarter_label(end_dt)

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter (12-year trailing window end)",
        y_label="4-quarter GDP response to Hamilton NOPI-4Q oil shock",
        y_unit="pp per 1% oil spike",
        zero_baseline=True,
        original_window_band=(_ts_to_quarter_label(q_dates[0]), "1980-Q4"),
        regime_markers=[
            RegimeMarker(x="1980-Q4", label="End of Hamilton window"),
            RegimeMarker(x="1986-Q1", label="1986 oil collapse"),
            RegimeMarker(x="2010-Q1", label="US shale boom"),
        ],
        callouts=[
            ChartCallout(
                x=trough_x,
                y=_pt_y(focal_pts, trough_x),
                title=f"1980 OPEC-era drag ({_fmt_num(float(roll_s.loc[trough_dt]), 3)})",
                subtitle=f"1948–1980 full-window β = {_fmt_num(orig_fit['coef'], 3)} ({preceded_cnt}/{len(rec_48_80)} recessions preceded)",
            ),
            ChartCallout(
                x=end_x,
                y=_pt_y(focal_pts, end_x),
                title=f"Shale-era 12-yr slope ({_fmt_num(float(roll_s.loc[end_dt]), 3, signed=True)})",
                subtitle=f"2010–2026 β = {_fmt_num(mod_fit['coef'], 3, signed=True)} (p = {_fmt_p(mod_fit['pvalue'])}); zero 2022 recession",
            ),
        ],
        series=[
            ChartSeries(
                id="hamilton_roll12_beta",
                label="Rolling 12-yr GDP response to NOPI-4Q oil spikes",
                role="focal",
                points=focal_pts,
            ),
            ChartSeries(
                id="zero_oil_impact",
                label="Zero GDP impact boundary (β = 0)",
                role="threshold",
                points=zero_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in focal_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1948–1980",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "beta_1948_1985": round(fit_48_85["coef"], 4),
            "beta_1986_2009": round(mid_fit["coef"], 4),
            "p_1986_2009": round(mid_fit["pvalue"], 4),
            "nopi12_orig_beta": round(n12_orig["coef"], 4),
            "recessions_preceded_by_oil_spike": float(preceded_cnt),
            "recessions_total_1948_1980": float(len(rec_48_80)),
        },
    )
    mod_stats = PeriodStats(
        window="2010–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "nopi12_mod_beta": round(n12_mod["coef"], 4),
            "nopi12_mod_p": round(n12_mod["pvalue"], 4),
            "wti_mcoil_overlap_corr": round(wti_mcoil_corr, 4),
            "wti_latest_usd": round(float(wti.dropna().iloc[-1]), 2),
            "oil_to_cpi_mod_beta": round(cpi_oil_fit["coef"], 4),
            "chow_f_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        wti_meta.to_source_record(
            label="FRED Spot Crude Oil Price WTI (WTISPLC)",
            transformation="Quarterly mean (QS) 1946–2026 transformed into Hamilton NOPI-4Q and NOPI-12Q net oil price increases",
        ),
        mcoil_meta.to_source_record(
            label="FRED Crude Oil Prices WTI Cushing (MCOILWTICO)",
            transformation="1986–2026 overlap validation against WTISPLC",
        ),
        gdpc1_meta.to_source_record(
            label="FRED US real GDP (GDPC1)",
            transformation="4-quarter forward cumulative log growth and contemporaneous quarterly growth control",
        ),
        cpiau_meta.to_source_record(
            label="FRED US Headline CPI (CPIAUCSL)",
            transformation="Quarterly YoY % inflation response cross-check (fill_method=None)",
        ),
        usrec_meta.to_source_record(
            label="FRED NBER US recession indicator (USREC)",
            transformation="Post-war recession onset incidence audit (1948–1980)",
        ),
    ]

    verdict_rationale = (
        f"Hamilton's contractionary oil-shock elasticity reversed from β = {orig_fit['coef']:.4f} "
        f"(p = {_fmt_p(orig_fit['pvalue'])}) in 1948–1980 to {mod_fit['coef']:+.4f} "
        f"(p = {_fmt_p(mod_fit['pvalue'])}) in the 2010–2026 shale era, with a decisive structural "
        f"break (Welch t = {brk['statistic']:+.2f}, p = {_fmt_p(brk['p_value'])}; Chow F "
        f"p = {_fmt_p(chow_f['p_value'])})."
    )

    evolution_narrative = (
        f"James Hamilton (1983) observed that nearly every post-war US recession followed an abrupt "
        f"surge in crude oil prices, establishing energy supply shocks as a prime mover of the "
        f"business cycle. Replicating Hamilton's net oil price increase specification (NOPI-4Q: "
        f"the positive log gap of quarterly WTI crude above its trailing four-quarter peak) on "
        f"subsequent four-quarter US real GDP growth over 1948–1980 (n = {orig_fit['nobs']}) "
        f"confirms a severe macroeconomic drag: β = {orig_fit['coef']:.4f} (SE {orig_fit['se']:.4f}, "
        f"p = {_fmt_p(orig_fit['pvalue'])}), meaning a +10% net oil spike shaved "
        f"{abs(orig_fit['coef']) * 10:.2f} percentage points off real growth over the next year, "
        f"with {preceded_cnt} of {len(rec_48_80)} NBER recessions preceded by positive oil shocks.\n\n"
        f"That vulnerability began fading during 1986–2009 (β = {mid_fit['coef']:.4f}, "
        f"p = {_fmt_p(mid_fit['pvalue'])}) as services displaced energy-intensive manufacturing, and "
        f"vanished entirely once the horizontal-drilling shale revolution turned the United States "
        f"into the world's largest crude producer and a net petroleum exporter. Over 2010–2026 "
        f"(realised predictors through 2025-Q3, n = {mod_fit['nobs']}), the NOPI-4Q GDP slope "
        f"flipped slightly positive to β = {mod_fit['coef']:+.4f} (SE {mod_fit['se']:.4f}, "
        f"p = {_fmt_p(mod_fit['pvalue'])}), triggering a highly significant break against 1948–1980 "
        f"(Welch p = {_fmt_p(brk['p_value'])}; Chow F p = {_fmt_p(chow_f['p_value'])}; NOPI-12Q "
        f"likewise collapsed from {n12_orig['coef']:.3f} to {n12_mod['coef']:.3f}).\n\n"
        f"Consistent with Kilian (2009), domestic upstream capital expenditure and terms-of-trade "
        f"gains now offset consumer petrol-pump drag whenever crude surges: even Russia's 2022 "
        f"invasion pushing WTI past $100 per barrel (and late-2026 prices near "
        f"${float(wti.dropna().iloc[-1]):.0f}) failed to trigger a US recession. Oil spikes still "
        f"ripple into headline inflation, but the post-war US oil-recession link has structurally broken."
    )

    return _build_detail(
        rep_id="REP-17",
        original_window="1948–1980",
        modern_window="2010–2026",
        metric_name="4-quarter GDP response to Hamilton NOPI-4Q oil shock",
        metric_unit="pp per 1% oil spike",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="US shale revolution broke post-war oil-shock recession link",
        methodology_summary=(
            "Quarterly HAC OLS (maxlags=4) of 4-quarter forward real GDP log growth on Hamilton "
            "(1996) NOPI-4Q net crude oil price increases (continuous WTISPLC, validated against "
            "MCOILWTICO) controlling for current GDP growth across 1948–1980 vs 2010–2026 (plus "
            "1986–2009 transition & NOPI-12Q checks)."
        ),
        evolution_narrative=evolution_narrative,
        chart_spec=chart_spec,
        sparkline_points=sparkline,
        data_sources=data_sources,
    )


# ---------------------------------------------------------------------------
# REP-18 — Baker, Bloom & Davis (2016): Economic Policy Uncertainty LP
# ---------------------------------------------------------------------------


def run_rep_18() -> ReplicationDetail:
    usepu_d, usepu_meta = fred.get_series("USEPUINDXD")
    gepu_m, gepu_meta = fred.get_series("GEPUCURRENT")
    gpdic1, gpdic1_meta = fred.get_series("GPDIC1")
    gdpc1, gdpc1_meta = fred.get_series("GDPC1")
    unrate, unrate_meta = fred.get_series("UNRATE")

    epu_q = usepu_d.resample("QS").mean()
    gepu_q = gepu_m.resample("QS").mean()
    unrate_q = unrate.resample("QS").mean()

    d_epu = np.log(epu_q).diff(1)
    inv_lag1 = 100.0 * np.log(gpdic1).diff(1).shift(1)
    gdp_lag1 = 100.0 * np.log(gdpc1).diff(1).shift(1)
    u_lag1 = unrate_q.diff(1).shift(1)

    # Jordà (2005) cumulative LP horizons h = 0..6 from pre-shock t-1
    def _lp_horizon(
        y_level: pd.Series, lag_ctrl: pd.Series, h: int, *, is_log: bool = True
    ) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
        if is_log:
            y_h = 100.0 * (np.log(y_level.shift(-h)) - np.log(y_level.shift(1)))
        else:
            y_h = y_level.shift(-h) - y_level.shift(1)
        frame = pd.concat(
            [y_h.rename("y"), d_epu.rename("d_epu"), lag_ctrl.rename("ctrl")],
            axis=1,
            sort=True,
        ).dropna()
        o_sub = frame.loc["1985-01-01":"2014-12-31"]
        m_sub = frame.loc["2015-01-01":"2026-12-31"]
        o_fit = stats.ols_fit(o_sub["y"], o_sub[["d_epu", "ctrl"]], cov_type="HAC", maxlags=4)
        m_fit = stats.ols_fit(m_sub["y"], m_sub[["d_epu", "ctrl"]], cov_type="HAC", maxlags=4)
        return o_fit, m_fit, o_sub, m_sub

    orig_fit, mod_fit, orig_df, mod_df = _lp_horizon(gpdic1, inv_lag1, 4, is_log=True)
    gdp_orig, gdp_mod, _, _ = _lp_horizon(gdpc1, gdp_lag1, 4, is_log=True)
    u_orig, u_mod, _, _ = _lp_horizon(unrate_q, u_lag1, 4, is_log=False)

    # Ex-2020Q1/Q2 COVID robustness check on modern 4Q investment LP
    covid_q = pd.DatetimeIndex(["2020-01-01", "2020-04-01"])
    mod_ex_cov = mod_df.drop(index=covid_q, errors="ignore")
    ex_cov_fit = stats.ols_fit(
        mod_ex_cov["y"], mod_ex_cov[["d_epu", "ctrl"]], cov_type="HAC", maxlags=4
    )

    # Full LP profile h = 0..6
    lp_profile_orig: dict[int, float] = {}
    lp_profile_mod: dict[int, float] = {}
    for h in range(0, 7):
        fo, fm, _, _ = _lp_horizon(gpdic1, inv_lag1, h, is_log=True)
        lp_profile_orig[h] = float(fo["coef"])
        lp_profile_mod[h] = float(fm["coef"])

    usepu_mean_orig = float(epu_q.loc["1985-01-01":"2014-12-31"].mean())
    usepu_mean_mod = float(epu_q.loc["2015-01-01":"2026-12-31"].mean())
    gepu_mean_orig = float(gepu_q.loc["1997-01-01":"2014-12-31"].mean())
    gepu_mean_mod = float(gepu_q.loc["2015-01-01":"2026-12-31"].mean())

    brk = stats.chow_welch_break_test(
        orig_fit["coef"],
        orig_fit["se"],
        orig_fit["nobs"],
        mod_fit["coef"],
        mod_fit["se"],
        mod_fit["nobs"],
        break_year=2015,
    )
    chow_f = stats.chow_f_test(
        orig_df["y"],
        orig_df[["d_epu", "ctrl"]],
        mod_df["y"],
        mod_df[["d_epu", "ctrl"]],
        break_year=2015,
    )
    verdict = stats.classify_verdict(
        orig_fit["coef"],
        mod_fit["coef"],
        _clip_p(mod_fit["pvalue"]),
        brk["p_value"],
    )

    # Chart 1985-Q1..2026-Q4 (single EPU index scale)
    q_dates = list(epu_q.index)
    us_pts = _series_to_quarter_points(epu_q, q_dates, 2)
    gl_pts = _series_to_quarter_points(gepu_q, q_dates, 2)
    base_pts = [ChartPoint(x=_ts_to_quarter_label(dt), y=round(usepu_mean_orig, 2)) for dt in q_dates]

    peak_2020_dt = pd.Timestamp(epu_q.loc["2020-01-01":"2021-12-31"].idxmax())
    peak_2025_dt = pd.Timestamp(epu_q.loc["2024-01-01":"2026-12-31"].idxmax())

    chart_spec = ChartSpec(
        archetype="line",
        x_label="Quarter",
        y_label="Economic Policy Uncertainty index",
        y_unit="index (base ≈ 100)",
        zero_baseline=True,
        original_window_band=("1985-Q1", "2014-Q4"),
        regime_markers=[
            RegimeMarker(x="2008-Q4", label="Global Financial Crisis"),
            RegimeMarker(x="2020-Q2", label="COVID-19 shock"),
            RegimeMarker(x="2025-Q2", label="Tariff & policy surge"),
        ],
        callouts=[
            ChartCallout(
                x=_ts_to_quarter_label(peak_2020_dt),
                y=_pt_y(us_pts, _ts_to_quarter_label(peak_2020_dt)),
                title=f"Pandemic EPU spike ({float(epu_q.loc[peak_2020_dt]):.1f})",
                subtitle=f"Modern h = 0 impact deepened to {_fmt_num(lp_profile_mod[0], 1)}%",
            ),
            ChartCallout(
                x=_ts_to_quarter_label(peak_2025_dt),
                y=_pt_y(us_pts, _ts_to_quarter_label(peak_2025_dt)),
                title=f"2025 policy surge ({float(epu_q.loc[peak_2025_dt]):.1f})",
                subtitle=f"2015–2026 mean EPU rose {usepu_mean_orig:.0f} → {usepu_mean_mod:.0f}",
            ),
        ],
        series=[
            ChartSeries(
                id="us_epu_q",
                label="US Economic Policy Uncertainty (USEPUINDXD, quarterly mean)",
                role="focal",
                points=us_pts,
            ),
            ChartSeries(
                id="global_epu_q",
                label="Global Economic Policy Uncertainty (GEPUCURRENT, starts 1997)",
                role="context",
                points=gl_pts,
            ),
            ChartSeries(
                id="us_epu_orig_mean",
                label=f"1985–2014 US EPU baseline mean ({usepu_mean_orig:.1f})",
                role="threshold",
                points=base_pts,
            ),
        ],
    )

    sparkline = stats.downsample_sparkline(
        [{"x": pt.x, "y": pt.y} for pt in us_pts if pt.y is not None],
        target_n=18,
    )

    orig_stats = PeriodStats(
        window="1985–2014",
        n_obs=orig_fit["nobs"],
        estimate=orig_fit["coef"],
        std_error=orig_fit["se"],
        p_value=_clip_p(orig_fit["pvalue"]),
        r_squared=orig_fit["r2"],
        extra={
            "gdp_lp_h4_beta": round(gdp_orig["coef"], 4),
            "gdp_lp_h4_p": round(gdp_orig["pvalue"], 4),
            "unrate_lp_h4_pp": round(u_orig["coef"], 4),
            "usepu_mean": round(usepu_mean_orig, 2),
            "gepu_mean_1997_2014": round(gepu_mean_orig, 2),
            "lp_h0_beta": round(lp_profile_orig[0], 3),
            "lp_h6_beta": round(lp_profile_orig[6], 3),
        },
    )
    mod_stats = PeriodStats(
        window="2015–2026",
        n_obs=mod_fit["nobs"],
        estimate=mod_fit["coef"],
        std_error=mod_fit["se"],
        p_value=_clip_p(mod_fit["pvalue"]),
        r_squared=mod_fit["r2"],
        extra={
            "ex_covid_2020_beta": round(ex_cov_fit["coef"], 4),
            "ex_covid_2020_p": round(ex_cov_fit["pvalue"], 4),
            "gdp_lp_h4_beta": round(gdp_mod["coef"], 4),
            "gdp_lp_h4_p": round(gdp_mod["pvalue"], 4),
            "unrate_lp_h4_pp": round(u_mod["coef"], 4),
            "usepu_mean": round(usepu_mean_mod, 2),
            "usepu_peak_2025q2": round(float(epu_q.loc[peak_2025_dt]), 2),
            "gepu_mean_2015_2026": round(gepu_mean_mod, 2),
            "lp_h0_beta": round(lp_profile_mod[0], 3),
            "lp_h6_beta": round(lp_profile_mod[6], 3),
            "chow_f_p": _clip_p(chow_f["p_value"]),
        },
    )

    data_sources = [
        usepu_meta.to_source_record(
            label="FRED US Daily Economic Policy Uncertainty Index (USEPUINDXD)",
            transformation="Daily resampled to quarterly mean (QS) 1985–2026; log-difference shock Δln(EPU)",
        ),
        gepu_meta.to_source_record(
            label="FRED Global Economic Policy Uncertainty Index (GEPUCURRENT)",
            transformation="Monthly resampled to quarterly mean (QS) 1997–2026 global uncertainty context",
        ),
        gpdic1_meta.to_source_record(
            label="FRED US real gross private domestic investment (GPDIC1)",
            transformation="Jordà 4-quarter cumulative log response 100*(ln I_{t+4} − ln I_{t-1})",
        ),
        gdpc1_meta.to_source_record(
            label="FRED US real GDP (GDPC1)",
            transformation="Companion 4-quarter cumulative output LP response",
        ),
        unrate_meta.to_source_record(
            label="FRED US unemployment rate (UNRATE)",
            transformation="Quarterly mean (QS) 4-quarter cumulative unemployment LP cross-check",
        ),
    ]

    att_pct = (1.0 - mod_fit["coef"] / orig_fit["coef"]) * 100.0
    verdict_rationale = (
        f"Policy uncertainty shocks still significantly contract 4-quarter US private investment "
        f"(β = {orig_fit['coef']:.2f} in 1985–2014 vs {mod_fit['coef']:.2f} in 2015–2026, "
        f"p = {_fmt_p(mod_fit['pvalue'])}, Welch break p = {_fmt_p(brk['p_value'])}), but the "
        f"cumulative elasticity attenuated by {att_pct:.1f}% (ratio "
        f"{mod_fit['coef'] / orig_fit['coef']:.2f} < 0.65)."
    )

    evolution_narrative = (
        f"Scott Baker, Nicholas Bloom, and Steven Davis (2016) demonstrated that spikes in "
        f"newspaper-based Economic Policy Uncertainty (EPU) foreshadow sharp contractions in "
        f"capital spending as firms exercise the real option to wait. Estimating a standard Jordà "
        f"(2005) four-quarter cumulative local projection of real gross private domestic investment "
        f"on Δln(EPU) (measured from pre-shock t − 1 with HAC standard errors) over their 1985–2014 "
        f"sample (n = {orig_fit['nobs']}) reproduces a potent negative elasticity of "
        f"β = {orig_fit['coef']:.2f} (SE {orig_fit['se']:.2f}, p = {_fmt_p(orig_fit['pvalue'])}), "
        f"alongside significant contractions in real GDP ({gdp_orig['coef']:.2f}) and higher "
        f"unemployment ({u_orig['coef']:+.2f}pp).\n\n"
        f"Over 2015–2026 (realised horizons through 2025-Q3, n = {mod_fit['nobs']}), headline "
        f"uncertainty surged into a permanently elevated regime: mean quarterly US EPU jumped "
        f"from {usepu_mean_orig:.1f} to {usepu_mean_mod:.1f} (with Global EPU more than doubling "
        f"from {gepu_mean_orig:.1f} to {gepu_mean_mod:.1f}), setting all-time records in "
        f"{_ts_to_quarter_label(peak_2020_dt)} ({float(epu_q.loc[peak_2020_dt]):.1f}) and "
        f"{_ts_to_quarter_label(peak_2025_dt)} ({float(epu_q.loc[peak_2025_dt]):.1f}). Yet the "
        f"four-quarter investment contraction remains negative and statistically significant at "
        f"β = {mod_fit['coef']:.2f} (SE {mod_fit['se']:.2f}, p = {_fmt_p(mod_fit['pvalue'])}; "
        f"excluding 2020-Q1/Q2 yields {ex_cov_fit['coef']:.2f}, p = {_fmt_p(ex_cov_fit['pvalue'])}), "
        f"with no statistically significant structural break (Welch p = {_fmt_p(brk['p_value'])}).\n\n"
        f"Horizon-by-horizon local projections illuminate why the four-quarter effect softened by "
        f"{att_pct:.1f}%: modern shocks hit far harder on impact (h = 0: {lp_profile_mod[0]:.2f}% "
        f"vs {lp_profile_orig[0]:.2f}% in 1985–2014) but rebound faster by six quarters "
        f"({lp_profile_mod[6]:.2f}% vs {lp_profile_orig[6]:.2f}%). Corporate balance sheets, "
        f"fiscal backstops, and desensitisation to recurring tariff and fiscal stand-offs have "
        f"shortened the half-life of policy-uncertainty pauses without eliminating their bite."
    )

    return _build_detail(
        rep_id="REP-18",
        original_window="1985–2014",
        modern_window="2015–2026",
        metric_name="4-quarter investment LP elasticity to Δln(EPU)",
        metric_unit="% per log-unit ΔEPU",
        orig_stats=orig_stats,
        mod_stats=mod_stats,
        break_test=StructuralBreakTest.model_validate(brk),
        verdict=verdict,
        verdict_rationale=verdict_rationale,
        headline_takeaway="Policy uncertainty still depresses investment though effects softened",
        methodology_summary=(
            "Jordà (2005) cumulative 4-quarter HAC local projection (maxlags=4) of US real private "
            "investment (GPDIC1) from t-1 to t+4 on Δln(USEPUINDXD) quarterly mean controlling for "
            "lagged investment growth across 1985–2014 vs 2015–2026, plus h=0..6 profile, ex-2020 "
            "COVID check, GDPC1, UNRATE, and GEPUCURRENT."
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
    """Execute all 9 Theme 2 empirical replications in canonical order (`REP-10`..`REP-18`)."""
    return [
        run_rep_10(),
        run_rep_11(),
        run_rep_12(),
        run_rep_13(),
        run_rep_14(),
        run_rep_15(),
        run_rep_16(),
        run_rep_17(),
        run_rep_18(),
    ]


def write_all(out_dir: Path | None = None) -> list[Path]:
    """Run all 9 Theme 2 studies and atomically write validated strict JSON files."""
    target_dir = DEFAULT_OUTPUT_DIR if out_dir is None else Path(out_dir)
    details = run_all()
    return [_atomic_write_detail(detail, target_dir) for detail in details]


__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "run_all",
    "run_rep_10",
    "run_rep_11",
    "run_rep_12",
    "run_rep_13",
    "run_rep_14",
    "run_rep_15",
    "run_rep_16",
    "run_rep_17",
    "run_rep_18",
    "write_all",
]
