"""Comprehensive offline & econometric-oracle test suite for M3.1 replications infrastructure."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from pydantic import ValidationError
from scipy import stats as scipy_stats
from statsmodels.regression.quantile_regression import QuantReg

from replications import config, prefetch, schemas, stats
from replications.providers import academic, bis, cache, fred, imf, owid, worldbank


# ---------------------------------------------------------------------------
# Helpers for valid schema fixtures
# ---------------------------------------------------------------------------


def _make_sparkline(n: int = 18) -> list[dict[str, Any]]:
    return [{"x": str(2000 + i), "y": float(1.0 + 0.1 * i)} for i in range(n)]


def _make_valid_source_meta(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "provider": "FRED",
        "series_id": "GDPC1",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPC1",
        "fetched_at": "2026-12-30T19:00:00Z",
        "sha256": "a" * 64,
        "raw_path": "fred/GDPC1.csv",
        "byte_size": 1024,
        "start_date": "1947-01-01",
        "end_date": "2026-07-01",
        "observation_count": 319,
    }
    base.update(overrides)
    return base


def _make_valid_detail_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "REP-01",
        "slug": "rep-01-solow-tfp-growth",
        "title": "Solow residual and total factor productivity growth",
        "paper_title": "Technical Change and the Aggregate Production Function",
        "paper_authors": "Robert M. Solow",
        "paper_year": 1957,
        "paper_doi": "10.2307/1926047",
        "paper_slug": None,
        "theme": "Growth, Convergence & Institutions",
        "replication_scope": "Direct Macro/Financial Replication",
        "providers": ["FRED"],
        "series_ids": ["FRED:GDPC1"],
        "original_window": "1909–1949",
        "modern_window": "1995–2026",
        "metric_name": "TFP share of output per hour growth",
        "metric_unit": "%",
        "original_estimate": 87.5,
        "modern_estimate": 52.3,
        "delta_abs": -35.2,
        "delta_pct": -40.23,
        "p_value_modern": 0.012,
        "verdict": "Partially Confirmed / Attenuated",
        "verdict_rationale": "TFP remains positive but accounts for a smaller share than in Solow (1957).",
        "headline_takeaway": "TFP still leads growth but capital deepening gained share",
        "sparkline": _make_sparkline(18),
        "data_as_of": "2026-12-30",
        "original_claim": "Over 80% of US output-per-worker growth comes from TFP.",
        "methodology_summary": "Growth accounting decomposition using FRED real output and PWT TFP.",
        "scope_caveat": None,
        "statistics": {
            "original": {
                "window": "1954–1973",
                "n_obs": 20,
                "estimate": 87.5,
                "std_error": 5.1,
                "p_value": 0.0001,
                "r_squared": 0.81,
                "extra": None,
            },
            "modern": {
                "window": "1995–2023",
                "n_obs": 29,
                "estimate": 52.3,
                "std_error": 6.2,
                "p_value": 0.012,
                "r_squared": 0.64,
                "extra": {"note": "PWT 10.01", "capital_share": 0.35},
            },
            "structural_break_test": {
                "test_name": "Split-Sample Welch t-Test",
                "statistic": -4.38,
                "p_value": 0.0001,
                "break_year": 1995,
            },
        },
        "chart_spec": {
            "archetype": "line",
            "x_label": "Year",
            "y_label": "TFP index",
            "y_unit": "index",
            "zero_baseline": False,
            "original_window_band": ("1954", "1973"),
            "regime_markers": [{"x": "1984", "label": "Great Moderation"}],
            "callouts": [
                {
                    "x": "2004",
                    "y": 102.4,
                    "title": "ICT peak",
                    "subtitle": "Post-2005 slowdown",
                }
            ],
            "series": [
                {
                    "id": "tfp_us",
                    "label": "US TFP",
                    "role": "focal",
                    "points": [
                        {"x": "1995", "y": 95.0},
                        {"x": "1996", "y": None},
                        {"x": "1997", "y": 98.2},
                    ],
                }
            ],
        },
        "evolution_narrative": "British English narrative discussing productivity growth across regimes.",
        "data_sources": [
            {
                "provider": "FRED",
                "series_id": "GDPC1",
                "label": "Real Gross Domestic Product",
                "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPC1",
                "fetched_at": "2026-12-30T19:00:00Z",
                "start_date": "1947-01-01",
                "end_date": "2026-07-01",
                "observation_count": 319,
                "transformation": "Annualised log growth rate",
            }
        ],
    }
    base.update(overrides)
    return base


def _make_valid_evolution_dict(**overrides: Any) -> dict[str, Any]:
    regimes = [
        {
            "id": rid,
            "label": label,
            "years": years,
            "start_year": sy,
            "end_year": ey,
            "editorial_thesis": f"Thesis for {label}.",
            "key_stats": [{"label": "Mean CPI", "value": "3.2", "unit": "%"}],
            "featured_replication_slugs": ["rep-01-solow-tfp-growth"],
            "featured_paper_slugs": ["solow-1957-technical-change"],
        }
        for rid, label, years, sy, ey in [
            ("pre-1980", "Pre-1980", "1950–1983", 1950, 1983),
            ("great-moderation", "Great Moderation", "1984–2007", 1984, 2007),
            ("gfc-zlb", "GFC & Zero Lower Bound", "2008–2019", 2008, 2019),
            ("post-covid", "Post-COVID", "2020–2026", 2020, 2026),
        ]
    ]
    base: dict[str, Any] = {
        "generated_at": "2026-12-30T19:30:00Z",
        "regimes": regimes,
        "parallel_bands": [
            {
                "id": "us-cpi",
                "title": "US headline inflation",
                "unit": "% YoY",
                "provider_attribution": "FRED:CPIAUCSL",
                "linked_replication_slug": "rep-10-phillips-curve-inflation-unemployment",
                "points": [{"year": 1960, "value": 1.5}, {"year": 1961, "value": None}],
                "callouts": [{"year": 1980, "value": 13.5, "label": "Volcker peak"}],
            }
        ],
        "small_multiples": [
            {
                "id": "phillips-regimes",
                "title": "Phillips curve slopes",
                "subtitle": "Slope across regimes",
                "y_unit": "pp",
                "shared_domain": (-1.5, 0.5),
                "panels": [
                    {
                        "label": "US",
                        "verdict": "Regime Shifted / Evolved",
                        "linked_replication_slug": "rep-10-phillips-curve-inflation-unemployment",
                        "points": [{"year": 1970, "value": -0.8}, {"year": 2020, "value": -0.2}],
                    }
                ],
            }
        ],
        "theme_scorecard": [
            {
                "theme": "Growth, Convergence & Institutions",
                "total": 9,
                "confirmed": 3,
                "partial": 2,
                "regime_shifted": 2,
                "refuted": 1,
                "data_revised": 1,
            }
        ],
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. Study Registry & Manifest Integrity
# ---------------------------------------------------------------------------


class TestStudyRegistry:
    def test_exact_70_studies_and_unique_identifiers(self) -> None:
        reg = config.STUDY_REGISTRY
        expected_ids = [f"REP-{i:02d}" for i in range(1, 71)]
        assert list(reg.keys()) == expected_ids

        slugs = [m.slug for m in reg.values()]
        dois = [m.paper_doi for m in reg.values()]
        oa_ids = [m.openalex_id for m in reg.values()]
        assert len(set(slugs)) == 70
        assert len(set(dois)) == 70
        assert len(set(oa_ids)) == 70

        for rep_id, meta in reg.items():
            assert isinstance(meta, schemas.StudyMeta)
            assert meta.id == rep_id
            assert re.match(r"^rep-\d{2}-[a-z0-9-]+$", meta.slug)
            assert meta.slug.startswith(f"{rep_id.lower()}-")
            assert meta.paper_doi == meta.paper_doi.lower()
            assert not meta.paper_doi.startswith(("http", "doi:"))
            assert re.match(r"^10\.\d{4,9}/\S+$", meta.paper_doi)
            assert re.match(r"^W\d+$", meta.openalex_id)
            assert not meta.title.rstrip().endswith(".")

    def test_exact_theme_counts(self) -> None:
        expected_counts = {
            "Growth, Convergence & Institutions": 9,
            "Inflation, Monetary Policy & Cycles": 9,
            "Fiscal Policy & Sovereign Debt": 7,
            "Inequality & Capital-Labour Share": 8,
            "Banking Crises & Credit Cycles": 8,
            "Asset Pricing & Market Efficiency": 8,
            "Labour Markets & Demographics": 8,
            "Trade, Exchange Rates & Globalisation": 7,
            "Energy, Climate & Structural Change": 6,
        }
        actual_counts = {theme: 0 for theme in config.CANONICAL_THEMES}
        for meta in config.STUDY_REGISTRY.values():
            actual_counts[meta.theme] += 1
        assert actual_counts == expected_counts
        assert sum(actual_counts.values()) == 70

    def test_aggregate_macro_scope_caveats(self) -> None:
        agg_ids = {
            rep_id
            for rep_id, meta in config.STUDY_REGISTRY.items()
            if meta.replication_scope == "Aggregate Macro Structural Replication"
        }
        assert agg_ids == {
            "REP-27",
            "REP-29",
            "REP-32",
            "REP-33",
            "REP-39",
            "REP-52",
            "REP-55",
            "REP-61",
            "REP-65",
            "REP-66",
            "REP-70",
        }
        for rep_id in agg_ids:
            caveat = config.STUDY_REGISTRY[rep_id].scope_caveat
            assert caveat is not None and len(caveat.strip()) > 20

    def test_manifest_counts_and_uniqueness(self) -> None:
        assert len(config.FRED_SERIES) == 108
        assert len(set(config.FRED_SERIES)) == 108
        assert len(config.WORLDBANK_INDICATORS) == 48
        assert len(set(config.WORLDBANK_INDICATORS)) == 48
        assert len(config.IMF_INDICATORS) == 16
        assert len(set(config.IMF_INDICATORS)) == 16
        assert len(config.BIS_FLOWS) == 9
        assert len(set(config.BIS_FLOWS)) == 9
        assert len(config.OWID_SLUGS) == 27
        assert len(set(config.OWID_SLUGS)) == 27
        assert len(config.KEN_FRENCH_DATASETS) == 3

        all_keys = prefetch.expected_manifest_keys()
        assert len(all_keys) == 215
        assert len(set(all_keys)) == 215


# ---------------------------------------------------------------------------
# 2. Strict Pydantic v2 Schemas & JSON Serialization
# ---------------------------------------------------------------------------


class TestSchemas:
    def test_roundtrip_all_core_models_and_contract_field_parity(self) -> None:
        detail = schemas.ReplicationDetail.model_validate(_make_valid_detail_dict())
        summary = detail.to_summary()
        evo = schemas.EvolutionData.model_validate(_make_valid_evolution_dict())
        meta = schemas.DataSourceMeta.model_validate(_make_valid_source_meta())
        src_rec = meta.to_source_record(label="Real GDP", transformation="Log YoY %")

        assert len(schemas.ReplicationSummary.model_fields) == 26
        assert len(schemas.ReplicationDetail.model_fields) == 33
        assert set(schemas.EvolutionData.model_fields) == {
            "generated_at",
            "regimes",
            "parallel_bands",
            "small_multiples",
            "theme_scorecard",
        }
        assert src_rec.provider == "FRED"
        assert src_rec.observation_count == 319

        # PeriodStats(extra=None) MUST serialize as {} (not null) for strict TS parity
        detail_json = json.loads(schemas.dump_strict_json(detail))
        assert detail_json["statistics"]["original"]["extra"] == {}
        assert detail_json["paper_slug"] is None
        assert detail_json["chart_spec"]["series"][0]["points"][1]["y"] is None

        # Round-trip re-validation
        assert schemas.ReplicationDetail.model_validate(detail_json) == detail
        assert schemas.ReplicationSummary.model_validate(
            json.loads(schemas.dump_strict_json(summary))
        ) == summary
        assert schemas.EvolutionData.model_validate(
            json.loads(schemas.dump_strict_json(evo))
        ) == evo

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), np.nan, np.inf, True, False, np.bool_(True)])
    def test_rejects_non_finite_and_bool_floats(self, bad_val: Any) -> None:
        with pytest.raises(ValidationError):
            schemas.SparklinePoint.model_validate({"x": "2020", "y": bad_val})
        with pytest.raises(ValidationError):
            schemas.ChartPoint.model_validate({"x": "2020", "y": bad_val})

    def test_rejects_model_construct_nan_bypass(self) -> None:
        bad_pt = schemas.ChartPoint.model_construct(x="2020", y=float("nan"))
        with pytest.raises(ValidationError):
            schemas.ChartSeries.model_validate(
                {"id": "s1", "label": "S1", "role": "focal", "points": [bad_pt]}
            )

    def test_dump_strict_json_rejects_raw_nan(self) -> None:
        with pytest.raises(ValueError):
            schemas.dump_strict_json({"bad": float("nan")})

    def test_validation_rejection_matrix(self) -> None:
        # extra="forbid"
        with pytest.raises(ValidationError):
            schemas.SparklinePoint.model_validate({"x": "2020", "y": 1.0, "extra_key": 2})

        # Invalid id / mismatched slug
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(_make_valid_detail_dict(id="REP-99"))
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(
                _make_valid_detail_dict(slug="rep-02-wrong-prefix")
            )

        # Uppercase or URL-prefixed DOI
        for bad_doi in ("10.2307/1926047A", "https://doi.org/10.2307/1926047", "doi:10.2307/1926047"):
            with pytest.raises(ValidationError):
                schemas.ReplicationDetail.model_validate(_make_valid_detail_dict(paper_doi=bad_doi))

        # Invalid theme
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(_make_valid_detail_dict(theme="Labor Markets"))

        # Sparkline bounds (12..24) & non-null y
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(_make_valid_detail_dict(sparkline=_make_sparkline(11)))
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(_make_valid_detail_dict(sparkline=_make_sparkline(25)))

        # Trailing full stop on headline_takeaway
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(
                _make_valid_detail_dict(headline_takeaway="TFP growth slowed after 2005.")
            )

        # Empty data_sources / observation_count == 0 / mismatched providers
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(_make_valid_detail_dict(data_sources=[]))
        bad_ds = _make_valid_detail_dict()
        bad_ds["data_sources"][0]["observation_count"] = 0
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(bad_ds)
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(_make_valid_detail_dict(providers=["FRED", "IMF"]))

        # Aggregate Macro Structural Replication requires scope_caveat
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(
                _make_valid_detail_dict(
                    replication_scope="Aggregate Macro Structural Replication",
                    scope_caveat=None,
                )
            )

        # ChartSpec missing focal series
        bad_chart = _make_valid_detail_dict()
        bad_chart["chart_spec"]["series"][0]["role"] = "baseline"
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(bad_chart)

        # ThemeScorecardRow mismatched sum
        with pytest.raises(ValidationError):
            schemas.ThemeScorecardRow.model_validate(
                {
                    "theme": "Growth, Convergence & Institutions",
                    "total": 9,
                    "confirmed": 1,
                    "partial": 1,
                    "regime_shifted": 1,
                    "refuted": 1,
                    "data_revised": 1,
                }
            )

        # EvolutionData missing a regime
        bad_evo = _make_valid_evolution_dict()
        bad_evo["regimes"] = bad_evo["regimes"][:3]
        with pytest.raises(ValidationError):
            schemas.EvolutionData.model_validate(bad_evo)

        # Trailing full stop on ReplicationSummary.title / ReplicationDetail.title
        with pytest.raises(ValidationError):
            schemas.ReplicationSummary.model_validate(
                schemas.ReplicationDetail.model_validate(_make_valid_detail_dict())
                .to_summary()
                .model_dump()
                | {"title": "Solow residual and TFP growth."}
            )
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(
                _make_valid_detail_dict(title="Solow residual and TFP growth.")
            )

    def test_dump_strict_json_recursive_nested_models(self) -> None:
        nested = {
            "pts": [schemas.SparklinePoint(x="2020", y=1.5)],
            "tuple_pts": (
                schemas.ChartPoint(x="2021", y=None),
                {"inner": schemas.SparklinePoint(x="2022", y=-0.25)},
            ),
        }
        parsed = json.loads(schemas.dump_strict_json(nested))
        assert parsed == {
            "pts": [{"x": "2020", "y": 1.5}],
            "tuple_pts": [
                {"x": "2021", "y": None},
                {"inner": {"x": "2022", "y": -0.25}},
            ],
        }

    @pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), np.bool_(False)])
    def test_strict_int_rejects_booleans_across_integer_fields(self, bad_bool: Any) -> None:
        with pytest.raises(ValidationError):
            schemas.YearValuePoint.model_validate({"year": bad_bool, "value": 1.0})
        with pytest.raises(ValidationError):
            schemas.PeriodStats.model_validate(
                {"window": "1950–2000", "n_obs": bad_bool, "estimate": 1.0}
            )
        with pytest.raises(ValidationError):
            schemas.StructuralBreakTest.model_validate(
                {"test_name": "Welch", "break_year": bad_bool}
            )
        with pytest.raises(ValidationError):
            schemas.DataSourceMeta.model_validate(
                _make_valid_source_meta(observation_count=bad_bool)
            )
        with pytest.raises(ValidationError):
            schemas.DataSourceMeta.model_validate(
                _make_valid_source_meta(byte_size=bad_bool)
            )
        with pytest.raises(ValidationError):
            schemas.ThemeScorecardRow.model_validate(
                {
                    "theme": "Growth, Convergence & Institutions",
                    "total": bad_bool,
                    "confirmed": 0,
                    "partial": 0,
                    "regime_shifted": 0,
                    "refuted": 0,
                    "data_revised": 0,
                }
            )
        with pytest.raises(ValidationError):
            schemas.ReplicationDetail.model_validate(
                _make_valid_detail_dict(paper_year=bad_bool)
            )
        # NumPy integer still accepted cleanly
        pt = schemas.YearValuePoint.model_validate({"year": np.int64(2024), "value": 1.5})
        assert pt.year == 2024 and type(pt.year) is int


# ---------------------------------------------------------------------------
# 3. Econometric Oracles (`stats.py`)
# ---------------------------------------------------------------------------


class TestStats:
    def test_ols_fit_oracles_hc1_hac_nonrobust_and_pandas_alignment(self) -> None:
        rng = np.random.default_rng(42)
        n = 120
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        eps = np.zeros(n)
        for t in range(1, n):
            eps[t] = 0.6 * eps[t - 1] + rng.normal()
        y = 1.5 + 2.25 * x1 - 0.8 * x2 + eps
        X_mat = np.column_stack([x1, x2])
        X_const = sm.add_constant(X_mat)

        # HC1
        fit_hc1 = stats.ols_fit(y, X_mat, cov_type="HC1")
        ref_hc1 = sm.OLS(y, X_const).fit(cov_type="HC1")
        assert math.isclose(fit_hc1["coef"], float(ref_hc1.params[1]), abs_tol=1e-12)
        assert math.isclose(fit_hc1["se"], float(ref_hc1.bse[1]), abs_tol=1e-12)
        assert math.isclose(fit_hc1["pvalue"], float(ref_hc1.pvalues[1]), abs_tol=1e-12)
        assert math.isclose(fit_hc1["r2"], float(ref_hc1.rsquared), abs_tol=1e-12)

        # HAC automatic Bartlett lag floor(4 * (n/100)^(2/9))
        expected_lag = int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
        fit_hac = stats.ols_fit(y, X_mat, cov_type="HAC")
        ref_hac = sm.OLS(y, X_const).fit(cov_type="HAC", cov_kwds={"maxlags": expected_lag})
        assert fit_hac["maxlags"] == expected_lag
        assert math.isclose(fit_hac["se"], float(ref_hac.bse[1]), abs_tol=1e-12)
        assert math.isclose(fit_hac["pvalue"], float(ref_hac.pvalues[1]), abs_tol=1e-12)

        # nonrobust + add_constant=False
        fit_nc = stats.ols_fit(y, x1, cov_type="nonrobust", add_constant=False)
        ref_nc = sm.OLS(y, x1.reshape(-1, 1)).fit()
        assert math.isclose(fit_nc["coef"], float(ref_nc.params[0]), abs_tol=1e-12)
        assert math.isclose(fit_nc["se"], float(ref_nc.bse[0]), abs_tol=1e-12)

        # Pandas misaligned indices & NaNs
        idx_y = pd.RangeIndex(0, n)
        idx_x = pd.RangeIndex(5, n + 5)
        y_s = pd.Series(y, index=idx_y, name="y")
        x_s = pd.Series(x1, index=idx_x, name="spread")
        y_s.iloc[10] = np.nan
        fit_pd = stats.ols_fit(y_s, x_s, cov_type="HC1")
        assert fit_pd["nobs"] == n - 6
        assert "spread" in fit_pd["params"]

    def test_ols_fit_chronological_hac_collinearity_maxlags_and_const_collision(self) -> None:
        rng = np.random.default_rng(314)
        n = 120
        dates = pd.date_range("2010-01-01", periods=n, freq="MS")
        x1 = rng.normal(size=n)
        eps = np.zeros(n)
        for t in range(1, n):
            eps[t] = 0.75 * eps[t - 1] + rng.normal()
        y = 0.8 + 1.5 * x1 + eps

        # Shuffled DatetimeIndex MUST sort chronologically before HAC Newey-West
        perm = rng.permutation(n)
        y_sorted = pd.Series(y, index=dates, name="y")
        x_sorted = pd.Series(x1, index=dates, name="x1")
        y_shuf = y_sorted.iloc[perm]
        x_shuf = x_sorted.iloc[perm]
        fit_sorted = stats.ols_fit(y_sorted, x_sorted, cov_type="HAC", maxlags=4)
        fit_shuf = stats.ols_fit(y_shuf, x_shuf, cov_type="HAC", maxlags=4)
        assert math.isclose(fit_shuf["coef"], fit_sorted["coef"], abs_tol=1e-12)
        assert math.isclose(fit_shuf["se"], fit_sorted["se"], abs_tol=1e-12)
        assert math.isclose(fit_shuf["pvalue"], fit_sorted["pvalue"], abs_tol=1e-12)

        # PeriodIndex chronological sort parity
        periods = pd.period_range("1995Q1", periods=n, freq="Q")
        fit_p_sorted = stats.ols_fit(
            pd.Series(y, index=periods), pd.Series(x1, index=periods), cov_type="HAC", maxlags=4
        )
        fit_p_shuf = stats.ols_fit(
            pd.Series(y, index=periods).iloc[perm],
            pd.Series(x1, index=periods).iloc[perm],
            cov_type="HAC",
            maxlags=4,
        )
        assert math.isclose(fit_p_shuf["se"], fit_p_sorted["se"], abs_tol=1e-12)

        # Collinear / rank-deficient X rejected cleanly
        with pytest.raises(ValueError, match="Collinear|rank-deficient"):
            stats.ols_fit(y, np.column_stack([x1, 2.0 * x1]), cov_type="HC1")
        with pytest.raises(ValueError, match="Collinear|rank-deficient"):
            stats.ols_fit(y, np.full(n, 5.0), cov_type="HC1", add_constant=True)
        with pytest.raises(ValueError, match="Collinear|rank-deficient"):
            stats.ols_fit(y, np.zeros(n), cov_type="HC1", add_constant=True)

        # Intercept-only OLS still works
        fit_const_only = stats.ols_fit(y, np.ones(n), cov_type="HC1")
        assert math.isclose(fit_const_only["coef"], float(np.mean(y)), abs_tol=1e-12)

        # Invalid maxlags rejected cleanly
        for bad_lag in (-1, 10, 15, True, False, np.bool_(True), 2.5):
            with pytest.raises(ValueError, match="maxlags"):
                stats.ols_fit(y[:10], x1[:10], cov_type="HAC", maxlags=bad_lag)  # type: ignore[arg-type]

        # User regressor named "const" disambiguates prepended intercept without key overwrite
        fit_cname = stats.ols_fit(
            pd.Series(y), pd.DataFrame({"const": x1}), cov_type="HC1", add_constant=True
        )
        assert len(fit_cname["params"]) == 2
        assert "_const" in fit_cname["params"] and "const" in fit_cname["params"]
        assert math.isclose(fit_cname["coef"], fit_cname["params"]["const"], abs_tol=1e-12)
        assert math.isclose(fit_cname["coef"], fit_sorted["coef"], abs_tol=1e-12)

        # Also disambiguates when both "const" and "_const" are taken
        x2 = rng.normal(size=n)
        fit_cname2 = stats.ols_fit(
            pd.Series(y),
            pd.DataFrame({"const": x1, "_const": x2}),
            cov_type="HC1",
            add_constant=True,
        )
        assert len(fit_cname2["params"]) == 3
        assert "__const__" in fit_cname2["params"]

    def test_probit_logit_auroc_oracles_ties_and_separation(self) -> None:
        rng = np.random.default_rng(7)
        n = 300
        x = rng.normal(size=n)
        prob_true = scipy_stats.norm.cdf(-0.3 + 1.4 * x)
        y = (rng.uniform(size=n) < prob_true).astype(int)

        X_const = sm.add_constant(x)
        p_res = stats.probit_logit_auroc(y, x, model="probit")
        p_ref = sm.Probit(y, X_const).fit(disp=False)
        assert math.isclose(p_res["coef"], float(p_ref.params[1]), abs_tol=1e-10)
        assert math.isclose(p_res["se"], float(p_ref.bse[1]), abs_tol=1e-10)
        assert 0.75 < p_res["auroc"] < 0.95

        l_res = stats.probit_logit_auroc(y, x, model="logit")
        l_ref = sm.Logit(y, X_const).fit(disp=False)
        assert math.isclose(l_res["coef"], float(l_ref.params[1]), abs_tol=1e-10)

        # Mann-Whitney tie-aware AUROC exact vs trapezoidal ROC integration
        y_tie = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 1])
        s_tie = np.array([0.1, 0.2, 0.2, 0.2, 0.5, 0.5, 0.8, 0.8, 0.5, 0.9])
        auroc_mw = stats._mann_whitney_auroc(y_tie, s_tie)
        # Exact trapezoidal integration over distinct descending thresholds
        thresholds = np.r_[np.inf, np.sort(np.unique(s_tie))[::-1]]
        tprs = [np.mean(s_tie[y_tie == 1] >= thr) for thr in thresholds]
        fprs = [np.mean(s_tie[y_tie == 0] >= thr) for thr in thresholds]
        auroc_trapz = float(np.trapezoid(tprs, fprs))
        assert math.isclose(auroc_mw, auroc_trapz, abs_tol=1e-12)
        assert math.isclose(stats._mann_whitney_auroc(np.array([0, 0, 1, 1]), np.array([1, 2, 3, 4])), 1.0)
        assert math.isclose(stats._mann_whitney_auroc(np.array([0, 0, 1, 1]), np.array([4, 3, 2, 1])), 0.0)
        assert math.isclose(stats._mann_whitney_auroc(np.array([0, 0, 1, 1]), np.array([1, 1, 1, 1])), 0.5)

        # Complete separation triggers BFGS/Powell fallback without crashing
        x_sep = np.linspace(-3.0, 3.0, 40)
        y_sep = (x_sep > 0.0).astype(int)
        sep_res = stats.probit_logit_auroc(y_sep, x_sep, model="probit")
        assert sep_res["auroc"] == pytest.approx(1.0, abs=1e-9)
        assert math.isfinite(sep_res["coef"]) and sep_res["coef"] > 0

        # Single-class raises ValueError
        with pytest.raises(ValueError):
            stats.probit_logit_auroc(np.zeros(20), np.linspace(0, 1, 20))

    def test_quantile_reg_heteroskedastic_oracle(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        x = rng.uniform(0.0, 4.0, size=n)
        # Heteroskedastic downside fan: slope increases strongly across quantiles
        y = 2.0 + 0.5 * x + (0.2 + 0.6 * x) * rng.normal(size=n)
        res = stats.quantile_reg(y, x, quantiles=(0.05, 0.50, 0.95))
        assert res[0.05]["coef"] < res[0.50]["coef"] < res[0.95]["coef"]

        X_c = sm.add_constant(x)
        for q in (0.05, 0.50, 0.95):
            ref = QuantReg(y, X_c).fit(q=q, max_iter=2000)
            assert math.isclose(res[q]["coef"], float(ref.params[1]), abs_tol=1e-8)

    def test_ar1_halflife_and_nan_gap_lagging(self) -> None:
        rng = np.random.default_rng(99)
        rho_true = 0.85
        n = 500
        s = np.zeros(n)
        for t in range(1, n):
            s[t] = 0.2 + rho_true * s[t - 1] + rng.normal(scale=0.3)

        out = stats.ar1_halflife(s)
        expected_hl = -math.log(2.0) / math.log(out["rho"])
        assert math.isclose(out["halflife_periods"], expected_hl, abs_tol=1e-12)

        # Internal NaN gap MUST exclude both (t, t-1) and (t+1, t) pairs, NOT bridge across NaN!
        s_gap = s.copy()
        s_gap[50] = np.nan
        out_gap = stats.ar1_halflife(s_gap)
        assert out_gap["nobs"] == (n - 1) - 2

        # Non-stationary (rho >= 1) and negative rho yield halflife None
        explosive = np.array([1.05**t for t in range(30)], dtype=float)
        assert stats.ar1_halflife(explosive)["halflife_periods"] is None
        alternating = np.array([(-0.8) ** t for t in range(40)], dtype=float)
        assert stats.ar1_halflife(alternating)["halflife_periods"] is None

        # Constant / zero-variance series raises ValueError cleanly (never KeyError)
        for const_series in (np.ones(20), np.full(20, 5.0), np.zeros(20)):
            with pytest.raises(ValueError, match="zero variance"):
                stats.ar1_halflife(const_series)

    @pytest.mark.parametrize("two_way", [False, True])
    @pytest.mark.parametrize("cluster_entity", [True, False])
    def test_panel_fe_ols_matches_statsmodels_lsdv_on_unbalanced_panel(
        self, two_way: bool, cluster_entity: bool
    ) -> None:
        rng = np.random.default_rng(2026)
        n_ent, n_time = 25, 12
        ent_fe = rng.normal(scale=2.0, size=n_ent)
        time_fe = rng.normal(scale=1.5, size=n_time)

        rows = []
        for i in range(n_ent):
            for t in range(n_time):
                # 25% unbalanced missingness
                if rng.uniform() < 0.25:
                    continue
                x1 = rng.normal() + 0.5 * ent_fe[i] + 0.4 * time_fe[t]
                x2 = rng.normal() - 0.3 * ent_fe[i]
                y = 1.75 * x1 - 0.9 * x2 + ent_fe[i] + time_fe[t] + rng.normal(scale=0.8)
                rows.append({"ent": f"C{i:02d}", "yr": 2000 + t, "y": y, "x1": x1, "x2": x2})
        df = pd.DataFrame(rows)

        fwl = stats.panel_fe_ols(
            df,
            y_col="y",
            x_cols=["x1", "x2"],
            entity_col="ent",
            time_col="yr" if two_way else None,
            cluster_entity=cluster_entity,
            use_t=False,
        )

        # Build exact statsmodels LSDV design matrix
        d_ent = pd.get_dummies(df["ent"], drop_first=False, dtype=float)
        parts = [df[["x1", "x2"]], d_ent]
        if two_way:
            parts.append(pd.get_dummies(df["yr"], drop_first=True, dtype=float))
        X_lsdv = pd.concat(parts, axis=1).to_numpy(dtype=float)
        y_vec = df["y"].to_numpy(dtype=float)

        if cluster_entity:
            groups = pd.factorize(df["ent"], sort=True)[0]
            ref = sm.OLS(y_vec, X_lsdv).fit(
                cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True}
            )
        else:
            ref = sm.OLS(y_vec, X_lsdv).fit(cov_type="HC1")

        assert fwl["df_resid"] == int(ref.df_resid)
        for idx, col in enumerate(["x1", "x2"]):
            assert math.isclose(fwl["params"][col], float(ref.params[idx]), abs_tol=1e-10)
            assert math.isclose(fwl["bse"][col], float(ref.bse[idx]), abs_tol=1e-10)
            assert math.isclose(fwl["pvalues"][col], float(ref.pvalues[idx]), abs_tol=1e-10)

    def test_panel_fe_ols_disconnected_bipartite_components_exact_dof(self) -> None:
        rng = np.random.default_rng(55)
        rows = []
        # Component A: entities 0..4 only in years 2000..2004
        for i in range(5):
            for t in range(2000, 2005):
                x = rng.normal()
                rows.append({"ent": f"A{i}", "yr": t, "x": x, "y": 2.0 * x + i + (t - 2000) + rng.normal(scale=0.3)})
        # Component B: entities 5..9 only in years 2010..2014 (disconnected!)
        for i in range(5, 10):
            for t in range(2010, 2015):
                x = rng.normal()
                rows.append({"ent": f"B{i}", "yr": t, "x": x, "y": 2.0 * x + i + (t - 2010) + rng.normal(scale=0.3)})
        df = pd.DataFrame(rows)

        fwl = stats.panel_fe_ols(df, "y", "x", "ent", "yr", cluster_entity=True)
        X_lsdv = pd.concat(
            [
                df[["x"]],
                pd.get_dummies(df["ent"], drop_first=False, dtype=float),
                pd.get_dummies(df["yr"], drop_first=True, dtype=float),
            ],
            axis=1,
        ).to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = sm.OLS(df["y"].to_numpy(dtype=float), X_lsdv).fit()
        # Two disconnected components drop 2 time-dummy ranks instead of 1: k_absorbed = 10 + 8 = 18
        assert fwl["df_resid"] == int(ref.df_resid)
        assert math.isclose(fwl["coef"], float(ref.params[0]), abs_tol=1e-10)

    def test_panel_fe_ols_rejects_absorbed_collinear_and_duplicate_columns(self) -> None:
        rng = np.random.default_rng(777)
        e_fe = rng.normal(scale=3.0, size=20)
        t_fe = rng.normal(scale=2.0, size=15)
        rows = []
        for i in range(20):
            for t in range(15):
                if rng.uniform() < 0.35:
                    continue
                x1 = rng.normal() + 0.6 * e_fe[i] - 0.4 * t_fe[t]
                rows.append(
                    {
                        "ent": f"E{i:02d}",
                        "yr": 1990 + t,
                        "y": -1.3 * x1 + e_fe[i] + t_fe[t] + rng.normal(scale=0.9),
                        "x1": x1,
                        "x_collinear": 2.0 * x1 + e_fe[i] + t_fe[t],
                        "x_dup": 2.0 * x1,
                        "time_inv": 100.3 + 7.13 * i,
                        "global_vix": 15.7 + 1.37 * t,
                    }
                )
        df = pd.DataFrame(rows)

        # (1) Time-invariant regressor in 1-way FE (solo and paired)
        with pytest.raises(ValueError, match="absorbed by fixed effects"):
            stats.panel_fe_ols(df, "y", ["time_inv"], "ent", time_col=None)
        with pytest.raises(ValueError, match="absorbed by fixed effects"):
            stats.panel_fe_ols(df, "y", ["x1", "time_inv"], "ent", time_col=None)

        # (2) Entity-invariant / purely time-varying regressor in 2-way FE
        with pytest.raises(ValueError, match="absorbed by fixed effects"):
            stats.panel_fe_ols(df, "y", ["x1", "global_vix"], "ent", time_col="yr")

        # (3) Collinear pair x2 = 2*x1 + fe_i + fe_t (2-way) and x_dup = 2*x1 (1-way)
        with pytest.raises(ValueError, match="Collinear"):
            stats.panel_fe_ols(df, "y", ["x1", "x_collinear"], "ent", time_col="yr")
        with pytest.raises(ValueError, match="Collinear"):
            stats.panel_fe_ols(df, "y", ["x1", "x_dup"], "ent", time_col=None)

        # (4) Duplicate or overlapping columns raise ValueError (not TypeError)
        with pytest.raises(ValueError, match="Duplicate"):
            stats.panel_fe_ols(df, "y", ["x1", "x1"], "ent", time_col="yr")
        with pytest.raises(ValueError, match="overlap"):
            stats.panel_fe_ols(df, "y", ["x1", "yr"], "ent", time_col="yr")
        with pytest.raises(ValueError, match="overlap"):
            stats.panel_fe_ols(df, "y", ["x1", "ent"], "ent", time_col=None)
        with pytest.raises(ValueError, match="overlap"):
            stats.panel_fe_ols(df, "y", ["x1", "y"], "ent", time_col=None)

    def test_align_xy_tight_constant_detection_near_one_and_zlb_regimes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")

        # (A) Live cached FRED:FEDFUNDS 2009–2015 ZLB daily gross factor (std ~ 1.08e-6)
        ff, _ = fred.get_series("FEDFUNDS", offline_only=True)
        gross_ff_daily = 1.0 + (ff.loc["2009-01-01":"2015-11-01"].dropna() / 100.0) / 365.0
        assert len(gross_ff_daily) == 83
        assert 1e-7 < float(np.std(gross_ff_daily)) < 1e-5
        ar_ff = stats.ar1_halflife(gross_ff_daily)
        assert ar_ff["nobs"] == 82
        assert math.isfinite(ar_ff["rho"]) and 0.5 < ar_ff["rho"] < 1.0
        assert math.isfinite(ar_ff["intercept"])
        assert ar_ff["halflife_periods"] is not None and ar_ff["halflife_periods"] > 0.0

        # Exact statsmodels parity for the live ZLB AR(1)
        arr_ff = gross_ff_daily.to_numpy(dtype=float)
        ref_ar = sm.OLS(arr_ff[1:], sm.add_constant(arr_ff[:-1])).fit(cov_type="HC1")
        assert math.isclose(ar_ff["rho"], float(ref_ar.params[1]), rel_tol=1e-12)
        assert math.isclose(ar_ff["intercept"], float(ref_ar.params[0]), rel_tol=1e-12)

        # (B) Synthetic near-1 regressor x_zlb = 1 + 8e-6 * z across all _align_xy estimators
        rng = np.random.default_rng(2026)
        n = 150
        z = np.zeros(n)
        for t in range(1, n):
            z[t] = 0.85 * z[t - 1] + rng.normal(scale=0.4)
        x_zlb = 1.0 + (z / (np.max(np.abs(z)) + 1e-12)) * 8e-6
        y_zlb = 2.5 + 50000.0 * (x_zlb - 1.0) + rng.normal(scale=0.05, size=n)

        # ols_fit includes "const" and matches statsmodels with sm.add_constant(x_zlb)
        ref_ols = sm.OLS(y_zlb, sm.add_constant(x_zlb)).fit(cov_type="HC1")
        got_ols = stats.ols_fit(y_zlb, x_zlb, cov_type="HC1", add_constant=True)
        assert "const" in got_ols["params"]
        assert math.isclose(got_ols["coef"], float(ref_ols.params[1]), rel_tol=1e-12)
        assert math.isclose(got_ols["params"]["const"], float(ref_ols.params[0]), rel_tol=1e-12)

        # quantile_reg includes "const" and matches statsmodels QuantReg
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_qr = QuantReg(y_zlb, sm.add_constant(x_zlb)).fit(q=0.50, max_iter=2000)
        got_qr = stats.quantile_reg(y_zlb, x_zlb, quantiles=(0.50,), add_constant=True)
        assert "const" in got_qr[0.50]["params"]
        assert math.isclose(got_qr[0.50]["coef"], float(ref_qr.params[1]), rel_tol=1e-8)

        # probit_logit_auroc includes "const", matches statsmodels Logit, and preserves high AUROC
        for thr in (2.55, float(np.median(y_zlb))):
            y_bin = (y_zlb > thr).astype(int)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref_lg = sm.Logit(y_bin, sm.add_constant(x_zlb)).fit(disp=False)
            got_lg = stats.probit_logit_auroc(y_bin, x_zlb, model="logit", add_constant=True)
            assert "const" in got_lg["params"]
            assert got_lg["auroc"] > 0.90
            assert math.isclose(got_lg["coef"], float(ref_lg.params[1]), rel_tol=1e-12)

        # chow_f_test across pre-GFC vs ZLB keeps 2 columns in both samples cleanly
        x_pre = 1.0 + 1e-4 * z
        y_pre = 2.5 + 50000.0 * (x_pre - 1.0) + rng.normal(scale=0.05, size=n)
        cf = stats.chow_f_test(y_pre, x_pre, y_zlb, x_zlb, break_year=2009)
        assert cf["break_year"] == 2009
        assert cf["statistic"] is not None and math.isfinite(cf["statistic"])
        assert cf["p_value"] is not None and math.isfinite(cf["p_value"])

        # Genuine constant-1 column np.ones(n) still recognized as intercept-only
        fit_ones = stats.ols_fit(y_zlb, np.ones(n), cov_type="HC1", add_constant=True)
        assert len(fit_ones["params"]) == 1
        assert math.isclose(fit_ones["coef"], float(np.mean(y_zlb)), abs_tol=1e-12)

        # Popoviciu boundary around 1.0 +/- 1e-12 raises ValueError cleanly (never KeyError)
        for eps in (1e-12, 2e-12):
            osc = np.array([1.0 - eps, 1.0 + eps] * 25, dtype=float)
            with pytest.raises(ValueError):
                stats.ar1_halflife(osc)

    def test_panel_fe_ols_scale_invariance_small_regressors_and_zero_const_rejection(
        self,
    ) -> None:
        rng = np.random.default_rng(2026)
        n_ent, n_time = 20, 15
        e_fe = rng.normal(scale=3.0, size=n_ent)
        t_fe = rng.normal(scale=2.0, size=n_time)
        all_pairs = [(i, t) for i in range(n_ent) for t in range(n_time)]
        chosen_idx = rng.choice(len(all_pairs), size=195, replace=False)
        rows = []
        for idx in sorted(chosen_idx):
            i, t = all_pairs[int(idx)]
            x1 = rng.normal() + 0.6 * e_fe[i] - 0.4 * t_fe[t]
            x2 = rng.normal() - 0.25 * e_fe[i]
            rows.append(
                {
                    "ent": f"E{i:02d}",
                    "yr": 1990 + t,
                    "y": -1.3 * x1 + 0.7 * x2 + e_fe[i] + t_fe[t] + rng.normal(scale=0.9),
                    "x1": x1,
                    "x2": x2,
                    "small_1e12": x1 * 1e-12,
                    "zeros": 0.0,
                    "tiny_const": 1e-12,
                }
            )
        df = pd.DataFrame(rows)
        assert len(df) == 195

        # (1) n=195 unbalanced 2-way panel: x * 1e-12 matches scaled statsmodels LSDV
        d_ent = pd.get_dummies(df["ent"], drop_first=False, dtype=float)
        d_yr = pd.get_dummies(df["yr"], drop_first=True, dtype=float)
        X_lsdv = pd.concat([df[["x1"]], d_ent, d_yr], axis=1).to_numpy(dtype=float)
        groups = pd.factorize(df["ent"], sort=True)[0]
        y_vec = df["y"].to_numpy(dtype=float)

        for cluster_flag in (True, False):
            if cluster_flag:
                ref = sm.OLS(y_vec, X_lsdv).fit(
                    cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True}
                )
            else:
                ref = sm.OLS(y_vec, X_lsdv).fit(cov_type="HC1")

            got = stats.panel_fe_ols(
                df, "y", ["small_1e12"], "ent", time_col="yr", cluster_entity=cluster_flag
            )
            assert got["df_resid"] == int(ref.df_resid)
            assert math.isclose(got["coef"], float(ref.params[0]) * 1e12, rel_tol=1e-10)
            assert math.isclose(got["se"], float(ref.bse[0]) * 1e12, rel_tol=1e-10)
            assert math.isclose(got["pvalue"], float(ref.pvalues[0]), abs_tol=1e-10)

        # (2) Mixed scale [x1 * 1e-12, x2] matches scaled LSDV
        X_lsdv_m = pd.concat([df[["x1", "x2"]], d_ent, d_yr], axis=1).to_numpy(dtype=float)
        ref_m = sm.OLS(y_vec, X_lsdv_m).fit(
            cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True}
        )
        got_m = stats.panel_fe_ols(
            df, "y", ["small_1e12", "x2"], "ent", time_col="yr", cluster_entity=True
        )
        assert math.isclose(got_m["params"]["small_1e12"], float(ref_m.params[0]) * 1e12, rel_tol=1e-10)
        assert math.isclose(got_m["params"]["x2"], float(ref_m.params[1]), rel_tol=1e-10)
        assert math.isclose(got_m["bse"]["small_1e12"], float(ref_m.bse[0]) * 1e12, rel_tol=1e-10)
        assert math.isclose(got_m["bse"]["x2"], float(ref_m.bse[1]), rel_tol=1e-10)

        # (3) Small 4x5 (n=20) 2-way panel: x * 1e-11 matches scaled LSDV
        rows_s = []
        for i in range(4):
            for t in range(5):
                xu = rng.normal()
                rows_s.append(
                    {
                        "ent": f"S{i}",
                        "yr": 2020 + t,
                        "y": 2.0 * xu + i + t + rng.normal(scale=0.1),
                        "xu": xu,
                        "x_1e11": xu * 1e-11,
                    }
                )
        df_s = pd.DataFrame(rows_s)
        assert len(df_s) == 20
        X_lsdv_s = pd.concat(
            [
                df_s[["xu"]],
                pd.get_dummies(df_s["ent"], drop_first=False, dtype=float),
                pd.get_dummies(df_s["yr"], drop_first=True, dtype=float),
            ],
            axis=1,
        ).to_numpy(dtype=float)
        groups_s = pd.factorize(df_s["ent"], sort=True)[0]
        ref_s = sm.OLS(df_s["y"].to_numpy(dtype=float), X_lsdv_s).fit(
            cov_type="cluster", cov_kwds={"groups": groups_s, "use_correction": True}
        )
        got_s = stats.panel_fe_ols(df_s, "y", ["x_1e11"], "ent", time_col="yr", cluster_entity=True)
        assert got_s["df_resid"] == int(ref_s.df_resid)
        assert math.isclose(got_s["coef"], float(ref_s.params[0]) * 1e11, rel_tol=1e-10)
        assert math.isclose(got_s["se"], float(ref_s.bse[0]) * 1e11, rel_tol=1e-10)

        # (4) All-zero column (0.0) and tiny constant (1e-12) STILL raise ValueError cleanly
        for bad_col in ("zeros", "tiny_const"):
            with pytest.raises(ValueError, match="absorbed by fixed effects"):
                stats.panel_fe_ols(df, "y", [bad_col], "ent", time_col="yr")
            with pytest.raises(ValueError, match="absorbed by fixed effects"):
                stats.panel_fe_ols(df, "y", ["x1", bad_col], "ent", time_col=None)

    def test_align_xy_rejects_duplicate_dataframe_columns(self) -> None:
        rng = np.random.default_rng(404)
        n = 60
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        y = 1.0 + 1.5 * x1 - 0.8 * x2 + rng.normal(scale=0.5, size=n)
        y_bin = (y > float(np.median(y))).astype(int)

        df_dup = pd.DataFrame(np.column_stack([x1, x2]), columns=["dup", "dup"])
        df_coerced = pd.DataFrame(np.column_stack([x1, x2]), columns=[0, "0"])

        for X_bad in (df_dup, df_coerced):
            with pytest.raises(ValueError, match="Duplicate column names"):
                stats.ols_fit(pd.Series(y), X_bad, cov_type="HC1")
            with pytest.raises(ValueError, match="Duplicate column names"):
                stats.ols_fit(y, X_bad, cov_type="HC1")

        with pytest.raises(ValueError, match="Duplicate column names"):
            stats.probit_logit_auroc(pd.Series(y_bin), df_dup, model="logit")
        with pytest.raises(ValueError, match="Duplicate column names"):
            stats.quantile_reg(pd.Series(y), df_dup, quantiles=(0.50,))
        with pytest.raises(ValueError, match="Duplicate column names"):
            stats.chow_f_test(
                pd.Series(y[:30]),
                df_dup.iloc[:30],
                pd.Series(y[30:]),
                df_dup.iloc[30:],
                break_year=2000,
            )

    def test_chow_welch_and_chow_f_tests(self) -> None:
        # Hand-verified Welch test
        w = stats.chow_welch_break_test(1.0, 0.2, 50, 2.0, 0.3, 60, break_year=1995)
        expected_t = (2.0 - 1.0) / math.sqrt(0.04 + 0.09)
        expected_dof = (0.13**2) / ((0.04**2) / 49.0 + (0.09**2) / 59.0)
        expected_p = float(2.0 * scipy_stats.t.sf(abs(expected_t), df=expected_dof))
        assert math.isclose(w["statistic"], expected_t, abs_tol=1e-12)
        assert math.isclose(w["p_value"], expected_p, abs_tol=1e-12)
        assert w["break_year"] == 1995

        # Graceful None / zero SE handling
        w_none = stats.chow_welch_break_test(1.0, None, 50, 2.0, 0.3, 60, break_year=1995)
        assert w_none["statistic"] is None and w_none["p_value"] is None
        w_zero = stats.chow_welch_break_test(1.0, 0.0, 50, 2.0, 0.0, 60, break_year=1995)
        assert w_zero["statistic"] is None and w_zero["p_value"] is None
        w_nan = stats.chow_welch_break_test(1.0, float("nan"), 50, 2.0, 0.3, 60, break_year=1995)
        assert w_nan["statistic"] is None and w_nan["p_value"] is None

        # Negative or boolean standard errors MUST raise ValueError
        with pytest.raises(ValueError, match="non-negative"):
            stats.chow_welch_break_test(1.0, -0.2, 50, 2.0, 0.3, 60, break_year=1995)
        with pytest.raises(ValueError, match="non-negative"):
            stats.chow_welch_break_test(1.0, 0.2, 50, 2.0, -0.3, 60, break_year=1995)
        with pytest.raises(ValueError, match="boolean"):
            stats.chow_welch_break_test(1.0, True, 50, 2.0, 0.3, 60, break_year=1995)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            stats.chow_welch_break_test(1.0, 0.2, 50, 2.0, np.bool_(False), 60, break_year=1995)  # type: ignore[arg-type]

        # Chow F-test: structural break vs null break
        rng = np.random.default_rng(11)
        x1, x2 = rng.normal(size=80), rng.normal(size=80)
        y1 = 1.0 + 2.0 * x1 + rng.normal(scale=0.5, size=80)
        y2_same = 1.0 + 2.0 * x2 + rng.normal(scale=0.5, size=80)
        y2_break = 1.0 - 1.5 * x2 + rng.normal(scale=0.5, size=80)

        cf_null = stats.chow_f_test(y1, x1, y2_same, x2, break_year=2000)
        cf_break = stats.chow_f_test(y1, x1, y2_break, x2, break_year=2000)
        assert cf_null["p_value"] > 0.05
        assert cf_break["p_value"] < 1e-10

    def test_shiller_variance_bound_rational_vs_excess_volatility(self) -> None:
        # Exact rational present-value price P_t = P*_t => variance_ratio == 1.0
        T = 80
        r = 0.05
        gamma = 1.0 / (1.0 + r)
        div = 2.0 + 0.05 * np.arange(T, dtype=float)
        p_rational = np.empty(T, dtype=float)
        p_rational[-1] = div[-1] / r
        for t in range(T - 2, -1, -1):
            p_rational[t] = gamma * (p_rational[t + 1] + div[t])

        res_rat = stats.shiller_variance_bound(p_rational, div, discount_rate=r, detrend=False)
        assert math.isclose(res_rat["variance_ratio"], 1.0, abs_tol=1e-12)
        assert len(res_rat["p_star"]) == T

        # Noisy excess-volatility price on both detrend=False and detrend=True
        rng = np.random.default_rng(77)
        p_noisy = p_rational * np.exp(rng.normal(scale=0.35, size=T))
        res_raw = stats.shiller_variance_bound(p_noisy, div, discount_rate=r, detrend=False)
        res_det = stats.shiller_variance_bound(p_noisy, div, detrend=True)
        assert res_raw["sigma_p"] > res_raw["sigma_p_star"]
        assert res_det["sigma_p"] > res_det["sigma_p_star"]
        assert len(res_det["p_star"]) == T

        # Exact Shiller (1981) Eq. 2 Gordon-growth rational benchmark:
        # D_t = lam^t, P_t = D_t / (1 + r - lam) => p_star_det == p_det & identical r_bar
        lam_g = 1.02
        r_g = 0.07
        t_idx = np.arange(60, dtype=float)
        d_gordon = lam_g**t_idx
        p_gordon = d_gordon / (1.0 + r_g - lam_g)
        growth_factor = lam_g ** (t_idx - float(len(t_idx) - 1))
        p_det_exact = p_gordon / growth_factor
        r_bar_exact = (1.0 + r_g) / lam_g - 1.0

        res_g_fixed = stats.shiller_variance_bound(
            p_gordon, d_gordon, discount_rate=r_g, detrend=True
        )
        res_g_auto = stats.shiller_variance_bound(
            p_gordon, d_gordon, discount_rate=None, detrend=True
        )
        assert math.isclose(res_g_fixed["discount_rate"], r_bar_exact, abs_tol=1e-12)
        assert math.isclose(res_g_auto["discount_rate"], r_bar_exact, abs_tol=1e-12)
        assert float(np.max(np.abs(res_g_fixed["p_star"] - p_det_exact))) <= 1e-12
        assert float(np.max(np.abs(res_g_auto["p_star"] - p_det_exact))) <= 1e-12

        # Reject NaN, Inf, and bool discount_rate under both detrend modes
        for bad_r in (float("nan"), float("inf"), float("-inf"), np.nan, True, False, np.bool_(True)):
            for det_flag in (False, True):
                with pytest.raises(ValueError, match="discount_rate"):
                    stats.shiller_variance_bound(
                        p_gordon, d_gordon, discount_rate=bad_r, detrend=det_flag  # type: ignore[arg-type]
                    )

    def test_downsample_sparkline_invariants(self) -> None:
        raw_pts: list[Any] = [
            {"x": "1999", "y": None},
            ("1999b", float("nan")),
            {"x": "1999c", "y": float("inf")},
            {"x": "", "y": 5.0},
            {"x": "   ", "y": 6.0},
        ]
        for i in range(50):
            val = float(math.sin(i / 4.0) * 10.0)
            if i == 17:
                val = -99.5  # global min
            if i == 33:
                val = 123.5  # global max
            raw_pts.append({"x": str(2000 + i), "y": val})

        ds = stats.downsample_sparkline(raw_pts, target_n=18)
        assert len(ds) == 18
        assert ds[0]["x"] == "2000"
        assert ds[-1]["x"] == "2049"
        # Every output point must pass strict SparklinePoint validation (no blank x)
        for pt in ds:
            schemas.SparklinePoint.model_validate(pt)
        ys = [pt["y"] for pt in ds]
        assert -99.5 in ys
        assert 123.5 in ys
        # Chronological order preserved
        xs = [int(pt["x"]) for pt in ds]
        assert xs == sorted(xs)
        assert len(set(xs)) == 18

        # Short series (<12) returned as-is, skipping blank/whitespace x
        short = stats.downsample_sparkline(
            [("", 99.0), ("   ", 88.0), ("2020", 1.0), ("2021", 2.0)], target_n=18
        )
        assert short == [{"x": "2020", "y": 1.0}, {"x": "2021", "y": 2.0}]

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            # Priority 1: Data Revised overrides everything
            (
                dict(orig_est=-0.1, mod_est=2.2, p_modern=0.001, break_p=0.001, data_revised_flag=True),
                "Data Revised / Method Contested",
            ),
            # Priority 2: Opposite sign & p < 0.05 -> Refuted
            (
                dict(orig_est=-0.5, mod_est=0.4, p_modern=0.01, break_p=0.001),
                "Refuted / Reversed",
            ),
            # Priority 2: Collapse to statistical zero -> Refuted
            (
                dict(orig_est=1.0, mod_est=0.10, p_modern=0.45, break_p=0.01),
                "Refuted / Reversed",
            ),
            # Priority 3: Significant structural break outside +/-35% band -> Regime Shifted
            (
                dict(orig_est=-0.8, mod_est=-0.25, p_modern=0.02, break_p=0.005),
                "Regime Shifted / Evolved",
            ),
            # Priority 3 guard: Significant break in huge-N sample but tiny drift inside [0.65, 1.35] -> Confirmed
            (
                dict(orig_est=1.0, mod_est=0.92, p_modern=0.0001, break_p=0.001),
                "Confirmed",
            ),
            # Priority 4: Confirmed (negative slope, within band, p < 0.05)
            (
                dict(orig_est=-0.45, mod_est=-0.40, p_modern=0.001, break_p=0.35),
                "Confirmed",
            ),
            # Priority 4: Confirmed via within_theoretical_band even if p_modern is None
            (
                dict(orig_est=0.78, mod_est=0.74, p_modern=None, within_theoretical_band=True),
                "Confirmed",
            ),
            # Priority 5: Partial via attenuation > 35% without break
            (
                dict(orig_est=1.0, mod_est=0.50, p_modern=0.01, break_p=0.20),
                "Partially Confirmed / Attenuated",
            ),
            # Priority 5: Partial via weakened significance (0.05 <= p < 0.15)
            (
                dict(orig_est=1.0, mod_est=0.90, p_modern=0.08, break_p=0.40),
                "Partially Confirmed / Attenuated",
            ),
            # Priority 5: Partial via partial_subset_flag
            (
                dict(orig_est=1.0, mod_est=0.95, p_modern=0.001, partial_subset_flag=True),
                "Partially Confirmed / Attenuated",
            ),
            # Exhaustive fallback: opposite sign, non-significant p and non-significant break
            (
                dict(orig_est=0.5, mod_est=-0.15, p_modern=0.30, break_p=0.25),
                "Regime Shifted / Evolved",
            ),
        ],
    )
    def test_classify_verdict_truth_table(self, kwargs: dict[str, Any], expected: str) -> None:
        assert stats.classify_verdict(**kwargs) == expected

    @pytest.mark.parametrize(
        "bad_p",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            np.nan,
            True,
            False,
            np.bool_(False),
            np.bool_(True),
            -0.1,
            1.5,
        ],
    )
    def test_classify_verdict_rejects_invalid_pvalues(self, bad_p: Any) -> None:
        with pytest.raises(ValueError, match="p_modern"):
            stats.classify_verdict(1.0, 0.5, p_modern=bad_p, break_p=0.20)
        with pytest.raises(ValueError, match="break_p"):
            stats.classify_verdict(1.0, 0.5, p_modern=0.01, break_p=bad_p)
        # Even when data_revised_flag=True, invalid p-values must be rejected
        with pytest.raises(ValueError, match="p_modern"):
            stats.classify_verdict(
                1.0, 0.5, p_modern=bad_p, break_p=0.20, data_revised_flag=True
            )


# ---------------------------------------------------------------------------
# 4. Hermetic Cache, Concurrency & Provider Parsing Edge Cases (tmp_path)
# ---------------------------------------------------------------------------


class TestCacheAndProvidersHermetic:
    def test_atomic_writes_and_multithreaded_registry_stress(self, tmp_path: Path) -> None:
        target = tmp_path / "sub" / "payload.bin"
        cache.atomic_write_bytes(target, b"first-payload")
        assert target.read_bytes() == b"first-payload"
        cache.atomic_write_text(target, "second-payload")
        assert target.read_text(encoding="utf-8") == "second-payload"
        assert list(target.parent.glob("*.tmp")) == []

        store = cache.RegistryStore(cache_dir=tmp_path)

        def _worker(tid: int) -> None:
            for j in range(5):
                key = f"FRED:SYNTH_{tid}_{j}"
                payload = f"{tid}-{j}".encode()
                rel = f"fred/SYNTH_{tid}_{j}.csv"
                cache.atomic_write_bytes(store.resolve_raw_path(rel), payload)
                meta = schemas.DataSourceMeta(
                    provider="FRED",
                    series_id=f"SYNTH_{tid}_{j}",
                    url=f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=SYNTH_{tid}_{j}",
                    fetched_at="2026-12-30T19:00:00Z",
                    sha256=cache.sha256_bytes(payload),
                    raw_path=rel,
                    byte_size=len(payload),
                    start_date="2020-01-01",
                    end_date="2025-01-01",
                    observation_count=6,
                )
                store.put(key, meta)

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_worker, range(16)))

        all_entries = store.load_all()
        assert len(all_entries) == 80
        assert store.get("FRED:SYNTH_15_4") is not None

    def test_offline_mode_miss_and_zero_write_hit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_RAW_MACRO_DIR", str(tmp_path))
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")

        # Miss raises CacheMissError without creating lock files
        with pytest.raises(cache.CacheMissError):
            fred.get_series("GDPC1")
        assert not (tmp_path / ".fetch_registry.lock").exists()

        # Populate a valid cached CSV manually
        csv_bytes = b"observation_date,GDPC1\n2024-01-01,22750.0\n2024-04-01,22900.5\n"
        rel = "fred/GDPC1.csv"
        cache.atomic_write_bytes(tmp_path / rel, csv_bytes)
        reg_file = tmp_path / "fetch_registry.json"
        meta = _make_valid_source_meta(
            sha256=cache.sha256_bytes(csv_bytes),
            byte_size=len(csv_bytes),
            start_date="2024-01-01",
            end_date="2024-04-01",
            observation_count=2,
        )
        cache.atomic_write_text(reg_file, json.dumps({"FRED:GDPC1": meta}))
        mtime_before = reg_file.stat().st_mtime_ns

        series, loaded_meta = fred.get_series("GDPC1")
        assert len(series) == 2
        assert loaded_meta.observation_count == 2
        assert reg_file.stat().st_mtime_ns == mtime_before
        assert not (tmp_path / ".fetch_registry.lock").exists()

    def test_worldbank_multipage_pagination_and_error_rejection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []

        def _fake_fetch(url: str, **kwargs: Any) -> tuple[bytes, str]:
            calls.append(url)
            if "BAD.IND" in url:
                err_payload = [{"message": [{"id": "120", "key": "Invalid value", "value": "Deprecated"}]}]
                return json.dumps(err_payload).encode("utf-8"), url
            if "page=1" in url:
                page1 = [
                    {"page": 1, "pages": 2, "per_page": 3, "total": 5},
                    [
                        {"country": {"id": "US", "value": "United States"}, "countryiso3code": "USA", "date": "2020", "value": 60000.0},
                        {"country": {"id": "US", "value": "United States"}, "countryiso3code": "USA", "date": "2021", "value": 62000.0},
                        {"country": {"id": "1W", "value": "World"}, "countryiso3code": "WLD", "date": "2021", "value": 12000.0},
                    ],
                ]
                return json.dumps(page1).encode("utf-8"), url
            if "page=2" in url:
                page2 = [
                    {"page": 2, "pages": 2, "per_page": 3, "total": 5},
                    [
                        {"country": {"id": "GB", "value": "United Kingdom"}, "countryiso3code": "GBR", "date": "2020", "value": 42000.0},
                        {"country": {"id": "GB", "value": "United Kingdom"}, "countryiso3code": "GBR", "date": "2021", "value": None},
                    ],
                ]
                return json.dumps(page2).encode("utf-8"), url
            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(worldbank, "fetch_bytes_httpx", _fake_fetch)
        monkeypatch.setenv("ECON_CANON_OFFLINE", "0")

        df, meta = worldbank.get_indicator(
            "NY.GDP.PCAP.KD",
            countries="all",
            date_range="2020:2021",
            per_page=3,
            cache_dir=tmp_path,
            offline_only=False,
        )
        assert len(calls) == 2
        assert any("page=1" in u for u in calls) and any("page=2" in u for u in calls)
        assert len(df) == 4  # 4 non-null rows across both pages
        assert meta.observation_count == 4
        assert set(df["iso3"]) == {"USA", "GBR", "WLD"}

        # Full raw cached payload preserves all 5 merged records
        df_all, _ = worldbank.get_indicator(
            "NY.GDP.PCAP.KD",
            countries="all",
            date_range="2020:2021",
            dropna=False,
            cache_dir=tmp_path,
            offline_only=True,
        )
        assert len(df_all) == 5

        # Deprecated WB error payload MUST be rejected
        with pytest.raises(cache.ProviderFetchError, match="World Bank API error"):
            worldbank.get_indicator(
                "BAD.IND", cache_dir=tmp_path, offline_only=False
            )

    def test_imf_spurious_empty_key_and_country_filtering(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_countries = {
            "countries": {
                "USA": {"label": "United States"},
                "GBR": {"label": "United Kingdom"},
            }
        }
        fake_ind = {
            "values": {
                "NGDP_RPCH": {
                    "USA": {"2024": 2.8, "2025": 2.1},
                    "GBR": {"2024": 1.1},
                    "AFQ": {"2024": 3.5},  # 3-letter region aggregate
                    "OAE": {"2024": 1.9},  # 3-letter group aggregate
                    "MAE": {"2024": 2.0},  # 3-letter group aggregate
                },
                "": {"": {"2024": 999.0}},  # Spurious empty WEO sibling key
            }
        }

        def _fake_imf_fetch(url: str) -> bytes:
            if url.endswith("/countries"):
                return json.dumps(fake_countries).encode("utf-8")
            return json.dumps(fake_ind).encode("utf-8")

        monkeypatch.setattr(imf, "_fetch_imf_bytes", _fake_imf_fetch)
        df, meta = imf.get_indicator("NGDP_RPCH", cache_dir=tmp_path, offline_only=False)
        assert "" not in set(df["iso3"])
        assert set(df["iso3"]) == {"USA", "GBR", "AFQ", "OAE", "MAE"}
        assert meta.observation_count == 6

        imf.get_countries_meta(cache_dir=tmp_path, offline_only=False)
        filtered = imf.filter_countries_only(df, cache_dir=tmp_path, offline_only=True)
        assert set(filtered["iso3"]) == {"USA", "GBR"}

    def test_ken_french_sentinel_and_annual_exclusion(self) -> None:
        sample_csv = "\n".join(
            [
                "This file was created by CMPT_ME_BEME_RETS",
                "Missing data are indicated by -99.99 or -999.",
                "",
                ",Mkt-RF,SMB,HML,RF",
                "192607,   2.89,  -2.42,  -2.75,   0.22",
                "192608, -99.99,   1.10, -999.0,   0.25",
                "",
                " Annual Factors: January-December",
                ",Mkt-RF,SMB,HML,RF",
                "  1927,  29.47,  -2.04,  -4.54,   3.12",
            ]
        )
        df_pct = academic._parse_ken_french_csv_text(sample_csv, as_decimal=False)
        assert len(df_pct) == 2
        assert list(df_pct["year_month"]) == ["192607", "192608"]
        assert math.isclose(df_pct.loc[0, "Mkt-RF"], 2.89, abs_tol=1e-12)
        assert pd.isna(df_pct.loc[1, "Mkt-RF"])
        assert pd.isna(df_pct.loc[1, "HML"])

        df_dec = academic._parse_ken_french_csv_text(sample_csv, as_decimal=True)
        assert math.isclose(df_dec.loc[0, "Mkt-RF"], 0.0289, abs_tol=1e-12)
        assert pd.isna(df_dec.loc[1, "Mkt-RF"])

    def test_bis_literal_nan_parsing_namibia_na_and_finite_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_text = "\n".join(
            [
                "FREQ,REF_AREA,Series,2025-08,2025-09,2025-10,2025-11",
                "M,NA,M:NA:1,100.5,NaN,nan,",
                "M,US,M:US:1,102.0,103.0,NaN,Inf",
                "M,GB,M:GB:1,99.0,,NaN,-Inf",
            ]
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("WS_SYNTH_csv_col.csv", csv_text.encode("utf-8"))
        raw_zip = buf.getvalue()

        monkeypatch.setattr(
            bis,
            "fetch_bytes_httpx",
            lambda url, **kwargs: (raw_zip, url),
        )
        df, meta = bis.get_flow("WS_SYNTH", cache_dir=tmp_path, offline_only=False)

        # Namibia ISO-2 'NA' MUST stay literal string 'NA' (not NaN)
        assert df.loc[df["Series"] == "M:NA:1", "REF_AREA"].iloc[0] == "NA"
        # ZERO time columns may be string-typed
        for col in ("2025-08", "2025-09", "2025-10", "2025-11"):
            assert pd.api.types.is_numeric_dtype(df[col].dtype), f"{col} had dtype {df[col].dtype}"
        assert pd.isna(df.loc[df["Series"] == "M:US:1", "2025-10"].iloc[0])
        assert pd.isna(df.loc[df["Series"] == "M:NA:1", "2025-09"].iloc[0])
        # Exact finite count: 2025-08 (3) + 2025-09 (1) = 4 (excludes '', NaN, nan, Inf, -Inf)
        assert meta.observation_count == 4
        assert meta.start_date == "2025-08"
        assert meta.end_date == "2025-09"

        melted = bis.melt_bis_time_cols(df, freq="M")
        assert len(melted) == 4
        assert np.all(np.isfinite(melted["value"].to_numpy(dtype=float)))
        assert "NA" in set(melted["REF_AREA"])


# ---------------------------------------------------------------------------
# 5. Live Prefetched Cache Integrity & Offline Adapter Verification (215/215)
# ---------------------------------------------------------------------------


class TestPrefetchedLiveCache:
    def test_all_215_prefetched_artifacts_sha256_verified_offline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
        res = prefetch.verify_cache()
        assert res["expected_count"] == 215
        assert res["missing"] == []
        assert res["errors"] == []
        assert res["verified_count"] == 215
        assert res["ok"] is True

    def test_offline_fred_parse_and_bls_missing_gap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
        gdpc1, meta = fred.get_series("GDPC1")
        assert isinstance(gdpc1.index, pd.DatetimeIndex)
        assert len(gdpc1.dropna()) >= 300
        assert meta.provider == "FRED"

        unrate, _ = fred.get_series("UNRATE")
        assert len(unrate.dropna()) >= 900
        # Confirm BLS missing observation (empty CSV cell) stays NaN cleanly
        assert unrate.isna().sum() >= 1

    def test_offline_worldbank_countries_217_and_filter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
        meta_df, _ = worldbank.get_countries_meta()
        assert int((~meta_df["is_aggregate"]).sum()) == 217

        gdp_df, meta = worldbank.get_indicator("NY.GDP.PCAP.KD")
        assert list(gdp_df.columns) == ["iso3", "country", "year", "value"]
        assert "WLD" in set(gdp_df["iso3"])
        real_only = worldbank.filter_countries_only(gdp_df)
        assert "WLD" not in set(real_only["iso3"])
        assert "USA" in set(real_only["iso3"])
        assert real_only["iso3"].nunique() <= 217
        assert meta.observation_count > 10000

    def test_offline_imf_country_filter_and_case_preservation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
        countries, _ = imf.get_countries_meta()
        assert len(countries) >= 240
        assert "USA" in countries
        assert "AFQ" not in countries

        ngdp, _ = imf.get_indicator("NGDP_RPCH")
        assert list(ngdp.columns) == ["iso3", "year", "value"]
        assert "" not in set(ngdp["iso3"])
        # Confirm aggregates like AFQ/OAE/MAE exist in raw WEO and are stripped by filter
        raw_geos = set(ngdp["iso3"])
        assert raw_geos.intersection({"AFQ", "OAE", "MAE"})
        filtered = imf.filter_countries_only(ngdp)
        assert not set(filtered["iso3"]).intersection({"AFQ", "OAE", "MAE"})
        assert "USA" in set(filtered["iso3"])

        debt1, _ = imf.get_indicator("DEBT1")
        assert int(debt1["year"].min()) <= 1810
        priv, _ = imf.get_indicator("Privatedebt_all")
        assert "USA" in set(priv["iso3"])

    def test_offline_bis_multifrequency_melting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")

        # WS_CREDIT_GAP (Q)
        cg_df, _ = bis.get_flow("WS_CREDIT_GAP")
        cg_long = bis.melt_bis_time_cols(cg_df, freq="Q")
        assert not cg_long.empty
        assert {"period", "date", "value"}.issubset(cg_long.columns)
        assert pd.api.types.is_datetime64_any_dtype(cg_long["date"])
        assert cg_long["period"].str.fullmatch(r"\d{4}-Q[1-4]").all()

        # WS_CBPOL (M filtered out of 30,923 mixed M/D cols)
        cb_df, _ = bis.get_flow("WS_CBPOL")
        cb_m = bis.melt_bis_time_cols(cb_df, freq="M")
        assert not cb_m.empty
        assert cb_m["period"].str.fullmatch(r"\d{4}-\d{2}").all()
        assert "US" in set(cb_m["REF_AREA"])

        # WS_EER (M filtered out of 16,541 mixed M/D cols)
        eer_df, eer_meta = bis.get_flow("WS_EER")
        eer_m = bis.melt_bis_time_cols(eer_df, freq="M")
        assert not eer_m.empty
        assert eer_m["period"].str.fullmatch(r"\d{4}-\d{2}").all()

        # Verify zero string-typed time columns & dynamic raw-ZIP finite observation_count parity
        # across all 5 BIS flows containing literal 'NaN' cells
        store = cache.RegistryStore()
        for flow_id, preloaded in (
            ("WS_LONG_CPI", None),
            ("WS_GLI", None),
            ("WS_CBTA", None),
            ("WS_EER", (eer_df, eer_meta)),
            ("WS_CBPOL", (cb_df, store.get("BIS:WS_CBPOL"))),
        ):
            if preloaded is not None and preloaded[1] is not None:
                df_flow, meta_flow = preloaded
            else:
                df_flow, meta_flow = bis.get_flow(flow_id)
            t_cols = [c for c in df_flow.columns if bis._TIME_COL_RE.match(str(c))]
            str_time_cols = [
                c for c in t_cols if not pd.api.types.is_numeric_dtype(df_flow[c].dtype)
            ]
            assert str_time_cols == [], f"{flow_id} had non-numeric time cols: {str_time_cols[:5]}"

            # Count exact finite cells directly from the cached raw ZIP (zero hardcoded counts!)
            raw_zip_path = store.resolve_raw_path(meta_flow.raw_path)
            with zipfile.ZipFile(raw_zip_path) as zf:
                csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
                with zf.open(csv_name) as fh:
                    reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8-sig", newline=""))
                    hdr = next(reader)
                    t_indices = [i for i, col in enumerate(hdr) if bis._TIME_COL_RE.match(col)]
                    raw_finite = 0
                    for row in reader:
                        for idx in t_indices:
                            cell = row[idx] if idx < len(row) else ""
                            if not cell or cell in ("NaN", "nan"):
                                continue
                            try:
                                if math.isfinite(float(cell)):
                                    raw_finite += 1
                            except ValueError:
                                pass
            assert meta_flow.observation_count == raw_finite, (
                f"{flow_id}: meta.observation_count={meta_flow.observation_count} != raw_finite={raw_finite}"
            )

            if flow_id == "WS_LONG_CPI":
                cell = df_flow.loc[df_flow["Series"] == "M:US:628", "2025-10"].iloc[0]
                assert pd.isna(cell)
                diff = df_flow["2025-10"] - df_flow["2025-09"]
                assert pd.api.types.is_numeric_dtype(diff.dtype)

    def test_offline_owid_string_column_preservation_and_country_filter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")

        # political-regime MUST preserve categorical strings in regime_row_owid
        pol_df, _ = owid.get_chart("political-regime")
        assert "regime_row_owid" in pol_df.columns
        regimes = set(pol_df["regime_row_owid"].dropna().unique())
        assert "Liberal democracy" in regimes
        assert "Closed autocracy" in regimes

        # electoral-democracy-index MUST preserve owid_region strings AND numeric index
        dem_df, _ = owid.get_chart("electoral-democracy-index")
        assert "owid_region" in dem_df.columns
        assert "Europe" in set(dem_df["owid_region"].dropna().unique())
        assert pd.api.types.is_numeric_dtype(dem_df["electdem_vdem__estimate_best"])

        # Redirected slug cached cleanly
        rd_df, _ = owid.get_chart("research-and-development-expenditure-of-gdp")
        assert not rd_df.empty

        # Country filter strips OWID_WRL and blank codes
        mad_df, _ = owid.get_chart("gdp-per-capita-maddison-project-database")
        mad_cty = owid.filter_countries_only(mad_df)
        assert "OWID_WRL" not in set(mad_cty["code"])
        assert "USA" in set(mad_cty["code"])

    def test_offline_academic_ken_french_shiller_and_jst(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ECON_CANON_OFFLINE", "1")

        ff3, _ = academic.get_ken_french("ff3")
        ff3_dec, _ = academic.get_ken_french("ff3", as_decimal=True)
        ff5, _ = academic.get_ken_french("ff5")
        mom, _ = academic.get_ken_french("mom")

        assert len(ff3) >= 1200
        assert len(ff5) >= 750
        assert len(mom) >= 1190
        assert {"date", "year_month", "Mkt-RF", "SMB", "HML", "RF"}.issubset(ff3.columns)
        assert {"RMW", "CMA"}.issubset(ff5.columns)
        assert "Mom" in mom.columns
        assert math.isclose(
            float(ff3.loc[0, "Mkt-RF"]) / 100.0,
            float(ff3_dec.loc[0, "Mkt-RF"]),
            abs_tol=1e-12,
        )

        shiller, _ = academic.get_shiller()
        assert len(shiller) >= 1870
        assert shiller["PE10"].iloc[:120].isna().all()
        assert shiller["Dividend"].iloc[-1] != shiller["Dividend"].iloc[-1]  # trailing NaN
        assert shiller["Real Price"].notna().all()

        # Verify Shiller 1981 Eq. 2 detrended variance ratio on live 1980–present annual Jan data
        sh_jan = shiller.loc[
            (shiller["Date"].dt.month == 1) & (shiller["Date"].dt.year >= 1980)
        ].dropna(subset=["Real Price", "Real Dividend"])
        sh_res = stats.shiller_variance_bound(
            sh_jan["Real Price"], sh_jan["Real Dividend"], detrend=True
        )
        # Independent Shiller (1981, AER, Eq. 2) scratch oracle
        p_arr = sh_jan["Real Price"].to_numpy(dtype=float)
        d_arr = sh_jan["Real Dividend"].to_numpy(dtype=float)
        T_sh = len(p_arr)
        t_sh = np.arange(T_sh, dtype=float)
        slope_sh, _ = np.polyfit(t_sh, np.log(p_arr), 1)
        lam_sh = math.exp(float(slope_sh))
        gf_sh = lam_sh ** (t_sh - float(T_sh - 1))
        p_det_sh = p_arr / gf_sh
        d_det_sh = d_arr / (lam_sh * gf_sh)
        r_bar_sh = float(np.mean(d_det_sh) / np.mean(p_det_sh))
        gamma_sh = 1.0 / (1.0 + r_bar_sh)
        p_star_sh = np.empty(T_sh, dtype=float)
        p_star_sh[-1] = float(np.mean(p_det_sh))
        for t in range(T_sh - 2, -1, -1):
            p_star_sh[t] = gamma_sh * (p_star_sh[t + 1] + d_det_sh[t])
        expected_ratio = float(np.std(p_det_sh, ddof=1) / np.std(p_star_sh, ddof=1))
        assert math.isclose(sh_res["variance_ratio"], expected_ratio, abs_tol=1e-12)
        assert math.isclose(sh_res["discount_rate"], r_bar_sh, abs_tol=1e-12)
        assert sh_res["variance_ratio"] > 5.0

        jst, _ = academic.get_jst()
        assert jst.shape == (2718, 59)
        assert jst["iso"].nunique() == 18
        usa_2018 = jst.loc[(jst["iso"] == "USA") & (jst["year"] == 2018)].iloc[0]
        # Confirm decimal debtgdp (~1.05) vs percentage-point stir/ltrate (>1.0)
        assert 0.8 < float(usa_2018["debtgdp"]) < 1.5
        assert 1.0 < float(usa_2018["ltrate"]) < 5.0
