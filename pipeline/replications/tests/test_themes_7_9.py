"""Comprehensive offline & domain-verification test suite for Themes 7–9 (REP-50..REP-70).

Wave-3 & Parallel-Safe:
- Strictly checks ONLY the 21 owned slugs (`REP-50`..`REP-70`) in `data/generated/replications/`.
- Does NOT assume absence of `studies/__init__.py` or sibling `rep-01..49-*.json` files.
- Verifies zero disk mutations to `data/raw/macro/fetch_registry.json` under `ECON_CANON_OFFLINE=1`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import pytest

from replications import config, schemas, stats
from replications.schemas import ReplicationDetail
from replications.studies import theme7_labor, theme8_trade, theme9_energy

EXPECTED_THEME7_IDS = tuple(f"REP-{i}" for i in range(50, 58))
EXPECTED_THEME8_IDS = tuple(f"REP-{i}" for i in range(58, 65))
EXPECTED_THEME9_IDS = tuple(f"REP-{i}" for i in range(65, 71))
EXPECTED_ALL_IDS = EXPECTED_THEME7_IDS + EXPECTED_THEME8_IDS + EXPECTED_THEME9_IDS
EXPECTED_AGGREGATE_IDS = frozenset({"REP-52", "REP-55", "REP-61", "REP-65", "REP-66", "REP-70"})

_AMERICAN_SPELLING_RE = re.compile(
    r"\b("
    r"labor|globalization|urbanization|deindustrialization|decarbonization|"
    r"annualized|normalized|stabilized|deseasonalized|synchronized|dollarization|"
    r"aging|behavior|center|centers|modeling|modeled|signaling|percent"
    r")\b",
    re.IGNORECASE,
)
_ASCII_MINUS_NUM_RE = re.compile(r"(?<![A-Za-z])-\d")
_ASCII_SCI_EXP_RE = re.compile(r"\d[eE]-\d")
_JSON_NEG_ZERO_RE = re.compile(r":\s*-0(?:\.0+)?(?=[,\s\]}])")
_DOUBLE_NEG_RE_1 = re.compile(
    r"\u2212[\d,.]+%?(?:/yr)?(?:-hour|\s+pp|\s+percentage points?)?\s+"
    r"(?:fewer|lower|below|down|deficit|drop|decline|less|shortfall|loss|cuts)\b",
    re.IGNORECASE,
)
_DOUBLE_NEG_RE_2 = re.compile(
    r"\b(?:fewer|lower|below|down by|shifted down by|falling at|fell by|"
    r"dropped by|cuts of|cut by|decline of|declined by)\s+\u2212[\d,.]+",
    re.IGNORECASE,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fail_on_nan_inf(token: str) -> Any:
    raise AssertionError(f"Non-standard JSON numeric constant forbidden: {token!r}")


@pytest.fixture(scope="module")
def all_21_details() -> tuple[dict[str, ReplicationDetail], str, str]:
    """Run all 21 Theme 7–9 replications strictly offline and verify registry immutability."""
    prev_offline = os.environ.get("ECON_CANON_OFFLINE")
    os.environ["ECON_CANON_OFFLINE"] = "1"
    registry_path = config.FETCH_REGISTRY_PATH
    hash_before = _sha256_file(registry_path)
    try:
        t7 = theme7_labor.run_all()
        t8 = theme8_trade.run_all()
        t9 = theme9_energy.run_all()
    finally:
        if prev_offline is None:
            os.environ.pop("ECON_CANON_OFFLINE", None)
        else:
            os.environ["ECON_CANON_OFFLINE"] = prev_offline
    hash_after = _sha256_file(registry_path)
    combined = [*t7, *t8, *t9]
    assert len(t7) == 8
    assert len(t8) == 7
    assert len(t9) == 6
    assert len(combined) == 21
    return {d.id: d for d in combined}, hash_before, hash_after


@pytest.fixture(scope="module")
def fetch_registry_data() -> dict[str, dict[str, Any]]:
    return json.loads(config.FETCH_REGISTRY_PATH.read_text(encoding="utf-8"))


class TestRegistrySchemaAndProvenance:
    """Verify M3.1 registry parity, strict Pydantic/JSON contracts, and offline provenance."""

    def test_offline_cache_registry_bit_unchanged(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        _, hash_before, hash_after = all_21_details
        assert hash_before == hash_after, "Offline execution mutated fetch_registry.json!"

    def test_exact_21_studies_registry_and_theme_parity(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details
        assert tuple(details.keys()) == EXPECTED_ALL_IDS
        for rep_id in EXPECTED_ALL_IDS:
            d = details[rep_id]
            meta = config.STUDY_REGISTRY[rep_id]
            assert d.id == meta.id
            assert d.slug == meta.slug
            assert d.title == meta.title
            assert d.paper_title == meta.paper_title
            assert d.paper_authors == meta.paper_authors
            assert d.paper_year == meta.paper_year
            assert d.paper_doi == meta.paper_doi
            assert d.paper_slug is None
            assert d.theme == meta.theme
            assert d.replication_scope == meta.replication_scope
            assert d.original_window == d.statistics.original.window
            assert d.modern_window == d.statistics.modern.window
            assert d.original_claim == meta.original_claim

    def test_six_aggregate_studies_have_scope_caveat(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details
        for rep_id, d in details.items():
            meta = config.STUDY_REGISTRY[rep_id]
            if rep_id in EXPECTED_AGGREGATE_IDS:
                assert d.replication_scope == "Aggregate Macro Structural Replication"
                assert d.scope_caveat is not None and len(d.scope_caveat.strip()) > 20
                assert d.scope_caveat == meta.scope_caveat
            else:
                assert d.replication_scope == "Direct Macro/Financial Replication"
                assert d.scope_caveat is None

    def test_strict_pydantic_schema_and_strict_json_no_nan(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details

        def _assert_no_neg_zero(obj: Any, path: str) -> None:
            if isinstance(obj, float):
                assert not (obj == 0.0 and math.copysign(1.0, obj) < 0.0), (
                    f"Signed -0.0 forbidden at {path}"
                )
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    _assert_no_neg_zero(v, f"{path}.{k}")
            elif isinstance(obj, list):
                for idx, v in enumerate(obj):
                    _assert_no_neg_zero(v, f"{path}[{idx}]")

        for d in details.values():
            revalidated = ReplicationDetail.model_validate(d.model_dump())
            summary = revalidated.to_summary()
            assert summary.id == d.id
            assert summary.slug == d.slug
            raw_json = schemas.dump_strict_json(revalidated, indent=2)
            assert _JSON_NEG_ZERO_RE.search(raw_json) is None, (
                f"{d.id}: literal -0.0 found in serialized JSON!"
            )
            parsed = json.loads(raw_json, parse_constant=_fail_on_nan_inf)
            _assert_no_neg_zero(parsed, d.id)
            assert parsed["id"] == d.id
            assert parsed["paper_slug"] is None

    def test_extra_small_pvalues_never_truncated_to_zero(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details
        for rep_id, d in details.items():
            for half_name, half in (("original", d.statistics.original), ("modern", d.statistics.modern)):
                for k, v in (half.extra or {}).items():
                    if isinstance(v, (int, float)) and ("pvalue" in k.lower() or k.lower().endswith("_p")):
                        assert v > 0.0, (
                            f"{rep_id}.{half_name}.extra[{k!r}] truncated to exact 0.0!"
                        )
                        assert v <= 1.0

        # Spot-check exact preservation of previously truncated diagnostic p-values
        assert float(details["REP-51"].statistics.modern.extra["welch_slope_pvalue"]) > 1.1e-6
        assert 0.0 < float(details["REP-58"].statistics.modern.extra["imf_2025_pvalue"]) < 1e-7
        assert 0.0 < float(details["REP-59"].statistics.modern.extra["g10_ex_japan_gamma_p"]) < 1e-10
        assert 0.0 < float(details["REP-60"].statistics.modern.extra["slowbalisation_welch_break_p"]) < 1e-4
        assert 0.0 < float(details["REP-61"].statistics.modern.extra["chow_f_pvalue"]) < 1e-50
        assert 0.0 < float(details["REP-66"].statistics.modern.extra["chow_f_pvalue"]) < 1e-8
        assert 0.0 < float(details["REP-70"].statistics.modern.extra["decomp_hightech_export_p"]) < 0.01

    def test_deterministic_verdict_and_statistics_consistency(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details
        for rep_id, d in details.items():
            orig = d.statistics.original
            mod = d.statistics.modern
            brk = d.statistics.structural_break_test

            assert orig.n_obs >= 5, f"{rep_id}: original n_obs < 5"
            assert mod.n_obs >= 5, f"{rep_id}: modern n_obs < 5"
            assert math.isclose(d.original_estimate, orig.estimate, rel_tol=0.0, abs_tol=1e-9)
            assert math.isclose(d.modern_estimate, mod.estimate, rel_tol=0.0, abs_tol=1e-9)
            assert d.p_value_modern == mod.p_value

            expected_abs = d.modern_estimate - d.original_estimate
            assert math.isclose(d.delta_abs, expected_abs, rel_tol=1e-9, abs_tol=1e-6)
            if abs(d.original_estimate) > 1e-12:
                expected_pct = (expected_abs / abs(d.original_estimate)) * 100.0
                assert d.delta_pct is not None
                assert math.isclose(d.delta_pct, expected_pct, rel_tol=1e-7, abs_tol=1e-5)
            else:
                assert d.delta_pct is None

            expected_verdict = stats.classify_verdict(
                d.original_estimate,
                d.modern_estimate,
                d.p_value_modern,
                break_p=brk.p_value,
            )
            assert d.verdict == expected_verdict, (
                f"{rep_id}: verdict {d.verdict!r} != classify_verdict {expected_verdict!r}"
            )

    def test_provenance_matches_fetch_registry(
        self,
        all_21_details: tuple[dict[str, ReplicationDetail], str, str],
        fetch_registry_data: dict[str, dict[str, Any]],
    ) -> None:
        details, _, _ = all_21_details
        by_pair = {
            (entry["provider"], entry["series_id"]): entry
            for entry in fetch_registry_data.values()
        }

        for rep_id, d in details.items():
            assert len(d.data_sources) >= 1
            assert set(d.providers) == {ds.provider for ds in d.data_sources}
            assert set(d.series_ids) == {f"{ds.provider}:{ds.series_id}" for ds in d.data_sources}
            expected_as_of = max(ds.fetched_at[:10] for ds in d.data_sources)
            assert d.data_as_of == expected_as_of == "2026-12-30"

            for ds in d.data_sources:
                key = (ds.provider, ds.series_id)
                assert key in by_pair, f"{rep_id}: source {key} missing from fetch_registry.json"
                reg_entry = by_pair[key]
                assert ds.url == reg_entry["url"]
                assert ds.fetched_at == reg_entry["fetched_at"]
                assert ds.start_date == reg_entry["start_date"]
                assert ds.end_date == reg_entry["end_date"]
                assert ds.observation_count == reg_entry["observation_count"]


class TestChartsSparklinesAndDcoEditorial:
    """Verify Craft Law #7 null gaps, sparkline bounds, British English & Unicode typography."""

    def test_chart_spec_sparkline_and_genuine_null_gaps(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details
        for rep_id, d in details.items():
            assert 12 <= len(d.sparkline) <= 24, f"{rep_id}: sparkline len={len(d.sparkline)}"
            for pt in d.sparkline:
                assert math.isfinite(pt.y)
            focal_series = [s for s in d.chart_spec.series if s.role == "focal"]
            assert len(focal_series) >= 1
            focal_ys = [pt.y for pt in focal_series[0].points if pt.y is not None]
            lo_f, hi_f = min(focal_ys) - 1e-3, max(focal_ys) + 1e-3
            for pt in d.sparkline:
                assert lo_f <= pt.y <= hi_f, (
                    f"{rep_id}: sparkline y={pt.y} outside focal bounds [{lo_f}, {hi_f}]"
                )

            # Single coherent y-axis unit & zero duplicate identical series
            assert " / " not in d.chart_spec.y_unit, (
                f"{rep_id}: mixed units in y_unit={d.chart_spec.y_unit!r}"
            )
            assert " / " not in d.chart_spec.y_label, (
                f"{rep_id}: mixed units in y_label={d.chart_spec.y_label!r}"
            )
            series_sigs: list[tuple[str, tuple[tuple[str, float | None], ...]]] = []
            for s in d.chart_spec.series:
                finite_pts = [pt.y for pt in s.points if pt.y is not None]
                assert len(finite_pts) >= 1
                assert all(math.isfinite(y) for y in finite_pts)
                sig = tuple((pt.x, pt.y) for pt in s.points)
                for prev_id, prev_sig in series_sigs:
                    assert sig != prev_sig, (
                        f"{rep_id}: duplicate identical chart series {s.id!r} == {prev_id!r}"
                    )
                series_sigs.append((s.id, sig))

        def _series_map(rep_id: str, series_id: str) -> dict[str, float | None]:
            for s in details[rep_id].chart_spec.series:
                if s.id == series_id:
                    return {pt.x: pt.y for pt in s.points}
            raise KeyError(f"{rep_id}: series {series_id!r} not found")

        # REP-52 regression guard: balanced cohort must genuinely differ from all-country curve
        rep52_all = _series_map("REP-52", "wb_ushape_beta2")
        rep52_bal = _series_map("REP-52", "wb_balanced_ushape_beta2")
        max_diff_52 = max(
            abs((rep52_all[yr] or 0.0) - (rep52_bal[yr] or 0.0))
            for yr in rep52_all
            if rep52_all[yr] is not None and rep52_bal[yr] is not None
        )
        assert max_diff_52 > 0.1

        # Craft Law #7 explicit genuine null-gap checks (never forward-filled!)
        assert _series_map("REP-51", "unrate")["2025-10"] is None
        assert _series_map("REP-51", "jtsjor_vacancy")["2025-10"] is not None
        assert _series_map("REP-54", "median_earnings_rebased")["2025-10"] is None
        assert _series_map("REP-54", "comprnfb_rebased")["2025-10"] is not None
        assert _series_map("REP-58", "imf_penn_beta")["1995"] is None
        assert _series_map("REP-58", "imf_penn_beta")["2025"] is not None
        assert _series_map("REP-60", "wb_ppp_beta")["1985"] is None
        assert _series_map("REP-60", "wb_ppp_beta")["2025"] is not None
        assert _series_map("REP-62", "wb_ppp_rolling_peak_gdp")["1995"] is None
        assert _series_map("REP-62", "wb_ppp_rolling_peak_gdp")["2024"] is not None
        assert _series_map("REP-63", "bis_pegs_rolling_beta")["2000"] is None
        assert _series_map("REP-63", "bis_pegs_rolling_beta")["2026"] is not None
        assert _series_map("REP-64", "global_ca_dispersion")["2026"] is None
        assert _series_map("REP-64", "us_ca_deficit_mag")["2026"] is None
        assert _series_map("REP-64", "us_fred_ca_deficit_mag")["1990"] is None
        assert _series_map("REP-64", "us_fred_ca_deficit_mag")["2026"] is not None
        assert _series_map("REP-65", "consumption_ekc_b2")["2025"] is None
        assert _series_map("REP-65", "territorial_ekc_b2")["2025"] is not None
        assert _series_map("REP-69", "wb_ppp_urban_slope")["1980"] is None
        assert _series_map("REP-69", "wb_kd_urban_slope")["1980"] is not None
        for yr in ("2024", "2025", "2026"):
            assert _series_map("REP-70", "us_tfp_5yr")[yr] is None
            assert _series_map("REP-70", "us_ophnfb_5yr")[yr] is not None

    def test_dco_editorial_british_english_and_unicode_punctuation(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details
        for rep_id, d in details.items():
            words = d.headline_takeaway.split()
            assert 4 <= len(words) <= 9, f"{rep_id}: headline word count={len(words)}: {d.headline_takeaway!r}"
            assert not d.headline_takeaway.strip().endswith(".")
            assert not d.headline_takeaway.isupper()

            paragraphs = [p.strip() for p in d.evolution_narrative.split("\n\n") if p.strip()]
            assert 2 <= len(paragraphs) <= 3, f"{rep_id}: narrative has {len(paragraphs)} paragraphs"

            for field_name, text in (
                ("headline_takeaway", d.headline_takeaway),
                ("verdict_rationale", d.verdict_rationale),
                ("evolution_narrative", d.evolution_narrative),
                ("chart_spec.y_label", d.chart_spec.y_label),
                ("chart_spec.y_unit", d.chart_spec.y_unit),
            ):
                us_match = _AMERICAN_SPELLING_RE.search(text)
                assert us_match is None, (
                    f"{rep_id}.{field_name} contains American spelling {us_match.group(0)!r}: {text!r}"
                )
                minus_match = _ASCII_MINUS_NUM_RE.search(text)
                assert minus_match is None, (
                    f"{rep_id}.{field_name} contains ASCII hyphen-number {minus_match.group(0)!r}; "
                    f"use Unicode minus (−) or en-dash (–)"
                )
                sci_match = _ASCII_SCI_EXP_RE.search(text)
                assert sci_match is None, (
                    f"{rep_id}.{field_name} contains ASCII scientific notation {sci_match.group(0)!r}"
                )

            # Zero double-negative sign inversions in editorial prose
            for pat in (_DOUBLE_NEG_RE_1, _DOUBLE_NEG_RE_2):
                dm = pat.search(d.evolution_narrative)
                assert dm is None, (
                    f"{rep_id}.evolution_narrative contains double negative {dm.group(0)!r}"
                )


class TestAtomicWritesAndGeneratedArtifacts:
    """Verify race-free atomic write_all() and exact on-disk parity for the 21 owned slugs."""

    def test_atomic_write_all_in_tmp_path(self, tmp_path: Path) -> None:
        paths = (
            theme7_labor.write_all(tmp_path)
            + theme8_trade.write_all(tmp_path)
            + theme9_energy.write_all(tmp_path)
        )
        assert len(paths) == 21
        assert list(tmp_path.glob("*.tmp")) == []
        assert list(tmp_path.glob(".*.tmp")) == []
        for path in paths:
            assert path.exists()
            raw = path.read_text(encoding="utf-8")
            json.loads(raw, parse_constant=_fail_on_nan_inf)
            detail = ReplicationDetail.model_validate_json(raw)
            assert path.name == f"{detail.slug}.json"

    def test_generated_21_owned_json_files_match_live_run(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        details, _, _ = all_21_details
        gen_dir = config.REPO_ROOT / "data" / "generated" / "replications"
        for rep_id in EXPECTED_ALL_IDS:
            expected_detail = details[rep_id]
            target = gen_dir / f"{expected_detail.slug}.json"
            assert target.exists(), f"Missing generated artifact: {target}"
            raw = target.read_text(encoding="utf-8")
            json.loads(raw, parse_constant=_fail_on_nan_inf)
            on_disk = ReplicationDetail.model_validate_json(raw)
            assert on_disk.model_dump() == expected_detail.model_dump(), (
                f"On-disk JSON drift for {rep_id} ({target.name})"
            )


class TestDomainEmpiricalSanityBounds:
    """Verify genuine live econometric outputs across Themes 7, 8, and 9."""

    def test_theme7_empirical_bounds(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        d, _, _ = all_21_details
        # REP-50 Okun's Law: ~-0.40 pre-2012, steepens sharply post-2012 via COVID
        assert -0.50 < d["REP-50"].original_estimate < -0.30
        assert d["REP-50"].modern_estimate < -0.65
        assert d["REP-50"].verdict == "Regime Shifted / Evolved"

        # REP-51 Beveridge Curve: negative slope flattens & shifts outward post-2020
        assert -0.90 < d["REP-51"].original_estimate < -0.50
        assert -0.45 < d["REP-51"].modern_estimate < -0.05
        assert (d["REP-51"].statistics.structural_break_test.p_value or 1.0) < 1e-10
        assert d["REP-51"].verdict == "Regime Shifted / Evolved"

        # REP-52 Goldin U-shape: positive quadratic curvature in 1990 & 2025
        assert 2.0 < d["REP-52"].original_estimate < 4.5
        assert 2.5 < d["REP-52"].modern_estimate < 5.0
        assert d["REP-52"].verdict == "Confirmed"

        # REP-53 Galor-Weil Demographic Transition: strong negative TFR-income slope & >50% < 2.1
        assert -1.40 < d["REP-53"].original_estimate < -0.80
        assert -1.10 < d["REP-53"].modern_estimate < -0.65
        assert float(d["REP-53"].statistics.modern.extra["share_below_2_1_2024_pct"]) > 50.0
        assert d["REP-53"].verdict == "Confirmed"

        # REP-54 Feldstein / Stansbury-Summers: strong positive 3-yr pass-through (~0.69 -> ~0.74)
        assert 0.50 < d["REP-54"].original_estimate < 0.90
        assert 0.50 < d["REP-54"].modern_estimate < 0.95
        assert d["REP-54"].verdict == "Confirmed"

        # REP-55 Bick-Prescott balanced 53-country cohort: steep negative hours-income slope
        assert d["REP-55"].statistics.original.n_obs == 53
        assert d["REP-55"].statistics.modern.n_obs == 53
        assert -300.0 < d["REP-55"].original_estimate < -150.0
        assert -360.0 < d["REP-55"].modern_estimate < -200.0
        assert float(d["REP-55"].statistics.modern.extra["usa_minus_deu_2023"]) > 350.0
        assert d["REP-55"].verdict == "Confirmed"

        # REP-56 Abraham-Kearney Men 16+ trend: persistent negative slope (~-0.23 -> ~-0.31 pp/yr)
        assert -0.35 < d["REP-56"].original_estimate < -0.15
        assert -0.40 < d["REP-56"].modern_estimate < -0.20
        assert float(d["REP-56"].statistics.modern.extra["prime25_54_total_2015_2026_slope"]) > 0.15
        assert d["REP-56"].verdict == "Confirmed"

        # REP-57 Blanchard-Wolfers EU-14 persistence: strict slice-before-lag (n=261 orig, n=350 mod)
        assert d["REP-57"].statistics.original.n_obs == 261
        assert d["REP-57"].statistics.modern.n_obs == 350
        assert int(d["REP-57"].statistics.modern.extra["wb_eu14_fe_nobs_2009_2025"]) == 238
        assert 0.80 < d["REP-57"].original_estimate < 0.96
        assert 0.85 < d["REP-57"].modern_estimate < 0.98
        assert (
            float(d["REP-57"].statistics.modern.extra["usa_ar1_rho_2000_2025"])
            < d["REP-57"].modern_estimate
        )
        assert d["REP-57"].verdict == "Confirmed"

    def test_theme8_empirical_bounds(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        d, _, _ = all_21_details
        # REP-58 Penn Effect: positive elasticity ~0.19-0.20 in both 1990 & 2025
        assert 0.15 < d["REP-58"].original_estimate < 0.30
        assert 0.15 < d["REP-58"].modern_estimate < 0.30
        assert d["REP-58"].verdict == "Confirmed"

        # REP-59 PPP Puzzle: 1973-1995 HL inside Rogoff 3-5 yr band, longer in 1996-2026; gamma documented
        assert 3.5 < d["REP-59"].original_estimate < 5.5
        assert d["REP-59"].modern_estimate > 6.0
        assert "gamma" in str(d["REP-59"].statistics.modern.extra.get("p_value_hypothesis", "")).lower()
        assert d["REP-59"].verdict == "Partially Confirmed / Attenuated"

        # REP-60 Frankel-Romer: strong positive openness premium + non-overlapping slowbalisation break
        assert d["REP-60"].original_estimate > 0.80
        assert d["REP-60"].modern_estimate > 0.60
        assert int(d["REP-60"].statistics.original.extra["wld_trade_nobs_1970_2007"]) == 38
        assert float(d["REP-60"].statistics.original.extra["wld_trade_slope_1970_2007_pp_yr"]) > 0.50
        assert abs(float(d["REP-60"].statistics.modern.extra["wld_trade_slope_2008_2024_pp_yr"])) < 0.15
        assert d["REP-60"].verdict == "Confirmed"

        # REP-61 China Syndrome (Aggregate Macro): strongly negative 1990-2007, reverses positive post-2008
        assert d["REP-61"].original_estimate < -2.0
        assert d["REP-61"].modern_estimate > 0.2
        assert d["REP-61"].chart_spec.callouts[0].x == "2018-01"
        assert "2.62% of GDP" in d["REP-61"].chart_spec.callouts[0].subtitle
        assert "nearly ninefold" not in d["REP-61"].evolution_narrative.lower()
        assert d["REP-61"].verdict == "Refuted / Reversed"

        # REP-62 Rodrik Premature Deindustrialisation: peak share fell significantly; pure % of GDP chart
        assert d["REP-62"].original_estimate > 14.5
        assert d["REP-62"].modern_estimate < d["REP-62"].original_estimate - 2.5
        assert float(d["REP-62"].statistics.modern.extra["rodrik_fe_d_2020s_pp"]) < -3.0
        assert "b2" in str(d["REP-62"].statistics.modern.extra.get("p_value_hypothesis", "")).lower()
        assert d["REP-62"].chart_spec.y_unit == "% of GDP"
        assert d["REP-62"].verdict == "Confirmed"

        # REP-63 Trilemma vs Global Financial Cycle: floater pass-through rose sharply; post-COVID callout >= 2022
        assert 0.15 < d["REP-63"].original_estimate < 0.45
        assert d["REP-63"].modern_estimate > d["REP-63"].original_estimate + 0.15
        assert int(d["REP-63"].chart_spec.callouts[1].x) >= 2022
        assert int(d["REP-63"].statistics.modern.extra["rolling_10y_post_covid_peak_yr"]) >= 2022
        assert (
            float(d["REP-63"].statistics.modern.extra["bis_pegs_2013_2026_beta"])
            > d["REP-63"].modern_estimate
        )
        assert d["REP-63"].verdict == "Regime Shifted / Evolved"

        # REP-64 Global Imbalances & Saving Glut: negative pre-GFC yield slope reverses positive post-2008
        assert d["REP-64"].original_estimate < -0.25
        assert d["REP-64"].modern_estimate > 0.40
        assert d["REP-64"].chart_spec.y_unit == "% of GDP"
        assert d["REP-64"].verdict == "Refuted / Reversed"

    def test_theme9_empirical_bounds(
        self, all_21_details: tuple[dict[str, ReplicationDetail], str, str]
    ) -> None:
        d, _, _ = all_21_details
        # REP-65 EKC: territorial curvature deepened < -0.15; consumption turning point >> territorial
        assert -0.16 < d["REP-65"].original_estimate < -0.05
        assert d["REP-65"].modern_estimate < -0.15
        assert (
            float(d["REP-65"].statistics.modern.extra["consumption_tp_2024_usd"])
            > float(d["REP-65"].statistics.modern.extra["territorial_turning_point_2024_usd"])
        )
        assert d["REP-65"].verdict == "Regime Shifted / Evolved"

        # REP-66 Nordhaus Carbon Intensity: accelerated from ~-1.4%/yr to < -2.0%/yr with break p < 1e-6
        assert -1.70 < d["REP-66"].original_estimate < -1.10
        assert d["REP-66"].modern_estimate < -2.00
        assert (d["REP-66"].statistics.structural_break_test.p_value or 1.0) < 1e-6
        assert d["REP-66"].verdict == "Regime Shifted / Evolved"

        # REP-67 Herrendorf Structural Transformation: Ag emp slope < -14, Services > +11
        assert d["REP-67"].original_estimate < -15.0
        assert d["REP-67"].modern_estimate < -14.0
        assert float(d["REP-67"].statistics.modern.extra["srv_empl_beta_2006_2025"]) > 11.0
        assert d["REP-67"].verdict == "Confirmed"

        # REP-68 Baumol Cost Disease: global healthcare FE trend ~+0.074 pp/yr in both eras
        assert 0.05 < d["REP-68"].original_estimate < 0.10
        assert 0.05 < d["REP-68"].modern_estimate < 0.10
        assert d["REP-68"].verdict == "Confirmed"

        # REP-69 Henderson Urbanisation: strong positive slope ~0.04-0.05, accurate log-point units
        assert 0.035 < d["REP-69"].original_estimate < 0.065
        assert 0.030 < d["REP-69"].modern_estimate < 0.055
        assert "4.91 log points" not in d["REP-69"].evolution_narrative
        assert "0.0491 log points" in d["REP-69"].evolution_narrative
        assert (d["REP-69"].statistics.modern.r_squared or 1.0) < (
            d["REP-69"].statistics.original.r_squared or 0.0
        )
        assert d["REP-69"].verdict == "Confirmed"

        # REP-70 Solow IT Paradox: entity-clustered FE across strictly non-overlapping 2015-2024 collapses to zero
        assert d["REP-70"].statistics.original.n_obs == 2940
        assert d["REP-70"].statistics.modern.n_obs == 1850
        assert "2015–2024" in d["REP-70"].statistics.modern.window
        assert d["REP-70"].original_estimate > 0.05
        assert abs(d["REP-70"].modern_estimate) < 0.20 * abs(d["REP-70"].original_estimate)
        assert (d["REP-70"].p_value_modern or 0.0) > 0.20
        assert float(d["REP-70"].statistics.modern.extra["decomp_hightech_export_beta"]) > 0.02
        assert "0.71%/yr" in d["REP-70"].chart_spec.callouts[1].subtitle
        assert d["REP-70"].verdict == "Refuted / Reversed"
