"""Comprehensive offline test suite for Themes 4–6 (`REP-26`..`REP-49`).

Verifies:
1. 24/24 registry completeness, metadata parity, `paper_slug=None`, and mandatory `scope_caveat`.
2. Strict Pydantic v2 validation, strict JSON round-trip, zero NaN/Infinity tokens,
   and deterministic byte/model parity with on-disk generated JSON files.
3. Zero disk mutations to `fetch_registry.json` under `ECON_CANON_OFFLINE=1`.
4. Data-source URL, fetched_at, observation_count, provider-set, and series_id provenance.
5. Exact summary-to-statistics consistency, delta_abs/delta_pct parity, `n_obs >= 5`,
   and zero manual overrides on `stats.classify_verdict`.
6. Craft Law #7 genuine `None` gap preservation (`REP-26`, `REP-29`, `REP-41`, `REP-42`, `REP-44`).
7. DCO editorial rules: 4–9 word sentence-case British-English `headline_takeaway` without
   trailing full stop, multi-paragraph British-English `evolution_narrative`, and valid sparklines.
8. Econometric and domain sanity checks across all 24 studies in Themes 4, 5, and 6.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from replications import config, schemas, stats
from replications.providers import academic
from replications.schemas import ReplicationDetail
from replications.studies import theme4_inequality, theme5_banking, theme6_asset_pricing

EXPECTED_THEME4_IDS = [f"REP-{i}" for i in range(26, 34)]
EXPECTED_THEME5_IDS = [f"REP-{i}" for i in range(34, 42)]
EXPECTED_THEME6_IDS = [f"REP-{i}" for i in range(42, 50)]
EXPECTED_ALL_IDS = EXPECTED_THEME4_IDS + EXPECTED_THEME5_IDS + EXPECTED_THEME6_IDS

AGGREGATE_SCOPE_IDS = frozenset({"REP-27", "REP-29", "REP-32", "REP-33", "REP-39"})

AMERICANISM_RE = re.compile(
    r"\b(?:"
    r"labor|labors|annualized|normalized|stabilized|stabilize|globalization|"
    r"capitalization|capitalized|securitization|financialized|realized|realize|"
    r"behavior|behaviors|behavioral|analyze|analyzed|program|programs|center|centers|"
    r"liberalization|industrialization|urbanization|deindustrialization|"
    r"toward|catalyzed|equalization|modeled|labeled|aging|artifact|artifacts"
    r")\b",
    re.IGNORECASE,
)

GENERATED_DIR = config.REPO_ROOT / "data" / "generated" / "replications"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strict_json_loads(raw_text: str) -> Any:
    def _reject_const(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")

    return json.loads(raw_text, parse_constant=_reject_const)


@pytest.fixture(scope="module")
def offline_results() -> dict[str, Any]:
    """Run all 24 studies once strictly offline and verify fetch_registry immutability."""
    reg_path = config.FETCH_REGISTRY_PATH
    assert reg_path.exists(), f"Missing frozen M3.1 fetch_registry.json: {reg_path}"

    pre_sha = _file_sha256(reg_path)
    pre_mtime = reg_path.stat().st_mtime_ns

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ECON_CANON_OFFLINE", "1")
        t4 = theme4_inequality.run_all()
        t5 = theme5_banking.run_all()
        t6 = theme6_asset_pricing.run_all()

    post_sha = _file_sha256(reg_path)
    post_mtime = reg_path.stat().st_mtime_ns

    all_details = t4 + t5 + t6
    by_id = {d.id: d for d in all_details}
    registry_data = json.loads(reg_path.read_text(encoding="utf-8"))

    return {
        "t4": t4,
        "t5": t5,
        "t6": t6,
        "all": all_details,
        "by_id": by_id,
        "registry": registry_data,
        "pre_sha": pre_sha,
        "post_sha": post_sha,
        "pre_mtime": pre_mtime,
        "post_mtime": post_mtime,
    }


# ---------------------------------------------------------------------------
# 1. Completeness, Registry Parity & Offline Cache Immutability
# ---------------------------------------------------------------------------


def test_offline_fetch_registry_immutable(offline_results: dict[str, Any]) -> None:
    assert offline_results["pre_sha"] == offline_results["post_sha"]
    assert offline_results["pre_mtime"] == offline_results["post_mtime"]


def test_completeness_and_ordering(offline_results: dict[str, Any]) -> None:
    assert [d.id for d in offline_results["t4"]] == EXPECTED_THEME4_IDS
    assert [d.id for d in offline_results["t5"]] == EXPECTED_THEME5_IDS
    assert [d.id for d in offline_results["t6"]] == EXPECTED_THEME6_IDS
    assert len(offline_results["all"]) == 24
    assert len(offline_results["by_id"]) == 24


@pytest.mark.parametrize("rep_id", EXPECTED_ALL_IDS)
def test_registry_metadata_parity_and_scope_caveat(
    offline_results: dict[str, Any], rep_id: str
) -> None:
    detail: ReplicationDetail = offline_results["by_id"][rep_id]
    meta = config.STUDY_REGISTRY[rep_id]

    assert detail.id == meta.id
    assert detail.slug == meta.slug
    assert detail.title == meta.title
    assert detail.paper_title == meta.paper_title
    assert detail.paper_authors == meta.paper_authors
    assert detail.paper_year == meta.paper_year
    assert detail.paper_doi == meta.paper_doi
    assert detail.paper_slug is None
    assert detail.theme == meta.theme
    assert detail.replication_scope == meta.replication_scope
    assert detail.original_claim == meta.original_claim
    assert detail.scope_caveat == meta.scope_caveat

    if rep_id in AGGREGATE_SCOPE_IDS:
        assert detail.replication_scope == "Aggregate Macro Structural Replication"
        assert detail.scope_caveat is not None and len(detail.scope_caveat.strip()) >= 20
    else:
        assert detail.replication_scope == "Direct Macro/Financial Replication"
        assert detail.scope_caveat is None


# ---------------------------------------------------------------------------
# 2. Strict Schema, Strict JSON Round-Trip & On-Disk Artifact Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rep_id", EXPECTED_ALL_IDS)
def test_strict_json_roundtrip_and_disk_parity(
    offline_results: dict[str, Any], rep_id: str
) -> None:
    detail: ReplicationDetail = offline_results["by_id"][rep_id]
    serialized = schemas.dump_strict_json(detail, indent=2)
    assert "NaN" not in serialized
    assert "Infinity" not in serialized

    reparsed = ReplicationDetail.model_validate(_strict_json_loads(serialized))
    assert reparsed == detail

    summary = detail.to_summary()
    assert summary.id == detail.id
    assert summary.verdict == detail.verdict

    disk_path = GENERATED_DIR / f"{detail.slug}.json"
    assert disk_path.exists(), f"Expected generated JSON missing on disk: {disk_path}"
    raw_disk = disk_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_disk
    assert "Infinity" not in raw_disk

    disk_model = ReplicationDetail.model_validate(_strict_json_loads(raw_disk))
    assert disk_model == detail


def test_write_all_atomic_into_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
    p4 = theme4_inequality.write_all(out_dir=tmp_path)
    p5 = theme5_banking.write_all(out_dir=tmp_path)
    p6 = theme6_asset_pricing.write_all(out_dir=tmp_path)

    all_paths = p4 + p5 + p6
    assert len(all_paths) == 24
    assert all(p.exists() and p.suffix == ".json" for p in all_paths)
    # Zero leftover temp files
    assert not list(tmp_path.glob(".*.tmp"))


# ---------------------------------------------------------------------------
# 3. Provenance, Data Sources & Statistical Consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rep_id", EXPECTED_ALL_IDS)
def test_provenance_and_registry_timestamps(
    offline_results: dict[str, Any], rep_id: str
) -> None:
    detail: ReplicationDetail = offline_results["by_id"][rep_id]
    reg: dict[str, dict[str, Any]] = offline_results["registry"]

    assert len(detail.data_sources) >= 1
    assert set(detail.providers) == {ds.provider for ds in detail.data_sources}
    assert detail.series_ids == [f"{ds.provider}:{ds.series_id}" for ds in detail.data_sources]
    assert len(set(detail.series_ids)) == len(detail.series_ids), "Duplicate data_sources entry"

    # Cross-verify every DataSourceRecord against frozen fetch_registry.json
    reg_by_pair: dict[tuple[str, str], dict[str, Any]] = {
        (v["provider"], v["series_id"]): v for v in reg.values()
    }
    for ds in detail.data_sources:
        assert ds.url.startswith("https://")
        assert ds.observation_count > 0
        key = (ds.provider, ds.series_id)
        assert key in reg_by_pair, f"{rep_id}: untracked source {key} not in fetch_registry.json"
        rec = reg_by_pair[key]
        assert ds.url == rec["url"]
        assert ds.fetched_at == rec["fetched_at"]
        assert ds.observation_count == rec["observation_count"]
        assert ds.start_date == rec["start_date"]
        assert ds.end_date == rec["end_date"]

    expected_as_of = max(ds.fetched_at[:10] for ds in detail.data_sources)
    assert detail.data_as_of == expected_as_of


@pytest.mark.parametrize("rep_id", EXPECTED_ALL_IDS)
def test_statistics_consistency_and_deterministic_verdict(
    offline_results: dict[str, Any], rep_id: str
) -> None:
    detail: ReplicationDetail = offline_results["by_id"][rep_id]
    st = detail.statistics

    # Summary <-> Statistics 100% parity
    assert detail.original_window == st.original.window
    assert detail.modern_window == st.modern.window
    assert detail.original_estimate == st.original.estimate
    assert detail.modern_estimate == st.modern.estimate
    assert detail.p_value_modern == st.modern.p_value

    assert st.original.n_obs >= 5
    assert st.modern.n_obs >= 5
    assert math.isfinite(detail.original_estimate)
    assert math.isfinite(detail.modern_estimate)

    # Delta consistency
    expected_abs = round(detail.modern_estimate - detail.original_estimate, 6)
    assert detail.delta_abs == pytest.approx(expected_abs, abs=1e-5)
    if detail.original_estimate != 0.0:
        expected_pct = round(
            100.0 * (detail.modern_estimate - detail.original_estimate) / abs(detail.original_estimate),
            2,
        )
        assert detail.delta_pct == pytest.approx(expected_pct, abs=1e-2)

    # Zero manual verdict overrides!
    recomputed = stats.classify_verdict(
        detail.original_estimate,
        detail.modern_estimate,
        detail.p_value_modern,
        break_p=st.structural_break_test.p_value,
    )
    assert detail.verdict == recomputed, (
        f"{rep_id}: verdict {detail.verdict!r} != classify_verdict(...) {recomputed!r}"
    )

    # Structural break test sanity
    assert len(st.structural_break_test.test_name.strip()) > 0
    if st.structural_break_test.p_value is not None:
        assert 0.0 <= st.structural_break_test.p_value <= 1.0


# ---------------------------------------------------------------------------
# 4. DCO Editorial, British English, Sparkline & Craft Law #7 Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rep_id", EXPECTED_ALL_IDS)
def test_dco_editorial_and_chart_contracts(
    offline_results: dict[str, Any], rep_id: str
) -> None:
    detail: ReplicationDetail = offline_results["by_id"][rep_id]

    # Headline takeaway: 4–9 words, sentence case, no trailing full stop
    words = detail.headline_takeaway.split()
    assert 4 <= len(words) <= 9, f"{rep_id} headline word count {len(words)}: {detail.headline_takeaway!r}"
    assert not detail.headline_takeaway.strip().endswith(".")
    assert not detail.title.strip().endswith(".")

    # Multi-paragraph British-English narrative (zero Americanisms in authored prose)
    paragraphs = [p.strip() for p in detail.evolution_narrative.split("\n\n") if p.strip()]
    assert len(paragraphs) >= 2, f"{rep_id} narrative must contain >= 2 paragraphs"
    assert len(detail.evolution_narrative) >= 400

    editorial_fields: list[tuple[str, str]] = [
        ("headline_takeaway", detail.headline_takeaway),
        ("verdict_rationale", detail.verdict_rationale),
        ("methodology_summary", detail.methodology_summary),
        ("evolution_narrative", detail.evolution_narrative),
        ("metric_name", detail.metric_name),
        ("chart_spec.x_label", detail.chart_spec.x_label),
        ("chart_spec.y_label", detail.chart_spec.y_label),
    ]
    for ser in detail.chart_spec.series:
        editorial_fields.append((f"chart_spec.series[{ser.id}].label", ser.label))
    for marker in detail.chart_spec.regime_markers:
        editorial_fields.append((f"chart_spec.regime_markers[{marker.x}].label", marker.label))
    for callout in detail.chart_spec.callouts:
        editorial_fields.append((f"chart_spec.callouts[{callout.x}].title", callout.title))
        editorial_fields.append((f"chart_spec.callouts[{callout.x}].subtitle", callout.subtitle))

    for field_name, text in editorial_fields:
        matches = AMERICANISM_RE.findall(text)
        assert not matches, f"{rep_id}.{field_name} contains Americanism(s): {matches}"
        ascii_minus = re.findall(r"(?:^|[\s(=])-\d", text)
        assert not ascii_minus, f"{rep_id}.{field_name} uses ASCII minus instead of U+2212: {ascii_minus}"

    # Sparkline validity: 12..24 strictly finite points
    assert 12 <= len(detail.sparkline) <= 24
    assert all(math.isfinite(pt.y) for pt in detail.sparkline)

    # Chart spec series validity
    assert any(s.role == "focal" for s in detail.chart_spec.series)
    for ser in detail.chart_spec.series:
        non_null = [pt for pt in ser.points if pt.y is not None]
        assert len(non_null) >= 5, f"{rep_id} series {ser.id} has < 5 finite points"
        assert all(math.isfinite(pt.y) for pt in non_null if pt.y is not None)

    # Callout pin-on-curve verification for all line charts (no floating off-curve dots)
    if detail.chart_spec.archetype == "line":
        for callout in detail.chart_spec.callouts:
            matched_ys = [
                pt.y
                for ser in detail.chart_spec.series
                for pt in ser.points
                if pt.x == callout.x and pt.y is not None
            ]
            assert matched_ys, f"{rep_id}: callout x={callout.x!r} missing from all plotted series"
            min_diff = min(abs(callout.y - y_val) for y_val in matched_ys)
            assert min_diff <= 0.15, (
                f"{rep_id}: callout at x={callout.x!r} (y={callout.y}) floats {min_diff:.3f} "
                f"off plotted series values {matched_ys}"
            )


def test_craft_law_7_honest_none_gaps(offline_results: dict[str, Any]) -> None:
    by_id = offline_results["by_id"]

    # REP-26: advanced-economy mean gated on n_ctys >= 5 => 2023 & 2024 MUST be None
    rep26_adv = next(s for s in by_id["REP-26"].chart_spec.series if s.id == "adv_mean")
    rep26_map = {pt.x: pt.y for pt in rep26_adv.points}
    assert rep26_map["2022"] is not None
    assert rep26_map["2023"] is None
    assert rep26_map["2024"] is None

    # REP-29: genuine BLS gap at 2025-Q4 MUST be preserved as None
    rep29_focal = next(s for s in by_id["REP-29"].chart_spec.series if s.id == "ba_hs_ratio")
    rep29_map = {pt.x: pt.y for pt in rep29_focal.points}
    assert "2025-Q4" in rep29_map
    assert rep29_map["2025-Q4"] is None
    assert rep29_map["2026-Q3"] is not None

    # REP-41: 13-year event window t-4..t+8; 2020 US pandemic curve MUST have None at t+7, t+8
    rep41_gfc = next(s for s in by_id["REP-41"].chart_spec.series if s.id == "gfc_2007_2008")
    rep41_cov = next(s for s in by_id["REP-41"].chart_spec.series if s.id == "us_2020_pandemic")
    assert len(rep41_gfc.points) == 13
    assert all(pt.y is not None for pt in rep41_gfc.points)
    cov_map = {pt.x: pt.y for pt in rep41_cov.points}
    assert cov_map["t+6"] is not None
    assert cov_map["t+7"] is None
    assert cov_map["t+8"] is None

    # REP-42: JST 16-country rolling EP ends 2020 => 2021..2025 MUST be None
    rep42_intl = next(s for s in by_id["REP-42"].chart_spec.series if s.id == "jst16_roll20_ep")
    rep42_map = {pt.x: pt.y for pt in rep42_intl.points}
    assert rep42_map["2020"] is not None
    for yr in ("2021", "2022", "2023", "2024", "2025"):
        assert rep42_map[yr] is None

    # REP-44: unrealised 10-year returns for 2017..2026 starts MUST be None
    rep44_real = next(s for s in by_id["REP-44"].chart_spec.series if s.id == "realised_10y_ret")
    rep44_map = {pt.x: pt.y for pt in rep44_real.points}
    assert rep44_map["2016"] is not None
    for yr in range(2017, 2027):
        assert rep44_map[str(yr)] is None


# ---------------------------------------------------------------------------
# 5. Domain & Econometric Sanity Assertions (Themes 4, 5, and 6)
# ---------------------------------------------------------------------------


def test_theme4_econometric_sanity(offline_results: dict[str, Any]) -> None:
    by_id = offline_results["by_id"]

    # REP-26 Kuznets reversal: negative in 1913–1960, positive in 1980–2022
    r26 = by_id["REP-26"]
    assert r26.original_estimate < -5.0
    assert r26.modern_estimate > 3.0
    assert r26.verdict == "Refuted / Reversed"

    # REP-27 Piketty-Saez: positive in both post-1980 windows, slower post-1998, JST r > g
    r27 = by_id["REP-27"]
    assert r27.original_estimate > 0.20
    assert 0.05 < r27.modern_estimate < r27.original_estimate
    assert r27.statistics.modern.extra["jst_r_minus_g_1999_2020_pp"] > 3.0
    assert r27.verdict == "Regime Shifted / Evolved"

    # REP-28 Karabarbounis-Neiman: negative US labour share trend confirmed
    r28 = by_id["REP-28"]
    assert r28.original_estimate < -0.15
    assert r28.modern_estimate < -0.15
    assert r28.verdict == "Confirmed"

    # REP-29 Katz-Murphy: positive 2000–2012 widening, negative 2013–2026 compression
    r29 = by_id["REP-29"]
    assert r29.original_estimate > 0.20
    assert r29.modern_estimate < 0.0
    assert r29.verdict == "Regime Shifted / Evolved"

    # REP-30 Dollar-Kraay: elasticity near 1.0 in both eras
    r30 = by_id["REP-30"]
    assert 0.70 < r30.original_estimate < 1.15
    assert 0.85 < r30.modern_estimate < 1.15
    assert r30.verdict == "Confirmed"

    # REP-31 Alesina-Rodrik: negative cross-country Gini slope confirmed & zero look-ahead overlap
    r31 = by_id["REP-31"]
    assert r31.original_estimate < -0.04
    assert r31.modern_estimate < -0.04
    assert r31.statistics.original.extra["orig_max_end_year"] == 1995.0
    assert r31.statistics.modern.extra["mod_min_start_year"] == 1995.0
    assert r31.statistics.modern.extra["mod_max_end_year"] == 2024.0
    assert (
        r31.statistics.original.extra["orig_max_end_year"]
        <= r31.statistics.modern.extra["mod_min_start_year"]
    )
    assert r31.verdict == "Confirmed"

    # REP-32 Lakner-Milanovic: between-country MLD decline slowed post-2008
    r32 = by_id["REP-32"]
    assert r32.original_estimate < -0.01
    assert r32.original_estimate < r32.modern_estimate < 0.0
    assert r32.statistics.original.extra["n_balanced_countries"] >= 180
    assert r32.verdict == "Regime Shifted / Evolved"

    # REP-33 Saez-Zucman: Top 1% trend reversed from +0.23 to -0.14 pp/yr while level stays ~29%
    r33 = by_id["REP-33"]
    assert r33.original_estimate > 0.15
    assert r33.modern_estimate < -0.05
    assert r33.statistics.modern.extra["end_top1_2026q3_pct"] > 27.0
    assert r33.verdict == "Refuted / Reversed"


def test_theme5_econometric_sanity(offline_results: dict[str, Any]) -> None:
    by_id = offline_results["by_id"]

    # REP-34 Schularick-Taylor: AUROC > 0.60 in both eras, confirmed
    r34 = by_id["REP-34"]
    assert 0.60 < r34.original_estimate < 0.75
    assert 0.68 < r34.modern_estimate < 0.85
    assert r34.statistics.modern.extra["jst_crises_2009_2020"] == 0.0
    assert r34.verdict == "Confirmed"

    # REP-35 Drehmann-Juselius: +10pp gap inverted post-2012 & all 5 G5 FRED series surfaced
    r35 = by_id["REP-35"]
    assert r35.original_estimate < -2.0
    assert r35.modern_estimate > 1.0
    for g5_key in (
        "fred_usa_credit_gdp_pct",
        "fred_gbr_credit_gdp_pct",
        "fred_chn_credit_gdp_pct",
        "fred_deu_credit_gdp_pct",
        "fred_jpn_credit_gdp_pct",
    ):
        val = r35.statistics.modern.extra.get(g5_key)
        assert isinstance(val, (int, float)) and math.isfinite(val) and val > 50.0, (
            f"REP-35 missing or invalid G5 metric {g5_key}: {val!r}"
        )
    for country_name in ("China", "Japan", "US", "UK", "Germany"):
        assert country_name in r35.evolution_narrative
    assert r35.verdict == "Refuted / Reversed"

    # REP-36 Mian-Sufi-Verner: household debt drag ~ -0.31 vanished post-2012
    r36 = by_id["REP-36"]
    assert -0.45 < r36.original_estimate < -0.20
    assert abs(r36.modern_estimate) < 0.15
    assert r36.verdict == "Refuted / Reversed"

    # REP-37 Great Mortgaging: positive decade trend confirmed in 18 JST countries
    r37 = by_id["REP-37"]
    assert r37.original_estimate > 2.5
    assert r37.modern_estimate > 2.5
    assert r37.statistics.modern.extra["us_bank_re_slope_2012_2026_pp_dec"] < -3.0
    assert r37.verdict == "Confirmed"

    # REP-38 Juselius-Drehmann DSR: positive delinquency slope confirmed
    r38 = by_id["REP-38"]
    assert r38.original_estimate > 0.60
    assert r38.modern_estimate > 0.45
    assert r38.verdict == "Confirmed"

    # REP-39 Gilchrist-Zakrajsek: negative pre-2010 widening slope broke post-2010
    r39 = by_id["REP-39"]
    assert r39.original_estimate < -2.0
    assert r39.statistics.structural_break_test.p_value < 0.01
    assert r39.verdict == "Regime Shifted / Evolved"

    # REP-40 Adrian-Boyarchenko-Giannone: finite bootstrap SE on modern q=0.05 & regime shift
    r40 = by_id["REP-40"]
    assert r40.original_estimate < -2.0
    assert r40.statistics.modern.std_error is not None and math.isfinite(
        r40.statistics.modern.std_error
    )
    assert r40.statistics.modern.std_error > 0.0
    assert r40.verdict == "Regime Shifted / Evolved"

    # REP-41 Reinhart-Rogoff: deep housing bust & aggregate total real public debt surge (debtgdp*rgdpmad*pop)
    r41 = by_id["REP-41"]
    assert r41.original_estimate < -15.0
    assert r41.modern_estimate < -12.0
    assert r41.statistics.original.extra["real_debt_3yr_surge_pct"] > 21.5
    assert r41.statistics.modern.extra["real_debt_3yr_surge_pct"] > 35.0
    assert r41.statistics.modern.extra["covid_2020_us_rhp_gain_2019_2022_pct"] > 15.0
    assert r41.verdict == "Confirmed"


def test_theme6_econometric_sanity(offline_results: dict[str, Any]) -> None:
    by_id = offline_results["by_id"]

    # REP-42 Mehra-Prescott: >5% US real equity premium in both eras
    r42 = by_id["REP-42"]
    assert r42.original_estimate > 5.0
    assert r42.modern_estimate > 5.0
    assert r42.verdict == "Confirmed"

    # REP-43 Shiller: variance ratio > 3.5 orig and > 5.0 mod
    r43 = by_id["REP-43"]
    assert r43.statistics.original.extra["variance_ratio"] > 3.5
    assert r43.statistics.modern.extra["variance_ratio"] > 5.0
    assert r43.verdict == "Confirmed"

    # REP-44 Campbell-Shiller: negative CAPE slope in both eras, orig R^2 > 0.35
    r44 = by_id["REP-44"]
    assert r44.original_estimate < -7.0
    assert r44.modern_estimate < -12.0
    assert r44.statistics.original.r_squared > 0.35
    assert r44.verdict == "Regime Shifted / Evolved"

    # REP-45 Fama-French 3F: post-publication attenuation
    r45 = by_id["REP-45"]
    assert r45.original_estimate > 3.0
    assert 0.0 < r45.modern_estimate < r45.original_estimate
    assert r45.verdict == "Partially Confirmed / Attenuated"

    # REP-46 Jegadeesh-Titman Momentum: attenuated + severe drawdown < -50%
    r46 = by_id["REP-46"]
    assert r46.original_estimate > 8.0
    assert 0.0 < r46.modern_estimate < r46.original_estimate
    assert r46.statistics.modern.extra["max_drawdown_pct"] < -50.0
    assert r46.verdict == "Partially Confirmed / Attenuated"

    # REP-47 Fama-French 5F: HML spanning alpha p > 0.50 in both eras & beta_CMA > 0.8
    r47 = by_id["REP-47"]
    assert r47.original_estimate > 0.8
    assert r47.modern_estimate > 0.8
    assert r47.statistics.original.extra["hml_spanning_alpha_p"] > 0.50
    assert r47.statistics.modern.extra["hml_spanning_alpha_p"] > 0.50
    assert r47.verdict == "Confirmed"

    # REP-48 Rate of Return on Everything: 16 countries, real housing return 5%..9%, total-GDP r - g
    r48 = by_id["REP-48"]
    assert 5.0 < r48.original_estimate < 9.0
    assert 5.0 < r48.modern_estimate < 9.0
    assert r48.statistics.original.extra["n_countries"] == 16.0
    assert 2.0 < r48.statistics.original.extra["r_cap_minus_g_pct"] < 3.0
    assert 4.5 < r48.statistics.modern.extra["r_cap_minus_g_pct"] < 5.5
    assert r48.verdict == "Confirmed"

    # REP-49 Feldstein-Horioka: OECD-21 beta fell sharply from >0.55 to <0.35
    r49 = by_id["REP-49"]
    assert r49.original_estimate > 0.55
    assert r49.modern_estimate < 0.35
    assert r49.verdict == "Regime Shifted / Evolved"


def test_rep48_strict_16_country_gdp_growth_chart_no_can_irl_leak(
    offline_results: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify REP-48 chart gdp_growth series averages strictly the 16 asset-return economies (no CAN/IRL)."""
    monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
    r48: ReplicationDetail = offline_results["by_id"]["REP-48"]
    gdp_series = next(s for s in r48.chart_spec.series if s.id == "gdp_growth")
    assert gdp_series.label == "Real GDP growth (g)"

    jst_raw, _ = academic.get_jst()
    jst = jst_raw.sort_values(["iso", "year"]).copy()
    grp = jst.groupby("iso", sort=False)
    yr_gap = grp["year"].diff(1)
    g_pc = grp["rgdpmad"].pct_change(fill_method=None)
    g_pop = grp["pop"].pct_change(fill_method=None)
    jst["g_tot"] = ((1.0 + g_pc) * (1.0 + g_pop) - 1.0) * 100.0
    jst.loc[yr_gap != 1, "g_tot"] = float("nan")

    asset_isos = sorted(jst.dropna(subset=["housing_tr"])["iso"].unique())
    assert len(asset_isos) == 16
    assert "CAN" not in asset_isos and "IRL" not in asset_isos

    ann_16 = jst.loc[jst["iso"].isin(asset_isos)].groupby("year")["g_tot"].mean()
    roll_16 = ann_16.loc[1871:2020].rolling(15, min_periods=15).mean().dropna()

    plotted = {int(pt.x): pt.y for pt in gdp_series.points}
    assert len(plotted) == len(roll_16)
    for yr, expected in roll_16.items():
        assert plotted[int(yr)] is not None
        assert abs(float(plotted[int(yr)]) - float(expected)) <= 0.015, (
            f"REP-48 gdp_growth year {yr}: plotted {plotted[int(yr)]} != 16-cty {expected:.4f}"
        )

