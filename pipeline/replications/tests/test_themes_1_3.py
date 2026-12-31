"""Offline verification test suite for M3.2 Themes 1–3 (`REP-01`..`REP-25`).

Covers all 10 verification pillars from `iter1_explorer_theme3_handoff.md § A.4`:
1. Socket-blocked offline execution & unchanged `fetch_registry.json` SHA-256.
2. Exact 25-study completeness & `config.STUDY_REGISTRY` metadata parity.
3. Strict Pydantic v2 schema validation & strict JSON round-trip (zero NaN/Inf).
4. Statistical, numerical, delta, and deterministic `classify_verdict` parity.
5. DCO editorial craft (4–9 word sentence-case takeaways, British English) & chart contracts.
6. Live provenance parity against `data/raw/macro/fetch_registry.json`.
7. Zero fabricated forward-fill on known gaps (BLS 2025-10, PWT 2024–2026, JST 2021–2026, FYFS 2026) & projection clipping.
8. Byte-for-byte deterministic recomputation.
9. Domain-specific econometric & data-hygiene invariants across all 25 studies.
10. Atomic `write_all()` persistence & on-disk production JSON parity across all 25 slugs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest

from replications import config, schemas, stats
from replications.providers.cache import RegistryStore
from replications.schemas import ReplicationDetail, ReplicationSummary
from replications.studies import theme1_growth, theme2_monetary, theme3_fiscal

EXPECTED_IDS: tuple[str, ...] = tuple(f"REP-{i:02d}" for i in range(1, 26))
GENERATED_DIR: Path = config.REPO_ROOT / "data" / "generated" / "replications"

# US-spelling patterns prohibited in our generated British-English editorial copy
_US_SPELLING_RE = re.compile(
    r"\b(?:labor|labors|labored|laboring|normalized|normalizing|normalization|normalizes|"
    r"stabilized|stabilizing|stabilization|stabilizes|globalization|annualized|annualizing|"
    r"realized|realizing|democratization|democratizing|industrialization|deindustrialization|"
    r"behavior|behaviors|behavioral|analyze|analyzed|analyzing|analyzes|favor|favored|"
    r"favorable|favors|skeptical|skepticism|centered|centering|modeling|modeled|rigor|"
    r"rigorous|artifact|artifacts|program|programs|color|colors|colored|defense|offense|"
    r"catalog|criticize|criticized|summarize|summarized|emphasize|emphasized|minimize|"
    r"minimized|maximize|maximized|utilize|utilized|categorize|categorized|characterize|"
    r"characterized|monetize|monetized|monetization|privatize|privatized|privatization|"
    r"liberalize|liberalized|liberalization|capitalize|capitalized|capitalization|"
    r"standardize|standardized|subsidize|subsidized|prioritize|prioritized)\b",
    re.IGNORECASE,
)

# Verbatim upstream OWID slug allowed inside parentheses in data_sources.label
_UPSTREAM_SLUG_RE = re.compile(r"\([a-z0-9-]*labor[a-z0-9-]*\)")

# ASCII minus before a digit (outside ISO dates, IDs like NOPI-4Q, or scientific e-06)
_ASCII_MINUS_RE = re.compile(r"(?<![A-Za-z0-9/])-\d")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _forbid_json_constants(token: str) -> Any:
    raise AssertionError(f"Non-standard JSON constant forbidden: {token!r}")


def _registry_key_for_source(provider: str, series_id: str) -> str:
    if provider == "World Bank":
        return f"World Bank:{series_id}:all:1960:2026"
    return f"{provider}:{series_id}"


def _extract_year_from_x(x_val: str) -> int | None:
    m = re.match(r"^(\d{4})(?:$|[-])", x_val.strip())
    return int(m.group(1)) if m else None


@pytest.fixture(scope="module")
def offline_run_bundle() -> dict[str, Any]:
    """Execute all 25 studies once under hard offline socket/HTTP blocks."""
    mp = pytest.MonkeyPatch()
    mp.setenv("ECON_CANON_OFFLINE", "1")

    def _blocked_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network access is strictly forbidden during offline M3.2 tests")

    mp.setattr(socket, "create_connection", _blocked_network)
    mp.setattr(socket.socket, "connect", _blocked_network)
    mp.setattr(httpx.Client, "get", _blocked_network)
    mp.setattr(httpx.Client, "request", _blocked_network)
    mp.setattr(urllib.request, "urlopen", _blocked_network)

    reg_path = config.FETCH_REGISTRY_PATH
    sha_before = _sha256_file(reg_path)
    try:
        t1 = theme1_growth.run_all()
        t2 = theme2_monetary.run_all()
        t3 = theme3_fiscal.run_all()
    finally:
        mp.undo()

    sha_after = _sha256_file(reg_path)
    all_details = [*t1, *t2, *t3]
    by_id = {d.id: d for d in all_details}
    return {
        "theme1": t1,
        "theme2": t2,
        "theme3": t3,
        "all": all_details,
        "by_id": by_id,
        "sha_before": sha_before,
        "sha_after": sha_after,
    }


# ---------------------------------------------------------------------------
# 1. Offline Execution & Unchanged Registry Cache
# ---------------------------------------------------------------------------


def test_offline_zero_network_and_registry_unchanged(
    offline_run_bundle: dict[str, Any],
) -> None:
    assert offline_run_bundle["sha_before"] == offline_run_bundle["sha_after"]
    assert len(offline_run_bundle["all"]) == 25


# ---------------------------------------------------------------------------
# 2. Completeness & Registry Metadata Parity
# ---------------------------------------------------------------------------


def test_all_25_ids_slugs_metadata_and_themes(
    offline_run_bundle: dict[str, Any],
) -> None:
    t1 = offline_run_bundle["theme1"]
    t2 = offline_run_bundle["theme2"]
    t3 = offline_run_bundle["theme3"]

    assert [d.id for d in t1] == [f"REP-{i:02d}" for i in range(1, 10)]
    assert [d.id for d in t2] == [f"REP-{i:02d}" for i in range(10, 19)]
    assert [d.id for d in t3] == [f"REP-{i:02d}" for i in range(19, 26)]

    by_id: dict[str, ReplicationDetail] = offline_run_bundle["by_id"]
    assert tuple(by_id.keys()) == EXPECTED_IDS

    for rep_id in EXPECTED_IDS:
        detail = by_id[rep_id]
        meta = config.STUDY_REGISTRY[rep_id]
        assert detail.id == meta.id
        assert detail.slug == meta.slug
        assert detail.title == meta.title
        assert detail.paper_title == meta.paper_title
        assert detail.paper_authors == meta.paper_authors
        assert detail.paper_year == meta.paper_year
        assert detail.paper_doi == meta.paper_doi
        assert detail.theme == meta.theme
        assert detail.replication_scope == meta.replication_scope
        assert detail.replication_scope == "Direct Macro/Financial Replication"
        assert detail.scope_caveat is None
        assert detail.paper_slug is None
        assert detail.original_claim == meta.original_claim
        assert detail.original_window == detail.statistics.original.window
        assert detail.modern_window == detail.statistics.modern.window


# ---------------------------------------------------------------------------
# 3. Strict Pydantic Schema & Strict JSON Round-Trip
# ---------------------------------------------------------------------------


def test_schema_and_strict_json_roundtrip(
    offline_run_bundle: dict[str, Any],
) -> None:
    for detail in offline_run_bundle["all"]:
        validated = ReplicationDetail.model_validate(detail)
        summary = validated.to_summary()
        assert isinstance(summary, ReplicationSummary)
        assert summary.id == validated.id
        assert summary.slug == validated.slug

        raw_json = schemas.dump_strict_json(validated, indent=2)
        assert "NaN" not in raw_json
        assert "Infinity" not in raw_json
        parsed = json.loads(raw_json, parse_constant=_forbid_json_constants)
        rehydrated = ReplicationDetail.model_validate(parsed)
        assert rehydrated == validated


# ---------------------------------------------------------------------------
# 4. Statistical Sanity, Deltas & Deterministic Verdict Verification
# ---------------------------------------------------------------------------


def test_statistics_nobs_finite_and_delta_consistency(
    offline_run_bundle: dict[str, Any],
) -> None:
    for detail in offline_run_bundle["all"]:
        orig = detail.statistics.original
        mod = detail.statistics.modern
        brk = detail.statistics.structural_break_test

        assert orig.n_obs >= 5, f"{detail.id}: original n_obs < 5"
        assert mod.n_obs >= 5, f"{detail.id}: modern n_obs < 5"
        assert detail.original_estimate == orig.estimate
        assert detail.modern_estimate == mod.estimate
        assert detail.p_value_modern == mod.p_value
        assert math.isfinite(detail.original_estimate)
        assert math.isfinite(detail.modern_estimate)
        assert math.isfinite(detail.delta_abs)
        assert math.isclose(
            detail.delta_abs,
            detail.modern_estimate - detail.original_estimate,
            abs_tol=1e-6,
        )
        if abs(detail.original_estimate) > 1e-9:
            assert detail.delta_pct is not None
            expected_pct = (detail.delta_abs / abs(detail.original_estimate)) * 100.0
            assert math.isclose(detail.delta_pct, expected_pct, abs_tol=1e-4)

        for pval in (orig.p_value, mod.p_value, brk.p_value):
            if pval is not None:
                assert 0.0 <= pval <= 1.0
        assert brk.test_name.strip() != ""

        # Re-check deterministic verdict rubric
        data_revised = False
        partial_subset = False
        if detail.id == "REP-19":
            rr_pub = float(orig.extra["rr2010_published_mean"])
            data_revised = bool(orig.estimate > 0.0 and abs(orig.estimate - rr_pub) > 1.0)
        elif detail.id == "REP-21":
            partial_subset = bool(float(mod.extra["wald_p_beta_eq_minus1"]) < 0.05)
        elif detail.id == "REP-22":
            partial_subset = bool(
                float(mod.extra["global_trimmed_p"]) >= 0.05
                and float(mod.extra["global_raw_p"]) >= 0.05
            )

        expected_verdict = stats.classify_verdict(
            orig.estimate,
            mod.estimate,
            mod.p_value,
            brk.p_value,
            data_revised_flag=data_revised,
            partial_subset_flag=partial_subset,
        )
        assert detail.verdict == expected_verdict, (
            f"{detail.id}: verdict {detail.verdict!r} != deterministic {expected_verdict!r}"
        )


# ---------------------------------------------------------------------------
# 5. DCO Editorial Craft & Chart Contracts
# ---------------------------------------------------------------------------


def test_dco_editorial_and_chart_contracts(
    offline_run_bundle: dict[str, Any],
) -> None:
    for detail in offline_run_bundle["all"]:
        assert not detail.title.rstrip().endswith(".")
        assert not detail.headline_takeaway.rstrip().endswith(".")
        words = detail.headline_takeaway.split()
        assert 4 <= len(words) <= 9, (
            f"{detail.id}: headline_takeaway has {len(words)} words ({detail.headline_takeaway!r})"
        )
        assert len(detail.verdict_rationale.strip()) >= 40

        paragraphs = [p.strip() for p in detail.evolution_narrative.split("\n\n") if p.strip()]
        assert 2 <= len(paragraphs) <= 3, (
            f"{detail.id}: evolution_narrative must have 2..3 paragraphs (got {len(paragraphs)})"
        )
        assert len(detail.evolution_narrative) >= 400

        # Zero raw Markdown backticks in plain-text editorial copy & chart annotations
        plain_text_fields: list[tuple[str, str]] = [
            ("title", detail.title),
            ("original_claim", detail.original_claim),
            ("headline_takeaway", detail.headline_takeaway),
            ("verdict_rationale", detail.verdict_rationale),
            ("methodology_summary", detail.methodology_summary),
            ("evolution_narrative", detail.evolution_narrative),
        ]
        for idx, c in enumerate(detail.chart_spec.callouts):
            plain_text_fields.append((f"callout[{idx}].title", c.title))
            plain_text_fields.append((f"callout[{idx}].subtitle", c.subtitle))
        for idx, m in enumerate(detail.chart_spec.regime_markers):
            plain_text_fields.append((f"regime_marker[{idx}].label", m.label))

        for field_name, text in plain_text_fields:
            assert "`" not in text, f"{detail.id}.{field_name} contains raw Markdown backtick(s)"

        # Consistent true Unicode minus (U+2212) on negative values across editorial copy & callouts
        unicode_minus_fields = [
            ("headline_takeaway", detail.headline_takeaway),
            ("verdict_rationale", detail.verdict_rationale),
            ("methodology_summary", detail.methodology_summary),
            ("evolution_narrative", detail.evolution_narrative),
            *[
                (f"callout[{idx}].title", c.title)
                for idx, c in enumerate(detail.chart_spec.callouts)
            ],
            *[
                (f"callout[{idx}].subtitle", c.subtitle)
                for idx, c in enumerate(detail.chart_spec.callouts)
            ],
            *[
                (f"regime_marker[{idx}].label", m.label)
                for idx, m in enumerate(detail.chart_spec.regime_markers)
            ],
        ]
        for field_name, text in unicode_minus_fields:
            bad_minus = _ASCII_MINUS_RE.findall(text)
            assert not bad_minus, (
                f"{detail.id}.{field_name} contains ASCII minus before digit(s): {bad_minus}"
            )

        # British English check across editorial copy, chart_spec labels/callouts/markers, & data_sources
        british_fields: list[tuple[str, str]] = [
            ("title", detail.title),
            ("metric_name", detail.metric_name),
            ("headline_takeaway", detail.headline_takeaway),
            ("verdict_rationale", detail.verdict_rationale),
            ("methodology_summary", detail.methodology_summary),
            ("evolution_narrative", detail.evolution_narrative),
            ("chart_spec.x_label", detail.chart_spec.x_label),
            ("chart_spec.y_label", detail.chart_spec.y_label),
            ("chart_spec.y_unit", detail.chart_spec.y_unit),
        ]
        for idx, c in enumerate(detail.chart_spec.callouts):
            british_fields.append((f"callout[{idx}].title", c.title))
            british_fields.append((f"callout[{idx}].subtitle", c.subtitle))
        for idx, m in enumerate(detail.chart_spec.regime_markers):
            british_fields.append((f"regime_marker[{idx}].label", m.label))
        for idx, s in enumerate(detail.chart_spec.series):
            british_fields.append((f"series[{idx}].label", s.label))
        for idx, ds in enumerate(detail.data_sources):
            british_fields.append((f"data_sources[{idx}].label", _UPSTREAM_SLUG_RE.sub("", ds.label)))
            british_fields.append((f"data_sources[{idx}].transformation", ds.transformation))

        for field_name, text in british_fields:
            hits = _US_SPELLING_RE.findall(text)
            assert not hits, f"{detail.id}.{field_name} contains US spelling(s): {hits}"

        # Sparkline bounds & finiteness
        assert 12 <= len(detail.sparkline) <= 24
        for sp in detail.sparkline:
            assert sp.x.strip() != ""
            assert math.isfinite(sp.y)

        # ChartSpec contracts, zero duplicate x, & exact callout coordinate alignment
        cs = detail.chart_spec
        assert cs.archetype in {"line", "slopegraph", "lollipop", "scatter", "small_multiples"}
        focal_series = [s for s in cs.series if s.role == "focal"]
        assert len(focal_series) >= 1
        assert sum(1 for pt in focal_series[0].points if pt.y is not None) >= 5
        assert len(cs.regime_markers) >= 1
        assert len(cs.callouts) >= 1

        all_finite_ys: list[float] = []
        for ser in cs.series:
            xs = [pt.x for pt in ser.points]
            assert len(xs) == len(set(xs)), f"{detail.id}.{ser.id}: duplicate x values in series"
            all_finite_ys.extend(pt.y for pt in ser.points if pt.y is not None)

        ymin, ymax = min(all_finite_ys), max(all_finite_ys)
        all_x = {pt.x for s in cs.series for pt in s.points}
        for marker in cs.regime_markers:
            assert marker.x in all_x, f"{detail.id}: regime_marker.x={marker.x!r} not in series x"
        for idx, callout in enumerate(cs.callouts):
            assert callout.x in all_x, f"{detail.id}: callout[{idx}].x={callout.x!r} not in series x"
            assert math.isfinite(callout.y)
            assert ymin <= callout.y <= ymax, (
                f"{detail.id}: callout[{idx}].y={callout.y} outside plotted range [{ymin}, {ymax}]"
            )
            matching_ys = [
                pt.y
                for s in cs.series
                for pt in s.points
                if pt.x == callout.x and pt.y is not None
            ]
            assert matching_ys, f"{detail.id}: no finite plotted point at callout[{idx}].x={callout.x!r}"
            min_err = min(abs(callout.y - y_val) for y_val in matching_ys)
            assert min_err <= 1e-6, (
                f"{detail.id}: callout[{idx}] (x={callout.x!r}, y={callout.y}) deviates from "
                f"plotted series points {matching_ys} by {min_err:.6g}"
            )
        if cs.original_window_band is not None:
            b0, b1 = cs.original_window_band
            assert b0 in all_x and b1 in all_x, (
                f"{detail.id}: original_window_band {cs.original_window_band!r} not in series x"
            )


# ---------------------------------------------------------------------------
# 6. Provenance Parity Against `fetch_registry.json`
# ---------------------------------------------------------------------------


def test_data_sources_match_fetch_registry(
    offline_run_bundle: dict[str, Any],
) -> None:
    registry = RegistryStore().load_all()
    seen_providers: set[str] = set()

    for detail in offline_run_bundle["all"]:
        assert len(detail.data_sources) >= 1
        expected_providers = list(dict.fromkeys(ds.provider for ds in detail.data_sources))
        expected_series_ids = list(
            dict.fromkeys(f"{ds.provider}:{ds.series_id}" for ds in detail.data_sources)
        )
        assert detail.providers == expected_providers
        assert detail.series_ids == expected_series_ids
        assert detail.data_as_of == max(ds.fetched_at[:10] for ds in detail.data_sources)

        for ds in detail.data_sources:
            seen_providers.add(ds.provider)
            key = _registry_key_for_source(ds.provider, ds.series_id)
            assert key in registry, f"{detail.id}: missing registry key {key!r}"
            reg = registry[key]
            assert ds.url == reg["url"]
            assert ds.fetched_at == reg["fetched_at"]
            assert ds.observation_count == reg["observation_count"]
            assert ds.start_date == reg["start_date"]
            assert ds.end_date == reg["end_date"]

    # Themes 1–3 must genuinely span all 5 required public macro providers + JST Macrohistory
    assert {"FRED", "World Bank", "IMF", "BIS", "OWID", "JST Macrohistory"}.issubset(
        seen_providers
    )


# ---------------------------------------------------------------------------
# 7. Zero Fabricated Forward-Fill & Projection Clipping
# ---------------------------------------------------------------------------


def test_no_fabricated_forward_fill_on_known_gaps(
    offline_run_bundle: dict[str, Any],
) -> None:
    by_id: dict[str, ReplicationDetail] = offline_run_bundle["by_id"]

    # 1. Global projection-clipping check: no chart point year > 2026
    for detail in offline_run_bundle["all"]:
        for ser in detail.chart_spec.series:
            for pt in ser.points:
                yr = _extract_year_from_x(pt.x)
                if yr is not None:
                    assert yr <= 2026, (
                        f"{detail.id} series {ser.id}: leaked future projection x={pt.x!r}"
                    )

    # 2. PWT TFP ends in 2023 -> must be strictly None for 2024..2026 in REP-01 and REP-09
    for rep_id in ("REP-01", "REP-09"):
        pwt_series = [
            s for s in by_id[rep_id].chart_spec.series if "pwt_tfp" in s.id
        ]
        assert len(pwt_series) >= 1
        for ser in pwt_series:
            by_x = {pt.x: pt.y for pt in ser.points}
            for yr in ("2024", "2025", "2026"):
                assert by_x[yr] is None, f"{rep_id}.{ser.id} must be None in {yr}"

    # 3. BLS October 2025 missing obs -> REP-11 monthly CPI YoY must be None at 2025-10 & 2026-10
    rep11_cpi = next(
        s for s in by_id["REP-11"].chart_spec.series if s.id == "us_cpi_yoy_monthly"
    )
    rep11_by_x = {pt.x: pt.y for pt in rep11_cpi.points}
    assert rep11_by_x["2025-10"] is None
    assert rep11_by_x["2026-10"] is None
    assert rep11_by_x["2025-09"] is not None
    assert rep11_by_x["2025-11"] is not None

    # 4. JST ends in 2020 -> REP-20 JST median r-g must be None for 2021..2026
    rep20_jst = next(
        s for s in by_id["REP-20"].chart_spec.series if s.id == "jst_18ae_median_rg"
    )
    rep20_by_x = {pt.x: pt.y for pt in rep20_jst.points}
    for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
        assert rep20_by_x[yr] is None

    # 5. FYFSGDA188S ends in 2025 -> REP-21 & REP-25 annual FYFS series must be None in 2026
    rep21_fyfs = next(
        s for s in by_id["REP-21"].chart_spec.series if s.id == "us_federal_balance_fyfs"
    )
    assert {pt.x: pt.y for pt in rep21_fyfs.points}["2026"] is None
    rep25_fyfs = next(
        s for s in by_id["REP-25"].chart_spec.series if s.id == "us_federal_balance_gdp"
    )
    assert {pt.x: pt.y for pt in rep25_fyfs.points}["2026"] is None


# ---------------------------------------------------------------------------
# 8. Deterministic Recomputation
# ---------------------------------------------------------------------------


def test_deterministic_recomputation(
    offline_run_bundle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
    by_id: dict[str, ReplicationDetail] = offline_run_bundle["by_id"]

    checks = [
        ("REP-01", theme1_growth.run_rep_01),
        ("REP-08", theme1_growth.run_rep_08),
        ("REP-15", theme2_monetary.run_rep_15),
        ("REP-19", theme3_fiscal.run_rep_19),
        ("REP-24", theme3_fiscal.run_rep_24),
    ]
    for rep_id, fn in checks:
        second = fn()
        assert schemas.dump_strict_json(by_id[rep_id]) == schemas.dump_strict_json(second)


# ---------------------------------------------------------------------------
# 9. Domain-Specific Econometric & Data-Hygiene Invariants (REP-01..REP-25)
# ---------------------------------------------------------------------------


def test_domain_specific_theme1_invariants(offline_run_bundle: dict[str, Any]) -> None:
    by_id: dict[str, ReplicationDetail] = offline_run_bundle["by_id"]

    # REP-01 Solow TFP share
    r01 = by_id["REP-01"]
    assert 75.0 < r01.original_estimate < 85.0
    assert 40.0 < r01.modern_estimate < 55.0
    assert r01.verdict == "Regime Shifted / Evolved"

    # REP-02 Barro convergence
    r02 = by_id["REP-02"]
    assert r02.original_estimate < -1.0
    assert r02.modern_estimate < -0.7
    assert float(r02.statistics.modern.extra["unconditional_beta"]) < -0.2
    assert float(r02.statistics.modern.extra["unconditional_p"]) < 0.01
    assert r02.verdict == "Confirmed"

    # REP-03 MRW augmented Solow
    r03 = by_id["REP-03"]
    assert 0.75 < r03.original_estimate < 0.85
    assert 0.65 < r03.modern_estimate < 0.75
    assert "more than doubles" not in r03.evolution_narrative.lower()
    assert r03.verdict == "Confirmed"

    # REP-04 Jones/Romer R&D scale effects & Venezuela outlier hygiene
    r04 = by_id["REP-04"]
    assert float(r04.statistics.modern.extra["wb_rd_outliers_dropped"]) >= 10
    assert float(r04.statistics.modern.extra["wb_rd_cleaned_max_pct"]) <= 15.0
    assert r04.original_estimate < -0.05
    assert r04.modern_estimate < -0.03
    assert r04.verdict == "Confirmed"

    # REP-05 ANRR democracy & growth
    r05 = by_id["REP-05"]
    assert r05.original_estimate > 5.0
    assert r05.modern_estimate > 10.0
    assert r05.verdict == "Partially Confirmed / Attenuated"

    # REP-06 Sachs-Warner resource curse
    r06 = by_id["REP-06"]
    assert r06.original_estimate < -0.08
    assert abs(r06.modern_estimate) < 0.03
    assert (r06.p_value_modern or 0.0) > 0.20
    assert r06.verdict == "Refuted / Reversed"

    # REP-07 Preston curve
    r07 = by_id["REP-07"]
    assert r07.original_estimate > 8.0
    assert 4.5 < r07.modern_estimate < 6.0
    assert float(r07.statistics.modern.extra["upward_shift_at_10k_yrs"]) > 5.0
    assert r07.verdict == "Regime Shifted / Evolved"

    # REP-08 King-Levine / Arcand-Berkes-Panizza finance-growth & Somalia/Syria outlier hygiene
    r08 = by_id["REP-08"]
    assert float(r08.statistics.modern.extra["wb_credit_outliers_dropped"]) >= 50
    assert float(r08.statistics.modern.extra["wb_credit_cleaned_max_pct"]) <= 250.0
    assert 110.0 < float(r08.statistics.modern.extra["turning_point_10yr_pct"]) < 150.0
    assert float(r08.statistics.modern.extra["marginal_effect_at_150pct"]) < 0.0
    assert r08.verdict == "Regime Shifted / Evolved"

    # REP-09 Fernald/Gordon productivity slowdown
    r09 = by_id["REP-09"]
    assert r09.original_estimate < -0.7
    assert r09.modern_estimate < -0.6
    assert r09.verdict == "Confirmed"


def test_domain_specific_theme2_invariants(offline_run_bundle: dict[str, Any]) -> None:
    by_id: dict[str, ReplicationDetail] = offline_run_bundle["by_id"]

    # REP-10 Phillips curve flattening & post-2020 re-steepening
    r10 = by_id["REP-10"]
    assert r10.original_estimate < -0.15
    assert abs(r10.modern_estimate) < 0.06
    assert float(r10.statistics.modern.extra["post_covid_2020_2026_beta"]) < float(
        r10.statistics.modern.extra["great_mod_1984_2019_beta"]
    )
    assert r10.verdict == "Regime Shifted / Evolved"

    # REP-11 Friedman expectations-augmented Phillips curve
    r11 = by_id["REP-11"]
    assert r11.original_estimate > 1.2
    assert r11.modern_estimate > 1.0
    assert r11.verdict == "Confirmed"

    # REP-12 Taylor rule collapse post-2008
    r12 = by_id["REP-12"]
    assert r12.original_estimate > 1.5
    assert r12.modern_estimate < 0.4
    assert (r12.p_value_modern or 0.0) > 0.20
    xm_latest = float(r12.statistics.modern.extra["bis_latest_xm_pct"])
    assert f"{xm_latest:.2f}% (Euro Area)" in r12.evolution_narrative
    assert r12.verdict == "Refuted / Reversed"

    # REP-13 Lucas quantity theory (US velocity break vs global neutrality)
    r13 = by_id["REP-13"]
    assert r13.original_estimate > 1.0
    assert r13.modern_estimate < 0.0
    assert float(r13.statistics.modern.extra["wb_crosscountry_1991_2025_beta"]) > 0.85
    assert r13.verdict == "Regime Shifted / Evolved"

    # REP-14 Fisher effect
    r14 = by_id["REP-14"]
    assert r14.original_estimate > 0.6
    assert 0.1 < r14.modern_estimate < 0.5
    assert r14.verdict == "Regime Shifted / Evolved"

    # REP-15 Estrella-Mishkin yield curve AUROC & 2022–2024 false-positive inversion
    r15 = by_id["REP-15"]
    orig_auroc = float(r15.statistics.original.extra["auroc"])
    mod_auroc = float(r15.statistics.modern.extra["auroc"])
    assert orig_auroc > 0.85
    assert 0.65 < mod_auroc < orig_auroc
    assert float(r15.statistics.modern.extra["inversion_2022_2024_months"]) >= 24
    assert float(r15.statistics.modern.extra["inversion_2022_2024_recession_months"]) == 0.0
    assert r15.verdict == "Regime Shifted / Evolved"

    # REP-16 Stock-Watson Great Moderation & ex-COVID decomposition
    r16 = by_id["REP-16"]
    assert 1.8 < r16.original_estimate < 2.5
    assert r16.modern_estimate > 5.0
    assert float(r16.statistics.modern.extra["ex_covid_2008_2026_sd"]) < 3.0
    assert r16.verdict == "Regime Shifted / Evolved"

    # REP-17 Hamilton oil shocks vs US shale era (post-1973 12-yr rolling chart without 1969 spike)
    r17 = by_id["REP-17"]
    assert r17.original_estimate < -0.08
    assert r17.modern_estimate > 0.0
    r17_focal = next(s for s in r17.chart_spec.series if s.role == "focal")
    r17_ys = [pt.y for pt in r17_focal.points if pt.y is not None]
    assert (_extract_year_from_x(r17_focal.points[0].x) or 0) >= 1974
    assert min(r17_ys) > -0.30
    assert r17_ys[-1] > 0.0
    assert r17.verdict == "Regime Shifted / Evolved"

    # REP-18 Baker-Bloom-Davis policy uncertainty LP
    r18 = by_id["REP-18"]
    assert r18.original_estimate < -7.0
    assert -7.0 < r18.modern_estimate < -3.0
    assert (r18.p_value_modern or 1.0) < 0.05
    assert r18.verdict == "Partially Confirmed / Attenuated"


def test_domain_specific_theme3_invariants(offline_run_bundle: dict[str, Any]) -> None:
    by_id: dict[str, ReplicationDetail] = offline_run_bundle["by_id"]

    # REP-19 Reinhart-Rogoff empirical data_revised_flag
    r19 = by_id["REP-19"]
    assert r19.verdict == "Data Revised / Method Contested"
    assert r19.original_estimate > 1.5
    assert r19.modern_estimate > 0.5
    assert r19.statistics.original.extra["rr2010_published_mean"] == -0.1
    assert float(r19.statistics.original.extra["revision_gap_pp"]) > 2.0

    # REP-20 Blanchard r - g & surging interest outlays
    r20 = by_id["REP-20"]
    assert r20.original_estimate < 0.0
    assert r20.modern_estimate < -1.5
    assert float(r20.statistics.modern.extra["fyoig_2025_pct_gdp"]) > 3.5
    assert r20.verdict == "Regime Shifted / Evolved"

    # REP-21 Barro Ricardian equivalence partial offset & Wald rejection of beta = -1
    r21 = by_id["REP-21"]
    assert -0.7 < r21.original_estimate < -0.4
    assert -0.85 < r21.modern_estimate < -0.55
    assert float(r21.statistics.modern.extra["wald_p_beta_eq_minus1"]) < 0.05
    assert r21.verdict == "Partially Confirmed / Attenuated"

    # REP-22 Alesina-Ardagna OECD vs Global subset contrast + ex-Ireland IP-relocation check
    r22 = by_id["REP-22"]
    assert r22.modern_estimate > 5.0
    assert float(r22.statistics.modern.extra["ex_ireland_diff_pp"]) > 5.0
    assert float(r22.statistics.modern.extra["ex_ireland_p"]) < 0.05
    assert "Ireland" in r22.evolution_narrative
    assert float(r22.statistics.modern.extra["global_trimmed_p"]) > 0.05
    assert r22.verdict == "Partially Confirmed / Attenuated"

    # REP-23 Wagner / Rodrik openness & government size
    r23 = by_id["REP-23"]
    assert r23.original_estimate > 0.15
    assert r23.modern_estimate > 0.10
    assert (r23.p_value_modern or 1.0) < 0.05
    assert "strengthens the modern elasticity" not in r23.evolution_narrative.lower()
    assert r23.verdict == "Confirmed"

    # REP-24 Bohn fiscal sustainability sign reversal
    r24 = by_id["REP-24"]
    assert r24.original_estimate > 0.03
    assert r24.modern_estimate < -0.03
    assert (r24.statistics.structural_break_test.p_value or 1.0) < 0.01
    assert r24.verdict == "Refuted / Reversed"

    # REP-25 Feldstein / Kim-Roubini twin deficits & IEABC * 4 unit-scaling guard
    r25 = by_id["REP-25"]
    ca_mean_20_25 = float(r25.statistics.modern.extra["us_ca_ieabc_mean_2020_2025_pct"])
    ca_2024 = float(r25.statistics.modern.extra["us_ca_ieabc_2024_pct"])
    imf_2024 = float(r25.statistics.modern.extra["us_imf_ca_2024_pct"])
    assert -6.0 <= ca_mean_20_25 <= 0.0
    assert abs(ca_2024 - imf_2024) <= 0.10
    assert float(r25.statistics.modern.extra["global_imf_fe_trimmed_beta"]) > 0.40
    assert r25.verdict == "Partially Confirmed / Attenuated"


# ---------------------------------------------------------------------------
# 10. Atomic Persistence & Production On-Disk JSON Parity (All 25 Files)
# ---------------------------------------------------------------------------


def test_write_all_atomic_into_tmp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
    p1 = theme1_growth.write_all(tmp_path)
    p2 = theme2_monetary.write_all(tmp_path)
    p3 = theme3_fiscal.write_all(tmp_path)
    all_paths = [*p1, *p2, *p3]
    assert (len(p1), len(p2), len(p3)) == (9, 9, 7)
    assert len(all_paths) == 25
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []
    for path in all_paths:
        assert path.is_file()
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw, parse_constant=_forbid_json_constants)
        ReplicationDetail.model_validate(parsed)


def test_generated_json_files_all_25_valid_and_clean(
    offline_run_bundle: dict[str, Any],
) -> None:
    assert GENERATED_DIR.is_dir(), f"Missing generated replications dir: {GENERATED_DIR}"
    # Zero stray temporary files for any M3.2 slug
    for rep_id in EXPECTED_IDS:
        slug = config.STUDY_REGISTRY[rep_id].slug
        assert list(GENERATED_DIR.glob(f".{slug}.*.tmp")) == []
        assert list(GENERATED_DIR.glob(f"{slug}*.tmp")) == []

    by_id: dict[str, ReplicationDetail] = offline_run_bundle["by_id"]
    for rep_id in EXPECTED_IDS:
        meta = config.STUDY_REGISTRY[rep_id]
        path = GENERATED_DIR / f"{meta.slug}.json"
        assert path.is_file(), f"Missing generated JSON artifact: {path}"
        raw = path.read_text(encoding="utf-8")
        assert "NaN" not in raw and "Infinity" not in raw
        parsed = json.loads(raw, parse_constant=_forbid_json_constants)
        disk_detail = ReplicationDetail.model_validate(parsed)
        assert disk_detail == by_id[rep_id], f"On-disk JSON drifted from live output for {rep_id}"
