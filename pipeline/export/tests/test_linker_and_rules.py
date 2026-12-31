"""Unit tests for 3-way linker, Pillar 6/Pillar 5 emission, RePEc & date normalization, and AuditStatus."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from linker import (
    build_pillar6_flag,
    build_regime_extrapolation_flag,
    compute_final_audit_status,
    compute_highest_severity,
    normalize_iso_year_string,
    normalize_replication_record,
    sanitize_repec_handle,
    sort_flags,
)
from models import (
    AuditFlag,
    ReplicationDetail,
    ReplicationVerdict,
    StudyCitations,
)


def _make_flag(
    code: str,
    pillar: str = "Statistical & Econometric Risk",
    severity: str = "MEDIUM",
    tier: str = "Evidence-Grounded Methodological Risk",
) -> AuditFlag:
    return AuditFlag(
        code=code,
        pillar=pillar,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        epistemic_tier=tier,  # type: ignore[arg-type]
        title=f"Sample audit flag title for {code}",
        summary=f"Detailed evidence-backed summary for canonical flag code {code}.",
        recommended_change="Report robustness checks across regimes and specification choices.",
        evidence={"metric": 1.25},
        source_urls=["https://example.org/evidence"],
    )


def _make_raw_replication(
    verdict: ReplicationVerdict = "Confirmed",
    start_date: str = "1950-01-01",
    end_date: str = "2026-12-01",
) -> dict[str, Any]:
    return {
        "id": "REP-01",
        "slug": "rep-01-synthetic-macro-test",
        "title": "Synthetic macro replication test",
        "paper_title": "Synthetic Paper on Macroeconomic Growth",
        "paper_authors": "Doe & Roe",
        "paper_year": 1975,
        "paper_doi": "10.1257/test.1975.01",
        "paper_slug": None,
        "theme": "Growth, Convergence & Institutions",
        "replication_scope": "Direct Macro/Financial Replication",
        "providers": ["FRED", "OWID"],
        "series_ids": ["FRED:GDPC1", "OWID:gdp-per-capita"],
        "original_window": "1950–1975",
        "modern_window": "2000–2026",
        "metric_name": "Mean growth rate",
        "metric_unit": "%",
        "original_estimate": 2.4,
        "modern_estimate": 1.9,
        "delta_abs": -0.5,
        "delta_pct": -20.83,
        "p_value_modern": 0.02,
        "verdict": verdict,
        "verdict_rationale": "Modern growth estimates match the sign and significance of the original benchmark.",
        "headline_takeaway": "Long-run growth remains statistically positive",
        "sparkline": [
            {"x": "1950", "y": 2.1},
            {"x": "1975", "y": 2.4},
            {"x": "2000", "y": 2.0},
            {"x": "2026", "y": 1.9},
        ],
        "data_as_of": "2026-12-30",
        "original_claim": "Productivity drives secular per-capita output expansion.",
        "methodology_summary": "Split-sample OLS comparison over official real GDP series.",
        "scope_caveat": None,
        "statistics": {
            "original": {
                "window": "1950–1975",
                "n_obs": 26,
                "estimate": 2.4,
                "std_error": 0.3,
                "p_value": 0.001,
                "r_squared": 0.61,
            },
            "modern": {
                "window": "2000–2026",
                "n_obs": 27,
                "estimate": 1.9,
                "std_error": 0.4,
                "p_value": 0.02,
                "r_squared": 0.48,
            },
            "structural_break_test": {
                "test_name": "Chow / Split-Sample Welch Test",
                "statistic": 2.14,
                "p_value": 0.04,
                "break_year": 2008,
            },
        },
        "chart_spec": {
            "archetype": "line",
            "x_label": "Year",
            "y_label": "Real growth",
            "y_unit": "%",
            "zero_baseline": True,
            "original_window_band": ["1950", "1975"],
            "regime_markers": [{"x": "2008", "label": "GFC"}],
            "callouts": [],
            "series": [
                {
                    "id": "focal",
                    "label": "Real GDP growth",
                    "role": "focal",
                    "points": [{"x": "1950", "y": 2.1}, {"x": "2026", "y": 1.9}],
                }
            ],
        },
        "evolution_narrative": "Long-run productivity trends persisted across multiple policy regimes.",
        "data_sources": [
            {
                "provider": "FRED",
                "series_id": "FRED:GDPC1",
                "label": "Real Gross Domestic Product",
                "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPC1",
                "fetched_at": "2026-12-30T19:30:00Z",
                "start_date": start_date,
                "end_date": end_date,
                "observation_count": 300,
                "transformation": "Annualized log difference",
            },
            {
                "provider": "OWID",
                "series_id": "OWID:gdp-per-capita",
                "label": "Maddison GDP per capita",
                "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPC1",
                "fetched_at": "2026-12-30T19:30:00Z",
                "start_date": "1950",
                "end_date": "2025",
                "observation_count": 76,
                "transformation": "Levels",
            },
        ],
    }


def test_sanitize_repec_handle_general_rule() -> None:
    assert sanitize_repec_handle(None) is None
    assert sanitize_repec_handle("") is None
    assert sanitize_repec_handle("   \t\n ") is None
    assert sanitize_repec_handle("RePEc:aea:aecrev:v:100:y:2010:i:2:p:573-578") == (
        "RePEc:aea:aecrev:v:100:y:2010:i:2:p:573-578"
    )
    assert sanitize_repec_handle("RePEc:eee:tefoso:v:114:y:2017:i:c:p:254-280") is None
    assert sanitize_repec_handle("RePEc:boc:bocode:s457327:C:1") is None
    assert sanitize_repec_handle("https://ideas.repec.org/c/boc/bocode/s123.html") is None


def test_normalize_iso_year_string_pads_short_positive_years() -> None:
    assert normalize_iso_year_string("1") == "0001"
    assert normalize_iso_year_string(" 42 ") == "0042"
    assert normalize_iso_year_string("999") == "0999"
    assert normalize_iso_year_string("1950") == "1950"
    assert normalize_iso_year_string("2026-12-29") == "2026-12-29"
    assert normalize_iso_year_string("2024-Q4") == "2024-Q4"
    assert normalize_iso_year_string("0") == "0"


def test_normalize_replication_record_populates_slug_and_pads_year_one() -> None:
    raw = _make_raw_replication(start_date="1", end_date="2022")
    detail = normalize_replication_record(raw, paper_slug="doe-1975-synthetic-paper")
    assert isinstance(detail, ReplicationDetail)
    assert detail.paper_slug == "doe-1975-synthetic-paper"
    assert detail.data_sources[0].start_date == "0001"
    assert detail.data_sources[0].end_date == "2022"
    # Must not mutate caller input
    assert raw["paper_slug"] is None
    assert raw["data_sources"][0]["start_date"] == "1"


@pytest.mark.parametrize(
    ("verdict", "expected_code", "expected_severity"),
    [
        ("Confirmed", "LIVE_REPLICATED_CONFIRMED", "INFO"),
        ("Partially Confirmed / Attenuated", "LIVE_REPLICATED_PARTIAL", "INFO"),
        ("Regime Shifted / Evolved", "LIVE_REPLICATED_REGIME_SHIFTED", "MEDIUM"),
        ("Refuted / Reversed", "LIVE_REPLICATED_REFUTED", "HIGH"),
        ("Data Revised / Method Contested", "LIVE_REPLICATED_DATA_REVISED", "HIGH"),
    ],
)
def test_build_pillar6_flag_all_five_verdicts(
    verdict: ReplicationVerdict,
    expected_code: str,
    expected_severity: str,
) -> None:
    detail = normalize_replication_record(_make_raw_replication(verdict=verdict), "doe-1975-paper")
    flag = build_pillar6_flag(detail, "10.1257/test.1975.01")
    assert flag.code == expected_code
    assert flag.severity == expected_severity
    assert flag.pillar == "Live Replication Outcome"
    assert flag.epistemic_tier == "Live Empirical Replication Divergence"
    assert flag.evidence["replication_id"] == "REP-01"
    assert flag.evidence["verdict"] == verdict
    # Duplicate source URLs in data_sources must be deduplicated cleanly
    assert len(flag.source_urls) == 1


def test_build_regime_extrapolation_flag_evidence_and_schema() -> None:
    detail = normalize_replication_record(
        _make_raw_replication(verdict="Regime Shifted / Evolved"), "doe-1975-paper"
    )
    flag = build_regime_extrapolation_flag(detail, "10.1257/test.1975.01")
    assert flag.code == "REGIME_EXTRAPOLATION_FALLACY"
    assert flag.pillar == "Causal Inference & Logical Fallacy Risk"
    assert flag.severity == "MEDIUM"
    assert flag.epistemic_tier == "Live Empirical Replication Divergence"
    assert flag.evidence["replication_id"] == "REP-01"
    assert flag.evidence["break_year"] == 2008


def test_audit_status_strict_precedence() -> None:
    f_coding = _make_flag(
        "DOCUMENTED_DATA_CODING_ERROR",
        pillar="Published Critiques & Replications",
        severity="CRITICAL",
        tier="Published Peer-Reviewed Critique / Coding Error",
    )
    f_contested = _make_flag(
        "CONTESTED_REPLICATION_RECORD",
        pillar="Published Critiques & Replications",
        severity="HIGH",
        tier="Published Peer-Reviewed Critique / Coding Error",
    )
    f_low_ref = _make_flag(
        "LOW_REFERENCE_RESOLUTION",
        pillar="Reference Integrity",
        severity="LOW",
        tier="Automated Bibliographic / Reference Check",
    )
    f_mult = _make_flag("MULTIPLE_TESTING_DECAY_RISK", severity="MEDIUM")
    f_debate = _make_flag(
        "PUBLISHED_COMMENT_REPLY_DEBATE",
        pillar="Published Critiques & Replications",
        severity="MEDIUM",
    )
    f_info = _make_flag("PRE_MANDATORY_DATA_POLICY_ERA", severity="INFO")

    # Rule 1 beats Rule 2
    assert (
        compute_final_audit_status([f_coding, f_contested], "Data Revised / Method Contested")
        == "Retracted / Major Data Error"
    )
    # Rule 2 beats Rule 3
    assert (
        compute_final_audit_status([f_contested], "Regime Shifted / Evolved")
        == "Changes Needed / Contested"
    )
    # Refuted verdict triggers Rule 2 even with no prior flags
    assert compute_final_audit_status([], "Refuted / Reversed") == "Changes Needed / Contested"
    # Regime Shifted triggers Rule 3
    assert (
        compute_final_audit_status([], "Regime Shifted / Evolved")
        == "Regime Shifted / Method Flags"
    )
    # 2 non-INFO method/debate flags trigger Rule 3
    assert (
        compute_final_audit_status([f_mult, f_debate], None) == "Regime Shifted / Method Flags"
    )
    # LOW_REFERENCE_RESOLUTION + 1 method flag stays Verified / Low Risk (Rule 3 strict check)
    assert compute_final_audit_status([f_low_ref, f_mult], None) == "Verified / Low Risk"
    # INFO flags + Confirmed stays Verified / Low Risk
    assert compute_final_audit_status([f_info], "Confirmed") == "Verified / Low Risk"


def test_sort_flags_and_highest_severity() -> None:
    f_low = _make_flag("LOW_REFERENCE_RESOLUTION", pillar="Reference Integrity", severity="LOW")
    f_high = _make_flag(
        "LIVE_REPLICATED_REFUTED", pillar="Live Replication Outcome", severity="HIGH"
    )
    f_med_causal = _make_flag(
        "REGIME_EXTRAPOLATION_FALLACY",
        pillar="Causal Inference & Logical Fallacy Risk",
        severity="MEDIUM",
    )
    f_med_stat = _make_flag(
        "MULTIPLE_TESTING_DECAY_RISK",
        pillar="Statistical & Econometric Risk",
        severity="MEDIUM",
    )
    ordered = sort_flags([f_low, f_med_causal, f_high, f_med_stat])
    assert [f.code for f in ordered] == [
        "LIVE_REPLICATED_REFUTED",
        "MULTIPLE_TESTING_DECAY_RISK",
        "REGIME_EXTRAPOLATION_FALLACY",
        "LOW_REFERENCE_RESOLUTION",
    ]
    assert compute_highest_severity(ordered) == "HIGH"
    assert compute_highest_severity([]) is None

    with pytest.raises(ValueError, match="Duplicate flag code"):
        sort_flags([f_low, f_low])


def test_study_citations_forbids_citation_velocity() -> None:
    valid = StudyCitations(
        openalex=100,
        crossref=90,
        repec=80,
        fwci=2.5,
        percentile=0.95,
        counts_by_year=[],
    )
    assert len(valid.model_dump()) == 6
    with pytest.raises(ValidationError):
        StudyCitations.model_validate({**valid.model_dump(), "citation_velocity": 10.0})
