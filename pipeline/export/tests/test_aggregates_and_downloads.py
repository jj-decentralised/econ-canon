"""Unit tests for algorithmic aggregates, data freshness, blast-radius flows, and CSV/JSON hygiene."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from aggregates import (
    build_blast_radius_flows,
    compute_data_freshness,
    derive_generated_at,
    select_spotlight_audit_slugs,
    select_spotlight_replication_slugs,
)
from downloads import (
    AUDIT_FLAGS_CSV_COLUMNS,
    CORPUS_CSV_COLUMNS,
    REPLICATIONS_CSV_COLUMNS,
    build_audit_flag_flat_rows,
    canonical_json_bytes,
    render_audit_flags_csv_bytes,
    render_corpus_csv_bytes,
    render_replications_csv_bytes,
)
from linker import normalize_replication_record, project_replication_summary
from models import (
    AuditFlag,
    AuditFlagFlatRow,
    AuditStatus,
    FlagSeverity,
    ReplicationVerdict,
    StudyAuthor,
    StudyBreakdown,
    StudyCitations,
    StudyDossier,
    StudyIndexItem,
    find_nonfinite_or_bad_strings,
)
from validate_schemas import load_strict_json


def _make_study_index(
    rank: int,
    slug: str,
    field: str,
    citations: int,
    status: AuditStatus = "Verified / Low Risk",
    severity: FlagSeverity | None = None,
    flag_codes: list[str] | None = None,
    rep_slug: str | None = None,
    rep_verdict: ReplicationVerdict | None = None,
) -> StudyIndexItem:
    codes = flag_codes or []
    return StudyIndexItem(
        rank=rank,
        shard=(rank - 1) // 100,
        slug=slug,
        doi=f"10.1257/test.{rank}",
        title=f'Test Paper #{rank}, "Quoted", with comma',
        authors_short="Author et al.",
        year=2005,
        decade="2000s",
        journal="Test Economics Journal",
        field=field,
        citations_openalex=citations,
        citation_velocity=round(citations / 21.0, 2),
        study_type="Empirical Cross-Country Macro",
        core_claim_short="A concise verifiable claim describing macro dynamics.",
        audit_status=status,
        flag_count=len(codes),
        highest_severity=severity,
        flag_codes=codes,
        has_retraction="DIRECT_RETRACTION" in codes,
        cites_retracted_count=0,
        critique_count=0,
        replication_slug=rep_slug,
        replication_verdict=rep_verdict,
    )


def _make_dossier_with_flags(
    rank: int,
    slug: str,
    field: str,
    citations: int,
    flags: list[AuditFlag],
    status: AuditStatus,
) -> StudyDossier:
    codes = [f.code for f in flags]
    highest: FlagSeverity | None = flags[0].severity if flags else None
    return StudyDossier(
        rank=rank,
        shard=(rank - 1) // 100,
        slug=slug,
        doi=f"10.1257/test.{rank}",
        title=f"Synthetic Study {rank}",
        authors_short="Author et al.",
        year=2005,
        decade="2000s",
        journal="Test Journal",
        field=field,
        citations_openalex=citations,
        citation_velocity=10.0,
        study_type="Empirical Cross-Country Macro",
        core_claim_short="A concise verifiable claim describing macro dynamics.",
        audit_status=status,
        flag_count=len(flags),
        highest_severity=highest,
        flag_codes=codes,
        has_retraction=False,
        cites_retracted_count=0,
        critique_count=0,
        replication_slug=None,
        replication_verdict=None,
        paper_id=f"W{1000000 + rank}",
        nber_wp_id=None,
        repec_handle=None,
        issn="0002-8282",
        repec_journal_if=12.5,
        primary_topic="Macroeconomics",
        authors=[StudyAuthor(name="Jane Doe")],
        citations=StudyCitations(openalex=citations, counts_by_year=[]),
        open_access={"is_oa": True, "status": "green", "url": "https://example.org/oa"},  # type: ignore[arg-type]
        abstract="Sample empirical abstract.",
        breakdown=StudyBreakdown(
            study_type="Empirical Cross-Country Macro",
            identification_strategy="Descriptive / Historical Panel",
            data_era="1970-2004",
            core_claim="Empirical macro study examining debt and inflation trends.",
            key_variables=["GDP", "Inflation"],
        ),
        reference_audit={  # type: ignore[arg-type]
            "crossref_reference_count": 20,
            "openalex_reference_count": 20,
            "refs_with_doi": 18,
            "resolved_ratio": 0.9,
            "malformed_dois": [],
            "retracted_references": [],
            "age_adjusted_exempt": False,
        },
        published_critiques=[],
        flags=flags,
        bibtex="@article{doe2005, year={2005}}",
        audited_at="2026-12-31T00:00:00Z",
    )


def _make_raw_rep(
    idx: int,
    verdict: ReplicationVerdict,
    theme: str,
    end_date: str = "2026-12-29",
    provider: str = "FRED",
) -> dict[str, Any]:
    rid = f"REP-{idx:02d}"
    return {
        "id": rid,
        "slug": f"rep-{idx:02d}-synthetic-study",
        "title": f"Synthetic replication {idx}",
        "paper_title": f"Paper {idx}",
        "paper_authors": "Doe",
        "paper_year": 2000,
        "paper_doi": f"10.1257/test.{idx}",
        "paper_slug": None,
        "theme": theme,
        "replication_scope": "Direct Macro/Financial Replication",
        "providers": [provider],
        "series_ids": [f"{provider}:SERIES{idx}"],
        "original_window": "1960–1999",
        "modern_window": "2000–2026",
        "metric_name": "Slope",
        "metric_unit": "pp",
        "original_estimate": 1.0,
        "modern_estimate": 0.8,
        "delta_abs": -0.2,
        "delta_pct": -20.0,
        "p_value_modern": 0.04,
        "verdict": verdict,
        "verdict_rationale": "Consistent direction with slightly lower modern magnitude.",
        "headline_takeaway": "Headline takeaway without trailing full stop",
        "sparkline": [
            {"x": "1970", "y": 1.0},
            {"x": "1990", "y": 0.9},
            {"x": "2010", "y": 0.85},
            {"x": "2026", "y": 0.8},
        ],
        "data_as_of": "2026-12-30",
        "original_claim": "Original benchmark claim.",
        "methodology_summary": "OLS comparison.",
        "scope_caveat": None,
        "statistics": {
            "original": {"window": "1960–1999", "n_obs": 40, "estimate": 1.0},
            "modern": {"window": "2000–2026", "n_obs": 27, "estimate": 0.8},
            "structural_break_test": {"test_name": "Chow Test", "statistic": 1.2, "p_value": 0.2},
        },
        "chart_spec": {
            "archetype": "line",
            "x_label": "Year",
            "y_label": "Slope",
            "y_unit": "pp",
            "zero_baseline": True,
            "original_window_band": None,
            "regime_markers": [],
            "callouts": [],
            "series": [
                {
                    "id": "s1",
                    "label": "Main",
                    "role": "focal",
                    "points": [{"x": "1970", "y": 1.0}, {"x": "2026", "y": 0.8}],
                }
            ],
        },
        "evolution_narrative": "Narrative paragraph describing economic evolution.",
        "data_sources": [
            {
                "provider": provider,
                "series_id": f"{provider}:SERIES{idx}",
                "label": "Test Series",
                "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPC1",
                "fetched_at": "2026-12-30T19:00:00Z",
                "start_date": "1960-01-01",
                "end_date": end_date,
                "observation_count": 100,
                "transformation": "Levels",
            }
        ],
    }


def test_derive_generated_at_deterministic_and_override() -> None:
    ts = derive_generated_at(
        {"run_completed_at": "2026-12-30T20:22:00Z"},
        {"run_completed_at": "2026-12-31T00:11:57Z"},
        {"run_completed_at": "2026-12-30T22:24:08Z"},
        {"generated_at": "2026-12-30T19:49:15Z"},
    )
    assert ts == "2026-12-31T00:11:57Z"

    override = derive_generated_at({}, {}, {}, {}, override="2026-12-31T12:00:00Z")
    assert override == "2026-12-31T12:00:00Z"

    with pytest.raises(ValueError, match="Invalid --generated-at"):
        derive_generated_at({}, {}, {}, {}, override="not-a-timestamp")


def test_compute_data_freshness_excludes_future_forecasts() -> None:
    d1 = normalize_replication_record(_make_raw_rep(1, "Confirmed", "T1", end_date="2026-12-29", provider="FRED"), "s-1")
    d2 = normalize_replication_record(_make_raw_rep(2, "Confirmed", "T2", end_date="2036-10-01", provider="FRED"), "s-2")
    d3 = normalize_replication_record(_make_raw_rep(3, "Confirmed", "T3", end_date="2031", provider="IMF"), "s-3")
    d4 = normalize_replication_record(_make_raw_rep(4, "Confirmed", "T4", end_date="2024", provider="IMF"), "s-4")

    fresh = compute_data_freshness(
        corpus_manifest={"run_completed_at": "2026-12-30T20:22:00Z"},
        audit_manifest={
            "run_completed_at": "2026-12-31T00:11:57Z",
            "retraction_watch": {"fetched_at": "2026-12-30T21:15:29Z", "total_rows": 75037},
        },
        replications_manifest={"data_as_of": "2026-12-30"},
        replication_details=[d1, d2, d3, d4],
    )
    assert fresh.latest_observation_date == "2026-12-29"
    assert fresh.providers == {"FRED": "2026-12-29", "IMF": "2024"}
    assert fresh.retraction_watch_rows == 75037

    # Python bool is a subclass of int and must NEVER be coerced to 1/0
    for bad_bool in (True, False):
        fresh_bool = compute_data_freshness(
            corpus_manifest={"run_completed_at": "2026-12-30T20:22:00Z"},
            audit_manifest={
                "run_completed_at": "2026-12-31T00:11:57Z",
                "retraction_watch": {"fetched_at": "2026-12-30T21:15:29Z", "total_rows": bad_bool},
            },
            replications_manifest={"data_as_of": "2026-12-30"},
            replication_details=[d1],
        )
        assert fresh_bool.retraction_watch_rows is None


def test_spotlight_selection_diversity_and_critical_first() -> None:
    studies = [
        _make_study_index(1, "paper-2010-crit-high", "Fiscal", 4500, "Retracted / Major Data Error", "CRITICAL", ["DOCUMENTED_DATA_CODING_ERROR"]),
        _make_study_index(2, "paper-2004-crit-low", "Labor", 2700, "Retracted / Major Data Error", "CRITICAL", ["DOCUMENTED_DATA_CODING_ERROR"]),
        _make_study_index(3, "paper-1993-high-a", "Finance", 30000, "Changes Needed / Contested", "HIGH", ["CONTESTED_REPLICATION_RECORD"]),
        _make_study_index(4, "paper-1995-high-a2", "Finance", 25000, "Changes Needed / Contested", "HIGH", ["CONTESTED_REPLICATION_RECORD"]),
        _make_study_index(5, "paper-1957-high-b", "Growth", 17000, "Changes Needed / Contested", "HIGH", ["CONTESTED_REPLICATION_RECORD"]),
        _make_study_index(6, "paper-1993-high-c", "Monetary", 11000, "Changes Needed / Contested", "HIGH", ["LIVE_REPLICATED_REFUTED"]),
        _make_study_index(7, "paper-2006-high-d", "Trade", 9000, "Changes Needed / Contested", "HIGH", ["CONTESTED_REPLICATION_RECORD"]),
    ]
    selected = select_spotlight_audit_slugs(studies, limit=6)
    assert selected[0] == "paper-2010-crit-high"
    assert selected[1] == "paper-2004-crit-low"
    # Second Finance paper skipped in favor of distinct fields
    assert "paper-1995-high-a2" not in selected
    assert len(selected) == 6

    verdicts: list[tuple[int, ReplicationVerdict, str]] = [
        (1, "Data Revised / Method Contested", "Fiscal"),
        (2, "Refuted / Reversed", "Monetary"),
        (3, "Regime Shifted / Evolved", "Growth"),
        (4, "Confirmed", "Finance"),
        (5, "Partially Confirmed / Attenuated", "Trade"),
        (6, "Confirmed", "Inequality"),
    ]
    reps = [
        project_replication_summary(
            normalize_replication_record(_make_raw_rep(i, v, theme), studies[i - 1].slug)
        )
        for i, v, theme in verdicts
    ]
    studies_map = {s.slug: s for s in studies}
    spot_reps = select_spotlight_replication_slugs(reps, studies_map, limit=6)
    assert len(spot_reps) == 6
    assert len(set(spot_reps)) == 6


def test_blast_radius_flows_excludes_info_and_preserves_critical_high() -> None:
    crit_flag = AuditFlag(
        code="DOCUMENTED_DATA_CODING_ERROR",
        pillar="Published Critiques & Replications",
        severity="CRITICAL",
        epistemic_tier="Published Peer-Reviewed Critique / Coding Error",
        title="Documented spreadsheet coding error",
        summary="Independent replication identified a spreadsheet exclusion error.",
        recommended_change="Adopt the corrected historical weighting series.",
        evidence={"critique_doi": "10.1093/cje/bet075"},
        source_urls=["https://doi.org/10.1093/cje/bet075"],
    )
    info_flag = AuditFlag(
        code="PRE_MANDATORY_DATA_POLICY_ERA",
        pillar="Statistical & Econometric Risk",
        severity="INFO",
        epistemic_tier="Evidence-Grounded Methodological Risk",
        title="Published before mandatory data archiving",
        summary="Published prior to mandatory journal replication archive policies.",
        recommended_change="Verify original tables against archival datasets.",
        evidence={"year": 1980},
        source_urls=["https://doi.org/10.1257/test.1"],
    )
    d1 = _make_dossier_with_flags(1, "study-2010-one", "Fiscal Policy & Public Finance", 5000, [crit_flag, info_flag], "Retracted / Major Data Error")
    flows = build_blast_radius_flows([d1])
    assert len(flows) == 1
    assert flows[0].severity == "CRITICAL"
    assert len(flows[0].source) <= 26
    assert len(flows[0].intermediary) <= 22
    assert flows[0].value == 1
    assert flows[0].sample_slugs == ["study-2010-one"]


def test_csv_and_json_download_hygiene_and_strict_json_loader(tmp_path: Path) -> None:
    study = _make_study_index(1, "study-2005-quoted", "Fiscal", 1234, "Verified / Low Risk", None, [])
    csv_bytes = render_corpus_csv_bytes([study])
    reader = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert tuple(reader[0].keys()) == CORPUS_CSV_COLUMNS
    assert len(CORPUS_CSV_COLUMNS) == 23
    assert reader[0]["title"] == 'Test Paper #1, "Quoted", with comma'
    assert reader[0]["has_retraction"] == "false"
    assert reader[0]["highest_severity"] == ""

    flag = AuditFlag(
        code="CONTESTED_REPLICATION_RECORD",
        pillar="Published Critiques & Replications",
        severity="HIGH",
        epistemic_tier="Published Peer-Reviewed Critique / Coding Error",
        title="Contested empirical replication",
        summary="Subsequent peer-reviewed re-examination contests headline findings.",
        recommended_change="Review modern replication caveats alongside original claims.",
        evidence={"n": 10, "ratio": 0.42},
        source_urls=["https://example.org/a", "https://example.org/b"],
    )
    dossier = _make_dossier_with_flags(1, "study-2005-quoted", "Fiscal", 1234, [flag], "Changes Needed / Contested")
    flat_rows = build_audit_flag_flat_rows([dossier])
    flags_csv = render_audit_flags_csv_bytes(flat_rows)
    flag_reader = list(csv.DictReader(io.StringIO(flags_csv.decode("utf-8"))))
    assert tuple(flag_reader[0].keys()) == AUDIT_FLAGS_CSV_COLUMNS
    assert json.loads(flag_reader[0]["evidence_json"]) == {"n": 10, "ratio": 0.42}

    rep_summary = project_replication_summary(
        normalize_replication_record(_make_raw_rep(1, "Confirmed", "Growth"), "study-2005-quoted")
    )
    reps_csv = render_replications_csv_bytes([rep_summary])
    rep_reader = list(csv.DictReader(io.StringIO(reps_csv.decode("utf-8"))))
    assert tuple(rep_reader[0].keys()) == REPLICATIONS_CSV_COLUMNS
    assert len(REPLICATIONS_CSV_COLUMNS) == 25

    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": float("nan")})

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        load_strict_json(bad_json)

    assert find_nonfinite_or_bad_strings({"a": ["ok", "NaN"]}) != []


def test_audit_flag_flat_row_validators_reject_nan_and_malformed_fields() -> None:
    base_row: dict[str, Any] = {
        "paper_rank": 1,
        "paper_slug": "doe-2005-sample-paper",
        "paper_doi": "10.1257/test.1",
        "paper_title": "Sample Empirical Study",
        "authors_short": "Doe et al.",
        "year": 2005,
        "field": "Fiscal",
        "audit_status": "Changes Needed / Contested",
        "code": "CONTESTED_REPLICATION_RECORD",
        "pillar": "Published Critiques & Replications",
        "severity": "HIGH",
        "epistemic_tier": "Published Peer-Reviewed Critique / Coding Error",
        "title": "Contested empirical replication",
        "summary": "Subsequent peer-reviewed re-examination contests headline findings.",
        "recommended_change": "Review modern replication caveats alongside original claims.",
        "evidence": {"n": 10, "ratio": 0.42},
        "source_urls": ["https://example.org/a"],
    }
    assert AuditFlagFlatRow.model_validate(base_row).code == "CONTESTED_REPLICATION_RECORD"

    invalid_overrides: list[dict[str, Any]] = [
        {"evidence": {"x": float("nan")}},
        {"evidence": {"x": "Infinity"}},
        {"evidence": {}},
        {"code": "lowercase_invalid"},
        {"paper_doi": "10.1257/UPPER.CASE"},
        {"paper_doi": "not-a-doi"},
        {"paper_slug": "Bad_Slug!"},
        {"source_urls": ["ftp://invalid.example.org/a"]},
        {"source_urls": ["https://example.org/a", "https://example.org/a"]},
    ]
    for override in invalid_overrides:
        with pytest.raises(ValidationError):
            AuditFlagFlatRow.model_validate({**base_row, **override})
