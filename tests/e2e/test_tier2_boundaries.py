"""Tier 2 — Boundary, Corner & Negative Cases (Corpus, Audit, Replications/Evolution, Downloads, Web/UI/Mobile/A11y/SVG)."""

from __future__ import annotations

import math
import re
from typing import Any

import httpx
import pytest

from conftest import DataContext, E2EConfig, SiteCatalog
from helpers import (
    CORE_STATIC_ROUTES,
    DOI_RE,
    DOWNLOAD_ALL_FILENAMES,
    NONFINITE_BAD_STRINGS,
    PAPER_SLUG_RE,
    PARATEXT_TITLE_RE,
    REP_ID_RE,
    REP_SLUG_RE,
    SHA256_RE,
    MonitoredPage,
    check_mobile_layout_and_targets,
    check_svg_defs_uniqueness,
    extract_flag_rate_map,
    extract_manifest_info,
    extract_ui_result_count,
    find_nonfinite_or_bad_strings,
    find_search_input,
    is_finite_number,
)

# ===========================================================================
# Area 2A: Corpus Boundaries & Negative Cases (6 Tests)
# ===========================================================================


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_corpus_01_slug_uniqueness_length_and_regex(data_ctx: DataContext) -> None:
    """Every paper slug conforms strictly to ^[a-z0-9]+(?:-[a-z0-9]+)*$, 1<=len<=72, zero duplicates."""
    papers = data_ctx.get_public_corpus_records()
    seen: set[str] = set()
    for p in papers:
        slug = p.get("slug")
        assert isinstance(slug, str) and 1 <= len(slug) <= 72, (
            f"Rank {p.get('rank')}: slug length out of [1,72]: {slug!r}"
        )
        assert PAPER_SLUG_RE.match(slug), f"Rank {p.get('rank')}: invalid slug syntax {slug!r}"
        assert "--" not in slug and slug.isascii(), f"Invalid hyphen/ASCII in slug {slug!r}"
        assert slug not in seen, f"Duplicate slug {slug!r}"
        seen.add(slug)
    assert len(seen) == 1000


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_corpus_02_doi_case_normalization_and_prefix_stripping(data_ctx: DataContext) -> None:
    """Every paper DOI is lowercase, trimmed, prefix-stripped, whitespace-free, and case-folded unique."""
    papers = data_ctx.get_public_corpus_records()
    seen_lower: set[str] = set()
    forbidden_prefixes = ("http://", "https://", "doi.org/", "dx.doi.org/", "doi:")

    for p in papers:
        doi = p.get("doi")
        assert isinstance(doi, str) and doi == doi.strip() and doi == doi.lower(), (
            f"{p.get('slug')}: DOI not normalized lowercase/trimmed: {doi!r}"
        )
        assert not any(doi.startswith(pref) for pref in forbidden_prefixes), (
            f"{p.get('slug')}: DOI still carries URL/scheme prefix: {doi!r}"
        )
        assert not any(ch.isspace() for ch in doi), f"{p.get('slug')}: DOI contains whitespace: {doi!r}"
        assert DOI_RE.match(doi), f"{p.get('slug')}: DOI fails canonical regex: {doi!r}"
        assert doi not in seen_lower, f"Duplicate DOI: {doi!r}"
        seen_lower.add(doi)
    assert len(seen_lower) == 1000


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_corpus_03_extreme_citation_skew_monotonicity_and_velocity(data_ctx: DataContext) -> None:
    """citations_openalex is monotonically non-increasing across ranks with power-law skew and finite velocity (min denom 1)."""
    papers = data_ctx.get_public_corpus_records()
    assert len(papers) == 1000
    cites = [int(p["citations_openalex"]) for p in papers]

    for i in range(999):
        assert cites[i] >= cites[i + 1], (
            f"Citation rank monotonicity broken at rank {i + 1} ({cites[i]}) < rank {i + 2} ({cites[i + 1]})"
        )

    assert cites[0] >= 15000, f"Top-cited paper expected >= 15,000 citations, got {cites[0]}"
    assert cites[0] / max(1, cites[-1]) >= 5.0, (
        f"Expected realistic power-law skew (>=5x), got top={cites[0]} vs rank1000={cites[-1]}"
    )

    for p in papers:
        c = int(p["citations_openalex"])
        if "citation_velocity" in p:
            vel = float(p["citation_velocity"])
            assert math.isfinite(vel) and vel >= 0.0, f"{p['slug']}: non-finite/negative citation_velocity {vel!r}"
            if c > 0:
                assert vel > 0.0 and vel <= c * 1.01, (
                    f"{p['slug']}: citation_velocity {vel} inconsistent with citations={c} (min denom=1 violated)"
                )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_corpus_04_shard_boundary_ranks_off_by_one(data_ctx: DataContext) -> None:
    """All 20 shard edge ranks (1, 100, 101, 200, ..., 901, 1000) land in their exact zero-based shard."""
    studies = data_ctx.get_studies_index()
    shards = data_ctx.get_all_shards()
    by_rank = {s["rank"]: s for s in studies}

    boundary_ranks: list[tuple[int, int]] = []
    for s_idx in range(10):
        boundary_ranks.append((s_idx * 100 + 1, s_idx))
        boundary_ranks.append(((s_idx + 1) * 100, s_idx))

    for rank, expected_shard in boundary_ranks:
        item = by_rank[rank]
        slug = item["slug"]
        assert item["shard"] == expected_shard, (
            f"Boundary rank {rank} ({slug}): shard={item['shard']} != {expected_shard}"
        )
        assert slug in shards[expected_shard], (
            f"Boundary rank {rank} ({slug}) missing from shard-{expected_shard}.json"
        )
        for other_idx in range(10):
            if other_idx != expected_shard:
                assert slug not in shards[other_idx], (
                    f"Boundary rank {rank} ({slug}) leaked into wrong shard-{other_idx}.json"
                )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_corpus_05_pre1990_classics_and_zero_paratext_software_pollution(
    data_ctx: DataContext,
) -> None:
    """Pre-1990 classics preserved (>=30 papers, min<=1970) with zero paratext/book-review or RePEc /c/ software pollution."""
    papers = data_ctx.get_public_corpus_records()
    pre_1990 = [p for p in papers if int(p["year"]) < 1990]
    assert len(pre_1990) >= 30, f"Expected >= 30 pre-1990 classics, got {len(pre_1990)}"
    assert min(int(p["year"]) for p in papers) <= 1970

    for p in papers:
        title = str(p.get("title") or "").strip()
        assert not PARATEXT_TITLE_RE.match(title), (
            f"{p.get('slug')}: paratext/non-article pollution detected in title: {title!r}"
        )
        handle = p.get("repec_handle")
        if isinstance(handle, str) and handle:
            assert ":c:" not in handle.lower() and "/c/" not in handle.lower(), (
                f"{p.get('slug')}: RePEc software handle pollution: {handle!r}"
            )

    if data_ctx.has_local_data:
        for slug, d in data_ctx.get_all_dossiers_by_slug().items():
            handle = d.get("repec_handle")
            if isinstance(handle, str) and handle:
                assert ":c:" not in handle.lower() and "/c/" not in handle.lower(), (
                    f"{slug}: RePEc software handle pollution in dossier: {handle!r}"
                )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_corpus_06_zero_nan_infinity_in_corpus_json(data_ctx: DataContext) -> None:
    """Strict RFC-8259 JSON parsing & recursive scan confirm ZERO NaN/Infinity/undefined across corpus, audit & summary JSON."""
    issues = find_nonfinite_or_bad_strings(data_ctx.get_public_corpus_records(), "corpus-1000.json")
    assert not issues, f"Non-finite or forbidden tokens in corpus-1000.json: {issues[:10]}"

    af_issues = find_nonfinite_or_bad_strings(data_ctx.get_public_audit_flags(), "downloads/audit-flags.json")
    assert not af_issues, f"Non-finite or forbidden tokens in downloads/audit-flags.json: {af_issues[:10]}"

    dl_mf_issues = find_nonfinite_or_bad_strings(data_ctx.get_downloads_manifest(), "downloads/manifest.json")
    assert not dl_mf_issues, f"Non-finite or forbidden tokens in downloads/manifest.json: {dl_mf_issues[:10]}"

    if data_ctx.has_local_data:
        idx_issues = find_nonfinite_or_bad_strings(data_ctx.get_studies_index(), "studies-index.json")
        assert not idx_issues, f"Non-finite tokens in studies-index.json: {idx_issues[:10]}"
        for s_idx, shard_obj in data_ctx.get_all_shards().items():
            s_issues = find_nonfinite_or_bad_strings(shard_obj, f"shard-{s_idx}.json")
            assert not s_issues, f"Non-finite tokens in shard-{s_idx}.json: {s_issues[:10]}"
        for label, payload in (
            ("summary.json", data_ctx.get_summary()),
            ("audit-summary.json", data_ctx.get_audit_summary()),
            ("manifest.json", data_ctx.get_generated_manifest()),
        ):
            extra_issues = find_nonfinite_or_bad_strings(payload, label)
            assert not extra_issues, f"Non-finite or forbidden tokens in {label}: {extra_issues[:10]}"


# ===========================================================================
# Area 2B: Audit Boundaries & Negative Cases (6 Tests)
# ===========================================================================


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_audit_01_pre1995_and_low_ref_strict_exemption_from_low_ref_resolution(
    data_ctx: DataContext,
) -> None:
    """Pre-1995 papers and papers with <10 refs are strictly age_adjusted_exempt and NEVER flagged LOW_REFERENCE_RESOLUTION."""
    papers_by_slug = {p["slug"]: p for p in data_ctx.get_public_corpus_records()}
    pre_1995_slugs = {s for s, p in papers_by_slug.items() if int(p["year"]) < 1995}
    assert len(pre_1995_slugs) >= 20, f"Expected >= 20 pre-1995 papers to exercise exemption, got {len(pre_1995_slugs)}"

    for slug in pre_1995_slugs:
        p_codes = {str(c) for c in (papers_by_slug[slug].get("flag_codes") or []) if c}
        assert "LOW_REFERENCE_RESOLUTION" not in p_codes, (
            f"Pre-1995 paper {slug!r} illegally penalized with LOW_REFERENCE_RESOLUTION in corpus-1000.json"
        )

    for row in data_ctx.get_public_audit_flags():
        if not isinstance(row, dict):
            continue
        slug = row.get("paper_slug") or row.get("slug")
        codes: set[str] = set()
        code = row.get("code") or row.get("flag_code")
        if code:
            codes.add(str(code))
        for c in row.get("flag_codes") or []:
            if c:
                codes.add(str(c))
        if isinstance(row.get("flags"), list):
            for fl in row["flags"]:
                if isinstance(fl, dict):
                    fc = fl.get("code") or fl.get("flag_code")
                    if fc:
                        codes.add(str(fc))
        if slug in pre_1995_slugs:
            assert "LOW_REFERENCE_RESOLUTION" not in codes, (
                f"Pre-1995 paper {slug!r} illegally penalized with LOW_REFERENCE_RESOLUTION in audit-flags.json"
            )

    if data_ctx.has_local_data:
        for slug, d in data_ctx.get_all_dossiers_by_slug().items():
            year = int(d["year"])
            ra = d["reference_audit"]
            cr_refs = int(ra["crossref_reference_count"])
            codes = {f["code"] for f in d["flags"]}
            if year < 1995 or cr_refs < 10:
                assert ra["age_adjusted_exempt"] is True, (
                    f"{slug} (year={year}, cr_refs={cr_refs}): expected age_adjusted_exempt=True"
                )
                assert "LOW_REFERENCE_RESOLUTION" not in codes, (
                    f"{slug} (year={year}, cr_refs={cr_refs}): illegally emitted LOW_REFERENCE_RESOLUTION"
                )
            else:
                assert ra["age_adjusted_exempt"] is False, (
                    f"{slug} (year={year}, cr_refs={cr_refs}): expected age_adjusted_exempt=False"
                )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_audit_02_zero_reference_division_and_ratio_bounds(data_ctx: DataContext) -> None:
    """Zero-reference papers set resolved_ratio=None (no div-by-zero); non-null ratios stay within [0.0, 1.0]."""
    for slug, d in data_ctx.get_all_dossiers_by_slug().items():
        ra = d["reference_audit"]
        cr_refs = int(ra["crossref_reference_count"])
        oa_refs = int(ra["openalex_reference_count"])
        refs_doi = int(ra["refs_with_doi"])
        ratio = ra["resolved_ratio"]

        assert cr_refs >= 0 and oa_refs >= 0, f"{slug}: negative reference counts"
        assert 0 <= refs_doi <= cr_refs, (
            f"{slug}: refs_with_doi ({refs_doi}) outside [0, crossref_reference_count ({cr_refs})]"
        )
        if cr_refs == 0:
            assert ratio is None, f"{slug}: crossref_reference_count==0 must have resolved_ratio=None, got {ratio!r}"
        elif ratio is not None:
            assert is_finite_number(ratio) and 0.0 <= float(ratio) <= 1.0, (
                f"{slug}: resolved_ratio {ratio!r} outside [0.0, 1.0]"
            )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_audit_03_empty_flag_clean_papers_and_zero_count_categories(data_ctx: DataContext) -> None:
    """Zero-flag papers satisfy clean invariants; audit-summary buckets have non-negative ints & finite rates."""
    for slug, d in data_ctx.get_all_dossiers_by_slug().items():
        if d["flag_count"] == 0:
            assert d["flags"] == [] and d["flag_codes"] == []
            assert d["highest_severity"] is None
            assert d["has_retraction"] is False
            assert d["audit_status"] != "Retracted / Major Data Error"
            if d.get("replication_verdict") not in {
                "Refuted / Reversed",
                "Data Revised / Method Contested",
                "Regime Shifted / Evolved",
            }:
                assert d["audit_status"] == "Verified / Low Risk", (
                    f"{slug}: 0-flag paper without contested/shifted replication verdict "
                    f"must be 'Verified / Low Risk', got {d['audit_status']!r}"
                )

    audit_summary = data_ctx.get_audit_summary()
    for map_name in ("flag_code_counts", "pillar_counts", "severity_counts"):
        bucket_map = audit_summary[map_name]
        assert isinstance(bucket_map, dict)
        for k, v in bucket_map.items():
            assert isinstance(v, int) and not isinstance(v, bool) and v >= 0, (
                f"audit-summary.{map_name}[{k!r}] must be non-negative int, got {v!r}"
            )

    for dim, rate_name in (("field", "field_flag_rates"), ("decade", "decade_flag_rates")):
        rate_map = extract_flag_rate_map(audit_summary.get(rate_name), dim)
        assert len(rate_map) >= 1, f"audit-summary.{rate_name} is empty"
        extracted = list(rate_map.values())
        max_r = max(extracted)
        upper = 1.0001 if max_r <= 1.0001 else 100.0001
        assert all(0.0 <= x <= upper for x in extracted), f"Out-of-range {rate_name}: {rate_map}"


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_audit_04_no_orphaned_slugs_in_summary_and_audit_summary(data_ctx: DataContext) -> None:
    """Zero orphaned slugs across summary.json spotlights and audit-summary.json top_flagged_slugs / blast_radius_flows."""
    summary = data_ctx.get_summary()
    audit_summary = data_ctx.get_audit_summary()
    studies = {s["slug"]: s for s in data_ctx.get_studies_index()}
    reps = {r["slug"]: r for r in data_ctx.get_replications_index()}

    spot_audit = summary.get("spotlight_audit_slugs")
    assert isinstance(spot_audit, list) and len(spot_audit) >= 4
    assert len(set(spot_audit)) == len(spot_audit), "Duplicate slugs in summary.spotlight_audit_slugs"
    for slug in spot_audit:
        assert slug in studies, f"Orphaned slug {slug!r} in summary.spotlight_audit_slugs"
        assert studies[slug]["flag_count"] > 0 or studies[slug]["audit_status"] != "Verified / Low Risk"

    spot_rep = summary.get("spotlight_replication_slugs")
    assert isinstance(spot_rep, list) and len(spot_rep) >= 4
    assert len(set(spot_rep)) == len(spot_rep), "Duplicate slugs in summary.spotlight_replication_slugs"
    for slug in spot_rep:
        assert slug in reps, f"Orphaned slug {slug!r} in summary.spotlight_replication_slugs"

    top_flagged = audit_summary.get("top_flagged_slugs")
    assert isinstance(top_flagged, list) and len(top_flagged) >= 1
    assert len(set(top_flagged)) == len(top_flagged), "Duplicate slugs in audit-summary.top_flagged_slugs"
    for slug in top_flagged:
        assert slug in studies and studies[slug]["flag_count"] > 0, (
            f"Invalid/unflagged slug {slug!r} in audit-summary.top_flagged_slugs"
        )

    for edge in audit_summary.get("blast_radius_flows") or []:
        if isinstance(edge, dict):
            for slug_key in ("paper_slug", "study_slug", "slug"):
                if edge.get(slug_key):
                    assert edge[slug_key] in studies, (
                        f"Orphaned slug {edge[slug_key]!r} in blast_radius_flows edge {edge!r}"
                    )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_audit_05_retracted_reference_case_normalization_and_propagation(
    data_ctx: DataContext,
) -> None:
    """Every retracted_references DOI is lowercase/prefix-stripped and propagates CITES_RETRACTED_WORK & elevated status."""
    for slug, d in data_ctx.get_all_dossiers_by_slug().items():
        refs = d["reference_audit"]["retracted_references"]
        for rr in refs:
            doi = rr["doi"]
            assert isinstance(doi, str) and doi == doi.lower() and DOI_RE.match(doi), (
                f"{slug}: retracted_reference DOI not normalized lowercase: {doi!r}"
            )
            assert isinstance(rr["rw_record_id"], str) and rr["rw_record_id"].strip()
        if refs:
            assert d["cites_retracted_count"] == len(refs)
            assert "CITES_RETRACTED_WORK" in d["flag_codes"]
            assert d["audit_status"] in {
                "Retracted / Major Data Error",
                "Changes Needed / Contested",
            }, f"{slug}: cites retracted work but has audit_status={d['audit_status']!r}"


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_audit_06_regime_extrapolation_fallacy_bidirectional_gate(data_ctx: DataContext) -> None:
    """REGIME_EXTRAPOLATION_FALLACY attaches iff any linked replication verdict is Regime Shifted or Refuted."""
    reps = data_ctx.get_replications_index()
    reps_by_paper: dict[str, list[dict[str, Any]]] = {}
    for r in reps:
        pslug = r.get("paper_slug")
        if isinstance(pslug, str) and pslug:
            reps_by_paper.setdefault(pslug, []).append(r)

    for slug, d in data_ctx.get_all_dossiers_by_slug().items():
        linked_reps = reps_by_paper.get(slug, [])
        verdicts: set[str] = {r["verdict"] for r in linked_reps if r.get("verdict")}
        if d.get("replication_verdict"):
            verdicts.add(d["replication_verdict"])
        codes = set(d["flag_codes"])
        if verdicts & {"Regime Shifted / Evolved", "Refuted / Reversed"}:
            assert "REGIME_EXTRAPOLATION_FALLACY" in codes, (
                f"{slug}: linked verdict(s)={sorted(verdicts)} require REGIME_EXTRAPOLATION_FALLACY flag"
            )
            reg_flags = [f for f in d["flags"] if f["code"] == "REGIME_EXTRAPOLATION_FALLACY"]
            assert any("replication_id" in (f.get("evidence") or {}) for f in reg_flags), (
                f"{slug}: REGIME_EXTRAPOLATION_FALLACY evidence missing replication_id"
            )
        elif (d.get("replication_slug") is None and not linked_reps) or (
            verdicts and all(v == "Confirmed" for v in verdicts)
        ):
            assert "REGIME_EXTRAPOLATION_FALLACY" not in codes, (
                f"{slug}: un-replicated or all-Confirmed paper must not carry REGIME_EXTRAPOLATION_FALLACY"
            )


# ===========================================================================
# Area 2C: Replications & Evolution Boundaries & Negative Cases (6 Tests)
# ===========================================================================


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_rep_01_null_gaps_clean_and_zero_nan_infinity(data_ctx: DataContext) -> None:
    """Zero NaN/Infinity/undefined across replications & evolution; gaps encoded strictly as null; finite sparklines."""
    pub_issues = find_nonfinite_or_bad_strings(data_ctx.get_public_replications(), "replications-70.json")
    assert not pub_issues, f"Non-finite/bad tokens in replications-70.json: {pub_issues[:10]}"

    if data_ctx.has_local_data:
        idx_issues = find_nonfinite_or_bad_strings(
            data_ctx.get_replications_index(), "replications-index.json"
        )
        assert not idx_issues, f"Bad tokens in replications-index.json: {idx_issues[:10]}"

        evo = data_ctx.get_evolution()
        evo_issues = find_nonfinite_or_bad_strings(evo, "evolution.json")
        assert not evo_issues, f"Bad tokens in evolution.json: {evo_issues[:10]}"

        for slug, det in data_ctx.get_all_replication_details().items():
            det_issues = find_nonfinite_or_bad_strings(det, f"replications/{slug}.json")
            assert not det_issues, f"Bad tokens in replications/{slug}.json: {det_issues[:10]}"
            for pt in det["sparkline"]:
                assert pt["y"] is not None and is_finite_number(pt["y"]), (
                    f"{slug}: sparkline point y must be finite non-null number, got {pt!r}"
                )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_rep_02_replication_id_and_slug_regex_compliance(data_ctx: DataContext) -> None:
    """Every replication id matches REP-01..REP-70 and slug matches rep-NN-<slug> with matching numeric prefix."""
    reps = data_ctx.get_public_replications()
    seen_slugs: set[str] = set()
    for r in reps:
        rid = r.get("id")
        slug = r.get("slug")
        assert isinstance(rid, str) and REP_ID_RE.match(rid), f"Invalid replication ID {rid!r}"
        assert isinstance(slug, str) and len(slug) <= 72 and REP_SLUG_RE.match(slug), (
            f"{rid}: invalid replication slug {slug!r}"
        )
        expected_prefix = rid.lower() + "-"
        assert slug.startswith(expected_prefix), (
            f"{rid}: slug {slug!r} does not start with expected prefix {expected_prefix!r}"
        )
        assert slug not in seen_slugs
        seen_slugs.add(slug)
    assert len(seen_slugs) == 70


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_rep_03_zero_denominator_delta_pct_and_statistical_bounds(data_ctx: DataContext) -> None:
    """Zero-denominator delta_pct is None; all p-values in [0,1], std_error >= 0, r_squared in [-1,1]."""
    for r in data_ctx.get_public_replications():
        orig = float(r["original_estimate"])
        dpct = r.get("delta_pct")
        if orig == 0.0:
            assert dpct is None, f"{r['id']}: original_estimate==0 must yield delta_pct=None, got {dpct!r}"
        elif dpct is not None:
            assert is_finite_number(dpct), f"{r['id']}: non-finite delta_pct {dpct!r}"
        pm = r.get("p_value_modern")
        if pm is not None:
            assert is_finite_number(pm) and 0.0 <= float(pm) <= 1.0, (
                f"{r['id']}: p_value_modern {pm!r} outside [0, 1]"
            )

    if data_ctx.has_local_data:
        for slug, det in data_ctx.get_all_replication_details().items():
            stats = det["statistics"]
            for period in ("original", "modern"):
                st = stats[period]
                if st.get("std_error") is not None:
                    assert is_finite_number(st["std_error"]) and float(st["std_error"]) >= 0.0, (
                        f"{slug}.{period}.std_error invalid: {st['std_error']!r}"
                    )
                if st.get("p_value") is not None:
                    assert is_finite_number(st["p_value"]) and 0.0 <= float(st["p_value"]) <= 1.0, (
                        f"{slug}.{period}.p_value outside [0,1]: {st['p_value']!r}"
                    )
                if st.get("r_squared") is not None:
                    assert is_finite_number(st["r_squared"]) and -1.0 <= float(st["r_squared"]) <= 1.0, (
                        f"{slug}.{period}.r_squared outside [-1,1]: {st['r_squared']!r}"
                    )
            brk_p = stats["structural_break_test"].get("p_value")
            if brk_p is not None:
                assert is_finite_number(brk_p) and 0.0 <= float(brk_p) <= 1.0, (
                    f"{slug}.structural_break_test.p_value outside [0,1]: {brk_p!r}"
                )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_rep_04_time_series_order_and_domain_bounds(data_ctx: DataContext) -> None:
    """Strictly ascending years across evolution.json bands & small_multiples and valid finite shared_domain."""
    evo = data_ctx.get_evolution()
    for b in evo["parallel_bands"]:
        years = [pt["year"] for pt in b["points"]]
        assert all(years[i] < years[i + 1] for i in range(len(years) - 1)), (
            f"parallel_bands[{b['id']}] years not strictly ascending"
        )
    for grp in evo["small_multiples"]:
        lo, hi = grp["shared_domain"]
        assert is_finite_number(lo) and is_finite_number(hi) and lo < hi
        for pan in grp["panels"]:
            years = [pt["year"] for pt in pan["points"]]
            assert all(years[i] < years[i + 1] for i in range(len(years) - 1)), (
                f"small_multiples[{grp['id']}].{pan['label']} years not strictly ascending"
            )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_rep_05_evolution_zero_orphaned_slugs_and_panel_verdicts(data_ctx: DataContext) -> None:
    """Zero orphaned paper/replication slugs in evolution.json; small_multiples panel verdicts match index."""
    evo = data_ctx.get_evolution()
    studies_by_slug = {s["slug"]: s for s in data_ctx.get_studies_index()}
    reps_by_slug = {r["slug"]: r for r in data_ctx.get_replications_index()}

    for reg in evo["regimes"]:
        for rslug in reg["featured_replication_slugs"]:
            assert rslug in reps_by_slug, f"evolution regime {reg['id']} orphaned replication slug {rslug!r}"
        for pslug in reg["featured_paper_slugs"]:
            assert pslug in studies_by_slug, f"evolution regime {reg['id']} orphaned paper slug {pslug!r}"

    for b in evo["parallel_bands"]:
        rslug = b["linked_replication_slug"]
        assert rslug in reps_by_slug, f"parallel_band {b['id']} orphaned replication slug {rslug!r}"

    for grp in evo["small_multiples"]:
        for pan in grp["panels"]:
            rslug = pan["linked_replication_slug"]
            assert rslug in reps_by_slug, f"small_multiples panel {pan['label']} orphaned slug {rslug!r}"
            assert pan["verdict"] == reps_by_slug[rslug]["verdict"], (
                f"Panel {pan['label']} verdict {pan['verdict']!r} != index verdict {reps_by_slug[rslug]['verdict']!r}"
            )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t2_rep_06_micro_vs_macro_scope_caveat_honesty(data_ctx: DataContext) -> None:
    """Every Aggregate Macro Structural Replication carries a transparent non-empty scope_caveat (>=20 chars)."""
    for slug, det in data_ctx.get_all_replication_details().items():
        if det.get("replication_scope") == "Aggregate Macro Structural Replication":
            caveat = det.get("scope_caveat")
            assert isinstance(caveat, str) and len(caveat.strip()) >= 20, (
                f"{slug}: Aggregate Macro Structural Replication missing scope_caveat (>=20 chars)"
            )


# ===========================================================================
# Area 2D: Bulk Downloads & Manifest Boundaries (5 Tests)
# ===========================================================================


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_dl_01_strict_csv_column_uniformity_and_zero_nan_strings(data_ctx: DataContext) -> None:
    """All 3 bulk CSV bundles have uniform column counts per row and zero literal NaN/Infinity/undefined strings."""
    for fname in ("corpus-1000.csv", "audit-flags.csv", "replications-70.csv"):
        headers, rows = data_ctx.get_download_csv(fname)
        assert len(headers) >= 4
        for idx, row in enumerate(rows):
            assert None not in row, f"{fname} row {idx + 2} has extra columns beyond header"
            assert None not in row.values(), f"{fname} row {idx + 2} has missing columns"
            for col, val in row.items():
                assert str(val).strip() not in NONFINITE_BAD_STRINGS, (
                    f"{fname} row {idx + 2} col {col!r} has forbidden token {val!r}"
                )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_dl_02_utf8_rfc4180_quoting_and_no_mojibake(data_ctx: DataContext) -> None:
    """All 7 download bundles decode cleanly as UTF-8 with zero U+FFFD mojibake and intact numeric columns."""
    for fname in DOWNLOAD_ALL_FILENAMES:
        raw = data_ctx.get_download_bytes(fname)
        text = raw.decode("utf-8", errors="strict")
        assert "\ufffd" not in text, f"{fname}: UTF-8 replacement character (mojibake) detected"

    _, corpus_rows = data_ctx.get_download_csv("corpus-1000.csv")
    for row in corpus_rows:
        int(row["rank"])
        int(row["year"])
        int(row["citations_openalex"])

    _, rep_rows = data_ctx.get_download_csv("replications-70.csv")
    for row in rep_rows:
        assert math.isfinite(float(row["original_estimate"]))
        assert math.isfinite(float(row["modern_estimate"]))
        assert math.isfinite(float(row["delta_abs"]))


@pytest.mark.tier2
@pytest.mark.web
def test_t2_dl_03_http_content_type_and_cache_control_headers(data_ctx: DataContext) -> None:
    """All 7 HTTP /data/downloads/* responses return proper JSON/CSV Content-Type and non-empty Cache-Control."""
    for fname in DOWNLOAD_ALL_FILENAMES:
        resp = data_ctx.get_download_http_response(fname)
        assert resp.status_code == 200, f"/data/downloads/{fname} returned {resp.status_code}"
        ctype = (resp.headers.get("content-type") or "").lower()
        if fname.endswith(".json"):
            assert "json" in ctype, f"/data/downloads/{fname} expected JSON Content-Type, got {ctype!r}"
        else:
            assert ("csv" in ctype) or ("text/plain" in ctype), (
                f"/data/downloads/{fname} expected CSV Content-Type, got {ctype!r}"
            )
        cc = (resp.headers.get("cache-control") or "").strip()
        assert cc, f"/data/downloads/{fname} missing Cache-Control header"


@pytest.mark.tier2
@pytest.mark.web
def test_t2_dl_04_negative_nonexistent_download_returns_404(
    http_client: httpx.Client, e2e_config: E2EConfig
) -> None:
    """Non-existent /data/downloads/ filenames return strict HTTP 404 (never 200 soft-404)."""
    assert e2e_config.base_url
    for bad in ("nonexistent-artifact-99999.json", "nonexistent-artifact-99999.csv"):
        resp = http_client.get(f"{e2e_config.base_url}/data/downloads/{bad}")
        assert resp.status_code == 404, (
            f"GET /data/downloads/{bad} expected HTTP 404, got {resp.status_code}"
        )


@pytest.mark.tier2
@pytest.mark.data
@pytest.mark.data_public
def test_t2_dl_05_manifest_rejects_missing_or_malformed_hashes(data_ctx: DataContext) -> None:
    """Manifests carry zero placeholder/all-zero SHA-256 digests and zero duplicate conflicting entries."""
    manifests: list[tuple[str, dict[str, Any]]] = [
        ("downloads/manifest.json", data_ctx.get_downloads_manifest())
    ]
    if data_ctx.has_local_data:
        manifests.append(("data/generated/manifest.json", data_ctx.get_generated_manifest()))

    for label, mf in manifests:
        info = extract_manifest_info(mf)
        assert not info.duplicate_conflicts, f"{label}: conflicting duplicate entries {info.duplicate_conflicts}"
        assert len(info.entries) >= 6, f"{label}: unexpectedly few checksum entries ({len(info.entries)})"
        for fname, meta in info.entries.items():
            digest = meta.get("sha256")
            assert isinstance(digest, str) and SHA256_RE.match(digest), (
                f"{label}[{fname!r}]: malformed SHA-256 {digest!r}"
            )
            assert digest != "0" * 64 and digest != "f" * 64, (
                f"{label}[{fname!r}]: placeholder SHA-256 {digest!r}"
            )


# ===========================================================================
# Area 2E: Web, UI, Mobile, A11y, SVG-ID, 404 & XSS Boundaries (7 Tests)
# ===========================================================================


@pytest.mark.tier2
@pytest.mark.web
def test_t2_web_01_studies_no_match_search_shows_empty_state_and_reset(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """No-match search on /studies renders clean empty state (0 results) and reset restores full 1,000 ledger."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/studies")
    desktop_page.assert_clean()

    search = find_search_input(desktop_page.page)
    search.fill("zzzz_nonexistent_paper_99999")
    desktop_page.page.wait_for_timeout(400)

    count_after = extract_ui_result_count(desktop_page.page)
    visible_study_links = desktop_page.page.locator('main table a[href^="/studies/"], main li a[href^="/studies/"], main article a[href^="/studies/"]').count()
    assert count_after == 0 or visible_study_links == 0, (
        f"Expected 0 matches for nonexistent query; ui_count={count_after}, links={visible_study_links}"
    )

    main_text = desktop_page.page.locator("main").inner_text()
    assert re.search(r"no (matching )?(studies|papers|results)|0 (matching )?(studies|papers|results)", main_text, re.I), (
        "Clean empty-state copy missing on zero-result search"
    )
    desktop_page.assert_clean()

    reset_btn = desktop_page.page.locator("main button, main a").filter(
        has_text=re.compile(r"reset|clear", re.I)
    ).first
    assert reset_btn.is_visible(), "Missing Reset/Clear filter CTA in empty state"
    reset_btn.click()
    desktop_page.page.wait_for_timeout(400)

    restored_count = extract_ui_result_count(desktop_page.page)
    assert restored_count == 1000, f"Reset did not restore 1,000 studies; got {restored_count!r}"
    assert desktop_page.page.locator('main a[href^="/studies/"]').count() >= 10
    desktop_page.assert_clean()


@pytest.mark.tier2
@pytest.mark.web
def test_t2_web_02_invalid_url_query_params_graceful_coercion(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """Malformed/out-of-range query params across /studies, /audit, /replications coerce cleanly with HTTP 200 & 0 errors."""
    assert e2e_config.base_url
    fuzzed_urls = (
        "/studies?page=-5&sort=invalid&decade=9999&field=__bad__&audit=__bad__&status=__bad__&rep=__bad__",
        "/studies?page=abc&sort=__xss__",
        "/audit?severity=__bad__&pillar=__bad__&page=-99",
        "/replications?verdict=__bad__&provider=__bad__&theme=__bad__&decade=1234",
    )
    for rel in fuzzed_urls:
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}{rel}")
        assert resp is not None and resp.status == 200, f"{rel} returned HTTP {resp.status if resp else None}"
        desktop_page.assert_clean()
        assert desktop_page.page.locator("h1").first.is_visible(), f"{rel} missing visible <h1>"
        body_txt = desktop_page.page.locator("main").inner_text()
        assert "Page NaN" not in body_txt and "Application error" not in body_txt, (
            f"{rel} rendered broken NaN/crash output"
        )


@pytest.mark.tier2
@pytest.mark.web
def test_t2_web_03_nonexistent_study_and_replication_slugs_editorial_404(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """Unknown /studies/[slug] and /replications/[slug] return editorial HTTP 404 with zero stack trace & working back link."""
    assert e2e_config.base_url
    bad_paths = (
        "/studies/does-not-exist-xyz-99999",
        "/replications/does-not-exist-xyz-99999",
    )
    crash_re = re.compile(
        r"TypeError|ReferenceError|ENOENT|at Object\.|Internal Server Error|client-side exception",
        re.IGNORECASE,
    )

    for rel in bad_paths:
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}{rel}")
        assert resp is not None and resp.status == 404, (
            f"{rel}: expected HTTP 404, got {resp.status if resp else None}"
        )
        desktop_page.assert_clean(allow_404_substrings=(rel,))

        main_text = desktop_page.page.locator("main, body").first.inner_text().strip()
        assert len(main_text) >= 40, f"{rel}: editorial 404 copy too short"
        assert re.search(r"404|not found|could not be found|missing", main_text, re.I), (
            f"{rel}: missing 404/not-found copy"
        )
        assert not crash_re.search(main_text), f"{rel}: raw stack trace or 500 error exposed on 404 page"

        back_link = desktop_page.page.locator(
            'a[href="/"], a[href="/studies"], a[href="/replications"]'
        ).first
        assert back_link.is_visible(), f"{rel}: 404 page missing back navigation link"
        back_href = back_link.get_attribute("href")
        desktop_page.reset()
        back_resp = desktop_page.goto(f"{e2e_config.base_url}{back_href}")
        assert back_resp is not None and back_resp.status == 200
        desktop_page.assert_clean()


@pytest.mark.tier2
@pytest.mark.web
def test_t2_web_04_multi_chart_svg_defs_ids_globally_unique_and_resolved(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """All SVG <defs>/<filter>/<clipPath> IDs are globally unique per document and every url(#...) resolves."""
    assert e2e_config.base_url
    rep_slug = site_catalog.sample_replication_slugs()[0]
    for path in ("/", "/audit", "/evolution", "/replications", f"/replications/{rep_slug}"):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{path}")
        desktop_page.assert_clean()
        res = check_svg_defs_uniqueness(desktop_page.page)
        assert not res["duplicates"], (
            f"{path}: duplicate SVG <defs>/<filter> IDs across document (useId violation): {res['duplicates']}"
        )
        assert not res["danglingRefs"], (
            f"{path}: dangling SVG url(#...) references: {res['danglingRefs']}"
        )


@pytest.mark.tier2
@pytest.mark.web
def test_t2_web_05_mobile_375x812_zero_overflow_touch_targets_and_input_font(
    mobile_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """At 375x812 mobile: zero horizontal overflow, >=44px nav targets, >=16px inputs/selects, non-clipped <h1>."""
    assert e2e_config.base_url
    study_slug = site_catalog.sample_study_slugs()[0]
    rep_slug = site_catalog.sample_replication_slugs()[0]
    routes = list(CORE_STATIC_ROUTES) + [f"/studies/{study_slug}", f"/replications/{rep_slug}"]
    input_routes = {"/studies", "/audit", "/replications"}

    for path in routes:
        mobile_page.reset()
        resp = mobile_page.goto(f"{e2e_config.base_url}{path}")
        assert resp is not None and resp.status == 200
        mobile_page.assert_clean()

        res = check_mobile_layout_and_targets(mobile_page.page, check_inputs=(path in input_routes))
        assert res["overflowPx"] <= 1, (
            f"{path} at 375x812 has horizontal overflow of {res['overflowPx']}px "
            f"(scrollWidth={res['scrollWidth']}, innerWidth={res['innerWidth']})"
        )
        assert not res["smallNavTargets"], (
            f"{path} at 375x812 has nav touch targets < 44x44px: {res['smallNavTargets']}"
        )
        assert not res["smallInputs"], (
            f"{path} at 375x812 has input/select font-size < 16px (iOS auto-zoom risk): {res['smallInputs']}"
        )
        assert not res["h1Overflow"], f"{path} at 375x812 has clipped/overflowing <h1>"


@pytest.mark.tier2
@pytest.mark.web
def test_t2_web_06_xss_and_regex_metacharacters_in_search_input(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """XSS HTML payload and unescaped regex metacharacters in /studies search never execute or crash."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/studies")
    desktop_page.assert_clean()

    search = find_search_input(desktop_page.page)
    for payload in ("<img src=x onerror=window.__xss_triggered=1>", r"([+*?^$])\d+"):
        search.fill(payload)
        desktop_page.page.wait_for_timeout(300)
        triggered = desktop_page.page.evaluate("Boolean(window.__xss_triggered)")
        assert triggered is False, f"XSS payload executed for {payload!r}!"
        desktop_page.assert_clean()


@pytest.mark.tier2
@pytest.mark.web
def test_t2_web_07_reduced_motion_and_keyboard_focus_visible(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """With prefers-reduced-motion: reduce, sequential Tab traverses distinct interactive elements with visible focus."""
    assert e2e_config.base_url
    desktop_page.page.emulate_media(reduced_motion="reduce")

    for path in ("/", "/studies"):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{path}")
        desktop_page.assert_clean()

        focused_sigs: list[str] = []
        has_visible_focus = False
        for _ in range(8):
            desktop_page.page.keyboard.press("Tab")
            info = desktop_page.page.evaluate(
                """() => {
                    const el = document.activeElement;
                    if (!el || el === document.body) return null;
                    const cs = getComputedStyle(el);
                    const outlineOk = cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth || '0') > 0;
                    const shadowOk = Boolean(cs.boxShadow && cs.boxShadow !== 'none');
                    return {
                        sig: el.tagName + ':' + (el.getAttribute('href') || el.getAttribute('name') || (el.textContent || '').trim().slice(0, 24)),
                        focusVisible: outlineOk || shadowOk,
                    };
                }"""
            )
            if info:
                focused_sigs.append(info["sig"])
                if info["focusVisible"]:
                    has_visible_focus = True

        assert len(set(focused_sigs)) >= 3, (
            f"{path}: keyboard Tab failed to traverse distinct interactive controls: {focused_sigs}"
        )
        assert has_visible_focus, f"{path}: no visible :focus-visible outline/ring detected during Tab traversal"
