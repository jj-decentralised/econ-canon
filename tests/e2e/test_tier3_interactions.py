"""Tier 3 — Cross-Artifact Data Reconciliation & 5 Mandatory Browser Cross-Feature Pairwise Interactions."""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

from conftest import DataContext, E2EConfig, SiteCatalog
from helpers import (
    REPLICATION_SUMMARY_FIELDS,
    STUDY_INDEX_FIELDS,
    MonitoredPage,
    apply_semantic_filter,
    check_svg_defs_uniqueness,
    check_svg_plates,
    collect_critique_dois_for_study,
    extract_dois_from_href,
    extract_dois_from_text,
    extract_flag_rate_map,
    extract_record_list,
    extract_ui_result_count,
    is_finite_number,
    normalize_extracted_doi,
    normalize_token_overlap,
    open_quick_jump,
)

# ===========================================================================
# Part 3A: Cross-Artifact Data Reconciliation (7 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t3_xchk_01_studies_index_vs_shards_exact_23_field_parity(data_ctx: DataContext) -> None:
    """All 23 StudyIndexItem fields match their shard StudyDossier identically across all 1,000 papers."""
    studies = data_ctx.get_studies_index()
    dossiers = data_ctx.get_all_dossiers_by_slug()
    assert len(studies) == 1000 and len(dossiers) == 1000

    for item in studies:
        slug = item["slug"]
        assert slug in dossiers, f"Index slug {slug!r} missing from shards"
        d = dossiers[slug]
        for field_name in STUDY_INDEX_FIELDS:
            assert item[field_name] == d[field_name], (
                f"{slug}.{field_name}: index={item[field_name]!r} != shard={d[field_name]!r}"
            )
        assert d["citations_openalex"] == d["citations"]["openalex"], (
            f"{slug}: citations_openalex != citations.openalex"
        )
        assert d["study_type"] == d["breakdown"]["study_type"], (
            f"{slug}: study_type != breakdown.study_type"
        )


@pytest.mark.tier3
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t3_xchk_02_replications_index_vs_detail_files_exact_26_field_parity(
    data_ctx: DataContext,
) -> None:
    """All 26 ReplicationSummary fields match their replications/{slug}.json detail file identically."""
    reps = data_ctx.get_replications_index()
    details = data_ctx.get_all_replication_details()
    assert len(reps) == 70 and len(details) == 70

    for r in reps:
        slug = r["slug"]
        assert slug in details, f"Replication slug {slug!r} missing detail file"
        det = details[slug]
        for field_name in REPLICATION_SUMMARY_FIELDS:
            assert r[field_name] == det[field_name], (
                f"{slug}.{field_name}: index={r[field_name]!r} != detail={det[field_name]!r}"
            )


@pytest.mark.tier3
@pytest.mark.data
@pytest.mark.data_public
def test_t3_xchk_03_bidirectional_corpus_replication_and_fallacy_link(data_ctx: DataContext) -> None:
    """Bidirectional 70/70 corpus ↔ replication linkage and REGIME_EXTRAPOLATION_FALLACY propagation."""
    if data_ctx.has_local_data:
        studies = data_ctx.get_studies_index()
        reps = data_ctx.get_replications_index()
    else:
        studies = data_ctx.get_public_corpus_records()
        reps = data_ctx.get_public_replications()

    studies_by_slug = {s["slug"]: s for s in studies}
    reps_by_slug = {r["slug"]: r for r in reps}

    for r in reps:
        pslug = r.get("paper_slug")
        assert isinstance(pslug, str) and pslug in studies_by_slug, (
            f"{r['id']}: paper_slug={pslug!r} not found in corpus"
        )
        p = studies_by_slug[pslug]
        assert p.get("replication_slug") in reps_by_slug, (
            f"Corpus paper {pslug!r} linked from {r['id']} has invalid replication_slug={p.get('replication_slug')!r}"
        )
        linked_back = reps_by_slug[p["replication_slug"]]
        assert linked_back["paper_slug"] == pslug, (
            f"Asymmetric paper↔replication link: {pslug} -> {p['replication_slug']} -> {linked_back['paper_slug']}"
        )

    for p in studies:
        rslug = p.get("replication_slug")
        if rslug is not None:
            assert rslug in reps_by_slug, f"Paper {p['slug']} references unknown replication_slug {rslug!r}"
            rep = reps_by_slug[rslug]
            assert rep["paper_slug"] == p["slug"], (
                f"Back-link mismatch: {p['slug']} -> {rslug} has paper_slug={rep['paper_slug']!r}"
            )
            assert p.get("replication_verdict") == rep["verdict"], (
                f"{p['slug']}: replication_verdict={p.get('replication_verdict')!r} != {rep['verdict']!r}"
            )

    if data_ctx.has_local_data:
        dossiers = data_ctx.get_all_dossiers_by_slug()
        for r in reps:
            d = dossiers[r["paper_slug"]]
            if r["verdict"] in {"Regime Shifted / Evolved", "Refuted / Reversed"}:
                assert "REGIME_EXTRAPOLATION_FALLACY" in d["flag_codes"], (
                    f"{r['id']} ({r['verdict']}): anchor paper {r['paper_slug']} missing REGIME_EXTRAPOLATION_FALLACY"
                )


@pytest.mark.tier3
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t3_xchk_04_summary_json_exact_recomputed_aggregates(data_ctx: DataContext) -> None:
    """summary.json KPIs and count maps match exact aggregates recomputed from studies-index & replications-index."""
    summary = data_ctx.get_summary()
    studies = data_ctx.get_studies_index()
    reps = data_ctx.get_replications_index()

    assert summary["corpus_count"] == 1000
    assert summary["replications_count"] == 70

    expected_status = dict(Counter(s["audit_status"] for s in studies))
    actual_status = {k: int(v) for k, v in summary["audit_status_counts"].items() if int(v) != 0}
    assert actual_status == expected_status
    assert sum(summary["audit_status_counts"].values()) == 1000

    expected_critical = expected_status.get("Retracted / Major Data Error", 0)
    assert int(summary["critical_count"]) == expected_critical

    expected_changes_only = expected_status.get("Changes Needed / Contested", 0)
    expected_changes_plus_crit = expected_critical + expected_changes_only
    expected_non_verified = 1000 - expected_status.get("Verified / Low Risk", 0)
    expected_any_flag = sum(1 for s in studies if s["flag_count"] > 0)
    allowed_flagged = {
        expected_changes_only,
        expected_changes_plus_crit,
        expected_non_verified,
        expected_any_flag,
    }
    flagged_cnt = int(summary["flagged_changes_needed_count"])
    assert flagged_cnt in allowed_flagged and flagged_cnt > 0, (
        f"flagged_changes_needed_count={flagged_cnt} does not match expected sums "
        f"({sorted(allowed_flagged)})"
    )

    expected_verdicts = dict(Counter(r["verdict"] for r in reps))
    actual_verdicts = {k: int(v) for k, v in summary["verdict_counts"].items() if int(v) != 0}
    assert actual_verdicts == expected_verdicts
    assert sum(summary["verdict_counts"].values()) == 70

    assert dict(Counter(s["decade"] for s in studies)) == {
        k: int(v) for k, v in summary["decade_counts"].items() if int(v) != 0
    }
    assert dict(Counter(s["field"] for s in studies)) == {
        k: int(v) for k, v in summary["field_counts"].items() if int(v) != 0
    }

    expected_providers = Counter(p for r in reps for p in r["providers"])
    actual_providers = {k: int(v) for k, v in summary["provider_counts"].items() if int(v) != 0}
    assert actual_providers == dict(expected_providers)


@pytest.mark.tier3
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t3_xchk_05_audit_summary_vs_shards_exact_reconciliation(data_ctx: DataContext) -> None:
    """audit-summary.json counts and per-field/per-decade flag rates reconcile exactly with all 1,000 dossiers."""
    audit_summary = data_ctx.get_audit_summary()
    dossiers = list(data_ctx.get_all_dossiers_by_slug().values())

    total_flags = sum(len(d["flags"]) for d in dossiers)
    assert sum(audit_summary["flag_code_counts"].values()) == total_flags
    assert sum(audit_summary["pillar_counts"].values()) == total_flags
    assert sum(audit_summary["severity_counts"].values()) == total_flags

    # Recompute field & decade flag rates (supports dict/list shapes, rate/flag_rate, and 3 valid numerators)
    for dim, key_name in (("field", "field_flag_rates"), ("decade", "decade_flag_rates")):
        totals: Counter[str] = Counter()
        flagged_any: Counter[str] = Counter()
        flagged_non_info: Counter[str] = Counter()
        flagged_non_verified: Counter[str] = Counter()
        for d in dossiers:
            bucket = d[dim]
            totals[bucket] += 1
            if d["flag_count"] > 0:
                flagged_any[bucket] += 1
            if any(f.get("severity") != "INFO" for f in d["flags"]):
                flagged_non_info[bucket] += 1
            if d["audit_status"] != "Verified / Low Risk":
                flagged_non_verified[bucket] += 1

        reported = extract_flag_rate_map(audit_summary[key_name], dim)
        sample_vals = list(reported.values())
        scale = 100.0 if sample_vals and max(sample_vals) > 1.01 else 1.0
        tol = 0.15 if scale == 100.0 else 0.002

        for bucket in totals:
            assert bucket in reported, f"audit-summary.{key_name} missing bucket {bucket!r}"

        def _matches_counter(num_counter: Counter[str]) -> bool:
            return all(
                abs(reported[b] - (num_counter[b] / tot) * scale) <= tol
                for b, tot in totals.items()
            )

        assert (
            _matches_counter(flagged_any)
            or _matches_counter(flagged_non_info)
            or _matches_counter(flagged_non_verified)
        ), (
            f"audit-summary.{key_name} does not reconcile with shards under any valid flag-rate numerator "
            f"(flag_count>0, non-INFO flags, or audit_status!='Verified / Low Risk')"
        )


@pytest.mark.tier3
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t3_xchk_06_evolution_json_vs_replications_and_studies(data_ctx: DataContext) -> None:
    """evolution.json theme_scorecard, featured slugs, and small_multiples panel verdicts match studies & replications."""
    evo = data_ctx.get_evolution()
    reps_by_slug = {r["slug"]: r for r in data_ctx.get_replications_index()}
    studies_by_slug = {s["slug"]: s for s in data_ctx.get_studies_index()}

    assert sum(int(row["total"]) for row in evo["theme_scorecard"]) == 70
    for reg in evo["regimes"]:
        assert all(s in reps_by_slug for s in reg["featured_replication_slugs"])
        assert all(s in studies_by_slug for s in reg["featured_paper_slugs"])
    for b in evo["parallel_bands"]:
        assert b["linked_replication_slug"] in reps_by_slug
    for grp in evo["small_multiples"]:
        for pan in grp["panels"]:
            rslug = pan["linked_replication_slug"]
            assert rslug in reps_by_slug
            assert pan["verdict"] == reps_by_slug[rslug]["verdict"]


@pytest.mark.tier3
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t3_xchk_07_generated_vs_public_downloads_full_parity(data_ctx: DataContext) -> None:
    """1:1 row, key, audit_status, verdict, and estimate parity between data/generated/* and public/data/downloads/*."""
    idx_studies = data_ctx.get_studies_index()
    dl_corpus_json = data_ctx.get_public_corpus_records()
    _, dl_corpus_csv = data_ctx.get_download_csv("corpus-1000.csv")

    assert len(dl_corpus_json) == len(idx_studies) == len(dl_corpus_csv) == 1000
    for s_idx, s_json, s_csv in zip(idx_studies, dl_corpus_json, dl_corpus_csv):
        assert s_idx["slug"] == s_json["slug"] == s_csv["slug"]
        assert s_idx["doi"] == s_json["doi"] == s_csv["doi"]
        assert s_idx["audit_status"] == s_json["audit_status"] == s_csv["audit_status"]
        assert int(s_idx["flag_count"]) == int(s_json["flag_count"]) == int(s_csv["flag_count"])

    idx_reps = data_ctx.get_replications_index()
    dl_reps_json = data_ctx.get_public_replications()
    _, dl_reps_csv = data_ctx.get_download_csv("replications-70.csv")
    assert len(dl_reps_json) == len(idx_reps) == len(dl_reps_csv) == 70
    for r_idx, r_json, r_csv in zip(idx_reps, dl_reps_json, dl_reps_csv):
        assert r_idx["id"] == r_json["id"] == r_csv["id"]
        assert r_idx["slug"] == r_json["slug"] == r_csv["slug"]
        assert r_idx["verdict"] == r_json["verdict"] == r_csv["verdict"]
        assert abs(float(r_idx["modern_estimate"]) - float(r_csv["modern_estimate"])) <= 1e-3


# ===========================================================================
# Part 3B: All 5 Mandatory Browser Cross-Feature Pairwise Journeys (5 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.web
def test_t3_i1_homepage_spotlight_to_study_dossier_to_live_replication_consistency(
    desktop_page: MonitoredPage,
    e2e_config: E2EConfig,
    site_catalog: SiteCatalog,
    data_ctx: DataContext,
) -> None:
    """Journey 1: / spotlight flagged study -> /studies/[slug] -> linked /replications/[slug] with 100% DOI/title/verdict/citation parity."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/")
    desktop_page.assert_clean()

    # Discover all /studies/<slug> spotlight links on /
    home_study_hrefs: list[str] = desktop_page.page.evaluate(
        """() => Array.from(new Set(
            Array.from(document.querySelectorAll('main a[href^="/studies/"]'))
                .map((a) => a.getAttribute('href'))
                .filter((h) => h && h.length > '/studies/'.length)
        ))"""
    )
    assert home_study_hrefs, "No spotlight /studies/[slug] links found on /"

    # Prefer a homepage spotlight study that also links to a live replication (e.g. Reinhart-Rogoff REP-19)
    chosen_href = None
    for href in home_study_hrefs:
        slug = href.removeprefix("/studies/").split("?")[0].strip("/")
        st = site_catalog.studies_by_slug.get(slug)
        if st and st.get("replication_slug"):
            chosen_href = href
            break
    if chosen_href is None:
        chosen_href = home_study_hrefs[0]

    chosen_slug = chosen_href.removeprefix("/studies/").split("?")[0].strip("/")
    study = site_catalog.studies_by_slug[chosen_slug]

    # Click spotlight link -> /studies/[slug]
    desktop_page.page.locator(f'main a[href="{chosen_href}"]').first.click()
    desktop_page.page.wait_for_url(re.compile(rf"/studies/{re.escape(chosen_slug)}"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()

    study_h1 = desktop_page.page.locator("h1").first.inner_text().strip()
    study_main = desktop_page.page.locator("main").inner_text()
    assert normalize_token_overlap(study_h1, study["title"]) >= 0.7 or study["title"].lower() in study_h1.lower()
    assert str(study["doi"]).lower() in study_main.lower(), (
        f"/studies/{chosen_slug}: catalog DOI {study['doi']!r} not displayed"
    )
    cites_int = int(study["citations_openalex"])
    assert (f"{cites_int:,}" in study_main) or (str(cites_int) in study_main), (
        f"/studies/{chosen_slug}: citation count {cites_int:,} not displayed"
    )

    # If the spotlight wasn't replicated, jump via Reinhart-Rogoff study to test dossier -> replication link
    if not study.get("replication_slug"):
        study = site_catalog.study_for_rep("REP-19")
        chosen_slug = study["slug"]
        desktop_page.goto(f"{e2e_config.base_url}/studies/{chosen_slug}")
        desktop_page.assert_clean()
        study_main = desktop_page.page.locator("main").inner_text()

    rep_slug = str(study["replication_slug"])
    rep = site_catalog.reps_by_slug[rep_slug]
    assert rep["verdict"] in study_main, (
        f"/studies/{chosen_slug}: linked replication verdict {rep['verdict']!r} not displayed on study dossier"
    )

    rep_link = desktop_page.page.locator(f'main a[href="/replications/{rep_slug}"]').first
    assert rep_link.is_visible(), f"/studies/{chosen_slug} missing link to /replications/{rep_slug}"
    rep_link.click()
    desktop_page.page.wait_for_url(re.compile(rf"/replications/{re.escape(rep_slug)}"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()

    rep_main = desktop_page.page.locator("main").inner_text()
    assert rep["verdict"] in rep_main, f"/replications/{rep_slug}: verdict {rep['verdict']!r} missing"

    # Build valid anchor DOI set (study DOI, replication paper_doi, optional NBER WP DOI)
    valid_anchor_dois: set[str] = set()
    for raw_anchor in (study.get("doi"), rep.get("paper_doi")):
        if isinstance(raw_anchor, str) and raw_anchor.strip():
            norm = normalize_extracted_doi(raw_anchor) or raw_anchor.strip().lower()
            valid_anchor_dois.add(norm)
    nber_wp_id = study.get("nber_wp_id") or rep.get("nber_wp_id")
    dossier = data_ctx.get_all_dossiers_by_slug().get(chosen_slug) if data_ctx.has_local_data else None
    if dossier and not nber_wp_id:
        nber_wp_id = dossier.get("nber_wp_id")
    if isinstance(nber_wp_id, str) and nber_wp_id.strip():
        wp_norm = nber_wp_id.strip().lower()
        if wp_norm.startswith("10.3386/"):
            valid_anchor_dois.add(wp_norm)
        elif wp_norm.startswith("w"):
            valid_anchor_dois.add(f"10.3386/{wp_norm}")
        elif wp_norm.isdigit():
            valid_anchor_dois.add(f"10.3386/w{wp_norm}")

    critique_dois = collect_critique_dois_for_study(
        slug=chosen_slug,
        valid_anchor_dois=valid_anchor_dois,
        audit_flags=site_catalog.audit_flags,
        dossier=dossier,
    )

    doi_links: list[dict[str, str]] = desktop_page.page.evaluate(
        """() => Array.from(document.querySelectorAll('main a[href*="doi.org" i]'))
            .map((a) => ({
                href: a.getAttribute('href') || '',
                text: (a.innerText || a.textContent || '').trim(),
            }))"""
    )
    rendered_dois: set[str] = extract_dois_from_text(rep_main)
    for link in doi_links:
        href_dois = extract_dois_from_href(link["href"])
        rendered_dois |= href_dois
        link_text_dois = extract_dois_from_text(link["text"])
        if link_text_dois and href_dois:
            assert link_text_dois & href_dois, (
                f"Self-contradictory DOI link on /replications/{rep_slug}: "
                f"link text DOI(s) {sorted(link_text_dois)} != href DOI(s) {sorted(href_dois)} "
                f"(href={link['href']!r})"
            )

    non_critique_dois = rendered_dois - critique_dois
    if non_critique_dois:
        assert bool(non_critique_dois & valid_anchor_dois), (
            f"Cross-route DOI mismatch on /replications/{rep_slug}: rendered non-critique DOI(s) "
            f"{sorted(non_critique_dois)} contain no valid anchor DOI for /studies/{chosen_slug} "
            f"(expected one of {sorted(valid_anchor_dois)}; critique DOIs excluded={sorted(critique_dois)})"
        )

    has_back_link = desktop_page.page.locator(f'main a[href="/studies/{chosen_slug}"]').count() >= 1
    assert has_back_link, f"/replications/{rep_slug} missing back-link to /studies/{chosen_slug}"
    assert (
        normalize_token_overlap(rep_main, study["title"]) >= 0.6
        or study["authors_short"].split()[0].lower() in rep_main.lower()
    ), f"/replications/{rep_slug} does not attribute anchor paper {study['title']!r}"


@pytest.mark.tier3
@pytest.mark.web
def test_t3_i2_studies_filter_url_sync_reload_and_filtered_export_parity(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, tmp_path: Path
) -> None:
    """Journey 2: /studies multi-facet filter + sort -> URL sync -> reload & fresh tab persistence -> filtered export 1:1 row parity."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/studies")
    desktop_page.assert_clean()
    assert extract_ui_result_count(desktop_page.page) == 1000

    # Filter 1: Audit status = Changes Needed / Contested
    applied_audit = apply_semantic_filter(
        desktop_page.page,
        option_regex=r"changes\s+needed",
        facet_regex=r"audit|status",
    )
    assert applied_audit, "Could not locate/apply 'Changes Needed' audit filter on /studies"
    desktop_page.page.wait_for_timeout(300)
    n_after_audit = extract_ui_result_count(desktop_page.page)
    assert n_after_audit is not None and 1 <= n_after_audit < 1000, (
        f"Expected filtered count in [1, 999] after 'Changes Needed' filter, got {n_after_audit!r}"
    )

    # Filter 2: Pick the first non-empty field option that leaves >= 1 matching paper
    field_options = desktop_page.page.evaluate(
        """() => {
            const selects = Array.from(document.querySelectorAll('main select'));
            const fieldSel = selects.find((s) => /field|theme|discipline/i.test(
                (s.getAttribute('name') || '') + ' ' + (s.getAttribute('aria-label') || '') + ' ' +
                (s.labels && s.labels[0] ? s.labels[0].innerText : '')
            ));
            if (!fieldSel) return null;
            return {
                idx: selects.indexOf(fieldSel),
                options: Array.from(fieldSel.options).map((o) => ({ value: o.value, text: o.textContent || '' })),
            };
        }"""
    )
    if field_options:
        field_sel = desktop_page.page.locator("main select").nth(field_options["idx"])
        for opt in field_options["options"]:
            val = opt["value"].strip()
            if not val or val.lower() in {"all", ""}:
                continue
            field_sel.select_option(value=val)
            desktop_page.page.wait_for_timeout(250)
            c = extract_ui_result_count(desktop_page.page)
            if c is not None and c >= 1:
                break

    # Sort change
    apply_semantic_filter(
        desktop_page.page,
        option_regex=r"year|newest|oldest|citations",
        facet_regex=r"sort",
    )
    desktop_page.page.wait_for_timeout(300)

    n_ui = extract_ui_result_count(desktop_page.page)
    assert n_ui is not None and 1 <= n_ui < 1000, f"Unexpected final filtered count: {n_ui!r}"

    first_link = desktop_page.page.locator('main table a[href^="/studies/"], main a[href^="/studies/"]').first
    first_href = first_link.get_attribute("href")
    assert first_href and first_href.startswith("/studies/")
    first_slug = first_href.removeprefix("/studies/").split("?")[0].strip("/")

    filtered_url = desktop_page.page.url
    assert urlparse(filtered_url).query != "", (
        f"Filtered state was not synced to URL query string! URL={filtered_url!r}"
    )

    # Reload verbatim & assert exact state persistence
    desktop_page.page.reload(wait_until="networkidle")
    desktop_page.assert_clean()
    reloaded_count = extract_ui_result_count(desktop_page.page)
    reloaded_first = (
        desktop_page.page.locator('main table a[href^="/studies/"], main a[href^="/studies/"]')
        .first.get_attribute("href")
    )
    assert reloaded_count == n_ui, (
        f"URL reload lost filtered count: before={n_ui}, after_reload={reloaded_count}, url={filtered_url}"
    )
    assert reloaded_first == first_href, (
        f"URL reload changed first visible row: before={first_href}, after={reloaded_first}"
    )

    # Fresh tab opening the shared filtered URL
    fresh_page = desktop_page.page.context.new_page()
    try:
        fresh_page.goto(filtered_url, wait_until="networkidle")
        assert extract_ui_result_count(fresh_page) == n_ui, "Fresh tab did not restore filtered count from URL"
        fresh_first = (
            fresh_page.locator('main table a[href^="/studies/"], main a[href^="/studies/"]')
            .first.get_attribute("href")
        )
        assert fresh_first == first_href, "Fresh tab did not restore exact sort/filter order"
    finally:
        fresh_page.close()

    # Filtered CSV (or JSON) export 1:1 row parity
    csv_export_btn = (
        desktop_page.page.locator("main button, main a")
        .filter(has_text=re.compile(r"(export|download).*csv|csv.*(export|download)|\bcsv\b", re.I))
        .first
    )
    export_btn = csv_export_btn
    if csv_export_btn.count() == 0 or not csv_export_btn.is_visible():
        export_btn = (
            desktop_page.page.locator("main button, main a")
            .filter(
                has_text=re.compile(
                    r"(export|download).*(csv|json)|(csv|json).*(export|download)|\b(?:csv|json)\b",
                    re.I,
                )
            )
            .first
        )
    assert export_btn.is_visible(), "Missing filtered CSV/JSON export button on /studies"
    with desktop_page.page.expect_download() as dl_info:
        export_btn.click()
    download = dl_info.value
    dest = tmp_path / (download.suggested_filename or "filtered-studies.csv")
    download.save_as(str(dest))
    raw_export = dest.read_text(encoding="utf-8")

    if dest.suffix.lower() == ".json":
        rows = extract_record_list(json.loads(raw_export))
        assert len(rows) == n_ui, f"Filtered JSON export rows ({len(rows)}) != UI count ({n_ui})"
        assert any(r.get("slug") == first_slug for r in rows)
    else:
        rows = list(csv.DictReader(io.StringIO(raw_export)))
        assert len(rows) == n_ui, f"Filtered CSV export rows ({len(rows)}) != UI count ({n_ui})"
        assert any(
            (r.get("slug") == first_slug) or (first_slug in str(r.values())) for r in rows
        ), f"First visible study {first_slug!r} missing from filtered CSV export"


@pytest.mark.tier3
@pytest.mark.web
def test_t3_i3_quick_jump_cmd_k_study_and_replication_navigation_plus_escape(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Journey 3: Ctrl+K/Cmd+K opens cleanly (<=1000ms cold, <500ms warm), jumps to study & replication, Escape closes cleanly."""
    assert e2e_config.base_url
    rep19_study = site_catalog.study_for_rep("REP-19")
    rep10 = site_catalog.rep_by_id("REP-10")

    desktop_page.goto(f"{e2e_config.base_url}/")
    desktop_page.assert_clean()

    # 1. Cold first open Quick Jump (allow <=1000ms for next/dynamic chunk load over live HTTPS)
    dialog, cold_elapsed_ms = open_quick_jump(desktop_page.page, timeout_ms=1500)
    assert cold_elapsed_ms <= 1000.0, (
        f"Quick Jump cold open latency {cold_elapsed_ms:.1f}ms exceeded 1000ms budget"
    )
    q_input = dialog.locator("input").first
    q_input.wait_for(state="visible", timeout=1000)
    desktop_page.page.wait_for_function(
        """() => {
            const dlg = document.querySelector('[role="dialog"], dialog[open], [aria-modal="true"]');
            const inp = dlg ? dlg.querySelector('input') : null;
            return Boolean(inp && document.activeElement === inp);
        }""",
        timeout=300,
    )

    # Jump to a study dossier (Reinhart-Rogoff)
    query_study = rep19_study["authors_short"].split()[0].strip(",")
    q_input.fill(query_study)
    study_link_loc = dialog.locator('a[href^="/studies/"]')
    study_fallback_loc = dialog.locator('[role="option"], button, li').filter(
        has_text=re.compile(re.escape(query_study), re.I)
    )
    study_link_loc.or_(study_fallback_loc).first.wait_for(state="visible", timeout=2000)
    if study_link_loc.count() > 0:
        study_opt = study_link_loc.first
    else:
        title_opt = study_fallback_loc.filter(
            has_text=re.compile(re.escape(rep19_study["title"][:24]), re.I)
        )
        study_opt = title_opt.first if title_opt.count() > 0 else study_fallback_loc.first
    target_study_href = study_opt.get_attribute("href")
    study_opt.click()
    desktop_page.page.wait_for_url(re.compile(r"/studies/.+"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()
    if target_study_href:
        assert target_study_href in desktop_page.page.url

    # 2. Re-open Quick Jump & jump to a flagship replication (Phillips Curve / REP-10)
    dialog, _ = open_quick_jump(desktop_page.page, timeout_ms=1000)
    q_input = dialog.locator("input").first
    q_input.fill(rep10["id"])
    desktop_page.page.wait_for_timeout(200)
    rep_link_loc = dialog.locator('a[href^="/replications/"]')
    rep_fallback_loc = dialog.locator('[role="option"], button, li').filter(
        has_text=re.compile(re.escape(rep10["id"]), re.I)
    )
    if rep_link_loc.or_(rep_fallback_loc).count() == 0:
        q_input.fill("Phillips")
        desktop_page.page.wait_for_timeout(200)
        rep_fallback_loc = dialog.locator('[role="option"], button, li').filter(
            has_text=re.compile(r"phillips", re.I)
        )
    rep_link_loc.or_(rep_fallback_loc).first.wait_for(state="visible", timeout=2000)
    rep_opt = rep_link_loc.first if rep_link_loc.count() > 0 else rep_fallback_loc.first
    rep_opt.click()
    desktop_page.page.wait_for_url(re.compile(r"/replications/.+"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()

    # 3. Verify Escape closes cleanly AND warm same-page re-open meets <500ms budget with no focus trap
    dialog, _ = open_quick_jump(desktop_page.page, timeout_ms=1000)
    desktop_page.page.keyboard.press("Escape")
    desktop_page.page.wait_for_timeout(150)
    assert dialog.count() == 0 or not dialog.is_visible(), "Escape did not close Quick Jump modal"

    dialog, warm_elapsed_ms = open_quick_jump(desktop_page.page, timeout_ms=1000)
    assert warm_elapsed_ms < 500.0, (
        f"Quick Jump warm re-open latency {warm_elapsed_ms:.1f}ms exceeded 500ms budget"
    )
    desktop_page.page.keyboard.press("Escape")
    desktop_page.page.wait_for_timeout(200)
    assert dialog.count() == 0 or not dialog.is_visible(), "Escape did not close Quick Jump modal on warm re-open"

    # Verify Tab advances normally outside dialog (no focus trap)
    desktop_page.page.keyboard.press("Tab")
    desktop_page.page.keyboard.press("Tab")
    in_dialog = desktop_page.page.evaluate(
        """() => Boolean(document.activeElement && document.activeElement.closest('[role="dialog"], dialog'))"""
    )
    assert not in_dialog, "Focus remained trapped inside Quick Jump modal after Escape"
    desktop_page.assert_clean()


@pytest.mark.tier3
@pytest.mark.web
def test_t3_i4_audit_hub_blast_radius_and_counts_cross_checked_with_studies_and_download(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Journey 4: /audit counts & blast-radius cross-checked against /studies filtered counts & audit-flags.json."""
    assert e2e_config.base_url
    n_critical = len(site_catalog.studies_with_status("Retracted / Major Data Error"))
    n_changes = len(site_catalog.studies_with_status("Changes Needed / Contested"))
    n_flagged_total = len(site_catalog.flagged_study_slugs())
    assert n_flagged_total > 0

    # Visit /audit
    desktop_page.goto(f"{e2e_config.base_url}/audit")
    desktop_page.assert_clean()
    plates = check_svg_plates(desktop_page.page)
    assert not plates["nanViolations"] and len(plates["chartPlates"]) >= 1
    audit_main = desktop_page.page.locator("main").inner_text()

    # Check that ground-truth summary figures appear on /audit
    expected_nums = {
        f"{n_flagged_total:,}",
        str(n_flagged_total),
        f"{n_changes:,}",
        str(n_changes),
        f"{n_critical + n_changes:,}",
        str(n_critical + n_changes),
    }
    assert any(tok in audit_main for tok in expected_nums), (
        f"/audit summary missing expected flagged counts ({sorted(expected_nums)})"
    )

    # Cross-check exact filtered counts on /studies
    desktop_page.goto(f"{e2e_config.base_url}/studies")
    desktop_page.assert_clean()
    assert apply_semantic_filter(desktop_page.page, r"changes\s+needed", r"audit|status")
    desktop_page.page.wait_for_timeout(300)
    assert extract_ui_result_count(desktop_page.page) == n_changes, (
        f"/studies 'Changes Needed' count ({extract_ui_result_count(desktop_page.page)}) != corpus-1000.json ({n_changes})"
    )

    assert apply_semantic_filter(desktop_page.page, r"retracted|major\s+data\s+error|critical", r"audit|status")
    desktop_page.page.wait_for_timeout(300)
    assert extract_ui_result_count(desktop_page.page) == n_critical, (
        f"/studies 'Retracted / Major Data Error' count ({extract_ui_result_count(desktop_page.page)}) != corpus-1000.json ({n_critical})"
    )


@pytest.mark.tier3
@pytest.mark.web
def test_t3_i5_evolution_4_regimes_inline_citations_and_panel_links_resolve(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Journey 5: /evolution 4 regimes, inline [1] study links & panel replication links resolve HTTP 200 with matching titles & verdicts."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/evolution")
    desktop_page.assert_clean()

    evo_text = desktop_page.page.locator("main").inner_text()
    for pat in (r"pre-?1980", r"great\s+moderation", r"gfc|zlb", r"post-?covid|2020s"):
        assert re.search(pat, evo_text, re.I)

    plates = check_svg_plates(desktop_page.page)
    assert not plates["nanViolations"] and len(plates["chartPlates"]) >= 2
    defs = check_svg_defs_uniqueness(desktop_page.page)
    assert not defs["duplicates"] and not defs["danglingRefs"]

    links = desktop_page.page.evaluate(
        """() => {
            const studyHrefs = Array.from(new Set(
                Array.from(document.querySelectorAll('main a[href^="/studies/"]'))
                    .map((a) => a.getAttribute('href'))
                    .filter((h) => h && h.length > '/studies/'.length)
            ));
            const repHrefs = Array.from(new Set(
                Array.from(document.querySelectorAll('main a[href^="/replications/"]'))
                    .map((a) => a.getAttribute('href'))
                    .filter((h) => h && h.length > '/replications/'.length)
            ));
            return { studyHrefs, repHrefs };
        }"""
    )
    assert len(links["studyHrefs"]) >= 2, f"/evolution expected >= 2 study links, got {links['studyHrefs']}"
    assert len(links["repHrefs"]) >= 2, f"/evolution expected >= 2 replication links, got {links['repHrefs']}"

    for sh in links["studyHrefs"]:
        slug = sh.removeprefix("/studies/").split("?")[0].strip("/")
        assert slug in site_catalog.studies_by_slug, f"/evolution links to dead study slug {slug!r}"
    for rh in links["repHrefs"]:
        slug = rh.removeprefix("/replications/").split("?")[0].strip("/")
        assert slug in site_catalog.reps_by_slug, f"/evolution links to dead replication slug {slug!r}"

    # Navigate to 2 study dossiers and 2 replication pages
    for sh in links["studyHrefs"][:2]:
        slug = sh.removeprefix("/studies/").split("?")[0].strip("/")
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}{sh}")
        assert resp is not None and resp.status == 200
        desktop_page.assert_clean()
        h1 = desktop_page.page.locator("h1").first.inner_text()
        assert normalize_token_overlap(h1, site_catalog.studies_by_slug[slug]["title"]) >= 0.6

    for rh in links["repHrefs"][:2]:
        slug = rh.removeprefix("/replications/").split("?")[0].strip("/")
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}{rh}")
        assert resp is not None and resp.status == 200
        desktop_page.assert_clean()
        assert site_catalog.reps_by_slug[slug]["verdict"] in desktop_page.page.locator("main").inner_text()
