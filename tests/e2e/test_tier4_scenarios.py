"""Tier 4 — Real-World End-User Journeys, Landmark Data Cross-Checks & Live Vercel Production Scenarios (S1–S8)."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest

from conftest import DataContext, E2EConfig, SiteCatalog
from helpers import (
    AUDIT_PILLARS,
    CORE_STATIC_ROUTES,
    DOWNLOAD_ALL_FILENAMES,
    EPISTEMIC_TIERS,
    REPLICATION_VERDICT_SET,
    UNSUBSTANTIATED_FRAUD_RE,
    MonitoredPage,
    apply_semantic_filter,
    check_loaded_fonts,
    check_mobile_layout_and_targets,
    check_pure_white_plates_and_light_canvas,
    check_svg_defs_uniqueness,
    check_svg_plates,
    find_search_input,
    is_finite_number,
    parse_csv_strict,
    sha256_bytes,
)

AUTH_WALL_RE = re.compile(
    r"vercel authentication|authentication required|log in to vercel|sign in with vercel|sso login",
    re.IGNORECASE,
)
NEGATED_FRAUD_DISCLAIMER_RE = re.compile(
    r"(?i)\b(?:not|never|no|without|neither)\b"
    r"(?:(?!\b(?:but|however|yet|although|though)\b)[^.;\n]){0,100}"
    r"\b(?:fraud|fraudulent|fabricated data|made up data|faked data|academic misconduct|fabricated|made up|faked|misconduct)\b"
)
CITED_RETRACTION_REASON_RE = re.compile(
    r"(?im)"
    r"(?:"
    r"\b(?:cited(?:\s+(?:paper|work|study|reference|source))?|retracted(?:\s+(?:paper|work|study|reference|citation|article|publication))?|retraction(?:\s+watch)?|rw)"
    r"[^.\n]{0,60}?\breason(?:s)?\s*[:\-—]\s*[^.\n]{1,160}"
    r"|"
    r"\bretraction\s+watch(?:\s+(?:reason|reasons|notice|category|tag|tags))?\s*[:\-—]\s*[^.\n]{1,160}"
    r"|"
    r"\breason(?:s)?\s+for\s+retraction\s*[:\-—]\s*[^.\n]{1,160}"
    r"|"
    r"\b(?:cited\s+(?:paper|work|study|reference)|retracted\s+(?:reference|citation|paper|work|study))\b[^.\n]{0,50}?\bretracted\s+(?:for|due\s+to)\s+[^.\n]{1,160}"
    r"|"
    r"^\s*(?:rw\s+|retraction(?:\s+watch)?\s+)?reason(?:s)?\s*[:\-—]\s*[^.\n]{1,160}"
    r")"
)
SELF_ACCUSATION_GUARD_RE = re.compile(
    r"(?i)\b(?:this\s+(?:paper|study|article|work)(?:'s)?|the\s+authors?\s+of\s+this|authors?\s+(?:committed|fabricated|faked))\b"
)
_RW_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "reason",
        "rw_reason",
        "retraction_reason",
        "retraction_reasons",
        "reasons",
        "retracted_ref_title",
        "cited_title",
        "cited_paper_title",
        "retracted_title",
        "title",
    }
)


# ===========================================================================
# Part 4A: Landmark Empirical Data Cross-Checks (4 Tests — data_public)
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.data
@pytest.mark.data_public
def test_t4_data_01_reinhart_rogoff_rep19_end_to_end(data_ctx: DataContext) -> None:
    """Landmark 1: Reinhart & Rogoff (2010) REP-19 empirical replication & coding-error audit provenance."""
    reps = {r["id"]: r for r in data_ctx.get_public_replications()}
    papers = {p["slug"]: p for p in data_ctx.get_public_corpus_records()}
    rep19 = reps["REP-19"]

    assert re.search(r"reinhart|rogoff|debt", f"{rep19['title']} {rep19['paper_authors']} {rep19['paper_title']}", re.I)
    assert any(p in rep19["providers"] for p in ("IMF", "JST Macrohistory", "FRED"))
    assert rep19["verdict"] in {"Data Revised / Method Contested", "Refuted / Reversed"}
    assert is_finite_number(rep19["original_estimate"]) and is_finite_number(rep19["modern_estimate"])

    pslug = rep19["paper_slug"]
    assert pslug in papers
    paper = papers[pslug]
    assert int(paper["year"]) == 2010
    assert paper["audit_status"] in {
        "Retracted / Major Data Error",
        "Changes Needed / Contested",
    }

    if data_ctx.has_local_data:
        dossier = data_ctx.get_all_dossiers_by_slug()[pslug]
        codes = {f["code"] for f in dossier["flags"]}
        assert codes & {"DOCUMENTED_DATA_CODING_ERROR", "CONTESTED_REPLICATION_RECORD"}, (
            f"Reinhart-Rogoff dossier missing coding-error/contested flag: {sorted(codes)}"
        )
        critique_flags = [
            f for f in dossier["flags"] if f["code"] in {"DOCUMENTED_DATA_CODING_ERROR", "CONTESTED_REPLICATION_RECORD"}
        ]
        assert any(
            re.search(r"herndon|ash|pollin|coding|excel|spreadsheet", str(f.get("evidence")) + " " + f.get("summary", ""), re.I)
            for f in critique_flags
        ), "Reinhart-Rogoff coding-error flag missing Herndon-Ash-Pollin / coding error provenance"


@pytest.mark.tier4
@pytest.mark.data
@pytest.mark.data_public
def test_t4_data_02_monetary_inflation_triad_rep10_rep12_rep15(data_ctx: DataContext) -> None:
    """Landmark 2: Inflation & Monetary Policy triad (REP-10 Phillips, REP-12 Taylor, REP-15 Yield Curve)."""
    reps = {r["id"]: r for r in data_ctx.get_public_replications()}
    papers = {p["slug"]: p for p in data_ctx.get_public_corpus_records()}

    triad_slugs: set[str] = set()
    paper_slugs: set[str] = set()
    for rid in ("REP-10", "REP-12", "REP-15"):
        r = reps[rid]
        assert "FRED" in r["providers"], f"{rid} must include FRED provider"
        assert r["verdict"] in REPLICATION_VERDICT_SET
        assert is_finite_number(r["original_estimate"]) and is_finite_number(r["modern_estimate"])
        assert r["paper_slug"] in papers
        triad_slugs.add(r["slug"])
        paper_slugs.add(r["paper_slug"])

    assert len(paper_slugs) == 3, "REP-10, REP-12, REP-15 must link to 3 distinct anchor papers"

    if data_ctx.has_local_data:
        details = data_ctx.get_all_replication_details()
        for rid in ("REP-10", "REP-12", "REP-15"):
            det = details[reps[rid]["slug"]]
            assert sum(src["observation_count"] for src in det["data_sources"]) >= 50
        evo = data_ctx.get_evolution()
        evo_rep_refs: set[str] = set()
        for reg in evo["regimes"]:
            evo_rep_refs.update(reg["featured_replication_slugs"])
        for b in evo["parallel_bands"]:
            evo_rep_refs.add(b["linked_replication_slug"])
        for grp in evo["small_multiples"]:
            for pan in grp["panels"]:
                evo_rep_refs.add(pan["linked_replication_slug"])
        assert triad_slugs & evo_rep_refs, (
            "Expected at least one of REP-10/REP-12/REP-15 to be linked in evolution.json"
        )


@pytest.mark.tier4
@pytest.mark.data
@pytest.mark.data_public
def test_t4_data_03_asset_pricing_quartet_rep42_rep45_rep46_rep47(data_ctx: DataContext) -> None:
    """Landmark 3: Asset Pricing & Factor Decay quartet (REP-42, REP-45, REP-46, REP-47)."""
    reps = {r["id"]: r for r in data_ctx.get_public_replications()}
    papers = {p["slug"]: p for p in data_ctx.get_public_corpus_records()}
    valid_fin_providers = {"Ken French", "Shiller", "JST Macrohistory", "FRED"}

    for rid in ("REP-42", "REP-45", "REP-46", "REP-47"):
        r = reps[rid]
        assert set(r["providers"]) & valid_fin_providers, (
            f"{rid}: expected Ken French/Shiller/JST/FRED provider, got {r['providers']}"
        )
        assert r["verdict"] in REPLICATION_VERDICT_SET
        assert r["paper_slug"] in papers
        assert is_finite_number(r["original_estimate"]) and is_finite_number(r["modern_estimate"])

    if data_ctx.has_local_data:
        details = data_ctx.get_all_replication_details()
        for rid in ("REP-42", "REP-45", "REP-46", "REP-47"):
            det = details[reps[rid]["slug"]]
            total_obs = det["statistics"]["original"]["n_obs"] + det["statistics"]["modern"]["n_obs"]
            assert total_obs >= 50, f"{rid}: unexpectedly small observation count ({total_obs})"


@pytest.mark.tier4
@pytest.mark.data
@pytest.mark.data_public
def test_t4_data_04_inequality_labor_share_quartet_rep26_rep27_rep28_rep33(
    data_ctx: DataContext,
) -> None:
    """Landmark 4: Inequality & Labour Share quartet (REP-26 Kuznets, REP-27 Piketty, REP-28 KN, REP-33 SZ) + pre-1995 exemption."""
    reps = {r["id"]: r for r in data_ctx.get_public_replications()}
    papers = {p["slug"]: p for p in data_ctx.get_public_corpus_records()}
    valid_ineq_providers = {"OWID", "World Bank", "FRED", "JST Macrohistory", "IMF"}

    for rid in ("REP-26", "REP-27", "REP-28", "REP-33"):
        r = reps[rid]
        assert set(r["providers"]) & valid_ineq_providers, f"{rid}: unexpected providers {r['providers']}"
        assert r["verdict"] in REPLICATION_VERDICT_SET
        assert r["paper_slug"] in papers

    kuznets_slug = reps["REP-26"]["paper_slug"]
    kuznets = papers[kuznets_slug]
    assert int(kuznets["year"]) < 1995, f"REP-26 anchor paper expected pre-1995 Kuznets (1955), got year={kuznets['year']}"

    if data_ctx.has_local_data:
        d = data_ctx.get_all_dossiers_by_slug()[kuznets_slug]
        assert d["reference_audit"]["age_adjusted_exempt"] is True
        assert "LOW_REFERENCE_RESOLUTION" not in d["flag_codes"]


# ===========================================================================
# Part 4B: All 8 Mandatory Real-World End-User & Live Production Scenarios (S1–S8)
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s1_policy_economist_reinhart_rogoff_end_to_end(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog, tmp_path: Path
) -> None:
    """S1: Policy Economist audits Reinhart & Rogoff (2010) end-to-end (/studies -> dossier -> REP-19 -> CSV export)."""
    assert e2e_config.base_url
    rep19 = site_catalog.rep_by_id("REP-19")
    rr_study = site_catalog.study_for_rep("REP-19")

    # 1. Start at /studies and search Reinhart
    desktop_page.goto(f"{e2e_config.base_url}/studies")
    desktop_page.assert_clean()
    search = find_search_input(desktop_page.page)
    search.fill("Reinhart")

    rr_link = desktop_page.page.locator(f'main a[href="/studies/{rr_study["slug"]}"]').first
    rr_link.wait_for(state="visible", timeout=3000)
    assert rr_link.is_visible(), f"Reinhart-Rogoff study link (/studies/{rr_study['slug']}) not found via search"
    rr_link.click()
    desktop_page.page.wait_for_url(re.compile(rf"/studies/{re.escape(rr_study['slug'])}"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()

    # 2. Verify coding-error provenance & Herndon-Ash-Pollin critique evidence on dossier
    dossier_text = desktop_page.page.locator("main").inner_text()
    assert str(rr_study["doi"]).lower() in dossier_text.lower()
    assert re.search(
        r"herndon|ash|pollin|coding\s+error|spreadsheet|DOCUMENTED_DATA_CODING_ERROR|CONTESTED_REPLICATION_RECORD",
        dossier_text,
        re.I,
    ), "Reinhart-Rogoff dossier missing Herndon-Ash-Pollin / coding error audit evidence"

    # 3. Navigate to linked REP-19 live replication plate
    rep_link = desktop_page.page.locator(f'main a[href="/replications/{rep19["slug"]}"]').first
    assert rep_link.is_visible(), f"Reinhart-Rogoff dossier missing link to /replications/{rep19['slug']}"
    rep_link.click()
    desktop_page.page.wait_for_url(re.compile(rf"/replications/{re.escape(rep19['slug'])}"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()

    rep_text = desktop_page.page.locator("main").inner_text()
    assert rep19["verdict"] in rep_text
    assert any(p in rep_text for p in ("IMF", "JST", "FRED"))
    plates = check_svg_plates(desktop_page.page)
    assert not plates["nanViolations"] and len(plates["chartPlates"]) >= 1
    assert not check_pure_white_plates_and_light_canvas(desktop_page.page)["nonWhitePlates"]

    # 4. Trigger replication series CSV/JSON export
    export_btn = (
        desktop_page.page.locator("main button, main a")
        .filter(has_text=re.compile(r"(export|download).*(csv|json)|\bcsv\b", re.I))
        .first
    )
    assert export_btn.is_visible(), "REP-19 missing series CSV/JSON export control"
    with desktop_page.page.expect_download() as dl_info:
        export_btn.click()
    dest = tmp_path / (dl_info.value.suggested_filename or "rep-19-export.csv")
    dl_info.value.save_as(str(dest))
    assert dest.stat().st_size > 20, "REP-19 exported file is empty"


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s2_macro_strategist_inflation_monetary_triad(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """S2: Macro Strategist tracks inflation & monetary policy across /evolution -> REP-10, REP-12, REP-15."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/evolution")
    desktop_page.assert_clean()
    assert re.search(r"inflation|monetary|phillips|taylor|yield", desktop_page.page.locator("main").inner_text(), re.I)

    for rid in ("REP-10", "REP-12", "REP-15"):
        rep = site_catalog.rep_by_id(rid)
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}/replications/{rep['slug']}")
        assert resp is not None and resp.status == 200
        desktop_page.assert_clean()

        main_text = desktop_page.page.locator("main").inner_text()
        assert rep["verdict"] in main_text
        assert "FRED" in main_text
        assert desktop_page.page.locator('main a[href^="https://"]').count() >= 1
        plates = check_svg_plates(desktop_page.page)
        assert not plates["nanViolations"] and len(plates["chartPlates"]) >= 1


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s3_quant_researcher_asset_pricing_factor_decay(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """S3: Quant Researcher audits Fama-French (REP-45, REP-47), Momentum (REP-46), and Equity Premium (REP-42)."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/replications")
    desktop_page.assert_clean()

    for rid in ("REP-42", "REP-45", "REP-46", "REP-47"):
        rep = site_catalog.rep_by_id(rid)
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}/replications/{rep['slug']}")
        assert resp is not None and resp.status == 200
        desktop_page.assert_clean()
        main_text = desktop_page.page.locator("main").inner_text()
        assert rep["verdict"] in main_text
        assert any(p in main_text for p in ("Ken French", "Shiller", "JST", "FRED"))
        plates = check_svg_plates(desktop_page.page)
        assert not plates["nanViolations"] and len(plates["chartPlates"]) >= 1


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s4_policy_analyst_inequality_and_kuznets_exemption(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """S4: Policy Analyst examines global inequality (REP-26, REP-27, REP-28, REP-33) & verifies Kuznets pre-1995 exemption."""
    assert e2e_config.base_url
    for rid in ("REP-26", "REP-27", "REP-28", "REP-33"):
        rep = site_catalog.rep_by_id(rid)
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}/replications/{rep['slug']}")
        assert resp is not None and resp.status == 200
        desktop_page.assert_clean()
        main_text = desktop_page.page.locator("main").inner_text()
        assert rep["verdict"] in main_text
        assert any(p in main_text for p in ("OWID", "World Bank", "FRED", "JST", "IMF"))
        assert not check_svg_plates(desktop_page.page)["nanViolations"]

    # Follow back-link from REP-26 (Kuznets 1955) to study dossier & verify no LOW_REFERENCE_RESOLUTION penalty
    kuznets_rep = site_catalog.rep_by_id("REP-26")
    kuznets_study = site_catalog.study_for_rep("REP-26")
    desktop_page.reset()
    desktop_page.goto(f"{e2e_config.base_url}/replications/{kuznets_rep['slug']}")
    back_link = desktop_page.page.locator(f'main a[href="/studies/{kuznets_study["slug"]}"]').first
    assert back_link.is_visible()
    back_link.click()
    desktop_page.page.wait_for_url(re.compile(rf"/studies/{re.escape(kuznets_study['slug'])}"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()

    kuznets_text = desktop_page.page.locator("main").inner_text()
    assert str(kuznets_study["doi"]).lower() in kuznets_text.lower()
    assert "LOW_REFERENCE_RESOLUTION" not in kuznets_text, (
        "Pre-1995 classic Kuznets (1955) must never display a LOW_REFERENCE_RESOLUTION penalty"
    )


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s5_research_integrity_reviewer_audit_blast_radius(
    desktop_page: MonitoredPage,
    e2e_config: E2EConfig,
    site_catalog: SiteCatalog,
    data_ctx: DataContext,
) -> None:
    """S5: Research Integrity Reviewer inspects /audit blast-radius, severity filters, epistemic tiers, and zero unsubstantiated fraud."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/audit")
    desktop_page.assert_clean()

    plates = check_svg_plates(desktop_page.page)
    assert not plates["nanViolations"] and len(plates["chartPlates"]) >= 1
    assert not check_svg_defs_uniqueness(desktop_page.page)["duplicates"]
    assert not check_pure_white_plates_and_light_canvas(desktop_page.page)["nonWhitePlates"]

    apply_semantic_filter(desktop_page.page, r"critical|high", r"severity")
    desktop_page.page.wait_for_timeout(250)
    desktop_page.assert_clean()

    audit_text = desktop_page.page.locator("main").inner_text()
    assert re.search(
        r"Official Retraction|Published Peer-Reviewed Critique|Automated Bibliographic|Methodological Risk|Live Empirical",
        audit_text,
        re.I,
    )
    # Every flagged item card/row should expose primary-source evidence/links; no blanket unsubstantiated fraud allegations
    study_link = desktop_page.page.locator('main a[href^="/studies/"]').first
    assert study_link.is_visible(), "/audit missing clickable link to flagged study dossier"
    href = study_link.get_attribute("href")
    study_link.click()
    desktop_page.page.wait_for_url(re.compile(r"/studies/.+"))
    desktop_page.page.wait_for_load_state("networkidle")
    desktop_page.assert_clean()

    assert desktop_page.page.locator('main a[href^="https://"]').count() >= 1, (
        f"{href}: flagged study dossier missing primary-source https:// provenance link"
    )

    chosen_slug = urlparse(desktop_page.page.url).path.removeprefix("/studies/").strip("/")
    study = site_catalog.studies_by_slug.get(chosen_slug) or {}
    dossier = data_ctx.get_all_dossiers_by_slug().get(chosen_slug) if data_ctx.has_local_data else None

    public_flag_objs: list[dict[str, Any]] = []
    public_flag_codes: set[str] = set()
    for row in site_catalog.audit_flags:
        if not isinstance(row, dict):
            continue
        rslug = row.get("paper_slug") or row.get("slug")
        if rslug != chosen_slug:
            continue
        for c in row.get("flag_codes") or []:
            if c:
                public_flag_codes.add(str(c))
        if isinstance(row.get("flags"), list):
            for fl in row["flags"]:
                if isinstance(fl, dict):
                    public_flag_objs.append(fl)
                    c = fl.get("code") or fl.get("flag_code")
                    if c:
                        public_flag_codes.add(str(c))
        else:
            public_flag_objs.append(row)
            c = row.get("code") or row.get("flag_code")
            if c:
                public_flag_codes.add(str(c))

    is_retracted = (
        bool(study.get("has_retraction"))
        or ("DIRECT_RETRACTION" in (study.get("flag_codes") or []))
        or ("DIRECT_RETRACTION" in public_flag_codes)
    )
    if dossier:
        is_retracted = is_retracted or bool(dossier.get("has_retraction")) or any(
            fl.get("code") == "DIRECT_RETRACTION" for fl in (dossier.get("flags") or [])
        )

    if not is_retracted:
        paper_title = str(study.get("title") or (dossier or {}).get("title") or "").strip()

        def _strip_cited_rw_clause(text: str) -> str:
            return CITED_RETRACTION_REASON_RE.sub(
                lambda m: m.group(0) if SELF_ACCUSATION_GUARD_RE.search(m.group(0)) else "",
                text,
            )

        # 1. Inspect the non-retracted paper's actual audit flag data (local dossier + public audit-flags)
        if dossier:
            for idx, fl in enumerate(dossier.get("flags") or []):
                fcode = str(fl.get("code") or "")
                if fcode == "DIRECT_RETRACTION":
                    continue
                for txt_key in ("title", "summary", "recommended_change"):
                    cleaned = NEGATED_FRAUD_DISCLAIMER_RE.sub("", str(fl.get(txt_key) or ""))
                    if paper_title:
                        cleaned = re.sub(re.escape(paper_title), "", cleaned, flags=re.I)
                    if fcode == "CITES_RETRACTED_WORK":
                        cleaned = _strip_cited_rw_clause(cleaned)
                    assert not UNSUBSTANTIATED_FRAUD_RE.search(cleaned), (
                        f"{href}: unsubstantiated fraud wording in dossier.flags[{idx}].{txt_key}: {fl.get(txt_key)!r}"
                    )

        for fl in public_flag_objs:
            fcode = str(fl.get("code") or fl.get("flag_code") or "")
            if fcode == "DIRECT_RETRACTION":
                continue
            for txt_key in ("title", "summary", "recommended_change"):
                if txt_key == "title" and not fcode:
                    continue
                cleaned = NEGATED_FRAUD_DISCLAIMER_RE.sub("", str(fl.get(txt_key) or ""))
                if paper_title:
                    cleaned = re.sub(re.escape(paper_title), "", cleaned, flags=re.I)
                if fcode == "CITES_RETRACTED_WORK":
                    cleaned = _strip_cited_rw_clause(cleaned)
                assert not UNSUBSTANTIATED_FRAUD_RE.search(cleaned), (
                    f"{href}: unsubstantiated fraud wording in audit-flags.{txt_key}: {fl.get(txt_key)!r}"
                )

        # 2. Collect non-retracted codes, flag titles & cited-retracted-reference snippets (local + live parity)
        non_retract_codes_set: set[str] = {
            str(c) for c in (study.get("flag_codes") or []) if c and str(c) != "DIRECT_RETRACTION"
        }
        non_retract_codes_set.update(c for c in public_flag_codes if c != "DIRECT_RETRACTION")
        if dossier:
            for fl in dossier.get("flags") or []:
                c = fl.get("code")
                if c and str(c) != "DIRECT_RETRACTION":
                    non_retract_codes_set.add(str(c))
        non_retract_codes = sorted(non_retract_codes_set)

        non_retract_titles_set: set[str] = set()
        retracted_ref_snippets: list[str] = []

        def _collect_rw_snippets(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if str(k).lower() in _RW_EVIDENCE_KEYS:
                        if isinstance(v, str) and v.strip():
                            retracted_ref_snippets.append(v.strip())
                        elif isinstance(v, list):
                            for item in v:
                                if isinstance(item, str) and item.strip():
                                    retracted_ref_snippets.append(item.strip())
                    elif isinstance(v, (dict, list)):
                        _collect_rw_snippets(v)
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, (dict, list)):
                        _collect_rw_snippets(item)

        if dossier:
            for rr in (dossier.get("reference_audit") or {}).get("retracted_references") or []:
                if isinstance(rr, dict):
                    for k in ("reason", "title"):
                        v = str(rr.get(k) or "").strip()
                        if v:
                            retracted_ref_snippets.append(v)

        for fl in list((dossier.get("flags") or []) if dossier else []) + public_flag_objs:
            if not isinstance(fl, dict):
                continue
            fcode = str(fl.get("code") or fl.get("flag_code") or "")
            if fcode == "DIRECT_RETRACTION":
                continue
            if fcode:
                ftitle = str(fl.get("title") or fl.get("flag_title") or "").strip()
                if len(ftitle) >= 8 and ftitle.lower() != paper_title.lower():
                    non_retract_titles_set.add(ftitle)
            if fcode == "CITES_RETRACTED_WORK" or (
                not fcode and "CITES_RETRACTED_WORK" in (fl.get("flag_codes") or [])
            ):
                _collect_rw_snippets(fl.get("evidence"))

        has_cites_retracted = (
            "CITES_RETRACTED_WORK" in non_retract_codes_set
            or int(study.get("cites_retracted_count") or 0) > 0
            or bool(retracted_ref_snippets)
        )
        epistemic_labels = list(
            dict.fromkeys(
                list(EPISTEMIC_TIERS)
                + [
                    "Official Retraction / Publisher Notice",
                    "Published Peer-Reviewed Critique",
                    "Automated Bibliographic",
                    "Evidence-Grounded Methodological Risk",
                    "Live Empirical Replication",
                ]
            )
        )

        # 3. Inspect rendered flag rows/items/articles/dl/details & compact Tailwind/React <div> cards
        rendered_flag_blocks: list[dict[str, Any]] = desktop_page.page.evaluate(
            """(params) => {
                const { codes, humanCodes, flagTitles, epistemicLabels, pillars } = params;
                const lcCodes = codes.map((c) => c.toLowerCase());
                const lcHuman = humanCodes.map((c) => c.toLowerCase());
                const lcTitles = flagTitles.map((t) => t.toLowerCase());
                const lcTiers = epistemicLabels.map((t) => t.toLowerCase());
                const lcPillars = pillars.map((p) => p.toLowerCase());
                const stripTokens = [...lcCodes, ...lcHuman, ...lcTitles, ...lcTiers, ...lcPillars]
                    .filter((s) => s && s.length >= 4)
                    .sort((a, b) => b.length - a.length);

                const SECTION_HEADING_RE = /^\\s*(?:abstract|what the study says|study breakdown|bibliographic provenance|reference integrity|audit evidence|audit flags|citation export|bibtex|linked live(?:\\s+empirical)?\\s+replication)\\b/i;
                const CARD_CLASS_RE = /\\bflag[-_]?(?:card|item|row)\\b/i;

                function matchesMarker(el, txt) {
                    const low = txt.toLowerCase();
                    const dataCode = (el.getAttribute('data-flag-code') || '').trim();
                    if (dataCode && lcCodes.includes(dataCode.toLowerCase())) return true;
                    if (codes.some((c) => txt.includes(c))) return true;
                    if (lcHuman.some((h) => h.length >= 10 && low.includes(h))) return true;
                    if (lcTitles.some((t) => t.length >= 8 && low.includes(t))) return true;
                    if (lcTiers.some((tier) => low.includes(tier))) return true;
                    return false;
                }

                function textOutsideMarkers(txt) {
                    let rem = txt.toLowerCase();
                    for (const s of stripTokens) {
                        rem = rem.split(s).join(' ');
                    }
                    rem = rem.replace(/\\b(?:critical|high|medium|low|info|pillar|severity|epistemic\\s+tier|tier|code|flag|coding\\s+error|reference\\s+check|divergence|publisher\\s+notice)\\b/gi, ' ');
                    rem = rem.replace(/[^a-z0-9]+/gi, ' ').trim();
                    return rem;
                }

                function hasBodyProse(el, txt) {
                    if (el.querySelector('p') !== null) return true;
                    return textOutsideMarkers(txt).length >= 8;
                }

                function hasExcludedStructure(el, isSemanticItem) {
                    if (el.querySelector('h1, section, nav, footer')) return true;
                    if (!isSemanticItem && el.querySelector('table, article')) return true;
                    if (el.closest('[class*="abstract" i], [data-section="abstract"]')) return true;
                    if (el.querySelector('[class*="abstract" i], [data-section="abstract"]')) return true;
                    if (el.querySelectorAll('h2').length >= 2) return true;
                    for (const h of el.querySelectorAll('h2, h3, h4')) {
                        if (SECTION_HEADING_RE.test((h.innerText || '').trim())) return true;
                    }
                    for (const p of el.querySelectorAll('pre')) {
                        if (/@(?:article|book|incollection|inproceedings|unpublished|techreport|misc)\\s*\\{/i.test(p.innerText || '')) {
                            return true;
                        }
                    }
                    return false;
                }

                const MAX_CARD_CHARS = 2500;
                const pass1Semantic = [];
                const pass1CardDivs = [];

                for (const el of document.querySelectorAll('main table tbody tr, main [role="row"], main li, main article, main details, main dl')) {
                    const txt = (el.innerText || '').trim();
                    if (!txt || txt.length > MAX_CARD_CHARS) continue;
                    if (hasExcludedStructure(el, true)) continue;
                    if (matchesMarker(el, txt)) pass1Semantic.push(el);
                }

                for (const el of document.querySelectorAll('main div')) {
                    const cls = typeof el.className === 'string' ? el.className : '';
                    const isExplicitCard = el.hasAttribute('data-flag-code') || el.hasAttribute('data-flag') || CARD_CLASS_RE.test(cls);
                    if (!isExplicitCard) continue;
                    const txt = (el.innerText || '').trim();
                    if (!txt || txt.length > MAX_CARD_CHARS) continue;
                    if (hasExcludedStructure(el, false)) continue;
                    if (pass1Semantic.some((m) => el.contains(m) || m.contains(el))) continue;
                    if (matchesMarker(el, txt) && hasBodyProse(el, txt)) pass1CardDivs.push(el);
                }

                const pass1All = [...pass1Semantic, ...pass1CardDivs];
                const divCandidates = [];
                for (const el of document.querySelectorAll('main div')) {
                    if (pass1All.includes(el)) continue;
                    if (pass1All.some((m) => el.contains(m) || m.contains(el))) continue;
                    const txt = (el.innerText || '').trim();
                    if (!txt || txt.length > MAX_CARD_CHARS) continue;
                    if (hasExcludedStructure(el, false)) continue;
                    if (matchesMarker(el, txt)) {
                        divCandidates.push({
                            el,
                            txt,
                            hasBody: hasBodyProse(el, txt),
                            hasP: el.querySelector('p') !== null,
                        });
                    }
                }

                const pass2Kept = [];
                for (const cand of divCandidates) {
                    const hasCompleteChildCard = divCandidates.some(
                        (other) =>
                            other.el !== cand.el &&
                            cand.el.contains(other.el) &&
                            other.hasBody &&
                            (other.hasP || !cand.hasP)
                    );
                    if (!hasCompleteChildCard) pass2Kept.push(cand.el);
                }

                const allEls = [...pass1All, ...pass2Kept];
                const seen = new Set();
                const out = [];
                for (const el of allEls) {
                    const txt = (el.innerText || '').trim();
                    if (!txt || seen.has(txt)) continue;
                    seen.add(txt);
                    const low = txt.toLowerCase();
                    const dataCode = (el.getAttribute('data-flag-code') || '').trim().toUpperCase();
                    const isCitesRetracted =
                        dataCode === 'CITES_RETRACTED_WORK' ||
                        txt.includes('CITES_RETRACTED_WORK') ||
                        low.includes('cites retracted work') ||
                        /\\b(?:cit(?:es?|ing|ation(?:\\s+to)?)|references?)\\b[^.\\n]{0,40}\\bretracted\\b/i.test(txt) ||
                        /\\bretracted\\s+(?:reference|citation|study|paper|work|article|publication)\\b/i.test(txt) ||
                        /\\bretraction\\s+watch\\b/i.test(txt);
                    out.push({ text: txt, isCitesRetracted });
                }
                return out;
            }""",
            {
                "codes": non_retract_codes,
                "humanCodes": [c.replace("_", " ") for c in non_retract_codes],
                "flagTitles": sorted(non_retract_titles_set),
                "epistemicLabels": epistemic_labels,
                "pillars": list(AUDIT_PILLARS),
            },
        )

        sorted_snippets = sorted(set(retracted_ref_snippets), key=len, reverse=True)
        for blk_obj in rendered_flag_blocks:
            blk = str(blk_obj["text"])
            is_cr_blk = bool(blk_obj["isCitesRetracted"])
            cleaned = NEGATED_FRAUD_DISCLAIMER_RE.sub("", blk)
            if paper_title:
                cleaned = re.sub(re.escape(paper_title), "", cleaned, flags=re.I)
            if has_cites_retracted and is_cr_blk:
                for snippet in sorted_snippets:
                    if len(snippet) >= 8:
                        cleaned = re.sub(re.escape(snippet), "", cleaned, flags=re.I)
                    elif len(snippet) >= 4:
                        cleaned = re.sub(
                            r"([:\-—(|]\s*)" + re.escape(snippet) + r"\b",
                            r"\1",
                            cleaned,
                            flags=re.I,
                        )
                cleaned = _strip_cited_rw_clause(cleaned)
            assert not UNSUBSTANTIATED_FRAUD_RE.search(cleaned), (
                f"{href}: unsubstantiated fraud wording found in rendered flag card on non-retracted dossier: {blk!r}"
            )


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s6_data_journalist_methodology_bulk_downloads(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, http_client: httpx.Client
) -> None:
    """S6: Data Journalist visits /methodology and downloads corpus-1000.csv, audit-flags.csv, replications-70.csv."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/methodology")
    desktop_page.assert_clean()

    main_text = desktop_page.page.locator("main").inner_text()
    for prov in ("FRED", "World Bank", "IMF", "BIS", "OWID"):
        assert prov in main_text, f"/methodology missing provider provenance {prov!r}"

    expected_csvs = {
        "corpus-1000.csv": 1000,
        "audit-flags.csv": None,
        "replications-70.csv": 70,
    }
    for fname, exact_count in expected_csvs.items():
        link = desktop_page.page.locator(f'main a[href*="/data/downloads/{fname}"]').first
        assert link.is_visible(), f"/methodology missing visible download link for {fname}"
        href = link.get_attribute("href")
        assert href
        full_url = href if href.startswith("http") else f"{e2e_config.base_url}{href}"
        resp = http_client.get(full_url)
        assert resp.status_code == 200, f"Download link {full_url} returned HTTP {resp.status_code}"
        headers, rows = parse_csv_strict(resp.content, source=full_url)
        assert len(headers) >= 4
        if exact_count is not None:
            assert len(rows) == exact_count, f"{fname}: expected {exact_count} rows, got {len(rows)}"
        else:
            assert len(rows) >= 1, f"{fname}: expected >= 1 audit flag row"


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s7_mobile_reader_375x812_six_routes_and_dossier(
    mobile_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """S7: Mobile reader (375x812) navigates all 6 primary routes via mobile nav + opens 1 study dossier cleanly."""
    assert e2e_config.base_url
    mobile_page.goto(f"{e2e_config.base_url}/")
    mobile_page.assert_clean()

    for route in CORE_STATIC_ROUTES:
        if route != "/":
            nav_link = mobile_page.page.locator(f'nav a[href="{route}"], header a[href="{route}"]').first
            if nav_link.count() > 0 and nav_link.is_visible():
                nav_link.click()
                mobile_page.page.wait_for_url(re.compile(rf"{re.escape(route)}(?:$|\?)"))
                mobile_page.page.wait_for_load_state("networkidle")
            else:
                mobile_page.goto(f"{e2e_config.base_url}{route}")
        mobile_page.assert_clean()
        res = check_mobile_layout_and_targets(mobile_page.page, check_inputs=(route in {"/studies", "/audit", "/replications"}))
        assert res["overflowPx"] <= 1, f"Mobile S7 overflow on {route}: {res['overflowPx']}px"
        assert not res["smallNavTargets"], f"Mobile S7 small nav targets on {route}: {res['smallNavTargets']}"
        assert not res["h1Overflow"], f"Mobile S7 clipped <h1> on {route}"
        assert not check_svg_plates(mobile_page.page)["nanViolations"]

    # Open 1 study dossier on mobile
    slug = site_catalog.sample_study_slugs()[0]
    mobile_page.reset()
    resp = mobile_page.goto(f"{e2e_config.base_url}/studies/{slug}")
    assert resp is not None and resp.status == 200
    mobile_page.assert_clean()
    dossier_res = check_mobile_layout_and_targets(mobile_page.page, check_inputs=False)
    assert dossier_res["overflowPx"] <= 1, f"Mobile S7 overflow on /studies/{slug}: {dossier_res['overflowPx']}px"


@pytest.mark.tier4
@pytest.mark.web
def test_t4_s8_live_vercel_production_smoke_and_cache_headers(
    desktop_page: MonitoredPage,
    http_client_no_redirect: httpx.Client,
    e2e_config: E2EConfig,
    site_catalog: SiteCatalog,
) -> None:
    """S8: Production Deployment Smoke & Vercel CDN Cache-Header Check (always executes; enforces TLS/x-vercel-cache on live URLs)."""
    assert e2e_config.base_url
    study_slug = site_catalog.sample_study_slugs()[0]
    rep_slug = site_catalog.sample_replication_slugs()[0]
    all_routes = list(CORE_STATIC_ROUTES) + [f"/studies/{study_slug}", f"/replications/{rep_slug}"]

    # 1. HTTP 200 across all 8 route types, zero auth/SSO walls, valid HTML headers
    for route in all_routes:
        resp = http_client_no_redirect.get(f"{e2e_config.base_url}{route}")
        assert resp.status_code == 200, (
            f"S8 route {route} returned HTTP {resp.status_code} (location={resp.headers.get('location')!r})"
        )
        ctype = (resp.headers.get("content-type") or "").lower()
        assert "text/html" in ctype, f"S8 route {route} expected text/html, got {ctype!r}"
        body = resp.text
        assert not AUTH_WALL_RE.search(body[:8000]), f"S8 route {route} blocked behind auth/SSO wall"
        assert 'lang="en-gb"' in body[:1000].lower(), f"S8 route {route} missing <html lang='en-GB'>"

    # 2. HTTP 200 + Cache-Control + valid non-empty bodies on all 7 /data/downloads/* files
    for fname in DOWNLOAD_ALL_FILENAMES:
        resp = http_client_no_redirect.get(f"{e2e_config.base_url}/data/downloads/{fname}")
        assert resp.status_code == 200, f"S8 download {fname} returned HTTP {resp.status_code}"
        assert len(resp.content) > 50
        cc = (resp.headers.get("cache-control") or "").lower()
        assert cc, f"S8 download {fname} missing Cache-Control header"
        ages = [int(v) for v in re.findall(r"(?:^|[,\s])(?:s-maxage|max-age)=(\d+)", cc)]
        assert any(a > 0 for a in ages), (
            f"S8 download {fname} Cache-Control missing positive max-age or s-maxage: {cc!r}"
        )

    # 3. Live Playwright smoke render on / and /replications/[slug]
    for route in ("/", f"/replications/{rep_slug}"):
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}{route}")
        assert resp is not None and resp.status == 200
        desktop_page.assert_clean()
        plates = check_svg_plates(desktop_page.page)
        assert not plates["nanViolations"] and len(plates["chartPlates"]) >= 1
        fonts = check_loaded_fonts(desktop_page.page)
        assert any(re.search(r"eb[_\s-]?garamond", f, re.I) for f in fonts["loadedFaces"])

    # 4. Strict Live Vercel Production Checks (auto-enabled on live HTTPS or --require-live-vercel)
    if e2e_config.is_live_https or e2e_config.require_live_vercel:
        assert e2e_config.base_url.startswith("https://"), (
            f"Live Vercel check requires https:// URL, got {e2e_config.base_url!r}"
        )
        warm_cache_valid = {"PRERENDER", "HIT", "STALE", "REVALIDATED"}
        first_cache_valid = warm_cache_valid | {"MISS"}
        for check_path in ("/", "/methodology", "/data/downloads/manifest.json"):
            r1 = http_client_no_redirect.get(f"{e2e_config.base_url}{check_path}")
            assert r1.status_code == 200
            c1 = (r1.headers.get("x-vercel-cache") or "").upper()
            assert c1 in first_cache_valid, (
                f"Live Vercel GET #1 {check_path}: unexpected x-vercel-cache={c1!r}"
            )
            warm_resp = r1
            warm_cache = c1
            for _ in range(2):
                warm_resp = http_client_no_redirect.get(f"{e2e_config.base_url}{check_path}")
                assert warm_resp.status_code == 200
                warm_cache = (warm_resp.headers.get("x-vercel-cache") or "").upper()
                if warm_cache in warm_cache_valid:
                    break
            assert warm_cache in warm_cache_valid, (
                f"Live Vercel warm GET {check_path}: expected x-vercel-cache in {sorted(warm_cache_valid)}, got {warm_cache!r}"
            )
            has_vercel_edge = bool(warm_resp.headers.get("x-vercel-id")) or (
                "vercel" in (warm_resp.headers.get("server") or "").lower()
            )
            assert has_vercel_edge, (
                f"Live Vercel check on {check_path}: missing x-vercel-id / server: Vercel edge header"
            )
