"""Tier 1 — Web Routes, DCO Oct 2026 Visual Language, SVG <DcoPlate>, Static Source & HTTP Downloads."""

from __future__ import annotations

import re
from typing import Any

import pytest

from conftest import DataContext, E2EConfig, SiteCatalog
from helpers import (
    ALL_DATA_PROVIDERS,
    CORE_STATIC_ROUTES,
    DOWNLOAD_ALL_FILENAMES,
    DOWNLOAD_DATA_FILENAMES,
    FLAG_SEVERITY_SET,
    REPLICATION_VERDICT_SET,
    REQUIRED_PUBLIC_PROVIDERS,
    SHA256_RE,
    MonitoredPage,
    check_loaded_fonts,
    check_pure_white_plates_and_light_canvas,
    check_runtime_dco_styles,
    check_svg_plates,
    check_svg_text_overlap_and_clipping,
    check_watercolour_provenance_monogram,
    extract_manifest_info,
    extract_record_list,
    extract_ui_result_count,
    find_search_input,
    has_non_empty_leaf,
    load_strict_json,
    normalize_token_overlap,
    parse_csv_strict,
    parse_iso_datetime,
    resolve_manifest_entry,
    scan_src_forbidden_tokens,
    sha256_bytes,
)

EB_GARAMOND_RE = re.compile(r"eb[_\s-]?garamond", re.IGNORECASE)
MONO_FONT_RE = re.compile(r"jetbrains[_\s-]?mono|ibm[_\s-]?plex[_\s-]?mono|mono", re.IGNORECASE)
DOI_TEXT_RE = re.compile(r"10\.\d{4,9}/\S+")


def _all_8_route_paths(site_catalog: SiteCatalog) -> list[str]:
    study_slug = site_catalog.sample_study_slugs()[0]
    rep_slug = site_catalog.sample_replication_slugs()[0]
    return list(CORE_STATIC_ROUTES) + [f"/studies/{study_slug}", f"/replications/{rep_slug}"]


# ===========================================================================
# Area 1E: Website Core Routes, Semantic HTML, Accessibility & Zero Errors (8 Tests)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_01_all_6_static_routes_http_200_and_zero_runtime_errors(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """All 6 static routes return HTTP 200 with substantive editorial content and zero runtime errors."""
    assert e2e_config.base_url
    for route in CORE_STATIC_ROUTES:
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}{route}")
        assert resp is not None and resp.status == 200, (
            f"Route {route} returned HTTP {resp.status if resp else None}"
        )
        main_text = desktop_page.page.locator("main").inner_text().strip()
        assert len(main_text) >= 300, (
            f"Route {route} <main> content unexpectedly short ({len(main_text)} chars)"
        )
        desktop_page.assert_clean()


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_02_dynamic_study_dossiers_render_complete_breakdown(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Representative dynamic /studies/[slug] dossiers render title, DOI, breakdown, reference audit, and export."""
    assert e2e_config.base_url
    slugs = site_catalog.sample_study_slugs()
    assert len(slugs) >= 3

    for slug in slugs:
        study = site_catalog.studies_by_slug[slug]
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}/studies/{slug}")
        assert resp is not None and resp.status == 200, f"/studies/{slug} returned {resp.status if resp else None}"
        desktop_page.assert_clean()

        h1_text = desktop_page.page.locator("h1").first.inner_text().strip()
        overlap = normalize_token_overlap(h1_text, str(study["title"]))
        assert overlap >= 0.7 or str(study["title"]).lower() in h1_text.lower(), (
            f"/studies/{slug}: h1 {h1_text!r} does not match catalog title {study['title']!r} (overlap={overlap:.2f})"
        )

        main_text = desktop_page.page.locator("main").inner_text()
        assert DOI_TEXT_RE.search(main_text), f"/studies/{slug}: no DOI visible in dossier"
        assert str(study["doi"]).lower() in main_text.lower(), (
            f"/studies/{slug}: expected DOI {study['doi']!r} visible on page"
        )
        assert re.search(r"claim|method|identification|breakdown|what the study says", main_text, re.I), (
            f"/studies/{slug}: missing structured study breakdown section"
        )
        assert re.search(r"reference|audit|citation|provenance", main_text, re.I), (
            f"/studies/{slug}: missing reference/audit provenance section"
        )
        export_ctrl = desktop_page.page.locator("main button, main a").filter(
            has_text=re.compile(r"bibtex|json|csv|export|download|copy", re.I)
        )
        assert export_ctrl.count() >= 1, f"/studies/{slug}: missing BibTeX/JSON export control"


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_03_dynamic_replication_plates_render_original_vs_modern(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Flagship /replications/[slug] pages render verdict, original vs modern stats, series IDs, provenance URLs, and export."""
    assert e2e_config.base_url
    rep_slugs = site_catalog.sample_replication_slugs()
    assert len(rep_slugs) >= 3

    for slug in rep_slugs:
        rep = site_catalog.reps_by_slug[slug]
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}/replications/{slug}")
        assert resp is not None and resp.status == 200, (
            f"/replications/{slug} returned {resp.status if resp else None}"
        )
        desktop_page.assert_clean()

        main_text = desktop_page.page.locator("main").inner_text()
        assert rep["verdict"] in main_text, (
            f"/replications/{slug}: canonical verdict {rep['verdict']!r} not visible"
        )
        assert re.search(r"original|modern|window|estimate|delta", main_text, re.I), (
            f"/replications/{slug}: missing original vs modern comparison labels"
        )
        assert any(prov in main_text for prov in rep["providers"]), (
            f"/replications/{slug}: none of expected providers {rep['providers']} rendered"
        )
        series_ids = rep.get("series_ids") or []
        if series_ids:
            assert any(
                (sid in main_text) or (sid.split(":")[-1] in main_text) for sid in series_ids
            ), f"/replications/{slug}: none of series_ids {series_ids} visible"

        ext_links = desktop_page.page.locator('main a[href^="http://"], main a[href^="https://"]')
        assert ext_links.count() >= 1, f"/replications/{slug}: missing clickable external provenance link"

        prose_len = sum(
            len(desktop_page.page.locator("main p").nth(i).inner_text().strip())
            for i in range(desktop_page.page.locator("main p").count())
        )
        assert prose_len >= 200, f"/replications/{slug}: editorial evolution prose too short ({prose_len} chars)"

        export_ctrl = desktop_page.page.locator("main button, main a").filter(
            has_text=re.compile(r"csv|json|export|download", re.I)
        )
        assert export_ctrl.count() >= 1, f"/replications/{slug}: missing CSV/JSON export control"


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_04_semantic_landmarks_lang_single_h1_seo_and_skip_link(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """All 8 route types declare lang='en-GB', single visible <h1>, semantic landmarks, SEO title/meta, and working skip link."""
    assert e2e_config.base_url
    for path in _all_8_route_paths(site_catalog):
        desktop_page.reset()
        resp = desktop_page.goto(f"{e2e_config.base_url}{path}")
        assert resp is not None and resp.status == 200
        desktop_page.assert_clean()

        info = desktop_page.page.evaluate(
            """() => {
                const lang = (document.documentElement.getAttribute('lang') || '').toLowerCase();
                const visibleH1s = Array.from(document.querySelectorAll('h1')).filter((el) => {
                    const r = el.getBoundingClientRect();
                    const cs = getComputedStyle(el);
                    return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none';
                });
                const hasHeader = Boolean(document.querySelector('header'));
                const hasNav = Boolean(document.querySelector('nav'));
                const hasMain = Boolean(document.querySelector('main'));
                const hasFooter = Boolean(document.querySelector('footer'));
                const title = (document.title || '').trim();
                const metaDescEl = document.querySelector('meta[name="description"]');
                const metaDesc = metaDescEl ? (metaDescEl.getAttribute('content') || '').trim() : '';
                const skipLink = Array.from(document.querySelectorAll('a[href^="#"]')).find((a) =>
                    /skip/i.test(a.textContent || a.getAttribute('aria-label') || '')
                );
                const skipHref = skipLink ? skipLink.getAttribute('href') : null;
                const skipTargetExists = skipHref && skipHref.length > 1
                    ? Boolean(document.getElementById(skipHref.slice(1)))
                    : false;
                return {
                    lang,
                    visibleH1Count: visibleH1s.length,
                    hasHeader,
                    hasNav,
                    hasMain,
                    hasFooter,
                    title,
                    metaDesc,
                    skipHref,
                    skipTargetExists,
                };
            }"""
        )
        assert info["lang"] == "en-gb", f"{path}: expected lang='en-GB', got {info['lang']!r}"
        assert info["visibleH1Count"] == 1, f"{path}: expected exactly 1 visible <h1>, got {info['visibleH1Count']}"
        assert info["hasHeader"] and info["hasNav"] and info["hasMain"], (
            f"{path}: missing semantic landmark (header={info['hasHeader']}, nav={info['hasNav']}, main={info['hasMain']})"
        )
        assert len(info["title"]) >= 10, f"{path}: <title> too short: {info['title']!r}"
        assert len(info["metaDesc"]) >= 25, f"{path}: <meta name='description'> missing/short: {info['metaDesc']!r}"
        assert info["skipHref"] and info["skipTargetExists"], (
            f"{path}: missing valid skip-to-main link (href={info['skipHref']!r}, targetExists={info['skipTargetExists']})"
        )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_05_homepage_zero_click_editorial_partner_layout(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """Homepage surfaces 1,000/70 counters, >=3 study links, >=3 replication links, hero SVG, and 6-route desktop nav (0 hamburger)."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/")
    desktop_page.assert_clean()

    main_text = desktop_page.page.locator("main").inner_text()
    assert re.search(r"\b1,?000\b", main_text), "Homepage missing 1,000 audited papers headline metric"
    assert re.search(r"\b70\b", main_text), "Homepage missing 70 live replications headline metric"

    study_hrefs = desktop_page.page.evaluate(
        """() => Array.from(new Set(
            Array.from(document.querySelectorAll('main a[href^="/studies/"]'))
                .map((a) => a.getAttribute('href'))
                .filter((h) => h && h.length > '/studies/'.length)
        ))"""
    )
    rep_hrefs = desktop_page.page.evaluate(
        """() => Array.from(new Set(
            Array.from(document.querySelectorAll('main a[href^="/replications/"]'))
                .map((a) => a.getAttribute('href'))
                .filter((h) => h && h.length > '/replications/'.length)
        ))"""
    )
    assert len(study_hrefs) >= 3, f"Homepage must surface >= 3 study links at 0 clicks; got {study_hrefs}"
    assert len(rep_hrefs) >= 3, f"Homepage must surface >= 3 replication links at 0 clicks; got {rep_hrefs}"

    hero_svgs = desktop_page.page.evaluate(
        """() => Array.from(document.querySelectorAll('main svg')).filter((s) => s.getBoundingClientRect().width >= 250).length"""
    )
    assert hero_svgs >= 1, "Homepage missing hero/editorial chart SVG (width >= 250px)"

    nav_check = desktop_page.page.evaluate(
        """(routes) => {
            const headerLinks = Array.from(document.querySelectorAll('header a, nav a'))
                .filter((a) => {
                    const r = a.getBoundingClientRect();
                    return r.width > 0 && r.height > 0 && getComputedStyle(a).display !== 'none';
                })
                .map((a) => (a.getAttribute('href') || '').split('?')[0]);
            const missing = routes.filter((rt) => !headerLinks.includes(rt));
            const hamburgers = Array.from(document.querySelectorAll('header button, nav button')).filter((b) => {
                const r = b.getBoundingClientRect();
                if (r.width === 0 || r.height === 0 || getComputedStyle(b).display === 'none') return false;
                const label = (b.getAttribute('aria-label') || b.textContent || '').toLowerCase();
                return /menu|hamburger|toggle nav|open nav/.test(label);
            });
            return { missing, hamburgerCount: hamburgers.length };
        }""",
        list(CORE_STATIC_ROUTES),
    )
    assert not nav_check["missing"], f"Desktop header nav missing links to routes: {nav_check['missing']}"
    assert nav_check["hamburgerCount"] == 0, (
        f"Desktop viewport (1440px) must not show a hamburger menu toggle; found {nav_check['hamburgerCount']}"
    )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_06_studies_ledger_tracks_1000_corpus_with_controls(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """/studies ledger displays 1,000 total count, >=10 study rows, search, >=2 facets, sort, pagination, and export."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/studies")
    desktop_page.assert_clean()

    ui_count = extract_ui_result_count(desktop_page.page)
    assert ui_count == 1000, f"/studies initial count expected 1000, got {ui_count!r}"

    visible_study_links = desktop_page.page.locator('main a[href^="/studies/"]').count()
    assert visible_study_links >= 10, f"Expected >= 10 study rows on page 1, got {visible_study_links}"

    search = find_search_input(desktop_page.page)
    assert search.is_visible(), "/studies missing visible search input"

    controls = desktop_page.page.evaluate(
        r"""() => {
            const selects = Array.from(document.querySelectorAll('main select')).filter(
                (el) => el.getBoundingClientRect().width > 0
            ).length;
            const filterBtns = Array.from(document.querySelectorAll('main button[aria-pressed], main [role="tab"]')).filter(
                (el) => el.getBoundingClientRect().width > 0
            ).length;
            const hasSort = Array.from(document.querySelectorAll('main select, main button, main label')).some((el) =>
                /sort|rank|citations|year|severity/i.test(
                    (el.textContent || '') + ' ' + (el.getAttribute('aria-label') || '') + ' ' + (el.getAttribute('name') || '')
                )
            );
            const hasPaging = Array.from(document.querySelectorAll('main button, main a, main nav')).some((el) =>
                /next|page\s*\d|showing\s+1/i.test(el.textContent || el.getAttribute('aria-label') || '')
            );
            const hasExport = Array.from(document.querySelectorAll('main button, main a')).some((el) =>
                /(export|download).*(csv|json)|(csv|json).*(export|download)|csv|json/i.test(el.textContent || '')
            );
            return { selects, filterBtns, hasSort, hasPaging, hasExport };
        }"""
    )
    assert (controls["selects"] + controls["filterBtns"]) >= 2, (
        f"/studies requires >= 2 filter/sort controls; got {controls}"
    )
    assert controls["hasSort"], "/studies missing sort control"
    assert controls["hasPaging"], "/studies missing pagination/page browsing indicator"
    assert controls["hasExport"], "/studies missing filtered CSV/JSON export control"


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_07_audit_replications_evolution_methodology_core_surfaces(
    desktop_page: MonitoredPage, e2e_config: E2EConfig
) -> None:
    """Core editorial surfaces on /audit, /replications, /evolution, and /methodology present all spec elements."""
    assert e2e_config.base_url

    # /audit
    desktop_page.reset()
    desktop_page.goto(f"{e2e_config.base_url}/audit")
    desktop_page.assert_clean()
    audit_text = desktop_page.page.locator("main").inner_text()
    assert re.search(
        r"Official Retraction|Published Peer-Reviewed Critique|Automated Bibliographic|"
        r"Evidence-Grounded Methodological|Live Empirical Replication",
        audit_text,
        re.I,
    ), "/audit missing explicit epistemic confidence tier labels"
    assert check_svg_plates(desktop_page.page)["chartPlates"], "/audit missing SVG charts"

    # /replications
    desktop_page.reset()
    desktop_page.goto(f"{e2e_config.base_url}/replications")
    desktop_page.assert_clean()
    rep_text = desktop_page.page.locator("main").inner_text()
    assert re.search(r"\b70\b", rep_text), "/replications missing 70 flagship count"
    for prov in ("FRED", "World Bank", "IMF", "BIS", "OWID"):
        assert prov in rep_text, f"/replications missing provider filter/attribution for {prov!r}"

    # /evolution
    desktop_page.reset()
    desktop_page.goto(f"{e2e_config.base_url}/evolution")
    desktop_page.assert_clean()
    evo_text = desktop_page.page.locator("main").inner_text()
    for pat, label in (
        (r"pre-?1980", "Pre-1980"),
        (r"great\s+moderation", "Great Moderation"),
        (r"gfc|zero\s+lower\s+bound|zlb", "GFC / ZLB"),
        (r"post-?covid|2020s", "Post-COVID / 2020s"),
    ):
        assert re.search(pat, evo_text, re.I), f"/evolution missing regime {label!r}"
    assert len(check_svg_plates(desktop_page.page)["chartPlates"]) >= 2, (
        "/evolution expected >= 2 SVG visualizations (parallel bands + small multiples)"
    )

    # /methodology
    desktop_page.reset()
    desktop_page.goto(f"{e2e_config.base_url}/methodology")
    desktop_page.assert_clean()
    meth_text = desktop_page.page.locator("main").inner_text()
    for prov in ("FRED", "World Bank", "IMF", "BIS", "OWID"):
        assert prov in meth_text, f"/methodology missing data provider {prov!r}"
    assert re.search(r"rubric|verdict|threshold|epistemic|limitation|provenance", meth_text, re.I)


@pytest.mark.tier1
@pytest.mark.web
def test_t1_web_08_british_english_headline_punctuation_and_tabular_numerals(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """No trailing full stop on editorial <h1> routes (excluding verbatim paper titles on /studies/[slug]); tabular numerals on data."""
    assert e2e_config.base_url
    rep_slug = site_catalog.sample_replication_slugs()[0]
    editorial_routes = list(CORE_STATIC_ROUTES) + [f"/replications/{rep_slug}"]
    for path in editorial_routes:
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{path}")
        desktop_page.assert_clean()
        h1_text = desktop_page.page.locator("h1").first.inner_text().strip()
        assert h1_text and not h1_text.endswith("."), (
            f"{path}: DCO headline <h1> must not end with trailing full stop: {h1_text!r}"
        )

    for data_route in ("/studies", f"/replications/{rep_slug}"):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{data_route}")
        desktop_page.assert_clean()
        has_tabular = desktop_page.page.evaluate(
            """() => {
                const els = document.querySelectorAll(
                    'main td, main th, main dd, main span, main code, main [class*="mono" i], main [class*="tabular" i]'
                );
                for (const el of els) {
                    const cs = getComputedStyle(el);
                    if (
                        (cs.fontVariantNumeric || '').includes('tabular-nums') ||
                        (cs.fontFeatureSettings || '').includes('tnum') ||
                        /mono/i.test(cs.fontFamily || '')
                    ) {
                        return true;
                    }
                }
                return false;
            }"""
        )
        assert has_tabular, f"{data_route}: missing tabular-nums / monospace numerals on statistical data elements"


# ===========================================================================
# Area 1F: DCO Oct 2026 Visual Language, SVG <DcoPlate> & Static Source (8 Tests)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.web
def test_t1_dco_01_eb_garamond_and_mono_webfonts_loaded(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """EB Garamond is loaded and applied on headings, prose & SVG text; JetBrains/Mono applied on statistical cells."""
    assert e2e_config.base_url
    rep_slug = site_catalog.sample_replication_slugs()[0]

    for route, need_mono in (("/", False), ("/studies", True), (f"/replications/{rep_slug}", True)):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{route}")
        desktop_page.assert_clean()
        res = check_loaded_fonts(desktop_page.page, require_mono=need_mono)

        assert any(EB_GARAMOND_RE.search(f) for f in res["loadedFaces"]), (
            f"{route}: EB Garamond font face not loaded in document.fonts; loaded={res['loadedFaces']}"
        )
        assert EB_GARAMOND_RE.search(res["h1Font"]), (
            f"{route}: <h1> fontFamily does not use EB Garamond: {res['h1Font']!r}"
        )
        assert EB_GARAMOND_RE.search(res["proseFont"]), (
            f"{route}: prose fontFamily does not use EB Garamond: {res['proseFont']!r}"
        )
        for svg_ff in res["svgTextFonts"]:
            assert EB_GARAMOND_RE.search(svg_ff) or MONO_FONT_RE.search(svg_ff), (
                f"{route}: SVG <text> must use EB Garamond (or mono for IDs), got {svg_ff!r}"
            )
        if need_mono:
            assert any(MONO_FONT_RE.search(s["fontFamily"]) for s in res["monoSamples"]), (
                f"{route}: expected JetBrains Mono / monospace styling on statistical/DOI/series elements; samples={res['monoSamples']}"
            )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_dco_02_svg_plates_geometry_and_zero_nan_infinity(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Visual routes render non-empty SVG plates (>=160x80) with ZERO NaN/Infinity/undefined attributes."""
    assert e2e_config.base_url
    rep_slug = site_catalog.sample_replication_slugs()[0]
    visual_routes = ("/", "/audit", "/replications", f"/replications/{rep_slug}", "/evolution", "/methodology")

    for route in visual_routes:
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{route}")
        desktop_page.assert_clean()
        res = check_svg_plates(desktop_page.page)
        assert not res["nanViolations"], (
            f"{route}: SVG NaN/Infinity/undefined attribute violations: {res['nanViolations']}"
        )
        if route not in {"/replications", "/methodology"}:
            assert len(res["chartPlates"]) >= 1, f"{route}: expected >= 1 chart SVG (>=160x80)"
        assert all(p["primitives"] >= 1 for p in res["chartPlates"]), (
            f"{route}: chart SVG contains zero graphic primitives: {res['chartPlates']}"
        )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_dco_03_watercolour_filters_provenance_and_monogram_clearance(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """DCO Oct 2026 <DcoPlate> routes render <feTurbulence>+<feComposite>, provenance footer, and non-overlapping monogram."""
    assert e2e_config.base_url
    rep_slug = site_catalog.sample_replication_slugs()[0]
    mandatory_plate_routes = ("/", "/audit", f"/replications/{rep_slug}", "/evolution")

    total_watercolour_filters = 0
    for route in (*mandatory_plate_routes, "/methodology"):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{route}")
        desktop_page.assert_clean()
        res = check_watercolour_provenance_monogram(desktop_page.page)
        total_watercolour_filters += res["watercolourFilterCount"]

        if route == "/methodology":
            # /methodology may render its card_strip pipeline as responsive HTML cards rather than a >=300px <svg>.
            meth_text = desktop_page.page.locator("main").inner_text()
            assert re.search(r"pipeline|stage|discovery|audit|replication|compil", meth_text, re.I), (
                "/methodology missing pipeline stages narrative/diagram"
            )
            assert re.search(r"Data:|Sources?:|Framework:|Provenance:|FRED", meth_text, re.I), (
                "/methodology missing provenance attribution"
            )
            for idx, plate in enumerate(res["majorPlates"]):
                assert plate["hasProvenance"], f"{route}: plate[{idx}] missing Data:/Sources:/Framework: provenance footer"
                assert plate["hasMonogram"], f"{route}: plate[{idx}] missing DCo monogram mark"
                assert not plate["monogramOverlapsProvenance"], (
                    f"{route}: plate[{idx}] DCo monogram overlaps provenance footer text"
                )
        else:
            assert res["hasFeTurbulence"] and res["hasFeComposite"], (
                f"{route}: DCO Oct 2026 textured watercolour <feTurbulence>+<feComposite> missing ({res})"
            )
            assert len(res["majorPlates"]) >= 1, f"{route}: expected >= 1 major <DcoPlate> (width >= 300)"
            for idx, plate in enumerate(res["majorPlates"]):
                assert plate["hasProvenance"], f"{route}: plate[{idx}] missing Data:/Sources:/Framework: provenance footer"
                assert plate["hasMonogram"], f"{route}: plate[{idx}] missing DCo monogram mark"
                assert not plate["monogramOverlapsProvenance"], (
                    f"{route}: plate[{idx}] DCo monogram overlaps provenance footer text"
                )
    assert total_watercolour_filters >= len(mandatory_plate_routes)


@pytest.mark.tier1
@pytest.mark.web
def test_t1_dco_04_pure_white_plate_background_and_light_canvas(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Every chart plate resolves to pure #FFFFFF and editorial page canvas stays light (luminance > 0.90)."""
    assert e2e_config.base_url
    for path in _all_8_route_paths(site_catalog):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{path}")
        desktop_page.assert_clean()
        res = check_pure_white_plates_and_light_canvas(desktop_page.page)
        assert res["bodyLuminance"] > 0.90 and res["mainLuminance"] > 0.90, (
            f"{path}: non-light editorial canvas detected (bodyBg={res['bodyBg']}, mainBg={res['mainBg']})"
        )
        assert not res["nonWhitePlates"], (
            f"{path}: chart SVG plate background must be pure #FFFFFF [255,255,255], found {res['nonWhitePlates']}"
        )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_dco_05_zero_forbidden_yellow_amber_gold_runtime(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Zero forbidden yellow/amber/gold colours rendered at runtime across all 8 route types (HSL gate)."""
    assert e2e_config.base_url
    for path in _all_8_route_paths(site_catalog):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{path}")
        desktop_page.assert_clean()
        res = check_runtime_dco_styles(desktop_page.page)
        assert not res["yellowViolations"], (
            f"{path}: forbidden yellow/amber/gold colours detected: {res['yellowViolations']}"
        )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_dco_06_zero_box_shadow_and_zero_active_transition_all_runtime(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Zero box-shadow at rest and zero active transition: all across all 8 route types."""
    assert e2e_config.base_url
    for path in _all_8_route_paths(site_catalog):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{path}")
        desktop_page.assert_clean()
        res = check_runtime_dco_styles(desktop_page.page)
        assert not res["boxShadows"], f"{path}: forbidden box-shadow at rest detected: {res['boxShadows']}"
        assert not res["transitionAlls"], (
            f"{path}: forbidden active transition: all detected: {res['transitionAlls']}"
        )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_dco_07_svg_text_no_severe_overlap_or_clipping(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, site_catalog: SiteCatalog
) -> None:
    """Zero clipped SVG <text> labels and zero severe (>25%) text-to-text collisions at 1440x900."""
    assert e2e_config.base_url
    rep_slug = site_catalog.sample_replication_slugs()[0]
    for path in ("/", "/audit", f"/replications/{rep_slug}", "/evolution"):
        desktop_page.reset()
        desktop_page.goto(f"{e2e_config.base_url}{path}")
        desktop_page.assert_clean()
        res = check_svg_text_overlap_and_clipping(desktop_page.page)
        assert res["checkedSvgs"] >= 1, f"{path}: expected >= 1 major SVG to audit for text overlap"
        assert not res["clipped"], f"{path}: clipped SVG text labels detected: {res['clipped']}"
        assert not res["overlaps"], f"{path}: overlapping SVG text labels detected: {res['overlaps']}"


@pytest.mark.tier1
@pytest.mark.web
@pytest.mark.local_src_only
def test_t1_dco_08_static_source_zero_forbidden_tokens_and_zero_edge_runtime(
    e2e_config: E2EConfig,
) -> None:
    """Static scan of src/ enforces PROJECT.md Invariant #4: zero amber/yellow, box-shadow, transition: all, or runtime='edge'."""
    assert e2e_config.src_dir is not None and e2e_config.src_dir.is_dir(), (
        f"Missing src_dir: {e2e_config.src_dir}"
    )
    violations = scan_src_forbidden_tokens(e2e_config.src_dir)
    assert not violations, (
        f"PROJECT.md Anti-Cheating Invariant #4 violated ({len(violations)} match(es)):\n  "
        + "\n  ".join(violations[:20])
    )


# ===========================================================================
# Area 1G: Public HTTP Bulk Downloads & /methodology Wiring (5 Tests)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.web
def test_t1_http_dl_01_all_7_download_urls_http_200_and_non_html_mime(
    data_ctx: DataContext,
) -> None:
    """All 7 /data/downloads/* HTTP endpoints return 200, non-HTML MIME, and strictly parseable JSON/CSV."""
    for fname in DOWNLOAD_ALL_FILENAMES:
        resp = data_ctx.get_download_http_response(fname)
        assert resp.status_code == 200, f"GET /data/downloads/{fname} returned HTTP {resp.status_code}"
        ctype = (resp.headers.get("content-type") or "").lower()
        assert not ctype.startswith("text/html"), (
            f"/data/downloads/{fname} returned HTML fallback Content-Type={ctype!r}"
        )
        assert len(resp.content) > 50, f"/data/downloads/{fname} body too small ({len(resp.content)} bytes)"
        if fname.endswith(".json"):
            load_strict_json(resp.content, source=f"HTTP /data/downloads/{fname}")
        else:
            headers, rows = parse_csv_strict(resp.content, source=f"HTTP /data/downloads/{fname}")
            assert len(headers) >= 4 and len(rows) > 0


@pytest.mark.tier1
@pytest.mark.web
def test_t1_http_dl_02_corpus_1000_http_csv_json_parity(data_ctx: DataContext) -> None:
    """HTTP /data/downloads/corpus-1000.{json,csv} serve exact 1,000 unique papers with matching slugs."""
    j_resp = data_ctx.get_download_http_response("corpus-1000.json")
    c_resp = data_ctx.get_download_http_response("corpus-1000.csv")
    j_rows = extract_record_list(load_strict_json(j_resp.content, source="HTTP corpus-1000.json"))
    _, c_rows = parse_csv_strict(c_resp.content, source="HTTP corpus-1000.csv")

    assert len(j_rows) == 1000 and len(c_rows) == 1000
    assert len({r["slug"] for r in j_rows}) == 1000
    assert [r["slug"] for r in c_rows] == [r["slug"] for r in j_rows]


@pytest.mark.tier1
@pytest.mark.web
def test_t1_http_dl_03_replications_70_http_and_all_5_providers(data_ctx: DataContext) -> None:
    """HTTP /data/downloads/replications-70.{json,csv} serve exact 70 REP-01..70 covering all 5 required providers."""
    j_rows = extract_record_list(
        load_strict_json(
            data_ctx.get_download_http_response("replications-70.json").content,
            source="HTTP replications-70.json",
        )
    )
    _, c_rows = parse_csv_strict(
        data_ctx.get_download_http_response("replications-70.csv").content,
        source="HTTP replications-70.csv",
    )
    assert len(j_rows) == 70 and len(c_rows) == 70
    assert {r["id"] for r in j_rows} == {f"REP-{i:02d}" for i in range(1, 71)}
    assert [r["slug"] for r in c_rows] == [r["slug"] for r in j_rows]

    providers_seen: set[str] = set()
    for r in j_rows:
        assert r["verdict"] in REPLICATION_VERDICT_SET
        for p in r["providers"]:
            assert p in ALL_DATA_PROVIDERS
            providers_seen.add(p)
    assert REQUIRED_PUBLIC_PROVIDERS <= providers_seen, (
        f"HTTP replications-70.json missing providers: {sorted(REQUIRED_PUBLIC_PROVIDERS - providers_seen)}"
    )


@pytest.mark.tier1
@pytest.mark.web
def test_t1_http_dl_04_audit_flags_http_non_empty_provenance(data_ctx: DataContext) -> None:
    """HTTP /data/downloads/audit-flags.{json,csv} return non-empty provenance records with valid severities."""
    j_rows = extract_record_list(
        load_strict_json(
            data_ctx.get_download_http_response("audit-flags.json").content,
            source="HTTP audit-flags.json",
        )
    )
    _, c_rows = parse_csv_strict(
        data_ctx.get_download_http_response("audit-flags.csv").content,
        source="HTTP audit-flags.csv",
    )
    assert len(j_rows) >= 1 and len(c_rows) == len(j_rows)

    def _validate_flag_obj(fl: dict[str, Any], ctx: str) -> None:
        sev = fl.get("severity")
        assert sev in FLAG_SEVERITY_SET, f"{ctx}: invalid severity in HTTP audit-flags.json: {sev!r}"
        if "evidence" in fl:
            ev = fl["evidence"]
            if isinstance(ev, dict):
                assert len(ev) >= 1 and has_non_empty_leaf(ev), (
                    f"{ctx}: HTTP audit-flags.json has empty evidence dict: {ev!r}"
                )
            elif isinstance(ev, str):
                assert ev.strip(), f"{ctx}: HTTP audit-flags.json has empty evidence string"
            else:
                assert has_non_empty_leaf(ev), (
                    f"{ctx}: HTTP audit-flags.json has empty/invalid evidence: {ev!r}"
                )
        else:
            fallback = fl.get("source_urls") or fl.get("summary")
            assert has_non_empty_leaf(fallback), (
                f"{ctx}: HTTP audit-flags.json record missing evidence/provenance: {fl!r}"
            )

    checked = 0
    for idx, row in enumerate(j_rows):
        assert isinstance(row, dict), f"HTTP audit-flags.json[{idx}] must be an object"
        if isinstance(row.get("flags"), list):
            if "highest_severity" in row:
                assert row["highest_severity"] in FLAG_SEVERITY_SET, (
                    f"HTTP audit-flags.json[{idx}]: invalid highest_severity {row['highest_severity']!r}"
                )
            assert len(row["flags"]) >= 1, f"HTTP audit-flags.json[{idx}]: paper-level row has empty flags[]"
            for f_idx, nested in enumerate(row["flags"]):
                assert isinstance(nested, dict)
                _validate_flag_obj(nested, f"HTTP audit-flags.json[{idx}].flags[{f_idx}]")
                checked += 1
        elif row.get("code") or row.get("flag_code"):
            _validate_flag_obj(row, f"HTTP audit-flags.json[{idx}]")
            checked += 1
        else:
            sev = row.get("severity") or row.get("highest_severity")
            assert sev in FLAG_SEVERITY_SET, f"HTTP audit-flags.json[{idx}]: invalid severity {sev!r}"
            if "evidence" in row:
                ev = row["evidence"]
                if isinstance(ev, dict):
                    assert len(ev) >= 1 and has_non_empty_leaf(ev), (
                        f"HTTP audit-flags.json[{idx}]: empty evidence dict {ev!r}"
                    )
                elif isinstance(ev, str):
                    assert ev.strip(), f"HTTP audit-flags.json[{idx}]: empty evidence string"
                else:
                    assert has_non_empty_leaf(ev), f"HTTP audit-flags.json[{idx}]: empty evidence {ev!r}"
            else:
                prov = row.get("source_urls") or row.get("flag_codes") or row.get("summary")
                assert has_non_empty_leaf(prov), f"HTTP audit-flags.json[{idx}]: missing provenance {row!r}"
            checked += 1
    assert checked > 0, "HTTP audit-flags.json yielded 0 validated flag entries"


@pytest.mark.tier1
@pytest.mark.web
def test_t1_http_dl_05_methodology_exposes_all_download_links_and_valid_http_manifest(
    desktop_page: MonitoredPage, e2e_config: E2EConfig, data_ctx: DataContext
) -> None:
    """/methodology exposes clickable links to all 6 CSV/JSON bundles and HTTP manifest.json SHA-256 matches."""
    assert e2e_config.base_url
    desktop_page.goto(f"{e2e_config.base_url}/methodology")
    desktop_page.assert_clean()

    hrefs = desktop_page.page.evaluate(
        """() => Array.from(document.querySelectorAll('a[href*="/data/downloads/"]'))
            .map((a) => a.getAttribute('href') || '')"""
    )
    for fname in DOWNLOAD_DATA_FILENAMES:
        assert any(fname in h for h in hrefs), (
            f"/methodology missing download link for {fname!r}; found hrefs={hrefs}"
        )

    manifest = load_strict_json(
        data_ctx.get_download_http_response("manifest.json").content,
        source="HTTP /data/downloads/manifest.json",
    )
    info = extract_manifest_info(manifest)
    assert info.timestamp is not None
    parse_iso_datetime(info.timestamp)
    for fname in DOWNLOAD_DATA_FILENAMES:
        found = resolve_manifest_entry(info.entries, fname)
        assert found is not None, f"HTTP manifest.json missing entry for {fname!r}"
        _, meta = found
        digest = meta.get("sha256")
        assert isinstance(digest, str) and SHA256_RE.match(digest)
        actual_sha = sha256_bytes(data_ctx.get_download_http_response(fname).content)
        assert digest == actual_sha, f"HTTP SHA-256 mismatch for {fname}"
