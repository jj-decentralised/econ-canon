"""Tier 1 — Data-Layer Feature Coverage (Corpus, All-1,000 Audit, 70 Replications & Evolution, Bulk Downloads)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import pytest

from conftest import DataContext
from helpers import (
    ALL_DATA_PROVIDERS,
    AUDIT_PILLAR_SET,
    AUDIT_STATUS_SET,
    CANONICAL_REGIME_IDS,
    CHART_ARCHETYPES,
    CRITIQUE_CATEGORIES,
    DOI_RE,
    DOWNLOAD_ALL_FILENAMES,
    DOWNLOAD_DATA_FILENAMES,
    EPISTEMIC_TIER_SET,
    FLAG_SEVERITY_SET,
    PLACEHOLDER_RE,
    REPLICATION_SCOPES,
    REPLICATION_VERDICT_SET,
    REQUIRED_PUBLIC_PROVIDERS,
    SERIES_ROLES,
    SEVERITY_RANK,
    SHA256_RE,
    STUDY_INDEX_FIELDS,
    TOP_3_FINANCE_JOURNALS,
    TOP_5_ECON_JOURNALS,
    UNSUBSTANTIATED_FRAUD_RE,
    extract_manifest_info,
    has_non_empty_leaf,
    is_canonical_flag_code,
    is_finite_number,
    is_valid_public_url,
    parse_iso_date,
    parse_iso_datetime,
    resolve_manifest_entry,
    sha256_bytes,
    url_matches_provider,
    verify_dossier_audit_status,
)

# ===========================================================================
# Area 1A: Corpus Completeness & Authenticity (7 Tests)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_corpus_01_exact_1000_unique_papers_and_ranks(data_ctx: DataContext) -> None:
    """Exact 1,000 unique papers with contiguous ranks 1..1000, unique slugs, and unique DOIs."""
    datasets: list[tuple[str, list[dict[str, Any]]]] = [
        ("downloads/corpus-1000.json", data_ctx.get_public_corpus_records())
    ]
    if data_ctx.has_local_data:
        datasets.append(("data/generated/studies-index.json", data_ctx.get_studies_index()))

    for label, papers in datasets:
        assert len(papers) == 1000, f"{label}: expected exactly 1000 papers, got {len(papers)}"
        ranks = [p.get("rank") for p in papers]
        assert ranks == list(range(1, 1001)), (
            f"{label}: ranks must be exact 1..1000 in ascending order"
        )
        slugs = [p.get("slug") for p in papers]
        assert all(isinstance(s, str) and s for s in slugs), f"{label}: empty/non-string slug found"
        assert len(set(slugs)) == 1000, f"{label}: duplicate slugs ({1000 - len(set(slugs))} collisions)"
        dois = [p.get("doi") for p in papers]
        assert all(isinstance(d, str) and d for d in dois), f"{label}: empty/non-string DOI found"
        assert len(set(dois)) == 1000, f"{label}: duplicate DOIs ({1000 - len(set(dois))} collisions)"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_corpus_02_ten_shards_100_each_and_partition_math(data_ctx: DataContext) -> None:
    """Exact 10 shards (shard-0..9.json) with 100 dossiers each and shard == (rank - 1) // 100."""
    shards_dir = data_ctx._require_data_dir() / "studies-shards"
    shard_files = sorted(p.name for p in shards_dir.glob("shard-*.json"))
    expected_names = [f"shard-{i}.json" for i in range(10)]
    assert shard_files == expected_names, f"Expected exact shards {expected_names}, got {shard_files}"

    shards = data_ctx.get_all_shards()
    studies = data_ctx.get_studies_index()
    assert len(studies) == 1000

    total_dossiers = 0
    for idx in range(10):
        cnt = len(shards[idx])
        assert cnt == 100, f"shard-{idx}.json must contain exactly 100 dossiers, got {cnt}"
        total_dossiers += cnt
    assert total_dossiers == 1000

    for item in studies:
        rank = item["rank"]
        expected_shard = (rank - 1) // 100
        assert item["shard"] == expected_shard, (
            f"slug={item['slug']} rank={rank}: shard={item['shard']} != expected {expected_shard}"
        )
        slug = item["slug"]
        assert slug in shards[expected_shard], (
            f"slug={slug} (rank {rank}) missing from shard-{expected_shard}.json"
        )
        assert shards[expected_shard][slug]["slug"] == slug


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_corpus_03_schema_types_and_required_fields(data_ctx: DataContext) -> None:
    """All 1,000 StudyIndexItem and StudyDossier objects conform to PROJECT.md field types."""
    studies = data_ctx.get_studies_index()
    dossiers = data_ctx.get_all_dossiers_by_slug()
    assert len(studies) == 1000 and len(dossiers) == 1000

    for item in studies:
        slug = item.get("slug", "<missing>")
        missing = [f for f in STUDY_INDEX_FIELDS if f not in item]
        assert not missing, f"StudyIndexItem {slug} missing required fields: {missing}"

        for int_key in (
            "rank",
            "shard",
            "year",
            "citations_openalex",
            "flag_count",
            "cites_retracted_count",
            "critique_count",
        ):
            v = item[int_key]
            assert isinstance(v, int) and not isinstance(v, bool), (
                f"{slug}.{int_key} must be int, got {type(v).__name__}"
            )
        assert is_finite_number(item["citation_velocity"]) and item["citation_velocity"] >= 0
        assert isinstance(item["has_retraction"], bool)
        assert item["audit_status"] in AUDIT_STATUS_SET
        expected_decade = f"{(item['year'] // 10) * 10}s"
        assert item["decade"] == expected_decade, (
            f"{slug}: decade {item['decade']!r} != {expected_decade!r} for year {item['year']}"
        )
        claim_short = item["core_claim_short"]
        assert isinstance(claim_short, str) and 10 <= len(claim_short.strip()) <= 180, (
            f"{slug}: core_claim_short length out of [10, 180]: {len(str(claim_short))}"
        )

        d = dossiers[slug]
        assert isinstance(d.get("paper_id"), str) and d["paper_id"].strip()
        authors = d.get("authors")
        assert isinstance(authors, list) and len(authors) >= 1, f"{slug}: authors must be non-empty list"
        assert all(isinstance(a, dict) and isinstance(a.get("name"), str) and a["name"].strip() for a in authors)

        cits = d.get("citations")
        assert isinstance(cits, dict) and isinstance(cits.get("openalex"), int)
        assert isinstance(cits.get("counts_by_year"), list)

        oa = d.get("open_access")
        assert isinstance(oa, dict) and isinstance(oa.get("is_oa"), bool) and isinstance(oa.get("status"), str)

        bd = d.get("breakdown")
        assert isinstance(bd, dict)
        for bk in ("study_type", "identification_strategy", "data_era", "core_claim"):
            assert isinstance(bd.get(bk), str) and bd[bk].strip(), f"{slug}.breakdown.{bk} empty"
        assert isinstance(bd.get("key_variables"), list)

        assert isinstance(d.get("published_critiques"), list)
        assert isinstance(d.get("flags"), list)
        bibtex = d.get("bibtex")
        assert isinstance(bibtex, str) and bibtex.lstrip().startswith("@") and "{" in bibtex, (
            f"{slug}: invalid bibtex entry"
        )
        assert str(d["year"]) in bibtex, f"{slug}: bibtex does not contain publication year {d['year']}"
        parse_iso_datetime(d.get("audited_at"))


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_corpus_04_valid_normalized_dois_real_abstracts_and_nber_repec(
    data_ctx: DataContext,
) -> None:
    """Valid lowercase normalized DOIs, realistic OpenAlex/Crossref abstract floors (>=30% overall, >=45% post-1990), zero placeholders, NBER/RePEc links."""
    dossiers = list(data_ctx.get_all_dossiers_by_slug().values())
    assert len(dossiers) == 1000

    abs_all = 0
    post_1990_total = 0
    post_1990_abs = 0
    nber_count = 0
    repec_count = 0

    for d in dossiers:
        slug = d["slug"]
        doi = d["doi"]
        assert isinstance(doi, str) and doi == doi.lower() and DOI_RE.match(doi), (
            f"{slug}: invalid normalized DOI {doi!r}"
        )
        title = d["title"]
        assert isinstance(title, str) and len(title.strip()) >= 4, f"{slug}: title too short ({title!r})"
        assert not PLACEHOLDER_RE.search(title), f"{slug}: placeholder text in title: {title!r}"
        assert not PLACEHOLDER_RE.search(d["breakdown"]["core_claim"]), (
            f"{slug}: placeholder text in core_claim"
        )

        abstract = d.get("abstract")
        has_real_abs = isinstance(abstract, str) and len(abstract.strip()) >= 50
        if isinstance(abstract, str) and abstract.strip():
            assert not PLACEHOLDER_RE.search(abstract), f"{slug}: placeholder text in abstract"
        if has_real_abs:
            abs_all += 1
        if d["year"] >= 1990:
            post_1990_total += 1
            if has_real_abs:
                post_1990_abs += 1

        if d.get("nber_wp_id"):
            nber_count += 1
        if d.get("repec_handle"):
            repec_count += 1

    assert abs_all >= 300, f"Expected >= 30% (300/1000) real abstracts, got {abs_all}/1000"
    if post_1990_total > 0:
        ratio_post90 = post_1990_abs / post_1990_total
        assert ratio_post90 >= 0.45, (
            f"Expected >= 45% real abstracts for year>=1990, got {post_1990_abs}/{post_1990_total} ({ratio_post90:.1%})"
        )
    assert nber_count >= 15, f"Expected >= 15 NBER WP links across corpus, got {nber_count}"
    assert repec_count >= 30, f"Expected >= 30 RePEc handles across corpus, got {repec_count}"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_corpus_05_top_econ_finance_journals_and_era_span(data_ctx: DataContext) -> None:
    """Corpus covers all Top-5 General Econ + Top-3 Finance journals, >=20 journals, and multi-decade span."""
    papers = data_ctx.get_public_corpus_records()
    assert len(papers) == 1000

    journals_lower = {str(p.get("journal") or "").strip().lower() for p in papers if p.get("journal")}
    assert len(journals_lower) >= 20, f"Expected >= 20 distinct journals, got {len(journals_lower)}"

    for j in TOP_5_ECON_JOURNALS:
        assert any(j in jl for jl in journals_lower), f"Missing Top-5 Econ journal: {j!r}"
    for j in TOP_3_FINANCE_JOURNALS:
        assert any(j in jl for jl in journals_lower), f"Missing Top-3 Finance journal: {j!r}"

    years = [int(p["year"]) for p in papers]
    decades = {f"{(y // 10) * 10}s" for y in years}
    assert min(years) <= 1970, f"Expected pre-1970 classics; min year is {min(years)}"
    assert max(years) >= 2020, f"Expected recent post-2020 papers; max year is {max(years)}"
    assert len(decades) >= 7, f"Expected broad historical span (>=7 decades), got {sorted(decades)}"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_corpus_06_all_70_flagship_anchor_papers_linked_non_null(data_ctx: DataContext) -> None:
    """All 70 flagship replications link non-null to valid papers in the 1,000-paper corpus."""
    papers = data_ctx.get_public_corpus_records()
    reps = data_ctx.get_public_replications()
    papers_by_slug = {p["slug"]: p for p in papers}

    assert len(reps) == 70, f"Expected 70 replications, got {len(reps)}"
    for rep in reps:
        pslug = rep.get("paper_slug")
        assert isinstance(pslug, str) and pslug in papers_by_slug, (
            f"{rep.get('id')} ({rep.get('slug')}): paper_slug={pslug!r} not linked to corpus"
        )
        paper = papers_by_slug[pslug]
        assert paper.get("replication_slug") is not None, (
            f"Corpus paper {pslug!r} linked from {rep.get('id')} has replication_slug=None"
        )
        assert paper.get("replication_verdict") in REPLICATION_VERDICT_SET, (
            f"Corpus paper {pslug!r} has invalid replication_verdict={paper.get('replication_verdict')!r}"
        )


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_corpus_07_generated_manifest_sha256_integrity(data_ctx: DataContext) -> None:
    """data/generated/manifest.json has ISO timestamp, counts, source URLs, and 100% verified SHA-256 checksums."""
    data_dir = data_ctx._require_data_dir()
    manifest = data_ctx.get_generated_manifest()
    info = extract_manifest_info(manifest)

    assert info.timestamp is not None, "data/generated/manifest.json missing build timestamp"
    ts = parse_iso_datetime(info.timestamp)
    assert ts.year >= 2025, f"Unexpected manifest build year: {ts.year}"
    assert not info.duplicate_conflicts, f"Duplicate conflicting manifest entries: {info.duplicate_conflicts}"

    required_files = [
        "summary.json",
        "studies-index.json",
        "audit-summary.json",
        "replications-index.json",
        "evolution.json",
    ] + [f"studies-shards/shard-{i}.json" for i in range(10)]

    for rel in required_files:
        found = resolve_manifest_entry(info.entries, rel)
        assert found is not None, f"data/generated/manifest.json missing checksum entry for {rel!r}"
        key, meta = found
        digest = meta.get("sha256")
        assert isinstance(digest, str) and SHA256_RE.match(digest), (
            f"Manifest entry {key!r} has invalid SHA-256 digest: {digest!r}"
        )
        actual_path = data_dir / rel
        assert actual_path.is_file(), f"Manifest target missing on disk: {actual_path}"
        actual_bytes = actual_path.read_bytes()
        actual_sha = sha256_bytes(actual_bytes)
        assert digest == actual_sha, (
            f"SHA-256 mismatch for {rel}: manifest={digest}, actual={actual_sha}"
        )
        if meta.get("bytes") is not None:
            assert int(meta["bytes"]) == len(actual_bytes), (
                f"Byte size mismatch for {rel}: manifest={meta['bytes']}, actual={len(actual_bytes)}"
            )


# ===========================================================================
# Area 1B: All-1,000 Audit Integrity & Provenance (7 Tests)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_audit_01_all_1000_papers_audited_complete_structure(data_ctx: DataContext) -> None:
    """Every single one of the 1,000 dossiers carries ISO audited_at, complete reference_audit, breakdown, and valid audit_status."""
    dossiers = list(data_ctx.get_all_dossiers_by_slug().values())
    assert len(dossiers) == 1000

    req_ref_keys = (
        "crossref_reference_count",
        "openalex_reference_count",
        "refs_with_doi",
        "resolved_ratio",
        "malformed_dois",
        "retracted_references",
        "age_adjusted_exempt",
    )
    req_bd_keys = (
        "study_type",
        "identification_strategy",
        "data_era",
        "core_claim",
        "key_variables",
    )

    for d in dossiers:
        slug = d["slug"]
        audited_dt = parse_iso_datetime(d.get("audited_at"))
        assert audited_dt.year >= 2025, f"{slug}: stale audited_at {d.get('audited_at')!r}"
        assert d.get("audit_status") in AUDIT_STATUS_SET, f"{slug}: bad audit_status {d.get('audit_status')!r}"

        ra = d.get("reference_audit")
        assert isinstance(ra, dict), f"{slug}: missing reference_audit"
        for k in req_ref_keys:
            assert k in ra, f"{slug}.reference_audit missing key {k!r}"
        assert isinstance(ra["malformed_dois"], list)
        assert isinstance(ra["retracted_references"], list)
        assert isinstance(ra["age_adjusted_exempt"], bool)

        bd = d.get("breakdown")
        assert isinstance(bd, dict), f"{slug}: missing breakdown"
        for k in req_bd_keys:
            assert k in bd, f"{slug}.breakdown missing key {k!r}"

        assert isinstance(d.get("published_critiques"), list)
        assert isinstance(d.get("flags"), list)


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_audit_02_every_flag_has_verifiable_evidence_and_source_urls(
    data_ctx: DataContext,
) -> None:
    """Every emitted AuditFlag across all 1,000 dossiers has canonical taxonomy, non-empty evidence, and real public URLs."""
    dossiers = list(data_ctx.get_all_dossiers_by_slug().values())
    total_flags = 0

    for d in dossiers:
        slug = d["slug"]
        for idx, fl in enumerate(d["flags"]):
            total_flags += 1
            ctx = f"{slug}.flags[{idx}]"
            assert isinstance(fl, dict), f"{ctx}: flag must be object"
            assert is_canonical_flag_code(fl.get("code")), f"{ctx}: non-canonical code {fl.get('code')!r}"
            assert fl.get("pillar") in AUDIT_PILLAR_SET, f"{ctx}: invalid pillar {fl.get('pillar')!r}"
            assert fl.get("severity") in FLAG_SEVERITY_SET, f"{ctx}: invalid severity {fl.get('severity')!r}"
            assert fl.get("epistemic_tier") in EPISTEMIC_TIER_SET, (
                f"{ctx}: invalid epistemic_tier {fl.get('epistemic_tier')!r}"
            )
            for txt_key in ("title", "summary", "recommended_change"):
                val = fl.get(txt_key)
                assert isinstance(val, str) and len(val.strip()) >= 10, (
                    f"{ctx}.{txt_key} must be >= 10 chars, got {val!r}"
                )
                assert not PLACEHOLDER_RE.search(val), f"{ctx}.{txt_key} contains placeholder text"

            evidence = fl.get("evidence")
            assert isinstance(evidence, dict) and len(evidence) >= 1 and has_non_empty_leaf(evidence), (
                f"{ctx} ({fl.get('code')}): evidence must be non-empty dict with real values, got {evidence!r}"
            )

            urls = fl.get("source_urls")
            assert isinstance(urls, list) and len(urls) >= 1, (
                f"{ctx} ({fl.get('code')}): source_urls must be non-empty list"
            )
            for u in urls:
                assert is_valid_public_url(u), f"{ctx}: invalid/non-public source_url {u!r}"

    assert total_flags > 0, "Expected at least one emitted audit flag across the 1,000-paper corpus"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_audit_03_retraction_watch_reference_and_critique_signals_real(
    data_ctx: DataContext,
) -> None:
    """Real Retraction Watch, Crossref/OpenAlex reference audits, and published critiques ran across the corpus."""
    dossiers = list(data_ctx.get_all_dossiers_by_slug().values())
    cr_nonzero = sum(1 for d in dossiers if d["reference_audit"]["crossref_reference_count"] > 0)
    oa_nonzero = sum(1 for d in dossiers if d["reference_audit"]["openalex_reference_count"] > 0)
    critique_papers = sum(1 for d in dossiers if len(d["published_critiques"]) > 0)

    pillars_seen: set[str] = set()
    codes_seen: set[str] = set()

    for d in dossiers:
        slug = d["slug"]
        for rr in d["reference_audit"]["retracted_references"]:
            for k in ("doi", "title", "rw_record_id", "retraction_date", "reason"):
                assert isinstance(rr.get(k), str) and rr[k].strip(), (
                    f"{slug}: retracted_references entry missing/empty {k!r}"
                )
        for cr in d["published_critiques"]:
            assert isinstance(cr.get("title"), str) and cr["title"].strip(), f"{slug}: critique missing title"
            assert cr.get("category") in CRITIQUE_CATEGORIES, (
                f"{slug}: invalid critique category {cr.get('category')!r}"
            )
            assert isinstance(cr.get("source"), str) and cr["source"].strip(), f"{slug}: critique missing source"
        for fl in d["flags"]:
            pillars_seen.add(fl["pillar"])
            codes_seen.add(fl["code"])

    assert cr_nonzero >= 200, f"Expected >= 200 papers with Crossref reference counts > 0, got {cr_nonzero}"
    assert oa_nonzero >= 700, f"Expected >= 700 papers with OpenAlex reference counts > 0, got {oa_nonzero}"
    assert critique_papers >= 10, f"Expected >= 10 papers with published_critiques, got {critique_papers}"
    assert len(pillars_seen) >= 3, f"Expected >= 3 audit pillars exercised, got {sorted(pillars_seen)}"
    assert len(codes_seen) >= 5, f"Expected >= 5 canonical flag codes exercised, got {sorted(codes_seen)}"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_audit_04_deterministic_audit_status_rules(data_ctx: DataContext) -> None:
    """Every single one of the 1,000 dossiers satisfies the exact deterministic AuditStatus mapping rules."""
    dossiers = list(data_ctx.get_all_dossiers_by_slug().values())
    all_errors: list[str] = []
    for d in dossiers:
        all_errors.extend(verify_dossier_audit_status(d))
    assert not all_errors, (
        f"{len(all_errors)} AuditStatus rule violation(s):\n  " + "\n  ".join(all_errors[:20])
    )


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_audit_05_critical_strict_and_zero_unsubstantiated_fraud(data_ctx: DataContext) -> None:
    """CRITICAL is strictly restricted to DIRECT_RETRACTION / DOCUMENTED_DATA_CODING_ERROR; zero fraud claims on non-retracted papers."""

    def _check_flag(fl: dict[str, Any], ctx: str) -> None:
        code = fl.get("code") or fl.get("flag_code")
        severity = fl.get("severity")
        if severity == "CRITICAL":
            assert code in {"DIRECT_RETRACTION", "DOCUMENTED_DATA_CODING_ERROR"}, (
                f"{ctx}: CRITICAL severity illegally assigned to {code!r}"
            )
        if code == "DIRECT_RETRACTION":
            if "epistemic_tier" in fl:
                assert fl["epistemic_tier"] == "Official Retraction / Publisher Notice", (
                    f"{ctx}: DIRECT_RETRACTION has wrong epistemic_tier {fl['epistemic_tier']!r}"
                )
            ev = fl.get("evidence")
            if isinstance(ev, dict):
                assert any(
                    ev.get(k) for k in ("rw_record_id", "retraction_doi", "source", "retraction_date")
                ), f"{ctx}: DIRECT_RETRACTION evidence missing retraction provenance keys: {ev!r}"
        if code == "DOCUMENTED_DATA_CODING_ERROR":
            if "epistemic_tier" in fl:
                assert fl["epistemic_tier"] == "Published Peer-Reviewed Critique / Coding Error", (
                    f"{ctx}: DOCUMENTED_DATA_CODING_ERROR has wrong epistemic_tier {fl['epistemic_tier']!r}"
                )
            ev = fl.get("evidence")
            if isinstance(ev, dict):
                assert any(
                    ev.get(k) for k in ("critique_doi", "critique_title", "title", "doi")
                ), f"{ctx}: DOCUMENTED_DATA_CODING_ERROR evidence missing critique keys: {ev!r}"
        if code != "DIRECT_RETRACTION":
            for txt_key in ("title", "summary", "recommended_change"):
                txt = str(fl.get(txt_key) or "")
                assert not UNSUBSTANTIATED_FRAUD_RE.search(txt), (
                    f"{ctx} ({code}): unsubstantiated fraud language in {txt_key}: {txt!r}"
                )

    critical_only_codes = {"DIRECT_RETRACTION", "DOCUMENTED_DATA_CODING_ERROR"}
    public_flags = data_ctx.get_public_audit_flags()
    assert len(public_flags) > 0
    checked_public = 0
    for idx, row in enumerate(public_flags):
        if not isinstance(row, dict):
            continue
        if row.get("code") or row.get("flag_code"):
            _check_flag(row, f"audit-flags.json[{idx}]")
            checked_public += 1
        elif isinstance(row.get("flags"), list):
            nested_codes: set[str] = {str(c) for c in (row.get("flag_codes") or []) if c}
            for f_idx, nested in enumerate(row["flags"]):
                if isinstance(nested, dict):
                    _check_flag(nested, f"audit-flags.json[{idx}].flags[{f_idx}]")
                    c = nested.get("code") or nested.get("flag_code")
                    if c:
                        nested_codes.add(str(c))
                    checked_public += 1
            if row.get("highest_severity") == "CRITICAL":
                assert nested_codes & critical_only_codes, (
                    f"audit-flags.json[{idx}]: paper-level CRITICAL highest_severity without "
                    f"DIRECT_RETRACTION / DOCUMENTED_DATA_CODING_ERROR (codes={sorted(nested_codes)})"
                )
        else:
            codes = {str(c) for c in (row.get("flag_codes") or []) if c}
            if row.get("highest_severity") == "CRITICAL":
                assert codes & critical_only_codes, (
                    f"audit-flags.json[{idx}]: paper-level CRITICAL highest_severity without "
                    f"DIRECT_RETRACTION / DOCUMENTED_DATA_CODING_ERROR (flag_codes={sorted(codes)})"
                )
            if "DIRECT_RETRACTION" not in codes:
                for txt_key in ("summary", "recommended_change"):
                    txt = str(row.get(txt_key) or "")
                    assert not UNSUBSTANTIATED_FRAUD_RE.search(txt), (
                        f"audit-flags.json[{idx}]: unsubstantiated fraud language in {txt_key}: {txt!r}"
                    )
            if codes or row.get("highest_severity"):
                checked_public += 1

    assert checked_public > 0, (
        "test_t1_audit_05 executed 0 flag checks on audit-flags.json (unrecognized row schema)"
    )

    if data_ctx.has_local_data:
        for slug, d in data_ctx.get_all_dossiers_by_slug().items():
            for idx, fl in enumerate(d["flags"]):
                _check_flag(fl, f"{slug}.flags[{idx}]")


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_audit_06_dossier_internal_flag_and_severity_invariants(data_ctx: DataContext) -> None:
    """Internal flag_count, flag_codes, highest_severity, has_retraction, cites_retracted_count, critique_count invariants."""
    for slug, d in data_ctx.get_all_dossiers_by_slug().items():
        flags = d["flags"]
        assert d["flag_count"] == len(flags), f"{slug}: flag_count {d['flag_count']} != len(flags) {len(flags)}"
        expected_codes = {f["code"] for f in flags}
        assert set(d["flag_codes"]) == expected_codes, (
            f"{slug}: flag_codes {d['flag_codes']} != {sorted(expected_codes)}"
        )
        if not flags:
            assert d["highest_severity"] is None, f"{slug}: zero flags but highest_severity={d['highest_severity']!r}"
        else:
            expected_highest = max((f["severity"] for f in flags), key=lambda s: SEVERITY_RANK[s])
            assert d["highest_severity"] == expected_highest, (
                f"{slug}: highest_severity {d['highest_severity']!r} != {expected_highest!r}"
            )
        assert d["has_retraction"] == ("DIRECT_RETRACTION" in expected_codes), (
            f"{slug}: has_retraction={d['has_retraction']} disagrees with DIRECT_RETRACTION flag"
        )
        rr_len = len(d["reference_audit"]["retracted_references"])
        assert d["cites_retracted_count"] == rr_len, (
            f"{slug}: cites_retracted_count {d['cites_retracted_count']} != len(retracted_references) {rr_len}"
        )
        if rr_len > 0:
            assert "CITES_RETRACTED_WORK" in expected_codes, (
                f"{slug}: cites {rr_len} retracted work(s) but missing CITES_RETRACTED_WORK flag"
            )
        assert d["critique_count"] == len(d["published_critiques"]), (
            f"{slug}: critique_count {d['critique_count']} != len(published_critiques) {len(d['published_critiques'])}"
        )


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_audit_07_audit_summary_exact_consistency_with_shards(data_ctx: DataContext) -> None:
    """audit-summary.json flag_code_counts, pillar_counts, severity_counts, blast_radius_flows & top_flagged_slugs match shards."""
    audit_summary = data_ctx.get_audit_summary()
    dossiers = data_ctx.get_all_dossiers_by_slug()

    parse_iso_datetime(audit_summary.get("generated_at"))

    code_counter: Counter[str] = Counter()
    pillar_counter: Counter[str] = Counter()
    sev_counter: Counter[str] = Counter()
    for d in dossiers.values():
        for fl in d["flags"]:
            code_counter[fl["code"]] += 1
            pillar_counter[fl["pillar"]] += 1
            sev_counter[fl["severity"]] += 1

    def _nonzero_dict(m: dict[str, Any]) -> dict[str, int]:
        return {k: int(v) for k, v in m.items() if int(v) != 0}

    assert _nonzero_dict(audit_summary["flag_code_counts"]) == dict(code_counter)
    assert _nonzero_dict(audit_summary["pillar_counts"]) == dict(pillar_counter)
    assert _nonzero_dict(audit_summary["severity_counts"]) == dict(sev_counter)

    flows = audit_summary.get("blast_radius_flows")
    assert isinstance(flows, list) and len(flows) >= 1, "blast_radius_flows must be non-empty"
    for edge in flows:
        assert isinstance(edge, dict)
        weight = edge.get("value") if "value" in edge else edge.get("weight", edge.get("count"))
        assert is_finite_number(weight) and weight > 0, f"Invalid blast_radius_flows weight in {edge!r}"

    top_flagged = audit_summary.get("top_flagged_slugs")
    assert isinstance(top_flagged, list) and len(top_flagged) >= 1
    for slug in top_flagged:
        assert slug in dossiers, f"top_flagged_slugs contains unknown slug {slug!r}"
        assert dossiers[slug]["flag_count"] > 0, f"top_flagged_slugs contains clean paper {slug!r}"


# ===========================================================================
# Area 1C: 70 Flagship Live Replications & 4-Regime Evolution (8 Tests)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_rep_01_count_ids_and_file_parity(data_ctx: DataContext) -> None:
    """50<=n<=100 and exact 70 flagship replications REP-01..REP-70 with unique slugs and 70 detail files."""
    reps = data_ctx.get_public_replications()
    assert 50 <= len(reps) <= 100 and len(reps) == 70, f"Expected 70 replications, got {len(reps)}"

    expected_ids = {f"REP-{i:02d}" for i in range(1, 71)}
    actual_ids = {r.get("id") for r in reps}
    assert actual_ids == expected_ids, (
        f"Replication ID set mismatch: missing={sorted(expected_ids - actual_ids)}, extra={sorted(actual_ids - expected_ids)}"
    )
    slugs = [r.get("slug") for r in reps]
    assert len(set(slugs)) == 70, "Duplicate replication slugs detected"

    if data_ctx.has_local_data:
        idx_reps = data_ctx.get_replications_index()
        assert len(idx_reps) == 70
        details = data_ctx.get_all_replication_details()
        idx_slugs = {r["slug"] for r in idx_reps}
        assert set(details.keys()) == idx_slugs, (
            f"replications/*.json mismatch: missing={sorted(idx_slugs - set(details.keys()))}, "
            f"orphaned={sorted(set(details.keys()) - idx_slugs)}"
        )


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_rep_02_all_5_required_providers_live_urls_and_provenance(data_ctx: DataContext) -> None:
    """All 5 mandatory providers (FRED, World Bank, IMF, BIS, OWID) with official live URLs, BIS bulk URLs, ISO fetched_at, obs>0."""
    details = data_ctx.get_all_replication_details()
    assert len(details) == 70

    provider_study_counts: Counter[str] = Counter()
    bis_bulk_studies = 0

    for slug, det in details.items():
        providers = det.get("providers")
        assert isinstance(providers, list) and len(providers) >= 1, f"{slug}: empty providers list"
        for p in providers:
            assert p in ALL_DATA_PROVIDERS, f"{slug}: unknown provider {p!r}"
            provider_study_counts[p] += 1

        sources = det.get("data_sources")
        assert isinstance(sources, list) and len(sources) >= 1, f"{slug}: missing data_sources"
        has_bis_bulk = False
        for src in sources:
            prov = src.get("provider")
            assert prov in ALL_DATA_PROVIDERS, f"{slug}: unknown data_source provider {prov!r}"
            url = src.get("url")
            sid = str(src.get("series_id") or "")
            assert isinstance(url, str) and url_matches_provider(prov, url, sid), (
                f"{slug}: data_source URL {url!r} does not match official domain allowlist for {prov!r} (series_id={sid!r})"
            )
            if prov == "BIS" and "data.bis.org/static/bulk/" in url:
                has_bis_bulk = True
            fetched = parse_iso_datetime(src.get("fetched_at"))
            assert fetched.year >= 2025, f"{slug}: stale fetched_at {src.get('fetched_at')!r}"
            obs = src.get("observation_count")
            assert isinstance(obs, int) and obs > 0, f"{slug}: observation_count must be > 0, got {obs!r}"
            sd = parse_iso_date(src.get("start_date"))
            ed = parse_iso_date(src.get("end_date"))
            assert sd <= ed, f"{slug}: start_date {sd} > end_date {ed}"
            for sk in ("series_id", "label", "transformation"):
                assert isinstance(src.get(sk), str) and src[sk].strip(), f"{slug}: data_source.{sk} empty"
        if has_bis_bulk:
            bis_bulk_studies += 1

    missing_required = REQUIRED_PUBLIC_PROVIDERS - set(provider_study_counts.keys())
    assert not missing_required, f"Missing mandatory public providers: {sorted(missing_required)}"
    assert provider_study_counts["FRED"] >= 15, f"FRED studies {provider_study_counts['FRED']} < 15"
    assert provider_study_counts["World Bank"] >= 10, f"World Bank studies {provider_study_counts['World Bank']} < 10"
    assert provider_study_counts["IMF"] >= 5, f"IMF studies {provider_study_counts['IMF']} < 5"
    assert provider_study_counts["BIS"] >= 4, f"BIS studies {provider_study_counts['BIS']} < 4"
    assert provider_study_counts["OWID"] >= 8, f"OWID studies {provider_study_counts['OWID']} < 8"
    assert bis_bulk_studies >= 3, (
        f"Expected >= 3 BIS studies citing official https://data.bis.org/static/bulk/ URLs, got {bis_bulk_studies}"
    )


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_rep_03_non_empty_time_series_and_chart_specs(data_ctx: DataContext) -> None:
    """Every replication carries valid chart_spec with non-empty numeric series and >=4-point finite sparkline."""
    details = data_ctx.get_all_replication_details()
    assert len(details) == 70

    for slug, det in details.items():
        cs = det.get("chart_spec")
        assert isinstance(cs, dict), f"{slug}: missing chart_spec"
        assert cs.get("archetype") in CHART_ARCHETYPES, f"{slug}: invalid archetype {cs.get('archetype')!r}"
        for k in ("x_label", "y_label", "y_unit"):
            assert isinstance(cs.get(k), str) and cs[k].strip(), f"{slug}.chart_spec.{k} empty"
        series = cs.get("series")
        assert isinstance(series, list) and len(series) >= 1, f"{slug}: chart_spec.series empty"

        valid_series_found = False
        for s in series:
            assert s.get("role") in SERIES_ROLES, f"{slug}: invalid series role {s.get('role')!r}"
            pts = s.get("points")
            assert isinstance(pts, list) and len(pts) >= 2, f"{slug}: series {s.get('id')!r} has < 2 points"
            non_null_finite = 0
            for pt in pts:
                assert isinstance(pt.get("x"), str) and pt["x"].strip()
                y = pt.get("y")
                if y is not None:
                    assert is_finite_number(y), f"{slug}: non-finite point y={y!r}"
                    non_null_finite += 1
            if non_null_finite >= 2:
                valid_series_found = True
        assert valid_series_found, f"{slug}: no chart_spec series has >= 2 finite numeric points"

        spark = det.get("sparkline")
        assert isinstance(spark, list) and len(spark) >= 4, f"{slug}: sparkline needs >= 4 points"
        for pt in spark:
            assert isinstance(pt.get("x"), str) and pt["x"].strip()
            assert is_finite_number(pt.get("y")), f"{slug}: sparkline y must be finite number, got {pt.get('y')!r}"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_rep_04_original_vs_modern_stats_deltas_and_structural_break(
    data_ctx: DataContext,
) -> None:
    """Original vs modern statistics, delta_abs arithmetic consistency, and structural_break_test across all 70."""
    details = data_ctx.get_all_replication_details()
    assert len(details) == 70

    for slug, det in details.items():
        orig_est = det["original_estimate"]
        mod_est = det["modern_estimate"]
        delta_abs = det["delta_abs"]
        assert is_finite_number(orig_est) and is_finite_number(mod_est) and is_finite_number(delta_abs)
        expected_delta = mod_est - orig_est
        tol = max(1e-3, 1e-3 * abs(expected_delta))
        assert abs(expected_delta - delta_abs) <= tol, (
            f"{slug}: delta_abs={delta_abs} != modern({mod_est}) - original({orig_est}) = {expected_delta}"
        )

        stats = det.get("statistics")
        assert isinstance(stats, dict)
        st_orig = stats.get("original")
        st_mod = stats.get("modern")
        st_brk = stats.get("structural_break_test")
        assert isinstance(st_orig, dict) and isinstance(st_mod, dict) and isinstance(st_brk, dict)
        assert isinstance(st_orig.get("n_obs"), int) and st_orig["n_obs"] > 0
        assert isinstance(st_mod.get("n_obs"), int) and st_mod["n_obs"] > 0
        assert abs(float(st_orig["estimate"]) - float(orig_est)) <= 1e-3
        assert abs(float(st_mod["estimate"]) - float(mod_est)) <= 1e-3
        assert st_orig.get("window") == det.get("original_window")
        assert st_mod.get("window") == det.get("modern_window")
        assert isinstance(st_brk.get("test_name"), str) and st_brk["test_name"].strip()


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_rep_05_verdict_taxonomy_providers_rationale_and_9_themes(
    data_ctx: DataContext,
) -> None:
    """5-tier canonical verdict taxonomy (>=3 distinct verdicts), all 5 required providers, 9 themes, and DCO headlines."""
    datasets: list[tuple[str, list[dict[str, Any]]]] = [
        ("downloads/replications-70.json", data_ctx.get_public_replications())
    ]
    if data_ctx.has_local_data:
        datasets.append(("data/generated/replications-index.json", data_ctx.get_replications_index()))

    for label, reps in datasets:
        assert len(reps) == 70, f"{label}: expected 70 replications"
        verdicts_seen: set[str] = set()
        themes_seen: Counter[str] = Counter()
        providers_seen: set[str] = set()

        for r in reps:
            rid = r.get("id", "<missing>")
            verdict = r.get("verdict")
            assert verdict in REPLICATION_VERDICT_SET, f"{label} {rid}: invalid verdict {verdict!r}"
            verdicts_seen.add(verdict)

            theme = r.get("theme")
            assert isinstance(theme, str) and theme.strip(), f"{label} {rid}: empty theme"
            themes_seen[theme] += 1

            provs = r.get("providers")
            assert isinstance(provs, list) and len(provs) >= 1, f"{label} {rid}: empty providers"
            for p in provs:
                assert p in ALL_DATA_PROVIDERS, f"{label} {rid}: unknown provider {p!r}"
                providers_seen.add(p)

            rationale = r.get("verdict_rationale")
            assert isinstance(rationale, str) and len(rationale.strip()) >= 20, (
                f"{label} {rid}: verdict_rationale too short"
            )
            headline = r.get("headline_takeaway")
            assert isinstance(headline, str) and 5 <= len(headline.strip()) <= 120
            assert not headline.strip().endswith("."), (
                f"{label} {rid}: DCO headline_takeaway must not end with full stop: {headline!r}"
            )
            as_of = parse_iso_date(r.get("data_as_of"))
            assert as_of >= parse_iso_date("2025-01-01"), f"{label} {rid}: stale data_as_of {as_of}"
            if "replication_scope" in r:
                assert r["replication_scope"] in REPLICATION_SCOPES

        assert len(verdicts_seen) >= 3, (
            f"{label}: expected >= 3 distinct verdicts across 70 studies, got {sorted(verdicts_seen)}"
        )
        assert REQUIRED_PUBLIC_PROVIDERS <= providers_seen, (
            f"{label}: missing required public providers: {sorted(REQUIRED_PUBLIC_PROVIDERS - providers_seen)}"
        )
        assert len(themes_seen) == 9, (
            f"{label}: expected exactly 9 economic themes, got {len(themes_seen)}: {sorted(themes_seen.keys())}"
        )
        assert all(cnt >= 4 for cnt in themes_seen.values()), (
            f"{label}: every theme must have >= 4 studies; counts={dict(themes_seen)}"
        )


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_rep_06_evolution_four_canonical_regimes(data_ctx: DataContext) -> None:
    """evolution.json defines the exact 4 ordered macro regimes with theses, key_stats, and featured slugs."""
    evo = data_ctx.get_evolution()
    parse_iso_datetime(evo.get("generated_at"))

    regimes = evo.get("regimes")
    assert isinstance(regimes, list) and len(regimes) == 4, (
        f"Expected exactly 4 regimes, got {len(regimes) if isinstance(regimes, list) else type(regimes)}"
    )
    assert [r.get("id") for r in regimes] == CANONICAL_REGIME_IDS, (
        f"Expected regime IDs {CANONICAL_REGIME_IDS}, got {[r.get('id') for r in regimes]}"
    )

    for reg in regimes:
        rid = reg["id"]
        assert isinstance(reg.get("label"), str) and reg["label"].strip()
        assert isinstance(reg.get("years"), str) and reg["years"].strip()
        assert isinstance(reg.get("start_year"), int) and isinstance(reg.get("end_year"), int)
        assert reg["start_year"] < reg["end_year"], f"{rid}: start_year >= end_year"
        assert isinstance(reg.get("editorial_thesis"), str) and len(reg["editorial_thesis"].strip()) >= 50
        stats = reg.get("key_stats")
        assert isinstance(stats, list) and len(stats) >= 2
        for ks in stats:
            for k in ("label", "value", "unit"):
                assert isinstance(ks.get(k), str) and ks[k].strip()
        assert isinstance(reg.get("featured_replication_slugs"), list) and len(reg["featured_replication_slugs"]) >= 1
        assert isinstance(reg.get("featured_paper_slugs"), list) and len(reg["featured_paper_slugs"]) >= 1


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_rep_07_evolution_parallel_bands_and_small_multiples(data_ctx: DataContext) -> None:
    """evolution.json parallel_bands (>=4 multi-decade bands) and small_multiples (locked shared_domain)."""
    evo = data_ctx.get_evolution()
    bands = evo.get("parallel_bands")
    assert isinstance(bands, list) and len(bands) >= 4, (
        f"Expected >= 4 parallel_bands, got {len(bands) if isinstance(bands, list) else 0}"
    )

    for b in bands:
        bid = b.get("id", "<missing>")
        for k in ("id", "title", "unit", "provider_attribution", "linked_replication_slug"):
            assert isinstance(b.get(k), str) and b[k].strip(), f"parallel_band {bid} missing {k!r}"
        pts = b.get("points")
        assert isinstance(pts, list) and len(pts) >= 20, f"parallel_band {bid} needs >= 20 points"
        years = [pt["year"] for pt in pts]
        assert years == sorted(years) and len(set(years)) == len(years), (
            f"parallel_band {bid}: years must be strictly ascending"
        )
        assert min(years) <= 1980 and max(years) >= 2022, (
            f"parallel_band {bid}: expected span <=1980..>=2022, got {min(years)}..{max(years)}"
        )
        finite_vals = [pt["value"] for pt in pts if pt.get("value") is not None]
        assert len(finite_vals) >= 15 and all(is_finite_number(v) for v in finite_vals)

    multiples = evo.get("small_multiples")
    assert isinstance(multiples, list) and len(multiples) >= 1
    for grp in multiples:
        dom = grp.get("shared_domain")
        assert isinstance(dom, list) and len(dom) == 2 and is_finite_number(dom[0]) and is_finite_number(dom[1])
        assert dom[0] < dom[1], f"small_multiples {grp.get('id')}: invalid shared_domain {dom}"
        panels = grp.get("panels")
        assert isinstance(panels, list) and len(panels) >= 2
        for pan in panels:
            assert pan.get("verdict") in REPLICATION_VERDICT_SET
            assert isinstance(pan.get("linked_replication_slug"), str) and pan["linked_replication_slug"].strip()
            assert isinstance(pan.get("points"), list) and len(pan["points"]) >= 2


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_internal_shards
def test_t1_rep_08_evolution_theme_scorecard_sums_to_70(data_ctx: DataContext) -> None:
    """evolution.json theme_scorecard has all 9 themes summing strictly to 70 and matching replications-index.json."""
    evo = data_ctx.get_evolution()
    reps = data_ctx.get_replications_index()
    scorecard = evo.get("theme_scorecard")
    assert isinstance(scorecard, list) and len(scorecard) == 9, (
        f"Expected 9 themes in theme_scorecard, got {len(scorecard) if isinstance(scorecard, list) else 0}"
    )

    verdict_field_map = {
        "Confirmed": "confirmed",
        "Partially Confirmed / Attenuated": "partial",
        "Regime Shifted / Evolved": "regime_shifted",
        "Refuted / Reversed": "refuted",
        "Data Revised / Method Contested": "data_revised",
    }
    expected_by_theme: dict[str, Counter[str]] = {}
    for r in reps:
        t = r["theme"]
        expected_by_theme.setdefault(t, Counter())
        expected_by_theme[t][verdict_field_map[r["verdict"]]] += 1
        expected_by_theme[t]["total"] += 1

    grand_total = 0
    seen_themes: set[str] = set()
    for row in scorecard:
        theme = row["theme"]
        assert theme not in seen_themes, f"Duplicate theme {theme!r} in theme_scorecard"
        seen_themes.add(theme)
        buckets = ("confirmed", "partial", "regime_shifted", "refuted", "data_revised")
        vals = [int(row[b]) for b in buckets]
        assert all(v >= 0 for v in vals), f"Negative count in theme_scorecard row {row}"
        assert sum(vals) == int(row["total"]), f"Theme {theme!r}: bucket sum {sum(vals)} != total {row['total']}"
        grand_total += int(row["total"])

        assert theme in expected_by_theme, f"Scorecard theme {theme!r} not in replications-index.json"
        for b in (*buckets, "total"):
            assert int(row[b]) == expected_by_theme[theme][b], (
                f"Theme {theme!r}.{b}: scorecard={row[b]} != replications-index={expected_by_theme[theme][b]}"
            )

    assert grand_total == 70, f"theme_scorecard grand total is {grand_total}, expected 70"
    assert seen_themes == set(expected_by_theme.keys())


# ===========================================================================
# Area 1D: Bulk Downloadable Files (6 Tests)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_dl_01_all_7_download_files_present_and_parseable(data_ctx: DataContext) -> None:
    """All 7 bulk download files exist and parse strictly as UTF-8 JSON or RFC-4180 CSV."""
    for fname in DOWNLOAD_ALL_FILENAMES:
        raw = data_ctx.get_download_bytes(fname)
        assert len(raw) > 50, f"Download bundle {fname} unexpectedly tiny ({len(raw)} bytes)"
        if fname.endswith(".json"):
            data_ctx.get_download_json(fname)
        else:
            headers, rows = data_ctx.get_download_csv(fname)
            assert len(headers) >= 4, f"{fname}: expected >= 4 CSV columns, got {headers}"
            assert len(rows) > 0, f"{fname}: CSV has 0 data rows"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_dl_02_corpus_downloads_headers_and_1000_row_parity(data_ctx: DataContext) -> None:
    """corpus-1000.{json,csv} both have exact 1,000 rows, required columns, and exact slug/rank parity."""
    corpus_json = data_ctx.get_public_corpus_records()
    headers, csv_rows = data_ctx.get_download_csv("corpus-1000.csv")

    assert len(corpus_json) == 1000, f"corpus-1000.json has {len(corpus_json)} rows, expected 1000"
    assert len(csv_rows) == 1000, f"corpus-1000.csv has {len(csv_rows)} rows, expected 1000"

    header_set = set(headers)
    for col in ("rank", "slug", "doi", "title", "year", "journal", "field", "citations_openalex", "audit_status", "flag_count"):
        assert col in header_set, f"corpus-1000.csv missing required column {col!r}; headers={headers}"
    assert ("authors_short" in header_set) or ("authors" in header_set), (
        f"corpus-1000.csv missing authors column; headers={headers}"
    )

    json_slugs = [r["slug"] for r in corpus_json]
    csv_slugs = [r["slug"] for r in csv_rows]
    assert csv_slugs == json_slugs, "corpus-1000.csv slug ordering/set differs from corpus-1000.json"

    if data_ctx.has_local_data:
        idx_slugs = [r["slug"] for r in data_ctx.get_studies_index()]
        assert csv_slugs == idx_slugs, "corpus-1000.csv differs from data/generated/studies-index.json"


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_dl_03_audit_flags_downloads_headers_and_shard_parity(data_ctx: DataContext) -> None:
    """audit-flags.{json,csv} parity, required columns, valid corpus slugs, and exact shard reconciliation."""
    flags_json = data_ctx.get_public_audit_flags()
    headers, csv_rows = data_ctx.get_download_csv("audit-flags.csv")
    corpus_slugs = {r["slug"] for r in data_ctx.get_public_corpus_records()}

    assert len(flags_json) > 0, "audit-flags.json is empty"
    assert len(csv_rows) == len(flags_json), (
        f"audit-flags.csv rows ({len(csv_rows)}) != audit-flags.json rows ({len(flags_json)})"
    )

    header_set = set(headers)
    slug_col = "paper_slug" if "paper_slug" in header_set else ("slug" if "slug" in header_set else None)
    assert slug_col is not None, f"audit-flags.csv missing slug/paper_slug column; headers={headers}"
    is_flag_grain = ("code" in header_set) or ("flag_code" in header_set)
    assert is_flag_grain or ("flag_codes" in header_set), (
        f"audit-flags.csv missing code/flag_code/flag_codes column; headers={headers}"
    )
    assert ("severity" in header_set) or ("highest_severity" in header_set)

    for row in csv_rows:
        assert row[slug_col] in corpus_slugs, f"audit-flags.csv references unknown slug {row[slug_col]!r}"

    if data_ctx.has_local_data:
        dossiers = data_ctx.get_all_dossiers_by_slug()
        if is_flag_grain:
            expected_pairs = Counter(
                (slug, fl["code"]) for slug, d in dossiers.items() for fl in d["flags"]
            )
            code_col = "code" if "code" in header_set else "flag_code"
            csv_pairs = Counter((r[slug_col], r[code_col]) for r in csv_rows)
            assert csv_pairs == expected_pairs, (
                f"audit-flags.csv (slug, code) multiset mismatch vs shards "
                f"(csv={sum(csv_pairs.values())}, shards={sum(expected_pairs.values())})"
            )
        else:
            expected_flagged = {slug for slug, d in dossiers.items() if d["flag_count"] > 0}
            csv_flagged = {r[slug_col] for r in csv_rows}
            assert csv_flagged == expected_flagged


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_dl_04_replications_downloads_headers_and_70_row_parity(data_ctx: DataContext) -> None:
    """replications-70.{json,csv} both have exact 70 rows, required columns, and exact ID/slug/verdict parity."""
    reps_json = data_ctx.get_public_replications()
    headers, csv_rows = data_ctx.get_download_csv("replications-70.csv")

    assert len(reps_json) == 70, f"replications-70.json has {len(reps_json)} rows, expected 70"
    assert len(csv_rows) == 70, f"replications-70.csv has {len(csv_rows)} rows, expected 70"

    header_set = set(headers)
    for col in (
        "id",
        "slug",
        "title",
        "paper_slug",
        "paper_doi",
        "theme",
        "providers",
        "original_estimate",
        "modern_estimate",
        "delta_abs",
        "verdict",
        "data_as_of",
    ):
        assert col in header_set, f"replications-70.csv missing required column {col!r}; headers={headers}"

    json_triples = [(r["id"], r["slug"], r["verdict"]) for r in reps_json]
    csv_triples = [(r["id"], r["slug"], r["verdict"]) for r in csv_rows]
    assert csv_triples == json_triples, "replications-70.csv differs from replications-70.json"

    if data_ctx.has_local_data:
        idx_triples = [(r["id"], r["slug"], r["verdict"]) for r in data_ctx.get_replications_index()]
        assert csv_triples == idx_triples


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.data_public
def test_t1_dl_05_downloads_manifest_sha256_matches_all_bundles(data_ctx: DataContext) -> None:
    """downloads/manifest.json SHA-256 digests match all 6 CSV/JSON download bundles byte-for-byte."""
    manifest = data_ctx.get_downloads_manifest()
    info = extract_manifest_info(manifest)

    assert info.timestamp is not None, "downloads/manifest.json missing build timestamp"
    ts = parse_iso_datetime(info.timestamp)
    assert ts.year >= 2025
    assert not info.duplicate_conflicts, f"Duplicate conflicting manifest entries: {info.duplicate_conflicts}"

    for fname in DOWNLOAD_DATA_FILENAMES:
        found = resolve_manifest_entry(info.entries, fname)
        assert found is not None, f"downloads/manifest.json missing entry for {fname!r}"
        key, meta = found
        digest = meta.get("sha256")
        assert isinstance(digest, str) and SHA256_RE.match(digest), (
            f"downloads/manifest.json entry {key!r} has invalid SHA-256: {digest!r}"
        )
        raw = data_ctx.get_download_bytes(fname)
        actual_sha = sha256_bytes(raw)
        assert digest == actual_sha, (
            f"SHA-256 mismatch for downloads/{fname}: manifest={digest}, actual={actual_sha}"
        )
        if meta.get("bytes") is not None:
            assert int(meta["bytes"]) == len(raw), (
                f"Byte size mismatch for downloads/{fname}: manifest={meta['bytes']}, actual={len(raw)}"
            )


@pytest.mark.tier1
@pytest.mark.data
@pytest.mark.web
@pytest.mark.data_internal_shards
def test_t1_dl_06_local_and_http_download_bytes_identical(data_ctx: DataContext) -> None:
    """In full local+http mode, bytes served over HTTP /data/downloads/* match disk public/data/downloads/* identically."""
    assert data_ctx.config.downloads_dir is not None
    for fname in DOWNLOAD_ALL_FILENAMES:
        disk_bytes = (data_ctx.config.downloads_dir / fname).read_bytes()
        resp = data_ctx.get_download_http_response(fname)
        assert resp.status_code == 200, f"HTTP GET /data/downloads/{fname} returned {resp.status_code}"
        assert sha256_bytes(resp.content) == sha256_bytes(disk_bytes), (
            f"HTTP body differs from disk for /data/downloads/{fname}"
        )
