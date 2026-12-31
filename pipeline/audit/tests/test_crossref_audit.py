"""Unit tests for Pillars 1 & 2 (Crossref updated-by/update-to, reference integrity, RW O(1) scan)."""

from __future__ import annotations

from datetime import date

from crossref_audit import (
    audit_pillars_1_and_2,
    compute_cited_timing,
    merge_citing_errata_into_pillar1,
)
from models import (
    CritiqueDetail,
    PublishedCritiqueRecord,
    RawAuthor,
    RawCitations,
    RawCorpusPaper,
    RawOpenAccess,
    RawYearCount,
)
from retraction_watch import ResolvedRWEntry, RetractionWatchIndex


def _make_paper(
    doi: str = "10.1257/aer.2015.001",
    year: int = 2015,
    referenced_works_count_oa: int = 20,
    is_retracted_oa: bool = False,
    is_pulled_oa: bool = False,
    nber_wp_id: str | None = None,
) -> RawCorpusPaper:
    return RawCorpusPaper(
        rank=10,
        slug="test-2015-sample-paper",
        paper_id="W1234567890",
        doi=doi,
        nber_wp_id=nber_wp_id,
        repec_handle=None,
        title="Sample Empirical Paper",
        authors=[RawAuthor(name="Jane Doe")],
        authors_short="Doe",
        year=year,
        decade=f"{(year // 10) * 10}s",
        journal="American Economic Review",
        issn="0002-8282",
        repec_journal_if=86.0,
        field="Macroeconomic Growth & Institutions",
        primary_topic="Economic Growth",
        citations=RawCitations(
            openalex=500,
            crossref=300,
            repec=100,
            fwci=5.0,
            percentile=0.99,
            citation_velocity=45.0,
            counts_by_year=[RawYearCount(year=2025, count=50)],
        ),
        abstract="We examine empirical patterns across countries.",
        open_access=RawOpenAccess(is_oa=False, status="closed", url=None),
        referenced_works_count_oa=referenced_works_count_oa,
        referenced_works_oa=[f"W{i}" for i in range(referenced_works_count_oa)],
        is_retracted_oa=is_retracted_oa,
        is_pulled_oa=is_pulled_oa,
        pull_notice_works_oa=[],
        flagship_replication_ids=[],
        sources_matched=["crossref", "openalex"],
    )


def _empty_rw_index() -> RetractionWatchIndex:
    return RetractionWatchIndex(
        total_rows=1,
        unique_original_dois=0,
        econ_finance_rows=0,
        active_retraction={},
        active_eoc={},
        correction_only={},
        reinstated={},
    )


def test_pillar1_dedup_elsevier_erratum_vs_rw_retraction_and_ignore_benign() -> None:
    paper = _make_paper(doi="10.1016/j.micpro.2021.103826", year=2021)
    # Same notice DOI labeled "erratum" by publisher and "retraction" by Retraction Watch,
    # plus benign "new_version" and non-self "update-to" -> MUST emit ONLY 1 DIRECT_RETRACTION!
    crossref_msg = {
        "updated-by": [
            {
                "DOI": "10.1016/j.micpro.2024.105043",
                "type": "erratum",
                "label": "Erratum",
                "source": "publisher",
                "updated": {"date-parts": [[2024, 5, 1]]},
            },
            {
                "DOI": "10.1016/j.micpro.2024.105043",
                "type": "retraction",
                "label": "Retraction",
                "source": "retraction-watch",
                "record-id": "77777",
                "updated": {"date-parts": [[2024, 5, 1]]},
            },
            {
                "DOI": "10.1016/benign.v2",
                "type": "new_version",
                "label": "New Version",
                "source": "publisher",
            },
            {
                "DOI": "10.1016/benign.comment",
                "type": "comment",
                "source": "publisher",
            },
        ],
        "update-to": [
            # Points to ANOTHER paper -> MUST be ignored!
            {"DOI": "10.1016/other.paper", "type": "retraction"},
        ],
        "reference-count": 0,
        "reference": [],
    }
    _, flags = audit_pillars_1_and_2(paper, crossref_msg, _empty_rw_index())
    codes = [f.code for f in flags]
    assert "DIRECT_RETRACTION" in codes
    assert "FORMAL_CORRIGENDUM_ERRATUM" not in codes
    ret_flag = next(f for f in flags if f.code == "DIRECT_RETRACTION")
    assert ret_flag.severity == "CRITICAL"
    assert ret_flag.evidence["rw_record_id"] == "77777"
    assert "10.1016/j.micpro.2024.105043" == ret_flag.evidence["retraction_doi"]


def test_pillar1_self_referential_update_to_and_eoc_hyphen_normalization() -> None:
    paper = _make_paper(doi="10.1016/j.test.2020.01", year=2020)
    crossref_msg = {
        "updated-by": [
            {
                "DOI": "10.1016/eoc.notice",
                "type": "expression-of-concern",
                "updated": {"date-parts": [[2022, 4, 15]]},
            }
        ],
        "update-to": [
            {
                "DOI": "10.1016/j.test.2020.01",
                "type": "Corrigendum",
                "updated": {"date-parts": [[2021, 2, 1]]},
            }
        ],
        "reference-count": 0,
        "reference": [],
    }
    _, flags = audit_pillars_1_and_2(paper, crossref_msg, _empty_rw_index())
    codes = {f.code for f in flags}
    assert "EXPRESSION_OF_CONCERN" in codes
    assert "FORMAL_CORRIGENDUM_ERRATUM" in codes


def test_merge_citing_errata_deduplicates_notice_doi() -> None:
    paper = _make_paper(doi="10.1257/aer.2010.001", year=2010)
    crossref_msg = {
        "updated-by": [
            {
                "DOI": "10.1257/aer.2011.err1",
                "type": "erratum",
                "updated": {"date-parts": [[2011, 6, 1]]},
            }
        ],
        "reference-count": 0,
        "reference": [],
    }
    _, flags = audit_pillars_1_and_2(paper, crossref_msg, _empty_rw_index())
    errata = [
        CritiqueDetail(
            record=PublishedCritiqueRecord(
                doi="10.1257/aer.2011.err1",  # Duplicate of Pillar 1 notice DOI!
                title="Erratum to Sample Paper",
                year=2011,
                journal="AER",
                citations=5,
                category="erratum",
                source="crossref_openalex",
            ),
            source_url="https://doi.org/10.1257/aer.2011.err1",
            verified_via="B1a:title_exact",
        ),
        CritiqueDetail(
            record=PublishedCritiqueRecord(
                doi="10.1257/aer.2012.err2",  # Second distinct erratum!
                title="Corrigendum to Sample Paper",
                year=2012,
                journal="AER",
                citations=2,
                category="erratum",
                source="crossref_openalex",
            ),
            source_url="https://doi.org/10.1257/aer.2012.err2",
            verified_via="B1a:title_exact",
        ),
    ]
    merged = merge_citing_errata_into_pillar1(flags, errata, paper)
    err_flags = [f for f in merged if f.code == "FORMAL_CORRIGENDUM_ERRATUM"]
    assert len(err_flags) == 1
    assert len(err_flags[0].evidence["notices"]) == 2


def test_pillar2_cites_retracted_excludes_reinstated_and_computes_timing() -> None:
    rw_idx = RetractionWatchIndex(
        total_rows=3,
        unique_original_dois=3,
        econ_finance_rows=2,
        active_retraction={
            "10.1111/bad.2010": ResolvedRWEntry(
                doi="10.1111/bad.2010",
                status="active_retraction",
                title="Retracted Study",
                primary_record_id="55501",
                record_ids=("55501",),
                retraction_doi="10.1111/bad.ret",
                retraction_date=date(2014, 3, 1),
                retraction_date_iso="2014-03-01",
                reason="Falsification/Fabrication of Data",
                row_count=1,
            )
        },
        active_eoc={},
        correction_only={
            "10.1111/corr.2010": ResolvedRWEntry(
                doi="10.1111/corr.2010",
                status="correction_only",
                title="Corrected Only",
                primary_record_id="55502",
                record_ids=("55502",),
                retraction_doi=None,
                retraction_date=date(2012, 1, 1),
                retraction_date_iso="2012-01-01",
                reason="Error in Text",
                row_count=1,
            )
        },
        reinstated={
            "10.1111/reinst.2010": ResolvedRWEntry(
                doi="10.1111/reinst.2010",
                status="reinstated",
                title="Reinstated Paper",
                primary_record_id="55503",
                record_ids=("55503",),
                retraction_doi=None,
                retraction_date=date(2013, 1, 1),
                retraction_date_iso="2013-01-01",
                reason="Error by Publisher",
                row_count=2,
            )
        },
    )

    paper = _make_paper(year=2015, referenced_works_count_oa=5)
    crossref_msg = {
        "issued": {"date-parts": [[2015, 6, 1]]},
        "reference-count": 5,
        "reference": [
            {"key": "r1", "DOI": "10.1111/BAD.2010"},
            {"key": "r2", "DOI": "10.1111/reinst.2010"},
            {"key": "r3", "DOI": "10.1111/corr.2010"},
            {
                "key": "r4",
                "DOI": "10.1002/(SICI)1099-1255(199803/04)13:2<163::AID-JAE460>3.0.CO;2-Y",
            },
            {"key": "r5", "unstructured": "Book without DOI"},
        ],
    }

    ref_audit, flags = audit_pillars_1_and_2(paper, crossref_msg, rw_idx)
    assert ref_audit.malformed_dois == []  # Wiley SICI DOI is valid!
    assert len(ref_audit.retracted_references) == 1
    assert ref_audit.retracted_references[0].doi == "10.1111/bad.2010"
    assert ref_audit.retracted_references[0].rw_record_id == "55501"
    cites_flag = next(f for f in flags if f.code == "CITES_RETRACTED_WORK")
    assert cites_flag.severity == "HIGH"
    assert cites_flag.evidence["cited_works"][0]["cited_before_or_after_retraction"] == "after_retraction"


def test_pillar2_age_adjusted_exempt_and_low_resolution_severities() -> None:
    rw_idx = _empty_rw_index()
    # Pre-1995 paper with 20 refs and 0 DOIs -> age_adjusted_exempt=True -> NO LOW_REFERENCE_RESOLUTION
    classic = _make_paper(year=1979, referenced_works_count_oa=20)
    cr_classic = {
        "reference-count": 20,
        "reference": [{"key": f"r{i}"} for i in range(20)],
    }
    ra_classic, flags_classic = audit_pillars_1_and_2(classic, cr_classic, rw_idx)
    assert ra_classic.age_adjusted_exempt is True
    assert "LOW_REFERENCE_RESOLUTION" not in {f.code for f in flags_classic}

    # Post-1995 paper with 20 refs and 6 valid DOIs (0.30) -> LOW severity
    modern_low = _make_paper(year=2010, referenced_works_count_oa=20)
    cr_low = {
        "reference-count": 20,
        "reference": [
            *[{"key": f"r{i}", "DOI": f"10.1257/ref.{i}"} for i in range(6)],
            *[{"key": f"u{i}"} for i in range(14)],
        ],
    }
    ra_low, flags_low = audit_pillars_1_and_2(modern_low, cr_low, rw_idx)
    assert ra_low.age_adjusted_exempt is False
    assert ra_low.resolved_ratio == 0.3
    low_flag = next(f for f in flags_low if f.code == "LOW_REFERENCE_RESOLUTION")
    assert low_flag.severity == "LOW"

    # Post-1995 paper with 20 refs and 2 valid DOIs (0.10) + 1 malformed -> MEDIUM severity
    cr_med = {
        "reference-count": 20,
        "reference": [
            {"key": "r0", "DOI": "10.1257/ref.0"},
            {"key": "r1", "DOI": "10.1257/ref.1"},
            {"key": "r2", "DOI": "https://doi.org/bad-prefix"},
            *[{"key": f"u{i}"} for i in range(17)],
        ],
    }
    ra_med, flags_med = audit_pillars_1_and_2(modern_low, cr_med, rw_idx)
    assert ra_med.malformed_dois == ["https://doi.org/bad-prefix"]
    med_flag = next(f for f in flags_med if f.code == "LOW_REFERENCE_RESOLUTION")
    assert med_flag.severity == "MEDIUM"

    # CITATION_METADATA_DISCREPANCY: CR=0 vs OA=50 -> INFO
    cr_disc = {"reference-count": 0, "reference": []}
    paper_disc = _make_paper(year=2010, referenced_works_count_oa=50)
    ra_disc, flags_disc = audit_pillars_1_and_2(paper_disc, cr_disc, rw_idx)
    assert ra_disc.age_adjusted_exempt is True
    assert "LOW_REFERENCE_RESOLUTION" not in {f.code for f in flags_disc}
    disc_flag = next(f for f in flags_disc if f.code == "CITATION_METADATA_DISCREPANCY")
    assert disc_flag.severity == "INFO"


def test_compute_cited_timing_cases() -> None:
    assert compute_cited_timing([2010], date(2015, 5, 1)) == "before_retraction"
    assert compute_cited_timing([2016], date(2015, 5, 1)) == "after_retraction"
    assert compute_cited_timing([2015], date(2015, 5, 1)) == "same_year_uncertain"
    assert compute_cited_timing([2015, 3], date(2015, 5, 1)) == "before_retraction"
    assert compute_cited_timing([2015, 8], date(2015, 5, 1)) == "after_retraction"
    assert compute_cited_timing([2015], None) == "unknown_date"
    assert compute_cited_timing([2015], date(1756, 6, 24)) == "unknown_date"


def test_closed_reference_list_sets_resolved_ratio_none() -> None:
    """Closed Crossref reference deposit (reference-count > 0, no reference array) -> resolved_ratio is None."""
    paper = _make_paper(year=2018, referenced_works_count_oa=50)
    crossref_msg = {"reference-count": 50}
    ra, flags = audit_pillars_1_and_2(paper, crossref_msg, _empty_rw_index())
    assert ra.crossref_reference_count == 50
    assert ra.refs_with_doi == 0
    assert ra.resolved_ratio is None
    assert "LOW_REFERENCE_RESOLUTION" not in {f.code for f in flags}


def test_merge_citing_errata_skips_direct_retraction_doi_and_dedups_doiless_titles() -> None:
    paper = _make_paper(doi="10.1016/j.test.2020.001", year=2020, referenced_works_count_oa=0)
    cr_msg = {
        "updated-by": [
            {
                "DOI": "10.1016/j.test.2022.ret",
                "type": "retraction",
                "source": "retraction-watch",
                "updated": {"date-parts": [[2022, 3, 1]]},
            }
        ],
        "reference-count": 0,
        "reference": [],
    }
    _, flags = audit_pillars_1_and_2(paper, cr_msg, _empty_rw_index())
    ret_erratum = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1016/j.test.2022.ret",
            title="Retraction note to Sample Empirical Paper",
            year=2022,
            journal="Test Journal",
            citations=0,
            category="erratum",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1016/j.test.2022.ret",
        verified_via="B1a:title_exact",
    )
    merged = merge_citing_errata_into_pillar1(flags, [ret_erratum], paper)
    assert [f.code for f in merged] == ["DIRECT_RETRACTION"]

    # DOI-less duplicate errata titles in the else branch deduplicate to 1 notice
    dup1 = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi=None,
            title="Erratum: Sample Empirical Paper",
            year=2021,
            journal="Test Journal",
            citations=0,
            category="erratum",
            source="crossref_openalex",
        ),
        source_url="https://openalex.org/W111",
        verified_via="B1a:title_exact",
    )
    dup2 = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi=None,
            title="erratum: sample empirical paper",
            year=2021,
            journal="Test Journal",
            citations=0,
            category="erratum",
            source="crossref_openalex",
        ),
        source_url="https://openalex.org/W222",
        verified_via="B1a:title_exact",
    )
    merged_else = merge_citing_errata_into_pillar1([], [dup1, dup2], paper)
    assert len(merged_else) == 1
    assert merged_else[0].code == "FORMAL_CORRIGENDUM_ERRATUM"
    assert len(merged_else[0].evidence["notices"]) == 1


def test_crossref_bool_int_guards() -> None:
    paper = _make_paper(year=2015, referenced_works_count_oa=5)
    cr_msg = {
        "issued": {"date-parts": [[True, False]]},
        "reference-count": True,
        "reference": [],
    }
    ra, _ = audit_pillars_1_and_2(paper, cr_msg, _empty_rw_index())
    assert ra.crossref_reference_count == 0

