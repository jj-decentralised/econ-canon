"""Offline strict Pydantic v2 validation tests for models.py."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models import (
    AuthorInfo,
    CitationMetrics,
    CorpusManifest,
    FlagshipAnchorSummary,
    FunnelCounts,
    OpenAccessInfo,
    ProviderStats,
    QualityMetrics,
    RawCorpusPaper,
    YearlyCitationCount,
)


def _valid_paper_dict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "rank": 1,
        "slug": "reinhart-2010-growth-time-debt",
        "paper_id": "W2157028860",
        "doi": "10.1257/aer.100.2.573",
        "nber_wp_id": "w15639",
        "repec_handle": "RePEc:aea:aecrev:v:100:y:2010:i:2:p:573-78",
        "title": "Growth in a Time of Debt",
        "authors": [
            {"name": "Carmen M. Reinhart", "orcid": "0000-0003-4355-1411", "institution": "Harvard University"},
            {"name": "Kenneth S. Rogoff", "orcid": None, "institution": "Harvard University"},
        ],
        "authors_short": "Reinhart & Rogoff",
        "year": 2010,
        "decade": "2010s",
        "journal": "American Economic Review",
        "issn": "0002-8282",
        "repec_journal_if": 86.051,
        "field": "Fiscal Policy & Public Finance",
        "primary_topic": "Fiscal Policies and Political Economy",
        "citations": {
            "openalex": 4590,
            "crossref": 1863,
            "repec": 1100,
            "fwci": 297.45,
            "percentile": 0.9999,
            "citation_velocity": 286.88,
            "counts_by_year": [
                {"year": 2024, "count": 410},
                {"year": 2025, "count": 450},
                {"year": 2026, "count": 320},
            ],
        },
        "abstract": "We study economic growth and inflation at different levels of government and external debt.",
        "open_access": {"is_oa": True, "status": "green", "url": "https://www.nber.org/papers/w15639.pdf"},
        "referenced_works_count_oa": 2,
        "referenced_works_oa": ["W1528857264", "W2047560619"],
        "is_retracted_oa": False,
        "is_pulled_oa": False,
        "pull_notice_works_oa": [],
        "flagship_replication_ids": ["REP-19"],
        "sources_matched": ["anchor", "crossref", "nber", "openalex", "repec"],
    }
    base.update(overrides)
    return base


class TestRawCorpusPaperSchema:
    def test_accepts_valid_26_key_record(self) -> None:
        paper = RawCorpusPaper.model_validate(_valid_paper_dict())
        dumped = paper.model_dump()
        assert len(dumped) == 26
        assert paper.rank == 1
        assert paper.open_access.status == "green"

    def test_rejects_extra_keys(self) -> None:
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(unexpected_field=123))

    def test_rejects_bad_slug_and_overlong_slug(self) -> None:
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(slug="Invalid_Slug!"))
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(slug="a" * 73))

    def test_rejects_uppercase_or_prefixed_doi(self) -> None:
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(doi="10.1257/AER.100.2.573"))
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(doi="https://doi.org/10.1257/aer.100.2.573"))

    def test_rejects_malformed_orcid(self) -> None:
        with pytest.raises(ValidationError):
            AuthorInfo(name="Test Author", orcid="https://orcid.org/0000-0001-0002-0003")

    def test_rejects_mismatched_decade(self) -> None:
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(year=2010, decade="2000s"))

    def test_rejects_descending_counts_by_year(self) -> None:
        with pytest.raises(ValidationError):
            CitationMetrics(
                openalex=100,
                citation_velocity=10.0,
                counts_by_year=[
                    YearlyCitationCount(year=2026, count=50),
                    YearlyCitationCount(year=2025, count=50),
                ],
            )

    def test_rejects_invalid_field_bucket(self) -> None:
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(field="Astrophysics"))

    def test_rejects_rank_bounds(self) -> None:
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(rank=0))
        with pytest.raises(ValidationError):
            RawCorpusPaper.model_validate(_valid_paper_dict(rank=1001))

    def test_rejects_wrong_open_access_keys(self) -> None:
        with pytest.raises(ValidationError):
            OpenAccessInfo.model_validate({"is_oa": True, "oa_status": "green", "oa_url": None})

    def test_validates_corpus_manifest(self) -> None:
        manifest = CorpusManifest(
            pipeline_version="1.0.0",
            schema_version="raw_corpus_paper_v1",
            mode="mode_a_keyless",
            reference_year=2026,
            run_started_at="2026-12-30T19:00:00Z",
            run_completed_at="2026-12-30T19:08:00Z",
            duration_seconds=480.0,
            output_file="data/intermediate/corpus_1000.json",
            output_sha256="a" * 64,
            output_bytes=1024,
            corpus_count=1000,
            flagship_anchors=FlagshipAnchorSummary(
                expected=70, covered=70, unique_anchor_papers=70, missing_ids=[]
            ),
            providers={
                "crossref": ProviderStats(requests_live=47, cache_misses=47),
                "repec": ProviderStats(requests_live=2, cache_misses=2),
                "openalex": ProviderStats(requests_live=1800, cache_misses=1800, credits_used=0),
            },
            funnel_counts=FunnelCounts(
                anchors_seeded=70,
                companion_classics_seeded=49,
                crossref_journals_raw=4400,
                crossref_nber_raw=600,
                repec_items_raw=5688,
                repec_items_after_handle_filter=5371,
                repec_classics_resolved=400,
                pre_dedup_candidates=2200,
                pass1_doi_merges=100,
                pass2_openalex_wid_merges=20,
                pass3_fuzzy_merges=50,
                post_dedup_unique=2030,
                excluded_total=80,
                excluded_by_reason={"paratext": 10, "non_econ_domain": 70},
                eligible_pool=1950,
                final_corpus_count=1000,
            ),
            quality_metrics=QualityMetrics(
                with_openalex_id=999,
                with_crossref_fallback_id=1,
                with_abstract=900,
                with_nber_wp_id=200,
                with_repec_handle=700,
                retracted_oa_count=0,
                pulled_oa_count=0,
                citations_openalex_min=43,
                citations_openalex_median=2500.0,
                citations_openalex_max=118404,
                field_counts={"Macroeconomic Growth & Institutions": 100},
                decade_counts={"2010s": 250},
            ),
        )
        assert manifest.corpus_count == 1000


def test_anchor_and_config_registries_integrity() -> None:
    from anchor_papers import FLAGSHIP_ANCHORS
    from config import (
        CORE_43_ISSNS,
        FIELD_TAXONOMY,
        JOURNAL_SPECS,
        MULTIDISCIPLINARY_ISSNS,
        TOP_44_ISSNS,
    )

    assert len(JOURNAL_SPECS) == 44
    assert len(CORE_43_ISSNS) == 43
    assert MULTIDISCIPLINARY_ISSNS == {"0025-1909"}
    assert len(TOP_44_ISSNS) == 44

    assert len(FLAGSHIP_ANCHORS) == 70
    assert {a.rep_id for a in FLAGSHIP_ANCHORS} == {f"REP-{i:02d}" for i in range(1, 71)}
    assert len({a.doi for a in FLAGSHIP_ANCHORS}) == 70
    assert len({a.openalex_id for a in FLAGSHIP_ANCHORS}) == 70
    assert all(a.doi == a.doi.lower() for a in FLAGSHIP_ANCHORS)
    assert all(a.field in FIELD_TAXONOMY for a in FLAGSHIP_ANCHORS)

