"""Strict Pydantic v2 data models for M1 corpus acquisition and manifest output."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config import ALLOWED_SOURCES_MATCHED, FieldBucket

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
PAPER_ID_RE = re.compile(r"^(?:W\d+|CR-[0-9a-f]{12})$")
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
NBER_WP_RE = re.compile(r"^w\d+$")
REPEC_HANDLE_RE = re.compile(r"^RePEc:\S+$")
ORCID_RE = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
DECADE_RE = re.compile(r"^\d{3}0s$")
ISSN_RE = re.compile(r"^\d{4}-\d{3}[\dX]$")
OA_WID_RE = re.compile(r"^W\d+$")
REP_ID_RE = re.compile(r"^REP-\d{2}$")


class AuthorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    orcid: str | None = None
    institution: str | None = None

    @field_validator("orcid")
    @classmethod
    def validate_orcid(cls, v: str | None) -> str | None:
        if v is not None and not ORCID_RE.fullmatch(v):
            raise ValueError(f"Malformed ORCID: {v!r}")
        return v


class YearlyCitationCount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    year: int = Field(ge=1800, le=2030)
    count: int = Field(ge=0)


class CitationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    openalex: int = Field(ge=0)
    crossref: int | None = Field(default=None, ge=0)
    repec: int | None = Field(default=None, ge=0)
    fwci: float | None = Field(default=None, ge=0.0)
    percentile: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_velocity: float = Field(ge=0.0)
    counts_by_year: list[YearlyCitationCount] = Field(default_factory=list)

    @field_validator("counts_by_year")
    @classmethod
    def validate_counts_ascending(
        cls, v: list[YearlyCitationCount]
    ) -> list[YearlyCitationCount]:
        years = [item.year for item in v]
        if years != sorted(years) or len(years) != len(set(years)):
            raise ValueError("counts_by_year must be strictly ascending with unique years")
        return v


class OpenAccessInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_oa: bool
    status: str = Field(min_length=1)
    url: str | None = None


class RawCorpusPaper(BaseModel):
    """Strict 26-key schema matching PROJECT.md § Interface Contracts § 2."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1, le=1000)
    slug: str = Field(min_length=1, max_length=72)
    paper_id: str
    doi: str
    nber_wp_id: str | None = None
    repec_handle: str | None = None
    title: str = Field(min_length=3)
    authors: list[AuthorInfo] = Field(min_length=1)
    authors_short: str = Field(min_length=1)
    year: int = Field(ge=1850, le=2027)
    decade: str
    journal: str = Field(min_length=2)
    issn: str | None = None
    repec_journal_if: float | None = Field(default=None, ge=0.0)
    field: FieldBucket
    primary_topic: str = Field(min_length=2)
    citations: CitationMetrics
    abstract: str | None = None
    open_access: OpenAccessInfo
    referenced_works_count_oa: int = Field(ge=0)
    referenced_works_oa: list[str] = Field(default_factory=list)
    is_retracted_oa: bool
    is_pulled_oa: bool
    pull_notice_works_oa: list[str] = Field(default_factory=list)
    flagship_replication_ids: list[str] = Field(default_factory=list)
    sources_matched: list[str] = Field(min_length=1)

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, v: str) -> str:
        if not SLUG_RE.fullmatch(v):
            raise ValueError(f"Invalid slug format: {v!r}")
        return v

    @field_validator("paper_id")
    @classmethod
    def validate_paper_id(cls, v: str) -> str:
        if not PAPER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid paper_id format: {v!r}")
        return v

    @field_validator("doi")
    @classmethod
    def validate_doi(cls, v: str) -> str:
        if v != v.lower() or not DOI_RE.fullmatch(v):
            raise ValueError(f"DOI must be lowercase normalized without URL prefix: {v!r}")
        return v

    @field_validator("nber_wp_id")
    @classmethod
    def validate_nber_wp_id(cls, v: str | None) -> str | None:
        if v is not None and not NBER_WP_RE.fullmatch(v):
            raise ValueError(f"Invalid nber_wp_id: {v!r}")
        return v

    @field_validator("repec_handle")
    @classmethod
    def validate_repec_handle(cls, v: str | None) -> str | None:
        if v is not None and not REPEC_HANDLE_RE.fullmatch(v):
            raise ValueError(f"Invalid repec_handle: {v!r}")
        return v

    @field_validator("decade")
    @classmethod
    def validate_decade(cls, v: str) -> str:
        if not DECADE_RE.fullmatch(v):
            raise ValueError(f"Invalid decade format: {v!r}")
        return v

    @field_validator("issn")
    @classmethod
    def validate_issn(cls, v: str | None) -> str | None:
        if v is not None and not ISSN_RE.fullmatch(v):
            raise ValueError(f"Invalid ISSN format: {v!r}")
        return v

    @field_validator("referenced_works_oa", "pull_notice_works_oa")
    @classmethod
    def validate_oa_wids(cls, v: list[str]) -> list[str]:
        for item in v:
            if not OA_WID_RE.fullmatch(item):
                raise ValueError(f"Expected stripped OpenAlex ID (W...), got {item!r}")
        return v

    @field_validator("flagship_replication_ids")
    @classmethod
    def validate_rep_ids(cls, v: list[str]) -> list[str]:
        for item in v:
            if not REP_ID_RE.fullmatch(item):
                raise ValueError(f"Invalid flagship_replication_id: {item!r}")
        return v

    @field_validator("sources_matched")
    @classmethod
    def validate_sources_matched(cls, v: list[str]) -> list[str]:
        unknown = set(v) - ALLOWED_SOURCES_MATCHED
        if unknown:
            raise ValueError(f"Unknown sources_matched values: {unknown}")
        if len(v) != len(set(v)):
            raise ValueError(f"Duplicate entries in sources_matched: {v}")
        return v

    @model_validator(mode="after")
    def validate_decade_matches_year(self) -> RawCorpusPaper:
        expected = f"{(self.year // 10) * 10}s"
        if self.decade != expected:
            raise ValueError(f"decade {self.decade!r} does not match year {self.year} (expected {expected!r})")
        return self


class CandidatePaper(BaseModel):
    """Internal working record merged across Crossref, IDEAS/RePEc, Anchors, and OpenAlex."""

    model_config = ConfigDict(extra="forbid")

    doi: str
    alt_dois: list[str] = Field(default_factory=list)
    openalex_id: str | None = None
    oa_primary_doi: str | None = None

    title: str = ""
    raw_title: str = ""
    crossref_title: str | None = None
    openalex_title: str | None = None
    repec_title: str | None = None

    authors: list[AuthorInfo] = Field(default_factory=list)
    crossref_authors: list[AuthorInfo] = Field(default_factory=list)
    openalex_authors: list[AuthorInfo] = Field(default_factory=list)
    repec_authors_raw: str | None = None

    year_published_print: int | None = None
    year_issued: int | None = None
    year_published_online: int | None = None
    year_openalex: int | None = None
    year_repec: int | None = None
    year_anchor_expected: int | None = None

    journal_crossref: str | None = None
    journal_openalex: str | None = None
    journal_openalex_type: str | None = None
    journal_repec: str | None = None

    issns_crossref: list[str] = Field(default_factory=list)
    issns_openalex: list[str] = Field(default_factory=list)
    issn_l_openalex: str | None = None
    page_crossref: str | None = None

    crossref_type: str | None = None
    oa_type: str | None = None
    is_paratext_oa: bool = False

    nber_wp_id: str | None = None
    repec_handle: str | None = None
    repec_series: str | None = None
    repec_prefix: str | None = None

    citations_openalex: int | None = None
    citations_crossref: int | None = None
    citations_repec: int | None = None
    fwci: float | None = None
    percentile: float | None = None
    counts_by_year: list[YearlyCitationCount] = Field(default_factory=list)

    abstract_oa: str | None = None
    abstract_cr: str | None = None

    open_access: OpenAccessInfo = Field(
        default_factory=lambda: OpenAccessInfo(is_oa=False, status="closed", url=None)
    )
    referenced_works_count_oa: int = 0
    referenced_works_oa: list[str] = Field(default_factory=list)
    is_retracted_oa: bool = False
    is_pulled_oa: bool = False
    pull_notice_works_oa: list[str] = Field(default_factory=list)

    oa_primary_field_id: str | None = None
    oa_primary_subfield: str | None = None
    oa_primary_topic: str | None = None
    oa_all_topics: list[str] = Field(default_factory=list)

    flagship_replication_ids: list[str] = Field(default_factory=list)
    anchor_canonical_doi: str | None = None
    sources_matched: list[str] = Field(default_factory=list)


class ProviderStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests_live: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    http_404: int = Field(default=0, ge=0)
    http_429_retries: int = Field(default=0, ge=0)
    errors: int = Field(default=0, ge=0)
    credits_used: int | None = Field(default=None, ge=0)


class FlagshipAnchorSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected: int = Field(ge=0)
    covered: int = Field(ge=0)
    unique_anchor_papers: int = Field(ge=0)
    missing_ids: list[str] = Field(default_factory=list)


class FunnelCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anchors_seeded: int = Field(ge=0)
    companion_classics_seeded: int = Field(default=0, ge=0)
    crossref_journals_raw: int = Field(ge=0)
    crossref_nber_raw: int = Field(ge=0)
    repec_items_raw: int = Field(ge=0)
    repec_items_after_handle_filter: int = Field(ge=0)
    repec_classics_resolved: int = Field(ge=0)
    pre_dedup_candidates: int = Field(ge=0)
    pass1_doi_merges: int = Field(ge=0)
    pass2_openalex_wid_merges: int = Field(ge=0)
    pass3_fuzzy_merges: int = Field(ge=0)
    post_dedup_unique: int = Field(ge=0)
    excluded_total: int = Field(ge=0)
    excluded_by_reason: dict[str, int] = Field(default_factory=dict)
    eligible_pool: int = Field(ge=0)
    final_corpus_count: int = Field(ge=0)


class QualityMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    with_openalex_id: int = Field(ge=0)
    with_crossref_fallback_id: int = Field(ge=0)
    with_abstract: int = Field(ge=0)
    with_nber_wp_id: int = Field(ge=0)
    with_repec_handle: int = Field(ge=0)
    retracted_oa_count: int = Field(ge=0)
    pulled_oa_count: int = Field(ge=0)
    citations_openalex_min: int = Field(ge=0)
    citations_openalex_median: float = Field(ge=0.0)
    citations_openalex_max: int = Field(ge=0)
    field_counts: dict[str, int] = Field(default_factory=dict)
    decade_counts: dict[str, int] = Field(default_factory=dict)


class CorpusManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_version: str
    schema_version: str
    mode: Literal["mode_a_keyless", "mode_b_openalex_key"]
    reference_year: int
    run_started_at: str
    run_completed_at: str
    duration_seconds: float = Field(ge=0.0)
    output_file: str
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_bytes: int = Field(ge=0)
    corpus_count: int = Field(ge=0)
    flagship_anchors: FlagshipAnchorSummary
    providers: dict[str, ProviderStats]
    funnel_counts: FunnelCounts
    quality_metrics: QualityMetrics
