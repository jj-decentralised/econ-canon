"""Strict Pydantic v2 schemas and internal dataclasses for Milestone M2A audit pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
PAPER_ID_RE = re.compile(r"^(?:W\d+|CR-[0-9a-f]{12})$")
FLAG_CODE_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
URL_RE = re.compile(r"^https?://\S+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

AuditStatus = Literal[
    "Retracted / Major Data Error",
    "Changes Needed / Contested",
    "Regime Shifted / Method Flags",
    "Verified / Low Risk",
]
FlagSeverity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
AuditPillar = Literal[
    "Retraction & Correction",
    "Reference Integrity",
    "Published Critiques & Replications",
    "Statistical & Econometric Risk",
    "Causal Inference & Logical Fallacy Risk",
    "Live Replication Outcome",
]
EpistemicTier = Literal[
    "Official Retraction / Publisher Notice",
    "Published Peer-Reviewed Critique / Coding Error",
    "Automated Bibliographic / Reference Check",
    "Evidence-Grounded Methodological Risk",
    "Live Empirical Replication Divergence",
]
PublishedCritiqueCategory = Literal[
    "data_coding_error",
    "replication_critique",
    "comment_reply",
    "erratum",
]
StudyType = Literal[
    "Empirical Micro / Causal",
    "Empirical Cross-Country Macro",
    "Empirical Time-Series Macro",
    "Empirical Finance / Asset Pricing",
    "Empirical Corporate Finance",
    "Econometric Theory & Methods",
    "Theoretical Model",
    "Review / Survey & Synthesis",
    "Experimental / Behavioral",
]
IdentificationStrategy = Literal[
    "Randomized Controlled Trial / Experiment",
    "Instrumental Variables (IV)",
    "Difference-in-Differences / Panel FE",
    "Regression Discontinuity (RDD)",
    "Structural / DSGE / Calibration",
    "VAR / Time-Series Econometrics",
    "Cross-Sectional / Factor Regression",
    "Descriptive / Historical Panel",
    "Theoretical / Axiomatic Proof",
    "Econometric Estimator / Asymptotic Theory",
    "Literature Synthesis / Meta-Review",
    "Metadata Only (No Abstract Digitized)",
]

SEVERITY_ORDER: dict[str, int] = {
    "CRITICAL": 5,
    "HIGH": 4,
    "MEDIUM": 3,
    "LOW": 2,
    "INFO": 1,
}

PILLAR_ORDER: dict[str, int] = {
    "Retraction & Correction": 1,
    "Reference Integrity": 2,
    "Published Critiques & Replications": 3,
    "Statistical & Econometric Risk": 4,
    "Causal Inference & Logical Fallacy Risk": 5,
    "Live Replication Outcome": 6,
}

EMPIRICAL_STUDY_TYPES: frozenset[str] = frozenset(
    {
        "Empirical Micro / Causal",
        "Empirical Cross-Country Macro",
        "Empirical Time-Series Macro",
        "Empirical Finance / Asset Pricing",
        "Empirical Corporate Finance",
        "Experimental / Behavioral",
    }
)

MACRO_STUDY_TYPES: frozenset[str] = frozenset(
    {
        "Empirical Cross-Country Macro",
        "Empirical Time-Series Macro",
    }
)


class RawAuthor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    orcid: str | None = None
    institution: str | None = None


class RawYearCount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    year: StrictInt
    count: StrictInt


class RawCitations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    openalex: StrictInt
    crossref: StrictInt | None = None
    repec: StrictInt | None = None
    fwci: float | None = None
    percentile: float | None = None
    citation_velocity: float
    counts_by_year: list[RawYearCount]


class RawOpenAccess(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_oa: bool
    status: str
    url: str | None = None


class RawCorpusPaper(BaseModel):
    """Exact read-only M1 -> M2 contract for data/intermediate/corpus_1000.json."""

    model_config = ConfigDict(extra="forbid")

    rank: StrictInt = Field(ge=1, le=1000)
    slug: str = Field(min_length=1, max_length=72)
    paper_id: str
    doi: str
    nber_wp_id: str | None = None
    repec_handle: str | None = None
    title: str
    authors: list[RawAuthor]
    authors_short: str
    year: StrictInt
    decade: str
    journal: str
    issn: str | None = None
    repec_journal_if: float | None = None
    field: str
    primary_topic: str
    citations: RawCitations
    abstract: str | None = None
    open_access: RawOpenAccess
    referenced_works_count_oa: StrictInt = Field(ge=0)
    referenced_works_oa: list[str]
    is_retracted_oa: bool
    is_pulled_oa: bool
    pull_notice_works_oa: list[str]
    flagship_replication_ids: list[str]
    sources_matched: list[str]


class AuditFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    pillar: AuditPillar
    severity: FlagSeverity
    epistemic_tier: EpistemicTier
    title: str = Field(min_length=4, max_length=140)
    summary: str = Field(min_length=16, max_length=600)
    recommended_change: str = Field(min_length=12, max_length=400)
    evidence: dict[str, Any] = Field(min_length=1)
    source_urls: list[str] = Field(min_length=1)

    @field_validator("code")
    @classmethod
    def check_code(cls, v: str) -> str:
        if not FLAG_CODE_RE.fullmatch(v):
            raise ValueError(f"Flag code must match ^[A-Z0-9_]{{1,64}}$: {v!r}")
        return v

    @field_validator("source_urls")
    @classmethod
    def check_urls(cls, v: list[str]) -> list[str]:
        for url in v:
            if not URL_RE.fullmatch(url):
                raise ValueError(f"Invalid source_url: {url!r}")
        if len(v) != len(set(v)):
            raise ValueError(f"Duplicate source_urls: {v}")
        return v


class StudyBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study_type: StudyType
    identification_strategy: IdentificationStrategy
    data_era: str = Field(min_length=4, max_length=120)
    core_claim: str = Field(min_length=24, max_length=600)
    key_variables: list[str] = Field(min_length=2, max_length=6)


class RetractedReferenceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doi: str
    title: str = Field(min_length=1)
    rw_record_id: str = Field(min_length=1)
    retraction_date: str
    reason: str = Field(min_length=1)


class ReferenceAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    crossref_reference_count: StrictInt = Field(ge=0)
    openalex_reference_count: StrictInt = Field(ge=0)
    refs_with_doi: StrictInt = Field(ge=0)
    resolved_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    malformed_dois: list[str] = Field(default_factory=list)
    retracted_references: list[RetractedReferenceRecord] = Field(default_factory=list)
    age_adjusted_exempt: bool


class PublishedCritiqueRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doi: str | None = None
    title: str = Field(min_length=3)
    year: StrictInt | None = Field(default=None, ge=1850, le=2030)
    journal: str | None = None
    citations: StrictInt | None = Field(default=None, ge=0)
    category: PublishedCritiqueCategory
    source: str = Field(min_length=2)


class AuditRecord(BaseModel):
    """Exact M2A per-paper contract (1,000 records ordered rank 1..1000)."""

    model_config = ConfigDict(extra="forbid")

    rank: StrictInt = Field(ge=1, le=1000)
    slug: str = Field(min_length=1, max_length=72)
    doi: str
    paper_id: str

    study_type: StudyType
    core_claim_short: str = Field(min_length=20, max_length=180)
    breakdown: StudyBreakdown

    reference_audit: ReferenceAudit
    published_critiques: list[PublishedCritiqueRecord] = Field(default_factory=list)
    flags: list[AuditFlag] = Field(default_factory=list)

    audit_status: AuditStatus
    flag_count: StrictInt = Field(ge=0)
    highest_severity: FlagSeverity | None = None
    flag_codes: list[str] = Field(default_factory=list)
    has_retraction: bool
    cites_retracted_count: StrictInt = Field(ge=0)
    critique_count: StrictInt = Field(ge=0)

    bibtex: str = Field(min_length=40)
    audited_at: str

    @model_validator(mode="after")
    def verify_internal_consistency(self) -> AuditRecord:
        if not SLUG_RE.fullmatch(self.slug):
            raise ValueError(f"Invalid slug: {self.slug!r}")
        if self.doi != self.doi.lower() or not DOI_RE.fullmatch(self.doi):
            raise ValueError(f"Invalid lowercase DOI: {self.doi!r}")
        if not PAPER_ID_RE.fullmatch(self.paper_id):
            raise ValueError(f"Invalid paper_id: {self.paper_id!r}")
        if self.study_type != self.breakdown.study_type:
            raise ValueError("study_type must equal breakdown.study_type")
        if self.flag_count != len(self.flags):
            raise ValueError("flag_count must equal len(flags)")
        codes = [f.code for f in self.flags]
        if self.flag_codes != codes or len(codes) != len(set(codes)):
            raise ValueError("flag_codes must match unique ordered flag codes")
        expected_max = (
            max((f.severity for f in self.flags), key=lambda s: SEVERITY_ORDER[s])
            if self.flags
            else None
        )
        if self.highest_severity != expected_max:
            raise ValueError(f"highest_severity {self.highest_severity} != {expected_max}")
        if self.has_retraction != any(f.code == "DIRECT_RETRACTION" for f in self.flags):
            raise ValueError("has_retraction out of sync with DIRECT_RETRACTION flag")
        if self.cites_retracted_count != len(self.reference_audit.retracted_references):
            raise ValueError("cites_retracted_count mismatch")
        if self.critique_count != len(self.published_critiques):
            raise ValueError("critique_count mismatch")
        if not ISO_UTC_RE.fullmatch(self.audited_at):
            raise ValueError(f"audited_at must be ISO-8601 UTC Z: {self.audited_at!r}")
        return self


class AuditProviderStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests_live: StrictInt = Field(default=0, ge=0)
    cache_hits: StrictInt = Field(default=0, ge=0)
    cache_misses: StrictInt = Field(default=0, ge=0)
    http_404: StrictInt = Field(default=0, ge=0)
    http_429_retries: StrictInt = Field(default=0, ge=0)
    errors: StrictInt = Field(default=0, ge=0)


class RetractionWatchProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_url: str
    local_file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: StrictInt = Field(ge=1)
    total_rows: StrictInt = Field(ge=1)
    unique_original_dois: StrictInt = Field(ge=1)
    econ_finance_rows: StrictInt = Field(ge=0)
    fetched_at: str


class AuditManifest(BaseModel):
    """Strict provenance & distribution manifest at data/intermediate/audit_manifest.json."""

    model_config = ConfigDict(extra="forbid")

    pipeline_version: str
    schema_version: Literal["audit_record_v1"]
    run_started_at: str
    run_completed_at: str
    duration_seconds: float = Field(ge=0.0)

    input_corpus_file: str
    input_corpus_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_corpus_count: Literal[1000]

    retraction_watch: RetractionWatchProvenance
    providers: dict[str, AuditProviderStats]

    output_file: str
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_bytes: StrictInt = Field(ge=1)
    audited_count: Literal[1000]

    audit_status_counts: dict[AuditStatus, StrictInt]
    flag_code_counts: dict[str, StrictInt]
    pillar_counts: dict[str, StrictInt]
    severity_counts: dict[FlagSeverity, StrictInt]
    study_type_counts: dict[StudyType, StrictInt]
    identification_strategy_counts: dict[IdentificationStrategy, StrictInt]

    total_flags_emitted: StrictInt = Field(ge=0)
    papers_with_any_flag: StrictInt = Field(ge=0, le=1000)
    papers_with_non_info_flag: StrictInt = Field(ge=0, le=1000)
    papers_with_retracted_refs: StrictInt = Field(ge=0, le=1000)
    papers_with_critiques: StrictInt = Field(ge=0, le=1000)
    explicit_data_era_count: StrictInt = Field(ge=0, le=1000)
    bibtex_article_count: StrictInt = Field(ge=0, le=1000)
    bibtex_techreport_count: StrictInt = Field(ge=0, le=1000)


@dataclass
class CritiqueDetail:
    """In-memory enriched critique record passed from Pillar 3 to Pillars 1, 4, and 5."""

    record: PublishedCritiqueRecord
    source_url: str
    verified_via: str
    abstract: str = ""
    first_author_surname: str = ""
    author_surnames: list[str] = field(default_factory=list)
    is_author_reply: bool = False
    is_citation_verified: bool = False
    coding_error_excerpt: str | None = None
    fragility_excerpt: str | None = None
    twfe_terms: list[str] = field(default_factory=list)
    mult_test_terms: list[str] = field(default_factory=list)
    endogeneity_terms: list[str] = field(default_factory=list)
    endogeneity_excerpt: str | None = None
    oa_id: str | None = None
    oa_referenced_works: list[str] = field(default_factory=list)
