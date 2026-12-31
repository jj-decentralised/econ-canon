"""Strict Pydantic v2 schemas and canonical constants for Milestone M2B export compiler."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

PIPELINE_VERSION = "1.0.0"

STUDY_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
REPLICATION_ID_RE = re.compile(r"^REP-(?:0[1-9]|[1-6][0-9]|70)$")
REPLICATION_SLUG_RE = re.compile(r"^rep-(?:0[1-9]|[1-6][0-9]|70)-[a-z0-9]+(?:-[a-z0-9]+)*$")
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
PAPER_ID_RE = re.compile(r"^(?:W\d+|CR-[0-9a-f]{12})$")
FLAG_CODE_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
URL_RE = re.compile(r"^https?://\S+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")
ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}(?:-(?:Q[1-4]|\d{2}(?:-\d{2})?)|Q[1-4]|\d{2})?$")
DECADE_RE = re.compile(r"^\d{4}s$")
SHORT_YEAR_RE = re.compile(r"^\d{1,3}$")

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
ReplicationVerdict = Literal[
    "Confirmed",
    "Partially Confirmed / Attenuated",
    "Regime Shifted / Evolved",
    "Refuted / Reversed",
    "Data Revised / Method Contested",
]
DataProvider = Literal[
    "FRED",
    "World Bank",
    "IMF",
    "BIS",
    "OWID",
    "Ken French",
    "Shiller",
    "JST Macrohistory",
]
ReplicationScope = Literal[
    "Direct Macro/Financial Replication",
    "Aggregate Macro Structural Replication",
]
PublishedCritiqueCategory = Literal[
    "data_coding_error",
    "replication_critique",
    "comment_reply",
    "erratum",
]
ReplicationChartArchetype = Literal[
    "line",
    "slopegraph",
    "lollipop",
    "scatter",
    "small_multiples",
]
ReplicationSeriesRole = Literal["focal", "baseline", "context", "threshold"]
EvolutionRegimeId = Literal["pre-1980", "great-moderation", "gfc-zlb", "post-covid"]
DownloadFormat = Literal["json", "csv"]

ALL_AUDIT_STATUSES: tuple[AuditStatus, ...] = (
    "Retracted / Major Data Error",
    "Changes Needed / Contested",
    "Regime Shifted / Method Flags",
    "Verified / Low Risk",
)
ALL_SEVERITIES: tuple[FlagSeverity, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO")
ALL_PILLARS: tuple[AuditPillar, ...] = (
    "Retraction & Correction",
    "Reference Integrity",
    "Published Critiques & Replications",
    "Statistical & Econometric Risk",
    "Causal Inference & Logical Fallacy Risk",
    "Live Replication Outcome",
)
ALL_VERDICTS: tuple[ReplicationVerdict, ...] = (
    "Confirmed",
    "Partially Confirmed / Attenuated",
    "Regime Shifted / Evolved",
    "Refuted / Reversed",
    "Data Revised / Method Contested",
)
ALL_PROVIDERS: tuple[DataProvider, ...] = (
    "FRED",
    "World Bank",
    "IMF",
    "BIS",
    "OWID",
    "Ken French",
    "Shiller",
    "JST Macrohistory",
)

SEVERITY_ORDER: dict[FlagSeverity, int] = {
    "CRITICAL": 5,
    "HIGH": 4,
    "MEDIUM": 3,
    "LOW": 2,
    "INFO": 1,
}
PILLAR_ORDER: dict[AuditPillar, int] = {
    "Retraction & Correction": 1,
    "Reference Integrity": 2,
    "Published Critiques & Replications": 3,
    "Statistical & Econometric Risk": 4,
    "Causal Inference & Logical Fallacy Risk": 5,
    "Live Replication Outcome": 6,
}
STATUS_ORDER: dict[AuditStatus, int] = {
    "Retracted / Major Data Error": 4,
    "Changes Needed / Contested": 3,
    "Regime Shifted / Method Flags": 2,
    "Verified / Low Risk": 1,
}

STRICT_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False)

NONFINITE_BAD_STRINGS: frozenset[str] = frozenset(
    {
        "nan",
        "inf",
        "-inf",
        "+inf",
        "infinity",
        "-infinity",
        "+infinity",
        "undefined",
    }
)


def find_nonfinite_or_bad_strings(obj: Any, path: str = "$") -> list[str]:
    """Recursively scan any JSON-like value for non-finite floats or NaN/Infinity strings."""
    errors: list[str] = []
    if isinstance(obj, bool) or obj is None:
        return errors
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{path}: non-finite float {obj!r}")
    elif isinstance(obj, str):
        if obj.strip().lower() in NONFINITE_BAD_STRINGS:
            errors.append(f"{path}: forbidden sentinel string {obj!r}")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            errors.extend(find_nonfinite_or_bad_strings(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            errors.extend(find_nonfinite_or_bad_strings(item, f"{path}[{idx}]"))
    return errors


# ---------------------------------------------------------------------------
# Shared Sub-Models & Upstream Inputs (M1 Corpus, M2A Audit)
# ---------------------------------------------------------------------------


class StudyAuthor(BaseModel):
    model_config = STRICT_CONFIG

    name: str = Field(min_length=1)
    orcid: str | None = None
    institution: str | None = None


class CitationYearCount(BaseModel):
    model_config = STRICT_CONFIG

    year: StrictInt
    count: StrictInt = Field(ge=0)


class RawCitations(BaseModel):
    model_config = STRICT_CONFIG

    openalex: StrictInt = Field(ge=0)
    crossref: StrictInt | None = Field(default=None, ge=0)
    repec: StrictInt | None = Field(default=None, ge=0)
    fwci: float | None = Field(default=None, ge=0.0)
    percentile: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_velocity: float = Field(ge=0.0)
    counts_by_year: list[CitationYearCount]


class StudyCitations(BaseModel):
    """Exact 6-key nested StudyDossier.citations (citation_velocity hoisted to top level)."""

    model_config = STRICT_CONFIG

    openalex: StrictInt = Field(ge=0)
    crossref: StrictInt | None = Field(default=None, ge=0)
    repec: StrictInt | None = Field(default=None, ge=0)
    fwci: float | None = Field(default=None, ge=0.0)
    percentile: float | None = Field(default=None, ge=0.0, le=1.0)
    counts_by_year: list[CitationYearCount]


class OpenAccessInfo(BaseModel):
    model_config = STRICT_CONFIG

    is_oa: bool
    status: str
    url: str | None = None


class RawCorpusPaper(BaseModel):
    """Read-only M1 -> M2 contract for data/intermediate/corpus_1000.json."""

    model_config = STRICT_CONFIG

    rank: StrictInt = Field(ge=1, le=1000)
    slug: str = Field(min_length=1, max_length=72)
    paper_id: str
    doi: str
    nber_wp_id: str | None = None
    repec_handle: str | None = None
    title: str = Field(min_length=1)
    authors: list[StudyAuthor] = Field(min_length=1)
    authors_short: str = Field(min_length=1)
    year: StrictInt = Field(ge=1800, le=2030)
    decade: str
    journal: str = Field(min_length=1)
    issn: str | None = None
    repec_journal_if: float | None = Field(default=None, ge=0.0)
    field: str = Field(min_length=1)
    primary_topic: str = Field(min_length=1)
    citations: RawCitations
    abstract: str | None = None
    open_access: OpenAccessInfo
    referenced_works_count_oa: StrictInt = Field(ge=0)
    referenced_works_oa: list[str]
    is_retracted_oa: bool
    is_pulled_oa: bool
    pull_notice_works_oa: list[str]
    flagship_replication_ids: list[str]
    sources_matched: list[str]

    @field_validator("slug")
    @classmethod
    def check_slug(cls, v: str) -> str:
        if not STUDY_SLUG_RE.fullmatch(v):
            raise ValueError(f"Invalid study slug: {v!r}")
        return v

    @field_validator("doi")
    @classmethod
    def check_doi(cls, v: str) -> str:
        if v != v.strip().lower() or not DOI_RE.fullmatch(v):
            raise ValueError(f"Invalid normalized DOI: {v!r}")
        return v


class AuditFlag(BaseModel):
    model_config = STRICT_CONFIG

    code: str
    pillar: AuditPillar
    severity: FlagSeverity
    epistemic_tier: EpistemicTier
    title: str = Field(min_length=10, max_length=140)
    summary: str = Field(min_length=16, max_length=600)
    recommended_change: str = Field(min_length=12, max_length=400)
    evidence: dict[str, Any] = Field(min_length=1)
    source_urls: list[str] = Field(min_length=1)

    @field_validator("code")
    @classmethod
    def check_code(cls, v: str) -> str:
        if not FLAG_CODE_RE.fullmatch(v):
            raise ValueError(f"Invalid flag code: {v!r}")
        return v

    @field_validator("evidence")
    @classmethod
    def check_evidence(cls, v: dict[str, Any]) -> dict[str, Any]:
        bad = find_nonfinite_or_bad_strings(v, "evidence")
        if bad:
            raise ValueError(f"Non-finite or forbidden sentinel in evidence: {bad[0]}")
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
    model_config = STRICT_CONFIG

    study_type: str = Field(min_length=1)
    identification_strategy: str = Field(min_length=1)
    data_era: str = Field(min_length=1, max_length=120)
    core_claim: str = Field(min_length=10, max_length=600)
    key_variables: list[str] = Field(min_length=1)


class RetractedReferenceRecord(BaseModel):
    model_config = STRICT_CONFIG

    doi: str
    title: str = Field(min_length=1)
    rw_record_id: str = Field(min_length=1)
    retraction_date: str = Field(min_length=1)
    reason: str = Field(min_length=1)

    @field_validator("doi")
    @classmethod
    def check_doi(cls, v: str) -> str:
        if v != v.strip().lower() or not DOI_RE.fullmatch(v):
            raise ValueError(f"Invalid retracted reference DOI: {v!r}")
        return v


class ReferenceAudit(BaseModel):
    model_config = STRICT_CONFIG

    crossref_reference_count: StrictInt = Field(ge=0)
    openalex_reference_count: StrictInt = Field(ge=0)
    refs_with_doi: StrictInt = Field(ge=0)
    resolved_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    malformed_dois: list[str]
    retracted_references: list[RetractedReferenceRecord]
    age_adjusted_exempt: bool


class PublishedCritiqueRecord(BaseModel):
    model_config = STRICT_CONFIG

    doi: str | None = None
    title: str = Field(min_length=1)
    year: StrictInt | None = Field(default=None, ge=1850, le=2030)
    journal: str | None = None
    citations: StrictInt | None = Field(default=None, ge=0)
    category: PublishedCritiqueCategory
    source: str = Field(min_length=1)


class AuditRecord(BaseModel):
    """Read-only M2A -> M2B contract for data/intermediate/audit_1000.json."""

    model_config = STRICT_CONFIG

    rank: StrictInt = Field(ge=1, le=1000)
    slug: str = Field(min_length=1, max_length=72)
    doi: str
    paper_id: str
    study_type: str = Field(min_length=1)
    core_claim_short: str = Field(min_length=10, max_length=180)
    audit_status: AuditStatus
    flag_count: StrictInt = Field(ge=0)
    highest_severity: FlagSeverity | None = None
    flag_codes: list[str]
    has_retraction: bool
    cites_retracted_count: StrictInt = Field(ge=0)
    critique_count: StrictInt = Field(ge=0)
    breakdown: StudyBreakdown
    reference_audit: ReferenceAudit
    published_critiques: list[PublishedCritiqueRecord]
    flags: list[AuditFlag]
    bibtex: str = Field(min_length=1)
    audited_at: str


# ---------------------------------------------------------------------------
# M3 Replications & Evolution Contracts
# ---------------------------------------------------------------------------


class SparklinePoint(BaseModel):
    model_config = STRICT_CONFIG

    x: str = Field(min_length=1)
    y: float


class ReplicationSummary(BaseModel):
    """Exact 26-key contract for replications-index.json & replications-70.json."""

    model_config = STRICT_CONFIG

    id: str
    slug: str = Field(min_length=1, max_length=72)
    title: str = Field(min_length=1)
    paper_title: str = Field(min_length=1)
    paper_authors: str = Field(min_length=1)
    paper_year: StrictInt = Field(ge=1800, le=2030)
    paper_doi: str
    paper_slug: str | None = None
    theme: str = Field(min_length=1)
    replication_scope: ReplicationScope
    providers: list[DataProvider] = Field(min_length=1)
    series_ids: list[str] = Field(min_length=1)
    original_window: str = Field(min_length=1)
    modern_window: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    metric_unit: str = Field(min_length=1)
    original_estimate: float
    modern_estimate: float
    delta_abs: float
    delta_pct: float | None = None
    p_value_modern: float | None = Field(default=None, ge=0.0, le=1.0)
    verdict: ReplicationVerdict
    verdict_rationale: str = Field(min_length=20)
    headline_takeaway: str = Field(min_length=5, max_length=120)
    sparkline: list[SparklinePoint] = Field(min_length=4)
    data_as_of: str

    @field_validator("id")
    @classmethod
    def check_rep_id(cls, v: str) -> str:
        if not REPLICATION_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid replication id: {v!r}")
        return v

    @field_validator("slug")
    @classmethod
    def check_rep_slug(cls, v: str) -> str:
        if not REPLICATION_SLUG_RE.fullmatch(v):
            raise ValueError(f"Invalid replication slug: {v!r}")
        return v

    @field_validator("paper_slug")
    @classmethod
    def check_paper_slug(cls, v: str | None) -> str | None:
        if v is not None and (len(v) > 72 or not STUDY_SLUG_RE.fullmatch(v)):
            raise ValueError(f"Invalid paper_slug: {v!r}")
        return v

    @field_validator("headline_takeaway")
    @classmethod
    def check_takeaway(cls, v: str) -> str:
        if v.strip().endswith("."):
            raise ValueError(f"headline_takeaway must not end with full stop: {v!r}")
        return v


class ReplicationStatBucket(BaseModel):
    model_config = STRICT_CONFIG

    window: str = Field(min_length=1)
    n_obs: StrictInt = Field(gt=0)
    estimate: float
    std_error: float | None = Field(default=None, ge=0.0)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    r_squared: float | None = Field(default=None, ge=-1.0, le=1.0)
    extra: dict[str, float | int | str | None] | None = None

    @field_validator("extra")
    @classmethod
    def check_extra(
        cls, v: dict[str, float | int | str | None] | None
    ) -> dict[str, float | int | str | None] | None:
        if v is not None:
            bad = find_nonfinite_or_bad_strings(v, "extra")
            if bad:
                raise ValueError(f"Non-finite or forbidden sentinel in extra: {bad[0]}")
        return v


class StructuralBreakTest(BaseModel):
    model_config = STRICT_CONFIG

    test_name: str = Field(min_length=1)
    statistic: float | None = None
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    break_year: StrictInt | None = None


class ReplicationStatistics(BaseModel):
    model_config = STRICT_CONFIG

    original: ReplicationStatBucket
    modern: ReplicationStatBucket
    structural_break_test: StructuralBreakTest


class RegimeMarker(BaseModel):
    model_config = STRICT_CONFIG

    x: str = Field(min_length=1)
    label: str = Field(min_length=1)


class ChartCallout(BaseModel):
    model_config = STRICT_CONFIG

    x: str = Field(min_length=1)
    y: float
    title: str = Field(min_length=1)
    subtitle: str


class ChartSeriesPoint(BaseModel):
    model_config = STRICT_CONFIG

    x: str = Field(min_length=1)
    y: float | None = None


class ChartSeries(BaseModel):
    model_config = STRICT_CONFIG

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    role: ReplicationSeriesRole
    points: list[ChartSeriesPoint] = Field(min_length=2)


class ReplicationChartSpec(BaseModel):
    model_config = STRICT_CONFIG

    archetype: ReplicationChartArchetype
    x_label: str = Field(min_length=1)
    y_label: str = Field(min_length=1)
    y_unit: str = Field(min_length=1)
    zero_baseline: bool
    original_window_band: tuple[str, str] | None = None
    regime_markers: list[RegimeMarker]
    callouts: list[ChartCallout]
    series: list[ChartSeries] = Field(min_length=1)


class ReplicationDataSource(BaseModel):
    model_config = STRICT_CONFIG

    provider: DataProvider
    series_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    url: str
    fetched_at: str
    start_date: str
    end_date: str
    observation_count: StrictInt = Field(gt=0)
    transformation: str = Field(min_length=1)

    @field_validator("url")
    @classmethod
    def check_url(cls, v: str) -> str:
        if not URL_RE.fullmatch(v):
            raise ValueError(f"Invalid data_source url: {v!r}")
        return v

    @field_validator("fetched_at")
    @classmethod
    def check_fetched_at(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid fetched_at timestamp: {v!r}")
        return v

    @field_validator("start_date", "end_date")
    @classmethod
    def check_iso_dates(cls, v: str) -> str:
        if not ISO_DATE_PREFIX_RE.fullmatch(v):
            raise ValueError(f"Date must start with 4-digit ISO year: {v!r}")
        return v


class ReplicationDetail(ReplicationSummary):
    """Exact 33-key contract for data/generated/replications/<slug>.json."""

    model_config = STRICT_CONFIG

    original_claim: str = Field(min_length=1)
    methodology_summary: str = Field(min_length=1)
    scope_caveat: str | None = None
    statistics: ReplicationStatistics
    chart_spec: ReplicationChartSpec
    evolution_narrative: str = Field(min_length=1)
    data_sources: list[ReplicationDataSource] = Field(min_length=1)

    @model_validator(mode="after")
    def check_scope_caveat(self) -> ReplicationDetail:
        if self.replication_scope == "Aggregate Macro Structural Replication":
            if not self.scope_caveat or len(self.scope_caveat.strip()) < 20:
                raise ValueError(
                    f"{self.id}: Aggregate Macro Structural Replication requires scope_caveat >= 20 chars"
                )
        return self


class EvolutionKeyStat(BaseModel):
    model_config = STRICT_CONFIG

    label: str = Field(min_length=1)
    value: str = Field(min_length=1)
    unit: str


class EvolutionRegime(BaseModel):
    model_config = STRICT_CONFIG

    id: EvolutionRegimeId
    label: str = Field(min_length=1)
    years: str = Field(min_length=1)
    start_year: StrictInt
    end_year: StrictInt
    editorial_thesis: str = Field(min_length=50)
    key_stats: list[EvolutionKeyStat] = Field(min_length=2)
    featured_replication_slugs: list[str] = Field(min_length=1)
    featured_paper_slugs: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def check_years(self) -> EvolutionRegime:
        if self.start_year >= self.end_year:
            raise ValueError(f"Regime {self.id}: start_year >= end_year")
        return self


class EvolutionPoint(BaseModel):
    model_config = STRICT_CONFIG

    year: StrictInt
    value: float | None = None


class EvolutionCallout(BaseModel):
    model_config = STRICT_CONFIG

    year: StrictInt
    value: float
    label: str = Field(min_length=1)


class EvolutionParallelBand(BaseModel):
    model_config = STRICT_CONFIG

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    unit: str
    provider_attribution: str = Field(min_length=1)
    linked_replication_slug: str = Field(min_length=1)
    points: list[EvolutionPoint] = Field(min_length=20)
    callouts: list[EvolutionCallout]


class EvolutionSmallMultiplePanel(BaseModel):
    model_config = STRICT_CONFIG

    label: str = Field(min_length=1)
    verdict: ReplicationVerdict
    linked_replication_slug: str = Field(min_length=1)
    points: list[EvolutionPoint] = Field(min_length=2)


class EvolutionSmallMultipleGroup(BaseModel):
    model_config = STRICT_CONFIG

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    subtitle: str = Field(min_length=1)
    y_unit: str
    shared_domain: tuple[float, float]
    panels: list[EvolutionSmallMultiplePanel] = Field(min_length=2)

    @model_validator(mode="after")
    def check_domain(self) -> EvolutionSmallMultipleGroup:
        if self.shared_domain[0] >= self.shared_domain[1]:
            raise ValueError(f"Invalid shared_domain on {self.id}: {self.shared_domain}")
        return self


class EvolutionThemeScorecardRow(BaseModel):
    model_config = STRICT_CONFIG

    theme: str = Field(min_length=1)
    total: StrictInt = Field(ge=0)
    confirmed: StrictInt = Field(ge=0)
    partial: StrictInt = Field(ge=0)
    regime_shifted: StrictInt = Field(ge=0)
    refuted: StrictInt = Field(ge=0)
    data_revised: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def check_sum(self) -> EvolutionThemeScorecardRow:
        bucket_sum = (
            self.confirmed + self.partial + self.regime_shifted + self.refuted + self.data_revised
        )
        if bucket_sum != self.total:
            raise ValueError(f"Scorecard row {self.theme}: sum={bucket_sum} != total={self.total}")
        return self


class EvolutionData(BaseModel):
    """Read-only validation schema for data/generated/evolution.json."""

    model_config = STRICT_CONFIG

    generated_at: str
    regimes: list[EvolutionRegime] = Field(min_length=4, max_length=4)
    parallel_bands: list[EvolutionParallelBand] = Field(min_length=4)
    small_multiples: list[EvolutionSmallMultipleGroup] = Field(min_length=1)
    theme_scorecard: list[EvolutionThemeScorecardRow] = Field(min_length=9, max_length=9)

    @field_validator("generated_at")
    @classmethod
    def check_ts(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid evolution generated_at: {v!r}")
        return v


# ---------------------------------------------------------------------------
# M2B Production Web & Download Output Contracts
# ---------------------------------------------------------------------------


class StudyIndexItem(BaseModel):
    """Exact 23-key contract for data/generated/studies-index.json."""

    model_config = STRICT_CONFIG

    rank: StrictInt = Field(ge=1, le=1000)
    shard: StrictInt = Field(ge=0, le=9)
    slug: str = Field(min_length=1, max_length=72)
    doi: str
    title: str = Field(min_length=1)
    authors_short: str = Field(min_length=1)
    year: StrictInt = Field(ge=1800, le=2030)
    decade: str
    journal: str = Field(min_length=1)
    field: str = Field(min_length=1)
    citations_openalex: StrictInt = Field(ge=0)
    citation_velocity: float = Field(ge=0.0)
    study_type: str = Field(min_length=1)
    core_claim_short: str = Field(min_length=10, max_length=180)
    audit_status: AuditStatus
    flag_count: StrictInt = Field(ge=0)
    highest_severity: FlagSeverity | None = None
    flag_codes: list[str]
    has_retraction: bool
    cites_retracted_count: StrictInt = Field(ge=0)
    critique_count: StrictInt = Field(ge=0)
    replication_slug: str | None = None
    replication_verdict: ReplicationVerdict | None = None

    @field_validator("slug")
    @classmethod
    def check_slug(cls, v: str) -> str:
        if not STUDY_SLUG_RE.fullmatch(v):
            raise ValueError(f"Invalid study slug: {v!r}")
        return v

    @field_validator("doi")
    @classmethod
    def check_doi(cls, v: str) -> str:
        if v != v.strip().lower() or not DOI_RE.fullmatch(v):
            raise ValueError(f"Invalid normalized DOI: {v!r}")
        return v

    @field_validator("decade")
    @classmethod
    def check_decade(cls, v: str) -> str:
        if not DECADE_RE.fullmatch(v):
            raise ValueError(f"Invalid decade: {v!r}")
        return v

    @field_validator("flag_codes")
    @classmethod
    def check_flag_codes(cls, v: list[str]) -> list[str]:
        for code in v:
            if not FLAG_CODE_RE.fullmatch(code):
                raise ValueError(f"Invalid flag_code: {code!r}")
        if len(v) != len(set(v)):
            raise ValueError(f"Duplicate flag_codes: {v}")
        return v

    @model_validator(mode="after")
    def check_consistency(self) -> StudyIndexItem:
        expected_shard = (self.rank - 1) // 100
        if self.shard != expected_shard:
            raise ValueError(f"{self.slug}: shard={self.shard} != expected {expected_shard}")
        expected_decade = f"{(self.year // 10) * 10}s"
        if self.decade != expected_decade:
            raise ValueError(f"{self.slug}: decade={self.decade} != expected {expected_decade}")
        if self.flag_count != len(self.flag_codes):
            raise ValueError(
                f"{self.slug}: flag_count={self.flag_count} != len(flag_codes)={len(self.flag_codes)}"
            )
        if self.flag_count == 0 and self.highest_severity is not None:
            raise ValueError(f"{self.slug}: highest_severity must be None when flag_count == 0")
        if self.flag_count > 0 and self.highest_severity is None:
            raise ValueError(f"{self.slug}: highest_severity cannot be None when flag_count > 0")
        if (self.replication_slug is None) != (self.replication_verdict is None):
            raise ValueError(
                f"{self.slug}: replication_slug and replication_verdict must both be null or both set"
            )
        if self.replication_slug is not None and not REPLICATION_SLUG_RE.fullmatch(
            self.replication_slug
        ):
            raise ValueError(f"{self.slug}: invalid replication_slug {self.replication_slug!r}")
        return self


class StudyDossier(StudyIndexItem):
    """Exact 39-key contract for data/generated/studies-shards/shard-{0..9}.json."""

    model_config = STRICT_CONFIG

    paper_id: str
    nber_wp_id: str | None = None
    repec_handle: str | None = None
    issn: str | None = None
    repec_journal_if: float | None = Field(default=None, ge=0.0)
    primary_topic: str = Field(min_length=1)
    authors: list[StudyAuthor] = Field(min_length=1)
    citations: StudyCitations
    open_access: OpenAccessInfo
    abstract: str | None = None
    breakdown: StudyBreakdown
    reference_audit: ReferenceAudit
    published_critiques: list[PublishedCritiqueRecord]
    flags: list[AuditFlag]
    bibtex: str = Field(min_length=1)
    audited_at: str

    @field_validator("paper_id")
    @classmethod
    def check_paper_id(cls, v: str) -> str:
        if not PAPER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid paper_id: {v!r}")
        return v

    @field_validator("repec_handle")
    @classmethod
    def check_repec_handle(cls, v: str | None) -> str | None:
        if v is not None and (":c:" in v.lower() or "/c/" in v.lower()):
            raise ValueError(f"Forbidden software/issue-c RePEc token in repec_handle: {v!r}")
        return v

    @field_validator("audited_at")
    @classmethod
    def check_audited_at(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid audited_at: {v!r}")
        return v

    @model_validator(mode="after")
    def check_dossier_consistency(self) -> StudyDossier:
        if self.citations_openalex != self.citations.openalex:
            raise ValueError(f"{self.slug}: citations_openalex != citations.openalex")
        if self.study_type != self.breakdown.study_type:
            raise ValueError(f"{self.slug}: study_type != breakdown.study_type")
        if self.flag_count != len(self.flags):
            raise ValueError(f"{self.slug}: flag_count != len(flags)")
        if self.flag_codes != [f.code for f in self.flags]:
            raise ValueError(f"{self.slug}: flag_codes != [f.code for f in flags]")
        if self.cites_retracted_count != len(self.reference_audit.retracted_references):
            raise ValueError(f"{self.slug}: cites_retracted_count mismatch")
        if self.critique_count != len(self.published_critiques):
            raise ValueError(f"{self.slug}: critique_count mismatch")
        if self.has_retraction != ("DIRECT_RETRACTION" in self.flag_codes):
            raise ValueError(f"{self.slug}: has_retraction mismatch")
        return self


class DataFreshness(BaseModel):
    model_config = STRICT_CONFIG

    corpus_as_of: str = Field(min_length=10)
    audit_as_of: str = Field(min_length=10)
    replications_as_of: str = Field(min_length=10)
    retraction_watch_as_of: str | None = None
    retraction_watch_rows: StrictInt | None = Field(default=None, ge=0)
    latest_observation_date: str | None = None
    providers: dict[DataProvider, str] | None = None


class SummaryData(BaseModel):
    """Exact 13-key contract for data/generated/summary.json."""

    model_config = STRICT_CONFIG

    generated_at: str
    corpus_count: StrictInt = Field(ge=1)
    flagged_changes_needed_count: StrictInt = Field(ge=0)
    critical_count: StrictInt = Field(ge=0)
    replications_count: StrictInt = Field(ge=1)
    verdict_counts: dict[ReplicationVerdict, StrictInt]
    audit_status_counts: dict[AuditStatus, StrictInt]
    decade_counts: dict[str, StrictInt]
    field_counts: dict[str, StrictInt]
    provider_counts: dict[DataProvider, StrictInt]
    spotlight_audit_slugs: list[str] = Field(min_length=4)
    spotlight_replication_slugs: list[str] = Field(min_length=4)
    data_freshness: DataFreshness

    @field_validator("generated_at")
    @classmethod
    def check_ts(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid generated_at: {v!r}")
        return v

    @model_validator(mode="after")
    def check_complete_maps(self) -> SummaryData:
        if set(self.verdict_counts.keys()) != set(ALL_VERDICTS):
            raise ValueError("verdict_counts must contain all 5 ReplicationVerdict keys")
        if set(self.audit_status_counts.keys()) != set(ALL_AUDIT_STATUSES):
            raise ValueError("audit_status_counts must contain all 4 AuditStatus keys")
        if set(self.provider_counts.keys()) != set(ALL_PROVIDERS):
            raise ValueError("provider_counts must contain all 8 DataProvider keys")
        return self


class FieldFlagRate(BaseModel):
    model_config = STRICT_CONFIG

    field: str = Field(min_length=1)
    total: StrictInt = Field(ge=1)
    flagged: StrictInt = Field(ge=0)
    critical: StrictInt = Field(ge=0)
    changes_needed: StrictInt = Field(ge=0)
    regime_shifted: StrictInt = Field(ge=0)
    verified: StrictInt = Field(ge=0)
    flag_rate: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_bucket(self) -> FieldFlagRate:
        if self.critical + self.changes_needed + self.regime_shifted + self.verified != self.total:
            raise ValueError(f"FieldFlagRate {self.field}: status counts do not sum to total")
        if self.flagged > self.total:
            raise ValueError(f"FieldFlagRate {self.field}: flagged > total")
        return self


class DecadeFlagRate(BaseModel):
    model_config = STRICT_CONFIG

    decade: str
    total: StrictInt = Field(ge=1)
    flagged: StrictInt = Field(ge=0)
    critical: StrictInt = Field(ge=0)
    changes_needed: StrictInt = Field(ge=0)
    regime_shifted: StrictInt = Field(ge=0)
    verified: StrictInt = Field(ge=0)
    flag_rate: float = Field(ge=0.0, le=1.0)

    @field_validator("decade")
    @classmethod
    def check_decade(cls, v: str) -> str:
        if not DECADE_RE.fullmatch(v):
            raise ValueError(f"Invalid decade: {v!r}")
        return v

    @model_validator(mode="after")
    def check_bucket(self) -> DecadeFlagRate:
        if self.critical + self.changes_needed + self.regime_shifted + self.verified != self.total:
            raise ValueError(f"DecadeFlagRate {self.decade}: status counts do not sum to total")
        if self.flagged > self.total:
            raise ValueError(f"DecadeFlagRate {self.decade}: flagged > total")
        return self


class BlastRadiusFlow(BaseModel):
    model_config = STRICT_CONFIG

    source: str = Field(min_length=1, max_length=26)
    intermediary: str = Field(min_length=1, max_length=22)
    target: str = Field(min_length=1)
    value: StrictInt = Field(gt=0)
    severity: FlagSeverity
    sample_slugs: list[str] = Field(min_length=1)


class AuditSummaryData(BaseModel):
    """Exact 11-key contract for data/generated/audit-summary.json."""

    model_config = STRICT_CONFIG

    generated_at: str
    total_audited: StrictInt = Field(ge=1)
    total_flagged: StrictInt = Field(ge=0)
    total_flags_emitted: StrictInt = Field(ge=0)
    flag_code_counts: dict[str, StrictInt]
    pillar_counts: dict[AuditPillar, StrictInt]
    severity_counts: dict[FlagSeverity, StrictInt]
    field_flag_rates: list[FieldFlagRate] = Field(min_length=1)
    decade_flag_rates: list[DecadeFlagRate] = Field(min_length=1)
    blast_radius_flows: list[BlastRadiusFlow] = Field(min_length=1)
    top_flagged_slugs: list[str] = Field(min_length=1)

    @field_validator("generated_at")
    @classmethod
    def check_ts(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid generated_at: {v!r}")
        return v

    @model_validator(mode="after")
    def check_maps(self) -> AuditSummaryData:
        if set(self.pillar_counts.keys()) != set(ALL_PILLARS):
            raise ValueError("pillar_counts must contain all 6 AuditPillar keys")
        if set(self.severity_counts.keys()) != set(ALL_SEVERITIES):
            raise ValueError("severity_counts must contain all 5 FlagSeverity keys")
        for code, count in self.flag_code_counts.items():
            if not FLAG_CODE_RE.fullmatch(code):
                raise ValueError(f"Invalid flag code in flag_code_counts: {code!r}")
            if count < 0:
                raise ValueError(f"Negative count in flag_code_counts[{code!r}]")
        return self


class GeneratedArtifactEntry(BaseModel):
    model_config = STRICT_CONFIG

    path: str = Field(min_length=1)
    size_bytes: StrictInt = Field(ge=0)
    sha256: str
    record_count: StrictInt | None = Field(default=None, ge=0)

    @field_validator("sha256")
    @classmethod
    def check_sha(cls, v: str) -> str:
        if not SHA256_RE.fullmatch(v):
            raise ValueError(f"Invalid sha256: {v!r}")
        return v


class GeneratedCounts(BaseModel):
    model_config = STRICT_CONFIG

    corpus_papers: StrictInt = Field(ge=0)
    study_shards: StrictInt = Field(ge=0)
    flagged_papers: StrictInt = Field(ge=0)
    audit_flags_total: StrictInt = Field(ge=0)
    replications: StrictInt = Field(ge=0)
    evolution_regimes: StrictInt = Field(ge=0)


class GeneratedManifest(BaseModel):
    """Exact 5-key contract for data/generated/manifest.json."""

    model_config = STRICT_CONFIG

    generated_at: str
    pipeline_version: str = Field(min_length=1)
    counts: GeneratedCounts
    source_urls: dict[str, str] = Field(min_length=1)
    artifacts: list[GeneratedArtifactEntry] = Field(min_length=1)

    @field_validator("generated_at")
    @classmethod
    def check_ts(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid generated_at: {v!r}")
        return v

    @field_validator("source_urls")
    @classmethod
    def check_source_urls(cls, v: dict[str, str]) -> dict[str, str]:
        for k, url in v.items():
            if not URL_RE.fullmatch(url):
                raise ValueError(f"Invalid source_urls[{k!r}]: {url!r}")
        return v


class DownloadFileEntry(BaseModel):
    model_config = STRICT_CONFIG

    filename: str = Field(min_length=1)
    path: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    format: DownloadFormat
    size_bytes: StrictInt = Field(ge=0)
    record_count: StrictInt = Field(ge=0)
    sha256: str
    generated_at: str

    @field_validator("path")
    @classmethod
    def check_path(cls, v: str) -> str:
        if not v.startswith("/data/downloads/"):
            raise ValueError(f"Download path must start with '/data/downloads/': {v!r}")
        return v

    @field_validator("sha256")
    @classmethod
    def check_sha(cls, v: str) -> str:
        if not SHA256_RE.fullmatch(v):
            raise ValueError(f"Invalid sha256: {v!r}")
        return v

    @field_validator("generated_at")
    @classmethod
    def check_ts(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid generated_at: {v!r}")
        return v


class DownloadManifest(BaseModel):
    """Exact 3-key contract for public/data/downloads/manifest.json."""

    model_config = STRICT_CONFIG

    generated_at: str
    version: str = Field(min_length=1)
    files: list[DownloadFileEntry] = Field(min_length=6, max_length=6)

    @field_validator("generated_at")
    @classmethod
    def check_ts(cls, v: str) -> str:
        if not ISO_UTC_RE.fullmatch(v):
            raise ValueError(f"Invalid generated_at: {v!r}")
        return v


class AuditFlagFlatRow(BaseModel):
    """Exact 17-key flag-grain contract for public/data/downloads/audit-flags.json."""

    model_config = STRICT_CONFIG

    paper_rank: StrictInt = Field(ge=1, le=1000)
    paper_slug: str = Field(min_length=1, max_length=72)
    paper_doi: str
    paper_title: str = Field(min_length=1)
    authors_short: str = Field(min_length=1)
    year: StrictInt = Field(ge=1800, le=2030)
    field: str = Field(min_length=1)
    audit_status: AuditStatus
    code: str
    pillar: AuditPillar
    severity: FlagSeverity
    epistemic_tier: EpistemicTier
    title: str = Field(min_length=10, max_length=140)
    summary: str = Field(min_length=16, max_length=600)
    recommended_change: str = Field(min_length=12, max_length=400)
    evidence: dict[str, Any] = Field(min_length=1)
    source_urls: list[str] = Field(min_length=1)

    @field_validator("paper_slug")
    @classmethod
    def check_paper_slug(cls, v: str) -> str:
        if not STUDY_SLUG_RE.fullmatch(v):
            raise ValueError(f"Invalid paper_slug: {v!r}")
        return v

    @field_validator("paper_doi")
    @classmethod
    def check_paper_doi(cls, v: str) -> str:
        if v != v.strip().lower() or not DOI_RE.fullmatch(v):
            raise ValueError(f"Invalid normalized paper_doi: {v!r}")
        return v

    @field_validator("code")
    @classmethod
    def check_code(cls, v: str) -> str:
        if not FLAG_CODE_RE.fullmatch(v):
            raise ValueError(f"Invalid flag code: {v!r}")
        return v

    @field_validator("evidence")
    @classmethod
    def check_evidence(cls, v: dict[str, Any]) -> dict[str, Any]:
        if not v:
            raise ValueError("evidence must be a non-empty dictionary")
        bad = find_nonfinite_or_bad_strings(v, "evidence")
        if bad:
            raise ValueError(f"Non-finite or forbidden sentinel in evidence: {bad[0]}")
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
