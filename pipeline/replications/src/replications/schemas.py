"""Strict Pydantic v2 data contracts for the Econ Canon live replications pipeline.

Every output schema (`ReplicationSummary`, `ReplicationDetail`, `EvolutionData`)
conforms field-for-field to `PROJECT.md § Interface Contracts § 3` with zero
extra fields, zero NaN/Infinity floats, and deterministic strict JSON dumping.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Canonical literals (100% parity with PROJECT.md § Interface Contracts § 3)
# ---------------------------------------------------------------------------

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

ThemeName = Literal[
    "Growth, Convergence & Institutions",
    "Inflation, Monetary Policy & Cycles",
    "Fiscal Policy & Sovereign Debt",
    "Inequality & Capital-Labour Share",
    "Banking Crises & Credit Cycles",
    "Asset Pricing & Market Efficiency",
    "Labour Markets & Demographics",
    "Trade, Exchange Rates & Globalisation",
    "Energy, Climate & Structural Change",
]

ChartArchetype = Literal[
    "line",
    "slopegraph",
    "lollipop",
    "scatter",
    "small_multiples",
]

SeriesRole = Literal["focal", "baseline", "context", "threshold"]

RegimeId = Literal["pre-1980", "great-moderation", "gfc-zlb", "post-covid"]

# ---------------------------------------------------------------------------
# Validation regexes & helper validators
# ---------------------------------------------------------------------------

REP_ID_RE = re.compile(r"^REP-(?:0[1-9]|[1-6][0-9]|70)$")
REP_SLUG_RE = re.compile(r"^rep-(?:0[1-9]|[1-6][0-9]|70)-[a-z0-9]+(?:-[a-z0-9]+)*$")
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
OPENALEX_ID_RE = re.compile(r"^W\d+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _reject_bool_numeric(value: Any) -> Any:
    """Reject Python/NumPy booleans in numeric fields while accepting ints/floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean value is not valid for a numeric field")
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


FiniteFloat = Annotated[float, BeforeValidator(_reject_bool_numeric)]
StrictInt = Annotated[int, BeforeValidator(_reject_bool_numeric)]


def _validate_canonical_doi(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("DOI must be a non-empty string")
    if value != value.strip():
        raise ValueError("DOI must not contain leading or trailing whitespace")
    if value != value.lower():
        raise ValueError(f"DOI must be lowercase: {value!r}")
    if value.startswith(("http://", "https://", "doi:")):
        raise ValueError(f"DOI must not include URL or 'doi:' prefix: {value!r}")
    if not DOI_RE.match(value):
        raise ValueError(f"Invalid canonical DOI format: {value!r}")
    return value


def _validate_http_url(value: str) -> str:
    if not isinstance(value, str) or not value.startswith(("https://", "http://")):
        raise ValueError(f"URL must start with https:// or http://: {value!r}")
    if any(ch.isspace() for ch in value):
        raise ValueError(f"URL must not contain whitespace: {value!r}")
    return value


def _validate_iso_datetime(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("ISO-8601 timestamp must be a non-empty string")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    return value


def _validate_iso_date(value: str) -> str:
    if not isinstance(value, str) or not ISO_DATE_RE.match(value):
        raise ValueError(f"Expected ISO calendar date YYYY-MM-DD, got: {value!r}")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date: {value!r}") from exc
    return value


def _validate_non_empty_no_trailing_period(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("Headline/title must not be empty or whitespace")
    if stripped.endswith("."):
        raise ValueError(
            f"DCO headline/title must not end with a trailing full stop: {value!r}"
        )
    return value


def _validate_non_empty_text(value: str) -> str:
    if not value.strip():
        raise ValueError("Text field must not be blank or whitespace-only")
    return value


class StrictBaseModel(BaseModel):
    """Strict Pydantic v2 base rejecting NaN/Inf, unknown keys, and unvalidated clones."""

    model_config = ConfigDict(
        allow_inf_nan=False,
        revalidate_instances="always",
        extra="forbid",
    )


def _unwrap_for_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {k: _unwrap_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unwrap_for_json(item) for item in value]
    return value


def dump_strict_json(
    obj: BaseModel | list[Any] | tuple[Any, ...] | dict[str, Any],
    indent: int = 2,
) -> str:
    """Serialize models or nested containers to strict JSON (forbids NaN/Inf, preserves Unicode)."""
    payload = _unwrap_for_json(obj)
    return json.dumps(payload, allow_nan=False, indent=indent, ensure_ascii=False)


# ---------------------------------------------------------------------------
# A. Chart & Series Models
# ---------------------------------------------------------------------------


class SparklinePoint(StrictBaseModel):
    x: str = Field(..., min_length=1)
    y: FiniteFloat


class ChartPoint(StrictBaseModel):
    x: str = Field(..., min_length=1)
    y: FiniteFloat | None = None


class RegimeMarker(StrictBaseModel):
    x: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)


class ChartCallout(StrictBaseModel):
    x: str = Field(..., min_length=1)
    y: FiniteFloat
    title: str = Field(..., min_length=1)
    subtitle: str


class ChartSeries(StrictBaseModel):
    id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    role: SeriesRole
    points: list[ChartPoint] = Field(..., min_length=1)

    @field_validator("points")
    @classmethod
    def _require_at_least_one_non_null_point(
        cls, points: list[ChartPoint]
    ) -> list[ChartPoint]:
        if not any(pt.y is not None for pt in points):
            raise ValueError("ChartSeries must contain at least one non-null y value")
        return points


class ChartSpec(StrictBaseModel):
    archetype: ChartArchetype
    x_label: str = Field(..., min_length=1)
    y_label: str = Field(..., min_length=1)
    y_unit: str
    zero_baseline: bool
    original_window_band: tuple[str, str] | None = None
    regime_markers: list[RegimeMarker] = Field(default_factory=list)
    callouts: list[ChartCallout] = Field(default_factory=list)
    series: list[ChartSeries] = Field(..., min_length=1)

    @field_validator("series")
    @classmethod
    def _require_focal_series(cls, series: list[ChartSeries]) -> list[ChartSeries]:
        if not any(s.role == "focal" for s in series):
            raise ValueError("ChartSpec.series must include at least one 'focal' series")
        return series


# ---------------------------------------------------------------------------
# B. Statistics & Structural Break Models
# ---------------------------------------------------------------------------


class PeriodStats(StrictBaseModel):
    window: str = Field(..., min_length=1)
    n_obs: StrictInt = Field(..., ge=5)
    estimate: FiniteFloat
    std_error: FiniteFloat | None = Field(default=None, ge=0.0)
    p_value: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    r_squared: FiniteFloat | None = None
    extra: dict[str, FiniteFloat | str | None] = Field(default_factory=dict)

    @field_validator("extra", mode="before")
    @classmethod
    def _coerce_none_extra_to_dict(cls, value: Any) -> Any:
        if value is None:
            return {}
        return value


class StructuralBreakTest(StrictBaseModel):
    test_name: str = Field(..., min_length=1)
    statistic: FiniteFloat | None = None
    p_value: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    break_year: StrictInt | None = Field(default=None, ge=1800, le=2035)


class ReplicationStatistics(StrictBaseModel):
    original: PeriodStats
    modern: PeriodStats
    structural_break_test: StructuralBreakTest


# ---------------------------------------------------------------------------
# C. Data Provenance & Registry Metadata Models
# ---------------------------------------------------------------------------


class DataSourceRecord(StrictBaseModel):
    provider: DataProvider
    series_id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    url: str
    fetched_at: str
    start_date: str = Field(..., min_length=1)
    end_date: str = Field(..., min_length=1)
    observation_count: StrictInt = Field(..., gt=0)
    transformation: str = Field(..., min_length=1)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("fetched_at")
    @classmethod
    def _check_fetched_at(cls, value: str) -> str:
        return _validate_iso_datetime(value)


class DataSourceMeta(StrictBaseModel):
    provider: DataProvider
    series_id: str = Field(..., min_length=1)
    url: str
    fetched_at: str
    sha256: str
    raw_path: str = Field(..., min_length=1)
    byte_size: StrictInt = Field(..., gt=0)
    start_date: str = Field(..., min_length=1)
    end_date: str = Field(..., min_length=1)
    observation_count: StrictInt = Field(..., gt=0)

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("fetched_at")
    @classmethod
    def _check_fetched_at(cls, value: str) -> str:
        return _validate_iso_datetime(value)

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str) -> str:
        if not SHA256_RE.match(value):
            raise ValueError(f"Invalid SHA-256 hex digest: {value!r}")
        return value

    def to_source_record(
        self, label: str, transformation: str
    ) -> DataSourceRecord:
        """Convert provider cache metadata to a `ReplicationDetail.data_sources` record."""
        return DataSourceRecord(
            provider=self.provider,
            series_id=self.series_id,
            label=label,
            url=self.url,
            fetched_at=self.fetched_at,
            start_date=self.start_date,
            end_date=self.end_date,
            observation_count=self.observation_count,
            transformation=transformation,
        )


# ---------------------------------------------------------------------------
# D. Study Registry & Replication Output Models
# ---------------------------------------------------------------------------


class StudyMeta(StrictBaseModel):
    id: str
    slug: str
    title: str = Field(..., min_length=1)
    paper_title: str = Field(..., min_length=1)
    paper_authors: str = Field(..., min_length=1)
    paper_year: StrictInt = Field(..., ge=1776, le=2030)
    paper_doi: str
    openalex_id: str
    openalex_doi_alias: str | None = None
    theme: ThemeName
    replication_scope: ReplicationScope
    original_window: str = Field(..., min_length=1)
    modern_window: str = Field(..., min_length=1)
    original_claim: str = Field(..., min_length=1)
    scope_caveat: str | None = None

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not REP_ID_RE.match(value):
            raise ValueError(f"Invalid replication ID (expected REP-01..REP-70): {value!r}")
        return value

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        if not REP_SLUG_RE.match(value):
            raise ValueError(f"Invalid replication slug: {value!r}")
        return value

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str) -> str:
        return _validate_non_empty_no_trailing_period(value)

    @field_validator("paper_doi")
    @classmethod
    def _check_doi(cls, value: str) -> str:
        return _validate_canonical_doi(value)

    @field_validator("openalex_id")
    @classmethod
    def _check_openalex_id(cls, value: str) -> str:
        if not OPENALEX_ID_RE.match(value):
            raise ValueError(f"Invalid OpenAlex Work ID: {value!r}")
        return value

    @field_validator("openalex_doi_alias")
    @classmethod
    def _check_openalex_doi_alias(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_doi(value)

    @model_validator(mode="after")
    def _check_study_invariants(self) -> StudyMeta:
        expected_prefix = f"{self.id.lower()}-"
        if not self.slug.startswith(expected_prefix):
            raise ValueError(
                f"Study slug {self.slug!r} must start with {expected_prefix!r}"
            )
        if self.replication_scope == "Aggregate Macro Structural Replication":
            if not self.scope_caveat or not self.scope_caveat.strip():
                raise ValueError(
                    f"{self.id}: Aggregate Macro Structural Replication requires a non-empty scope_caveat"
                )
        return self


class ReplicationSummary(StrictBaseModel):
    """Exact 26-field contract matching `PROJECT.md § Interface Contracts § 3`."""

    id: str
    slug: str
    title: str = Field(..., min_length=1)
    paper_title: str = Field(..., min_length=1)
    paper_authors: str = Field(..., min_length=1)
    paper_year: StrictInt = Field(..., ge=1776, le=2030)
    paper_doi: str
    paper_slug: str | None = None
    theme: ThemeName
    replication_scope: ReplicationScope
    providers: list[DataProvider] = Field(..., min_length=1)
    series_ids: list[str] = Field(..., min_length=1)
    original_window: str = Field(..., min_length=1)
    modern_window: str = Field(..., min_length=1)
    metric_name: str = Field(..., min_length=1)
    metric_unit: str = Field(..., min_length=1)
    original_estimate: FiniteFloat
    modern_estimate: FiniteFloat
    delta_abs: FiniteFloat
    delta_pct: FiniteFloat | None = None
    p_value_modern: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    verdict: ReplicationVerdict
    verdict_rationale: str = Field(..., min_length=1)
    headline_takeaway: str = Field(..., min_length=1)
    sparkline: list[SparklinePoint] = Field(..., min_length=12, max_length=24)
    data_as_of: str

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not REP_ID_RE.match(value):
            raise ValueError(f"Invalid replication ID (expected REP-01..REP-70): {value!r}")
        return value

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, value: str) -> str:
        if not REP_SLUG_RE.match(value):
            raise ValueError(f"Invalid replication slug: {value!r}")
        return value

    @field_validator("paper_doi")
    @classmethod
    def _check_doi(cls, value: str) -> str:
        return _validate_canonical_doi(value)

    @field_validator("providers")
    @classmethod
    def _check_unique_providers(
        cls, providers: list[DataProvider]
    ) -> list[DataProvider]:
        if len(providers) != len(set(providers)):
            raise ValueError(f"Duplicate entries in providers: {providers!r}")
        return providers

    @field_validator("series_ids")
    @classmethod
    def _check_series_ids(cls, series_ids: list[str]) -> list[str]:
        for sid in series_ids:
            if not isinstance(sid, str) or not sid.strip():
                raise ValueError("Each entry in series_ids must be a non-empty string")
        return series_ids

    @field_validator("title", "headline_takeaway")
    @classmethod
    def _check_headline_takeaway(cls, value: str) -> str:
        return _validate_non_empty_no_trailing_period(value)

    @field_validator("verdict_rationale")
    @classmethod
    def _check_non_blank(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("data_as_of")
    @classmethod
    def _check_data_as_of(cls, value: str) -> str:
        return _validate_iso_date(value)

    @model_validator(mode="after")
    def _check_slug_matches_id(self) -> ReplicationSummary:
        expected_prefix = f"{self.id.lower()}-"
        if not self.slug.startswith(expected_prefix):
            raise ValueError(
                f"Replication slug {self.slug!r} must start with {expected_prefix!r}"
            )
        return self


class ReplicationDetail(ReplicationSummary):
    """Exact 33-field contract matching `PROJECT.md § Interface Contracts § 3`."""

    original_claim: str = Field(..., min_length=1)
    methodology_summary: str = Field(..., min_length=1)
    scope_caveat: str | None = None
    statistics: ReplicationStatistics
    chart_spec: ChartSpec
    evolution_narrative: str = Field(..., min_length=1)
    data_sources: list[DataSourceRecord] = Field(..., min_length=1)

    @field_validator("original_claim", "methodology_summary", "evolution_narrative")
    @classmethod
    def _check_detail_text_non_blank(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @model_validator(mode="after")
    def _check_detail_invariants(self) -> ReplicationDetail:
        if self.replication_scope == "Aggregate Macro Structural Replication":
            if not self.scope_caveat or not self.scope_caveat.strip():
                raise ValueError(
                    f"{self.id}: Aggregate Macro Structural Replication requires non-empty scope_caveat"
                )
        source_providers = {ds.provider for ds in self.data_sources}
        declared_providers = set(self.providers)
        if source_providers != declared_providers:
            raise ValueError(
                f"Declared providers {sorted(declared_providers)} must exactly match "
                f"data_sources providers {sorted(source_providers)}"
            )
        return self

    def to_summary(self) -> ReplicationSummary:
        """Project this full detail record down to a validated 26-field `ReplicationSummary`."""
        summary_fields = set(ReplicationSummary.model_fields.keys())
        return ReplicationSummary.model_validate(
            self.model_dump(include=summary_fields)
        )


# ---------------------------------------------------------------------------
# E. Macro Evolution Models (`data/generated/evolution.json`)
# ---------------------------------------------------------------------------


class RegimeKeyStat(StrictBaseModel):
    label: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    unit: str


class MacroRegime(StrictBaseModel):
    id: RegimeId
    label: str = Field(..., min_length=1)
    years: str = Field(..., min_length=1)
    start_year: StrictInt
    end_year: StrictInt
    editorial_thesis: str = Field(..., min_length=1)
    key_stats: list[RegimeKeyStat] = Field(..., min_length=1)
    featured_replication_slugs: list[str]
    featured_paper_slugs: list[str]

    @model_validator(mode="after")
    def _check_year_order(self) -> MacroRegime:
        if self.end_year < self.start_year:
            raise ValueError(
                f"MacroRegime end_year ({self.end_year}) must be >= start_year ({self.start_year})"
            )
        return self


class YearValuePoint(StrictBaseModel):
    year: StrictInt
    value: FiniteFloat | None = None


class YearCallout(StrictBaseModel):
    year: StrictInt
    value: FiniteFloat
    label: str = Field(..., min_length=1)


class ParallelBand(StrictBaseModel):
    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    unit: str
    provider_attribution: str = Field(..., min_length=1)
    linked_replication_slug: str = Field(..., min_length=1)
    points: list[YearValuePoint] = Field(..., min_length=1)
    callouts: list[YearCallout] = Field(default_factory=list)


class SmallMultiplePanel(StrictBaseModel):
    label: str = Field(..., min_length=1)
    verdict: ReplicationVerdict
    linked_replication_slug: str = Field(..., min_length=1)
    points: list[YearValuePoint] = Field(..., min_length=1)


class SmallMultipleGroup(StrictBaseModel):
    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    subtitle: str = Field(..., min_length=1)
    y_unit: str
    shared_domain: tuple[FiniteFloat, FiniteFloat]
    panels: list[SmallMultiplePanel] = Field(..., min_length=1)

    @field_validator("shared_domain")
    @classmethod
    def _check_domain_order(
        cls, domain: tuple[float, float]
    ) -> tuple[float, float]:
        if domain[1] <= domain[0]:
            raise ValueError(
                f"shared_domain upper bound ({domain[1]}) must exceed lower bound ({domain[0]})"
            )
        return domain


class ThemeScorecardRow(StrictBaseModel):
    theme: ThemeName
    total: StrictInt = Field(..., ge=0)
    confirmed: StrictInt = Field(..., ge=0)
    partial: StrictInt = Field(..., ge=0)
    regime_shifted: StrictInt = Field(..., ge=0)
    refuted: StrictInt = Field(..., ge=0)
    data_revised: StrictInt = Field(..., ge=0)

    @model_validator(mode="after")
    def _check_counts_sum_to_total(self) -> ThemeScorecardRow:
        subtotal = (
            self.confirmed
            + self.partial
            + self.regime_shifted
            + self.refuted
            + self.data_revised
        )
        if subtotal != self.total:
            raise ValueError(
                f"ThemeScorecardRow counts sum to {subtotal}, expected total={self.total}"
            )
        return self


REQUIRED_REGIME_IDS: frozenset[RegimeId] = frozenset(
    {"pre-1980", "great-moderation", "gfc-zlb", "post-covid"}
)


class EvolutionData(StrictBaseModel):
    """Exact contract for `data/generated/evolution.json` (`PROJECT.md` L351-395)."""

    generated_at: str
    regimes: list[MacroRegime] = Field(..., min_length=4, max_length=4)
    parallel_bands: list[ParallelBand] = Field(..., min_length=1)
    small_multiples: list[SmallMultipleGroup] = Field(..., min_length=1)
    theme_scorecard: list[ThemeScorecardRow] = Field(..., min_length=1)

    @field_validator("generated_at")
    @classmethod
    def _check_generated_at(cls, value: str) -> str:
        return _validate_iso_datetime(value)

    @field_validator("regimes")
    @classmethod
    def _check_all_four_regimes_present(
        cls, regimes: list[MacroRegime]
    ) -> list[MacroRegime]:
        ids = {r.id for r in regimes}
        if ids != REQUIRED_REGIME_IDS:
            missing = sorted(REQUIRED_REGIME_IDS - ids)
            raise ValueError(
                f"EvolutionData.regimes must contain all 4 canonical regimes; missing: {missing}"
            )
        return regimes


__all__ = [
    "ChartArchetype",
    "ChartCallout",
    "ChartPoint",
    "ChartSeries",
    "ChartSpec",
    "DataProvider",
    "DataSourceMeta",
    "DataSourceRecord",
    "EvolutionData",
    "FiniteFloat",
    "MacroRegime",
    "ParallelBand",
    "PeriodStats",
    "RegimeId",
    "RegimeKeyStat",
    "ReplicationDetail",
    "ReplicationScope",
    "ReplicationStatistics",
    "ReplicationSummary",
    "ReplicationVerdict",
    "SeriesRole",
    "SmallMultipleGroup",
    "SmallMultiplePanel",
    "SparklinePoint",
    "StrictBaseModel",
    "StrictInt",
    "StructuralBreakTest",
    "StudyMeta",
    "ThemeName",
    "ThemeScorecardRow",
    "YearCallout",
    "YearValuePoint",
    "dump_strict_json",
]
