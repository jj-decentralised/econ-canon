// Canonical TypeScript interfaces matching PROJECT.md § Interface Contracts.
// Shared across M4 (Data Layer & Chart Engine) and M5 (Editorial Routes).

export interface StudyAuthor {
  name: string;
  orcid: string | null;
  institution: string | null;
}

export interface CitationYearCount {
  year: number;
  count: number;
}

export interface OpenAccessInfo {
  is_oa: boolean;
  status: string;
  url: string | null;
}

export interface RawCorpusPaper {
  rank: number; // 1..1000
  slug: string; // unique URL slug
  paper_id: string; // OpenAlex ID e.g. "W2157028860" (or canonical Crossref fallback ID)
  doi: string; // lowercase normalized DOI without https://doi.org/ prefix
  nber_wp_id: string | null; // e.g. "w15639"
  repec_handle: string | null; // e.g. "RePEc:aea:aecrev:..."
  title: string;
  authors: StudyAuthor[];
  authors_short: string; // e.g. "Reinhart & Rogoff" or "Acemoglu et al."
  year: number; // 4-digit canonical original publication year
  decade: string; // e.g. "1970s", "2010s"
  journal: string;
  issn: string | null;
  repec_journal_if: number | null;
  field: string; // Normalized discipline bucket (1 of 9 themes + Econometrics/Theory/Micro)
  primary_topic: string;
  citations: {
    openalex: number;
    crossref: number | null;
    repec: number | null;
    fwci: number | null;
    percentile: number | null;
    citation_velocity: number; // citations per year since publication (min denom 1)
    counts_by_year: CitationYearCount[];
  };
  abstract: string | null; // Reconstructed from OpenAlex abstract_inverted_index or Crossref
  open_access: OpenAccessInfo;
  referenced_works_count_oa: number;
  referenced_works_oa: string[]; // OpenAlex IDs
  is_retracted_oa: boolean;
  is_pulled_oa: boolean;
  pull_notice_works_oa: string[];
  flagship_replication_ids: string[]; // e.g. ["REP-19"]
  sources_matched: string[]; // e.g. ["crossref", "repec", "openalex", "nber"]
}

export type ReplicationVerdict =
  | "Confirmed"
  | "Partially Confirmed / Attenuated"
  | "Regime Shifted / Evolved"
  | "Refuted / Reversed"
  | "Data Revised / Method Contested";

export type DataProvider =
  | "FRED"
  | "World Bank"
  | "IMF"
  | "BIS"
  | "OWID"
  | "Ken French"
  | "Shiller"
  | "JST Macrohistory";

export type ReplicationScope =
  | "Direct Macro/Financial Replication"
  | "Aggregate Macro Structural Replication";

export interface SparklinePoint {
  x: string;
  y: number;
}

export interface ReplicationSummary {
  id: string; // "REP-01" .. "REP-70"
  slug: string; // "rep-01-..."
  title: string; // Short analytical title (sentence case, British English)
  paper_title: string;
  paper_authors: string;
  paper_year: number;
  paper_doi: string; // Canonical DOI linking into studies-index.json
  paper_slug: string | null; // Populated by M2 cross-link (all 70 link non-null)
  theme: string; // 1 of 9 economic themes
  replication_scope: ReplicationScope;
  providers: DataProvider[];
  series_ids: string[]; // e.g. ["FRED:UNRATE", "FRED:CPIAUCSL", "BIS:WS_LONG_CPI"]
  original_window: string; // e.g. "1946–2009"
  modern_window: string; // e.g. "2010–2026"
  metric_name: string; // e.g. "Mean real GDP growth (>90% debt/GDP)"
  metric_unit: string; // e.g. "%", "slope β", "AUROC", "pp"
  original_estimate: number;
  modern_estimate: number;
  delta_abs: number;
  delta_pct: number | null;
  p_value_modern: number | null;
  verdict: ReplicationVerdict;
  verdict_rationale: string; // 1–2 concise sentences explaining why verdict rule triggered
  headline_takeaway: string; // DCO action headline (4–9 words, sentence case, no full stop)
  sparkline: SparklinePoint[]; // ~12–24 downsampled points for /replications cards
  data_as_of: string; // ISO date of live pull, e.g. "2026-12-30"
}

export interface ReplicationPeriodStats {
  window: string;
  n_obs: number;
  estimate: number;
  std_error: number | null;
  p_value: number | null;
  r_squared: number | null;
  extra?: Record<string, number | string | null>;
}

export interface StructuralBreakTest {
  test_name: string; // e.g. "Chow / Split-Sample Welch Test"
  statistic: number | null;
  p_value: number | null;
  break_year: number | null;
}

export type ReplicationChartArchetype =
  | "line"
  | "slopegraph"
  | "lollipop"
  | "scatter"
  | "small_multiples";

export type ReplicationSeriesRole =
  | "focal"
  | "baseline"
  | "context"
  | "threshold";

export interface ReplicationChartSeries {
  id: string;
  label: string;
  role: ReplicationSeriesRole;
  points: { x: string; y: number | null }[]; // null breaks path cleanly (Craft Law #7)
}

export interface ReplicationChartSpec {
  archetype: ReplicationChartArchetype;
  x_label: string;
  y_label: string;
  y_unit: string;
  zero_baseline: boolean;
  original_window_band: [string, string] | null; // Shaded warm-stone band for original study period
  regime_markers: { x: string; label: string }[];
  callouts: { x: string; y: number; title: string; subtitle: string }[];
  series: ReplicationChartSeries[];
}

export interface ReplicationDataSource {
  provider: DataProvider;
  series_id: string;
  label: string;
  url: string; // Live direct clickable/fetchable URL
  fetched_at: string; // ISO timestamp
  start_date: string;
  end_date: string;
  observation_count: number;
  transformation: string;
}

export interface ReplicationDetail extends ReplicationSummary {
  original_claim: string;
  methodology_summary: string;
  scope_caveat: string | null; // Explicit micro-vs-macro transparency note if applicable
  statistics: {
    original: ReplicationPeriodStats;
    modern: ReplicationPeriodStats;
    structural_break_test: StructuralBreakTest;
  };
  chart_spec: ReplicationChartSpec;
  evolution_narrative: string; // 2–3 paragraphs British English editorial prose
  data_sources: ReplicationDataSource[];
}

export type EvolutionRegimeId =
  | "pre-1980"
  | "great-moderation"
  | "gfc-zlb"
  | "post-covid";

export interface EvolutionRegime {
  id: EvolutionRegimeId;
  label: string;
  years: string;
  start_year: number;
  end_year: number;
  editorial_thesis: string;
  key_stats: { label: string; value: string; unit: string }[];
  featured_replication_slugs: string[];
  featured_paper_slugs: string[];
}

export interface EvolutionParallelBand {
  id: string;
  title: string;
  unit: string;
  provider_attribution: string;
  linked_replication_slug: string;
  points: { year: number; value: number | null }[];
  callouts: { year: number; value: number; label: string }[];
}

export interface EvolutionSmallMultipleGroup {
  id: string;
  title: string;
  subtitle: string;
  y_unit: string;
  shared_domain: [number, number];
  panels: {
    label: string;
    verdict: ReplicationVerdict;
    linked_replication_slug: string;
    points: { year: number; value: number | null }[];
  }[];
}

export interface EvolutionThemeScorecardRow {
  theme: string;
  total: number;
  confirmed: number;
  partial: number;
  regime_shifted: number;
  refuted: number;
  data_revised: number;
}

export interface EvolutionData {
  generated_at: string;
  regimes: EvolutionRegime[];
  parallel_bands: EvolutionParallelBand[];
  small_multiples: EvolutionSmallMultipleGroup[];
  theme_scorecard: EvolutionThemeScorecardRow[];
}

export type AuditStatus =
  | "Retracted / Major Data Error"
  | "Changes Needed / Contested"
  | "Regime Shifted / Method Flags"
  | "Verified / Low Risk";

export type FlagSeverity = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW" | "INFO";

export type AuditPillar =
  | "Retraction & Correction"
  | "Reference Integrity"
  | "Published Critiques & Replications"
  | "Statistical & Econometric Risk"
  | "Causal Inference & Logical Fallacy Risk"
  | "Live Replication Outcome";

export type EpistemicTier =
  | "Official Retraction / Publisher Notice"
  | "Published Peer-Reviewed Critique / Coding Error"
  | "Automated Bibliographic / Reference Check"
  | "Evidence-Grounded Methodological Risk"
  | "Live Empirical Replication Divergence";

export interface StudyIndexItem {
  rank: number; // 1..1000
  shard: number; // 0..9
  slug: string;
  doi: string;
  title: string;
  authors_short: string;
  year: number;
  decade: string;
  journal: string;
  field: string;
  citations_openalex: number;
  citation_velocity: number;
  study_type: string;
  core_claim_short: string; // 1 concise sentence (<=180 chars)
  audit_status: AuditStatus;
  flag_count: number;
  highest_severity: FlagSeverity | null;
  flag_codes: string[];
  has_retraction: boolean;
  cites_retracted_count: number;
  critique_count: number;
  replication_slug: string | null;
  replication_verdict: ReplicationVerdict | null;
}

export interface AuditFlag {
  code: string; // One of 6-pillar canonical flag codes
  pillar: AuditPillar;
  severity: FlagSeverity;
  epistemic_tier: EpistemicTier;
  title: string;
  summary: string;
  recommended_change: string; // Actionable "changes needed" note
  evidence: Record<string, unknown>; // Mandatory non-empty verifiable provenance payload
  source_urls: string[];
}

export interface RetractedReferenceRecord {
  doi: string;
  title: string;
  rw_record_id: string;
  retraction_date: string;
  reason: string;
}

export type PublishedCritiqueCategory =
  | "data_coding_error"
  | "replication_critique"
  | "comment_reply"
  | "erratum";

export interface PublishedCritiqueRecord {
  doi: string | null;
  title: string;
  year: number | null;
  journal: string | null;
  citations: number | null;
  category: PublishedCritiqueCategory;
  source: string;
}

export interface StudyDossier extends StudyIndexItem {
  paper_id: string;
  nber_wp_id: string | null;
  repec_handle: string | null;
  issn: string | null;
  repec_journal_if: number | null;
  primary_topic: string;
  authors: StudyAuthor[];
  citations: {
    openalex: number;
    crossref: number | null;
    repec: number | null;
    fwci: number | null;
    percentile: number | null;
    counts_by_year: CitationYearCount[];
  };
  open_access: OpenAccessInfo;
  abstract: string | null;
  breakdown: {
    study_type: string;
    identification_strategy: string;
    data_era: string;
    core_claim: string;
    key_variables: string[];
  };
  reference_audit: {
    crossref_reference_count: number;
    openalex_reference_count: number;
    refs_with_doi: number;
    resolved_ratio: number | null;
    malformed_dois: string[];
    retracted_references: RetractedReferenceRecord[];
    age_adjusted_exempt: boolean; // true if year < 1995 or refs < 10
  };
  published_critiques: PublishedCritiqueRecord[];
  flags: AuditFlag[];
  bibtex: string;
  audited_at: string;
}

export type StudyShardMap = Record<string, StudyDossier>;

export interface DataFreshness {
  corpus_as_of: string;
  audit_as_of: string;
  replications_as_of: string;
  retraction_watch_as_of?: string;
  retraction_watch_rows?: number;
  latest_observation_date?: string;
  providers?: Partial<Record<DataProvider, string>>;
}

export interface SummaryData {
  generated_at: string;
  corpus_count: number;
  flagged_changes_needed_count: number;
  critical_count: number;
  replications_count: number;
  verdict_counts: Record<ReplicationVerdict, number>;
  audit_status_counts: Record<AuditStatus, number>;
  decade_counts: Record<string, number>;
  field_counts: Record<string, number>;
  provider_counts: Record<DataProvider, number>;
  spotlight_audit_slugs: string[];
  spotlight_replication_slugs: string[];
  data_freshness: DataFreshness;
}

export interface FieldFlagRate {
  field: string;
  total: number;
  flagged: number;
  critical: number;
  changes_needed: number;
  regime_shifted: number;
  verified: number;
  flag_rate: number; // 0..1 proportion
}

export interface DecadeFlagRate {
  decade: string;
  total: number;
  flagged: number;
  critical: number;
  changes_needed: number;
  regime_shifted: number;
  verified: number;
  flag_rate: number; // 0..1 proportion
}

export interface BlastRadiusFlow {
  source: string; // Source flag / retraction category
  intermediary: string; // Citing landmark paper or audit pillar
  target: string; // Affected discipline / field
  value: number; // Edge weight (count or citation impact)
  severity?: FlagSeverity;
  sample_slugs?: string[];
}

export interface AuditSummaryData {
  generated_at: string;
  total_audited?: number;
  total_flagged?: number;
  total_flags_emitted?: number;
  flag_code_counts: Record<string, number>;
  pillar_counts: Record<AuditPillar, number>;
  severity_counts: Record<FlagSeverity, number>;
  field_flag_rates: FieldFlagRate[];
  decade_flag_rates: DecadeFlagRate[];
  blast_radius_flows: BlastRadiusFlow[];
  top_flagged_slugs: string[];
}

export interface DownloadFileEntry {
  filename: string; // e.g. "corpus-1000.csv"
  path: string; // e.g. "/data/downloads/corpus-1000.csv"
  label: string;
  description: string;
  format: "json" | "csv";
  size_bytes: number;
  record_count: number;
  sha256: string;
  generated_at: string;
}

export interface DownloadManifest {
  generated_at: string;
  version: string;
  files: DownloadFileEntry[];
}

export interface GeneratedArtifactEntry {
  path: string; // Relative path under data/generated/
  size_bytes: number;
  sha256: string;
  record_count?: number;
}

export interface GeneratedManifest {
  generated_at: string;
  pipeline_version: string;
  counts: {
    corpus_papers: number;
    study_shards: number;
    flagged_papers: number;
    audit_flags_total: number;
    replications: number;
    evolution_regimes: number;
  };
  source_urls: Record<string, string>;
  artifacts: GeneratedArtifactEntry[];
}
