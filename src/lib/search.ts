import type {
  AuditStatus,
  FlagSeverity,
  ReplicationSummary,
  ReplicationVerdict,
  StudyIndexItem,
} from "./types";

export interface CanonicalRoute {
  readonly href:
    | "/"
    | "/studies"
    | "/audit"
    | "/replications"
    | "/evolution"
    | "/methodology";
  readonly label: string;
  readonly description: string;
  readonly keywords: readonly string[];
}

export const CANONICAL_ROUTES: readonly CanonicalRoute[] = [
  {
    href: "/",
    label: "Overview",
    description:
      "Executive editorial synthesis, scorecard and flagship plates",
    keywords: ["home", "overview", "summary", "scorecard", "front page"],
  },
  {
    href: "/studies",
    label: "1,000 Studies",
    description:
      "Searchable ledger of the 1,000 most-cited economics and finance papers",
    keywords: ["studies", "papers", "corpus", "ledger", "1000", "citations"],
  },
  {
    href: "/audit",
    label: "Changes Needed",
    description:
      "Forensic integrity hub: retractions, coding errors, reference anomalies and methodological flags",
    keywords: [
      "audit",
      "changes needed",
      "retracted",
      "flags",
      "errors",
      "fallacies",
      "references",
    ],
  },
  {
    href: "/replications",
    label: "Replications",
    description:
      "70 flagship empirical studies recreated against live FRED, World Bank, IMF, BIS and OWID series",
    keywords: [
      "replications",
      "flagship",
      "fred",
      "world bank",
      "imf",
      "bis",
      "owid",
      "verified",
      "reversed",
    ],
  },
  {
    href: "/evolution",
    label: "Economy Evolved",
    description:
      "Four-regime macroeconomic monograph from Pre-1980 through Post-COVID 2020s",
    keywords: [
      "evolution",
      "regimes",
      "great moderation",
      "macro",
      "monograph",
      "phillips",
      "inflation",
    ],
  },
  {
    href: "/methodology",
    label: "Methodology & Data",
    description:
      "Audit rubric, verdict thresholds, API provenance and bulk CSV/JSON downloads",
    keywords: [
      "methodology",
      "rubric",
      "data",
      "downloads",
      "csv",
      "json",
      "provenance",
      "openalex",
    ],
  },
] as const;

export const STUDY_SORT_KEYS = [
  "rank",
  "citations",
  "year_desc",
  "year_asc",
  "velocity",
  "severity",
  "flags",
] as const;

export type StudySortKey = (typeof STUDY_SORT_KEYS)[number];

export const AUDIT_STATUSES: readonly AuditStatus[] = [
  "Retracted / Major Data Error",
  "Changes Needed / Contested",
  "Regime Shifted / Method Flags",
  "Verified / Low Risk",
] as const;

export const REPLICATION_VERDICTS: readonly ReplicationVerdict[] = [
  "Confirmed",
  "Partially Confirmed / Attenuated",
  "Regime Shifted / Evolved",
  "Refuted / Reversed",
  "Data Revised / Method Contested",
] as const;

export const SEVERITY_RANK: Readonly<Record<FlagSeverity, number>> = {
  CRITICAL: 5,
  HIGH: 4,
  MEDIUM: 3,
  LOW: 2,
  INFO: 1,
};

export type ReplicationFilter =
  | "all"
  | "replicated"
  | "unreplicated"
  | ReplicationVerdict;

export interface StudyQueryState {
  q: string;
  field: string | null;
  decade: string | null;
  journal: string | null;
  audit: AuditStatus | null;
  rep: ReplicationFilter;
  flagCode: string | null;
  sort: StudySortKey;
  page: number;
}

export const DEFAULT_PAGE_SIZE = 50 as const;

export const DEFAULT_STUDY_QUERY: Readonly<StudyQueryState> = Object.freeze({
  q: "",
  field: null,
  decade: null,
  journal: null,
  audit: null,
  rep: "all",
  flagCode: null,
  sort: "rank",
  page: 1,
});

const MAX_QUERY_LENGTH = 200;
const MAX_PAGE_NUMBER = 10_000;
const FLAG_CODE_REGEX = /^[A-Z0-9_]{1,64}$/;
const POSITIVE_INT_REGEX = /^\d+$/;

const AUDIT_STATUS_LOOKUP = new Map<string, AuditStatus>(
  AUDIT_STATUSES.map((status) => [status.toLowerCase(), status]),
);

const REPLICATION_FILTER_LOOKUP = new Map<string, ReplicationFilter>([
  ["all", "all"],
  ["replicated", "replicated"],
  ["unreplicated", "unreplicated"],
  ...REPLICATION_VERDICTS.map(
    (verdict): [string, ReplicationFilter] => [verdict.toLowerCase(), verdict],
  ),
]);

const SORT_KEY_LOOKUP = new Map<string, StudySortKey>(
  STUDY_SORT_KEYS.map((key) => [key.toLowerCase(), key]),
);

const AUDIT_STATUS_ORDER = new Map<AuditStatus, number>(
  AUDIT_STATUSES.map((status, idx) => [status, idx]),
);

const VERDICT_ORDER = new Map<ReplicationVerdict, number>(
  REPLICATION_VERDICTS.map((verdict, idx) => [verdict, idx]),
);

export function normalizeSearchText(input: string): string {
  return input
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[\u2018\u2019\u02bc\u2032]/g, "'")
    .replace(/[\u201c\u201d\u2033]/g, '"')
    .replace(/\u0153/g, "oe")
    .replace(/\u00e6/g, "ae")
    .replace(/\u00df/g, "ss")
    .replace(/\u0142/g, "l")
    .replace(/\u00f8/g, "o")
    .trim();
}

function tokenizeQuery(input: string): string[] {
  const normalized = normalizeSearchText(input);
  return normalized.length > 0
    ? Array.from(new Set(normalized.split(/\s+/).filter(Boolean)))
    : [];
}

/**
 * Bounds raw interactive search input to `maxLength` UTF-16 code units without
 * splitting UTF-16 surrogate pairs or stripping intentional trailing whitespace.
 */
export function boundSearchInput(
  raw: string,
  maxLength = MAX_QUERY_LENGTH,
): string {
  if (typeof raw !== "string") {
    return "";
  }
  const safeMax =
    typeof maxLength === "number" && Number.isFinite(maxLength) && maxLength > 0
      ? Math.trunc(maxLength)
      : 0;
  if (safeMax === 0) {
    return "";
  }
  let sliced = raw.toWellFormed().slice(0, safeMax);
  if (sliced.length > 0) {
    const last = sliced.charCodeAt(sliced.length - 1);
    if (last >= 0xd800 && last <= 0xdbff) {
      sliced = sliced.slice(0, -1);
    }
  }
  return sliced;
}

export type QueryParamSource =
  | URLSearchParams
  | { get(name: string): string | null }
  | string
  | Record<string, string | string[] | undefined | null>
  | null
  | undefined;

function readParam(source: QueryParamSource, key: string): string | null {
  if (source === null || source === undefined) {
    return null;
  }
  if (typeof source === "string") {
    const trimmed = source.trim();
    const cleaned = trimmed.startsWith("?") ? trimmed.slice(1) : trimmed;
    return new URLSearchParams(cleaned).get(key);
  }
  if (typeof (source as { get?: unknown }).get === "function") {
    return (source as { get(name: string): string | null }).get(key);
  }
  const raw = Object.hasOwn(source, key)
    ? (source as Record<string, string | string[] | undefined | null>)[key]
    : undefined;
  if (Array.isArray(raw)) {
    return raw.length > 0 && typeof raw[0] === "string" ? raw[0] : null;
  }
  return typeof raw === "string" ? raw : null;
}

function sanitizeNullableString(value: string | null | undefined): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.toWellFormed().trim();
  return trimmed.length > 0 ? trimmed : null;
}

function sanitizeAuditStatus(value: string | null | undefined): AuditStatus | null {
  const cleaned = sanitizeNullableString(value);
  if (!cleaned) return null;
  return AUDIT_STATUS_LOOKUP.get(cleaned.toLowerCase()) ?? null;
}

function sanitizeReplicationFilter(
  value: string | null | undefined,
): ReplicationFilter {
  const cleaned = sanitizeNullableString(value);
  if (!cleaned) return "all";
  return REPLICATION_FILTER_LOOKUP.get(cleaned.toLowerCase()) ?? "all";
}

function sanitizeFlagCode(value: string | null | undefined): string | null {
  const cleaned = sanitizeNullableString(value);
  if (!cleaned) return null;
  const upper = cleaned.toUpperCase();
  return FLAG_CODE_REGEX.test(upper) ? upper : null;
}

function sanitizeSortKey(value: string | null | undefined): StudySortKey {
  const cleaned = sanitizeNullableString(value);
  if (!cleaned) return "rank";
  return SORT_KEY_LOOKUP.get(cleaned.toLowerCase()) ?? "rank";
}

function sanitizePage(value: string | number | null | undefined): number {
  if (typeof value === "number") {
    if (!Number.isFinite(value) || !Number.isInteger(value) || value < 1) {
      return 1;
    }
    return Math.min(value, MAX_PAGE_NUMBER);
  }
  if (typeof value !== "string") {
    return 1;
  }
  const trimmed = value.trim();
  if (!POSITIVE_INT_REGEX.test(trimmed)) {
    return 1;
  }
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isFinite(parsed) || parsed < 1) {
    return 1;
  }
  return Math.min(parsed, MAX_PAGE_NUMBER);
}

function sanitizeQueryText(raw: string | null | undefined): string {
  if (typeof raw !== "string") {
    return "";
  }
  let sliced = raw.toWellFormed().trim().slice(0, MAX_QUERY_LENGTH);
  if (sliced.length > 0) {
    const last = sliced.charCodeAt(sliced.length - 1);
    if (last >= 0xd800 && last <= 0xdbff) {
      sliced = sliced.slice(0, -1);
    }
  }
  return sliced.trim();
}

function normalizeQueryState(state: Partial<StudyQueryState>): StudyQueryState {
  return {
    q: sanitizeQueryText(state.q),
    field: sanitizeNullableString(state.field),
    decade: sanitizeNullableString(state.decade),
    journal: sanitizeNullableString(state.journal),
    audit: sanitizeAuditStatus(state.audit),
    rep: sanitizeReplicationFilter(state.rep),
    flagCode: sanitizeFlagCode(state.flagCode),
    sort: sanitizeSortKey(state.sort),
    page: sanitizePage(state.page),
  };
}

export function parseStudyQueryParams(input: QueryParamSource): StudyQueryState {
  const source: QueryParamSource =
    typeof input === "string"
      ? new URLSearchParams(
          input.trim().startsWith("?") ? input.trim().slice(1) : input.trim(),
        )
      : input;

  return {
    q: sanitizeQueryText(readParam(source, "q")),
    field: sanitizeNullableString(readParam(source, "field")),
    decade: sanitizeNullableString(readParam(source, "decade")),
    journal: sanitizeNullableString(readParam(source, "journal")),
    audit: sanitizeAuditStatus(readParam(source, "audit")),
    rep: sanitizeReplicationFilter(readParam(source, "rep")),
    flagCode: sanitizeFlagCode(readParam(source, "flag")),
    sort: sanitizeSortKey(readParam(source, "sort")),
    page: sanitizePage(readParam(source, "page")),
  };
}

export function serializeStudyQueryParams(
  state: Partial<StudyQueryState>,
): string {
  const normalized = normalizeQueryState(state);
  const params = new URLSearchParams();

  if (normalized.q !== DEFAULT_STUDY_QUERY.q) {
    params.set("q", normalized.q);
  }
  if (normalized.field !== null) {
    params.set("field", normalized.field);
  }
  if (normalized.decade !== null) {
    params.set("decade", normalized.decade);
  }
  if (normalized.journal !== null) {
    params.set("journal", normalized.journal);
  }
  if (normalized.audit !== null) {
    params.set("audit", normalized.audit);
  }
  if (normalized.rep !== DEFAULT_STUDY_QUERY.rep) {
    params.set("rep", normalized.rep);
  }
  if (normalized.flagCode !== null) {
    params.set("flag", normalized.flagCode);
  }
  if (normalized.sort !== DEFAULT_STUDY_QUERY.sort) {
    params.set("sort", normalized.sort);
  }
  if (normalized.page > 1) {
    params.set("page", String(normalized.page));
  }

  return params.toString();
}

export interface IndexedStudyEntry {
  readonly study: StudyIndexItem;
  readonly searchBlob: string;
  readonly titleNorm: string;
  readonly authorsNorm: string;
  readonly doiNorm: string;
  readonly slugNorm: string;
  readonly severityRank: number;
  readonly flagCodeSet: ReadonlySet<string>;
}

export interface StudySearchIndex {
  readonly entries: readonly IndexedStudyEntry[];
  readonly bySlug: ReadonlyMap<string, StudyIndexItem>;
  readonly byDoi: ReadonlyMap<string, StudyIndexItem>;
  readonly fields: readonly string[];
  readonly decades: readonly string[];
  readonly journals: readonly string[];
  readonly auditStatuses: readonly AuditStatus[];
  readonly replicationVerdicts: readonly ReplicationVerdict[];
  readonly flagCodes: readonly string[];
}

function parseDecadeYear(decade: string): number {
  const match = /\d{4}/.exec(decade);
  return match ? Number.parseInt(match[0], 10) : Number.MAX_SAFE_INTEGER;
}

export function buildStudySearchIndex(
  studies: readonly StudyIndexItem[],
): StudySearchIndex {
  const entries: IndexedStudyEntry[] = [];
  const bySlug = new Map<string, StudyIndexItem>();
  const byDoi = new Map<string, StudyIndexItem>();
  const fieldSet = new Set<string>();
  const decadeSet = new Set<string>();
  const journalSet = new Set<string>();
  const auditSet = new Set<AuditStatus>();
  const verdictSet = new Set<ReplicationVerdict>();
  const flagCodeSetAll = new Set<string>();

  for (const study of studies) {
    const titleNorm = normalizeSearchText(study.title);
    const authorsNorm = normalizeSearchText(study.authors_short);
    const doiNorm = study.doi.trim().toLowerCase();
    const slugNorm = study.slug.trim().toLowerCase();

    const searchBlob = normalizeSearchText(
      [
        study.title,
        study.authors_short,
        study.doi,
        study.slug,
        study.journal,
        study.field,
        study.decade,
        study.study_type,
        study.core_claim_short,
        study.audit_status,
        study.flag_codes.join(" "),
        typeof study.replication_slug === "string"
          ? study.replication_slug
          : "",
        typeof study.replication_verdict === "string"
          ? study.replication_verdict
          : "",
        String(study.year),
      ].join(" "),
    );

    const severityRank =
      typeof study.highest_severity === "string" &&
      Object.hasOwn(SEVERITY_RANK, study.highest_severity)
        ? SEVERITY_RANK[study.highest_severity]
        : 0;

    const entryFlagSet = new Set<string>();
    for (const code of study.flag_codes) {
      const upper = code.trim().toUpperCase();
      if (upper.length > 0) {
        entryFlagSet.add(upper);
        flagCodeSetAll.add(upper);
      }
    }

    entries.push({
      study,
      searchBlob,
      titleNorm,
      authorsNorm,
      doiNorm,
      slugNorm,
      severityRank,
      flagCodeSet: entryFlagSet,
    });

    bySlug.set(study.slug, study);
    if (doiNorm.length > 0) {
      byDoi.set(doiNorm, study);
    }
    if (study.field) fieldSet.add(study.field);
    if (study.decade) decadeSet.add(study.decade);
    if (study.journal) journalSet.add(study.journal);
    auditSet.add(study.audit_status);
    if (
      typeof study.replication_verdict === "string" &&
      study.replication_verdict.length > 0
    ) {
      verdictSet.add(study.replication_verdict);
    }
  }

  const fields = Array.from(fieldSet).toSorted((a, b) =>
    a.localeCompare(b, "en-GB"),
  );
  const decades = Array.from(decadeSet).toSorted(
    (a, b) => parseDecadeYear(a) - parseDecadeYear(b) || a.localeCompare(b, "en-GB"),
  );
  const journals = Array.from(journalSet).toSorted((a, b) =>
    a.localeCompare(b, "en-GB"),
  );
  const auditStatuses = Array.from(auditSet).toSorted(
    (a, b) =>
      (AUDIT_STATUS_ORDER.get(a) ?? Number.MAX_SAFE_INTEGER) -
      (AUDIT_STATUS_ORDER.get(b) ?? Number.MAX_SAFE_INTEGER),
  );
  const replicationVerdicts = Array.from(verdictSet).toSorted(
    (a, b) =>
      (VERDICT_ORDER.get(a) ?? Number.MAX_SAFE_INTEGER) -
      (VERDICT_ORDER.get(b) ?? Number.MAX_SAFE_INTEGER),
  );
  const flagCodes = Array.from(flagCodeSetAll).toSorted((a, b) =>
    a.localeCompare(b, "en-GB"),
  );

  return {
    entries,
    bySlug,
    byDoi,
    fields,
    decades,
    journals,
    auditStatuses,
    replicationVerdicts,
    flagCodes,
  };
}

export interface StudyFacetCounts {
  field: Record<string, number>;
  decade: Record<string, number>;
  journal: Record<string, number>;
  audit_status: Record<string, number>;
  replication_verdict: Record<string, number>;
  has_replication: {
    replicated: number;
    unreplicated: number;
  };
}

export interface FilterAndSortOptions {
  /** Default: 50 (clamped to integer >= 1) */
  pageSize?: number;
}

export interface FilterAndSortResult {
  items: StudyIndexItem[];
  total: number;
  page: number;
  pageSize: number;
  totalPages: number;
  facets: StudyFacetCounts;
  appliedQuery: StudyQueryState;
}

function isStudySearchIndex(
  input: readonly StudyIndexItem[] | StudySearchIndex,
): input is StudySearchIndex {
  return (
    !Array.isArray(input) &&
    typeof input === "object" &&
    input !== null &&
    "entries" in input &&
    "bySlug" in input
  );
}

function hasReplicationSlug(study: StudyIndexItem): boolean {
  return (
    typeof study.replication_slug === "string" &&
    study.replication_slug.length > 0
  );
}

function matchesReplicationFilter(
  study: StudyIndexItem,
  rep: ReplicationFilter,
): boolean {
  if (rep === "all") return true;
  if (rep === "replicated") return hasReplicationSlug(study);
  if (rep === "unreplicated") return !hasReplicationSlug(study);
  return (
    typeof study.replication_verdict === "string" &&
    study.replication_verdict === rep
  );
}

function compareEntries(
  sort: StudySortKey,
): (a: IndexedStudyEntry, b: IndexedStudyEntry) => number {
  const tieBreak = (a: IndexedStudyEntry, b: IndexedStudyEntry): number =>
    a.study.rank - b.study.rank || a.study.slug.localeCompare(b.study.slug);

  switch (sort) {
    case "citations":
      return (a, b) =>
        b.study.citations_openalex - a.study.citations_openalex ||
        tieBreak(a, b);
    case "year_desc":
      return (a, b) => b.study.year - a.study.year || tieBreak(a, b);
    case "year_asc":
      return (a, b) => a.study.year - b.study.year || tieBreak(a, b);
    case "velocity":
      return (a, b) =>
        b.study.citation_velocity - a.study.citation_velocity || tieBreak(a, b);
    case "severity":
      return (a, b) =>
        b.severityRank - a.severityRank ||
        b.study.flag_count - a.study.flag_count ||
        b.study.citations_openalex - a.study.citations_openalex ||
        tieBreak(a, b);
    case "flags":
      return (a, b) =>
        b.study.flag_count - a.study.flag_count ||
        b.severityRank - a.severityRank ||
        tieBreak(a, b);
    case "rank":
    default:
      return tieBreak;
  }
}

export function filterAndSortStudies(
  studiesOrIndex: readonly StudyIndexItem[] | StudySearchIndex,
  query: Partial<StudyQueryState> = DEFAULT_STUDY_QUERY,
  options?: FilterAndSortOptions,
): FilterAndSortResult {
  const index = isStudySearchIndex(studiesOrIndex)
    ? studiesOrIndex
    : buildStudySearchIndex(studiesOrIndex);

  const normalized = normalizeQueryState(query);
  const tokens = tokenizeQuery(normalized.q);

  const facets: StudyFacetCounts = {
    field: {},
    decade: {},
    journal: {},
    audit_status: {},
    replication_verdict: {},
    has_replication: {
      replicated: 0,
      unreplicated: 0,
    },
  };

  const matched: IndexedStudyEntry[] = [];

  for (const entry of index.entries) {
    if (
      tokens.length > 0 &&
      !tokens.every((token) => entry.searchBlob.includes(token))
    ) {
      continue;
    }

    if (
      normalized.flagCode !== null &&
      !entry.flagCodeSet.has(normalized.flagCode)
    ) {
      continue;
    }

    const s = entry.study;
    const mField = normalized.field === null || s.field === normalized.field;
    const mDecade =
      normalized.decade === null || s.decade === normalized.decade;
    const mJournal =
      normalized.journal === null || s.journal === normalized.journal;
    const mAudit =
      normalized.audit === null || s.audit_status === normalized.audit;
    const mRep = matchesReplicationFilter(s, normalized.rep);

    if (mDecade && mJournal && mAudit && mRep) {
      incrementFacet(facets.field, s.field);
    }
    if (mField && mJournal && mAudit && mRep) {
      incrementFacet(facets.decade, s.decade);
    }
    if (mField && mDecade && mAudit && mRep) {
      incrementFacet(facets.journal, s.journal);
    }
    if (mField && mDecade && mJournal && mRep) {
      incrementFacet(facets.audit_status, s.audit_status);
    }
    if (mField && mDecade && mJournal && mAudit) {
      if (hasReplicationSlug(s)) {
        facets.has_replication.replicated += 1;
      } else {
        facets.has_replication.unreplicated += 1;
      }
      if (
        typeof s.replication_verdict === "string" &&
        s.replication_verdict.length > 0
      ) {
        incrementFacet(facets.replication_verdict, s.replication_verdict);
      }
    }

    if (mField && mDecade && mJournal && mAudit && mRep) {
      matched.push(entry);
    }
  }

  const sorted = matched.toSorted(compareEntries(normalized.sort));

  const rawPageSize = options?.pageSize;
  const pageSize =
    rawPageSize !== undefined && Number.isFinite(rawPageSize)
      ? Math.max(1, Math.trunc(rawPageSize))
      : DEFAULT_PAGE_SIZE;

  const total = sorted.length;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const page = Math.min(Math.max(1, normalized.page), totalPages);
  const startIdx = (page - 1) * pageSize;
  const items = sorted
    .slice(startIdx, startIdx + pageSize)
    .map((entry) => entry.study);

  return {
    items,
    total,
    page,
    pageSize,
    totalPages,
    facets,
    appliedQuery: {
      ...normalized,
      page,
    },
  };
}

export type QuickJumpKind = "route" | "study" | "replication" | "series";

export interface QuickJumpItem {
  id: string;
  kind: QuickJumpKind;
  title: string;
  subtitle: string;
  href: string;
  badge?: string;
  score: number;
}

export interface QuickJumpSources {
  studies?: readonly StudyIndexItem[] | StudySearchIndex;
  replications?: readonly ReplicationSummary[];
  routes?: readonly CanonicalRoute[];
}

export interface QuickJumpOptions {
  /** Total cap across all kinds. Default: 20 */
  limit?: number;
  /** Per-kind caps preventing studies from crowding out routes/replications/series. */
  perKindLimit?: Partial<Record<QuickJumpKind, number>>;
}

const DEFAULT_QUICK_JUMP_LIMIT = 20;
const DEFAULT_PER_KIND_LIMIT: Readonly<Record<QuickJumpKind, number>> = {
  route: 6,
  study: 6,
  replication: 5,
  series: 5,
};

const KIND_PRIORITY: Readonly<Record<QuickJumpKind, number>> = {
  route: 0,
  series: 1,
  replication: 2,
  study: 3,
};

function sanitizeCap(value: number | undefined, fallback: number): number {
  if (value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.max(0, Math.trunc(value));
}

function incrementFacet(record: Record<string, number>, key: string): void {
  const next = Object.hasOwn(record, key) ? record[key] + 1 : 1;
  if (Object.hasOwn(record, key)) {
    record[key] = next;
  } else {
    Object.defineProperty(record, key, {
      value: next,
      enumerable: true,
      writable: true,
      configurable: true,
    });
  }
}

function dedupeQuickJumpItems(
  items: readonly QuickJumpItem[],
): QuickJumpItem[] {
  const deduped: QuickJumpItem[] = [];
  const seenIds = new Set<string>();
  for (const item of items) {
    if (!seenIds.has(item.id)) {
      seenIds.add(item.id);
      deduped.push(item);
    }
  }
  return deduped;
}

function sortQuickJumpItems(items: QuickJumpItem[]): QuickJumpItem[] {
  return items.toSorted(
    (a, b) =>
      b.score - a.score ||
      KIND_PRIORITY[a.kind] - KIND_PRIORITY[b.kind] ||
      a.id.localeCompare(b.id),
  );
}

interface SeriesAggregate {
  seriesId: string;
  code: string;
  providerPrefix: string;
  replications: ReplicationSummary[];
  themes: Set<string>;
}

export function searchQuickJump(
  query: string,
  sources: QuickJumpSources,
  options?: QuickJumpOptions,
): QuickJumpItem[] {
  const limit = sanitizeCap(options?.limit, DEFAULT_QUICK_JUMP_LIMIT);
  if (limit === 0) {
    return [];
  }

  const perKind: Record<QuickJumpKind, number> = {
    route: sanitizeCap(options?.perKindLimit?.route, DEFAULT_PER_KIND_LIMIT.route),
    study: sanitizeCap(options?.perKindLimit?.study, DEFAULT_PER_KIND_LIMIT.study),
    replication: sanitizeCap(
      options?.perKindLimit?.replication,
      DEFAULT_PER_KIND_LIMIT.replication,
    ),
    series: sanitizeCap(
      options?.perKindLimit?.series,
      DEFAULT_PER_KIND_LIMIT.series,
    ),
  };

  const routes = sources.routes ?? CANONICAL_ROUTES;
  const replications = sources.replications ?? [];
  const studyIndex =
    sources.studies === undefined
      ? null
      : isStudySearchIndex(sources.studies)
        ? sources.studies
        : buildStudySearchIndex(sources.studies);

  const boundedQuery = sanitizeQueryText(
    typeof query === "string" ? query : "",
  );
  const normalizedQuery = normalizeSearchText(boundedQuery);
  const tokens =
    normalizedQuery.length > 0
      ? Array.from(new Set(normalizedQuery.split(/\s+/).filter(Boolean)))
      : [];

  if (tokens.length === 0) {
    const emptyRoutes: QuickJumpItem[] = [];
    const seenRouteIds = new Set<string>();
    for (const route of routes) {
      if (emptyRoutes.length >= perKind.route) {
        break;
      }
      const id = `route:${route.href}`;
      if (seenRouteIds.has(id)) {
        continue;
      }
      seenRouteIds.add(id);
      emptyRoutes.push({
        id,
        kind: "route",
        title: route.label,
        subtitle: route.description,
        href: route.href,
        score: 100 - emptyRoutes.length,
      });
    }

    const emptyStudies: QuickJumpItem[] = [];
    if (studyIndex && perKind.study > 0) {
      const spotlightCap = Math.min(3, perKind.study);
      const sortedEntries = studyIndex.entries.toSorted(
        (a, b) =>
          a.study.rank - b.study.rank ||
          a.study.slug.localeCompare(b.study.slug),
      );
      const seenStudyIds = new Set<string>();
      for (const entry of sortedEntries) {
        if (emptyStudies.length >= spotlightCap) {
          break;
        }
        const s = entry.study;
        const id = `study:${s.slug}`;
        if (seenStudyIds.has(id)) {
          continue;
        }
        seenStudyIds.add(id);
        emptyStudies.push({
          id,
          kind: "study",
          title: s.title,
          subtitle: `${s.authors_short} (${s.year}) · ${s.journal}`,
          href: `/studies/${s.slug}`,
          badge: s.audit_status,
          score: 60 - emptyStudies.length,
        });
      }
    }

    const emptyReplications: QuickJumpItem[] = [];
    if (replications.length > 0 && perKind.replication > 0) {
      const repCap = Math.min(3, perKind.replication);
      const seenRepIds = new Set<string>();
      for (const r of replications) {
        if (emptyReplications.length >= repCap) {
          break;
        }
        const id = `replication:${r.slug}`;
        if (seenRepIds.has(id)) {
          continue;
        }
        seenRepIds.add(id);
        emptyReplications.push({
          id,
          kind: "replication",
          title: r.title,
          subtitle: `${r.id} · ${r.paper_authors} (${r.paper_year})`,
          href: `/replications/${r.slug}`,
          badge: r.verdict,
          score: 50 - emptyReplications.length,
        });
      }
    }

    return dedupeQuickJumpItems([
      ...emptyRoutes,
      ...emptyStudies,
      ...emptyReplications,
    ]).slice(0, limit);
  }

  // 1. Routes
  const routeMatches: QuickJumpItem[] = [];
  if (perKind.route > 0) {
    for (const route of routes) {
      const labelNorm = normalizeSearchText(route.label);
      const hrefNorm = normalizeSearchText(route.href);
      const blob = normalizeSearchText(
        [route.label, route.href, route.description, ...route.keywords].join(
          " ",
        ),
      );
      if (!tokens.every((token) => blob.includes(token))) {
        continue;
      }

      let score = 50;
      if (labelNorm === normalizedQuery || hrefNorm === normalizedQuery) {
        score = 120;
      } else if (labelNorm.startsWith(normalizedQuery)) {
        score = 90;
      } else if (labelNorm.includes(normalizedQuery)) {
        score = 70;
      }

      routeMatches.push({
        id: `route:${route.href}`,
        kind: "route",
        title: route.label,
        subtitle: route.description,
        href: route.href,
        score,
      });
    }
  }

  // 2. Studies
  const studyMatches: QuickJumpItem[] = [];
  if (studyIndex && perKind.study > 0) {
    for (const entry of studyIndex.entries) {
      if (!tokens.every((token) => entry.searchBlob.includes(token))) {
        continue;
      }
      const s = entry.study;
      let score = 50;
      if (
        entry.doiNorm === normalizedQuery ||
        entry.slugNorm === normalizedQuery
      ) {
        score = 150;
      } else if (entry.titleNorm.startsWith(normalizedQuery)) {
        score = 110;
      } else if (entry.titleNorm.includes(normalizedQuery)) {
        score = 90;
      } else if (entry.authorsNorm.includes(normalizedQuery)) {
        score = 75;
      }
      score += Math.max(0, 10 - s.rank / 100);

      studyMatches.push({
        id: `study:${s.slug}`,
        kind: "study",
        title: s.title,
        subtitle: `${s.authors_short} (${s.year}) · ${s.journal}`,
        href: `/studies/${s.slug}`,
        badge: s.audit_status,
        score,
      });
    }
  }

  // 3. Replications + 4. Series aggregation
  const replicationMatches: QuickJumpItem[] = [];
  const seriesMap = new Map<string, SeriesAggregate>();

  for (const r of replications) {
    if (perKind.replication > 0) {
      const idNorm = normalizeSearchText(r.id);
      const slugNorm = normalizeSearchText(r.slug);
      const doiNorm = r.paper_doi.trim().toLowerCase();
      const titleNorm = normalizeSearchText(r.title);
      const paperTitleNorm = normalizeSearchText(r.paper_title);
      const providersSeriesNorm = normalizeSearchText(
        [...r.providers, ...r.series_ids].join(" "),
      );
      const blob = normalizeSearchText(
        [
          r.id,
          r.slug,
          r.title,
          r.paper_title,
          r.paper_authors,
          r.paper_doi,
          r.theme,
          r.verdict,
          ...r.providers,
          ...r.series_ids,
        ].join(" "),
      );

      if (tokens.every((token) => blob.includes(token))) {
        let score = 50;
        if (
          idNorm === normalizedQuery ||
          slugNorm === normalizedQuery ||
          doiNorm === normalizedQuery
        ) {
          score = 150;
        } else if (
          titleNorm.startsWith(normalizedQuery) ||
          paperTitleNorm.startsWith(normalizedQuery)
        ) {
          score = 105;
        } else if (
          titleNorm.includes(normalizedQuery) ||
          paperTitleNorm.includes(normalizedQuery)
        ) {
          score = 85;
        } else if (providersSeriesNorm.includes(normalizedQuery)) {
          score = 75;
        }

        replicationMatches.push({
          id: `replication:${r.slug}`,
          kind: "replication",
          title: r.title,
          subtitle: `${r.id} · ${r.paper_authors} (${r.paper_year})`,
          href: `/replications/${r.slug}`,
          badge: r.verdict,
          score,
        });
      }
    }

    if (perKind.series > 0) {
      for (const rawSeriesId of r.series_ids) {
        const trimmed = rawSeriesId.trim();
        if (trimmed.length === 0) continue;
        const key = trimmed.toUpperCase();
        let agg = seriesMap.get(key);
        if (!agg) {
          const colonIdx = trimmed.indexOf(":");
          const providerPrefix =
            colonIdx > 0 ? trimmed.slice(0, colonIdx) : "";
          const code =
            colonIdx >= 0 ? trimmed.slice(colonIdx + 1) : trimmed;
          agg = {
            seriesId: trimmed,
            code,
            providerPrefix,
            replications: [],
            themes: new Set<string>(),
          };
          seriesMap.set(key, agg);
        }
        if (!agg.replications.some((existing) => existing.slug === r.slug)) {
          agg.replications.push(r);
        }
        agg.themes.add(r.theme);
      }
    }
  }

  const seriesMatches: QuickJumpItem[] = [];
  if (perKind.series > 0) {
    for (const agg of seriesMap.values()) {
      const fullNorm = normalizeSearchText(agg.seriesId);
      const codeNorm = normalizeSearchText(agg.code);
      const blob = normalizeSearchText(
        [
          agg.seriesId,
          agg.code,
          agg.providerPrefix,
          ...agg.themes,
          ...agg.replications.flatMap((r) => [r.id, r.title, ...r.providers]),
        ].join(" "),
      );

      if (!tokens.every((token) => blob.includes(token))) {
        continue;
      }

      let score = 50;
      if (fullNorm === normalizedQuery || codeNorm === normalizedQuery) {
        score = 160;
      } else if (
        fullNorm.startsWith(normalizedQuery) ||
        codeNorm.startsWith(normalizedQuery)
      ) {
        score = 120;
      } else if (
        fullNorm.includes(normalizedQuery) ||
        codeNorm.includes(normalizedQuery)
      ) {
        score = 85;
      }

      const first = agg.replications[0];
      const count = agg.replications.length;
      const href =
        count === 1
          ? `/replications/${first.slug}`
          : `/replications?q=${encodeURIComponent(agg.seriesId)}`;
      const subtitle =
        count === 1
          ? `${first.id} · ${first.title}`
          : `Used in ${count} replications · e.g. ${first.id}`;

      seriesMatches.push({
        id: `series:${agg.seriesId.toUpperCase()}`,
        kind: "series",
        title: agg.seriesId,
        subtitle,
        href,
        badge: agg.providerPrefix || undefined,
        score,
      });
    }
  }

  const combined = [
    ...dedupeQuickJumpItems(sortQuickJumpItems(routeMatches)).slice(
      0,
      perKind.route,
    ),
    ...dedupeQuickJumpItems(sortQuickJumpItems(studyMatches)).slice(
      0,
      perKind.study,
    ),
    ...dedupeQuickJumpItems(sortQuickJumpItems(replicationMatches)).slice(
      0,
      perKind.replication,
    ),
    ...dedupeQuickJumpItems(sortQuickJumpItems(seriesMatches)).slice(
      0,
      perKind.series,
    ),
  ];

  return dedupeQuickJumpItems(sortQuickJumpItems(combined)).slice(0, limit);
}
