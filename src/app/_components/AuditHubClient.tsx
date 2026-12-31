"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import {
  useCallback,
  useDeferredValue,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import type { JSX } from "react";
import { ExportButton, StatusBadge } from "@/components/layout";
import {
  EM_DASH,
  EN_DASH,
  formatInteger,
  type CsvColumn,
} from "@/lib/format";
import {
  AUDIT_STATUSES,
  DEFAULT_PAGE_SIZE,
  SEVERITY_RANK,
  boundSearchInput,
  normalizeSearchText,
} from "@/lib/search";
import type {
  AuditPillar,
  AuditStatus,
  EpistemicTier,
  FlagSeverity,
  StudyIndexItem,
} from "@/lib/types";

export interface AuditHubClientProps {
  flaggedStudies: readonly StudyIndexItem[];
}

export interface AuditFlagMeta {
  readonly label: string;
  readonly pillar: AuditPillar;
  readonly epistemicTier: EpistemicTier;
  readonly defaultSeverity: FlagSeverity;
}

const FLAG_SEVERITIES: readonly FlagSeverity[] = [
  "CRITICAL",
  "HIGH",
  "MEDIUM",
  "LOW",
  "INFO",
];

const SEVERITY_DISPLAY_LABELS: Readonly<Record<FlagSeverity, string>> = {
  CRITICAL: "Critical",
  HIGH: "High",
  MEDIUM: "Medium",
  LOW: "Low",
  INFO: "Info",
};

const AUDIT_PILLARS: readonly AuditPillar[] = [
  "Retraction & Correction",
  "Published Critiques & Replications",
  "Live Replication Outcome",
  "Reference Integrity",
  "Causal Inference & Logical Fallacy Risk",
  "Statistical & Econometric Risk",
];

const EPISTEMIC_TIERS: readonly EpistemicTier[] = [
  "Official Retraction / Publisher Notice",
  "Published Peer-Reviewed Critique / Coding Error",
  "Live Empirical Replication Divergence",
  "Automated Bibliographic / Reference Check",
  "Evidence-Grounded Methodological Risk",
];

// Complete deterministic 1:1 taxonomy across all 19 live emitted codes plus
// the 3 dormant canonical codes (DIRECT_RETRACTION, EXPRESSION_OF_CONCERN,
// TWFE_HETEROGENEOUS_TREATMENT_RISK).
const AUDIT_FLAG_META: Readonly<Record<string, AuditFlagMeta>> = {
  DIRECT_RETRACTION: {
    label: "Official publisher retraction",
    pillar: "Retraction & Correction",
    epistemicTier: "Official Retraction / Publisher Notice",
    defaultSeverity: "CRITICAL",
  },
  EXPRESSION_OF_CONCERN: {
    label: "Expression of concern",
    pillar: "Retraction & Correction",
    epistemicTier: "Official Retraction / Publisher Notice",
    defaultSeverity: "HIGH",
  },
  FORMAL_CORRIGENDUM_ERRATUM: {
    label: "Formal corrigendum / erratum",
    pillar: "Retraction & Correction",
    epistemicTier: "Official Retraction / Publisher Notice",
    defaultSeverity: "MEDIUM",
  },
  CITES_RETRACTED_WORK: {
    label: "Cites retracted work",
    pillar: "Reference Integrity",
    epistemicTier: "Automated Bibliographic / Reference Check",
    defaultSeverity: "HIGH",
  },
  LOW_REFERENCE_RESOLUTION: {
    label: "Low reference DOI resolution",
    pillar: "Reference Integrity",
    epistemicTier: "Automated Bibliographic / Reference Check",
    defaultSeverity: "LOW",
  },
  CITATION_METADATA_DISCREPANCY: {
    label: "Citation metadata discrepancy",
    pillar: "Reference Integrity",
    epistemicTier: "Automated Bibliographic / Reference Check",
    defaultSeverity: "INFO",
  },
  DOCUMENTED_DATA_CODING_ERROR: {
    label: "Documented data/coding error",
    pillar: "Published Critiques & Replications",
    epistemicTier: "Published Peer-Reviewed Critique / Coding Error",
    defaultSeverity: "CRITICAL",
  },
  CONTESTED_REPLICATION_RECORD: {
    label: "Contested replication record",
    pillar: "Published Critiques & Replications",
    epistemicTier: "Published Peer-Reviewed Critique / Coding Error",
    defaultSeverity: "HIGH",
  },
  PUBLISHED_COMMENT_REPLY_DEBATE: {
    label: "Published comment/reply debate",
    pillar: "Published Critiques & Replications",
    epistemicTier: "Published Peer-Reviewed Critique / Coding Error",
    defaultSeverity: "MEDIUM",
  },
  PRE_MANDATORY_DATA_POLICY_ERA: {
    label: "Pre-mandatory data-policy era",
    pillar: "Statistical & Econometric Risk",
    epistemicTier: "Evidence-Grounded Methodological Risk",
    defaultSeverity: "INFO",
  },
  TWFE_HETEROGENEOUS_TREATMENT_RISK: {
    label: "TWFE heterogeneous treatment risk",
    pillar: "Statistical & Econometric Risk",
    epistemicTier: "Evidence-Grounded Methodological Risk",
    defaultSeverity: "MEDIUM",
  },
  MULTIPLE_TESTING_DECAY_RISK: {
    label: "Multiple-testing decay risk",
    pillar: "Statistical & Econometric Risk",
    epistemicTier: "Evidence-Grounded Methodological Risk",
    defaultSeverity: "MEDIUM",
  },
  SMALL_N_OR_SINGLE_REGIME_POWER: {
    label: "Small-N or single-regime power",
    pillar: "Statistical & Econometric Risk",
    epistemicTier: "Evidence-Grounded Methodological Risk",
    defaultSeverity: "LOW",
  },
  CORRELATION_CAUSATION_GAP: {
    label: "Correlation vs causation gap",
    pillar: "Causal Inference & Logical Fallacy Risk",
    epistemicTier: "Evidence-Grounded Methodological Risk",
    defaultSeverity: "MEDIUM",
  },
  REVERSE_CAUSALITY_ENDOGENEITY: {
    label: "Reverse causality / endogeneity",
    pillar: "Causal Inference & Logical Fallacy Risk",
    epistemicTier: "Evidence-Grounded Methodological Risk",
    defaultSeverity: "MEDIUM",
  },
  SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS: {
    label: "Survivorship / selection bias",
    pillar: "Causal Inference & Logical Fallacy Risk",
    epistemicTier: "Evidence-Grounded Methodological Risk",
    defaultSeverity: "MEDIUM",
  },
  REGIME_EXTRAPOLATION_FALLACY: {
    label: "Regime extrapolation fallacy",
    pillar: "Causal Inference & Logical Fallacy Risk",
    epistemicTier: "Live Empirical Replication Divergence",
    defaultSeverity: "MEDIUM",
  },
  LIVE_REPLICATED_CONFIRMED: {
    label: "Live replication confirmed",
    pillar: "Live Replication Outcome",
    epistemicTier: "Live Empirical Replication Divergence",
    defaultSeverity: "INFO",
  },
  LIVE_REPLICATED_PARTIAL: {
    label: "Live replication attenuated",
    pillar: "Live Replication Outcome",
    epistemicTier: "Live Empirical Replication Divergence",
    defaultSeverity: "INFO",
  },
  LIVE_REPLICATED_REGIME_SHIFTED: {
    label: "Live replication regime shifted",
    pillar: "Live Replication Outcome",
    epistemicTier: "Live Empirical Replication Divergence",
    defaultSeverity: "MEDIUM",
  },
  LIVE_REPLICATED_REFUTED: {
    label: "Live replication reversed",
    pillar: "Live Replication Outcome",
    epistemicTier: "Live Empirical Replication Divergence",
    defaultSeverity: "HIGH",
  },
  LIVE_REPLICATED_DATA_REVISED: {
    label: "Live replication data revised",
    pillar: "Live Replication Outcome",
    epistemicTier: "Live Empirical Replication Divergence",
    defaultSeverity: "HIGH",
  },
};

function getFlagMeta(code: string): AuditFlagMeta | null {
  return Object.hasOwn(AUDIT_FLAG_META, code) ? AUDIT_FLAG_META[code] : null;
}

interface AuditQueryState {
  readonly q: string;
  readonly severity: FlagSeverity | null;
  readonly pillar: AuditPillar | null;
  readonly tier: EpistemicTier | null;
  readonly audit: AuditStatus | null;
  readonly page: number;
}

interface UrlDispatchState {
  readonly queue: readonly string[];
  readonly targetQs: string | null;
}

const IDLE_URL_DISPATCH_STATE: UrlDispatchState = Object.freeze({
  queue: Object.freeze([]),
  targetQs: null,
});

const DEFAULT_AUDIT_QUERY: AuditQueryState = Object.freeze({
  q: "",
  severity: null,
  pillar: null,
  tier: null,
  audit: null,
  page: 1,
});

function normalizeAuditQueryText(raw: string): string {
  let sliced = raw.toWellFormed().trim().slice(0, 200);
  if (sliced.length > 0) {
    const last = sliced.charCodeAt(sliced.length - 1);
    if (last >= 0xd800 && last <= 0xdbff) {
      sliced = sliced.slice(0, -1);
    }
  }
  return sliced.trim();
}

function isOutboundRouteNavigation(
  event: MouseEvent,
  currentPathname: string,
): boolean {
  if (
    event.defaultPrevented ||
    (typeof event.button === "number" && event.button !== 0) ||
    event.metaKey ||
    event.ctrlKey ||
    event.shiftKey ||
    event.altKey
  ) {
    return false;
  }
  const targetNode = event.target;
  const targetElement =
    targetNode instanceof Element
      ? targetNode
      : targetNode instanceof Node
        ? targetNode.parentElement
        : null;
  const anchor = targetElement?.closest("a[href]");
  if (!anchor) {
    return false;
  }
  const targetAttr = anchor.getAttribute("target");
  if (targetAttr && targetAttr !== "_self") {
    return false;
  }
  if (anchor.hasAttribute("download")) {
    return false;
  }
  const rawHref = anchor.getAttribute("href");
  if (!rawHref || rawHref.startsWith("#")) {
    return false;
  }
  try {
    const destUrl = new URL(rawHref, window.location.href);
    return (
      destUrl.origin === window.location.origin &&
      destUrl.pathname !== currentPathname
    );
  } catch {
    return false;
  }
}

function matchCanonical<T extends string>(
  raw: string | null,
  allowed: readonly T[],
): T | null {
  if (!raw) {
    return null;
  }
  const needle = raw.trim().toLowerCase();
  if (needle.length === 0) {
    return null;
  }
  for (const candidate of allowed) {
    if (candidate.toLowerCase() === needle) {
      return candidate;
    }
  }
  return null;
}

function parseAuditPage(raw: string | null): number {
  if (!raw || !/^\d+$/.test(raw.trim())) {
    return 1;
  }
  const parsed = Number.parseInt(raw.trim(), 10);
  if (!Number.isSafeInteger(parsed) || parsed < 1) {
    return 1;
  }
  return Math.min(parsed, 10_000);
}

function parseAuditQueryParams(qs: string): AuditQueryState {
  const params = new URLSearchParams(qs);
  const rawQ = normalizeAuditQueryText(params.get("q") ?? "");
  return {
    q: rawQ,
    severity: matchCanonical(params.get("severity"), FLAG_SEVERITIES),
    pillar: matchCanonical(params.get("pillar"), AUDIT_PILLARS),
    tier: matchCanonical(params.get("tier"), EPISTEMIC_TIERS),
    audit: matchCanonical(params.get("audit"), AUDIT_STATUSES),
    page: parseAuditPage(params.get("page")),
  };
}

function serializeAuditQueryParams(state: AuditQueryState): string {
  const params = new URLSearchParams();
  const trimmedQ = normalizeAuditQueryText(state.q);
  if (trimmedQ.length > 0) params.set("q", trimmedQ);
  if (state.severity) params.set("severity", state.severity);
  if (state.pillar) params.set("pillar", state.pillar);
  if (state.tier) params.set("tier", state.tier);
  if (state.audit) params.set("audit", state.audit);
  if (state.page > 1) params.set("page", String(state.page));
  return params.toString();
}

interface EnrichedAuditStudy {
  readonly study: StudyIndexItem;
  readonly severityRank: number;
  readonly pillars: readonly AuditPillar[];
  readonly epistemicTiers: readonly EpistemicTier[];
  readonly searchBlob: string;
}

const AUDIT_CSV_COLUMNS: readonly CsvColumn<EnrichedAuditStudy>[] = [
  { key: "rank", header: "rank", value: (row) => row.study.rank },
  { key: "slug", header: "slug", value: (row) => row.study.slug },
  { key: "doi", header: "doi", value: (row) => row.study.doi },
  { key: "title", header: "title", value: (row) => row.study.title },
  {
    key: "authors_short",
    header: "authors_short",
    value: (row) => row.study.authors_short,
  },
  { key: "year", header: "year", value: (row) => row.study.year },
  { key: "field", header: "field", value: (row) => row.study.field },
  {
    key: "audit_status",
    header: "audit_status",
    value: (row) => row.study.audit_status,
  },
  {
    key: "highest_severity",
    header: "highest_severity",
    value: (row) => row.study.highest_severity,
  },
  {
    key: "flag_count",
    header: "flag_count",
    value: (row) => row.study.flag_count,
  },
  {
    key: "flag_codes",
    header: "flag_codes",
    value: (row) => row.study.flag_codes.join("; "),
  },
  {
    key: "pillars",
    header: "pillars",
    value: (row) => row.pillars.join("; "),
  },
  {
    key: "epistemic_tiers",
    header: "epistemic_tiers",
    value: (row) => row.epistemicTiers.join("; "),
  },
  {
    key: "citations_openalex",
    header: "citations_openalex",
    value: (row) => row.study.citations_openalex,
  },
  {
    key: "replication_slug",
    header: "replication_slug",
    value: (row) => row.study.replication_slug,
  },
];

export function AuditHubClient({
  flaggedStudies,
}: AuditHubClientProps): JSX.Element {
  const searchParams = useSearchParams();
  const pathname = usePathname() || "/audit";
  const router = useRouter();
  const idPrefix = useId();
  const debounceTimerRef = useRef<number | null>(null);
  const isNavigatingAwayRef = useRef<boolean>(false);

  const enrichedSorted = useMemo<readonly EnrichedAuditStudy[]>(() => {
    const items = flaggedStudies.map((study): EnrichedAuditStudy => {
      const pillarSet = new Set<AuditPillar>();
      const tierSet = new Set<EpistemicTier>();
      const labelTokens: string[] = [];

      for (const code of study.flag_codes) {
        const meta = getFlagMeta(code);
        if (meta) {
          pillarSet.add(meta.pillar);
          tierSet.add(meta.epistemicTier);
          labelTokens.push(meta.label);
        }
      }

      const orderedPillars = AUDIT_PILLARS.filter((pillar) =>
        pillarSet.has(pillar),
      );
      const orderedTiers = EPISTEMIC_TIERS.filter((tier) => tierSet.has(tier));
      const severityRank =
        study.highest_severity &&
        Object.hasOwn(SEVERITY_RANK, study.highest_severity)
          ? SEVERITY_RANK[study.highest_severity]
          : 0;

      const searchBlob = normalizeSearchText(
        [
          study.title,
          study.authors_short,
          study.journal,
          study.field,
          study.doi,
          study.slug,
          String(study.year),
          study.audit_status,
          ...study.flag_codes,
          ...labelTokens,
          ...orderedPillars,
          ...orderedTiers,
        ].join(" "),
      );

      return {
        study,
        severityRank,
        pillars: orderedPillars,
        epistemicTiers: orderedTiers,
        searchBlob,
      };
    });

    items.sort((a, b) => {
      if (b.severityRank !== a.severityRank) {
        return b.severityRank - a.severityRank;
      }
      if (b.study.flag_count !== a.study.flag_count) {
        return b.study.flag_count - a.study.flag_count;
      }
      if (b.study.citations_openalex !== a.study.citations_openalex) {
        return b.study.citations_openalex - a.study.citations_openalex;
      }
      return a.study.rank - b.study.rank;
    });

    return items;
  }, [flaggedStudies]);

  const baseQs = searchParams.toString();
  const urlQuery = useMemo(() => parseAuditQueryParams(baseQs), [baseQs]);
  const canonicalUrlQs = useMemo(
    () => serializeAuditQueryParams(urlQuery),
    [urlQuery],
  );

  const [prevBaseQs, setPrevBaseQs] = useState<string>(baseQs);
  const [localQuery, setLocalQuery] = useState<AuditQueryState>(urlQuery);
  const [searchInput, setSearchInput] = useState<string>(urlQuery.q);
  const [dispatchState, setDispatchState] = useState<UrlDispatchState>(
    IDLE_URL_DISPATCH_STATE,
  );

  if (prevBaseQs !== baseQs) {
    setPrevBaseQs(baseQs);
    const matchedIdx = dispatchState.queue.lastIndexOf(baseQs);
    if (matchedIdx !== -1) {
      // Self-dispatched router.replace commit: consume up through the latest
      // matching entry so coalesced A -> B -> A transitions leave zero phantom
      // entries while preserving live searchInput and newer dispatches.
      const remaining = dispatchState.queue.slice(matchedIdx + 1);
      setDispatchState(
        remaining.length === 0
          ? IDLE_URL_DISPATCH_STATE
          : {
              queue: remaining,
              targetQs:
                dispatchState.targetQs === remaining[remaining.length - 1]
                  ? dispatchState.targetQs
                  : null,
            },
      );
    } else {
      // External navigation (Back/Forward, masthead Link, QuickJump):
      // adopt URL truth unconditionally and clear any stale pending queue.
      setDispatchState(IDLE_URL_DISPATCH_STATE);
      setLocalQuery(urlQuery);
      setSearchInput(urlQuery.q);
    }
  }

  const activeQuery = localQuery;
  const deferredSearchQ = useDeferredValue(localQuery.q);

  const effectiveQuery = useMemo<AuditQueryState>(
    () =>
      deferredSearchQ === localQuery.q
        ? localQuery
        : { ...localQuery, q: deferredSearchQ },
    [localQuery, deferredSearchQ],
  );

  const desiredQs = useMemo(
    () => serializeAuditQueryParams(localQuery),
    [localQuery],
  );

  const replaceUrlIfChanged = useCallback(
    (nextQs: string) => {
      const currentTargetQs =
        dispatchState.targetQs !== null ? dispatchState.targetQs : baseQs;
      if (nextQs === currentTargetQs) {
        return;
      }
      if (nextQs === baseQs) {
        // Cancelling an in-flight transition back to the already-committed URL:
        // retain queued entries briefly so a late commit is still absorbed,
        // while marking targetQs = baseQs so the drain timer clears them if
        // Next.js preempts the in-flight navigation without changing baseQs.
        setDispatchState((prev) =>
          prev.queue.length === 0
            ? IDLE_URL_DISPATCH_STATE
            : { queue: prev.queue, targetQs: baseQs },
        );
      } else {
        setDispatchState((prev) => ({
          queue:
            prev.queue[prev.queue.length - 1] === nextQs
              ? prev.queue
              : [
                  ...prev.queue.filter((entry) => entry !== nextQs).slice(-19),
                  nextQs,
                ],
          targetQs: nextQs,
        }));
      }
      const nextUrl = nextQs ? `${pathname}?${nextQs}` : pathname;
      router.replace(nextUrl, { scroll: false });
    },
    [baseQs, dispatchState.targetQs, pathname, router],
  );

  useEffect(() => {
    isNavigatingAwayRef.current = false;
  }, [pathname]);

  useEffect(() => {
    const cancelPendingDebounce = (): void => {
      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
    };

    const handlePointerDownCapture = (event: PointerEvent): void => {
      if (!isOutboundRouteNavigation(event, pathname)) {
        return;
      }
      cancelPendingDebounce();
    };

    const handleClickCapture = (event: MouseEvent): void => {
      if (!isOutboundRouteNavigation(event, pathname)) {
        return;
      }
      isNavigatingAwayRef.current = true;
      cancelPendingDebounce();
    };

    const handleRouteNavigate = (event: Event): void => {
      const detail = (event as CustomEvent<{ href?: unknown }>).detail;
      const rawHref = typeof detail?.href === "string" ? detail.href : "";
      if (!rawHref || rawHref.startsWith("#")) {
        return;
      }
      try {
        const destUrl = new URL(rawHref, window.location.href);
        if (
          destUrl.origin === window.location.origin &&
          destUrl.pathname !== pathname
        ) {
          isNavigatingAwayRef.current = true;
          cancelPendingDebounce();
        }
      } catch {
        // Ignore malformed navigation detail URLs.
      }
    };

    document.addEventListener("pointerdown", handlePointerDownCapture, {
      capture: true,
    });
    document.addEventListener("click", handleClickCapture, {
      capture: true,
    });
    window.addEventListener("dco:route-navigate", handleRouteNavigate);

    return () => {
      document.removeEventListener("pointerdown", handlePointerDownCapture, {
        capture: true,
      });
      document.removeEventListener("click", handleClickCapture, {
        capture: true,
      });
      window.removeEventListener("dco:route-navigate", handleRouteNavigate);
    };
  }, [pathname]);

  useEffect(() => {
    const settledTargetQs =
      dispatchState.targetQs !== null ? dispatchState.targetQs : canonicalUrlQs;

    if (desiredQs === settledTargetQs) {
      if (dispatchState.queue.length === 0 || desiredQs !== baseQs) {
        return;
      }
      // Closed cancel cycle (baseQs -> A -> baseQs): keep queued entries for
      // one debounce window so a late in-flight commit is absorbed, then drain
      // so later external navigation to A is never swallowed.
      const drainTimer = window.setTimeout(() => {
        setDispatchState(IDLE_URL_DISPATCH_STATE);
      }, 220);
      return () => {
        window.clearTimeout(drainTimer);
      };
    }

    if (isNavigatingAwayRef.current) {
      return;
    }

    const timer = window.setTimeout(() => {
      debounceTimerRef.current = null;
      if (isNavigatingAwayRef.current) {
        return;
      }
      replaceUrlIfChanged(desiredQs);
    }, 220);
    debounceTimerRef.current = timer;
    return () => {
      window.clearTimeout(timer);
      if (debounceTimerRef.current === timer) {
        debounceTimerRef.current = null;
      }
    };
  }, [
    baseQs,
    canonicalUrlQs,
    desiredQs,
    dispatchState.queue.length,
    dispatchState.targetQs,
    replaceUrlIfChanged,
  ]);

  const applyDiscreteUpdate = useCallback(
    (patch: Partial<AuditQueryState>, resetPage = true) => {
      isNavigatingAwayRef.current = false;
      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
      const nextQuery: AuditQueryState = {
        ...localQuery,
        q: normalizeAuditQueryText(searchInput),
        ...patch,
        page: resetPage ? 1 : (patch.page ?? localQuery.page),
      };
      setLocalQuery(nextQuery);
      replaceUrlIfChanged(serializeAuditQueryParams(nextQuery));
    },
    [localQuery, replaceUrlIfChanged, searchInput],
  );

  const handleSearchChange = useCallback((nextRawValue: string) => {
    isNavigatingAwayRef.current = false;
    const bounded = boundSearchInput(nextRawValue);
    setSearchInput(bounded);
    const nextTrimmed = normalizeAuditQueryText(bounded);
    setLocalQuery((prev) =>
      nextTrimmed === prev.q ? prev : { ...prev, q: nextTrimmed, page: 1 },
    );
  }, []);

  const handleResetAll = useCallback(() => {
    isNavigatingAwayRef.current = false;
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    setLocalQuery(DEFAULT_AUDIT_QUERY);
    setSearchInput("");
    replaceUrlIfChanged(serializeAuditQueryParams(DEFAULT_AUDIT_QUERY));
  }, [replaceUrlIfChanged]);

  const filteredEntries = useMemo(() => {
    const tokens = normalizeSearchText(effectiveQuery.q)
      .split(/\s+/)
      .filter((tok) => tok.length > 0);

    return enrichedSorted.filter((entry) => {
      if (
        effectiveQuery.severity &&
        entry.study.highest_severity !== effectiveQuery.severity
      ) {
        return false;
      }
      if (
        effectiveQuery.audit &&
        entry.study.audit_status !== effectiveQuery.audit
      ) {
        return false;
      }
      if (
        effectiveQuery.pillar &&
        !entry.pillars.includes(effectiveQuery.pillar)
      ) {
        return false;
      }
      if (
        effectiveQuery.tier &&
        !entry.epistemicTiers.includes(effectiveQuery.tier)
      ) {
        return false;
      }
      for (const token of tokens) {
        if (!entry.searchBlob.includes(token)) {
          return false;
        }
      }
      return true;
    });
  }, [enrichedSorted, effectiveQuery]);

  const total = filteredEntries.length;
  const totalPages = Math.max(1, Math.ceil(total / DEFAULT_PAGE_SIZE));
  const currentPage = Math.min(Math.max(1, effectiveQuery.page), totalPages);
  const startIndex = total === 0 ? 0 : (currentPage - 1) * DEFAULT_PAGE_SIZE;
  const endIndex = Math.min(startIndex + DEFAULT_PAGE_SIZE, total);

  const pageEntries = useMemo(
    () => filteredEntries.slice(startIndex, endIndex),
    [filteredEntries, startIndex, endIndex],
  );

  const exportJsonRows = useMemo(
    () =>
      filteredEntries.map((entry) => ({
        ...entry.study,
        pillars: entry.pillars,
        epistemic_tiers: entry.epistemicTiers,
      })),
    [filteredEntries],
  );

  const hasActiveCriteria =
    searchInput.trim().length > 0 ||
    activeQuery.severity !== null ||
    activeQuery.pillar !== null ||
    activeQuery.tier !== null ||
    activeQuery.audit !== null;

  const activeCriteriaList = useMemo(() => {
    const parts: string[] = [];
    if (activeQuery.severity) parts.push(`Severity: ${activeQuery.severity}`);
    if (activeQuery.pillar) parts.push(`Pillar: ${activeQuery.pillar}`);
    if (activeQuery.tier) parts.push(`Epistemic tier: ${activeQuery.tier}`);
    if (activeQuery.audit) parts.push(`Audit status: ${activeQuery.audit}`);
    return parts;
  }, [activeQuery]);

  const handleGoToPage = useCallback(
    (nextPage: number) => {
      const clamped = Math.min(Math.max(1, nextPage), totalPages);
      applyDiscreteUpdate({ page: clamped }, false);
    },
    [applyDiscreteUpdate, totalPages],
  );

  return (
    <section aria-labelledby="audit-dossier-heading" className="space-y-6">
      <div className="space-y-2">
        <p className="dco-kicker">Severity-Tiered Dossier</p>
        <h2
          id="audit-dossier-heading"
          className="text-2xl font-semibold text-dco-ink-primary"
        >
          Inspect flagged papers by severity, pillar and provenance
        </h2>
        <p className="dco-prose text-dco-ink-quiet">
          Ordered by highest severity first so documented coding errors,
          contested replications and retracted-citation records surface ahead of
          routine historical and bibliographic context notes.
        </p>
      </div>

      {/* Controls Strip */}
      <div className="space-y-4 border-y border-dco-gridline py-5">
        <div
          data-print-hide="true"
          className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-5"
        >
          <div className="min-w-0 lg:col-span-2">
            <label
              htmlFor={`${idPrefix}-q`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Search flagged studies or flag code
            </label>
            <input
              id={`${idPrefix}-q`}
              name="q"
              type="search"
              maxLength={200}
              value={searchInput}
              onChange={(event) => handleSearchChange(event.target.value)}
              placeholder="e.g. Reinhart, CITES_RETRACTED_WORK"
              autoComplete="off"
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary placeholder:text-dco-ink-subtitle"
            />
          </div>

          <div className="min-w-0">
            <label
              htmlFor={`${idPrefix}-severity`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Highest severity
            </label>
            <select
              id={`${idPrefix}-severity`}
              name="severity"
              value={activeQuery.severity ?? ""}
              onChange={(event) =>
                applyDiscreteUpdate({
                  severity:
                    event.target.value === ""
                      ? null
                      : (event.target.value as FlagSeverity),
                })
              }
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="">All severities</option>
              {FLAG_SEVERITIES.map((sev) => (
                <option key={sev} value={sev}>
                  {SEVERITY_DISPLAY_LABELS[sev]}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0">
            <label
              htmlFor={`${idPrefix}-pillar`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Audit pillar
            </label>
            <select
              id={`${idPrefix}-pillar`}
              name="pillar"
              value={activeQuery.pillar ?? ""}
              onChange={(event) =>
                applyDiscreteUpdate({
                  pillar:
                    event.target.value === ""
                      ? null
                      : (event.target.value as AuditPillar),
                })
              }
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="">All six pillars</option>
              {AUDIT_PILLARS.map((pillar) => (
                <option key={pillar} value={pillar}>
                  {pillar}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0">
            <label
              htmlFor={`${idPrefix}-tier`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Epistemic tier
            </label>
            <select
              id={`${idPrefix}-tier`}
              name="tier"
              value={activeQuery.tier ?? ""}
              onChange={(event) =>
                applyDiscreteUpdate({
                  tier:
                    event.target.value === ""
                      ? null
                      : (event.target.value as EpistemicTier),
                })
              }
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="">All epistemic tiers</option>
              {EPISTEMIC_TIERS.map((tier) => (
                <option key={tier} value={tier}>
                  {tier}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-end justify-between gap-4 border-t border-dco-gridline pt-4">
          <div
            data-print-hide="true"
            className="flex w-full flex-wrap items-end gap-3 sm:w-auto"
          >
            <div className="min-w-0 w-full sm:w-auto">
              <label
                htmlFor={`${idPrefix}-audit`}
                className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
              >
                Audit status
              </label>
              <select
                id={`${idPrefix}-audit`}
                name="audit"
                value={activeQuery.audit ?? ""}
                onChange={(event) =>
                  applyDiscreteUpdate({
                    audit:
                      event.target.value === ""
                        ? null
                        : (event.target.value as AuditStatus),
                  })
                }
                className="mt-1 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary sm:w-auto"
              >
                <option value="">All audit statuses</option>
                {AUDIT_STATUSES.map((status) => (
                  <option key={status} value={status}>
                    {status}
                  </option>
                ))}
              </select>
            </div>

            {hasActiveCriteria ? (
              <button
                type="button"
                onClick={handleResetAll}
                className="dco-btn-secondary cursor-pointer"
              >
                Reset all filters
              </button>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <p
              role="status"
              aria-live="polite"
              aria-atomic="true"
              className="dco-num text-sm font-medium text-dco-ink-quiet"
            >
              {total === 0
                ? "0 matching flagged studies"
                : `Showing ${formatInteger(startIndex + 1)}${EN_DASH}${formatInteger(endIndex)} of ${formatInteger(total)} flagged ${total === 1 ? "study" : "studies"}`}
            </p>
            <ExportButton
              format="csv"
              filename="econ-canon-audit-filtered.csv"
              label="Export CSV"
              rows={filteredEntries}
              columns={AUDIT_CSV_COLUMNS}
              disabled={total === 0}
            />
            <ExportButton
              format="json"
              filename="econ-canon-audit-filtered.json"
              label="Export JSON"
              data={exportJsonRows}
              disabled={total === 0}
            />
          </div>
        </div>
      </div>

      {/* Zero-Results State or Severity-Tiered Ledger Table */}
      {total === 0 ? (
        <div className="border-b border-dco-gridline bg-dco-paper px-6 py-10">
          <p className="dco-kicker">No Matching Audit Entries</p>
          <h3 className="mt-2 text-xl font-semibold text-dco-ink-primary">
            No flagged studies match the active criteria
          </h3>
          <p className="dco-prose mt-3 break-words text-dco-ink-quiet">
            {searchInput.trim().length > 0 ? (
              <>
                No flagged paper matched{" "}
                <span className="font-semibold text-dco-ink-primary">
                  {`\u201C${searchInput.trim()}\u201D`}
                </span>
                {activeCriteriaList.length > 0
                  ? ` under ${activeCriteriaList.join("; ")}.`
                  : "."}
              </>
            ) : (
              <>
                No flagged paper matched{" "}
                {activeCriteriaList.length > 0
                  ? activeCriteriaList.join("; ")
                  : "the selected audit facets"}
                .
              </>
            )}
          </p>
          <div className="mt-5">
            <button
              type="button"
              onClick={handleResetAll}
              className="dco-btn-secondary cursor-pointer"
            >
              Reset all filters
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="table-scroll-container">
            <table className="w-full min-w-[820px] border-collapse text-left">
              <caption className="sr-only">
                Severity-tiered ledger of audited papers with epistemic
                provenance tiers and flag codes
              </caption>
              <thead>
                <tr className="border-b border-dco-ink-contour text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
                  <th scope="col" className="py-3 pr-4">
                    Severity & status
                  </th>
                  <th scope="col" className="py-3 pr-4">
                    Study dossier
                  </th>
                  <th scope="col" className="py-3 px-3">
                    Epistemic provenance
                  </th>
                  <th scope="col" className="py-3 px-3">
                    Recorded flags
                  </th>
                  <th scope="col" className="py-3 pl-3 text-right">
                    Citations
                  </th>
                </tr>
              </thead>
              <tbody>
                {pageEntries.map((entry) => {
                  const { study, epistemicTiers } = entry;
                  return (
                    <tr key={study.slug} className="dco-ledger-row align-top">
                      <td className="py-4 pr-4">
                        <div className="flex flex-col items-start gap-1.5">
                          <StatusBadge
                            severity={study.highest_severity}
                            label={
                              study.highest_severity &&
                              Object.hasOwn(
                                SEVERITY_DISPLAY_LABELS,
                                study.highest_severity,
                              )
                                ? SEVERITY_DISPLAY_LABELS[study.highest_severity]
                                : undefined
                            }
                            size="sm"
                          />
                          <StatusBadge
                            auditStatus={study.audit_status}
                            size="sm"
                          />
                        </div>
                      </td>

                      <th scope="row" className="min-w-[260px] py-4 pr-4 font-normal">
                        <Link
                          href={`/studies/${study.slug}`}
                          prefetch={false}
                          className="block break-words text-base font-semibold leading-snug text-dco-ink-primary transition-colors hover:text-dco-sage-ink hover:underline hover:underline-offset-4"
                        >
                          {study.title}
                        </Link>
                        <p className="mt-1 text-xs text-dco-ink-subtitle">
                          {`#${formatInteger(study.rank)} · ${study.authors_short} (${study.year}) · ${study.field}`}
                        </p>
                        {study.replication_slug ? (
                          <p className="mt-1.5 text-xs">
                            <Link
                              href={`/replications/${study.replication_slug}`}
                              prefetch={false}
                              className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
                            >
                              Inspect linked live replication →
                            </Link>
                          </p>
                        ) : null}
                      </th>

                      <td className="py-4 px-3">
                        {epistemicTiers.length > 0 ? (
                          <ul className="space-y-1 text-xs text-dco-ink-quiet">
                            {epistemicTiers.map((tier) => (
                              <li key={tier} className="leading-snug">
                                {tier}
                              </li>
                            ))}
                          </ul>
                        ) : (
                          <span className="text-xs text-dco-ink-subtitle">
                            {EM_DASH}
                          </span>
                        )}
                      </td>

                      <td className="py-4 px-3">
                        <ul className="space-y-1.5">
                          {study.flag_codes.map((code) => {
                            const meta = getFlagMeta(code);
                            return (
                              <li key={code} className="text-xs">
                                <Link
                                  href={`/studies?flag=${encodeURIComponent(code)}`}
                                  prefetch={false}
                                  className="dco-mono-stat block text-dco-sage-ink underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-ink-primary hover:decoration-dco-ink-contour"
                                >
                                  {code}
                                </Link>
                                {meta ? (
                                  <span className="text-dco-ink-subtitle">
                                    {meta.label}
                                  </span>
                                ) : null}
                              </li>
                            );
                          })}
                        </ul>
                      </td>

                      <td className="dco-mono-stat whitespace-nowrap py-4 pl-3 text-right text-sm text-dco-ink-primary">
                        {formatInteger(study.citations_openalex)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Accessible 44x44px Pagination Navigation */}
          <nav
            aria-label="Audit dossier pagination"
            data-print-hide="true"
            className="flex flex-wrap items-center justify-between gap-4 border-t border-dco-gridline pt-4"
          >
            <p className="dco-num text-sm text-dco-ink-quiet">
              {`Page ${formatInteger(currentPage)} of ${formatInteger(totalPages)}`}
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => handleGoToPage(1)}
                disabled={currentPage <= 1}
                aria-label="First page"
                className="dco-btn-secondary min-h-[44px] min-w-[44px] cursor-pointer px-3 disabled:cursor-not-allowed disabled:opacity-45"
              >
                First
              </button>
              <button
                type="button"
                onClick={() => handleGoToPage(currentPage - 1)}
                disabled={currentPage <= 1}
                aria-label="Previous page"
                className="dco-btn-secondary min-h-[44px] min-w-[44px] cursor-pointer px-3 disabled:cursor-not-allowed disabled:opacity-45"
              >
                Previous
              </button>
              <button
                type="button"
                onClick={() => handleGoToPage(currentPage + 1)}
                disabled={currentPage >= totalPages}
                aria-label="Next page"
                className="dco-btn-secondary min-h-[44px] min-w-[44px] cursor-pointer px-3 disabled:cursor-not-allowed disabled:opacity-45"
              >
                Next
              </button>
              <button
                type="button"
                onClick={() => handleGoToPage(totalPages)}
                disabled={currentPage >= totalPages}
                aria-label="Last page"
                className="dco-btn-secondary min-h-[44px] min-w-[44px] cursor-pointer px-3 disabled:cursor-not-allowed disabled:opacity-45"
              >
                Last
              </button>
            </div>
          </nav>
        </>
      )}
    </section>
  );
}
