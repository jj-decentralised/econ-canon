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
import {
  DcoBarChart,
  auditStatusToTone,
  type DcoBarDatum,
} from "@/components/charts";
import { ExportButton, StatusBadge } from "@/components/layout";
import {
  EM_DASH,
  EN_DASH,
  formatInteger,
  formatNumber,
  type CsvColumn,
} from "@/lib/format";
import {
  AUDIT_STATUSES,
  DEFAULT_PAGE_SIZE,
  DEFAULT_STUDY_QUERY,
  REPLICATION_VERDICTS,
  boundSearchInput,
  buildStudySearchIndex,
  filterAndSortStudies,
  parseStudyQueryParams,
  serializeStudyQueryParams,
  type ReplicationFilter,
  type StudyQueryState,
  type StudySortKey,
} from "@/lib/search";
import type { AuditStatus, StudyIndexItem } from "@/lib/types";

export interface StudiesLedgerClientProps {
  studies: readonly StudyIndexItem[];
}

const AUDIT_SHORT_LABELS: Readonly<Record<AuditStatus, string>> = {
  "Retracted / Major Data Error": "Critical coding error",
  "Changes Needed / Contested": "Changes needed",
  "Regime Shifted / Method Flags": "Regime / method flags",
  "Verified / Low Risk": "Verified / low risk",
};

const SORT_LABELS: Readonly<Record<StudySortKey, string>> = {
  rank: "Rank (1\u20131,000)",
  citations: "Citations (highest)",
  year_desc: "Year (newest first)",
  year_asc: "Year (oldest first)",
  velocity: "Citation velocity (per yr)",
  severity: "Audit severity (highest)",
  flags: "Flag count (most first)",
};

const STUDY_CSV_COLUMNS: readonly CsvColumn<StudyIndexItem>[] = [
  { key: "rank", header: "rank" },
  { key: "slug", header: "slug" },
  { key: "doi", header: "doi" },
  { key: "title", header: "title" },
  { key: "authors_short", header: "authors_short" },
  { key: "year", header: "year" },
  { key: "decade", header: "decade" },
  { key: "journal", header: "journal" },
  { key: "field", header: "field" },
  { key: "citations_openalex", header: "citations_openalex" },
  { key: "citation_velocity", header: "citation_velocity" },
  { key: "study_type", header: "study_type" },
  { key: "audit_status", header: "audit_status" },
  { key: "flag_count", header: "flag_count" },
  { key: "highest_severity", header: "highest_severity" },
  {
    key: "flag_codes",
    header: "flag_codes",
    value: (row) => row.flag_codes.join("; "),
  },
  { key: "replication_slug", header: "replication_slug" },
  { key: "replication_verdict", header: "replication_verdict" },
  { key: "core_claim_short", header: "core_claim_short" },
];

interface UrlDispatchState {
  readonly queue: readonly string[];
  readonly targetQs: string | null;
}

const IDLE_URL_DISPATCH_STATE: UrlDispatchState = Object.freeze({
  queue: Object.freeze([]),
  targetQs: null,
});

function normalizeLedgerQueryText(raw: string): string {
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

export function StudiesLedgerClient({
  studies,
}: StudiesLedgerClientProps): JSX.Element {
  const searchParams = useSearchParams();
  const pathname = usePathname() || "/studies";
  const router = useRouter();
  const idPrefix = useId();
  const debounceTimerRef = useRef<number | null>(null);
  const isNavigatingAwayRef = useRef<boolean>(false);

  const index = useMemo(() => buildStudySearchIndex(studies), [studies]);

  const validFields = useMemo(() => new Set(index.fields), [index.fields]);
  const validDecades = useMemo(() => new Set(index.decades), [index.decades]);
  const validJournals = useMemo(() => new Set(index.journals), [index.journals]);
  const validFlagCodes = useMemo(() => new Set(index.flagCodes), [index.flagCodes]);

  const coerceQuery = useCallback(
    (raw: StudyQueryState): StudyQueryState => ({
      ...raw,
      field: raw.field && validFields.has(raw.field) ? raw.field : null,
      decade: raw.decade && validDecades.has(raw.decade) ? raw.decade : null,
      journal: raw.journal && validJournals.has(raw.journal) ? raw.journal : null,
      flagCode:
        raw.flagCode && validFlagCodes.has(raw.flagCode) ? raw.flagCode : null,
    }),
    [validFields, validDecades, validJournals, validFlagCodes],
  );

  const baseQs = searchParams.toString();
  const urlQuery = useMemo(
    () => coerceQuery(parseStudyQueryParams(baseQs)),
    [baseQs, coerceQuery],
  );
  const canonicalUrlQs = useMemo(
    () => serializeStudyQueryParams(urlQuery),
    [urlQuery],
  );

  const [prevBaseQs, setPrevBaseQs] = useState<string>(baseQs);
  const [localQuery, setLocalQuery] = useState<StudyQueryState>(urlQuery);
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

  const effectiveQuery = useMemo<StudyQueryState>(
    () =>
      deferredSearchQ === localQuery.q
        ? localQuery
        : { ...localQuery, q: deferredSearchQ },
    [localQuery, deferredSearchQ],
  );

  const desiredQs = useMemo(
    () => serializeStudyQueryParams(localQuery),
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
    (patch: Partial<StudyQueryState>, resetPage = true) => {
      isNavigatingAwayRef.current = false;
      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
      const nextQuery: StudyQueryState = coerceQuery({
        ...localQuery,
        q: normalizeLedgerQueryText(searchInput),
        ...patch,
        page: resetPage ? 1 : (patch.page ?? localQuery.page),
      });
      setLocalQuery(nextQuery);
      replaceUrlIfChanged(serializeStudyQueryParams(nextQuery));
    },
    [coerceQuery, localQuery, replaceUrlIfChanged, searchInput],
  );

  const handleSearchChange = useCallback((nextRawValue: string) => {
    isNavigatingAwayRef.current = false;
    const bounded = boundSearchInput(nextRawValue);
    setSearchInput(bounded);
    const nextTrimmed = normalizeLedgerQueryText(bounded);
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
    setLocalQuery(DEFAULT_STUDY_QUERY);
    setSearchInput("");
    replaceUrlIfChanged(serializeStudyQueryParams(DEFAULT_STUDY_QUERY));
  }, [replaceUrlIfChanged]);

  // Compute the full filtered & sorted slice once so exports, summary chart,
  // live count and current 50-row page stay in strict 1:1 parity.
  const fullResult = useMemo(
    () =>
      filterAndSortStudies(
        index,
        { ...effectiveQuery, page: 1 },
        { pageSize: Math.max(1, index.entries.length) },
      ),
    [index, effectiveQuery],
  );

  const total = fullResult.total;
  const totalPages = Math.max(1, Math.ceil(total / DEFAULT_PAGE_SIZE));
  const currentPage = Math.min(Math.max(1, effectiveQuery.page), totalPages);
  const startIndex = total === 0 ? 0 : (currentPage - 1) * DEFAULT_PAGE_SIZE;
  const endIndex = Math.min(startIndex + DEFAULT_PAGE_SIZE, total);

  const pageItems = useMemo(
    () => fullResult.items.slice(startIndex, endIndex),
    [fullResult.items, startIndex, endIndex],
  );

  const statusChartData = useMemo<DcoBarDatum[]>(() => {
    if (total === 0) {
      return [];
    }
    const counts = new Map<AuditStatus, number>(
      AUDIT_STATUSES.map((status) => [status, 0]),
    );
    for (const item of fullResult.items) {
      counts.set(item.audit_status, (counts.get(item.audit_status) ?? 0) + 1);
    }
    return AUDIT_STATUSES.map((status) => ({
      id: status,
      label: AUDIT_SHORT_LABELS[status],
      value: counts.get(status) ?? 0,
      tone: auditStatusToTone(status),
    }));
  }, [fullResult.items, total]);

  const statusSrTable = useMemo(
    () => ({
      caption: "Audit classification breakdown across currently matching studies",
      headers: ["Audit status", "Studies"] as const,
      rows: AUDIT_STATUSES.map((status) => {
        const count =
          statusChartData.find((datum) => datum.id === status)?.value ?? 0;
        return [status, formatInteger(count)] as const;
      }),
    }),
    [statusChartData],
  );

  const hasActiveCriteria =
    searchInput.trim().length > 0 ||
    activeQuery.field !== null ||
    activeQuery.decade !== null ||
    activeQuery.journal !== null ||
    activeQuery.audit !== null ||
    activeQuery.rep !== "all" ||
    activeQuery.flagCode !== null;

  const activeCriteriaDescriptions = useMemo(() => {
    const items: string[] = [];
    if (activeQuery.audit) items.push(`Audit status: ${activeQuery.audit}`);
    if (activeQuery.field) items.push(`Field: ${activeQuery.field}`);
    if (activeQuery.decade) items.push(`Decade: ${activeQuery.decade}`);
    if (activeQuery.rep !== "all") items.push(`Replication: ${activeQuery.rep}`);
    if (activeQuery.journal) items.push(`Journal: ${activeQuery.journal}`);
    if (activeQuery.flagCode) items.push(`Flag code: ${activeQuery.flagCode}`);
    return items;
  }, [activeQuery]);

  const handleGoToPage = useCallback(
    (nextPage: number) => {
      const clamped = Math.min(Math.max(1, nextPage), totalPages);
      applyDiscreteUpdate({ page: clamped }, false);
    },
    [applyDiscreteUpdate, totalPages],
  );

  return (
    <div className="space-y-8">
      {/* Inline Summary Chart Plate */}
      <DcoBarChart
        variant="hbar"
        data={statusChartData}
        decimals={0}
        unit="studies"
        showDirectLabels={true}
        kicker="Active Slice Distribution"
        headline="Audit classification across matching studies"
        subtitle={
          total === studies.length
            ? `Distribution across all ${formatInteger(studies.length)} indexed economics and finance studies`
            : `Distribution across ${formatInteger(total)} matching ${total === 1 ? "study" : "studies"}`
        }
        provenance="Data: DCo Economic Canon 6-pillar forensic audit ledger."
        emptyMessage="No studies match the active search or facet selection."
        srTable={statusSrTable}
        headingAs="h2"
      />

      {/* Search, Facet & Export Controls */}
      <section
        aria-label="Ledger search and facet controls"
        className="space-y-5 border-y border-dco-gridline py-6"
      >
        <div
          data-print-hide="true"
          className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-12"
        >
          <div className="min-w-0 lg:col-span-4">
            <label
              htmlFor={`${idPrefix}-q`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Search title, author, DOI or claim
            </label>
            <input
              id={`${idPrefix}-q`}
              name="q"
              type="search"
              maxLength={200}
              value={searchInput}
              onChange={(event) => handleSearchChange(event.target.value)}
              placeholder="e.g. Reinhart, CoVaR, 10.1257/aer"
              autoComplete="off"
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary placeholder:text-dco-ink-subtitle"
            />
          </div>

          <div className="min-w-0 lg:col-span-4">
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
              onChange={(event) => {
                const value = event.target.value;
                applyDiscreteUpdate({
                  audit: value === "" ? null : (value as AuditStatus),
                });
              }}
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="">All audit statuses</option>
              {AUDIT_STATUSES.map((status) => (
                <option key={status} value={status}>
                  {`${status} (${formatInteger(Object.hasOwn(fullResult.facets.audit_status, status) ? fullResult.facets.audit_status[status] : 0)})`}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0 lg:col-span-4">
            <label
              htmlFor={`${idPrefix}-field`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Field
            </label>
            <select
              id={`${idPrefix}-field`}
              name="field"
              value={activeQuery.field ?? ""}
              onChange={(event) => {
                const value = event.target.value;
                applyDiscreteUpdate({ field: value === "" ? null : value });
              }}
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="">All fields</option>
              {index.fields.map((field) => (
                <option key={field} value={field}>
                  {`${field} (${formatInteger(Object.hasOwn(fullResult.facets.field, field) ? fullResult.facets.field[field] : 0)})`}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0 lg:col-span-5">
            <label
              htmlFor={`${idPrefix}-journal`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Journal
            </label>
            <select
              id={`${idPrefix}-journal`}
              name="journal"
              value={activeQuery.journal ?? ""}
              onChange={(event) => {
                const value = event.target.value;
                applyDiscreteUpdate({ journal: value === "" ? null : value });
              }}
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="">All journals</option>
              {index.journals.map((journal) => (
                <option key={journal} value={journal}>
                  {`${journal} (${formatInteger(Object.hasOwn(fullResult.facets.journal, journal) ? fullResult.facets.journal[journal] : 0)})`}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0 lg:col-span-3">
            <label
              htmlFor={`${idPrefix}-decade`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Decade
            </label>
            <select
              id={`${idPrefix}-decade`}
              name="decade"
              value={activeQuery.decade ?? ""}
              onChange={(event) => {
                const value = event.target.value;
                applyDiscreteUpdate({ decade: value === "" ? null : value });
              }}
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="">All decades</option>
              {index.decades.map((decade) => (
                <option key={decade} value={decade}>
                  {`${decade} (${formatInteger(Object.hasOwn(fullResult.facets.decade, decade) ? fullResult.facets.decade[decade] : 0)})`}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0 lg:col-span-4">
            <label
              htmlFor={`${idPrefix}-rep`}
              className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
            >
              Replication
            </label>
            <select
              id={`${idPrefix}-rep`}
              name="rep"
              value={activeQuery.rep}
              onChange={(event) =>
                applyDiscreteUpdate({
                  rep: event.target.value as ReplicationFilter,
                })
              }
              className="mt-1.5 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary"
            >
              <option value="all">All studies</option>
              <option value="replicated">
                {`Has live replication (${formatInteger(fullResult.facets.has_replication.replicated)})`}
              </option>
              <option value="unreplicated">
                {`Not replicated (${formatInteger(fullResult.facets.has_replication.unreplicated)})`}
              </option>
              {REPLICATION_VERDICTS.map((verdict) => (
                <option key={verdict} value={verdict}>
                  {`${verdict} (${formatInteger(Object.hasOwn(fullResult.facets.replication_verdict, verdict) ? fullResult.facets.replication_verdict[verdict] : 0)})`}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Sort + Active flag chip + Reset + Live Count + Exports */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-t border-dco-gridline pt-4">
          <div
            data-print-hide="true"
            className="flex w-full flex-wrap items-end gap-4 sm:w-auto"
          >
            <div className="min-w-0 w-full sm:w-auto">
              <label
                htmlFor={`${idPrefix}-sort`}
                className="block text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle"
              >
                Sort by
              </label>
              <select
                id={`${idPrefix}-sort`}
                name="sort"
                value={activeQuery.sort}
                onChange={(event) =>
                  applyDiscreteUpdate({
                    sort: event.target.value as StudySortKey,
                  })
                }
                className="mt-1 min-h-[44px] w-full max-w-full rounded-[2px] border border-dco-control-border bg-dco-canvas px-3 py-2 text-[1rem] text-dco-ink-primary sm:w-auto"
              >
                {(Object.keys(SORT_LABELS) as StudySortKey[]).map((key) => (
                  <option key={key} value={key}>
                    {SORT_LABELS[key]}
                  </option>
                ))}
              </select>
            </div>

            {activeQuery.flagCode ? (
              <button
                type="button"
                onClick={() => applyDiscreteUpdate({ flagCode: null })}
                className="dco-btn-secondary dco-mono-stat relative max-w-full cursor-pointer break-all text-left text-xs"
              >
                <span>
                  <span className="sr-only">Remove</span>
                  {` Flag: ${activeQuery.flagCode}`}
                </span>
                <span aria-hidden="true">×</span>
              </button>
            ) : null}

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
                ? "0 matching studies"
                : `Showing ${formatInteger(startIndex + 1)}${EN_DASH}${formatInteger(endIndex)} of ${formatInteger(total)} ${total === 1 ? "study" : "studies"}`}
            </p>
            <ExportButton
              format="csv"
              filename="econ-canon-studies-filtered.csv"
              label="Export CSV"
              rows={fullResult.items}
              columns={STUDY_CSV_COLUMNS}
              disabled={total === 0}
            />
            <ExportButton
              format="json"
              filename="econ-canon-studies-filtered.json"
              label="Export JSON"
              data={fullResult.items}
              disabled={total === 0}
            />
          </div>
        </div>
      </section>

      {/* Zero-Results Empty State or Paginated Ledger Table */}
      {total === 0 ? (
        <section
          aria-label="No matching studies"
          className="border-b border-dco-gridline bg-dco-paper px-6 py-10"
        >
          <p className="dco-kicker">No Matching Entries</p>
          <h2 className="mt-2 text-2xl font-semibold text-dco-ink-primary">
            No studies match the current selection
          </h2>
          <p className="dco-prose mt-3 break-words text-dco-ink-quiet">
            {searchInput.trim().length > 0 ? (
              <>
                No indexed paper matched the search query{" "}
                <span className="font-semibold text-dco-ink-primary">
                  {`\u201C${searchInput.trim()}\u201D`}
                </span>
                {activeCriteriaDescriptions.length > 0
                  ? ` under ${activeCriteriaDescriptions.join("; ")}.`
                  : "."}
              </>
            ) : (
              <>
                No indexed paper matched{" "}
                {activeCriteriaDescriptions.length > 0
                  ? activeCriteriaDescriptions.join("; ")
                  : "the active facet selection"}
                .
              </>
            )}
          </p>
          <div className="mt-6">
            <button
              type="button"
              onClick={handleResetAll}
              className="dco-btn-secondary cursor-pointer"
            >
              Reset all filters
            </button>
          </div>
        </section>
      ) : (
        <>
          <div className="table-scroll-container">
            <table className="w-full min-w-[780px] border-collapse text-left">
              <caption className="sr-only">
                Ranked ledger of top-cited economics and finance studies with
                audit classifications and live replication verdicts
              </caption>
              <thead>
                <tr className="border-b border-dco-ink-contour text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
                  <th scope="col" className="py-3 pr-4 text-right">
                    Rank
                  </th>
                  <th scope="col" className="py-3 pr-4">
                    Study & core claim
                  </th>
                  <th scope="col" className="py-3 px-3 text-right">
                    Year
                  </th>
                  <th scope="col" className="py-3 px-3 text-right">
                    Citations
                  </th>
                  <th scope="col" className="py-3 px-3">
                    Audit status
                  </th>
                  <th scope="col" className="py-3 pl-3">
                    Live replication
                  </th>
                </tr>
              </thead>
              <tbody>
                {pageItems.map((study) => (
                  <tr key={study.slug} className="dco-ledger-row align-top">
                    <td className="dco-mono-stat whitespace-nowrap py-4 pr-4 text-right text-sm text-dco-ink-quiet">
                      {`#${formatInteger(study.rank)}`}
                    </td>

                    <th scope="row" className="min-w-[280px] py-4 pr-4 font-normal">
                      <Link
                        href={`/studies/${study.slug}`}
                        prefetch={false}
                        className="block break-words text-base font-semibold leading-snug text-dco-ink-primary transition-colors hover:text-dco-sage-ink hover:underline hover:underline-offset-4"
                      >
                        {study.title}
                      </Link>
                      <p className="mt-1 text-xs text-dco-ink-subtitle">
                        {`${study.authors_short} · ${study.journal} · ${study.field}`}
                      </p>
                      <p className="mt-1.5 text-sm leading-relaxed text-dco-ink-quiet">
                        {study.core_claim_short}
                      </p>
                      <p className="dco-mono-stat mt-1 break-all text-xs text-dco-ink-subtitle">
                        {`DOI: ${study.doi}`}
                      </p>
                    </th>

                    <td className="dco-mono-stat whitespace-nowrap py-4 px-3 text-right text-sm text-dco-ink-primary">
                      {study.year}
                    </td>

                    <td className="whitespace-nowrap py-4 px-3 text-right">
                      <span className="dco-mono-stat block text-sm font-medium text-dco-ink-primary">
                        {formatInteger(study.citations_openalex)}
                      </span>
                      <span className="dco-mono-stat block text-xs text-dco-ink-subtitle">
                        {`${formatNumber(study.citation_velocity, { decimals: 1 })}/yr`}
                      </span>
                    </td>

                    <td className="py-4 px-3">
                      <StatusBadge auditStatus={study.audit_status} size="sm" />
                      <p className="mt-1.5 text-xs text-dco-ink-subtitle">
                        {study.flag_count > 0
                          ? `${formatInteger(study.flag_count)} ${study.flag_count === 1 ? "flag" : "flags"}`
                          : "No flags"}
                      </p>
                    </td>

                    <td className="py-4 pl-3">
                      {study.replication_slug && study.replication_verdict ? (
                        <Link
                          href={`/replications/${study.replication_slug}`}
                          prefetch={false}
                          className="inline-flex flex-col items-start gap-1 transition-opacity hover:opacity-85"
                        >
                          <StatusBadge
                            verdict={study.replication_verdict}
                            size="sm"
                          />
                          <span className="text-xs text-dco-sage-ink underline underline-offset-4">
                            View plate →
                          </span>
                        </Link>
                      ) : (
                        <span className="text-sm text-dco-ink-subtitle">
                          {EM_DASH}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Accessible 44x44px Pagination Navigation */}
          <nav
            aria-label="Studies ledger pagination"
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
    </div>
  );
}
