"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { TONE_TOKENS, r1, verdictToTone } from "@/components/charts";
import { StatusBadge } from "@/components/layout";
import {
  EM_DASH,
  formatInteger,
  formatSignedPercent,
  formatWithUnit,
} from "@/lib/format";
import {
  REPLICATION_VERDICTS,
  boundSearchInput,
  normalizeSearchText,
} from "@/lib/search";
import type {
  DataProvider,
  ReplicationScope,
  ReplicationSummary,
  ReplicationVerdict,
  SparklinePoint,
} from "@/lib/types";

export interface ReplicationsGalleryClientProps {
  readonly replications: readonly ReplicationSummary[];
}

const DATA_PROVIDERS: readonly DataProvider[] = [
  "FRED",
  "World Bank",
  "IMF",
  "BIS",
  "OWID",
  "Ken French",
  "Shiller",
  "JST Macrohistory",
] as const;

const REPLICATION_SCOPES: readonly ReplicationScope[] = [
  "Direct Macro/Financial Replication",
  "Aggregate Macro Structural Replication",
] as const;

const VERDICT_SHORT_LABELS: Readonly<Record<ReplicationVerdict, string>> = {
  Confirmed: "Confirmed",
  "Partially Confirmed / Attenuated": "Partial",
  "Regime Shifted / Evolved": "Regime Shifted",
  "Refuted / Reversed": "Refuted / Reversed",
  "Data Revised / Method Contested": "Data Revised",
};

interface GalleryFilters {
  readonly q: string;
  readonly verdict: ReplicationVerdict | "all";
  readonly theme: string;
  readonly provider: DataProvider | "all";
  readonly scope: ReplicationScope | "all";
}

const SEARCH_DEBOUNCE_MS = 180;
const PENDING_KEY_SETTLE_MS = 350;

interface DebouncedUrlSync {
  readonly query: string;
  readonly version: number;
}

const DEFAULT_FILTERS: GalleryFilters = {
  q: "",
  verdict: "all",
  theme: "all",
  provider: "all",
  scope: "all",
};

function parseValidatedParam<T extends string>(
  raw: string | null,
  allowed: readonly T[],
): T | "all" {
  if (!raw) {
    return "all";
  }
  const trimmed = raw.trim();
  const exact = allowed.find((item) => item === trimmed);
  if (exact) {
    return exact;
  }
  const lower = trimmed.toLowerCase();
  const ciMatch = allowed.find((item) => item.toLowerCase() === lower);
  return ciMatch ?? "all";
}

function serializeGalleryFilters(filters: GalleryFilters): string {
  const params = new URLSearchParams();
  const trimmedQ = boundSearchInput(filters.q.trim()).trim();
  if (trimmedQ.length > 0) {
    params.set("q", trimmedQ);
  }
  if (filters.verdict !== "all") {
    params.set("verdict", filters.verdict);
  }
  if (filters.theme !== "all") {
    params.set("theme", filters.theme);
  }
  if (filters.provider !== "all") {
    params.set("provider", filters.provider);
  }
  if (filters.scope !== "all") {
    params.set("scope", filters.scope);
  }
  return params.toString();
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

function renderVerdictBadge(verdict: ReplicationVerdict) {
  if (verdict === "Data Revised / Method Contested") {
    return <StatusBadge verdict={verdict} label="Data Revised" title={verdict} />;
  }
  return <StatusBadge verdict={verdict} />;
}

interface GallerySparklineProps {
  readonly points: readonly SparklinePoint[];
  readonly verdict: ReplicationVerdict;
}

/**
 * Lightweight inline SVG preview sparkline plotted evenly by point index
 * (so non-calendar x axes like REP-05 event offsets render cleanly).
 * Uses flat soft tints and crisp #2B2926 strokes — zero SVG filter primitives.
 */
function GallerySparkline({ points, verdict }: GallerySparklineProps) {
  const width = 112;
  const height = 36;
  const padX = 4;
  const padY = 4;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const validPoints = points.filter(
    (pt) => typeof pt.y === "number" && Number.isFinite(pt.y),
  );
  const toneToken = TONE_TOKENS[verdictToTone(verdict)];

  if (validPoints.length < 2) {
    return (
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width={width}
        height={height}
        aria-hidden="true"
        focusable="false"
        className="shrink-0"
      >
        <line
          x1={padX}
          y1={r1(height / 2)}
          x2={width - padX}
          y2={r1(height / 2)}
          stroke="#D8D6D0"
          strokeWidth="1"
          strokeDasharray="2 2"
        />
      </svg>
    );
  }

  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const pt of validPoints) {
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }

  const spanY = maxY - minY;
  const coords = validPoints.map((pt, idx) => {
    const x =
      padX + (idx / Math.max(validPoints.length - 1, 1)) * innerW;
    const normY = spanY > 1e-12 ? (pt.y - minY) / spanY : 0.5;
    const y = padY + (1 - normY) * innerH;
    return { x: r1(x), y: r1(y) };
  });

  const linePoints = coords.map((c) => `${c.x},${c.y}`).join(" ");
  const baselineY = r1(height - padY);
  const areaPoints = `${coords[0].x},${baselineY} ${linePoints} ${coords[coords.length - 1].x},${baselineY}`;
  const lastPoint = coords[coords.length - 1];

  const showZeroRule = minY < 0 && maxY > 0 && spanY > 1e-12;
  const zeroY = showZeroRule
    ? r1(padY + (1 - (0 - minY) / spanY) * innerH)
    : null;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      width={width}
      height={height}
      aria-hidden="true"
      focusable="false"
      className="shrink-0 overflow-visible"
    >
      <polygon points={areaPoints} fill={toneToken.tint} />
      {zeroY !== null ? (
        <line
          x1={padX}
          y1={zeroY}
          x2={width - padX}
          y2={zeroY}
          stroke="#D8D6D0"
          strokeWidth="0.75"
          strokeDasharray="2 2"
        />
      ) : null}
      <polyline
        points={linePoints}
        fill="none"
        stroke="#2B2926"
        strokeWidth="1.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx={lastPoint.x} cy={lastPoint.y} r="2.2" fill={toneToken.ink} />
    </svg>
  );
}

export function ReplicationsGalleryClient({
  replications,
}: ReplicationsGalleryClientProps) {
  const searchParams = useSearchParams();
  const router = useRouter();
  const pathname = usePathname() || "/replications";
  const debounceTimerRef = useRef<number | null>(null);
  const isNavigatingAwayRef = useRef<boolean>(false);

  const availableThemes = useMemo(() => {
    const seen = new Set<string>();
    const ordered: string[] = [];
    for (const rep of replications) {
      if (!seen.has(rep.theme)) {
        seen.add(rep.theme);
        ordered.push(rep.theme);
      }
    }
    return ordered;
  }, [replications]);

  const urlSearchKey = searchParams.toString();

  const urlFilters = useMemo<GalleryFilters>(() => {
    const rawQ = boundSearchInput(searchParams.get("q") ?? "");
    return {
      q: rawQ,
      verdict: parseValidatedParam(
        searchParams.get("verdict"),
        REPLICATION_VERDICTS,
      ),
      theme: parseValidatedParam(searchParams.get("theme"), availableThemes),
      provider: parseValidatedParam(
        searchParams.get("provider"),
        DATA_PROVIDERS,
      ),
      scope: parseValidatedParam(
        searchParams.get("scope"),
        REPLICATION_SCOPES,
      ),
    };
  }, [searchParams, availableThemes]);

  const [prevUrlSearchKey, setPrevUrlSearchKey] = useState(urlSearchKey);
  const [pendingPushedKeys, setPendingPushedKeys] = useState<readonly string[]>(
    [],
  );
  const [activeFilters, setActiveFilters] = useState<GalleryFilters>(urlFilters);
  const [debouncedSync, setDebouncedSync] = useState<DebouncedUrlSync | null>(
    null,
  );

  // React-Compiler-clean render-phase reconciliation when useSearchParams() changes.
  // - If urlSearchKey matches an in-flight self-pushed key in pendingPushedKeys,
  //   use lastIndexOf to consume it AND all superseded intermediate keys without
  //   clobbering active typing or trailing spaces.
  // - If serializeGalleryFilters(activeFilters) already matches urlSearchKey
  //   (e.g. a slow self-push landed after the settle window drained the queue, or
  //   the user typed trailing whitespace on the same trimmed query), keep
  //   activeFilters verbatim so trailing spaces are never stripped.
  // - Otherwise it is a genuine external navigation (Browser Back/Forward or
  //   QuickJump navigating to /replications?q=FRED%3AUNRATE): reconcile local
  //   filters from the URL and cancel any queued search debounce.
  if (prevUrlSearchKey !== urlSearchKey) {
    setPrevUrlSearchKey(urlSearchKey);
    const matchIndex = pendingPushedKeys.lastIndexOf(urlSearchKey);
    if (matchIndex !== -1) {
      setPendingPushedKeys(pendingPushedKeys.slice(matchIndex + 1));
    } else if (serializeGalleryFilters(activeFilters) === urlSearchKey) {
      setPendingPushedKeys([]);
      setDebouncedSync(null);
    } else {
      setPendingPushedKeys([]);
      setDebouncedSync(null);
      setActiveFilters(urlFilters);
    }
  }

  // Zero-ref bounded settle cleanup: if Next.js coalesces a rapid round-trip
  // (e.g. "" -> verdict -> "" or q=Phillips -> Reset -> "") into a no-op back to
  // the already-committed urlSearchKey, useSearchParams() will not emit a change.
  // Draining unconsumed pendingPushedKeys once in-flight transitions settle
  // ensures later external navigations are never swallowed by stranded ghost keys.
  useEffect(() => {
    if (
      pendingPushedKeys.length === 0 ||
      pendingPushedKeys[pendingPushedKeys.length - 1] !== urlSearchKey
    ) {
      return;
    }
    const timerId = window.setTimeout(() => {
      setPendingPushedKeys([]);
    }, PENDING_KEY_SETTLE_MS);
    return () => {
      window.clearTimeout(timerId);
    };
  }, [pendingPushedKeys, urlSearchKey]);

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
          setDebouncedSync(null);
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
    if (debouncedSync === null || isNavigatingAwayRef.current) {
      return;
    }
    const { query } = debouncedSync;
    const timerId = window.setTimeout(() => {
      debounceTimerRef.current = null;
      if (isNavigatingAwayRef.current) {
        return;
      }
      setPendingPushedKeys((prev) => {
        if (prev[prev.length - 1] === query) {
          return prev;
        }
        return [...prev.slice(-15), query];
      });
      setDebouncedSync(null);
      const target = query ? `${pathname}?${query}` : pathname;
      router.replace(target, { scroll: false });
    }, SEARCH_DEBOUNCE_MS);
    debounceTimerRef.current = timerId;

    return () => {
      window.clearTimeout(timerId);
      if (debounceTimerRef.current === timerId) {
        debounceTimerRef.current = null;
      }
    };
  }, [debouncedSync, pathname, router]);

  const deferredQuery = useDeferredValue(activeFilters.q);

  const indexedReplications = useMemo(() => {
    return replications.map((rep) => ({
      rep,
      searchBlob: normalizeSearchText(
        [
          rep.id,
          rep.slug,
          rep.title,
          rep.paper_title,
          rep.paper_authors,
          String(rep.paper_year),
          rep.paper_doi,
          rep.theme,
          rep.verdict,
          rep.headline_takeaway,
          rep.replication_scope,
          ...rep.providers,
          ...rep.series_ids,
        ].join(" "),
      ),
    }));
  }, [replications]);

  const verdictCounts = useMemo(() => {
    const counts = new Map<ReplicationVerdict, number>();
    for (const v of REPLICATION_VERDICTS) {
      counts.set(v, 0);
    }
    for (const rep of replications) {
      counts.set(rep.verdict, (counts.get(rep.verdict) ?? 0) + 1);
    }
    return counts;
  }, [replications]);

  const filteredReplications = useMemo(() => {
    const tokens = normalizeSearchText(deferredQuery)
      .split(/\s+/)
      .filter(Boolean);

    const results: ReplicationSummary[] = [];
    for (const entry of indexedReplications) {
      const { rep, searchBlob } = entry;
      if (
        activeFilters.verdict !== "all" &&
        rep.verdict !== activeFilters.verdict
      ) {
        continue;
      }
      if (activeFilters.theme !== "all" && rep.theme !== activeFilters.theme) {
        continue;
      }
      if (
        activeFilters.provider !== "all" &&
        !rep.providers.includes(activeFilters.provider)
      ) {
        continue;
      }
      if (
        activeFilters.scope !== "all" &&
        rep.replication_scope !== activeFilters.scope
      ) {
        continue;
      }
      if (tokens.length > 0 && !tokens.every((tok) => searchBlob.includes(tok))) {
        continue;
      }
      results.push(rep);
    }
    return results;
  }, [
    indexedReplications,
    deferredQuery,
    activeFilters.verdict,
    activeFilters.theme,
    activeFilters.provider,
    activeFilters.scope,
  ]);

  const pushImmediateFilters = (next: GalleryFilters) => {
    isNavigatingAwayRef.current = false;
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    setDebouncedSync(null);
    setActiveFilters(next);
    const nextQuery = serializeGalleryFilters(next);
    setPendingPushedKeys((prev) => {
      const lastExpected = prev[prev.length - 1] ?? urlSearchKey;
      if (nextQuery === lastExpected) {
        return prev;
      }
      return [...prev.slice(-15), nextQuery];
    });
    const target = nextQuery ? `${pathname}?${nextQuery}` : pathname;
    router.replace(target, { scroll: false });
  };

  const applyFilterPatch = (patch: Partial<GalleryFilters>) => {
    pushImmediateFilters({
      ...activeFilters,
      ...patch,
    });
  };

  const handleSearchChange = (rawValue: string) => {
    isNavigatingAwayRef.current = false;
    const nextQ = boundSearchInput(rawValue);
    const next: GalleryFilters = {
      ...activeFilters,
      q: nextQ,
    };
    setActiveFilters(next);

    const nextQuery = serializeGalleryFilters(next);
    const lastExpected =
      pendingPushedKeys[pendingPushedKeys.length - 1] ?? urlSearchKey;
    if (
      nextQuery === lastExpected ||
      (pendingPushedKeys.length === 0 &&
        nextQuery === serializeGalleryFilters(urlFilters))
    ) {
      setDebouncedSync(null);
      return;
    }
    setDebouncedSync((prev) => ({
      query: nextQuery,
      version: (prev?.version ?? 0) + 1,
    }));
  };

  const resetAllFilters = () => {
    pushImmediateFilters(DEFAULT_FILTERS);
  };

  const hasActiveFilters =
    activeFilters.q.trim().length > 0 ||
    activeFilters.verdict !== "all" ||
    activeFilters.theme !== "all" ||
    activeFilters.provider !== "all" ||
    activeFilters.scope !== "all";

  const activeFilterChips: {
    readonly key: string;
    readonly label: string;
    readonly patch: Partial<GalleryFilters>;
  }[] = [];

  if (activeFilters.q.trim().length > 0) {
    activeFilterChips.push({
      key: "q",
      label: `Query: “${activeFilters.q.trim()}”`,
      patch: { q: "" },
    });
  }
  if (activeFilters.verdict !== "all") {
    activeFilterChips.push({
      key: "verdict",
      label: `Verdict: ${VERDICT_SHORT_LABELS[activeFilters.verdict]}`,
      patch: { verdict: "all" },
    });
  }
  if (activeFilters.theme !== "all") {
    activeFilterChips.push({
      key: "theme",
      label: `Theme: ${activeFilters.theme}`,
      patch: { theme: "all" },
    });
  }
  if (activeFilters.provider !== "all") {
    activeFilterChips.push({
      key: "provider",
      label: `Provider: ${activeFilters.provider}`,
      patch: { provider: "all" },
    });
  }
  if (activeFilters.scope !== "all") {
    activeFilterChips.push({
      key: "scope",
      label: `Scope: ${activeFilters.scope}`,
      patch: { scope: "all" },
    });
  }

  return (
    <section
      aria-labelledby="replications-gallery-heading"
      className="mt-10 min-w-0"
    >
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <p className="dco-kicker">Replication ledger</p>
          <h2
            id="replications-gallery-heading"
            className="mt-1 font-serif text-[clamp(1.375rem,1.15rem+0.9vw,1.875rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
          >
            Browse all seventy live empirical replications
          </h2>
        </div>
      </div>

      {/* Verdict quick-selection hairline bar */}
      <div
        role="group"
        aria-label="Select by empirical verdict"
        className="flex flex-wrap items-center gap-2 border-t border-dco-gridline py-4"
      >
        <button
          type="button"
          onClick={() => applyFilterPatch({ verdict: "all" })}
          aria-pressed={activeFilters.verdict === "all"}
          className={`min-h-[44px] lg:min-h-[36px] cursor-pointer rounded-xs border px-3 py-1.5 text-sm transition-colors focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2 ${
            activeFilters.verdict === "all"
              ? "border-dco-ink-primary bg-dco-stone-soft font-medium text-dco-ink-primary"
              : "border-dco-gridline bg-dco-canvas text-dco-ink-quiet hover:bg-dco-paper"
          }`}
        >
          All verdicts{" "}
          <span className="dco-mono-stat ml-1 text-xs">
            ({formatInteger(replications.length)})
          </span>
        </button>

        {REPLICATION_VERDICTS.map((verdict) => {
          const isSelected = activeFilters.verdict === verdict;
          const count = verdictCounts.get(verdict) ?? 0;
          return (
            <button
              key={verdict}
              type="button"
              onClick={() =>
                applyFilterPatch({
                  verdict: isSelected ? "all" : verdict,
                })
              }
              aria-pressed={isSelected}
              className={`min-h-[44px] lg:min-h-[36px] cursor-pointer rounded-xs border px-3 py-1.5 text-sm transition-colors focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2 ${
                isSelected
                  ? "border-dco-ink-primary bg-dco-stone-soft font-medium text-dco-ink-primary"
                  : "border-dco-gridline bg-dco-canvas text-dco-ink-quiet hover:bg-dco-paper"
              }`}
            >
              {VERDICT_SHORT_LABELS[verdict]}{" "}
              <span className="dco-mono-stat ml-1 text-xs">
                ({formatInteger(count)})
              </span>
            </button>
          );
        })}
      </div>

      {/* Faceted controls: Search, Theme, Provider, Scope */}
      <div className="grid grid-cols-1 gap-4 border-y border-dco-gridline bg-dco-paper px-4 py-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="flex min-w-0 flex-col gap-1.5">
          <label
            htmlFor="replications-search-input"
            className="dco-kicker text-[0.75rem]"
          >
            Search study, author or series ID
          </label>
          <input
            id="replications-search-input"
            type="search"
            maxLength={200}
            value={activeFilters.q}
            onChange={(event) => handleSearchChange(event.target.value)}
            placeholder="e.g. Phillips, FRED:UNRATE, REP-19"
            className="min-h-[44px] w-full max-w-full rounded-xs border border-dco-control-border bg-dco-canvas px-3 py-2 text-base text-dco-ink-primary placeholder:text-dco-ink-subtitle focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          />
        </div>

        <div className="flex min-w-0 flex-col gap-1.5">
          <label
            htmlFor="replications-theme-select"
            className="dco-kicker text-[0.75rem]"
          >
            Macroeconomic theme
          </label>
          <select
            id="replications-theme-select"
            value={activeFilters.theme}
            onChange={(event) =>
              applyFilterPatch({ theme: event.target.value })
            }
            className="min-h-[44px] w-full max-w-full rounded-xs border border-dco-control-border bg-dco-canvas px-3 py-2 text-base text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            <option value="all">
              All {formatInteger(availableThemes.length)} themes
            </option>
            {availableThemes.map((theme) => (
              <option key={theme} value={theme}>
                {theme}
              </option>
            ))}
          </select>
        </div>

        <div className="flex min-w-0 flex-col gap-1.5">
          <label
            htmlFor="replications-provider-select"
            className="dco-kicker text-[0.75rem]"
          >
            Data provider
          </label>
          <select
            id="replications-provider-select"
            value={activeFilters.provider}
            onChange={(event) =>
              applyFilterPatch({
                provider: parseValidatedParam(
                  event.target.value,
                  DATA_PROVIDERS,
                ),
              })
            }
            className="min-h-[44px] w-full max-w-full rounded-xs border border-dco-control-border bg-dco-canvas px-3 py-2 text-base text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            <option value="all">All 8 data providers</option>
            {DATA_PROVIDERS.map((provider) => (
              <option key={provider} value={provider}>
                {provider}
              </option>
            ))}
          </select>
        </div>

        <div className="flex min-w-0 flex-col gap-1.5">
          <label
            htmlFor="replications-scope-select"
            className="dco-kicker text-[0.75rem]"
          >
            Replication scope
          </label>
          <select
            id="replications-scope-select"
            value={activeFilters.scope}
            onChange={(event) =>
              applyFilterPatch({
                scope: parseValidatedParam(
                  event.target.value,
                  REPLICATION_SCOPES,
                ),
              })
            }
            className="min-h-[44px] w-full max-w-full rounded-xs border border-dco-control-border bg-dco-canvas px-3 py-2 text-base text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            <option value="all">Both replication scopes</option>
            {REPLICATION_SCOPES.map((scope) => (
              <option key={scope} value={scope}>
                {scope}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Live accessible count & active filter reset bar */}
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-3 border-b border-dco-gridline py-3">
        <p
          aria-live="polite"
          aria-atomic="true"
          className="text-sm text-dco-ink-quiet dco-num"
        >
          Showing{" "}
          <strong className="font-semibold text-dco-ink-primary">
            {formatInteger(filteredReplications.length)}
          </strong>{" "}
          of {formatInteger(replications.length)} flagship replications
        </p>

        {hasActiveFilters ? (
          <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
            {activeFilterChips.map((chip) => (
              <button
                key={chip.key}
                type="button"
                onClick={() => applyFilterPatch(chip.patch)}
                aria-label={`Remove ${chip.label}`}
                title={chip.label}
                className="inline-flex min-h-[44px] min-w-[44px] max-w-full cursor-pointer items-center gap-1.5 rounded-xs border border-dco-gridline bg-dco-paper px-2.5 py-1 text-xs text-dco-ink-contour transition-colors hover:border-dco-ink-contour focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2 lg:min-h-[36px]"
              >
                <span className="min-w-0 max-w-[24ch] truncate sm:max-w-[36ch]">
                  {chip.label}
                </span>
                <span aria-hidden="true" className="shrink-0">
                  ×
                </span>
              </button>
            ))}
            <button
              type="button"
              onClick={resetAllFilters}
              className="min-h-[44px] min-w-[44px] lg:min-h-[36px] cursor-pointer px-2 py-1 text-sm font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            >
              Reset all filters
            </button>
          </div>
        ) : null}
      </div>

      {/* Empty State or Scannable Broadsheet Gallery Ledger */}
      {filteredReplications.length === 0 ? (
        <div
          role="status"
          className="min-w-0 max-w-full border-b border-dco-gridline bg-dco-paper px-6 py-12 text-center"
        >
          <p className="font-serif text-xl font-semibold text-dco-ink-primary">
            No replications match the current selection
          </p>
          <p className="mx-auto mt-2 max-w-prose break-words [overflow-wrap:anywhere] text-base text-dco-ink-quiet">
            Active criteria:{" "}
            {activeFilterChips.map((c) => c.label).join(" · ") ||
              "custom query"}
            . Clear one or more selections to inspect all{" "}
            {formatInteger(replications.length)} flagship replications.
          </p>
          <div className="mt-5">
            <button
              type="button"
              onClick={resetAllFilters}
              className="dco-btn-secondary cursor-pointer"
            >
              Reset all filters
            </button>
          </div>
        </div>
      ) : (
        <ol className="divide-y divide-dco-gridline border-b border-dco-gridline">
          {filteredReplications.map((rep) => {
            const isAggregate =
              rep.replication_scope ===
              "Aggregate Macro Structural Replication";
            return (
              <li
                key={rep.slug}
                className="dco-ledger-row py-5 transition-colors"
              >
                <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-start">
                  {/* Editorial narrative & provenance column */}
                  <div className="min-w-0 space-y-2">
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                      <span className="dco-mono-stat text-xs font-medium text-dco-ink-quiet">
                        {rep.id}
                      </span>
                      <span className="dco-kicker text-[0.75rem]">
                        {rep.theme}
                      </span>
                      {renderVerdictBadge(rep.verdict)}
                      {isAggregate ? (
                        <StatusBadge
                          variant="structural"
                          label="Structural Scope"
                          title={rep.replication_scope}
                        />
                      ) : null}
                    </div>

                    <h3 className="font-serif text-[clamp(1.2rem,1.08rem+0.4vw,1.45rem)] font-semibold leading-[1.2] tracking-[-0.015em] text-dco-ink-primary">
                      <Link
                        href={`/replications/${rep.slug}`}
                        prefetch={false}
                        className="underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-sage-ink hover:decoration-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                      >
                        {rep.headline_takeaway}
                      </Link>
                    </h3>

                    <p className="text-[0.975rem] leading-[1.45] text-dco-ink-contour">
                      <span className="font-medium">{rep.title}</span>
                      {" — "}
                      <span className="text-dco-ink-quiet">
                        {rep.paper_authors} ({rep.paper_year}), “
                        {rep.paper_title}”
                      </span>
                    </p>

                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-1 text-xs text-dco-ink-subtitle">
                      <span className="dco-mono-stat">
                        {rep.providers.join(" · ")}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{rep.metric_name}</span>
                    </div>
                  </div>

                  {/* Sparkline, Original vs Modern figures & direct links */}
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center lg:flex-col lg:items-end xl:flex-row xl:items-center xl:gap-6">
                    <div className="flex flex-wrap items-center gap-4">
                      <GallerySparkline
                        points={rep.sparkline}
                        verdict={rep.verdict}
                      />

                      <dl className="grid min-w-0 grid-cols-2 gap-x-4 gap-y-0.5 text-right sm:gap-x-5">
                        <div>
                          <dt className="text-[0.72rem] uppercase tracking-[0.08em] text-dco-ink-subtitle">
                            Original ({rep.original_window})
                          </dt>
                          <dd className="dco-mono-stat text-sm font-medium text-dco-ink-contour">
                            {formatWithUnit(
                              rep.original_estimate,
                              rep.metric_unit,
                            )}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[0.72rem] uppercase tracking-[0.08em] text-dco-ink-subtitle">
                            Modern ({rep.modern_window})
                          </dt>
                          <dd className="dco-mono-stat text-sm font-semibold text-dco-ink-primary">
                            {formatWithUnit(
                              rep.modern_estimate,
                              rep.metric_unit,
                            )}
                          </dd>
                        </div>
                        <div className="col-span-2 pt-0.5 text-right text-xs text-dco-ink-quiet">
                          Delta:{" "}
                          <span className="dco-mono-stat">
                            {rep.delta_pct === null
                              ? EM_DASH
                              : formatSignedPercent(rep.delta_pct)}
                          </span>
                        </div>
                      </dl>
                    </div>

                    <div className="flex flex-wrap items-center gap-3 sm:justify-end">
                      <Link
                        href={`/replications/${rep.slug}`}
                        prefetch={false}
                        className="inline-flex min-h-[44px] lg:min-h-[34px] items-center text-sm font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                      >
                        Inspect plate →
                      </Link>
                      {rep.paper_slug ? (
                        <Link
                          href={`/studies/${rep.paper_slug}`}
                          prefetch={false}
                          className="inline-flex min-h-[44px] lg:min-h-[34px] items-center text-sm text-dco-ink-quiet underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-ink-primary hover:decoration-dco-ink-contour focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                        >
                          Study dossier
                        </Link>
                      ) : null}
                    </div>
                  </div>
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
