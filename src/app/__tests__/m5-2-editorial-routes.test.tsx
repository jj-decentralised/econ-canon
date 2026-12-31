import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  useSyncExternalStore,
  type AnchorHTMLAttributes,
  type ReactNode,
} from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resetQuickJumpHydratorCache } from "@/app/_components/QuickJumpHydratorClient";
import {
  ReplicationPlateCard,
  replicationSpecToScatterProps,
} from "@/app/_components/ReplicationPlateCard";
import { ReplicationsGalleryClient } from "@/app/_components/ReplicationsGalleryClient";
import EvolutionPage from "@/app/evolution/page";
import MethodologyPage from "@/app/methodology/page";
import ReplicationsPage from "@/app/replications/page";
import ReplicationDetailPage, {
  generateMetadata as generateReplicationMetadata,
  generateStaticParams as generateReplicationStaticParams,
} from "@/app/replications/[slug]/page";
import { QuickJumpProvider, useQuickJump } from "@/components/layout";
import {
  getAuditSummary,
  getDownloadManifest,
  getEvolutionData,
  getReplicationBySlug,
  getReplicationsIndex,
  getStudiesIndex,
} from "@/lib/data";
import { formatBytes, formatInteger } from "@/lib/format";
import type {
  ReplicationDetail,
  ReplicationSummary,
  StudyIndexItem,
} from "@/lib/types";

class NotFoundSentinelError extends Error {
  constructor() {
    super("NEXT_NOT_FOUND");
    this.name = "NotFoundSentinelError";
  }
}

const mockRouterReplace = vi.fn();
const mockRouterPush = vi.fn();
let mockPathname = "/replications";
let mockSearchParamsString = "";

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    replace: mockRouterReplace,
    push: mockRouterPush,
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => mockPathname,
  useSearchParams: () => new URLSearchParams(mockSearchParamsString),
  notFound: () => {
    throw new NotFoundSentinelError();
  },
}));

vi.mock("next/link", () => ({
  default: ({
    href,
    children,
    prefetch: _prefetch,
    ...rest
  }: Omit<AnchorHTMLAttributes<HTMLAnchorElement>, "href"> & {
    href: string | { pathname?: string };
    children?: ReactNode;
    prefetch?: boolean | null;
  }) => {
    void _prefetch;
    const resolvedHref =
      typeof href === "string" ? href : (href.pathname ?? "");
    return (
      <a href={resolvedHref} {...rest}>
        {children}
      </a>
    );
  },
}));

const GEOMETRY_ATTRS = [
  "d",
  "x",
  "y",
  "x1",
  "y1",
  "x2",
  "y2",
  "cx",
  "cy",
  "r",
  "width",
  "height",
  "points",
] as const;

const URL_REF_ATTRS = [
  "filter",
  "marker-end",
  "marker-start",
  "clip-path",
] as const;

function assertSvgIntegrity(container: HTMLElement): void {
  const svgs = Array.from(container.querySelectorAll("svg"));
  expect(svgs.length).toBeGreaterThan(0);

  const globalDefsIds = new Set<string>();

  for (const svg of svgs) {
    const localIds = new Set<string>();
    const defsWithId = Array.from(svg.querySelectorAll("defs [id]"));
    for (const defEl of defsWithId) {
      const id = defEl.getAttribute("id");
      expect(id).toBeTruthy();
      if (id) {
        expect(globalDefsIds.has(id)).toBe(false);
        globalDefsIds.add(id);
        localIds.add(id);
      }
    }

    const shapes = Array.from(
      svg.querySelectorAll(
        "path, rect, circle, ellipse, line, polyline, polygon, text, g",
      ),
    );
    for (const shape of shapes) {
      for (const attr of GEOMETRY_ATTRS) {
        const val = shape.getAttribute(attr);
        if (val !== null) {
          expect(val).not.toMatch(/NaN|Infinity|undefined/);
        }
      }
      for (const refAttr of URL_REF_ATTRS) {
        const val = shape.getAttribute(refAttr);
        if (val && val.startsWith("url(#")) {
          const refId = val.slice(5, -1);
          expect(localIds.has(refId)).toBe(true);
        }
      }
    }
  }
}

function readBlobAsText(blob: Blob): Promise<string> {
  if (typeof blob.text === "function") {
    return blob.text();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error);
    reader.readAsText(blob);
  });
}

function assertZeroEllipsisSvgLabels(container: HTMLElement): void {
  const plateSvgs = Array.from(
    container.querySelectorAll('figure[data-dco-plate="true"] svg[role="img"]'),
  );
  expect(plateSvgs.length).toBeGreaterThan(0);
  for (const svg of plateSvgs) {
    const texts = Array.from(svg.querySelectorAll("text"));
    for (const txt of texts) {
      expect(txt.textContent ?? "").not.toContain("\u2026");
    }
  }
}

function QuickJumpStoreProbe(): ReactNode {
  const { store } = useQuickJump();
  const snap = useSyncExternalStore(
    store.subscribe,
    store.getSnapshot,
    store.getServerSnapshot,
  );
  const studyCount = Array.isArray(snap.studies)
    ? snap.studies.length
    : snap.studies && "entries" in snap.studies
      ? snap.studies.entries.length
      : 0;
  const repCount = Array.isArray(snap.replications)
    ? snap.replications.length
    : 0;

  return (
    <div data-testid="qj-probe">
      <span data-testid="qj-studies-count">{studyCount}</span>
      <span data-testid="qj-reps-count">{repCount}</span>
    </div>
  );
}

function createLiveQuickJumpFetchMock(
  studies: readonly StudyIndexItem[],
  replications: readonly ReplicationSummary[],
) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("corpus-1000.json")) {
      return new Response(JSON.stringify(studies), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("replications-70.json")) {
      return new Response(JSON.stringify(replications), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response("Not Found", { status: 404 });
  });
}

describe("Milestone M5.2 Editorial Routes — Live Data Verification", () => {
  beforeEach(() => {
    mockRouterReplace.mockReset();
    mockRouterPush.mockReset();
    mockPathname = "/replications";
    mockSearchParamsString = "";
    resetQuickJumpHydratorCache();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("[]", { status: 503 })),
    );
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    resetQuickJumpHydratorCache();
  });

  describe("/replications gallery & interactive filters", () => {
    it("renders all 70 real replications, verdict breakdown chart, flat-tint sparklines without feTurbulence, and unique SVG defs IDs", async () => {
      const jsx = await ReplicationsPage();
      const { container } = render(
        <QuickJumpProvider>{jsx}</QuickJumpProvider>,
      );

      expect(
        screen.getByRole("heading", {
          level: 1,
          name: /Seventy canonical findings re-estimated on live data/i,
        }),
      ).toBeInTheDocument();

      const liveCount = screen.getByText(/Showing/i).closest("p");
      expect(liveCount).toHaveTextContent("Showing 70 of 70 flagship replications");

      // Verdict breakdown bar chart rendered with all 5 verdicts
      const figures = container.querySelectorAll('figure[data-dco-plate="true"]');
      expect(figures.length).toBeGreaterThanOrEqual(1);
      expect(container.textContent).toContain("Data Revised");

      // Lightweight gallery sparklines must contain ZERO feTurbulence filters
      const list = screen.getByRole("list");
      const sparklineSvgs = list.querySelectorAll("svg");
      expect(sparklineSvgs.length).toBe(70);
      for (const svg of sparklineSvgs) {
        expect(svg.querySelector("feTurbulence")).toBeNull();
      }

      assertSvgIntegrity(container);
    });

    it("filters by verdict, theme, provider, scope, and supports empty state + 1-click Reset all filters", async () => {
      const user = userEvent.setup();
      const replications = await getReplicationsIndex();
      expect(replications.length).toBe(70);

      render(<ReplicationsGalleryClient replications={replications} />);

      // Filter by Refuted / Reversed verdict -> 10 replications
      await user.click(
        screen.getByRole("button", { name: /Refuted \/ Reversed/i }),
      );
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 10 of 70 flagship replications");

      // Reset via Reset all filters button
      await user.click(
        screen.getByRole("button", { name: /Reset all filters/i }),
      );
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 70 of 70 flagship replications");

      // Filter by theme -> Fiscal Policy & Sovereign Debt (7 studies)
      await user.selectOptions(
        screen.getByLabelText(/Macroeconomic theme/i),
        "Fiscal Policy & Sovereign Debt",
      );
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 7 of 70 flagship replications");

      // Filter by provider -> Ken French (reset theme first -> 4 studies)
      await user.selectOptions(
        screen.getByLabelText(/Macroeconomic theme/i),
        "all",
      );
      await user.selectOptions(
        screen.getByLabelText(/Data provider/i),
        "Ken French",
      );
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 4 of 70 flagship replications");

      // Filter by scope -> Aggregate Macro Structural Replication (11 studies)
      await user.selectOptions(screen.getByLabelText(/Data provider/i), "all");
      await user.selectOptions(
        screen.getByLabelText(/Replication scope/i),
        "Aggregate Macro Structural Replication",
      );
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 11 of 70 flagship replications");

      // Unmatched search triggers empty state + Reset all filters restores 70
      const searchInput = screen.getByLabelText(
        /Search study, author or series ID/i,
      );
      await user.type(searchInput, "zzz-no-such-replication-xyz");
      const emptyStatus = screen.getByRole("status");
      expect(
        within(emptyStatus).getByText(
          /No replications match the current selection/i,
        ),
      ).toBeInTheDocument();
      expect(
        within(emptyStatus).getByText(/zzz-no-such-replication-xyz/i),
      ).toBeInTheDocument();

      const resetButtons = screen.getAllByRole("button", {
        name: /Reset all filters/i,
      });
      await user.click(resetButtons[resetButtons.length - 1]);
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 70 of 70 flagship replications");
    });

    it("honours QuickJump ?q=FRED%3AUNRATE URL query contract by matching series_ids", async () => {
      mockSearchParamsString = "q=FRED%3AUNRATE";
      const replications = await getReplicationsIndex();
      const expectedCount = replications.filter((r) =>
        r.series_ids.some((id) => id.toLowerCase().includes("fred:unrate")),
      ).length;
      expect(expectedCount).toBeGreaterThan(0);

      render(<ReplicationsGalleryClient replications={replications} />);

      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent(`Showing ${expectedCount} of 70 flagship replications`);
      expect(
        screen.getByLabelText(/Search study, author or series ID/i),
      ).toHaveValue("FRED:UNRATE");
    });

    it("gracefully coerces invalid URL filter parameters back to all 70 replications", async () => {
      mockSearchParamsString =
        "verdict=InvalidVerdict&theme=UnknownTheme&provider=UnknownFeed&scope=InvalidScope";
      const replications = await getReplicationsIndex();

      render(<ReplicationsGalleryClient replications={replications} />);

      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 70 of 70 flagship replications");
    });

    it("debounces search URL sync by 180ms, preserves active typing and trailing spaces across async router.replace commits, reconciles external URL changes, and cancels pending timers on reset", async () => {
      const replications = await getReplicationsIndex();
      vi.useFakeTimers();

      try {
        const { rerender } = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const searchInput = screen.getByLabelText(
          /Search study, author or series ID/i,
        );

        // 1. Typing updates input and filtered count immediately without firing router.replace before 180ms
        fireEvent.change(searchInput, { target: { value: "Phillips" } });
        expect(searchInput).toHaveValue("Phillips");
        expect(mockRouterReplace).not.toHaveBeenCalled();

        // Active filter chips and inline Reset button carry >= 44x44px mobile touch classes
        const queryChip = screen.getByRole("button", { name: /Query: “Phillips”/i });
        expect(queryChip.className).toContain("min-h-[44px]");
        expect(queryChip.className).toContain("min-w-[44px]");
        const inlineResetBtn = screen.getByRole("button", {
          name: /Reset all filters/i,
        });
        expect(inlineResetBtn.className).toContain("min-h-[44px]");
        expect(inlineResetBtn.className).toContain("min-w-[44px]");

        act(() => {
          vi.advanceTimersByTime(179);
        });
        expect(mockRouterReplace).not.toHaveBeenCalled();

        act(() => {
          vi.advanceTimersByTime(1);
        });
        expect(mockRouterReplace).toHaveBeenCalledTimes(1);
        expect(mockRouterReplace).toHaveBeenLastCalledWith(
          "/replications?q=Phillips",
          { scroll: false },
        );

        // 2. User types a trailing space while q=Phillips is still in flight; stale async commit must NOT eat trailing space
        fireEvent.change(searchInput, { target: { value: "Phillips " } });
        expect(searchInput).toHaveValue("Phillips ");

        mockSearchParamsString = "q=Phillips";
        rerender(<ReplicationsGalleryClient replications={replications} />);
        expect(searchInput).toHaveValue("Phillips ");

        // 3. User finishes typing "Phillips curve"; advancing 180ms pushes updated URL
        fireEvent.change(searchInput, { target: { value: "Phillips curve" } });
        expect(searchInput).toHaveValue("Phillips curve");

        act(() => {
          vi.advanceTimersByTime(180);
        });
        expect(mockRouterReplace).toHaveBeenCalledTimes(2);
        expect(mockRouterReplace).toHaveBeenLastCalledWith(
          "/replications?q=Phillips+curve",
          { scroll: false },
        );

        // Async commit of self-pushed "q=Phillips+curve" settles cleanly
        mockSearchParamsString = "q=Phillips+curve";
        rerender(<ReplicationsGalleryClient replications={replications} />);
        expect(searchInput).toHaveValue("Phillips curve");

        // 4. Genuine external navigation (QuickJump ?q=FRED%3AUNRATE & Browser Back) reconciles cleanly
        mockSearchParamsString = "q=FRED%3AUNRATE";
        rerender(<ReplicationsGalleryClient replications={replications} />);
        expect(searchInput).toHaveValue("FRED:UNRATE");

        mockSearchParamsString = "q=Phillips";
        rerender(<ReplicationsGalleryClient replications={replications} />);
        expect(searchInput).toHaveValue("Phillips");

        // 5. Pending debounced typing is cancelled immediately by Reset all filters
        mockRouterReplace.mockClear();
        fireEvent.change(searchInput, { target: { value: "zzz" } });
        expect(mockRouterReplace).not.toHaveBeenCalled();

        fireEvent.click(
          screen.getAllByRole("button", { name: /Reset all filters/i })[0],
        );
        expect(mockRouterReplace).toHaveBeenCalledTimes(1);
        expect(mockRouterReplace).toHaveBeenLastCalledWith("/replications", {
          scroll: false,
        });
        expect(searchInput).toHaveValue("");

        act(() => {
          vi.advanceTimersByTime(300);
        });
        // Stale "zzz" timer must NEVER fire after Reset
        expect(mockRouterReplace).toHaveBeenCalledTimes(1);
      } finally {
        vi.useRealTimers();
      }
    });

    it("drains pendingPushedKeys cleanly across coalesced round-trip facet toggles (Probe 6A), duplicate coalesced commits (Probe 6B), debounced search + reset round-trips (Probe 6C), and slow self-commits with trailing spaces", async () => {
      const replications = await getReplicationsIndex();
      vi.useFakeTimers();

      try {
        // --- Probe 6A: Coalesced round-trip facet toggle ("" -> Refuted -> "" no-op) ---
        mockSearchParamsString = "";
        const { rerender, unmount } = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const refutedBtnA = screen.getByRole("button", {
          name: /Refuted \/ Reversed/i,
        });

        // Push #1 ("verdict=Refuted+%2F+Reversed") -> Push #2 ("") before Push #1 commits
        fireEvent.click(refutedBtnA);
        expect(refutedBtnA).toHaveAttribute("aria-pressed", "true");
        fireEvent.click(refutedBtnA);
        expect(refutedBtnA).toHaveAttribute("aria-pressed", "false");

        // Next.js coalesces Push #1 + Push #2 into a no-op (urlSearchKey remains "");
        // after settle window (350ms), pendingPushedKeys drains back to []
        act(() => {
          vi.advanceTimersByTime(350);
        });

        // Subsequent external navigation (QuickJump / Back) to ?verdict=Refuted+%2F+Reversed must apply
        mockSearchParamsString = "verdict=Refuted+%2F+Reversed";
        rerender(<ReplicationsGalleryClient replications={replications} />);
        expect(refutedBtnA).toHaveAttribute("aria-pressed", "true");
        expect(
          screen.getByText(/of 70 flagship replications/i),
        ).toHaveTextContent("Showing 10 of 70 flagship replications");
        unmount();

        // --- Probe 6B: Duplicate queued keys (Confirmed -> Refuted -> Confirmed) coalescing to Push #3 ---
        mockSearchParamsString = "";
        mockRouterReplace.mockClear();
        const probe6B = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const confirmedBtnB = screen.getByRole("button", {
          name: /^Confirmed\b/i,
        });
        const refutedBtnB = screen.getByRole("button", {
          name: /Refuted \/ Reversed/i,
        });

        fireEvent.click(confirmedBtnB);
        fireEvent.click(refutedBtnB);
        fireEvent.click(confirmedBtnB);
        expect(confirmedBtnB).toHaveAttribute("aria-pressed", "true");
        expect(refutedBtnB).toHaveAttribute("aria-pressed", "false");

        // Next.js coalesces Push #1 & #2 and commits Push #3 directly;
        // lastIndexOf drains superseded intermediate "verdict=Refuted+%2F+Reversed" immediately (0ms)
        mockSearchParamsString = "verdict=Confirmed";
        probe6B.rerender(
          <ReplicationsGalleryClient replications={replications} />,
        );
        expect(confirmedBtnB).toHaveAttribute("aria-pressed", "true");

        // Immediately (0ms, no timer advance) navigate externally to ?verdict=Refuted+%2F+Reversed
        mockSearchParamsString = "verdict=Refuted+%2F+Reversed";
        probe6B.rerender(
          <ReplicationsGalleryClient replications={replications} />,
        );
        expect(refutedBtnB).toHaveAttribute("aria-pressed", "true");
        expect(confirmedBtnB).toHaveAttribute("aria-pressed", "false");
        expect(
          screen.getByText(/of 70 flagship replications/i),
        ).toHaveTextContent("Showing 10 of 70 flagship replications");
        probe6B.unmount();

        // --- Probe 6C: Debounced search (q=Phillips) -> Reset ("") before commit (coalesced no-op) ---
        mockSearchParamsString = "";
        mockRouterReplace.mockClear();
        const probe6C = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const searchInputC = screen.getByLabelText(
          /Search study, author or series ID/i,
        );

        fireEvent.change(searchInputC, { target: { value: "Phillips" } });
        act(() => {
          vi.advanceTimersByTime(180);
        });
        expect(mockRouterReplace).toHaveBeenLastCalledWith(
          "/replications?q=Phillips",
          { scroll: false },
        );

        // Before Push #1 commits, click Reset all filters (Push #2: "")
        fireEvent.click(
          screen.getAllByRole("button", { name: /Reset all filters/i })[0],
        );
        expect(searchInputC).toHaveValue("");
        expect(mockRouterReplace).toHaveBeenLastCalledWith("/replications", {
          scroll: false,
        });

        // Next.js coalesces Push #1 + Push #2 into a no-op (urlSearchKey remains "");
        // after settle window (350ms), external QuickJump to ?q=Phillips must reconcile cleanly
        act(() => {
          vi.advanceTimersByTime(350);
        });
        mockSearchParamsString = "q=Phillips";
        probe6C.rerender(
          <ReplicationsGalleryClient replications={replications} />,
        );
        expect(searchInputC).toHaveValue("Phillips");

        // --- Slow self-commit after settle preserves trailing whitespace without clobbering ---
        mockSearchParamsString = "";
        probe6C.rerender(
          <ReplicationsGalleryClient replications={replications} />,
        );
        fireEvent.change(searchInputC, { target: { value: "Phillips" } });
        act(() => {
          vi.advanceTimersByTime(180);
        });
        fireEvent.change(searchInputC, { target: { value: "Phillips " } });
        act(() => {
          vi.advanceTimersByTime(400);
        });
        // Late commit of "q=Phillips" after settle queue drain still matches trimmed activeFilters
        mockSearchParamsString = "q=Phillips";
        probe6C.rerender(
          <ReplicationsGalleryClient replications={replications} />,
        );
        expect(searchInputC).toHaveValue("Phillips ");
        probe6C.unmount();
      } finally {
        vi.useRealTimers();
      }
    });

    it("contains 400-char unbroken queries without overflow, resists XSS and regex metacharacters, and restores all 70 replications on Reset", async () => {
      const user = userEvent.setup();
      const replications = await getReplicationsIndex();
      const longQuery = "z".repeat(400);
      const cappedQuery = "z".repeat(200);

      const { container, unmount } = render(
        <ReplicationsGalleryClient replications={replications} />,
      );

      // Structural parity: all 4 filter grid fields carry min-w-0 wrapper and max-w-full controls
      for (const controlId of [
        "replications-search-input",
        "replications-theme-select",
        "replications-provider-select",
        "replications-scope-select",
      ]) {
        const control = container.querySelector(`#${controlId}`) as HTMLElement;
        expect(control).not.toBeNull();
        expect(control.className).toContain("max-w-full");
        expect(control.className).toContain("min-h-[44px]");
        expect(control.className).toContain("text-base");
        expect(control.parentElement?.className).toContain("min-w-0");
      }

      // 1. Interactive 400-char spaceless search query
      const searchInput = screen.getByLabelText(
        /Search study, author or series ID/i,
      );
      fireEvent.change(searchInput, { target: { value: longQuery } });
      expect(searchInput).toHaveValue(cappedQuery);
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 0 of 70 flagship replications");

      const queryChip = screen.getByRole("button", {
        name: new RegExp(`Remove Query: “${cappedQuery}”`),
      });
      expect(queryChip.parentElement?.className).toContain("min-w-0");
      expect(queryChip.parentElement?.className).toContain("max-w-full");
      expect(queryChip.className).toContain("inline-flex");
      expect(queryChip.className).toContain("max-w-full");
      expect(queryChip.className).toContain("min-h-[44px]");
      expect(queryChip.className).toContain("min-w-[44px]");

      const chipLabelSpan = queryChip.querySelector("span");
      expect(chipLabelSpan).not.toBeNull();
      expect(chipLabelSpan?.className).toContain("truncate");
      expect(chipLabelSpan?.className).toContain("min-w-0");
      expect(chipLabelSpan?.className).toContain("max-w-[24ch]");
      expect(chipLabelSpan?.className).toContain("sm:max-w-[36ch]");

      const chipGlyphSpan = queryChip.querySelector('span[aria-hidden="true"]');
      expect(chipGlyphSpan).not.toBeNull();
      expect(chipGlyphSpan?.className).toContain("shrink-0");

      const emptyStatus = screen.getByRole("status");
      expect(emptyStatus.className).toContain("min-w-0");
      expect(emptyStatus.className).toContain("max-w-full");
      const criteriaP = within(emptyStatus).getByText(/Active criteria:/i);
      expect(criteriaP.className).toContain("break-words");
      expect(criteriaP.className).toContain("[overflow-wrap:anywhere]");

      // 2. XSS payload renders strictly as escaped text with zero DOM injection
      const xssPayload = "<img src=x onerror=window.__xss=1>";
      fireEvent.change(searchInput, { target: { value: xssPayload } });
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 0 of 70 flagship replications");
      expect(container.querySelectorAll("img").length).toBe(0);
      expect((window as { __xss?: unknown }).__xss).toBeUndefined();
      expect(within(screen.getByRole("status")).getByText(/<img src=x/)).toBeInTheDocument();

      // 3. Regex metacharacter payload never throws
      fireEvent.change(searchInput, { target: { value: "([+*?^$])\\d+" } });
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 0 of 70 flagship replications");

      // 4. Reset CTA restores all 70 flagship replications
      const resetButtons = screen.getAllByRole("button", {
        name: /Reset all filters/i,
      });
      await user.click(resetButtons[resetButtons.length - 1]);
      expect(searchInput).toHaveValue("");
      expect(
        screen.getByText(/of 70 flagship replications/i),
      ).toHaveTextContent("Showing 70 of 70 flagship replications");
      unmount();

      // 5. Direct URL ?q=<400 z's> initial render enforces identical containment
      mockSearchParamsString = `q=${longQuery}`;
      render(<ReplicationsGalleryClient replications={replications} />);
      const urlChip = screen.getByRole("button", {
        name: new RegExp(`Remove Query: “${cappedQuery}”`),
      });
      expect(urlChip.className).toContain("max-w-full");
      expect(urlChip.querySelector("span")?.className).toContain("truncate");
      const urlCriteriaP = within(screen.getByRole("status")).getByText(
        /Active criteria:/i,
      );
      expect(urlCriteriaP.className).toContain("break-words");
      expect(urlCriteriaP.className).toContain("[overflow-wrap:anywhere]");
    });

    it("cancels and suppresses pending debounced router.replace when clicking an outbound replication Link before 180ms while preserving normal search URL sync", async () => {
      const replications = await getReplicationsIndex();
      vi.useFakeTimers();

      const preventJsdomNav = (event: MouseEvent): void => {
        event.preventDefault();
      };
      document.addEventListener("click", preventJsdomNav);

      try {
        const { container, unmount } = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const searchInput = screen.getByLabelText(
          /Search study, author or series ID/i,
        );

        // 1. Typing "Reinhart" and clicking outbound /replications/... Link before 180ms cancels/suppresses router.replace
        fireEvent.change(searchInput, { target: { value: "Reinhart" } });
        const repLink = container.querySelector(
          'a[href="/replications/rep-19-reinhart-rogoff-debt-growth-threshold"]',
        ) as HTMLAnchorElement | null;
        expect(repLink).not.toBeNull();

        act(() => {
          vi.advanceTimersByTime(80);
        });
        fireEvent.pointerDown(repLink!, { button: 0 });
        fireEvent.click(repLink!, { button: 0 });

        act(() => {
          vi.advanceTimersByTime(500);
        });
        expect(mockRouterReplace).not.toHaveBeenCalled();

        // 2. Subsequent normal search without outbound click resumes debounced router.replace(..., { scroll: false })
        fireEvent.change(searchInput, { target: { value: "Phillips" } });
        act(() => {
          vi.advanceTimersByTime(180);
        });
        expect(mockRouterReplace).toHaveBeenCalledTimes(1);
        expect(mockRouterReplace).toHaveBeenLastCalledWith(
          "/replications?q=Phillips",
          { scroll: false },
        );

        // 3. Modifier-key click (new tab via Meta/Ctrl) does NOT suppress debounced URL sync
        mockRouterReplace.mockClear();
        fireEvent.change(searchInput, { target: { value: "Reinhart" } });
        const repLinkAgain = container.querySelector(
          'a[href="/replications/rep-19-reinhart-rogoff-debt-growth-threshold"]',
        ) as HTMLAnchorElement | null;
        expect(repLinkAgain).not.toBeNull();
        fireEvent.click(repLinkAgain!, { button: 0, metaKey: true });

        act(() => {
          vi.advanceTimersByTime(180);
        });
        expect(mockRouterReplace).toHaveBeenCalledTimes(1);
        expect(mockRouterReplace).toHaveBeenLastCalledWith(
          "/replications?q=Reinhart",
          { scroll: false },
        );

        unmount();
      } finally {
        document.removeEventListener("click", preventJsdomNav);
        vi.useRealTimers();
      }
    });
  });

  describe("/replications/[slug] detail route, line/scatter dispatch & exports", () => {
    it("generateStaticParams returns all 70 slugs and generateMetadata handles real and unknown slugs", async () => {
      const staticParams = await generateReplicationStaticParams();
      expect(staticParams.length).toBe(70);
      const slugs = new Set(staticParams.map((p) => p.slug));
      expect(slugs.has("rep-19-reinhart-rogoff-debt-growth-threshold")).toBe(
        true,
      );
      expect(slugs.has("rep-30-dollar-kraay-growth-good-for-poor")).toBe(true);
      expect(slugs.has("rep-31-alesina-rodrik-inequality-growth")).toBe(true);

      const realMeta = await generateReplicationMetadata({
        params: Promise.resolve({
          slug: "rep-19-reinhart-rogoff-debt-growth-threshold",
        }),
      });
      expect(String(realMeta.title)).toContain("REP-19");

      const missingMeta = await generateReplicationMetadata({
        params: Promise.resolve({ slug: "rep-99-does-not-exist" }),
      });
      expect(String(missingMeta.title)).toBe("Replication Not Found");
    });

    it("renders line study REP-19 with Data Revised badge, null R² em-dash, provenance links, and real CSV & JSON exports", async () => {
      const user = userEvent.setup();
      const capturedBlobs: Blob[] = [];
      const originalCreateObjectURL = URL.createObjectURL;
      const originalRevokeObjectURL = URL.revokeObjectURL;

      Object.defineProperty(URL, "createObjectURL", {
        configurable: true,
        writable: true,
        value: vi.fn((blob: Blob) => {
          capturedBlobs.push(blob);
          return "blob:mock-url";
        }),
      });
      Object.defineProperty(URL, "revokeObjectURL", {
        configurable: true,
        writable: true,
        value: vi.fn(),
      });
      vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(
        () => {},
      );

      try {
        const jsx = await ReplicationDetailPage({
          params: Promise.resolve({
            slug: "rep-19-reinhart-rogoff-debt-growth-threshold",
          }),
        });
        const { container } = render(jsx);

        expect(
          screen.getByRole("heading", {
            level: 1,
            name: /Public debt thresholds and real GDP growth/i,
          }),
        ).toBeInTheDocument();
        expect(screen.getByText("Data Revised")).toBeInTheDocument();
        expect(
          screen.getByText(/Split-Sample Welch t-Test/i),
        ).toBeInTheDocument();

        // Verify null r_squared renders as em-dash
        const rSquaredCell = screen
          .getByText(/Goodness of fit \(R²\)/i)
          .closest("tr");
        expect(rSquaredCell).not.toBeNull();
        expect(rSquaredCell?.textContent).toContain("—");

        // Verify study dossier link and external live provenance links
        const dossierLinks = screen.getAllByRole("link", {
          name: /study dossier/i,
        });
        expect(
          dossierLinks.some(
            (a) =>
              a.getAttribute("href") ===
              "/studies/reinhart-2010-growth-time-debt",
          ),
        ).toBe(true);

        assertSvgIntegrity(container);
        assertZeroEllipsisSvgLabels(container);
        // Full untruncated series & callout descriptions preserved outside SVG
        expect(container.textContent).toContain(
          "Advanced economies >90% debt/GDP mean growth (JST 1946–2009 / IMF 2010–2026)",
        );
        expect(container.textContent).toContain(
          "Reinhart & Rogoff (2010) published −0.1% claim",
        );

        // Trigger CSV and JSON ExportButtons and inspect genuine Blob contents
        await user.click(
          screen.getByRole("button", { name: /Export series CSV/i }),
        );
        await user.click(
          screen.getByRole("button", { name: /Export replication JSON/i }),
        );

        expect(capturedBlobs.length).toBe(2);
        const csvText = await readBlobAsText(capturedBlobs[0]);
        expect(csvText.startsWith("series_id,series_label,role,x,y\r\n")).toBe(
          true,
        );
        expect(csvText).toContain("ae_gt90_growth");

        const jsonText = await readBlobAsText(capturedBlobs[1]);
        const parsed = JSON.parse(jsonText) as { id: string; verdict: string };
        expect(parsed.id).toBe("REP-19");
        expect(parsed.verdict).toBe("Data Revised / Method Contested");
      } finally {
        Object.defineProperty(URL, "createObjectURL", {
          configurable: true,
          writable: true,
          value: originalCreateObjectURL,
        });
        Object.defineProperty(URL, "revokeObjectURL", {
          configurable: true,
          writable: true,
          value: originalRevokeObjectURL,
        });
      }
    });

    it("losslessly adapts and renders BOTH scatter studies (REP-30 & REP-31) with 1 focal callout anchor and trend lines", async () => {
      const rep30 = await getReplicationBySlug(
        "rep-30-dollar-kraay-growth-good-for-poor",
      );
      const rep31 = await getReplicationBySlug(
        "rep-31-alesina-rodrik-inequality-growth",
      );
      expect(rep30).not.toBeNull();
      expect(rep31).not.toBeNull();

      // Unit-verify lossless scatter adapter counts & single-callout rule
      const adapted30 = replicationSpecToScatterProps(rep30!);
      expect(adapted30.points.length).toBe(572); // 424 + 147 + 1 callout
      expect(adapted30.points.filter((p) => p.focal || p.labeled).length).toBe(
        1,
      );
      expect(adapted30.trendLines.map((t) => t.id)).toEqual(["parity_45"]);
      expect(adapted30.trendLines[0].dashed).toBe(true);
      expect(adapted30.referenceDiagonal).toBe(false);

      const adapted31 = replicationSpecToScatterProps(rep31!);
      expect(adapted31.points.length).toBe(121); // 94 + 26 + 1 callout
      expect(adapted31.points.filter((p) => p.focal || p.labeled).length).toBe(
        1,
      );
      expect(adapted31.trendLines.map((t) => t.id)).toEqual(["ols_fit_modern"]);
      expect(adapted31.trendLines[0].dashed).toBe(false);

      // Render full plates & verify SVG geometry + zero ellipsis + inline legend + footer note
      const { container: c30 } = render(
        <ReplicationPlateCard detail={rep30!} />,
      );
      assertSvgIntegrity(c30);
      assertZeroEllipsisSvgLabels(c30);
      expect(
        c30.querySelector('[data-scatter-inline-key="true"]'),
      ).not.toBeNull();
      expect(c30.textContent).toContain("424 spells across 152 countries");
      expect(c30.textContent).toContain("One-for-one parity line (β = 1.0)");

      const jsx31 = await ReplicationDetailPage({
        params: Promise.resolve({
          slug: "rep-31-alesina-rodrik-inequality-growth",
        }),
      });
      const { container: c31 } = render(jsx31);
      assertSvgIntegrity(c31);
      assertZeroEllipsisSvgLabels(c31);
      expect(c31.textContent).toContain("1995–2024 cross-section");
      expect(c31.textContent).toContain(
        "Modern conditional trend (at mean ln GDP₀)",
      );
    });

    it("renders explicit scope caveat callout well for aggregate structural replication REP-27", async () => {
      const rep27 = await getReplicationBySlug(
        "rep-27-piketty-saez-top-income-shares",
      );
      expect(rep27?.scope_caveat).toBeTruthy();

      const jsx = await ReplicationDetailPage({
        params: Promise.resolve({
          slug: "rep-27-piketty-saez-top-income-shares",
        }),
      });
      render(jsx);

      const caveatAside = screen.getByLabelText(/Replication scope caveat/i);
      expect(caveatAside).toBeInTheDocument();
      expect(caveatAside).toHaveTextContent(rep27!.scope_caveat!);
    });

    it("calls notFound() for an unknown replication slug", async () => {
      await expect(
        ReplicationDetailPage({
          params: Promise.resolve({ slug: "rep-99-does-not-exist" }),
        }),
      ).rejects.toThrow(NotFoundSentinelError);
    });

    it("calls notFound() for a non-rep-prefixed invalid slug", async () => {
      await expect(
        ReplicationDetailPage({
          params: Promise.resolve({ slug: "does-not-exist-xyz-99999" }),
        }),
      ).rejects.toThrow(NotFoundSentinelError);
    });

    it("guards malformed scatter callouts without throwing and strips trailing periods in scatter footer notes", async () => {
      const rep30 = await getReplicationBySlug(
        "rep-30-dollar-kraay-growth-good-for-poor",
      );
      expect(rep30).not.toBeNull();

      const malformedDetail: ReplicationDetail = {
        ...rep30!,
        scope_caveat: "Aggregate macro benchmark note ending in a period.",
        chart_spec: {
          ...rep30!.chart_spec,
          series: [
            ...rep30!.chart_spec.series,
            {
              id: "unlabeled_context",
              label: undefined as unknown as string,
              role: "context",
              points: [{ x: "1.00", y: 1.0 }],
            },
          ],
          callouts: [
            {
              x: "4.00",
              y: 4.61,
              title: undefined as unknown as string,
              subtitle: "Subtitle only ending in a period.",
            },
            {
              x: "2.00",
              y: 2.0,
              title: "...",
              subtitle: "...",
            },
            {
              x: "1.00",
              y: 1.0,
              title: "",
              subtitle: "",
            },
          ],
        },
      };

      const adapted = replicationSpecToScatterProps(malformedDetail);
      expect(adapted.calloutNotes).toEqual(["Subtitle only ending in a period"]);
      expect(adapted.seriesLegend.every((item) => item.label.length > 0)).toBe(
        true,
      );
      expect(
        adapted.seriesLegend.some((item) => item.id === "unlabeled_context"),
      ).toBe(false);
      const calloutPoints = adapted.points.filter((p) => p.focal);
      expect(calloutPoints.length).toBe(3);
      expect(calloutPoints[0].labeled).toBe(true);
      expect(calloutPoints[0].label).toBe("Subtitle only ending in a period");
      expect(calloutPoints[1].labeled).toBe(false);
      expect(calloutPoints[2].labeled).toBe(false);

      const { container } = render(
        <ReplicationPlateCard detail={malformedDetail} />,
      );
      expect(container.textContent).toContain(
        "Note – Subtitle only ending in a period. Aggregate macro benchmark note ending in a period.",
      );
      expect(container.textContent).not.toContain("..");
      assertSvgIntegrity(container);
    });
  });

  describe("/evolution four-regime editorial monograph", () => {
    it("renders all 4 regime anchors, parallel bands, all 3 locked-scale small-multiples grids (18 links), 9-theme scorecard, inline study citations, and unique SVG defs", async () => {
      const evolution = await getEvolutionData();
      expect(evolution).not.toBeNull();

      const jsx = await EvolutionPage();
      const { container } = render(jsx);

      // 4 anchored regime sections
      for (const id of [
        "pre-1980",
        "great-moderation",
        "gfc-zlb",
        "post-covid",
      ]) {
        expect(container.querySelector(`section#${id}`)).not.toBeNull();
      }

      // All 18 small-multiples panel links present and pointing to /replications/[slug]
      const expectedPanelSlugs = evolution!.small_multiples.flatMap((g) =>
        g.panels.map((p) => p.linked_replication_slug),
      );
      expect(expectedPanelSlugs.length).toBe(18);

      const allAnchors = Array.from(container.querySelectorAll("a"));
      const allHrefs = new Set(allAnchors.map((a) => a.getAttribute("href")));
      for (const slug of expectedPanelSlugs) {
        expect(allHrefs.has(`/replications/${slug}`)).toBe(true);
      }

      // Inline clickable numbered study dossier citations [1]..[20]
      expect(screen.getByRole("link", { name: /Citation 1:/i })).toHaveAttribute(
        "href",
        "/studies/solow-1957-technical-change-aggregate-production-function",
      );
      expect(
        screen.getByRole("link", { name: /Citation 20:/i }),
      ).toHaveAttribute(
        "href",
        "/studies/nordhaus-1992-optimal-transition-path-controlling-greenhouse",
      );

      // 9-theme scorecard present in BOTH sr-only chart table and visible ledger
      const scorecardSection = container.querySelector(
        "section#theme-scorecard",
      ) as HTMLElement;
      expect(scorecardSection).not.toBeNull();
      expect(
        within(scorecardSection).getAllByText("All nine macroeconomic themes")
          .length,
      ).toBe(2);
      expect(
        within(scorecardSection).getAllByText("Fiscal Policy & Sovereign Debt")
          .length,
      ).toBe(2);

      // V-1 regression: pre-1980 marginalia accurately matches live disk counts (4 of 5 shifted/reversed, 1 of 5 confirmed)
      const replications = await getReplicationsIndex();
      const repBySlug = new Map(replications.map((r) => [r.slug, r]));
      const pre1980Regime = evolution!.regimes.find((r) => r.id === "pre-1980")!;
      const pre1980Reps = pre1980Regime.featured_replication_slugs
        .map((s) => repBySlug.get(s))
        .filter((r) => r !== undefined);
      const shiftedOrReversedCount = pre1980Reps.filter(
        (r) =>
          r.verdict === "Regime Shifted / Evolved" ||
          r.verdict === "Refuted / Reversed",
      ).length;
      const confirmedCount = pre1980Reps.filter(
        (r) => r.verdict === "Confirmed",
      ).length;
      expect(shiftedOrReversedCount).toBe(4);
      expect(confirmedCount).toBe(1);

      const pre1980Section = container.querySelector(
        "section#pre-1980",
      ) as HTMLElement;
      expect(pre1980Section.textContent).toContain("Four of the era’s five");
      expect(pre1980Section.textContent).toContain("80.1% to 47.8%");
      expect(pre1980Section.textContent).toContain("shale revolution");
      expect(pre1980Section.textContent).toContain("−0.108 to +0.024");
      expect(pre1980Section.textContent).toContain("(1 of 5)");
      expect(pre1980Section.textContent).not.toContain("Three of the era’s five");
      expect(pre1980Section.textContent).not.toContain("propagated nonlinearly");

      // Tight % and × formatting: zero stray whitespace or NBSP between numerals and % / ×
      expect(container.textContent).not.toMatch(/\d[\s\u00A0]+[%×]/);

      // Theme scorecard SVG: zero truncated "…" labels and strict 3-tone DCO colour lock (zero slate)
      const scorecardSvg = scorecardSection.querySelector("svg") as SVGSVGElement;
      expect(scorecardSvg).not.toBeNull();
      const scorecardTexts = Array.from(scorecardSvg.querySelectorAll("text"));
      expect(scorecardTexts.length).toBeGreaterThan(0);
      for (const txt of scorecardTexts) {
        expect(txt.textContent ?? "").not.toContain("…");
      }
      expect(
        scorecardSvg.querySelectorAll('[data-wash-tone="slate"]').length,
      ).toBe(0);
      expect(
        scorecardSvg.querySelectorAll('[data-wash-tone="sage"]').length,
      ).toBeGreaterThan(0);
      expect(
        scorecardSvg.querySelectorAll('[data-wash-tone="peach"]').length,
      ).toBeGreaterThan(0);
      expect(
        scorecardSvg.querySelectorAll('[data-wash-tone="rose"]').length,
      ).toBeGreaterThan(0);

      // Mobile >= 44x44px touch targets on Monograph sections nav + CardStrip stage links
      const monographNav = container.querySelector(
        'nav[aria-label="Monograph sections"]',
      ) as HTMLElement;
      expect(monographNav).not.toBeNull();
      const monographNavLinks = Array.from(monographNav.querySelectorAll("a"));
      expect(monographNavLinks.length).toBe(6);
      for (const anchor of monographNavLinks) {
        expect(anchor.className).toContain("min-h-[44px]");
        expect(anchor.className).toContain("min-w-[44px]");
      }
      const regimeEssayLinks = screen.getAllByRole("link", {
        name: /Read regime essay/i,
      });
      expect(regimeEssayLinks.length).toBe(4);
      for (const anchor of regimeEssayLinks) {
        expect(anchor.className).toContain("min-h-[44px]");
        expect(anchor.className).toContain("min-w-[44px]");
      }

      // Every SVG across the entire monograph has valid geometry, unique defs IDs & zero ellipsis truncation
      assertSvgIntegrity(container);
      assertZeroEllipsisSvgLabels(container);
    });
  });

  describe("/methodology rubric, quadrant map, provenance & bulk download centre", () => {
    it("renders 5-stage pipeline, collision-free 12-study 2x2 matrix across 4 quadrants & 5 verdicts, 6 pillars, 5 epistemic tiers, 5 verdict thresholds, 8 live providers, >=44px mobile nav, and all 6 SHA-256 bulk downloads + manifest.json", async () => {
      const [downloadManifest, auditSummary] = await Promise.all([
        getDownloadManifest(),
        getAuditSummary(),
      ]);
      expect(downloadManifest).not.toBeNull();
      expect(downloadManifest!.files.length).toBe(6);
      expect(auditSummary).not.toBeNull();

      const jsx = await MethodologyPage();
      const { container } = render(jsx);

      expect(
        screen.getByRole("heading", {
          level: 1,
          name: /How the canon was audited and replicated/i,
        }),
      ).toBeInTheDocument();

      // Dynamic audit count, British spelling 'artefacts', and exact miguel-2004 critique attribution
      expect(container.textContent).toContain(
        `How ${formatInteger(auditSummary!.total_flags_emitted)} evidence-backed flags distribute across six pillars`,
      );
      expect(container.textContent).toContain("Aiken et al. 2015");
      expect(container.textContent).toContain("Davey et al. 2015");
      expect(container.textContent).toContain("artefacts");
      expect(container.textContent).not.toMatch(/\bartifacts\b/i);

      // Mobile >= 44x44px touch targets on Methodology sections nav
      const methodologyNav = container.querySelector(
        'nav[aria-label="Methodology sections"]',
      ) as HTMLElement;
      expect(methodologyNav).not.toBeNull();
      const methodologyNavLinks = Array.from(
        methodologyNav.querySelectorAll("a"),
      );
      expect(methodologyNavLinks.length).toBe(6);
      for (const anchor of methodologyNavLinks) {
        expect(anchor.className).toContain("min-h-[44px]");
        expect(anchor.className).toContain("min-w-[44px]");
      }

      // 12-study <DcoMatrix2x2> across all 4 quadrants (3-3-3-3) and all 5 verdicts with zero truncation & zero text collisions
      const matrixSection = container.querySelector(
        "section#matrix",
      ) as HTMLElement;
      expect(matrixSection).not.toBeNull();

      const matrixItems = Array.from(
        matrixSection.querySelectorAll("[data-matrix-item]"),
      );
      expect(matrixItems.length).toBe(12);

      const quadrantCounts = new Map<string, number>();
      for (const el of matrixItems) {
        const q = el.getAttribute("data-item-quadrant") ?? "";
        quadrantCounts.set(q, (quadrantCounts.get(q) ?? 0) + 1);
      }
      expect(quadrantCounts.get("top-right")).toBe(3);
      expect(quadrantCounts.get("top-left")).toBe(3);
      expect(quadrantCounts.get("bottom-right")).toBe(3);
      expect(quadrantCounts.get("bottom-left")).toBe(3);

      const matrixSrRows = Array.from(
        matrixSection.querySelectorAll("table tbody tr"),
      );
      expect(matrixSrRows.length).toBe(12);
      const matrixSrText = matrixSection.querySelector("table")?.textContent ?? "";
      for (const verdict of [
        "Confirmed",
        "Partially Confirmed / Attenuated",
        "Regime Shifted / Evolved",
        "Refuted / Reversed",
        "Data Revised / Method Contested",
      ]) {
        expect(matrixSrText).toContain(verdict);
      }

      // Zero "…" truncation AND explicit pairwise AABB non-overlap check across ALL rendered SVG <text> nodes in #matrix
      const matrixSvg = matrixSection.querySelector("svg") as SVGSVGElement;
      expect(matrixSvg).not.toBeNull();
      const matrixTexts = Array.from(matrixSvg.querySelectorAll("text"));
      expect(matrixTexts.length).toBeGreaterThanOrEqual(20);

      interface TextBox {
        readonly text: string;
        readonly x0: number;
        readonly x1: number;
        readonly y0: number;
        readonly y1: number;
      }

      const boxes: TextBox[] = matrixTexts.map((el) => {
        const text = (el.textContent ?? "").trim();
        expect(text).not.toContain("…");
        const x = Number(el.getAttribute("x") ?? "0");
        const y = Number(el.getAttribute("y") ?? "0");
        const fontSize = Number(el.getAttribute("font-size") ?? "12");
        const anchor = el.getAttribute("text-anchor") ?? "start";
        const baseline = el.getAttribute("dominant-baseline") ?? "alphabetic";
        const estWidth = text.length * fontSize * 0.62;
        const x0 =
          anchor === "end"
            ? x - estWidth
            : anchor === "middle"
              ? x - estWidth / 2
              : x;
        const x1 = x0 + estWidth;
        const y0 =
          baseline === "middle" ? y - fontSize * 0.55 : y - fontSize * 0.8;
        const y1 =
          baseline === "middle" ? y + fontSize * 0.55 : y + fontSize * 0.2;
        return { text, x0, x1, y0, y1 };
      });

      const overlaps: string[] = [];
      for (let i = 0; i < boxes.length; i += 1) {
        for (let j = i + 1; j < boxes.length; j += 1) {
          const a = boxes[i];
          const b = boxes[j];
          const overlapX = a.x0 < b.x1 && b.x0 < a.x1;
          const overlapY = a.y0 < b.y1 && b.y0 < a.y1;
          if (overlapX && overlapY) {
            overlaps.push(`"${a.text}" <-> "${b.text}"`);
          }
        }
      }
      expect(overlaps).toEqual([]);

      // All 6 audit pillars rendered
      for (const pillar of [
        "Retraction & Correction",
        "Reference Integrity",
        "Published Critiques & Replications",
        "Statistical & Econometric Risk",
        "Causal Inference & Logical Fallacy Risk",
        "Live Replication Outcome",
      ]) {
        expect(screen.getByText(pillar)).toBeInTheDocument();
      }

      // All 5 epistemic provenance tiers rendered
      for (const tier of [
        "Official Retraction / Publisher Notice",
        "Published Peer-Reviewed Critique / Coding Error",
        "Automated Bibliographic / Reference Check",
        "Evidence-Grounded Methodological Risk",
        "Live Empirical Replication Divergence",
      ]) {
        expect(screen.getByText(tier)).toBeInTheDocument();
      }

      // All 8 live data providers rendered inside #provenance
      const provenanceSection = container.querySelector(
        "section#provenance",
      ) as HTMLElement;
      expect(provenanceSection).not.toBeNull();
      for (const provider of [
        "FRED",
        "World Bank",
        "IMF",
        "BIS",
        "OWID",
        "Ken French",
        "Shiller",
        "JST Macrohistory",
      ]) {
        expect(within(provenanceSection).getByText(provider)).toBeInTheDocument();
      }

      // Bulk Download Center (#downloads): all 6 files + manifest.json with download attr, formatBytes & SHA-256
      const downloadsSection = container.querySelector(
        "section#downloads",
      ) as HTMLElement;
      expect(downloadsSection).not.toBeNull();

      const manifestLink = downloadsSection.querySelector(
        'a[href="/data/downloads/manifest.json"][download]',
      );
      expect(manifestLink).not.toBeNull();

      for (const entry of downloadManifest!.files) {
        const anchor = downloadsSection.querySelector(
          `a[href="${entry.path}"][download]`,
        );
        expect(anchor).not.toBeNull();
        expect(downloadsSection.textContent).toContain(entry.sha256);
        expect(downloadsSection.textContent).toContain(
          formatBytes(entry.size_bytes),
        );
      }

      // Every SVG (card strip headers + 2x2 quadrant matrix) passes integrity, unique defs IDs & zero ellipsis
      assertSvgIntegrity(container);
      assertZeroEllipsisSvgLabels(container);
    });
  });

  describe("QuickJumpHydratorClient wiring across all 4 M5.2 routes", () => {
    it("registers SSR replications synchronously on /replications and lazily fetches only corpus-1000.json", async () => {
      const [studies, replications] = await Promise.all([
        getStudiesIndex(),
        getReplicationsIndex(),
      ]);
      expect(studies.length).toBe(1000);
      expect(replications.length).toBe(70);

      const fetchMock = createLiveQuickJumpFetchMock(studies, replications);
      vi.stubGlobal("fetch", fetchMock);

      const jsx = await ReplicationsPage();
      render(
        <QuickJumpProvider>
          {jsx}
          <QuickJumpStoreProbe />
        </QuickJumpProvider>,
      );

      // Replications arrive synchronously via SSR prop without fetching replications-70.json
      expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");

      await waitFor(() => {
        expect(screen.getByTestId("qj-studies-count")).toHaveTextContent(
          "1000",
        );
      });
      expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(String(fetchMock.mock.calls[0][0])).toContain(
        "/data/downloads/corpus-1000.json",
      );
    });

    it("cold-hydrates both bundles on /replications/[slug] and reuses session cache across /evolution and /methodology", async () => {
      const [studies, replications] = await Promise.all([
        getStudiesIndex(),
        getReplicationsIndex(),
      ]);
      const fetchMock = createLiveQuickJumpFetchMock(studies, replications);
      vi.stubGlobal("fetch", fetchMock);

      const repJsx = await ReplicationDetailPage({
        params: Promise.resolve({
          slug: "rep-19-reinhart-rogoff-debt-growth-threshold",
        }),
      });
      const firstMount = render(
        <QuickJumpProvider>
          {repJsx}
          <QuickJumpStoreProbe />
        </QuickJumpProvider>,
      );

      await waitFor(() => {
        expect(screen.getByTestId("qj-studies-count")).toHaveTextContent(
          "1000",
        );
        expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
      });
      expect(fetchMock).toHaveBeenCalledTimes(2);
      const fetchedUrls = fetchMock.mock.calls.map((c) => String(c[0]));
      expect(
        fetchedUrls.some((u) => u.includes("/data/downloads/corpus-1000.json")),
      ).toBe(true);
      expect(
        fetchedUrls.some((u) =>
          u.includes("/data/downloads/replications-70.json"),
        ),
      ).toBe(true);
      firstMount.unmount();

      // Navigate to /evolution: reuses session cache with zero extra network fetches
      const evoJsx = await EvolutionPage();
      const secondMount = render(
        <QuickJumpProvider>
          {evoJsx}
          <QuickJumpStoreProbe />
        </QuickJumpProvider>,
      );
      await waitFor(() => {
        expect(screen.getByTestId("qj-studies-count")).toHaveTextContent(
          "1000",
        );
        expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
      });
      expect(fetchMock).toHaveBeenCalledTimes(2);
      secondMount.unmount();

      // Navigate to /methodology: still reuses session cache with zero extra network fetches
      const methJsx = await MethodologyPage();
      const thirdMount = render(
        <QuickJumpProvider>
          {methJsx}
          <QuickJumpStoreProbe />
        </QuickJumpProvider>,
      );
      await waitFor(() => {
        expect(screen.getByTestId("qj-studies-count")).toHaveTextContent(
          "1000",
        );
        expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
      });
      expect(fetchMock).toHaveBeenCalledTimes(2);
      thirdMount.unmount();
    });

    it("cold-hydrates all 1,000 studies and 70 replications independently on /evolution and /methodology", async () => {
      const [studies, replications] = await Promise.all([
        getStudiesIndex(),
        getReplicationsIndex(),
      ]);

      // Cold-cache mount of /evolution
      resetQuickJumpHydratorCache();
      const evoFetchMock = createLiveQuickJumpFetchMock(studies, replications);
      vi.stubGlobal("fetch", evoFetchMock);

      const evoJsx = await EvolutionPage();
      const evoRender = render(
        <QuickJumpProvider>
          {evoJsx}
          <QuickJumpStoreProbe />
        </QuickJumpProvider>,
      );
      await waitFor(() => {
        expect(screen.getByTestId("qj-studies-count")).toHaveTextContent(
          "1000",
        );
        expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
      });
      expect(evoFetchMock).toHaveBeenCalledTimes(2);
      evoRender.unmount();

      // Cold-cache mount of /methodology
      resetQuickJumpHydratorCache();
      const methFetchMock = createLiveQuickJumpFetchMock(studies, replications);
      vi.stubGlobal("fetch", methFetchMock);

      const methJsx = await MethodologyPage();
      const methRender = render(
        <QuickJumpProvider>
          {methJsx}
          <QuickJumpStoreProbe />
        </QuickJumpProvider>,
      );
      await waitFor(() => {
        expect(screen.getByTestId("qj-studies-count")).toHaveTextContent(
          "1000",
        );
        expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
      });
      expect(methFetchMock).toHaveBeenCalledTimes(2);
      methRender.unmount();
    }, 15_000);

    it("verifies zero SVG ellipses, zero nested parentheses, zero Roll/x-sec shorthands, and unique sibling series labels across all 70 replications (F4, G-SEC-10)", async () => {
      const replications = await getReplicationsIndex();
      expect(replications).toHaveLength(70);

      const danglingTailPattern =
        /\b(?:predicted|spiked|home|pre-\d{4}|bis|deepened|supplied|turned|averaged|lifted|drove|held|reached|wiped|pierced|of|in|at|to|for|by|with|from|and|or|the|vs|per)$/i;

      for (const summary of replications) {
        const detail = await getReplicationBySlug(summary.slug);
        expect(detail).not.toBeNull();
        const plateRender = render(<ReplicationPlateCard detail={detail!} />);
        assertZeroEllipsisSvgLabels(plateRender.container);

        const svgTexts = Array.from(
          plateRender.container.querySelectorAll("svg text"),
        ).map((node) => node.textContent ?? "");

        for (const text of svgTexts) {
          // Zero nested parentheses (e.g. REP-55, REP-63)
          let depth = 0;
          let maxDepth = 0;
          for (const ch of text) {
            if (ch === "(") {
              depth += 1;
              if (depth > maxDepth) maxDepth = depth;
            } else if (ch === ")") {
              depth -= 1;
            }
            expect(depth, `${summary.id} unbalanced parens: ${text}`).toBeGreaterThanOrEqual(0);
          }
          expect(depth, `${summary.id} unclosed parens: ${text}`).toBe(0);
          expect(maxDepth, `${summary.id} nested parens: ${text}`).toBeLessThanOrEqual(1);
          expect(text, `${summary.id} unnatural shorthand: ${text}`).not.toMatch(
            /\b(?:Roll|roll|x-sec)\b/,
          );
        }

        // Zero dangling transitive-verb, cut-NP, or sliced-unit callout subtitles across all 70 plates (R2-G2)
        const calloutTexts = Array.from(
          plateRender.container.querySelectorAll('g[data-callouts="true"] text'),
        ).map((node) => (node.textContent ?? "").trim());
        for (const cText of calloutTexts) {
          expect(
            cText,
            `${summary.id} dangling callout tail: "${cText}"`,
          ).not.toMatch(danglingTailPattern);
          // Never slice a trailing unit ("pp", "yrs") off a signed/decimal measurement
          expect(
            cText,
            `${summary.id} sliced unit after averaged/at value: "${cText}"`,
          ).not.toMatch(/(?:averaged\s+[+\u2212-]?\d+(?:\.\d+)?|GDPpc:\s*\d+(?:\.\d+)?)$/);
        }

        const directLabels = Array.from(
          plateRender.container.querySelectorAll('svg text[data-direct-label="true"]'),
        ).map((node) => (node.textContent ?? "").trim());
        expect(
          new Set(directLabels).size,
          `${summary.id} duplicate direct labels: ${directLabels.join(", ")}`,
        ).toBe(directLabels.length);

        // Scatter plates (REP-30, REP-31) render trend labels strictly after contour dots (R2-G1)
        const scatterContours = plateRender.container.querySelector(
          'g[data-contour-layer="true"]',
        );
        const scatterTrendLabels = plateRender.container.querySelector(
          'g[data-trend-labels="true"]',
        );
        if (scatterContours && scatterTrendLabels) {
          expect(
            scatterContours.compareDocumentPosition(scatterTrendLabels) &
              Node.DOCUMENT_POSITION_FOLLOWING,
            `${summary.id} trend labels must paint after scatter contours`,
          ).toBeGreaterThan(0);
        }

        plateRender.unmount();
      }
    }, 15_000);
  });

  describe("Tier 5 Adversarial Hardening — Methodology Rubric, Gallery Races & Surrogate Safety", () => {
    it("F2: verifies /methodology Pillar 4/5/6 taxonomy accuracy and pre-1995 age-adjustment cutoff", async () => {
      const jsx = await MethodologyPage();
      const { container, unmount } = render(jsx);

      const text = container.textContent ?? "";
      expect(text).toContain("pre-1995, or fewer than 10 Crossref references");
      expect(text).not.toContain("pre-1985");
      expect(text).toContain("TWFE_HETEROGENEOUS_TREATMENT_RISK");
      expect(text).toContain("LIVE_REPLICATED_CONFIRMED");
      expect(text).toContain("LIVE_REPLICATED_PARTIAL");
      expect(text).toContain("LIVE_REPLICATED_REGIME_SHIFTED");
      expect(text).toContain("LIVE_REPLICATED_REFUTED");
      expect(text).toContain("LIVE_REPLICATED_DATA_REVISED");

      const rows = Array.from(container.querySelectorAll("tbody tr"));
      const pillar4Row = rows.find((tr) =>
        tr.textContent?.includes("Statistical & Econometric Risk"),
      );
      const pillar5Row = rows.find((tr) =>
        tr.textContent?.includes("Causal Inference & Logical Fallacy Risk"),
      );
      expect(pillar4Row).toBeDefined();
      expect(pillar5Row).toBeDefined();
      expect(pillar4Row?.textContent).toContain("TWFE_HETEROGENEOUS_TREATMENT_RISK");
      expect(pillar4Row?.textContent).not.toContain(
        "SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
      );
      expect(pillar5Row?.textContent).toContain(
        "SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
      );
      unmount();
    });

    it("G-SEC-01, G-SEC-04, G-SEC-09 & G-SEC-10: hardens ReplicationsGalleryClient against QuickJump/keyboard debounce clobbering, surrogate splitting, and premature 350ms settle drain", async () => {
      const replications = await getReplicationsIndex();
      vi.useFakeTimers();

      const preventJsdomNav = (event: MouseEvent): void => {
        event.preventDefault();
      };
      document.addEventListener("click", preventJsdomNav);

      try {
        // 1. G-SEC-01: dco:route-navigate cross-route cancels pending debounce; same-route does not lock
        mockSearchParamsString = "";
        mockRouterReplace.mockClear();
        const view = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const searchInput = screen.getByLabelText(
          /Search study, author or series ID/i,
        ) as HTMLInputElement;
        expect(searchInput.getAttribute("maxlength")).toBe("200");

        fireEvent.change(searchInput, { target: { value: "Reinhart" } });
        act(() => {
          vi.advanceTimersByTime(80);
        });
        act(() => {
          window.dispatchEvent(
            new CustomEvent("dco:route-navigate", {
              detail: { href: "/studies/reinhart-2010-growth-time-debt" },
            }),
          );
        });
        act(() => {
          vi.advanceTimersByTime(500);
        });
        expect(mockRouterReplace).not.toHaveBeenCalled();

        // Same-pathname event does not lock next search sync
        fireEvent.change(searchInput, { target: { value: "Phillips" } });
        act(() => {
          window.dispatchEvent(
            new CustomEvent("dco:route-navigate", {
              detail: { href: "/replications?q=Phillips" },
            }),
          );
        });
        act(() => {
          vi.advanceTimersByTime(200);
        });
        expect(mockRouterReplace).toHaveBeenCalledTimes(1);
        expect(mockRouterReplace).toHaveBeenLastCalledWith(
          "/replications?q=Phillips",
          { scroll: false },
        );

        // Keyboard-synthesized outbound Link click (button: 0, zero pointerdown) cancels debounce
        mockRouterReplace.mockClear();
        fireEvent.change(searchInput, { target: { value: "Reinhart" } });
        const repLink = view.container.querySelector(
          'a[href^="/replications/rep-"]',
        ) as HTMLAnchorElement | null;
        expect(repLink).not.toBeNull();
        act(() => {
          vi.advanceTimersByTime(80);
        });
        fireEvent.click(repLink!, { button: 0 });
        act(() => {
          vi.advanceTimersByTime(500);
        });
        expect(mockRouterReplace).not.toHaveBeenCalled();

        // 2. G-SEC-04: Surrogate-straddling input stays well-formed (199 chars, zero %EF%BF%BD)
        mockRouterReplace.mockClear();
        const straddling = `${"a".repeat(199)}\u{1F600}`;
        fireEvent.change(searchInput, { target: { value: straddling } });
        expect(searchInput.value).toBe("a".repeat(199));
        expect(searchInput.value.isWellFormed()).toBe(true);
        act(() => {
          vi.advanceTimersByTime(220);
        });
        expect(mockRouterReplace).toHaveBeenCalledTimes(1);
        expect(String(mockRouterReplace.mock.calls[0]?.[0])).not.toContain(
          "%EF%BF%BD",
        );
        view.unmount();

        // Direct ?q= with surrogate-straddling value is also bounded cleanly
        mockSearchParamsString = `q=${encodeURIComponent(straddling)}`;
        const directView = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const directInput = screen.getByLabelText(
          /Search study, author or series ID/i,
        ) as HTMLInputElement;
        expect(directInput.value).toBe("a".repeat(199));
        expect(directInput.value.isWellFormed()).toBe(true);
        directView.unmount();

        // 3. G-SEC-09: Slow commit (>350ms) of "verdict=Confirmed" while user types "Phi" preserves live typing
        mockSearchParamsString = "";
        mockRouterReplace.mockClear();
        const slowView = render(
          <ReplicationsGalleryClient replications={replications} />,
        );
        const slowInput = screen.getByLabelText(
          /Search study, author or series ID/i,
        ) as HTMLInputElement;
        fireEvent.click(screen.getByRole("button", { name: /^Confirmed\b/i }));
        act(() => {
          vi.advanceTimersByTime(280);
        });
        fireEvent.change(slowInput, { target: { value: "Phi" } });
        act(() => {
          vi.advanceTimersByTime(120);
        });
        // t = 400ms (> 350ms settle window), now "verdict=Confirmed" finally commits
        mockSearchParamsString = "verdict=Confirmed";
        slowView.rerender(
          <ReplicationsGalleryClient replications={replications} />,
        );
        expect(slowInput.value).toBe("Phi");
        slowView.unmount();
      } finally {
        document.removeEventListener("click", preventJsdomNav);
        vi.useRealTimers();
      }
    });
  });
});
