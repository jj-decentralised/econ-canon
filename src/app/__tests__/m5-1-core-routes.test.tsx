import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useSyncExternalStore, type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { QuickJumpProvider, useQuickJump } from "@/components/layout";
import {
  getAuditSummary,
  getReplicationsIndex,
  getStudiesIndex,
} from "@/lib/data";
import {
  QuickJumpHydratorClient,
  resetQuickJumpHydratorCache,
} from "../_components/QuickJumpHydratorClient";
import { StudiesLedgerClient } from "../_components/StudiesLedgerClient";
import { AuditHubClient } from "../_components/AuditHubClient";
import HomePage, { metadata as homeMetadata } from "../page";
import StudiesPage, { metadata as studiesMetadata } from "../studies/page";
import StudyDossierPage, {
  dynamicParams as studyDynamicParams,
  generateMetadata as generateStudyMetadata,
  generateStaticParams as generateStudyStaticParams,
} from "../studies/[slug]/page";
import AuditPage, { metadata as auditMetadata } from "../audit/page";
import NotFound, { metadata as notFoundMetadata } from "../not-found";
import RouteError from "../error";

const navMocks = vi.hoisted(() => ({
  pathname: "/",
  searchParams: new URLSearchParams(),
  push: vi.fn(),
  replace: vi.fn(),
  notFound: vi.fn(() => {
    throw new Error("NEXT_NOT_FOUND");
  }),
}));

vi.mock("next/navigation", () => ({
  usePathname: () => navMocks.pathname,
  useSearchParams: () => navMocks.searchParams,
  useRouter: () => ({
    push: navMocks.push,
    replace: navMocks.replace,
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  notFound: navMocks.notFound,
}));

vi.mock("next/link", () => ({
  default: ({
    href,
    children,
    prefetch: _prefetch,
    ...rest
  }: {
    href: string | { pathname?: string };
    children: ReactNode;
    prefetch?: boolean | null;
    [key: string]: unknown;
  }) => {
    void _prefetch;
    const resolvedHref =
      typeof href === "string" ? href : (href?.pathname ?? "/");
    return (
      <a href={resolvedHref} {...rest}>
        {children}
      </a>
    );
  },
}));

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

function assertZeroEllipsisSvgLabels(container: HTMLElement): void {
  const svgTexts = Array.from(container.querySelectorAll("svg text"));
  expect(svgTexts.length).toBeGreaterThan(0);
  const truncated = svgTexts
    .map((node) => node.textContent ?? "")
    .filter((text) => text.includes("\u2026"));
  expect(truncated).toEqual([]);
}

function assertCitationDirectLabel(container: HTMLElement): void {
  assertZeroEllipsisSvgLabels(container);
  const directLabel = container.querySelector(
    'svg text[data-direct-label="true"]',
  );
  expect(directLabel).not.toBeNull();
  expect(directLabel?.textContent?.trim()).toBe("OpenAlex citations");
  expect(directLabel?.textContent ?? "").not.toContain("\u2026");
}

beforeEach(() => {
  navMocks.pathname = "/";
  navMocks.searchParams = new URLSearchParams();
  navMocks.push.mockReset();
  navMocks.replace.mockReset();
  navMocks.notFound.mockClear();
  resetQuickJumpHydratorCache();
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  resetQuickJumpHydratorCache();
});

describe("QuickJumpHydratorClient", () => {
  it("immediately registers SSR-passed studies and fetches only the missing replications dataset once across mounts", async () => {
    const [studies, replications] = await Promise.all([
      getStudiesIndex(),
      getReplicationsIndex(),
    ]);

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("replications-70.json")) {
        return new Response(JSON.stringify(replications), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify(studies), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const { rerender } = render(
      <QuickJumpProvider>
        <QuickJumpHydratorClient studies={studies} />
        <QuickJumpStoreProbe />
      </QuickJumpProvider>,
    );

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("qj-studies-count")).toHaveTextContent("1000");
      expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
    });
    expect(String(fetchMock.mock.calls[0]?.[0])).toContain(
      "/data/downloads/replications-70.json",
    );

    // Navigating to a route that passes no props reuses module-level caches with 0 extra fetches
    rerender(
      <QuickJumpProvider>
        <QuickJumpHydratorClient />
        <QuickJumpStoreProbe />
      </QuickJumpProvider>,
    );

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("qj-studies-count")).toHaveTextContent("1000");
      expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
    });
  });

  it("handles unmount mid-flight cleanly and recovers silently from network failures without console.error", async () => {
    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});

    const rejectRef: { current: ((err: Error) => void) | null } = {
      current: null,
    };
    const fetchMock = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<Response>((_resolve, reject) => {
            rejectRef.current = reject;
          }),
      )
      .mockImplementationOnce(async () => new Response("error", { status: 503 }));
    vi.stubGlobal("fetch", fetchMock);

    const { unmount } = render(
      <QuickJumpProvider>
        <QuickJumpHydratorClient />
      </QuickJumpProvider>,
    );

    expect(fetchMock).toHaveBeenCalledTimes(2);
    unmount();

    rejectRef.current?.(new Error("offline"));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(consoleErrorSpy).not.toHaveBeenCalled();

    // Failed singleton promises were cleared so a subsequent mount can retry cleanly
    const [studies, replications] = await Promise.all([
      getStudiesIndex(),
      getReplicationsIndex(),
    ]);
    const retryFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      const body = url.includes("corpus-1000.json") ? studies : replications;
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    vi.stubGlobal("fetch", retryFetch);

    render(
      <QuickJumpProvider>
        <QuickJumpHydratorClient />
      </QuickJumpProvider>,
    );

    await waitFor(() => {
      expect(retryFetch).toHaveBeenCalledTimes(2);
    });
    expect(consoleErrorSpy).not.toHaveBeenCalled();
  });
});

describe("Homepage (/) — Editorial Overview", () => {
  it("renders dynamic big-number plates, hero DcoParallelBands, 3 curated shelves, zero inputs, and at most one primary CTA", async () => {
    expect(homeMetadata.description).toBeTruthy();
    expect(String(homeMetadata.description).length).toBeGreaterThanOrEqual(25);

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("[]", { status: 503 })),
    );

    const element = await HomePage();
    const { container } = render(
      <QuickJumpProvider>{element}</QuickJumpProvider>,
    );

    // Strictly one H1, zero passive search inputs, <= 1 primary CTA
    const headings = container.querySelectorAll("h1");
    expect(headings).toHaveLength(1);
    expect(headings[0].textContent?.trim().endsWith(".")).toBe(false);
    expect(container.querySelectorAll("input")).toHaveLength(0);
    expect(container.querySelectorAll(".dco-btn-primary").length).toBeLessThanOrEqual(1);

    // Live dynamic headline numbers
    const bigNumbers = Array.from(container.querySelectorAll(".dco-display")).map(
      (node) => node.textContent?.trim(),
    );
    expect(bigNumbers).toEqual(["1,000", "49", "70", "32"]);

    // Hero DcoParallelBands SVG + provenance
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "Six macroeconomic gauges across four post-war regimes",
      }),
    ).toBeInTheDocument();
    expect(container.querySelectorAll("svg").length).toBeGreaterThanOrEqual(1);
    assertZeroEllipsisSvgLabels(container);

    // Spotlight audit links (6), spotlight replication links (6), 4 regime anchor links
    const links = Array.from(container.querySelectorAll("a")).map((a) =>
      a.getAttribute("href"),
    );
    expect(links).toContain("/studies/reinhart-2010-growth-time-debt");
    expect(links).toContain(
      "/studies/miguel-2004-worms-identifying-impacts-education-health",
    );
    expect(links).toContain("/studies/silva-2006-log-gravity");
    expect(links).toContain(
      "/replications/rep-19-reinhart-rogoff-debt-growth-threshold",
    );
    expect(links).toContain(
      "/replications/rep-12-taylor-rule-monetary-policy",
    );
    expect(links).toContain(
      "/replications/rep-31-alesina-rodrik-inequality-growth",
    );
    expect(links).toContain("/evolution#pre-1980");
    expect(links).toContain("/evolution#great-moderation");
    expect(links).toContain("/evolution#gfc-zlb");
    expect(links).toContain("/evolution#post-covid");

    // Tight British English % unit spacing on regime stats (no NBSP before %)
    expect(container.textContent).toContain("4.4%");
    expect(container.textContent).not.toContain("4.4\u00A0%");

    // Screen-reader fallback table present on hero DcoParallelBands plate
    expect(
      screen.getByText(
        "Six post-war macroeconomic gauges with earliest and latest observed values and data sources",
      ),
    ).toBeInTheDocument();
  });
});

describe("/studies — 1,000-Study Ledger & StudiesLedgerClient", () => {
  it("renders StudiesPage with single H1, 50 rows on page 1, polite live count, and accessible pagination", async () => {
    expect(String(studiesMetadata.title).length).toBeGreaterThanOrEqual(10);
    expect(String(studiesMetadata.description).length).toBeGreaterThanOrEqual(25);

    navMocks.pathname = "/studies";
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("[]", { status: 503 })),
    );

    const element = await StudiesPage();
    const { container } = render(
      <QuickJumpProvider>{element}</QuickJumpProvider>,
    );

    expect(container.querySelectorAll("h1")).toHaveLength(1);
    expect(
      screen.getByText("Showing 1\u201350 of 1,000 studies"),
    ).toBeInTheDocument();
    expect(container.querySelectorAll("tbody tr.dco-ledger-row")).toHaveLength(
      50,
    );
    assertZeroEllipsisSvgLabels(container);

    const paginationNav = screen.getByRole("navigation", {
      name: "Studies ledger pagination",
    });
    expect(paginationNav).toHaveAttribute("data-print-hide", "true");
    const navButtons = within(paginationNav).getAllByRole("button");
    expect(navButtons.length).toBeGreaterThanOrEqual(2);
    for (const button of navButtons) {
      expect(button.className).toContain("min-h-[44px]");
      expect(button.className).toContain("min-w-[44px]");
    }
  });

  it("coerces invalid URL query params gracefully without NaN or broken selects", async () => {
    const studies = await getStudiesIndex();
    navMocks.pathname = "/studies";
    navMocks.searchParams = new URLSearchParams(
      "page=-5&field=__bad__&decade=9999&sort=invalid&audit=bogus&rep=unknown",
    );

    render(<StudiesLedgerClient studies={studies} />);

    expect(
      screen.getByText("Showing 1\u201350 of 1,000 studies"),
    ).toBeInTheDocument();
    expect(screen.getByText("Page 1 of 20")).toBeInTheDocument();
    expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();
  });

  it("supports search, facet filtering, pagination, XSS-safe zero-results reset, and full-slice CSV/JSON exports", async () => {
    const studies = await getStudiesIndex();
    navMocks.pathname = "/studies";

    // Spy on client downloads to verify ALL matching filtered rows (not just page 1) export
    let capturedBlob: Blob | null = null;
    const createObjectURLSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockImplementation((obj: Blob | MediaSource) => {
        if (obj instanceof Blob) {
          capturedBlob = obj;
        }
        return "blob:mock-export";
      });
    const revokeObjectURLSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {});
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {});

    render(<StudiesLedgerClient studies={studies} />);

    // Filter by field with 285 rows (> 50 per page) and verify full-slice CSV export
    const fieldSelect = screen.getByLabelText("Field");
    fireEvent.change(fieldSelect, {
      target: { value: "Asset Pricing & Corporate Finance" },
    });

    expect(
      screen.getByText("Showing 1\u201350 of 285 studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Export CSV" }));
    expect(createObjectURLSpy).toHaveBeenCalled();
    expect(anchorClickSpy).toHaveBeenCalled();
    expect(capturedBlob).not.toBeNull();
    const csvText = await capturedBlob!.text();
    const csvLines = csvText.trim().split(/\r?\n/);
    // 1 header + 285 matching filtered rows across all 6 pages (NOT truncated to 50)
    expect(csvLines).toHaveLength(286);
    expect(revokeObjectURLSpy).not.toThrow();

    // Paginate to page 2
    fireEvent.click(screen.getByRole("button", { name: "Next page" }));
    expect(
      screen.getByText("Showing 51\u2013100 of 285 studies"),
    ).toBeInTheDocument();
    expect(screen.getByText("Page 2 of 6")).toBeInTheDocument();

    // Zero-results state with XSS-like & regex characters rendered safely as plain text
    const searchBox = screen.getByRole("searchbox");
    const hostileQuery = "<script>alert(1)</script> [a-z]+(?!x)";
    fireEvent.change(searchBox, { target: { value: hostileQuery } });

    expect(screen.getByText("0 matching studies")).toBeInTheDocument();
    expect(
      screen.getByText("No studies match the current selection"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(`\u201C${hostileQuery}\u201D`),
    ).toBeInTheDocument();

    // 1-click Reset all filters restores full 1,000-study ledger
    const resetButtons = screen.getAllByRole("button", {
      name: "Reset all filters",
    });
    fireEvent.click(resetButtons[resetButtons.length - 1]);
    expect(
      screen.getByText("Showing 1\u201350 of 1,000 studies"),
    ).toBeInTheDocument();
  });

  it("supports the Journal facet select, enforces WCAG SC 2.5.3 Label-in-Name on all selects, and wraps long Flag chips cleanly with accessible labels", async () => {
    const studies = await getStudiesIndex();
    navMocks.pathname = "/studies";
    navMocks.searchParams = new URLSearchParams(
      "flag=SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
    );

    const { container } = render(<StudiesLedgerClient studies={studies} />);

    // Every <select> derives its accessible name from <label htmlFor> with no conflicting aria-label
    for (const select of Array.from(container.querySelectorAll("select"))) {
      expect(select.getAttribute("aria-label")).toBeNull();
    }

    // Journal <select> filters accurately and pushes journal=... to router.replace
    const journalSelect = screen.getByLabelText("Journal");
    expect(journalSelect.tagName).toBe("SELECT");
    fireEvent.change(journalSelect, { target: { value: "Econometrica" } });
    expect(navMocks.replace).toHaveBeenCalledWith(
      expect.stringContaining("journal=Econometrica"),
      { scroll: false },
    );

    // Dismissible Flag chip satisfies strict WCAG 2.1 SC 2.5.3 (no aria-label override, .sr-only "Remove", break-all)
    const flagChip = screen.getByRole("button", {
      name: "Remove Flag: SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
    });
    expect(flagChip.getAttribute("aria-label")).toBeNull();
    expect(flagChip.querySelector(".sr-only")?.textContent).toBe("Remove");
    expect(flagChip.textContent).toContain(
      "Flag: SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
    );
    expect(flagChip.className).toContain("relative");
    expect(flagChip.className).toContain("break-all");
    expect(flagChip.className).toContain("max-w-full");
    const hiddenCross = flagChip.querySelector('[aria-hidden="true"]');
    expect(hiddenCross?.textContent).toBe("×");

    fireEvent.click(flagChip);
    expect(
      screen.queryByRole("button", {
        name: "Remove Flag: SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
      }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByText("Showing 1\u201350 of 110 studies"),
    ).toBeInTheDocument();
  });

  it("prevents zombie overrides and active URL hijacks across Filter->Return, Search->Return, and Reset->Revisit round trips", async () => {
    const studies = await getStudiesIndex();
    vi.useFakeTimers();
    navMocks.pathname = "/studies";
    navMocks.searchParams = new URLSearchParams();

    // 1. Filter on "" -> commit ?field=... -> return to "" => restores field="" and 1,000 studies
    const { rerender } = render(<StudiesLedgerClient studies={studies} />);
    const fieldSelect = screen.getByLabelText("Field") as HTMLSelectElement;
    fireEvent.change(fieldSelect, {
      target: { value: "Asset Pricing & Corporate Finance" },
    });
    expect(
      screen.getByText("Showing 1\u201350 of 285 studies"),
    ).toBeInTheDocument();

    navMocks.searchParams = new URLSearchParams(
      "field=Asset+Pricing+%26+Corporate+Finance",
    );
    rerender(<StudiesLedgerClient studies={studies} />);
    expect(fieldSelect.value).toBe("Asset Pricing & Corporate Finance");

    navMocks.searchParams = new URLSearchParams();
    rerender(<StudiesLedgerClient studies={studies} />);
    expect(fieldSelect.value).toBe("");
    expect(
      screen.getByText("Showing 1\u201350 of 1,000 studies"),
    ).toBeInTheDocument();

    // 2. Search "reinhart" on "" -> commit ?q=reinhart -> clear spy -> return to "" -> advance 300ms => NO URL hijack
    const searchBox = screen.getByRole("searchbox") as HTMLInputElement;
    fireEvent.change(searchBox, { target: { value: "reinhart" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=reinhart", {
      scroll: false,
    });

    navMocks.searchParams = new URLSearchParams("q=reinhart");
    rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams();
    rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(searchBox.value).toBe("");
    expect(
      screen.getByText("Showing 1\u201350 of 1,000 studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();

    // 3. Land on ?field=... -> click Reset -> commit "" -> revisit ?field=... => honours ?field=...
    navMocks.searchParams = new URLSearchParams(
      "field=Asset+Pricing+%26+Corporate+Finance",
    );
    rerender(<StudiesLedgerClient studies={studies} />);
    expect(
      screen.getByText("Showing 1\u201350 of 285 studies"),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    navMocks.searchParams = new URLSearchParams();
    rerender(<StudiesLedgerClient studies={studies} />);
    expect(
      screen.getByText("Showing 1\u201350 of 1,000 studies"),
    ).toBeInTheDocument();

    navMocks.searchParams = new URLSearchParams(
      "field=Asset+Pricing+%26+Corporate+Finance",
    );
    rerender(<StudiesLedgerClient studies={studies} />);
    expect(fieldSelect.value).toBe("Asset Pricing & Corporate Finance");
    expect(
      screen.getByText("Showing 1\u201350 of 285 studies"),
    ).toBeInTheDocument();
  });

  it("preserves trailing spaces, survives in-flight keystrokes on stale commits, and keeps ?page=2 synced on edits", async () => {
    const studies = await getStudiesIndex();
    vi.useFakeTimers();
    navMocks.pathname = "/studies";
    navMocks.searchParams = new URLSearchParams();

    const { rerender } = render(<StudiesLedgerClient studies={studies} />);
    const searchBox = screen.getByRole("searchbox") as HTMLInputElement;

    // 1. Trailing space preserved across debounced router.replace commit
    fireEvent.change(searchBox, { target: { value: "debt " } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=debt", {
      scroll: false,
    });
    navMocks.searchParams = new URLSearchParams("q=debt");
    rerender(<StudiesLedgerClient studies={studies} />);
    expect(searchBox.value).toBe("debt ");

    fireEvent.change(searchBox, { target: { value: `${searchBox.value}growth` } });
    expect(searchBox.value).toBe("debt growth");

    // 2. Keystrokes typed while router.replace is in flight survive stale commit
    navMocks.searchParams = new URLSearchParams();
    rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();

    fireEvent.change(searchBox, { target: { value: "rei" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=rei", {
      scroll: false,
    });

    // User types "n" BEFORE ?q=rei commits
    fireEvent.change(searchBox, { target: { value: "rein" } });
    navMocks.searchParams = new URLSearchParams("q=rei");
    rerender(<StudiesLedgerClient studies={studies} />);
    expect(searchBox.value).toBe("rein");

    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=rein", {
      scroll: false,
    });

    // 3. Starting on ?page=2, typing "r" then clearing before 220ms reconciles URL back to /studies
    navMocks.searchParams = new URLSearchParams("page=2");
    rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();
    expect(screen.getByText("Page 2 of 20")).toBeInTheDocument();

    fireEvent.change(searchBox, { target: { value: "r" } });
    fireEvent.change(searchBox, { target: { value: "" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies", {
      scroll: false,
    });

    // 4. Starting on ?q=market&page=2, adding a trailing space keeps page at 2
    navMocks.searchParams = new URLSearchParams("q=market&page=2");
    rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();
    expect(screen.getByText(/^Page 2 of /)).toBeInTheDocument();

    fireEvent.change(searchBox, { target: { value: "market " } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(searchBox.value).toBe("market ");
    expect(screen.getByText(/^Page 2 of /)).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
  });

  it("handles coalesced A->B->A, rapid ''->A->'' cancels (both futures), cancel-then-reselect, and search-box cancel on StudiesLedgerClient", async () => {
    const studies = await getStudiesIndex();
    vi.useFakeTimers();
    navMocks.pathname = "/studies";

    const fieldA = "Asset Pricing & Corporate Finance";
    const fieldB = "Econometrics & Methods";
    const qsA = "field=Asset+Pricing+%26+Corporate+Finance";
    const qsB = "field=Econometrics+%26+Methods";

    // 1a. Coalesced discrete A -> B -> A before commit => subsequent external B adopts B cleanly
    navMocks.searchParams = new URLSearchParams();
    const view1a = render(<StudiesLedgerClient studies={studies} />);
    const select1a = screen.getByLabelText("Field") as HTMLSelectElement;
    fireEvent.change(select1a, { target: { value: fieldA } });
    fireEvent.change(select1a, { target: { value: fieldB } });
    fireEvent.change(select1a, { target: { value: fieldA } });
    navMocks.searchParams = new URLSearchParams(qsA);
    view1a.rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsB);
    view1a.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select1a.value).toBe(fieldB);
    expect(
      screen.getByText("Showing 1\u201350 of 132 studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view1a.unmount();

    // 1b. Coalesced search "debt" -> "debt growth" -> "debt " (trailing space preserved) => external q=debt+growth adopts cleanly
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view1b = render(<StudiesLedgerClient studies={studies} />);
    const search1b = screen.getByRole("searchbox") as HTMLInputElement;
    fireEvent.change(search1b, { target: { value: "debt" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    fireEvent.change(search1b, { target: { value: "debt growth" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    fireEvent.change(search1b, { target: { value: "debt " } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace.mock.calls.map((call) => call[0])).toEqual([
      "/studies?q=debt",
      "/studies?q=debt+growth",
      "/studies?q=debt",
    ]);
    navMocks.searchParams = new URLSearchParams("q=debt");
    view1b.rerender(<StudiesLedgerClient studies={studies} />);
    expect(search1b.value).toBe("debt ");
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("q=debt+growth");
    view1b.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(search1b.value).toBe("debt growth");
    expect(navMocks.replace).not.toHaveBeenCalled();
    view1b.unmount();

    // 2a. Rapid cancel "" -> A -> "" Future 1: stale A commits => stays reset, reconciles to /studies, then later external A adopts A
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2a = render(<StudiesLedgerClient studies={studies} />);
    const select2a = screen.getByLabelText("Field") as HTMLSelectElement;
    fireEvent.change(select2a, { target: { value: fieldA } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies", {
      scroll: false,
    });
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsA);
    view2a.rerender(<StudiesLedgerClient studies={studies} />);
    expect(select2a.value).toBe("");
    expect(
      screen.getByText("Showing 1\u201350 of 1,000 studies"),
    ).toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies", {
      scroll: false,
    });

    navMocks.searchParams = new URLSearchParams();
    view2a.rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsA);
    view2a.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select2a.value).toBe(fieldA);
    expect(
      screen.getByText("Showing 1\u201350 of 285 studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view2a.unmount();

    // 2b. Rapid cancel "" -> A -> "" Future 2: preempted A never commits => 220ms drain with 0 extra replace calls => later external A adopts A
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2b = render(<StudiesLedgerClient studies={studies} />);
    const select2b = screen.getByLabelText("Field") as HTMLSelectElement;
    fireEvent.change(select2b, { target: { value: fieldA } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    navMocks.replace.mockClear();

    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(navMocks.replace).not.toHaveBeenCalled();

    navMocks.searchParams = new URLSearchParams(qsA);
    view2b.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select2b.value).toBe(fieldA);
    expect(
      screen.getByText("Showing 1\u201350 of 285 studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view2b.unmount();

    // 2c. Cancel-then-reselect ("" -> A -> Reset -> A before commit): reselection is NOT suppressed
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2c = render(<StudiesLedgerClient studies={studies} />);
    const select2c = screen.getByLabelText("Field") as HTMLSelectElement;
    fireEvent.change(select2c, { target: { value: fieldA } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    fireEvent.change(select2c, { target: { value: fieldA } });
    expect(navMocks.replace.mock.calls.map((call) => call[0])).toEqual([
      `/studies?${qsA}`,
      "/studies",
      `/studies?${qsA}`,
    ]);
    view2c.unmount();

    // 2d. Search-box cancel before commit ("" -> "debt" (+250ms) -> "" + drain) => later external ?q=debt adopts cleanly
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2d = render(<StudiesLedgerClient studies={studies} />);
    const search2d = screen.getByRole("searchbox") as HTMLInputElement;
    fireEvent.change(search2d, { target: { value: "debt" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=debt", {
      scroll: false,
    });
    fireEvent.change(search2d, { target: { value: "" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/studies", {
      scroll: false,
    });
    navMocks.replace.mockClear();

    // Second 220ms window drains queued ["q=debt"] with 0 extra router.replace calls
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).not.toHaveBeenCalled();

    navMocks.searchParams = new URLSearchParams("q=debt");
    view2d.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(search2d.value).toBe("debt");
    expect(navMocks.replace).not.toHaveBeenCalled();
    view2d.unmount();
  }, 15_000);

  it("handles partial commits, non-canonical URLs, multi-step cancel stale commits, zero-results break-words, and print hygiene on StudiesLedgerClient", async () => {
    const studies = await getStudiesIndex();
    vi.useFakeTimers();
    navMocks.pathname = "/studies";

    const fieldA = "Asset Pricing & Corporate Finance";
    const fieldB = "Econometrics & Methods";
    const fieldC = "Fiscal Policy & Public Finance";
    const qsA = "field=Asset+Pricing+%26+Corporate+Finance";
    const qsB = "field=Econometrics+%26+Methods";
    const qsC = "field=Fiscal+Policy+%26+Public+Finance";

    // 3. Partial / skipped commit (A -> B -> C, A commits then C commits skipping B => later external B adopts B)
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view3 = render(<StudiesLedgerClient studies={studies} />);
    const select3 = screen.getByLabelText("Field") as HTMLSelectElement;
    fireEvent.change(select3, { target: { value: fieldA } });
    fireEvent.change(select3, { target: { value: fieldB } });
    fireEvent.change(select3, { target: { value: fieldC } });
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsA);
    view3.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(select3.value).toBe(fieldC);
    expect(
      screen.getByText("Showing 1\u201335 of 35 studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();

    navMocks.searchParams = new URLSearchParams(qsC);
    view3.rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsB);
    view3.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select3.value).toBe(fieldB);
    expect(
      screen.getByText("Showing 1\u201350 of 132 studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view3.unmount();

    // 4. Non-canonical URL (?foo=bar&field=A): 0 unsolicited replace, and B -> A does NOT prematurely drain before canonical A commits
    navMocks.searchParams = new URLSearchParams(`foo=bar&${qsA}`);
    navMocks.replace.mockClear();
    const view4 = render(<StudiesLedgerClient studies={studies} />);
    const select4 = screen.getByLabelText("Field") as HTMLSelectElement;
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(navMocks.replace).not.toHaveBeenCalled();

    fireEvent.change(select4, { target: { value: fieldB } });
    fireEvent.change(select4, { target: { value: fieldA } });
    act(() => {
      vi.advanceTimersByTime(300);
    });
    // Late commit of B proves queue did NOT prematurely drain while waiting for canonical A
    navMocks.searchParams = new URLSearchParams(qsB);
    view4.rerender(<StudiesLedgerClient studies={studies} />);
    expect(select4.value).toBe(fieldA);

    navMocks.searchParams = new URLSearchParams(qsA);
    view4.rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsB);
    view4.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select4.value).toBe(fieldB);
    expect(navMocks.replace).not.toHaveBeenCalled();
    view4.unmount();

    // 5. Multi-step cancel + partial stale commits ("" -> A -> B -> C -> Reset -> A commits -> B commits -> reselect C NOT suppressed)
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view5 = render(<StudiesLedgerClient studies={studies} />);
    const select5 = screen.getByLabelText("Field") as HTMLSelectElement;
    fireEvent.change(select5, { target: { value: fieldA } });
    fireEvent.change(select5, { target: { value: fieldB } });
    fireEvent.change(select5, { target: { value: fieldC } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsA);
    view5.rerender(<StudiesLedgerClient studies={studies} />);
    expect(select5.value).toBe("");
    navMocks.searchParams = new URLSearchParams(qsB);
    view5.rerender(<StudiesLedgerClient studies={studies} />);
    expect(select5.value).toBe("");

    fireEvent.change(select5, { target: { value: fieldC } });
    expect(navMocks.replace).toHaveBeenCalledWith(`/studies?${qsC}`, {
      scroll: false,
    });
    navMocks.searchParams = new URLSearchParams(qsC);
    view5.rerender(<StudiesLedgerClient studies={studies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams(qsA);
    view5.rerender(<StudiesLedgerClient studies={studies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select5.value).toBe(fieldA);
    expect(navMocks.replace).not.toHaveBeenCalled();
    view5.unmount();

    // 6. Zero-results echo <p> carries break-words + dco-prose, while screen-only controls carry data-print-hide="true" and status count stays printable
    navMocks.searchParams = new URLSearchParams(
      "flag=SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS&audit=Retracted+%2F+Major+Data+Error",
    );
    const view6 = render(<StudiesLedgerClient studies={studies} />);
    const zeroRegion = screen.getByRole("region", {
      name: "No matching studies",
    });
    const echoParagraph = within(zeroRegion).getByText(
      /Flag code: SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS/,
    );
    expect(echoParagraph.tagName).toBe("P");
    expect(echoParagraph.className).toContain("break-words");
    expect(echoParagraph.className).toContain("dco-prose");

    const statusCount = screen.getByText("0 matching studies");
    expect(statusCount.tagName).toBe("P");
    expect(statusCount.getAttribute("role")).toBe("status");
    expect(statusCount.closest('[data-print-hide="true"]')).toBeNull();
    expect(
      screen.getByLabelText("Field").closest('[data-print-hide="true"]'),
    ).not.toBeNull();
    expect(
      screen.getByLabelText("Sort by").closest('[data-print-hide="true"]'),
    ).not.toBeNull();
    expect(
      screen
        .getByRole("button", {
          name: "Remove Flag: SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
        })
        .closest('[data-print-hide="true"]'),
    ).not.toBeNull();
    view6.unmount();
  });

  it("cancels and suppresses pending debounced router.replace when clicking an outbound study Link before 220ms while preserving normal search URL sync", async () => {
    const studies = await getStudiesIndex();
    vi.useFakeTimers();
    navMocks.pathname = "/studies";
    navMocks.searchParams = new URLSearchParams();

    // Mirror Next.js <Link> bubble-phase preventDefault so jsdom does not attempt full-document navigation
    const preventJsdomNav = (event: MouseEvent): void => {
      event.preventDefault();
    };
    document.addEventListener("click", preventJsdomNav);

    try {
      const { container, unmount } = render(
        <StudiesLedgerClient studies={studies} />,
      );
      const searchBox = screen.getByRole("searchbox") as HTMLInputElement;

      // 1. Typing "Reinhart" and clicking outbound dossier <Link> before 220ms cancels/suppresses router.replace
      fireEvent.change(searchBox, { target: { value: "Reinhart" } });
      const rrLink = container.querySelector(
        'a[href="/studies/reinhart-2010-growth-time-debt"]',
      ) as HTMLAnchorElement | null;
      expect(rrLink).not.toBeNull();

      act(() => {
        vi.advanceTimersByTime(100);
      });
      fireEvent.pointerDown(rrLink!, { button: 0 });
      fireEvent.click(rrLink!, { button: 0 });

      act(() => {
        vi.advanceTimersByTime(500);
      });
      expect(navMocks.replace).not.toHaveBeenCalled();

      // 2. Subsequent search without outbound click resumes normal debounced router.replace(..., { scroll: false })
      fireEvent.change(searchBox, { target: { value: "CoVaR" } });
      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(navMocks.replace).toHaveBeenCalledTimes(1);
      expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=CoVaR", {
        scroll: false,
      });

      // 3. Modifier-key click (new tab via Ctrl/Meta) does NOT suppress debounced URL sync
      navMocks.replace.mockClear();
      fireEvent.change(searchBox, { target: { value: "Reinhart" } });
      const rrLinkAgain = container.querySelector(
        'a[href="/studies/reinhart-2010-growth-time-debt"]',
      ) as HTMLAnchorElement | null;
      expect(rrLinkAgain).not.toBeNull();
      fireEvent.click(rrLinkAgain!, { button: 0, ctrlKey: true });

      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(navMocks.replace).toHaveBeenCalledTimes(1);
      expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=Reinhart", {
        scroll: false,
      });

      // 4. pointerdown-only (dragged off without click) cancels imminent timer without locking subsequent search sync
      navMocks.replace.mockClear();
      fireEvent.change(searchBox, { target: { value: "debt" } });
      const debtLink = container.querySelector(
        'tbody a[href^="/studies/"]',
      ) as HTMLAnchorElement | null;
      expect(debtLink).not.toBeNull();
      fireEvent.pointerDown(debtLink!, { button: 0 });
      act(() => {
        vi.advanceTimersByTime(300);
      });
      expect(navMocks.replace).not.toHaveBeenCalled();

      fireEvent.change(searchBox, { target: { value: "debt growth" } });
      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(navMocks.replace).toHaveBeenCalledTimes(1);
      expect(navMocks.replace).toHaveBeenLastCalledWith(
        "/studies?q=debt+growth",
        { scroll: false },
      );

      unmount();
    } finally {
      document.removeEventListener("click", preventJsdomNav);
    }
  });
});

describe("/studies/[slug] — Study Dossier", () => {
  it("exports dynamicParams=true, 234 static slugs, paper metadata, and calls notFound() on unknown slugs", async () => {
    expect(studyDynamicParams).toBe(true);

    const staticParams = await generateStudyStaticParams();
    expect(staticParams).toHaveLength(234);
    const slugSet = new Set(staticParams.map((entry) => entry.slug));
    expect(slugSet.size).toBe(234);
    expect(slugSet.has("reinhart-2010-growth-time-debt")).toBe(true);
    expect(
      slugSet.has("miguel-2004-worms-identifying-impacts-education-health"),
    ).toBe(true);
    expect(
      slugSet.has("balassa-1964-purchasing-power-parity-doctrine-reappraisal"),
    ).toBe(true);

    const rrMeta = await generateStudyMetadata({
      params: Promise.resolve({ slug: "reinhart-2010-growth-time-debt" }),
    });
    expect(String(rrMeta.title)).toContain("Growth in a Time of Debt");
    expect(String(rrMeta.description).length).toBeGreaterThanOrEqual(25);

    const covarMeta = await generateStudyMetadata({
      params: Promise.resolve({ slug: "adrian-2016-covar" }),
    });
    expect(String(covarMeta.title)).toBe("CoVaR (2016)");

    const missingMeta = await generateStudyMetadata({
      params: Promise.resolve({ slug: "does-not-exist-xyz" }),
    });
    expect(String(missingMeta.title)).toContain("Not Found");

    await expect(
      StudyDossierPage({
        params: Promise.resolve({ slug: "does-not-exist-xyz" }),
      }),
    ).rejects.toThrow("NEXT_NOT_FOUND");
    expect(navMocks.notFound).toHaveBeenCalledTimes(1);
  });

  it("renders Reinhart-Rogoff dossier with DOI, citation chart, coding-error evidence, Herndon critique, and linked REP-19 verbatim verdict", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("[]", { status: 503 })),
    );

    const element = await StudyDossierPage({
      params: Promise.resolve({ slug: "reinhart-2010-growth-time-debt" }),
    });
    const { container } = render(
      <QuickJumpProvider>{element}</QuickJumpProvider>,
    );

    expect(container.querySelectorAll("h1")).toHaveLength(1);
    expect(
      screen.getByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();

    // Exact comma-formatted OpenAlex citations & clickable DOI/NBER/OpenAlex
    expect(screen.getByText("4,590")).toBeInTheDocument();
    const doiLink = screen.getByRole("link", {
      name: "10.1257/aer.100.2.573",
    });
    expect(doiLink).toHaveAttribute(
      "href",
      "https://doi.org/10.1257/aer.100.2.573",
    );
    expect(screen.getByRole("link", { name: "w15639" })).toHaveAttribute(
      "href",
      "https://www.nber.org/papers/w15639",
    );

    // Citation trajectory plate uses integer formatting (no ".0 citations")
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "Annual citation trajectory across indexed years",
      }),
    ).toBeInTheDocument();
    expect(container.textContent).not.toContain(".0 citations");
    assertCitationDirectLabel(container);

    // Inline linked replication callout shows REP-19 + verbatim verdict string
    expect(
      screen.getByText("Verdict: Data Revised / Method Contested"),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", {
        name: /Inspect full live replication plate/i,
      }),
    ).toHaveAttribute(
      "href",
      "/replications/rep-19-reinhart-rogoff-debt-growth-threshold",
    );

    // All 4 flags rendered with data-flag-code & zero [object Object] leaks
    expect(
      container.querySelectorAll("article[data-flag-code]"),
    ).toHaveLength(4);
    const codingErrorArticle = container.querySelector(
      'article[data-flag-code="DOCUMENTED_DATA_CODING_ERROR"]',
    );
    expect(codingErrorArticle).not.toBeNull();
    const flagCodeSpan = within(codingErrorArticle as HTMLElement).getByText(
      "DOCUMENTED_DATA_CODING_ERROR",
    );
    expect(flagCodeSpan.className).toContain("min-w-0");
    expect(flagCodeSpan.className).toContain("break-all");
    expect(container.textContent).not.toContain("[object Object]");

    // Published critique DOI clickable, BibTeX/JSON exports present & action bar print-hidden
    expect(
      container.querySelector('a[href="https://doi.org/10.1093/cje/bet075"]'),
    ).not.toBeNull();
    expect(
      screen.getByRole("button", { name: "Export BibTeX" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Export JSON" }),
    ).toBeInTheDocument();
    const backToLedgerLink = screen.getByRole("link", {
      name: "Back to ledger",
    });
    expect(
      backToLedgerLink.closest('[data-print-hide="true"]'),
    ).not.toBeNull();

    // Sub-0.001 p_value_modern renders "< 0.001" (never literal "0") and delta_pct renders signed %
    const dataRevisedArticle = container.querySelector(
      'article[data-flag-code="LIVE_REPLICATED_DATA_REVISED"]',
    );
    expect(dataRevisedArticle).not.toBeNull();
    expect(dataRevisedArticle?.textContent).toContain("<\u00A00.001");
    expect(dataRevisedArticle?.textContent).toContain("\u221251.2%");
    const pValueRow = Array.from(
      dataRevisedArticle?.querySelectorAll("tr") ?? [],
    ).find((tr) => tr.textContent?.includes("P value modern"));
    expect(pValueRow?.querySelector("td")?.textContent?.trim()).toBe(
      "<\u00A00.001",
    );
  });

  it("formats sub-0.001 structural_break_p_value and signed delta_pct cleanly on Taylor (1993)", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("[]", { status: 503 })),
    );

    const element = await StudyDossierPage({
      params: Promise.resolve({
        slug: "taylor-1993-discretion-versus-policy-rules-practice",
      }),
    });
    const { container } = render(
      <QuickJumpProvider>{element}</QuickJumpProvider>,
    );
    assertCitationDirectLabel(container);

    const regimeArticle = container.querySelector(
      'article[data-flag-code="REGIME_EXTRAPOLATION_FALLACY"]',
    );
    expect(regimeArticle).not.toBeNull();
    const rows = Array.from(regimeArticle?.querySelectorAll("tr") ?? []);
    const breakPValueCell = rows
      .find((tr) => tr.textContent?.includes("Structural break p value"))
      ?.querySelector("td")
      ?.textContent?.trim();
    const modernPValueCell = rows
      .find((tr) => tr.textContent?.includes("P value modern"))
      ?.querySelector("td")
      ?.textContent?.trim();
    const deltaPctCell = rows
      .find((tr) => tr.textContent?.includes("Delta pct"))
      ?.querySelector("td")
      ?.textContent?.trim();

    expect(breakPValueCell).toBe("<\u00A00.001");
    expect(modernPValueCell).toBe("0.553");
    expect(deltaPctCell).toBe("\u221287.2%");
  });

  it("handles clean 0-flag dossier (CoVaR), pre-digital null abstract + pre-1995 exemption (Jensen 1976), retracted cited work (Dechow 2010), and null-DOI critique (Fama 1993)", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("[]", { status: 503 })),
    );

    // 1. Clean 0-flag study (CoVaR)
    const covarEl = await StudyDossierPage({
      params: Promise.resolve({ slug: "adrian-2016-covar" }),
    });
    const covarView = render(
      <QuickJumpProvider>{covarEl}</QuickJumpProvider>,
    );
    expect(
      within(covarView.container).getByRole("heading", { level: 1 }),
    ).toHaveTextContent("CoVaR");
    expect(
      within(covarView.container).getByText(
        /No publisher retractions, documented coding errors/i,
      ),
    ).toBeInTheDocument();
    assertCitationDirectLabel(covarView.container);
    covarView.unmount();

    // 2. Null abstract & pre-1995 exemption (Jensen 1976) — must NOT print literal LOW_REFERENCE_RESOLUTION
    const jensenEl = await StudyDossierPage({
      params: Promise.resolve({
        slug: "jensen-1976-theory-firm-managerial-behavior-agency",
      }),
    });
    const jensenView = render(
      <QuickJumpProvider>{jensenEl}</QuickJumpProvider>,
    );
    const abstractSection = jensenView.container.querySelector(
      '[data-section="abstract"]',
    );
    expect(abstractSection?.textContent).toContain(
      "Abstract unavailable in upstream pre-digital index.",
    );
    expect(jensenView.container.textContent).toContain(
      "Exempt from automated DOI resolution threshold (pre-1995 publication or fewer than 10 Crossref references).",
    );
    expect(jensenView.container.textContent).not.toContain(
      "LOW_REFERENCE_RESOLUTION",
    );
    assertCitationDirectLabel(jensenView.container);
    jensenView.unmount();

    // 3. Cited retracted work attribution (Dechow 2010)
    const dechowEl = await StudyDossierPage({
      params: Promise.resolve({
        slug: "dechow-2010-understanding-earnings-quality-review-proxies",
      }),
    });
    const dechowView = render(
      <QuickJumpProvider>{dechowEl}</QuickJumpProvider>,
    );
    expect(
      dechowView.container.querySelector(
        'a[href="https://doi.org/10.1111/j.1475-679x.2007.00265.x"]',
      ),
    ).not.toBeNull();
    expect(dechowView.container.textContent).toContain(
      "Retraction Watch reason for cited work:",
    );
    expect(dechowView.container.textContent).not.toContain("[object Object]");
    assertCitationDirectLabel(dechowView.container);
    dechowView.unmount();

    // 4. Published critique with doi: null & citations: null (Fama-French 1993)
    const famaEl = await StudyDossierPage({
      params: Promise.resolve({
        slug: "fama-1993-common-risk-factors-returns-stocks",
      }),
    });
    const famaView = render(
      <QuickJumpProvider>{famaEl}</QuickJumpProvider>,
    );
    expect(
      famaView.container.querySelector('a[href*="doi.org/null"]'),
    ).toBeNull();
    expect(famaView.container.textContent).not.toContain("[object Object]");
    assertCitationDirectLabel(famaView.container);
    famaView.unmount();
  });
});

describe("/audit — Forensic Integrity Hub & AuditHubClient", () => {
  it("renders dynamic counts, all 5 epistemic tiers, 3 DCO plates (scaled field % + Audit Pillar alluvial column), and download links", async () => {
    expect(String(auditMetadata.title).length).toBeGreaterThanOrEqual(10);
    expect(String(auditMetadata.description).length).toBeGreaterThanOrEqual(25);

    navMocks.pathname = "/audit";
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("[]", { status: 503 })),
    );

    const [auditSummary, element] = await Promise.all([
      getAuditSummary(),
      AuditPage(),
    ]);
    expect(auditSummary).not.toBeNull();

    const { container } = render(
      <QuickJumpProvider>{element}</QuickJumpProvider>,
    );

    expect(container.querySelectorAll("h1")).toHaveLength(1);
    const counters = Array.from(container.querySelectorAll(".dco-display")).map(
      (node) => node.textContent?.trim(),
    );
    expect(counters).toEqual(["1,000", "49", "23", "583"]);

    // All 5 Epistemic Provenance Tiers explicitly rendered
    expect(
      screen.getAllByText("Official Retraction / Publisher Notice").length,
    ).toBeGreaterThanOrEqual(1);
    expect(
      screen.getAllByText("Published Peer-Reviewed Critique / Coding Error")
        .length,
    ).toBeGreaterThanOrEqual(1);
    expect(
      screen.getAllByText("Live Empirical Replication Divergence").length,
    ).toBeGreaterThanOrEqual(1);
    expect(
      screen.getAllByText("Automated Bibliographic / Reference Check").length,
    ).toBeGreaterThanOrEqual(1);
    expect(
      screen.getAllByText("Evidence-Grounded Methodological Risk").length,
    ).toBeGreaterThanOrEqual(1);

    // Scaled percentage label on Field Flag Rates chart (0.7727 * 100 => 77.3%, NOT 0.8%)
    expect(container.textContent).toContain("77.3%");

    // Alluvial flow uses overridden "Audit Pillar" middle column header, British English labels, and srTable
    const alluvialSection = screen.getByRole("region", {
      name: "Audit blast radius flow",
    });
    expect(alluvialSection.textContent).toContain("Flag Category");
    expect(alluvialSection.textContent).toContain("Audit Pillar");
    expect(alluvialSection.textContent).toContain("Affected Fields");
    expect(alluvialSection.textContent).toContain("Labour & Demographics");
    expect(alluvialSection.textContent).toContain("Ind. Org. & Behavioural");
    expect(alluvialSection.textContent).not.toContain("Labor Markets");
    expect(alluvialSection.textContent).not.toContain("Industrial Organization");
    expect(alluvialSection.textContent).not.toContain("…");
    expect(
      within(alluvialSection).getByText(
        "Non-informational audit flags traced from flag category through audit pillar to affected economic discipline",
      ),
    ).toBeInTheDocument();
    expect(container.querySelectorAll("svg").length).toBeGreaterThanOrEqual(3);
    assertZeroEllipsisSvgLabels(container);

    // Bulk download links
    expect(
      container.querySelector('a[href="/data/downloads/audit-flags.csv"]'),
    ).not.toBeNull();
    expect(
      container.querySelector('a[href="/data/downloads/audit-flags.json"]'),
    ).not.toBeNull();
    expect(
      container.querySelector('a[href="/methodology#downloads"]'),
    ).not.toBeNull();
  });

  it("coerces invalid URL params, filters by severity/pillar/tier, sorts CRITICAL studies first, and resets empty results", async () => {
    const studies = await getStudiesIndex();
    const flaggedStudies = studies.filter((s) => s.flag_count > 0);
    navMocks.pathname = "/audit";
    navMocks.searchParams = new URLSearchParams(
      "severity=__bad__&pillar=__bad__&tier=__bad__&page=-99",
    );

    const { container } = render(
      <AuditHubClient flaggedStudies={flaggedStudies} />,
    );

    expect(
      screen.getByText("Showing 1\u201350 of 583 flagged studies"),
    ).toBeInTheDocument();
    expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();

    // First two rows in default severity-descending sort must be the 2 CRITICAL coding-error studies
    const firstRowLinks = Array.from(
      container.querySelectorAll('tbody tr.dco-ledger-row th a[href^="/studies/"]'),
    )
      .slice(0, 2)
      .map((a) => a.getAttribute("href"));
    expect(firstRowLinks).toContain("/studies/reinhart-2010-growth-time-debt");
    expect(firstRowLinks).toContain(
      "/studies/miguel-2004-worms-identifying-impacts-education-health",
    );

    // Filter to CRITICAL => exact 2 studies
    fireEvent.change(screen.getByLabelText("Highest severity"), {
      target: { value: "CRITICAL" },
    });
    expect(
      screen.getByText("Showing 1\u20132 of 2 flagged studies"),
    ).toBeInTheDocument();

    // Filter to an impossible combination => zero results + reset
    fireEvent.change(screen.getByLabelText("Audit pillar"), {
      target: { value: "Retraction & Correction" },
    });
    expect(
      screen.getByText("0 matching flagged studies"),
    ).toBeInTheDocument();

    const resetBtns = screen.getAllByRole("button", {
      name: "Reset all filters",
    });
    fireEvent.click(resetBtns[resetBtns.length - 1]);
    expect(
      screen.getByText("Showing 1\u201350 of 583 flagged studies"),
    ).toBeInTheDocument();
  });

  it("satisfies WCAG SC 2.5.3 Label-in-Name and prevents zombie overrides, URL hijacks, typing races, and ?page=2 desyncs on AuditHubClient", async () => {
    const studies = await getStudiesIndex();
    const flaggedStudies = studies.filter((s) => s.flag_count > 0);
    vi.useFakeTimers();
    navMocks.pathname = "/audit";
    navMocks.searchParams = new URLSearchParams();

    const { container, rerender } = render(
      <AuditHubClient flaggedStudies={flaggedStudies} />,
    );

    // WCAG SC 2.5.3: every <select> resolves via visible <label htmlFor> with zero conflicting aria-label
    for (const select of Array.from(container.querySelectorAll("select"))) {
      expect(select.getAttribute("aria-label")).toBeNull();
    }
    const tierSelect = screen.getByLabelText("Epistemic tier") as HTMLSelectElement;
    expect(tierSelect.name).toBe("tier");

    // 1. Filter severity=CRITICAL -> commit -> external return to "" restores 583 flagged studies
    const severitySelect = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    fireEvent.change(severitySelect, { target: { value: "CRITICAL" } });
    expect(
      screen.getByText("Showing 1\u20132 of 2 flagged studies"),
    ).toBeInTheDocument();

    navMocks.searchParams = new URLSearchParams("severity=CRITICAL");
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.searchParams = new URLSearchParams();
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(severitySelect.value).toBe("");
    expect(
      screen.getByText("Showing 1\u201350 of 583 flagged studies"),
    ).toBeInTheDocument();

    // 2. Search "reinhart" -> commit ?q=reinhart -> clear spy -> return to "" -> advance 300ms => NO rogue hijack
    const searchBox = screen.getByRole("searchbox") as HTMLInputElement;
    fireEvent.change(searchBox, { target: { value: "reinhart" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/audit?q=reinhart", {
      scroll: false,
    });

    navMocks.searchParams = new URLSearchParams("q=reinhart");
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams();
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(searchBox.value).toBe("");
    expect(
      screen.getByText("Showing 1\u201350 of 583 flagged studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();

    // 3. Trailing space preserved + in-flight keystrokes survive stale commit
    fireEvent.change(searchBox, { target: { value: "debt " } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    navMocks.searchParams = new URLSearchParams("q=debt");
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(searchBox.value).toBe("debt ");

    navMocks.searchParams = new URLSearchParams();
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    fireEvent.change(searchBox, { target: { value: "rei" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    fireEvent.change(searchBox, { target: { value: "rein" } });
    navMocks.searchParams = new URLSearchParams("q=rei");
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(searchBox.value).toBe("rein");
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/audit?q=rein", {
      scroll: false,
    });

    // 4. ?page=2 type-then-backspace reconciles URL, and ?q=market&page=2 trailing space preserves page 2
    navMocks.searchParams = new URLSearchParams("page=2");
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    fireEvent.change(searchBox, { target: { value: "r" } });
    fireEvent.change(searchBox, { target: { value: "" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/audit", {
      scroll: false,
    });

    navMocks.searchParams = new URLSearchParams("q=market&page=2");
    rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();
    expect(screen.getByText(/^Page 2 of /)).toBeInTheDocument();

    fireEvent.change(searchBox, { target: { value: "market " } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(searchBox.value).toBe("market ");
    expect(screen.getByText(/^Page 2 of /)).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
  });

  it("handles coalesced A->B->A, rapid ''->A->'' cancels (both futures), cancel-then-reselect, and search-box cancel on AuditHubClient", async () => {
    const studies = await getStudiesIndex();
    const flaggedStudies = studies.filter((s) => s.flag_count > 0);
    vi.useFakeTimers();
    navMocks.pathname = "/audit";

    // 1a. Coalesced discrete HIGH -> MEDIUM -> HIGH before commit => external MEDIUM adopts MEDIUM cleanly
    navMocks.searchParams = new URLSearchParams();
    const view1a = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const select1a = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    fireEvent.change(select1a, { target: { value: "HIGH" } });
    fireEvent.change(select1a, { target: { value: "MEDIUM" } });
    fireEvent.change(select1a, { target: { value: "HIGH" } });
    navMocks.searchParams = new URLSearchParams("severity=HIGH");
    view1a.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=MEDIUM");
    view1a.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select1a.value).toBe("MEDIUM");
    expect(
      screen.getByText("Showing 1\u201350 of 91 flagged studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view1a.unmount();

    // 1b. Coalesced search "debt" -> "debt growth" -> "debt " (trailing space preserved) => external q=debt+growth adopts cleanly
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view1b = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const search1b = screen.getByRole("searchbox") as HTMLInputElement;
    fireEvent.change(search1b, { target: { value: "debt" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    fireEvent.change(search1b, { target: { value: "debt growth" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    fireEvent.change(search1b, { target: { value: "debt " } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace.mock.calls.map((call) => call[0])).toEqual([
      "/audit?q=debt",
      "/audit?q=debt+growth",
      "/audit?q=debt",
    ]);
    navMocks.searchParams = new URLSearchParams("q=debt");
    view1b.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(search1b.value).toBe("debt ");
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("q=debt+growth");
    view1b.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(search1b.value).toBe("debt growth");
    expect(navMocks.replace).not.toHaveBeenCalled();
    view1b.unmount();

    // 2a. Rapid cancel "" -> CRITICAL -> "" Future 1: stale CRITICAL commits => stays reset, reconciles to /audit, then external CRITICAL adopts CRITICAL
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2a = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const select2a = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    fireEvent.change(select2a, { target: { value: "CRITICAL" } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    expect(navMocks.replace).toHaveBeenLastCalledWith("/audit", {
      scroll: false,
    });
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=CRITICAL");
    view2a.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(select2a.value).toBe("");
    expect(
      screen.getByText("Showing 1\u201350 of 583 flagged studies"),
    ).toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/audit", {
      scroll: false,
    });

    navMocks.searchParams = new URLSearchParams();
    view2a.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=CRITICAL");
    view2a.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select2a.value).toBe("CRITICAL");
    expect(
      screen.getByText("Showing 1\u20132 of 2 flagged studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view2a.unmount();

    // 2b. Rapid cancel "" -> CRITICAL -> "" Future 2: preempted CRITICAL never commits => 220ms drain with 0 extra calls => later external CRITICAL adopts CRITICAL
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2b = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const select2b = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    fireEvent.change(select2b, { target: { value: "CRITICAL" } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    navMocks.replace.mockClear();

    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(navMocks.replace).not.toHaveBeenCalled();

    navMocks.searchParams = new URLSearchParams("severity=CRITICAL");
    view2b.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select2b.value).toBe("CRITICAL");
    expect(
      screen.getByText("Showing 1\u20132 of 2 flagged studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view2b.unmount();

    // 2c. Cancel-then-reselect ("" -> CRITICAL -> Reset -> CRITICAL before commit): NOT suppressed
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2c = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const select2c = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    fireEvent.change(select2c, { target: { value: "CRITICAL" } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    fireEvent.change(select2c, { target: { value: "CRITICAL" } });
    expect(navMocks.replace.mock.calls.map((call) => call[0])).toEqual([
      "/audit?severity=CRITICAL",
      "/audit",
      "/audit?severity=CRITICAL",
    ]);
    view2c.unmount();

    // 2d. Search-box cancel before commit ("" -> "debt" (+250ms) -> "" + drain) => later external ?q=debt adopts cleanly
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view2d = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const search2d = screen.getByRole("searchbox") as HTMLInputElement;
    fireEvent.change(search2d, { target: { value: "debt" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/audit?q=debt", {
      scroll: false,
    });
    fireEvent.change(search2d, { target: { value: "" } });
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).toHaveBeenLastCalledWith("/audit", {
      scroll: false,
    });
    navMocks.replace.mockClear();

    // Second 220ms window drains queued ["q=debt"] with 0 extra router.replace calls
    act(() => {
      vi.advanceTimersByTime(250);
    });
    expect(navMocks.replace).not.toHaveBeenCalled();

    navMocks.searchParams = new URLSearchParams("q=debt");
    view2d.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(search2d.value).toBe("debt");
    expect(navMocks.replace).not.toHaveBeenCalled();
    view2d.unmount();
  });

  it("handles partial commits, non-canonical URLs, multi-step cancel stale commits, zero-results break-words, and print hygiene on AuditHubClient", async () => {
    const studies = await getStudiesIndex();
    const flaggedStudies = studies.filter((s) => s.flag_count > 0);
    vi.useFakeTimers();
    navMocks.pathname = "/audit";

    // 3. Partial / skipped commit (CRITICAL -> HIGH -> MEDIUM, CRITICAL commits then MEDIUM commits skipping HIGH => external HIGH adopts HIGH)
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view3 = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const select3 = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    fireEvent.change(select3, { target: { value: "CRITICAL" } });
    fireEvent.change(select3, { target: { value: "HIGH" } });
    fireEvent.change(select3, { target: { value: "MEDIUM" } });
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=CRITICAL");
    view3.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(select3.value).toBe("MEDIUM");
    expect(
      screen.getByText("Showing 1\u201350 of 91 flagged studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();

    navMocks.searchParams = new URLSearchParams("severity=MEDIUM");
    view3.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=HIGH");
    view3.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select3.value).toBe("HIGH");
    expect(
      screen.getByText("Showing 1\u201338 of 38 flagged studies"),
    ).toBeInTheDocument();
    expect(navMocks.replace).not.toHaveBeenCalled();
    view3.unmount();

    // 4. Non-canonical URL (?foo=bar&severity=HIGH): 0 unsolicited replace, and MEDIUM -> HIGH does NOT prematurely drain before canonical HIGH commits
    navMocks.searchParams = new URLSearchParams("foo=bar&severity=HIGH");
    navMocks.replace.mockClear();
    const view4 = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const select4 = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(navMocks.replace).not.toHaveBeenCalled();

    fireEvent.change(select4, { target: { value: "MEDIUM" } });
    fireEvent.change(select4, { target: { value: "HIGH" } });
    act(() => {
      vi.advanceTimersByTime(300);
    });
    // Late commit of MEDIUM proves queue did NOT prematurely drain while waiting for canonical HIGH
    navMocks.searchParams = new URLSearchParams("severity=MEDIUM");
    view4.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(select4.value).toBe("HIGH");

    navMocks.searchParams = new URLSearchParams("severity=HIGH");
    view4.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=MEDIUM");
    view4.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select4.value).toBe("MEDIUM");
    expect(navMocks.replace).not.toHaveBeenCalled();
    view4.unmount();

    // 5. Multi-step cancel + partial stale commits ("" -> CRITICAL -> HIGH -> MEDIUM -> Reset -> CRITICAL commits -> HIGH commits -> reselect MEDIUM NOT suppressed)
    navMocks.searchParams = new URLSearchParams();
    navMocks.replace.mockClear();
    const view5 = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const select5 = screen.getByLabelText(
      "Highest severity",
    ) as HTMLSelectElement;
    fireEvent.change(select5, { target: { value: "CRITICAL" } });
    fireEvent.change(select5, { target: { value: "HIGH" } });
    fireEvent.change(select5, { target: { value: "MEDIUM" } });
    fireEvent.click(screen.getByRole("button", { name: "Reset all filters" }));
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=CRITICAL");
    view5.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(select5.value).toBe("");
    navMocks.searchParams = new URLSearchParams("severity=HIGH");
    view5.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    expect(select5.value).toBe("");

    fireEvent.change(select5, { target: { value: "MEDIUM" } });
    expect(navMocks.replace).toHaveBeenCalledWith("/audit?severity=MEDIUM", {
      scroll: false,
    });
    navMocks.searchParams = new URLSearchParams("severity=MEDIUM");
    view5.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    navMocks.replace.mockClear();

    navMocks.searchParams = new URLSearchParams("severity=CRITICAL");
    view5.rerender(<AuditHubClient flaggedStudies={flaggedStudies} />);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(select5.value).toBe("CRITICAL");
    expect(navMocks.replace).not.toHaveBeenCalled();
    view5.unmount();

    // 6. Zero-results echo <p> carries break-words + dco-prose, and pagination/filter controls carry data-print-hide="true" while status stays printable
    navMocks.searchParams = new URLSearchParams();
    const view6a = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const auditPagination = screen.getByRole("navigation", {
      name: "Audit dossier pagination",
    });
    expect(auditPagination).toHaveAttribute("data-print-hide", "true");
    const auditStatusCount = screen.getByText(
      "Showing 1\u201350 of 583 flagged studies",
    );
    expect(auditStatusCount.tagName).toBe("P");
    expect(auditStatusCount.getAttribute("role")).toBe("status");
    expect(auditStatusCount.closest('[data-print-hide="true"]')).toBeNull();
    expect(
      screen
        .getByLabelText("Highest severity")
        .closest('[data-print-hide="true"]'),
    ).not.toBeNull();
    expect(
      screen.getByLabelText("Audit status").closest('[data-print-hide="true"]'),
    ).not.toBeNull();
    view6a.unmount();

    navMocks.searchParams = new URLSearchParams(
      "severity=CRITICAL&q=SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
    );
    const view6b = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
    const echoSpan = screen.getByText(
      "\u201CSURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS\u201D",
    );
    const echoParagraph = echoSpan.closest("p");
    expect(echoParagraph).not.toBeNull();
    expect(echoParagraph?.className).toContain("break-words");
    expect(echoParagraph?.className).toContain("dco-prose");
    view6b.unmount();
  });

  it("cancels and suppresses pending debounced router.replace when clicking an outbound study Link before 220ms on AuditHubClient while preserving normal search URL sync", async () => {
    const studies = await getStudiesIndex();
    const flaggedStudies = studies.filter((s) => s.flag_count > 0);
    vi.useFakeTimers();
    navMocks.pathname = "/audit";
    navMocks.searchParams = new URLSearchParams();

    const preventJsdomNav = (event: MouseEvent): void => {
      event.preventDefault();
    };
    document.addEventListener("click", preventJsdomNav);

    try {
      const { container, unmount } = render(
        <AuditHubClient flaggedStudies={flaggedStudies} />,
      );
      const searchBox = screen.getByRole("searchbox") as HTMLInputElement;

      // 1. Typing "Reinhart" and clicking outbound /studies/... Link before 220ms cancels/suppresses router.replace
      fireEvent.change(searchBox, { target: { value: "Reinhart" } });
      const rrLink = container.querySelector(
        'a[href="/studies/reinhart-2010-growth-time-debt"]',
      ) as HTMLAnchorElement | null;
      expect(rrLink).not.toBeNull();

      act(() => {
        vi.advanceTimersByTime(100);
      });
      fireEvent.pointerDown(rrLink!, { button: 0 });
      fireEvent.click(rrLink!, { button: 0 });

      act(() => {
        vi.advanceTimersByTime(500);
      });
      expect(navMocks.replace).not.toHaveBeenCalled();

      // 2. Subsequent normal search without outbound click resumes debounced router.replace(..., { scroll: false })
      fireEvent.change(searchBox, { target: { value: "Miguel" } });
      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(navMocks.replace).toHaveBeenCalledTimes(1);
      expect(navMocks.replace).toHaveBeenLastCalledWith("/audit?q=Miguel", {
        scroll: false,
      });

      unmount();
    } finally {
      document.removeEventListener("click", preventJsdomNav);
    }
  });
});

describe("not-found.tsx & error.tsx", () => {
  it("renders archival 404 page with navigation links and keyboard shortcut hint", () => {
    expect(String(notFoundMetadata.title).length).toBeGreaterThanOrEqual(10);
    expect(String(notFoundMetadata.description).length).toBeGreaterThanOrEqual(
      25,
    );

    const { container } = render(<NotFound />);
    expect(container.querySelectorAll("h1")).toHaveLength(1);
    expect(
      screen.getByRole("link", { name: "Browse 1,000 studies" }),
    ).toHaveAttribute("href", "/studies");
    expect(
      screen.getByRole("link", { name: "Return to Overview" }),
    ).toHaveAttribute("href", "/");
    expect(container.textContent).toContain("⌘\u00A0K");
  });

  it("renders RouteError safely without leaking raw stack traces and invokes retry or reset", () => {
    const retrySpy = vi.fn();
    const resetSpy = vi.fn();
    const errWithDigest = Object.assign(
      new Error("SENSITIVE_INTERNAL_STACK_DETAIL"),
      { digest: "DCO-ERR-42" },
    );

    const first = render(
      <RouteError error={errWithDigest} retry={retrySpy} reset={resetSpy} />,
    );
    expect(screen.getByRole("alert")).toBeInTheDocument();
    const digestEl = screen.getByText("DCO-ERR-42");
    expect(digestEl).toBeInTheDocument();
    expect(digestEl.className).toContain("dco-mono-stat");
    expect(digestEl.className).toContain("break-all");
    expect(first.container.textContent).not.toContain(
      "SENSITIVE_INTERNAL_STACK_DETAIL",
    );

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retrySpy).toHaveBeenCalledTimes(1);
    expect(resetSpy).not.toHaveBeenCalled();
    first.unmount();

    // Long 60-character unbroken digest retains dco-mono-stat + break-all to prevent 375px horizontal overflow
    const longDigest =
      "DCOERR420123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789XYZ012";
    expect(longDigest).toHaveLength(60);
    const second = render(
      <RouteError
        error={Object.assign(new Error("INTERNAL_LONG_DIGEST_DETAIL"), {
          digest: longDigest,
        })}
        reset={resetSpy}
      />,
    );
    const longDigestEl = screen.getByText(longDigest);
    expect(longDigestEl.className).toContain("dco-mono-stat");
    expect(longDigestEl.className).toContain("break-all");
    second.unmount();

    // Falls back cleanly to reset() when retry is omitted and error is non-Error
    render(<RouteError error="unexpected string failure" reset={resetSpy} />);
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(resetSpy).toHaveBeenCalledTimes(1);
  });
});

describe("Tier 5 Adversarial Hardening — Core Routes, Hydration, Security & Edge Cases", () => {
  it("G-SEC-02: persists QuickJump datasets across hydrator unmount, deduplicates concurrent cold fetches, rejects malformed elements, and cold-hydrates NotFound", async () => {
    const [studies, replications] = await Promise.all([
      getStudiesIndex(),
      getReplicationsIndex(),
    ]);

    const makeFetchMock = (
      studiesPayload: unknown = studies,
      repsPayload: unknown = replications,
    ) =>
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("corpus-1000.json")) {
          return new Response(JSON.stringify(studiesPayload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        if (url.includes("replications-70.json")) {
          return new Response(JSON.stringify(repsPayload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response("Not Found", { status: 404 });
      });

    // 1. Persists resolved datasets synchronously across hydrator unmount (SPA transition to 404/error)
    const fetch1 = makeFetchMock();
    vi.stubGlobal("fetch", fetch1);
    const persistView = render(
      <QuickJumpProvider>
        <QuickJumpHydratorClient studies={studies} />
        <QuickJumpStoreProbe />
      </QuickJumpProvider>,
    );
    await waitFor(() => {
      expect(screen.getByTestId("qj-studies-count")).toHaveTextContent("1000");
      expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
    });

    persistView.rerender(
      <QuickJumpProvider>
        <QuickJumpStoreProbe />
      </QuickJumpProvider>,
    );
    expect(screen.getByTestId("qj-studies-count")).toHaveTextContent("1000");
    expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
    persistView.unmount();

    // 2. Concurrent sibling mounts on cold cache deduplicate to exactly 2 total fetches
    resetQuickJumpHydratorCache();
    const fetch2 = makeFetchMock();
    vi.stubGlobal("fetch", fetch2);
    const siblingView = render(
      <QuickJumpProvider>
        <QuickJumpHydratorClient />
        <QuickJumpHydratorClient />
        <QuickJumpStoreProbe />
      </QuickJumpProvider>,
    );
    await waitFor(() => {
      expect(screen.getByTestId("qj-studies-count")).toHaveTextContent("1000");
      expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
    });
    expect(fetch2).toHaveBeenCalledTimes(2);
    siblingView.unmount();

    // 3. Rejects partially malformed payload ([studies[0], null]) without caching
    resetQuickJumpHydratorCache();
    const badFetch = makeFetchMock([studies[0], null], [replications[0], null]);
    vi.stubGlobal("fetch", badFetch);
    const badView = render(
      <QuickJumpProvider>
        <QuickJumpHydratorClient />
        <QuickJumpStoreProbe />
      </QuickJumpProvider>,
    );
    await waitFor(() => {
      expect(badFetch).toHaveBeenCalledTimes(2);
    });
    expect(screen.getByTestId("qj-studies-count")).toHaveTextContent("0");
    expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("0");
    badView.unmount();

    // 4. Cold NotFound page hydrates 1,000 studies and 70 replications for ⌘K
    resetQuickJumpHydratorCache();
    const nfFetch = makeFetchMock();
    vi.stubGlobal("fetch", nfFetch);
    const nfView = render(
      <QuickJumpProvider>
        <NotFound />
        <QuickJumpStoreProbe />
      </QuickJumpProvider>,
    );
    await waitFor(() => {
      expect(screen.getByTestId("qj-studies-count")).toHaveTextContent("1000");
      expect(screen.getByTestId("qj-reps-count")).toHaveTextContent("70");
    });
    expect(nfFetch).toHaveBeenCalledTimes(2);
    nfView.unmount();
  });

  it("G-SEC-01 & G-SEC-10: cancels debounced router.replace on dco:route-navigate and keyboard-activated outbound Link clicks across StudiesLedgerClient and AuditHubClient", async () => {
    const studies = await getStudiesIndex();
    const flaggedStudies = studies.filter((s) => s.flag_count > 0);
    vi.useFakeTimers();

    const preventJsdomNav = (event: MouseEvent): void => {
      event.preventDefault();
    };
    document.addEventListener("click", preventJsdomNav);

    try {
      // StudiesLedgerClient: QuickJump dco:route-navigate cross-route cancels debounce; same-route does not lock; next input resumes
      navMocks.pathname = "/studies";
      navMocks.searchParams = new URLSearchParams();
      navMocks.replace.mockClear();
      const sView = render(<StudiesLedgerClient studies={studies} />);
      const sInput = screen.getByRole("searchbox") as HTMLInputElement;

      fireEvent.change(sInput, { target: { value: "Reinhart" } });
      act(() => {
        vi.advanceTimersByTime(80);
      });
      window.dispatchEvent(
        new CustomEvent("dco:route-navigate", {
          detail: { href: "/replications/rep-42-mehra-prescott-equity-premium-puzzle" },
        }),
      );
      act(() => {
        vi.advanceTimersByTime(500);
      });
      expect(navMocks.replace).not.toHaveBeenCalled();

      // Same-pathname event does not lock subsequent sync
      fireEvent.change(sInput, { target: { value: "Lucas" } });
      window.dispatchEvent(
        new CustomEvent("dco:route-navigate", {
          detail: { href: "/studies?q=Lucas" },
        }),
      );
      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(navMocks.replace).toHaveBeenCalledTimes(1);
      expect(navMocks.replace).toHaveBeenLastCalledWith("/studies?q=Lucas", {
        scroll: false,
      });

      // Keyboard-synthesized click on outbound link (button: 0, zero preceding pointerdown) cancels debounce
      navMocks.replace.mockClear();
      fireEvent.change(sInput, { target: { value: "Reinhart" } });
      const studyLink = sView.container.querySelector(
        'a[href="/studies/reinhart-2010-growth-time-debt"]',
      ) as HTMLAnchorElement | null;
      expect(studyLink).not.toBeNull();
      act(() => {
        vi.advanceTimersByTime(80);
      });
      fireEvent.click(studyLink!, { button: 0 });
      act(() => {
        vi.advanceTimersByTime(500);
      });
      expect(navMocks.replace).not.toHaveBeenCalled();
      sView.unmount();

      // AuditHubClient: QuickJump dco:route-navigate + keyboard-activated outbound Link click
      navMocks.pathname = "/audit";
      navMocks.searchParams = new URLSearchParams();
      navMocks.replace.mockClear();
      const aView = render(<AuditHubClient flaggedStudies={flaggedStudies} />);
      const aInput = screen.getByRole("searchbox") as HTMLInputElement;

      fireEvent.change(aInput, { target: { value: "Reinhart" } });
      act(() => {
        vi.advanceTimersByTime(80);
      });
      window.dispatchEvent(
        new CustomEvent("dco:route-navigate", {
          detail: { href: "/replications/rep-19-reinhart-rogoff-debt-growth" },
        }),
      );
      act(() => {
        vi.advanceTimersByTime(500);
      });
      expect(navMocks.replace).not.toHaveBeenCalled();

      // Same-route event does not lock next search
      fireEvent.change(aInput, { target: { value: "Miguel" } });
      window.dispatchEvent(
        new CustomEvent("dco:route-navigate", {
          detail: { href: "/audit?severity=CRITICAL" },
        }),
      );
      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(navMocks.replace).toHaveBeenCalledTimes(1);
      expect(navMocks.replace).toHaveBeenLastCalledWith("/audit?q=Miguel", {
        scroll: false,
      });

      // Keyboard-synthesized click without pointerdown cancels debounce
      navMocks.replace.mockClear();
      fireEvent.change(aInput, { target: { value: "Reinhart" } });
      const auditStudyLink = aView.container.querySelector(
        'a[href="/studies/reinhart-2010-growth-time-debt"]',
      ) as HTMLAnchorElement | null;
      expect(auditStudyLink).not.toBeNull();
      act(() => {
        vi.advanceTimersByTime(80);
      });
      fireEvent.click(auditStudyLink!, { button: 0 });
      act(() => {
        vi.advanceTimersByTime(500);
      });
      expect(navMocks.replace).not.toHaveBeenCalled();
      aView.unmount();
    } finally {
      document.removeEventListener("click", preventJsdomNav);
    }
  });

  it("G-SEC-04 & G-SEC-09: bounds >200-char and surrogate-straddling inputs cleanly and guards prototype-key facet & severity lookups", async () => {
    const studies = await getStudiesIndex();
    const straddling = `${"a".repeat(199)}\u{1F600}`;
    const long1000 = "W".repeat(1000);

    // 1. StudiesLedgerClient input bounds + surrogate safety
    navMocks.pathname = "/studies";
    navMocks.searchParams = new URLSearchParams();
    const sView = render(<StudiesLedgerClient studies={studies.slice(0, 20)} />);
    const sInput = screen.getByRole("searchbox") as HTMLInputElement;
    expect(sInput.getAttribute("maxlength")).toBe("200");

    fireEvent.change(sInput, { target: { value: long1000 } });
    expect(sInput.value).toHaveLength(200);
    expect(sView.container.textContent).toContain(`“${"W".repeat(200)}”`);

    fireEvent.change(sInput, { target: { value: straddling } });
    expect(sInput.value).toBe("a".repeat(199));
    expect(sInput.value.isWellFormed()).toBe(true);
    sView.unmount();

    // 2. AuditHubClient input bounds + surrogate safety
    navMocks.pathname = "/audit";
    navMocks.searchParams = new URLSearchParams();
    const aView = render(
      <AuditHubClient flaggedStudies={studies.filter((s) => s.flag_count > 0).slice(0, 20)} />,
    );
    const aInput = screen.getByRole("searchbox") as HTMLInputElement;
    expect(aInput.getAttribute("maxlength")).toBe("200");

    fireEvent.change(aInput, { target: { value: long1000 } });
    expect(aInput.value).toHaveLength(200);

    fireEvent.change(aInput, { target: { value: straddling } });
    expect(aInput.value).toBe("a".repeat(199));
    expect(aInput.value.isWellFormed()).toBe(true);
    aView.unmount();

    // 3. G-SEC-09 prototype-key facet values format as "(0)", never "(—)", and prototype highest_severity does not crash
    const syntheticStudies = [
      {
        ...studies[0],
        slug: "proto-study-1",
        field: "toString",
        journal: "constructor",
        audit_status: "Verified / Low Risk" as const,
        highest_severity: "toString" as unknown as null,
      },
      {
        ...studies[1],
        slug: "proto-study-2",
        field: "Macroeconomics",
        journal: "Econometrica",
        audit_status: "Changes Needed / Contested" as const,
      },
    ];
    navMocks.pathname = "/studies";
    navMocks.searchParams = new URLSearchParams(
      "audit=Changes+Needed+%2F+Contested",
    );
    const protoLedger = render(<StudiesLedgerClient studies={syntheticStudies} />);
    const fieldSelect = screen.getByLabelText("Field") as HTMLSelectElement;
    const toStringOpt = Array.from(fieldSelect.options).find(
      (opt) => opt.value === "toString",
    );
    expect(toStringOpt?.textContent).toBe("toString (0)");
    const journalSelect = screen.getByLabelText("Journal") as HTMLSelectElement;
    const ctorOpt = Array.from(journalSelect.options).find(
      (opt) => opt.value === "constructor",
    );
    expect(ctorOpt?.textContent).toBe("constructor (0)");
    protoLedger.unmount();

    navMocks.pathname = "/audit";
    navMocks.searchParams = new URLSearchParams();
    const protoAudit = render(
      <AuditHubClient
        flaggedStudies={[
          {
            ...syntheticStudies[0],
            flag_count: 1,
            flag_codes: ["DOCUMENTED_DATA_CODING_ERROR"],
          },
        ]}
      />,
    );
    expect(protoAudit.container.textContent).not.toContain("NaN");
    protoAudit.unmount();
  });

  it("G-SEC-11, F2, F6 & G-SEC-10: links /audit flag codes to /studies?flag=<code>, checks errata subtitle & singular '1 flag', and covers RouteError edge props", async () => {
    const jsx = await AuditPage();
    const { container, unmount } = render(jsx);

    // F2: Changes Needed subtitle explicitly mentions formal corrigenda/errata
    expect(container.textContent).toContain("formal corrigenda/errata");

    // F6: Blast-Radius Alluvial uses singular "1 flag" and never "1 flags"
    const alluvialSvg = container.querySelector('svg[data-alluvial-flow="true"]');
    expect(alluvialSvg).not.toBeNull();
    expect(alluvialSvg?.textContent).toContain("1\u00A0flag");
    expect(alluvialSvg?.textContent ?? "").not.toMatch(/\b1[\s\u00A0]flags\b/i);

    // G-SEC-11: Flag codes link directly to /studies?flag=<code> while keeping meta.label
    const codingErrorLinks = container.querySelectorAll(
      'a[href="/studies?flag=DOCUMENTED_DATA_CODING_ERROR"]',
    );
    expect(codingErrorLinks.length).toBeGreaterThanOrEqual(1);
    expect(codingErrorLinks[0]?.textContent).toBe("DOCUMENTED_DATA_CODING_ERROR");
    expect(
      codingErrorLinks[0]?.parentElement?.textContent,
    ).toContain("Documented data/coding error");
    unmount();

    // G-SEC-10: RouteError with null error, whitespace-only digest, and omitted callbacks
    const errNull = render(<RouteError error={null} />);
    expect(screen.getByRole("alert")).toBeInTheDocument();
    expect(errNull.container.textContent).not.toContain("Reference digest:");
    expect(() =>
      fireEvent.click(screen.getByRole("button", { name: "Try again" })),
    ).not.toThrow();
    errNull.unmount();

    const errBlankDigest = render(
      <RouteError
        error={Object.assign(new Error("hidden"), { digest: "   " })}
      />,
    );
    expect(errBlankDigest.container.textContent).not.toContain(
      "Reference digest:",
    );
    errBlankDigest.unmount();
  });
});
