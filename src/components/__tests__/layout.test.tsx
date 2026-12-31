import fs from "node:fs/promises";
import path from "node:path";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useContext, useRef, useState } from "react";
import type { AnchorHTMLAttributes, JSX, ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  AuditStatus,
  FlagSeverity,
  ReplicationSummary,
  ReplicationVerdict,
  StudyIndexItem,
} from "@/lib/types";
import { CANONICAL_ROUTES } from "@/lib/search";
import { NBSP } from "@/lib/format";

const navMocks = vi.hoisted(() => ({
  pathname: "/" as string | null,
  push: vi.fn<(href: string) => void>(),
  replace: vi.fn<(href: string) => void>(),
  prefetch: vi.fn<(href: string) => void>(),
}));

const fontMocks = vi.hoisted(() => {
  const ebGaramondCalls: unknown[] = [];
  const jetbrainsMonoCalls: unknown[] = [];
  return {
    ebGaramondCalls,
    jetbrainsMonoCalls,
    EB_Garamond: vi.fn((options?: unknown) => {
      ebGaramondCalls.push(options);
      return {
        className: "mock-eb-garamond",
        variable: "mock-font-garamond",
        style: { fontFamily: "EB Garamond, serif" },
      };
    }),
    JetBrains_Mono: vi.fn((options?: unknown) => {
      jetbrainsMonoCalls.push(options);
      return {
        className: "mock-jetbrains-mono",
        variable: "mock-font-mono",
        style: { fontFamily: "JetBrains Mono, monospace" },
      };
    }),
  };
});

vi.mock("next/navigation", () => ({
  usePathname: () => navMocks.pathname,
  useRouter: () => ({
    push: navMocks.push,
    replace: navMocks.replace,
    prefetch: navMocks.prefetch,
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
}));

vi.mock("next/link", () => ({
  default: function MockNextLink({
    href,
    children,
    ...rest
  }: {
    href: string | { pathname?: string };
    children?: ReactNode;
  } & Omit<AnchorHTMLAttributes<HTMLAnchorElement>, "href">) {
    const resolvedHref =
      typeof href === "string" ? href : (href?.pathname ?? "");
    return (
      <a href={resolvedHref} {...rest}>
        {children}
      </a>
    );
  },
}));

vi.mock("next/font/google", () => ({
  EB_Garamond: fontMocks.EB_Garamond,
  JetBrains_Mono: fontMocks.JetBrains_Mono,
}));

import * as LayoutBarrel from "@/components/layout";
import {
  BroadsheetShell,
  QuickJumpDataRegistrar,
  QuickJumpProvider,
  QuickJumpStoreContext,
  useQuickJump,
  useQuickJumpData,
} from "@/components/layout/BroadsheetShell";
import {
  ExportButton,
  resolveExportFilename,
  type ExportResult,
} from "@/components/layout/ExportButton";
import {
  Masthead,
  isRouteActive,
  normalizeRoutePath,
} from "@/components/layout/Masthead";
import { MobileNav } from "@/components/layout/MobileNav";
import { QuickJump } from "@/components/layout/QuickJump";
import {
  STATUS_BADGE_CONFIG,
  STATUS_BADGE_VARIANTS,
  StatusBadge,
  mapAuditStatusToVariant,
  mapSeverityToVariant,
  mapVerdictToVariant,
  resolveStatusBadgeVariant,
  type StatusBadgeVariant,
} from "@/components/layout/StatusBadge";
import RootLayout, { metadata, viewport } from "@/app/layout";

const SAMPLE_STUDIES: readonly StudyIndexItem[] = [
  {
    rank: 1,
    shard: 0,
    slug: "reinhart-2010-growth-debt",
    doi: "10.1257/aer.100.2.573",
    title: "Growth in a Time of Debt",
    authors_short: "Reinhart & Rogoff",
    year: 2010,
    decade: "2010s",
    journal: "American Economic Review",
    field: "Fiscal & Sovereign Debt",
    citations_openalex: 4920,
    citation_velocity: 307.5,
    study_type: "Empirical Cross-Country",
    core_claim_short:
      "Public debt above 90% of GDP associates with sharply lower median growth.",
    audit_status: "Changes Needed / Contested",
    flag_count: 3,
    highest_severity: "HIGH",
    flag_codes: ["CODING_ERROR_PUBLISHED", "SAMPLE_EXCLUSION"],
    has_retraction: false,
    cites_retracted_count: 0,
    critique_count: 2,
    replication_slug: "rep-19-reinhart-rogoff",
    replication_verdict: "Data Revised / Method Contested",
  },
  {
    rank: 2,
    shard: 0,
    slug: "jorda-2015-leveraged-bubbles",
    doi: "10.1016/j.jmoneco.2015.08.005",
    title: "Leveraged Bubbles",
    authors_short: "Jordà, Schularick & Taylor",
    year: 2015,
    decade: "2010s",
    journal: "Journal of Monetary Economics",
    field: "Banking & Credit",
    citations_openalex: 2180,
    citation_velocity: 198.2,
    study_type: "Empirical Macrohistory",
    core_claim_short:
      "Credit-fuelled housing bubbles produce deeper and longer recessions.",
    audit_status: "Verified / Low Risk",
    flag_count: 0,
    highest_severity: null,
    flag_codes: [],
    has_retraction: false,
    cites_retracted_count: 0,
    critique_count: 0,
    replication_slug: "rep-33-jorda-credit-booms",
    replication_verdict: "Confirmed",
  },
];

const SAMPLE_REPLICATIONS: readonly ReplicationSummary[] = [
  {
    id: "REP-19",
    slug: "rep-19-reinhart-rogoff",
    title: "Public debt thresholds and real GDP growth",
    paper_title: "Growth in a Time of Debt",
    paper_authors: "Reinhart & Rogoff",
    paper_year: 2010,
    paper_doi: "10.1257/aer.100.2.573",
    paper_slug: "reinhart-2010-growth-debt",
    theme: "Fiscal & Sovereign Debt",
    replication_scope: "Direct Macro/Financial Replication",
    providers: ["IMF", "FRED"],
    series_ids: ["IMF:DEBT1", "FRED:UNRATE"],
    original_window: "1946–2009",
    modern_window: "2010–2026",
    metric_name: "Mean real GDP growth (>90% debt/GDP)",
    metric_unit: "%",
    original_estimate: -0.1,
    modern_estimate: 2.1,
    delta_abs: 2.2,
    delta_pct: null,
    p_value_modern: 0.014,
    verdict: "Data Revised / Method Contested",
    verdict_rationale:
      "Spreadsheet weighting correction and modern IMF debt observations overturn the negative cliff.",
    headline_takeaway: "High debt no longer triggers an automatic growth cliff",
    sparkline: [
      { x: "2010", y: 2.1 },
      { x: "2020", y: -2.4 },
      { x: "2026", y: 2.0 },
    ],
    data_as_of: "2026-12-30",
  },
];

beforeEach(() => {
  navMocks.pathname = "/";
  navMocks.push.mockClear();
  navMocks.replace.mockClear();
  navMocks.prefetch.mockClear();
});

describe("normalizeRoutePath & isRouteActive", () => {
  it("normalises queries, hashes, duplicate slashes and trailing slashes", () => {
    expect(normalizeRoutePath("/")).toBe("/");
    expect(normalizeRoutePath("///")).toBe("/");
    expect(normalizeRoutePath("/?tab=overview")).toBe("/");
    expect(normalizeRoutePath("/studies/")).toBe("/studies");
    expect(normalizeRoutePath("///studies///?q=debt#ledger")).toBe("/studies");
    expect(normalizeRoutePath("/studies/reinhart-2010/")).toBe(
      "/studies/reinhart-2010",
    );
    expect(normalizeRoutePath(null)).toBe("");
    expect(normalizeRoutePath(undefined)).toBe("");
    expect(normalizeRoutePath("   ")).toBe("");
    // H3: trim whitespace between path base and query/hash delimiters
    expect(normalizeRoutePath("/studies   ?q=1")).toBe("/studies");
    expect(normalizeRoutePath("/audit \t #flags")).toBe("/audit");
    expect(isRouteActive("/studies   ?q=1", "/studies")).toBe(true);
  });

  it("matches exact root and nested route segments without matching sibling prefixes", () => {
    expect(isRouteActive("/", "/")).toBe(true);
    expect(isRouteActive("/?sort=rank", "/")).toBe(true);
    expect(isRouteActive("/studies", "/")).toBe(false);
    expect(isRouteActive("/audit", "/")).toBe(false);

    expect(isRouteActive("/studies", "/studies")).toBe(true);
    expect(isRouteActive("/studies/", "/studies")).toBe(true);
    expect(isRouteActive("/studies/reinhart-2010-growth-debt", "/studies")).toBe(
      true,
    );
    expect(isRouteActive("/studies?q=debt", "/studies")).toBe(true);
    expect(isRouteActive("/studies-archive", "/studies")).toBe(false);

    expect(isRouteActive("/replications/rep-19-reinhart-rogoff", "/replications")).toBe(
      true,
    );
    expect(isRouteActive("/replications-v2", "/replications")).toBe(false);

    expect(isRouteActive(null, "/")).toBe(false);
    expect(isRouteActive(undefined, "/studies")).toBe(false);
    expect(isRouteActive("", "/")).toBe(false);
  });
});

describe("StatusBadge", () => {
  it("renders all 9 canonical variants with exact glyphs, labels and DCO tokens", () => {
    const expected: Record<
      StatusBadgeVariant,
      { glyph: string; label: string; bg: string; text: string; border: string }
    > = {
      verified: {
        glyph: "\u25CF",
        label: "Verified",
        bg: "bg-dco-sage-tint",
        text: "text-dco-sage-ink",
        border: "border-dco-sage-wash",
      },
      evolved: {
        glyph: "\u25D0",
        label: "Evolved",
        bg: "bg-dco-peach-tint",
        text: "text-dco-peach-ink",
        border: "border-dco-peach-wash",
      },
      partial: {
        glyph: "\u25D1",
        label: "Partial",
        bg: "bg-dco-peach-tint",
        text: "text-dco-peach-ink",
        border: "border-dco-peach-wash",
      },
      reversed: {
        glyph: "\u2715",
        label: "Reversed",
        bg: "bg-dco-rose-tint",
        text: "text-dco-rose-ink",
        border: "border-dco-rose-wash",
      },
      structural: {
        glyph: "\u25CB",
        label: "Structural",
        bg: "bg-dco-slate-tint",
        text: "text-dco-slate-ink",
        border: "border-dco-slate-wash",
      },
      clean: {
        glyph: "\u2014",
        label: "Clean",
        bg: "bg-dco-stone-soft",
        text: "text-dco-ink-quiet",
        border: "border-dco-stone",
      },
      erratum: {
        glyph: "\u25B3",
        label: "Erratum / Ref",
        bg: "bg-dco-slate-tint",
        text: "text-dco-slate-ink",
        border: "border-dco-slate-wash",
      },
      changes_needed: {
        glyph: "\u25B2",
        label: "Changes Needed",
        bg: "bg-dco-peach-tint",
        text: "text-dco-peach-ink",
        border: "border-dco-peach-wash",
      },
      critical: {
        glyph: "\u25C6",
        label: "Critical Flag",
        bg: "bg-dco-rose-tint",
        text: "text-dco-rose-ink",
        border: "border-dco-rose-wash",
      },
    };

    expect(STATUS_BADGE_VARIANTS).toHaveLength(9);

    for (const variant of STATUS_BADGE_VARIANTS) {
      const { container, unmount } = render(<StatusBadge variant={variant} />);
      const root = container.firstElementChild as HTMLElement;
      const spec = expected[variant];

      expect(root.getAttribute("data-variant")).toBe(variant);
      expect(root.className).toContain(spec.bg);
      expect(root.className).toContain(spec.text);
      expect(root.className).toContain(spec.border);
      expect(root.className).not.toContain("rounded-full");

      const glyphEl = root.firstElementChild as HTMLElement;
      expect(glyphEl.getAttribute("aria-hidden")).toBe("true");
      expect(glyphEl.textContent).toBe(spec.glyph);
      expect(root.lastElementChild?.textContent).toBe(spec.label);
      expect(STATUS_BADGE_CONFIG[variant].glyph).toBe(spec.glyph);
      unmount();
    }
  });

  it("maps all ReplicationVerdict, AuditStatus and FlagSeverity values accurately", () => {
    const verdictCases: readonly [ReplicationVerdict, StatusBadgeVariant][] = [
      ["Confirmed", "verified"],
      ["Regime Shifted / Evolved", "evolved"],
      ["Partially Confirmed / Attenuated", "partial"],
      ["Refuted / Reversed", "reversed"],
      ["Data Revised / Method Contested", "changes_needed"],
    ];

    for (const [verdict, expectedVariant] of verdictCases) {
      expect(mapVerdictToVariant(verdict)).toBe(expectedVariant);
      const { container, unmount } = render(<StatusBadge verdict={verdict} />);
      const badge = container.firstElementChild as HTMLElement;
      expect(badge.getAttribute("data-variant")).toBe(expectedVariant);
      expect(badge.getAttribute("title")).toBe(verdict);
      unmount();
    }

    const auditCases: readonly [AuditStatus, StatusBadgeVariant][] = [
      ["Verified / Low Risk", "clean"],
      ["Regime Shifted / Method Flags", "erratum"],
      ["Changes Needed / Contested", "changes_needed"],
      ["Retracted / Major Data Error", "critical"],
    ];

    for (const [status, expectedVariant] of auditCases) {
      expect(mapAuditStatusToVariant(status)).toBe(expectedVariant);
      const { container, unmount } = render(
        <StatusBadge auditStatus={status} />,
      );
      const badge = container.firstElementChild as HTMLElement;
      expect(badge.getAttribute("data-variant")).toBe(expectedVariant);
      expect(badge.getAttribute("title")).toBe(status);
      unmount();
    }

    const severityCases: readonly [FlagSeverity, StatusBadgeVariant][] = [
      ["CRITICAL", "critical"],
      ["HIGH", "changes_needed"],
      ["MEDIUM", "changes_needed"],
      ["LOW", "erratum"],
      ["INFO", "erratum"],
    ];

    for (const [severity, expectedVariant] of severityCases) {
      expect(mapSeverityToVariant(severity)).toBe(expectedVariant);
    }
  });

  it("enforces variant > verdict > auditStatus > severity precedence and resists unknown/prototype keys", () => {
    expect(
      resolveStatusBadgeVariant({
        variant: "structural",
        verdict: "Confirmed",
        auditStatus: "Retracted / Major Data Error",
        severity: "CRITICAL",
      }),
    ).toBe("structural");

    expect(
      resolveStatusBadgeVariant({
        verdict: "Refuted / Reversed",
        auditStatus: "Verified / Low Risk",
        severity: "LOW",
      }),
    ).toBe("reversed");

    expect(
      resolveStatusBadgeVariant({
        verdict: null,
        auditStatus: "Changes Needed / Contested",
        severity: "CRITICAL",
      }),
    ).toBe("changes_needed");

    expect(
      resolveStatusBadgeVariant({
        severity: "CRITICAL",
      }),
    ).toBe("critical");

    expect(resolveStatusBadgeVariant({})).toBe("clean");

    expect(
      resolveStatusBadgeVariant({
        variant: "toString" as unknown as StatusBadgeVariant,
        verdict: "__proto__" as unknown as ReplicationVerdict,
        auditStatus: "constructor" as unknown as AuditStatus,
        severity: "UNKNOWN" as unknown as FlagSeverity,
      }),
    ).toBe("clean");

    expect(
      resolveStatusBadgeVariant({
        variant: "INVALID" as unknown as StatusBadgeVariant,
        verdict: "Confirmed",
      }),
    ).toBe("verified");
  });

  it("applies custom label override and falls back when label is blank", () => {
    const { container, rerender } = render(
      <StatusBadge variant="verified" label="Holds in 2026" size="md" />,
    );
    const root = container.firstElementChild as HTMLElement;
    expect(root.firstElementChild?.textContent).toBe("\u25CF");
    expect(root.lastElementChild?.textContent).toBe("Holds in 2026");

    rerender(<StatusBadge variant="verified" label="   " />);
    expect(root.lastElementChild?.textContent).toBe("Verified");
  });

  it("guards null/non-object input and deep-freezes STATUS_BADGE_VARIANTS and STATUS_BADGE_CONFIG (H4)", () => {
    expect(resolveStatusBadgeVariant(null as never)).toBe("clean");
    expect(resolveStatusBadgeVariant(undefined as never)).toBe("clean");
    expect(resolveStatusBadgeVariant("critical" as never)).toBe("clean");

    expect(Object.isFrozen(STATUS_BADGE_VARIANTS)).toBe(true);
    expect(Object.isFrozen(STATUS_BADGE_CONFIG)).toBe(true);
    for (const variant of STATUS_BADGE_VARIANTS) {
      expect(Object.isFrozen(STATUS_BADGE_CONFIG[variant])).toBe(true);
      expect(Object.isFrozen(STATUS_BADGE_CONFIG[variant].hex)).toBe(true);
    }
  });
});

describe("Masthead", () => {
  it("renders all 6 persistent desktop routes with zero hamburger button and single active link", () => {
    navMocks.pathname = "/studies/reinhart-2010-growth-debt";
    render(<Masthead />);

    const primaryNav = screen.getByRole("navigation", { name: "Primary" });
    const links = within(primaryNav).getAllByRole("link");
    expect(links).toHaveLength(CANONICAL_ROUTES.length);

    for (let i = 0; i < CANONICAL_ROUTES.length; i += 1) {
      expect(links[i]).toHaveTextContent(CANONICAL_ROUTES[i].label);
      expect(links[i]).toHaveAttribute("href", CANONICAL_ROUTES[i].href);
    }

    const activeLinks = links.filter(
      (link) => link.getAttribute("aria-current") === "page",
    );
    expect(activeLinks).toHaveLength(1);
    expect(activeLinks[0]).toHaveAttribute("href", "/studies");

    expect(
      screen.queryByRole("button", { name: /menu|hamburger/i }),
    ).toBeNull();
    expect(screen.queryByRole("heading", { level: 1 })).toBeNull();
  });

  it("handles null pathname without throwing and sets zero active links", () => {
    navMocks.pathname = null;
    render(<Masthead />);
    const primaryNav = screen.getByRole("navigation", { name: "Primary" });
    const activeLinks = within(primaryNav)
      .getAllByRole("link")
      .filter((link) => link.getAttribute("aria-current") === "page");
    expect(activeLinks).toHaveLength(0);
  });

  it("renders mobile Methodology link and Quick Jump trigger with preload on hover/focus", async () => {
    const user = userEvent.setup();
    const onOpen = vi.fn();
    const onPreload = vi.fn();

    render(
      <Masthead
        onOpenQuickJump={onOpen}
        onPreloadQuickJump={onPreload}
        isQuickJumpOpen={false}
      />,
    );

    const mobileMethodology = screen.getByRole("link", {
      name: "Methodology",
    });
    expect(mobileMethodology).toHaveAttribute("href", "/methodology");
    expect(mobileMethodology.className).toContain("lg:hidden");

    const trigger = screen.getByRole("button", {
      name: /search/i,
    });
    expect(trigger).toHaveAttribute("aria-haspopup", "dialog");
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(trigger).toHaveAttribute("aria-keyshortcuts", "Meta+K Control+K");
    expect(trigger).toHaveAttribute("data-print-hide", "true");
    expect(trigger.textContent).toContain(`\u2318${NBSP}K`);

    await user.hover(trigger);
    expect(onPreload).toHaveBeenCalledTimes(1);

    fireEvent.focus(trigger);
    expect(onPreload).toHaveBeenCalledTimes(2);

    await user.click(trigger);
    expect(onOpen).toHaveBeenCalledTimes(1);
  });
});

describe("MobileNav", () => {
  it("renders 5 accessible touch-target tabs with WCAG 2.5.3 Label-in-Name and 1.25px inline SVGs", () => {
    navMocks.pathname = "/replications/rep-19-reinhart-rogoff";
    render(<MobileNav />);

    const nav = screen.getByRole("navigation", { name: "Mobile navigation" });
    expect(nav.className).toContain("lg:hidden");
    expect(nav.className).toContain("dco-safe-bottom");
    expect(nav).toHaveAttribute("data-print-hide", "true");

    const links = within(nav).getAllByRole("link");
    expect(links).toHaveLength(5);

    const expectedTabs = [
      { href: "/", visible: "Overview", aria: "Overview" },
      { href: "/studies", visible: "Studies", aria: "1,000 Studies" },
      { href: "/audit", visible: "Changes", aria: "Changes Needed" },
      { href: "/replications", visible: "Replications", aria: "Replications" },
      { href: "/evolution", visible: "Evolved", aria: "Economy Evolved" },
    ];

    for (let i = 0; i < expectedTabs.length; i += 1) {
      const link = links[i];
      const spec = expectedTabs[i];
      expect(link).toHaveAttribute("href", spec.href);
      expect(link).toHaveAttribute("aria-label", spec.aria);
      expect(link.textContent).toBe(spec.visible);
      expect(spec.aria.toLowerCase()).toContain(spec.visible.toLowerCase());
      expect(link.className).toContain("min-h-12");
      expect(link.className).toContain("min-w-12");

      const svg = link.querySelector("svg");
      expect(svg).not.toBeNull();
      expect(svg?.getAttribute("aria-hidden")).toBe("true");
      expect(svg?.getAttribute("stroke-width")).toBe("1.25");
    }

    const activeLinks = links.filter(
      (link) => link.getAttribute("aria-current") === "page",
    );
    expect(activeLinks).toHaveLength(1);
    expect(activeLinks[0]).toHaveAttribute("href", "/replications");
    expect(activeLinks[0].className).toContain("text-dco-sage-ink");
  });
});

describe("QuickJump, QuickJumpProvider & useQuickJumpData", () => {
  function QuickJumpHarness({
    showSecondConsumer = true,
  }: {
    showSecondConsumer?: boolean;
  }): JSX.Element {
    const { open, isOpen } = useQuickJump();
    useQuickJumpData({ studies: SAMPLE_STUDIES });

    return (
      <div>
        <button type="button" onClick={() => open()}>
          Open Search Trigger
        </button>
        <input type="text" aria-label="Page filter input" />
        <span data-testid="open-flag">{String(isOpen)}</span>
        {showSecondConsumer ? (
          <QuickJumpDataRegistrar replications={SAMPLE_REPLICATIONS} />
        ) : null}
        <QuickJump />
      </div>
    );
  }

  it("opens instantly on Meta+K / Ctrl+K (including inside inputs) and ignores plain k or invalid modifiers", () => {
    render(
      <QuickJumpProvider>
        <QuickJumpHarness />
      </QuickJumpProvider>,
    );

    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.keyDown(window, { key: "k" });
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.keyDown(window, { key: "k", metaKey: true, repeat: true });
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.keyDown(window, { key: "k", metaKey: true, altKey: true });
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.keyDown(window, { key: "k", metaKey: true, shiftKey: true });
    expect(screen.queryByRole("dialog")).toBeNull();

    fireEvent.keyDown(window, { key: "k", metaKey: true, isComposing: true });
    expect(screen.queryByRole("dialog")).toBeNull();

    const pageInput = screen.getByLabelText("Page filter input");
    pageInput.focus();
    fireEvent.keyDown(window, { key: "K", ctrlKey: true });

    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveAttribute("aria-modal", "true");
    const combobox = screen.getByRole("combobox");
    expect(combobox).toHaveFocus();

    // Pressing Meta+K again toggles closed and restores focus to pageInput
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(pageInput).toHaveFocus();
  });

  it("satisfies WAI-ARIA combobox-in-dialog, keyboard wrap-around, Home/End, Enter navigation and zero-transition 0ms styling", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();

    render(
      <QuickJumpProvider
        initialStudies={SAMPLE_STUDIES}
        initialReplications={SAMPLE_REPLICATIONS}
      >
        <QuickJumpHarness />
      </QuickJumpProvider>,
    );

    const trigger = screen.getByRole("button", { name: "Open Search Trigger" });
    await user.click(trigger);

    const backdrop = screen.getByTestId("quick-jump-backdrop");
    const dialog = screen.getByRole("dialog");
    expect(backdrop.className).not.toMatch(/transition|duration-|backdrop-blur/);
    expect(dialog.className).not.toMatch(/transition|duration-|backdrop-blur/);

    const combobox = screen.getByRole("combobox");
    const controlsId = combobox.getAttribute("aria-controls");
    expect(controlsId).toBeTruthy();
    const listbox = document.getElementById(controlsId as string);
    expect(listbox).not.toBeNull();
    expect(listbox?.getAttribute("role")).toBe("listbox");

    const options = within(listbox as HTMLElement).getAllByRole("option");
    expect(options.length).toBeGreaterThanOrEqual(6);
    expect(combobox).toHaveAttribute("aria-expanded", "true");
    expect(combobox).toHaveAttribute("aria-activedescendant", options[0].id);
    expect(options[0]).toHaveAttribute("aria-selected", "true");

    // ArrowUp wraps 0 -> last
    await user.keyboard("{ArrowUp}");
    expect(combobox).toHaveAttribute(
      "aria-activedescendant",
      options[options.length - 1].id,
    );

    // ArrowDown wraps last -> 0
    await user.keyboard("{ArrowDown}");
    expect(combobox).toHaveAttribute("aria-activedescendant", options[0].id);

    // End -> last, Home -> 0
    await user.keyboard("{End}");
    expect(combobox).toHaveAttribute(
      "aria-activedescendant",
      options[options.length - 1].id,
    );
    await user.keyboard("{Home}");
    expect(combobox).toHaveAttribute("aria-activedescendant", options[0].id);

    // Filter to series ID "FRED:UNRATE" and press Enter
    fireEvent.change(combobox, { target: { value: "FRED:UNRATE" } });
    const filteredOptions = within(listbox as HTMLElement).getAllByRole("option");
    expect(filteredOptions[0].textContent).toContain("FRED:UNRATE");

    await user.keyboard("{Enter}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(navMocks.push).toHaveBeenCalledWith("/replications/rep-19-reinhart-rogoff");
    expect(trigger).not.toHaveFocus();

    // Verify onSelect callback directly in controlled mode
    render(
      <QuickJump
        open
        studies={SAMPLE_STUDIES}
        replications={SAMPLE_REPLICATIONS}
        onSelect={onSelect}
      />,
    );
    await user.type(screen.getByRole("combobox"), "Jorda");
    await user.keyboard("{Enter}");
    expect(onSelect).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: "study",
        href: "/studies/jorda-2015-leveraged-bubbles",
      }),
    );
  });

  it("handles empty matches, Clear search, Tab focus trap, Esc restoration, backdrop click, drag-guard and detached trigger", async () => {
    const user = userEvent.setup();

    render(
      <QuickJumpProvider>
        <QuickJumpHarness />
      </QuickJumpProvider>,
    );

    const trigger = screen.getByRole("button", { name: "Open Search Trigger" });
    await user.click(trigger);

    const combobox = screen.getByRole("combobox");
    const closeBtn = screen.getByRole("button", {
      name: "Close quick jump (Esc)",
    });
    expect(closeBtn).toHaveTextContent("Esc");
    expect(closeBtn).toHaveAttribute("aria-keyshortcuts", "Escape");

    // Tab cycles combobox -> Close -> combobox
    expect(combobox).toHaveFocus();
    await user.tab();
    expect(closeBtn).toHaveFocus();
    await user.tab();
    expect(combobox).toHaveFocus();
    await user.tab({ shift: true });
    expect(closeBtn).toHaveFocus();
    await user.tab();
    expect(combobox).toHaveFocus();

    // Zero matches state
    fireEvent.change(combobox, { target: { value: "zzzz-nonexistent-query" } });
    expect(combobox).toHaveAttribute("aria-expanded", "false");
    expect(combobox.getAttribute("aria-activedescendant")).toBeNull();
    expect(
      screen.getByText(/No matches found for \u201Czzzz-nonexistent-query\u201D\./),
    ).toBeInTheDocument();

    // ArrowDown, ArrowUp, Enter are safe no-ops on 0 results
    await user.keyboard("{ArrowDown}{ArrowUp}{Enter}");
    expect(navMocks.push).not.toHaveBeenCalled();
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    // Clear search restores options and focuses combobox
    const clearBtn = screen.getByRole("button", { name: "Clear search" });
    await user.click(clearBtn);
    expect(combobox).toHaveValue("");
    expect(combobox).toHaveFocus();
    expect(combobox).toHaveAttribute("aria-expanded", "true");

    // Drag from combobox onto backdrop does NOT dismiss
    const backdrop = screen.getByTestId("quick-jump-backdrop");
    fireEvent.mouseDown(combobox);
    fireEvent.click(backdrop);
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    // Direct backdrop click dismisses and restores focus to trigger
    fireEvent.mouseDown(backdrop);
    fireEvent.click(backdrop);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(trigger).toHaveFocus();

    // Detached trigger does not throw on Escape
    const tempBtn = document.createElement("button");
    tempBtn.textContent = "Ephemeral";
    document.body.appendChild(tempBtn);
    tempBtn.focus();
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    tempBtn.remove();
    expect(() => {
      fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    }).not.toThrow();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("restores standalone controlled focus on cancel-unmount and cleans up unmounted data consumers", async () => {
    const user = userEvent.setup();

    function StandaloneWrapper(): JSX.Element {
      const [open, setOpen] = useState(false);
      const btnRef = useRef<HTMLButtonElement | null>(null);
      return (
        <div>
          <button ref={btnRef} type="button" onClick={() => setOpen(true)}>
            Standalone Trigger
          </button>
          <QuickJump
            open={open}
            onClose={() => setOpen(false)}
            studies={SAMPLE_STUDIES}
            triggerRef={btnRef}
          />
        </div>
      );
    }

    const { unmount } = render(<StandaloneWrapper />);
    const standaloneBtn = screen.getByRole("button", {
      name: "Standalone Trigger",
    });
    await user.click(standaloneBtn);
    expect(screen.getByRole("combobox")).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(standaloneBtn).toHaveFocus();
    unmount();

    // Verify dynamic registrar unmounting removes replications without erasing studies
    const { rerender } = render(
      <QuickJumpProvider>
        <QuickJumpHarness showSecondConsumer />
      </QuickJumpProvider>,
    );

    fireEvent.keyDown(window, { key: "k", metaKey: true });
    const providerCombobox = screen.getByRole("combobox");
    fireEvent.change(providerCombobox, { target: { value: "FRED:UNRATE" } });
    expect(screen.getAllByRole("option")[0].textContent).toContain("FRED:UNRATE");

    // Unmount second consumer (replications) while keeping studies consumer mounted
    rerender(
      <QuickJumpProvider>
        <QuickJumpHarness showSecondConsumer={false} />
      </QuickJumpProvider>,
    );

    fireEvent.change(providerCombobox, { target: { value: "" } });
    fireEvent.change(providerCombobox, { target: { value: "FRED:UNRATE" } });
    expect(screen.getByText(/No matches found/)).toBeInTheDocument();

    fireEvent.change(providerCombobox, { target: { value: "Reinhart" } });
    expect(screen.getAllByRole("option")[0].textContent).toContain(
      "Growth in a Time of Debt",
    );

    // popstate closes dialog cleanly
    act(() => {
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("blocks WHATWG external-origin backslash, control-char, dot-segment double-slash and non-internal hrefs while allowing safe internal paths (C1, C1-B1)", () => {
    const adversarialRoutes = [
      { href: "/\\evil.com/phish", label: "Backslash Bypass", description: "a1", keywords: [] },
      { href: "/\t/evil.com/phish", label: "Tab Bypass", description: "a2", keywords: [] },
      { href: "/\n/evil.com/phish", label: "Newline Bypass", description: "a3", keywords: [] },
      { href: "/\r/evil.com/phish", label: "Carriage Return Bypass", description: "a4", keywords: [] },
      { href: "/\x00/studies", label: "Nul Byte Path", description: "a5", keywords: [] },
      { href: "//evil.com", label: "Protocol Relative", description: "a6", keywords: [] },
      { href: "javascript:alert(1)", label: "Javascript Scheme", description: "a7", keywords: [] },
      { href: "https://evil.com", label: "External Https", description: "a8", keywords: [] },
      { href: "/.//evil.com", label: "Dot Double Slash", description: "b1", keywords: [] },
      { href: "/..//evil.com", label: "DotDot Double Slash", description: "b2", keywords: [] },
      { href: "/a/..//evil.com", label: "Segment DotDot Double Slash", description: "b3", keywords: [] },
      { href: "/%2e//evil.com", label: "Encoded Dot Double Slash", description: "b4", keywords: [] },
      { href: "/%2e%2e//evil.com", label: "Encoded DotDot Double Slash", description: "b5", keywords: [] },
      { href: "/foo/bar/../../..//evil.com", label: "Deep DotDot Double Slash", description: "b6", keywords: [] },
      { href: "/././/evil.com", label: "Multi Dot Double Slash", description: "b7", keywords: [] },
      { href: "/\u0085/evil.com", label: "C1 Control Nel Path", description: "b8", keywords: [] },
      { href: "/studies", label: "Valid Studies", description: "ok1", keywords: [] },
      { href: "/replications/rep-01?a=1#top", label: "Valid Query Hash", description: "ok2", keywords: [] },
    ] as unknown as typeof CANONICAL_ROUTES;

    const maliciousStudy: StudyIndexItem = {
      ...SAMPLE_STUDIES[0],
      slug: "..//evil.com",
      title: "Malicious Slug Traversal Study",
    };

    const onClose = vi.fn();
    render(
      <QuickJump
        open
        onClose={onClose}
        routes={adversarialRoutes}
        studies={[maliciousStudy]}
        limit={25}
      />,
    );

    const combobox = screen.getByRole("combobox");
    const listbox = screen.getByRole("listbox");
    const blockedQueries = [
      "Backslash Bypass",
      "Tab Bypass",
      "Newline Bypass",
      "Carriage Return Bypass",
      "Nul Byte Path",
      "Protocol Relative",
      "Javascript Scheme",
      "External Https",
      "Dot Double Slash",
      "DotDot Double Slash",
      "Segment DotDot Double Slash",
      "Encoded Dot Double Slash",
      "Encoded DotDot Double Slash",
      "Deep DotDot Double Slash",
      "Multi Dot Double Slash",
      "C1 Control Nel Path",
      "Malicious Slug Traversal Study",
    ];

    for (const q of blockedQueries) {
      fireEvent.change(combobox, { target: { value: q } });
      const activeOption = listbox.querySelector<HTMLLIElement>(
        '[role="option"][aria-selected="true"]',
      );
      expect(activeOption, `Expected active option for ${q}`).not.toBeNull();
      expect(
        activeOption?.querySelector("p")?.textContent,
        `Expected ${q} to be the active QuickJump option`,
      ).toBe(q);
      fireEvent.keyDown(combobox, { key: "Enter" });
      expect(navMocks.push, `Expected ${q} to be blocked`).not.toHaveBeenCalled();
      expect(onClose, `Expected ${q} not to close`).not.toHaveBeenCalled();
    }

    fireEvent.change(combobox, { target: { value: "Valid Query Hash" } });
    const validOption = listbox.querySelector<HTMLLIElement>(
      '[role="option"][aria-selected="true"]',
    );
    expect(validOption?.querySelector("p")?.textContent).toBe(
      "Valid Query Hash",
    );
    fireEvent.keyDown(combobox, { key: "Enter" });
    expect(navMocks.push).toHaveBeenCalledWith("/replications/rep-01?a=1#top");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("keeps Tab trapped and Escape operational after clicking non-focusable dialog chrome in standalone and provider modes (C2, C6)", async () => {
    const user = userEvent.setup();
    const onCloseStandalone = vi.fn();
    const windowEscSpy = vi.fn();
    const onWindowKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        windowEscSpy(event);
      }
    };
    window.addEventListener("keydown", onWindowKeyDown);

    try {
      const { unmount } = render(
        <div>
          <a href="#outside">Background Link</a>
          <QuickJump open onClose={onCloseStandalone} />
        </div>,
      );

      const dialog = screen.getByRole("dialog");
      expect(dialog).toHaveAttribute("tabindex", "-1");

      const closeBtn = screen.getByRole("button", {
        name: "Close quick jump (Esc)",
      });
      expect(closeBtn.getAttribute("aria-label")).toContain("Esc");
      expect(closeBtn).toHaveAttribute("aria-keyshortcuts", "Escape");

      const footerHint = screen.getByText(/Navigate/);
      await user.click(footerHint);

      // Even if activeElement becomes dialog or document.body, Tab stays inside dialog
      await user.tab();
      expect(dialog.contains(document.activeElement)).toBe(true);
      expect(document.activeElement).toBe(screen.getByRole("combobox"));

      // Simulate focus dropping completely to document.body (e.g. drag-off-input)
      act(() => {
        (document.activeElement as HTMLElement | null)?.blur();
      });
      expect(document.activeElement).toBe(document.body);

      await user.tab();
      expect(dialog.contains(document.activeElement)).toBe(true);
      expect(document.activeElement).toBe(screen.getByRole("combobox"));

      act(() => {
        (document.activeElement as HTMLElement | null)?.blur();
      });
      await user.tab({ shift: true });
      expect(dialog.contains(document.activeElement)).toBe(true);
      expect(document.activeElement).toBe(closeBtn);

      // Standalone Escape works even when activeElement is document.body, firing once and stopping window propagation
      act(() => {
        (document.activeElement as HTMLElement | null)?.blur();
      });
      await user.keyboard("{Escape}");
      expect(onCloseStandalone).toHaveBeenCalledTimes(1);
      expect(windowEscSpy).not.toHaveBeenCalled();
      unmount();

      // Provider mode: clicking footer then pressing Escape closes cleanly once without leaking to window
      render(
        <BroadsheetShell>
          <a href="#page-link">Page Link</a>
        </BroadsheetShell>,
      );

      const searchTrigger = screen.getByRole("button", { name: /search/i });
      await user.click(searchTrigger);
      const shellDialog = await screen.findByRole("dialog");
      expect(shellDialog).toHaveAttribute("tabindex", "-1");

      await user.click(within(shellDialog).getByText(/Navigate/));
      await user.tab();
      expect(shellDialog.contains(document.activeElement)).toBe(true);

      act(() => {
        (document.activeElement as HTMLElement | null)?.blur();
      });
      await user.keyboard("{Escape}");
      expect(screen.queryByRole("dialog")).toBeNull();
      expect(searchTrigger).toHaveFocus();
      expect(windowEscSpy).not.toHaveBeenCalled();
    } finally {
      window.removeEventListener("keydown", onWindowKeyDown);
    }
  });

  it("avoids consumer re-renders/store thrashing on Cmd+K toggles and preserves Map precedence on prop updates (C3)", async () => {
    const studyA1: readonly StudyIndexItem[] = [SAMPLE_STUDIES[0]];
    const studyA2: readonly StudyIndexItem[] = [
      { ...SAMPLE_STUDIES[0], slug: "reinhart-updated", title: "Updated Debt Study" },
    ];
    const studyB: readonly StudyIndexItem[] = [SAMPLE_STUDIES[1]];

    let consumerRenders = 0;
    let capturedStore: ReturnType<typeof useQuickJump>["store"] | null = null;

    function StoreSpy(): null {
      capturedStore = useContext(QuickJumpStoreContext);
      return null;
    }

    function ConsumerOne({ studies }: { studies: readonly StudyIndexItem[] }): JSX.Element {
      consumerRenders += 1;
      useQuickJumpData({ studies });
      return <span data-testid="consumer-one">c1</span>;
    }

    function ConsumerTwo({ studies }: { studies: readonly StudyIndexItem[] }): JSX.Element {
      useQuickJumpData({ studies });
      return <span data-testid="consumer-two">c2</span>;
    }

    const { rerender } = render(
      <BroadsheetShell>
        <StoreSpy />
        <ConsumerOne studies={studyA1} />
      </BroadsheetShell>,
    );

    expect(capturedStore).not.toBeNull();
    const store = capturedStore!;
    expect(consumerRenders).toBe(1);
    expect(store.getSnapshot().studies).toBe(studyA1);

    const setEntrySpy = vi.spyOn(store, "setEntry");
    const removeEntrySpy = vi.spyOn(store, "removeEntry");
    let notifications = 0;
    let undefinedFlashes = 0;
    const unsubscribe = store.subscribe(() => {
      notifications += 1;
      if (store.getSnapshot().studies === undefined) {
        undefinedFlashes += 1;
      }
    });

    // 3 full Cmd+K open/close cycles (6 toggles) -> zero consumer re-renders or store mutations
    for (let i = 0; i < 3; i += 1) {
      fireEvent.keyDown(window, { key: "k", metaKey: true });
      await screen.findByRole("dialog");
      fireEvent.keyDown(window, { key: "k", metaKey: true });
      expect(screen.queryByRole("dialog")).toBeNull();
    }

    expect(consumerRenders).toBe(1);
    expect(setEntrySpy).toHaveBeenCalledTimes(0);
    expect(removeEntrySpy).toHaveBeenCalledTimes(0);
    expect(notifications).toBe(0);
    expect(undefinedFlashes).toBe(0);
    unsubscribe();

    // Map precedence preservation: mount ConsumerTwo after ConsumerOne, then update ConsumerOne
    rerender(
      <BroadsheetShell>
        <StoreSpy />
        <ConsumerOne studies={studyA1} />
        <ConsumerTwo studies={studyB} />
      </BroadsheetShell>,
    );
    expect(store.getSnapshot().studies).toBe(studyB);

    rerender(
      <BroadsheetShell>
        <StoreSpy />
        <ConsumerOne studies={studyA2} />
        <ConsumerTwo studies={studyB} />
      </BroadsheetShell>,
    );
    // ConsumerTwo mounted later and MUST retain precedence over updated ConsumerOne
    expect(store.getSnapshot().studies).toBe(studyB);

    // Once ConsumerTwo unmounts, ConsumerOne's updated studies take effect
    rerender(
      <BroadsheetShell>
        <StoreSpy />
        <ConsumerOne studies={studyA2} />
      </BroadsheetShell>,
    );
    expect(store.getSnapshot().studies).toBe(studyA2);
  });

  it("advances accurately across batched synchronous ArrowDown and ArrowUp keystrokes (C4)", () => {
    render(<QuickJump open />);

    const combobox = screen.getByRole("combobox");
    const listbox = screen.getByRole("listbox");
    const options = within(listbox).getAllByRole("option");
    expect(options.length).toBeGreaterThanOrEqual(6);
    expect(combobox).toHaveAttribute("aria-activedescendant", options[0].id);

    act(() => {
      fireEvent.keyDown(combobox, { key: "ArrowDown" });
      fireEvent.keyDown(combobox, { key: "ArrowDown" });
    });
    expect(combobox).toHaveAttribute("aria-activedescendant", options[2].id);

    act(() => {
      fireEvent.keyDown(combobox, { key: "ArrowUp" });
      fireEvent.keyDown(combobox, { key: "ArrowUp" });
      fireEvent.keyDown(combobox, { key: "ArrowUp" });
    });
    expect(combobox).toHaveAttribute(
      "aria-activedescendant",
      options[options.length - 1].id,
    );
  });

  it("restores focus to SVG chart plates and falls back to trigger when previous element becomes disabled or hidden (C5)", async () => {
    const user = userEvent.setup();

    const { unmount } = render(
      <BroadsheetShell>
        <button type="button" data-testid="action-btn">
          Inspect Audit
        </button>
        <svg
          data-testid="chart-plate-svg"
          tabIndex={0}
          role="img"
          aria-label="Macro chart plate"
        />
      </BroadsheetShell>,
    );

    const searchTrigger = screen.getByRole("button", { name: /search/i });
    const actionBtn = screen.getByTestId("action-btn") as HTMLButtonElement;
    const chartSvg = screen.getByTestId("chart-plate-svg");

    // 1. Previously focused button becomes disabled while QuickJump is open -> fallback to Masthead Search
    actionBtn.focus();
    expect(actionBtn).toHaveFocus();
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    await screen.findByRole("dialog");

    actionBtn.disabled = true;
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(searchTrigger).toHaveFocus();

    // 2. Previously focused button becomes hidden while QuickJump is open -> fallback to Masthead Search
    actionBtn.disabled = false;
    actionBtn.focus();
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    await screen.findByRole("dialog");

    actionBtn.hidden = true;
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(searchTrigger).toHaveFocus();

    // 3. Previously focused <svg tabIndex={0}> chart plate is restored directly on Escape
    act(() => {
      chartSvg.focus();
    });
    expect(document.activeElement).toBe(chartSvg);
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    await screen.findByRole("dialog");
    expect(screen.getByRole("combobox")).toHaveFocus();

    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(chartSvg);
    unmount();

    // 4. Standalone controlled mode restores <svg tabIndex={0}> and falls back to triggerRef when disabled
    function StandaloneSvgHarness(): JSX.Element {
      const [open, setOpen] = useState(false);
      const triggerRef = useRef<HTMLButtonElement | null>(null);
      return (
        <div>
          <button ref={triggerRef} type="button" onClick={() => setOpen(true)}>
            Fallback Trigger
          </button>
          <button type="button" data-testid="standalone-btn" onClick={() => setOpen(true)}>
            Disableable Trigger
          </button>
          <svg
            data-testid="standalone-svg"
            tabIndex={0}
            role="img"
            aria-label="Standalone SVG"
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                setOpen(true);
              }
            }}
          />
          <QuickJump
            open={open}
            onClose={() => setOpen(false)}
            triggerRef={triggerRef}
          />
        </div>
      );
    }

    render(<StandaloneSvgHarness />);
    const standaloneBtn = screen.getByTestId("standalone-btn") as HTMLButtonElement;
    const standaloneSvg = screen.getByTestId("standalone-svg");
    const fallbackTrigger = screen.getByRole("button", { name: "Fallback Trigger" });
    await user.click(standaloneBtn);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    standaloneBtn.disabled = true;
    await user.keyboard("{Escape}");
    expect(fallbackTrigger).toHaveFocus();

    act(() => {
      standaloneSvg.focus();
    });
    expect(document.activeElement).toBe(standaloneSvg);
    fireEvent.keyDown(standaloneSvg, { key: "Enter" });
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(standaloneSvg);
  });

  it("allows Home/End caret navigation on 0 results (H1) and shows clean copy without Clear search when routes are empty (H2)", () => {
    render(<QuickJump open routes={[]} />);

    const combobox = screen.getByRole("combobox");
    expect(screen.getByText("No results available.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear search" })).toBeNull();

    const homeEvent = new KeyboardEvent("keydown", {
      key: "Home",
      bubbles: true,
      cancelable: true,
    });
    const endEvent = new KeyboardEvent("keydown", {
      key: "End",
      bubbles: true,
      cancelable: true,
    });
    act(() => {
      combobox.dispatchEvent(homeEvent);
      combobox.dispatchEvent(endEvent);
    });
    expect(homeEvent.defaultPrevented).toBe(false);
    expect(endEvent.defaultPrevented).toBe(false);
  });

  it("clamps and wraps long unbroken queries (400-char and 1000-char) inside a vertically bounded modal without overflow, resists XSS and regex metacharacters, and restores default results on Clear search", async () => {
    const user = userEvent.setup();
    const longQuery400 = "z".repeat(400);
    const longQuery1000 = "W".repeat(1000);

    render(
      <QuickJump
        open
        studies={SAMPLE_STUDIES}
        replications={SAMPLE_REPLICATIONS}
      />,
    );

    const backdrop = screen.getByTestId("quick-jump-backdrop");
    expect(backdrop.className).toContain("overflow-y-auto");
    expect(backdrop.className).not.toMatch(
      /transition|duration-|animate-|backdrop-blur|shadow/,
    );

    const dialog = screen.getByRole("dialog");
    expect(dialog.className).toContain("min-w-0");
    expect(dialog.className).toContain("max-w-[640px]");
    expect(dialog.className).toContain("overflow-hidden");
    expect(dialog.className).not.toMatch(
      /transition|duration-|animate-|backdrop-blur|shadow/,
    );

    const combobox = screen.getByRole("combobox");
    const listbox = screen.getByRole("listbox");
    const defaultOptionCount = within(listbox).getAllByRole("option").length;
    expect(defaultOptionCount).toBeGreaterThanOrEqual(6);

    // 1. Both 400-char and 1,000-char unbroken queries render vertically bounded, 3-line-clamped wrapped empty states
    for (const longQuery of [longQuery400, longQuery1000]) {
      fireEvent.change(combobox, { target: { value: longQuery } });
      expect(combobox).toHaveAttribute("aria-expanded", "false");
      expect(within(listbox).queryAllByRole("option")).toHaveLength(0);
      expect(screen.getByRole("status")).toHaveTextContent("0 results");

      const emptyMessage = screen.getByText(
        new RegExp(`No matches found for \u201C${longQuery}\u201D\\.`),
      );
      expect(emptyMessage.className).toContain("line-clamp-3");
      expect(emptyMessage.className).toContain("break-words");
      expect(emptyMessage.className).toContain("[overflow-wrap:anywhere]");
      expect(emptyMessage.parentElement?.className).toContain("min-w-0");
      expect(emptyMessage.parentElement?.className).toContain(
        "max-h-[min(60vh,28rem)]",
      );
      expect(emptyMessage.parentElement?.className).toContain(
        "overflow-x-hidden",
      );
      expect(emptyMessage.parentElement?.className).toContain("overflow-y-auto");
      expect(
        screen.getByRole("button", { name: "Clear search" }),
      ).toBeInTheDocument();
    }

    // 2. XSS payload renders strictly as escaped text with zero DOM injection
    const xssPayload = "<img src=x onerror=window.__xss=1>";
    fireEvent.change(combobox, { target: { value: xssPayload } });
    expect(screen.getByRole("status")).toHaveTextContent("0 results");
    expect(dialog.querySelectorAll("img").length).toBe(0);
    expect((window as { __xss?: unknown }).__xss).toBeUndefined();
    expect(
      screen.getByText(/No matches found for \u201C<img src=x onerror=window\.__xss=1>\u201D\./),
    ).toBeInTheDocument();

    // 3. Regex metacharacter payloads never throw or stall
    for (const regexPayload of ["([+*?^$])\\d+", "(a+)+$", "\\\\"]) {
      fireEvent.change(combobox, { target: { value: regexPayload } });
      expect(screen.getByRole("status")).toHaveTextContent("0 results");
    }

    // 4. Clear search restores default results and combobox focus after 1,000-char stress
    fireEvent.change(combobox, { target: { value: longQuery1000 } });
    await user.click(screen.getByRole("button", { name: "Clear search" }));
    expect(combobox).toHaveValue("");
    expect(combobox).toHaveFocus();
    expect(combobox).toHaveAttribute("aria-expanded", "true");
    expect(within(listbox).getAllByRole("option")).toHaveLength(
      defaultOptionCount,
    );
  });
});

describe("ExportButton & resolveExportFilename", () => {
  const originalCreateObjectURL = Object.getOwnPropertyDescriptor(
    URL,
    "createObjectURL",
  );
  const originalRevokeObjectURL = Object.getOwnPropertyDescriptor(
    URL,
    "revokeObjectURL",
  );

  let clickSpy: ReturnType<typeof vi.spyOn> | null = null;

  afterEach(() => {
    if (originalCreateObjectURL) {
      Object.defineProperty(URL, "createObjectURL", originalCreateObjectURL);
    } else {
      Reflect.deleteProperty(URL, "createObjectURL");
    }
    if (originalRevokeObjectURL) {
      Object.defineProperty(URL, "revokeObjectURL", originalRevokeObjectURL);
    } else {
      Reflect.deleteProperty(URL, "revokeObjectURL");
    }
    clickSpy?.mockRestore();
    clickSpy = null;
  });

  it("normalises filenames and extensions without double-appending", () => {
    expect(resolveExportFilename("studies", "csv")).toBe("studies.csv");
    expect(resolveExportFilename("studies.csv", "csv")).toBe("studies.csv");
    expect(resolveExportFilename("STUDIES.CSV", "csv")).toBe("STUDIES.CSV");
    expect(resolveExportFilename("reinhart-2010", "bibtex")).toBe(
      "reinhart-2010.bib",
    );
    expect(resolveExportFilename("reinhart-2010.bibtex", "bibtex")).toBe(
      "reinhart-2010.bibtex",
    );
    expect(resolveExportFilename("../bad:name?.json", "json")).toBe(
      "badname.json",
    );
    expect(resolveExportFilename("   ", "text")).toBe("export.txt");
  });

  it("exports CSV, JSON, BibTeX and text blobs and differentiates repeated aria-live announcements", async () => {
    const user = userEvent.setup();
    const capturedBlobs: Blob[] = [];
    const createSpy = vi.fn((blob: Blob) => {
      capturedBlobs.push(blob);
      return `blob:mock-${capturedBlobs.length}`;
    });
    const revokeSpy = vi.fn();

    Object.defineProperty(URL, "createObjectURL", {
      value: createSpy,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      value: revokeSpy,
      configurable: true,
      writable: true,
    });
    clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);

    const results: ExportResult[] = [];
    const { rerender } = render(
      <ExportButton
        format="csv"
        filename="econ-studies"
        rows={[
          { rank: 1, title: 'Growth, "Debt" & Policy' },
          { rank: 2, title: "Leveraged Bubbles" },
        ]}
        columns={[
          { key: "rank", header: "Rank" },
          { key: "title", header: "Title" },
        ]}
        onExport={(res) => results.push(res)}
      />,
    );

    const statusRegion = screen.getByRole("status");
    expect(statusRegion).toHaveAttribute("aria-live", "polite");
    expect(statusRegion).toHaveTextContent("");

    const btn = screen.getByRole("button", { name: "Export CSV" });
    await user.click(btn);

    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(capturedBlobs[0].type).toBe("text/csv;charset=utf-8");
    const csvText = await capturedBlobs[0].text();
    expect(csvText).toBe(
      'Rank,Title\r\n1,"Growth, ""Debt"" & Policy"\r\n2,Leveraged Bubbles',
    );
    expect(results[0]).toMatchObject({
      ok: true,
      filename: "econ-studies.csv",
      format: "csv",
    });
    const firstAnnouncement = statusRegion.textContent;
    expect(firstAnnouncement).toMatch(/^Exported econ-studies\.csv \(/);

    // Repeated click increments counter on the same live region element
    await user.click(btn);
    expect(statusRegion.textContent).not.toBe(firstAnnouncement);
    expect(statusRegion.textContent).toContain("(2).");

    // JSON export
    rerender(
      <ExportButton
        format="json"
        filename="replication-summary"
        data={{ id: "REP-19", estimate: 2.1 }}
      />,
    );
    await user.click(screen.getByRole("button", { name: "Export JSON" }));
    expect(capturedBlobs[2].type).toBe("application/json;charset=utf-8");
    expect(JSON.parse(await capturedBlobs[2].text())).toEqual({
      id: "REP-19",
      estimate: 2.1,
    });

    // BibTeX export with lazy content generator
    rerender(
      <ExportButton
        format="bibtex"
        filename="reinhart-2010"
        content={() => "@article{reinhart2010, title={Growth in a Time of Debt}}"}
      />,
    );
    await user.click(screen.getByRole("button", { name: "Export BibTeX" }));
    expect(capturedBlobs[3].type).toBe("application/x-bibtex;charset=utf-8");
    expect(await capturedBlobs[3].text()).toContain("@article{reinhart2010");

    // Text export
    rerender(
      <ExportButton
        format="text"
        filename="audit-notes"
        content="Verified against Retraction Watch and Crossref."
      />,
    );
    await user.click(screen.getByRole("button", { name: "Export text" }));
    expect(capturedBlobs[4].type).toBe("text/plain;charset=utf-8");
  });

  it("handles empty inputs, circular JSON, throwing generators and unavailable URL.createObjectURL cleanly", async () => {
    const user = userEvent.setup();
    const onExport = vi.fn();

    const circular: Record<string, unknown> = { label: "loop" };
    circular.self = circular;

    const { rerender } = render(
      <ExportButton
        format="json"
        filename="circular"
        data={circular}
        onExport={onExport}
      />,
    );
    await user.click(screen.getByRole("button", { name: "Export JSON" }));
    expect(screen.getByRole("status").textContent).toContain(
      "unable to serialise JSON data",
    );
    expect(onExport).toHaveBeenLastCalledWith(
      expect.objectContaining({ ok: false, format: "json" }),
    );

    // Empty CSV rows
    rerender(
      <ExportButton
        format="csv"
        filename="empty"
        rows={[]}
        columns={[{ key: "id", header: "ID" }]}
        onExport={onExport}
      />,
    );
    await user.click(screen.getByRole("button", { name: "Export CSV" }));
    expect(screen.getByRole("status").textContent).toContain(
      "No data available to export",
    );

    // Throwing lazy content
    rerender(
      <ExportButton
        format="bibtex"
        filename="broken"
        content={() => {
          throw new Error("boom");
        }}
        onExport={onExport}
      />,
    );
    await user.click(screen.getByRole("button", { name: "Export BibTeX" }));
    expect(screen.getByRole("status").textContent).toContain(
      "unable to prepare export content",
    );

    // Unavailable URL.createObjectURL fallback
    Reflect.deleteProperty(URL, "createObjectURL");
    rerender(
      <ExportButton
        format="text"
        filename="notes"
        content="Valid archival summary"
        onExport={onExport}
      />,
    );
    await user.click(screen.getByRole("button", { name: "Export text" }));
    expect(screen.getByRole("status").textContent).toContain(
      "Export unavailable in this browser environment",
    );
  });

  it("guards invalid/prototype formats, catches throwing Blob constructors (D2), and uses Tailwind v4 transform-none on disabled active state (D3)", async () => {
    const user = userEvent.setup();
    const onExport = vi.fn();

    expect(resolveExportFilename("report", "xml" as never)).toBe("report.txt");
    expect(resolveExportFilename("report", "toString" as never)).toBe(
      "report.txt",
    );
    expect(resolveExportFilename("report", "__proto__" as never)).toBe(
      "report.txt",
    );

    const OriginalBlob = globalThis.Blob;
    try {
      const { rerender } = render(
        <ExportButton
          format={"xml" as never}
          filename="report"
          content="Archival text"
          onExport={onExport}
        />,
      );

      const button = screen.getByRole("button", { name: "Export text" });
      expect(button.className).toContain("disabled:active:transform-none");
      expect(button.className).not.toContain("disabled:active:scale-100");

      // Simulate throwing Blob constructor
      vi.stubGlobal(
        "Blob",
        class ThrowingBlob {
          constructor() {
            throw new Error("Blob blocked in environment");
          }
        },
      );

      rerender(
        <ExportButton
          format="text"
          filename="report"
          content="Archival text"
          onExport={onExport}
        />,
      );

      await user.click(screen.getByRole("button", { name: "Export text" }));
      expect(screen.getByRole("status").textContent).toContain(
        "Export unavailable in this browser environment",
      );
      expect(onExport).toHaveBeenLastCalledWith(
        expect.objectContaining({
          ok: false,
          filename: "report.txt",
          format: "text",
          bytes: 0,
        }),
      );
    } finally {
      vi.stubGlobal("Blob", OriginalBlob);
    }
  });
});

describe("BroadsheetShell, RootLayout & Barrel Exports", () => {
  it("renders all editorial landmarks, colophon monogram and dynamically opens QuickJump", async () => {
    const user = userEvent.setup();

    render(
      <BroadsheetShell
        initialStudies={SAMPLE_STUDIES}
        initialReplications={SAMPLE_REPLICATIONS}
      >
        <h1>Economic Canon Observatory</h1>
      </BroadsheetShell>,
    );

    const skipLink = screen.getByRole("link", { name: "Skip to main content" });
    expect(skipLink).toHaveAttribute("href", "#main-content");
    expect(skipLink.className).toContain("skip-to-content");

    const main = screen.getByRole("main");
    expect(main).toHaveAttribute("id", "main-content");
    expect(main).toHaveAttribute("tabindex", "-1");
    expect(within(main).getByRole("heading", { level: 1 })).toHaveTextContent(
      "Economic Canon Observatory",
    );

    const footer = screen.getByRole("contentinfo");
    const footerNav = within(footer).getByRole("navigation", {
      name: "Footer navigation",
    });
    expect(within(footerNav).getAllByRole("link")).toHaveLength(
      CANONICAL_ROUTES.length,
    );
    const monogramSvg = footer.querySelector("svg");
    expect(monogramSvg).not.toBeNull();
    expect(monogramSvg?.getAttribute("aria-hidden")).toBe("true");
    expect(footer.textContent).toContain("analysed");
    expect(footer.textContent).toContain("Archival Broadsheet Edition");

    // QuickJump dialog is not mounted before first open
    expect(screen.queryByRole("dialog")).toBeNull();

    // Clicking Masthead search button resolves real next/dynamic QuickJump chunk
    const searchTrigger = screen.getByRole("button", { name: /search/i });
    await user.click(searchTrigger);
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveFocus();
    });

    await user.type(screen.getByRole("combobox"), "Reinhart");
    expect(screen.getAllByRole("option")[0].textContent).toContain(
      "Growth in a Time of Debt",
    );

    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(searchTrigger).toHaveFocus();
  });

  it("renders RootLayout onto document with en-GB, both font variables on <html>, metadata and viewport", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => undefined);

    try {
      render(
        <RootLayout>
          <p>Broadsheet body</p>
        </RootLayout>,
        { container: document },
      );

      expect(errorSpy).not.toHaveBeenCalled();
      expect(document.documentElement.getAttribute("lang")).toBe("en-GB");
      expect(document.documentElement.className).toContain("mock-font-garamond");
      expect(document.documentElement.className).toContain("mock-font-mono");

      expect(fontMocks.ebGaramondCalls).toEqual([
        {
          subsets: ["latin"],
          weight: ["400", "500", "600", "700"],
          style: ["normal", "italic"],
          display: "swap",
          variable: "--font-garamond",
        },
      ]);

      expect(fontMocks.jetbrainsMonoCalls).toEqual([
        {
          subsets: ["latin"],
          weight: ["400", "500"],
          display: "swap",
          variable: "--font-mono",
        },
      ]);

      expect(viewport).toEqual({
        themeColor: "#FFFFFF",
        colorScheme: "light",
        width: "device-width",
        initialScale: 1,
        viewportFit: "cover",
      });

      expect(metadata.title).toMatchObject({
        template: "%s | DCo Economic Canon",
      });
      expect(metadata.openGraph).toMatchObject({
        locale: "en_GB",
      });
      expect("themeColor" in metadata).toBe(false);

      const main = document.getElementById("main-content");
      expect(main?.textContent).toContain("Broadsheet body");
    } finally {
      cleanup();
      errorSpy.mockRestore();
    }
  });

  it("exposes all layout components and helpers from src/components/layout/index.ts", () => {
    expect(LayoutBarrel.BroadsheetShell).toBe(BroadsheetShell);
    expect(LayoutBarrel.Masthead).toBe(Masthead);
    expect(LayoutBarrel.MobileNav).toBe(MobileNav);
    expect(LayoutBarrel.StatusBadge).toBe(StatusBadge);
    expect(LayoutBarrel.QuickJump).toBe(QuickJump);
    expect(LayoutBarrel.ExportButton).toBe(ExportButton);
    expect(LayoutBarrel.QuickJumpProvider).toBe(QuickJumpProvider);
    expect(LayoutBarrel.QuickJumpStoreContext).toBe(QuickJumpStoreContext);
    expect(LayoutBarrel.QuickJumpDataRegistrar).toBe(QuickJumpDataRegistrar);
    expect(LayoutBarrel.useQuickJump).toBe(useQuickJump);
    expect(LayoutBarrel.useQuickJumpData).toBe(useQuickJumpData);
    expect(LayoutBarrel.isRouteActive).toBe(isRouteActive);
    expect(LayoutBarrel.normalizeRoutePath).toBe(normalizeRoutePath);
    expect(LayoutBarrel.resolveExportFilename).toBe(resolveExportFilename);
    expect(LayoutBarrel.resolveStatusBadgeVariant).toBe(
      resolveStatusBadgeVariant,
    );
  });

  it("contains zero disallowed tokens, zero charts imports and zero transitions in QuickJump", async () => {
    const srcRoot = path.resolve(__dirname, "../..");
    const ownedFiles = [
      "components/layout/StatusBadge.tsx",
      "components/layout/ExportButton.tsx",
      "components/layout/Masthead.tsx",
      "components/layout/MobileNav.tsx",
      "components/layout/QuickJump.tsx",
      "components/layout/BroadsheetShell.tsx",
      "components/layout/index.ts",
      "app/layout.tsx",
    ];

    const disallowedPatterns = [
      new RegExp(["#", "F59", "E0B"].join(""), "i"),
      new RegExp(["#", "EAB", "308"].join(""), "i"),
      new RegExp(["#", "FAC", "C15"].join(""), "i"),
      new RegExp(["amb", "er", "-"].join(""), "i"),
      new RegExp(["yel", "low", "-"].join(""), "i"),
      new RegExp(["bo", "x-", "sha", "dow"].join(""), "i"),
      new RegExp(["sha", "dow-"].join(""), "i"),
      new RegExp(["transi", "tion:\\s*", "all"].join(""), "i"),
      new RegExp(["transi", "tion-", "all"].join(""), "i"),
      new RegExp(["run", "time\\s*=\\s*[\"']", "ed", "ge"].join(""), "i"),
      new RegExp(["luci", "de-", "react"].join(""), "i"),
      new RegExp(["out", "line-", "none"].join(""), "i"),
      new RegExp(["anim", "ate-"].join(""), "i"),
      new RegExp(["compo", "nents/", "charts"].join(""), "i"),
    ];

    for (const relPath of ownedFiles) {
      const content = await fs.readFile(path.join(srcRoot, relPath), "utf8");
      for (const pattern of disallowedPatterns) {
        expect(pattern.test(content), `${relPath} matched ${pattern}`).toBe(
          false,
        );
      }
    }

    const quickJumpContent = await fs.readFile(
      path.join(srcRoot, "components/layout/QuickJump.tsx"),
      "utf8",
    );
    expect(/transition|duration-|backdrop-blur/i.test(quickJumpContent)).toBe(
      false,
    );
  });

  it("resolves metadataBase cleanly across empty, invalid, non-HTTP(S), bare-host and pre-prefixed env vars (D1)", async () => {
    const prevSiteUrl = process.env.NEXT_PUBLIC_SITE_URL;
    const prevVercelUrl = process.env.VERCEL_PROJECT_PRODUCTION_URL;
    const prevGaramondCount = fontMocks.ebGaramondCalls.length;
    const prevMonoCount = fontMocks.jetbrainsMonoCalls.length;

    async function loadMetadataBase(
      siteUrl: string | undefined,
      vercelUrl: string | undefined,
    ): Promise<string | undefined> {
      if (siteUrl === undefined) {
        delete process.env.NEXT_PUBLIC_SITE_URL;
      } else {
        process.env.NEXT_PUBLIC_SITE_URL = siteUrl;
      }
      if (vercelUrl === undefined) {
        delete process.env.VERCEL_PROJECT_PRODUCTION_URL;
      } else {
        process.env.VERCEL_PROJECT_PRODUCTION_URL = vercelUrl;
      }
      vi.resetModules();
      const mod = await import("@/app/layout");
      return mod.metadata.metadataBase?.toString();
    }

    try {
      expect(await loadMetadataBase("", "econ-canon.vercel.app")).toBe(
        "https://econ-canon.vercel.app/",
      );
      expect(await loadMetadataBase("   ", "econ-canon.vercel.app")).toBe(
        "https://econ-canon.vercel.app/",
      );
      expect(
        await loadMetadataBase("not a valid url", "econ-canon.vercel.app"),
      ).toBe("https://econ-canon.vercel.app/");
      expect(
        await loadMetadataBase("javascript:alert(1)", "econ-canon.vercel.app"),
      ).toBe("https://econ-canon.vercel.app/");
      expect(await loadMetadataBase("javascript:alert(1)", undefined)).toBeUndefined();
      expect(await loadMetadataBase("file:///etc/passwd", undefined)).toBeUndefined();
      expect(
        await loadMetadataBase(undefined, "https://econ-canon.vercel.app"),
      ).toBe("https://econ-canon.vercel.app/");
      expect(
        await loadMetadataBase(undefined, "econ-canon.vercel.app"),
      ).toBe("https://econ-canon.vercel.app/");
      expect(
        await loadMetadataBase(undefined, "javascript:alert(1)"),
      ).toBeUndefined();
      expect(
        await loadMetadataBase("https://user:pass@example.com", undefined),
      ).toBeUndefined();
      expect(
        await loadMetadataBase(undefined, "/etc/passwd"),
      ).toBeUndefined();
      expect(
        await loadMetadataBase(undefined, "\\evil.com"),
      ).toBeUndefined();
      expect(
        await loadMetadataBase("  https://canon.decentralised.co  ", "econ-canon.vercel.app"),
      ).toBe("https://canon.decentralised.co/");
    } finally {
      if (prevSiteUrl === undefined) {
        delete process.env.NEXT_PUBLIC_SITE_URL;
      } else {
        process.env.NEXT_PUBLIC_SITE_URL = prevSiteUrl;
      }
      if (prevVercelUrl === undefined) {
        delete process.env.VERCEL_PROJECT_PRODUCTION_URL;
      } else {
        process.env.VERCEL_PROJECT_PRODUCTION_URL = prevVercelUrl;
      }
      fontMocks.ebGaramondCalls.length = prevGaramondCount;
      fontMocks.jetbrainsMonoCalls.length = prevMonoCount;
    }
  });
});

describe("Tier 5 Layout & QuickJump Hardening (F5 & G-SEC-01)", () => {
  it("dispatches synchronous dco:route-navigate strictly before router.push on both click and Enter selection in QuickJump (G-SEC-01)", async () => {
    const user = userEvent.setup();
    const events: string[] = [];
    const onRouteNav = (event: Event): void => {
      const detail = (event as CustomEvent<{ href?: string }>).detail;
      events.push(`event:${detail?.href ?? ""}`);
    };
    window.addEventListener("dco:route-navigate", onRouteNav);
    navMocks.push.mockImplementation((href: string) => {
      events.push(`push:${href}`);
    });

    try {
      const first = render(
        <QuickJump
          open
          studies={SAMPLE_STUDIES}
          replications={SAMPLE_REPLICATIONS}
        />,
      );
      const combobox = screen.getByRole("combobox");
      fireEvent.change(combobox, { target: { value: "Reinhart" } });
      const options = within(screen.getByRole("listbox")).getAllByRole(
        "option",
      );
      expect(options.length).toBeGreaterThan(0);

      // 1. Mouse click selection dispatches event BEFORE router.push
      await user.click(options[0]);
      expect(events.length).toBe(2);
      expect(events[0].startsWith("event:/")).toBe(true);
      expect(events[1]).toBe(`push:${events[0].slice("event:".length)}`);
      first.unmount();

      // 2. Keyboard Enter selection dispatches event BEFORE router.push
      events.length = 0;
      const second = render(
        <QuickJump
          open
          studies={SAMPLE_STUDIES}
          replications={SAMPLE_REPLICATIONS}
        />,
      );
      const combobox2 = screen.getByRole("combobox");
      fireEvent.change(combobox2, { target: { value: "Reinhart" } });
      fireEvent.keyDown(combobox2, { key: "Enter" });
      expect(events.length).toBe(2);
      expect(events[0].startsWith("event:/")).toBe(true);
      expect(events[1]).toBe(`push:${events[0].slice("event:".length)}`);
      second.unmount();
    } finally {
      window.removeEventListener("dco:route-navigate", onRouteNav);
    }
  });

  it("maintains compact below-sm mobile spacing and >=44px touch targets on Masthead across / and /methodology (F5)", () => {
    for (const routePath of ["/", "/methodology"]) {
      navMocks.pathname = routePath;
      const view = render(<Masthead />);
      const header = view.container.querySelector("header")!;
      const inner = header.firstElementChild as HTMLElement;
      expect(inner.className).toContain("gap-1.5");
      expect(inner.className).toContain("sm:gap-3");

      const methLinks = screen.getAllByRole("link", { name: /Methodology/i });
      const mobileMeth = methLinks.find((el) => el.className.includes("lg:hidden"));
      expect(mobileMeth).toBeDefined();
      expect(mobileMeth?.className).toContain("min-h-[44px]");
      expect(mobileMeth?.className).toContain("min-w-[44px]");

      const searchBtn = screen.getByRole("button", {
        name: /Search studies, replications and series/i,
      });
      expect(searchBtn.className).toContain("min-h-[44px]");
      expect(searchBtn.className).toContain("min-w-[44px]");
      view.unmount();
    }
  });
});
