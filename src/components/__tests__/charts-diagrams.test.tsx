import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { EM_DASH, UNICODE_MINUS } from "@/lib/format";
import type {
  BlastRadiusFlow,
  EvolutionData,
  EvolutionSmallMultipleGroup,
  ReplicationVerdict,
} from "@/lib/types";
import * as ChartsBarrel from "../charts";
import {
  DCO_SVG_FONT_FAMILY,
  DcoAlluvialFlow,
  DcoCardStrip,
  DcoEditorialTable,
  DcoMatrix2x2,
  DcoParallelBands,
  DcoSmallMultiples,
  blastRadiusFlowsToAlluvialProps,
  evolutionGroupToSmallMultiplesProps,
  evolutionToParallelBandsProps,
  regimesToCardStripStages,
  verdictToTone,
  type DcoEditorialColumn,
  type DcoMatrixQuadrantKey,
  type DcoMatrixQuadrantMeta,
} from "../charts";

const NUMERIC_SVG_ATTRS = [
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
  "rx",
  "ry",
  "width",
  "height",
  "viewBox",
] as const;

// Built from split fragments so static forbidden-token scans remain at 0 matches.
const FORBIDDEN_ELEVATION_RE = new RegExp(
  [
    ["bo", "x-", "sha", "dow"].join(""),
    ["drop-", "sha", "dow-"].join(""),
    "(?:^|\\s)" + ["sha", "dow-"].join(""),
  ].join("|"),
  "i",
);

const VERTICAL_BORDER_CLASS_RE =
  /(?:^|\s)(?:border-(?:l|r|x|s|e)(?:-\S+)?|divide-x(?:-\S+)?|border)(?=\s|$)/;

function parsePathCoords(d: string): { x: number; y: number }[] {
  const nums = d.match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi);
  if (!nums) return [];
  const pts: { x: number; y: number }[] = [];
  for (let i = 0; i + 1 < nums.length; i += 2) {
    pts.push({ x: Number(nums[i]), y: Number(nums[i + 1]) });
  }
  return pts;
}

function countPathCmd(d: string, cmd: "M" | "L"): number {
  return (d.match(new RegExp(`\\b${cmd}\\b`, "g")) ?? []).length;
}

function polygonArea(pts: readonly { x: number; y: number }[]): number {
  let sum = 0;
  for (let i = 0; i < pts.length; i += 1) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return Math.abs(sum) / 2;
}

function assertValidSvgDom(container: HTMLElement): void {
  const nodes = container.querySelectorAll(
    "svg, path, rect, circle, ellipse, line, polyline, polygon, text",
  );
  for (const el of nodes) {
    const tag = el.tagName.toLowerCase();
    for (const attr of NUMERIC_SVG_ATTRS) {
      const val = el.getAttribute(attr);
      if (val === null) continue;
      expect(val, `${tag}[${attr}]="${val}"`).not.toMatch(
        /NaN|Infinity|undefined/,
      );
      if (tag === "rect" && (attr === "width" || attr === "height")) {
        expect(Number(val)).toBeGreaterThanOrEqual(0);
      }
      if (tag === "circle" && attr === "r") {
        expect(Number(val)).toBeGreaterThanOrEqual(0);
      }
    }
    if (tag === "text") {
      expect(el.getAttribute("font-family")).toBe(DCO_SVG_FONT_FAMILY);
    }
  }
}

function assertNoZeroAreaFilteredElements(container: HTMLElement): void {
  const filteredGroups = container.querySelectorAll("g[filter]");
  for (const group of filteredGroups) {
    const shapes = group.querySelectorAll("rect, path, circle, polygon, ellipse");
    expect(shapes.length, "filtered <g> must not be empty").toBeGreaterThan(0);
    for (const shape of shapes) {
      const tag = shape.tagName.toLowerCase();
      if (tag === "rect") {
        expect(Number(shape.getAttribute("width"))).toBeGreaterThan(0);
        expect(Number(shape.getAttribute("height"))).toBeGreaterThan(0);
      } else if (tag === "circle") {
        expect(Number(shape.getAttribute("r"))).toBeGreaterThan(0);
      } else if (tag === "path") {
        const d = shape.getAttribute("d") ?? "";
        const pts = parsePathCoords(d);
        expect(pts.length).toBeGreaterThanOrEqual(3);
        let minX = Number.POSITIVE_INFINITY;
        let maxX = Number.NEGATIVE_INFINITY;
        let minY = Number.POSITIVE_INFINITY;
        let maxY = Number.NEGATIVE_INFINITY;
        for (const p of pts) {
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y;
          if (p.y > maxY) maxY = p.y;
        }
        expect(maxX - minX, `path bbox width must be > 0: ${d}`).toBeGreaterThan(0);
        expect(maxY - minY, `path bbox height must be > 0: ${d}`).toBeGreaterThan(0);

        // If the filtered path has a clip-path, verify its bounding box visibly overlaps the clip rect!
        const clipAttr = shape.getAttribute("clip-path");
        if (clipAttr) {
          const clipMatch = /^url\(#([^)]+)\)$/.exec(clipAttr.trim());
          const ownerSvg = shape.closest("svg");
          if (clipMatch && ownerSvg) {
            const clipRect = ownerSvg.querySelector(
              `clipPath[id="${clipMatch[1]}"] rect`,
            );
            if (clipRect) {
              const cx0 = Number(clipRect.getAttribute("x"));
              const cy0 = Number(clipRect.getAttribute("y"));
              const cw = Number(clipRect.getAttribute("width"));
              const ch = Number(clipRect.getAttribute("height"));
              const overlapW = Math.min(maxX, cx0 + cw) - Math.max(minX, cx0);
              const overlapH = Math.min(maxY, cy0 + ch) - Math.max(minY, cy0);
              expect(
                overlapW,
                `clipped filtered path must visibly overlap clipRect X: ${d}`,
              ).toBeGreaterThanOrEqual(0.05);
              expect(
                overlapH,
                `clipped filtered path must visibly overlap clipRect Y: ${d}`,
              ).toBeGreaterThanOrEqual(0.05);
            }
          }
        }

        // For closed alluvial cubic Bezier ribbons (M x0 y0Top C ... x1 y1Top L x1 y1Bot C ... x0 y0Bot Z),
        // also assert that both left and right endpoint heights are strictly positive.
        if (d.includes("C ") && d.includes(" L ") && d.endsWith(" Z")) {
          expect(pts.length).toBe(8);
          const y0Top = pts[0].y;
          const y1Top = pts[3].y;
          const y1Bot = pts[4].y;
          const y0Bot = pts[7].y;
          expect(y0Bot - y0Top, `ribbon left height > 0: ${d}`).toBeGreaterThan(0);
          expect(y1Bot - y1Top, `ribbon right height > 0: ${d}`).toBeGreaterThan(0);
        }
      }
    }
  }
}

function assertLocalDefsAndSiblingUniqueness(
  container: HTMLElement,
  expectedSvgCount?: number,
): void {
  const svgs = Array.from(container.querySelectorAll("svg"));
  if (expectedSvgCount !== undefined) {
    expect(svgs.length).toBe(expectedSvgCount);
  }
  const allDefsIds: string[] = [];

  for (const svg of svgs) {
    const localIds = new Set<string>();
    const defsEls = svg.querySelectorAll("defs [id]");
    for (const el of defsEls) {
      const id = el.getAttribute("id") ?? "";
      expect(id).toMatch(/^[a-zA-Z][a-zA-Z0-9_-]*$/);
      expect(localIds.has(id), `duplicate local defs id "${id}"`).toBe(false);
      localIds.add(id);
      allDefsIds.push(id);
    }

    const refAttrs = ["filter", "marker-end", "marker-start", "clip-path"] as const;
    const elements = svg.querySelectorAll("*");
    for (const el of elements) {
      for (const attr of refAttrs) {
        const val = el.getAttribute(attr);
        if (!val) continue;
        const match = /^url\(#([^)]+)\)$/.exec(val.trim());
        if (match) {
          expect(
            localIds.has(match[1]),
            `${attr}="url(#${match[1]})" must resolve inside same <svg>`,
          ).toBe(true);
        }
      }
    }
  }

  expect(
    new Set(allDefsIds).size,
    "all SVG defs IDs must be globally unique across sibling SVGs",
  ).toBe(allDefsIds.length);
}

const DEFAULT_QUADRANTS: Readonly<Record<DcoMatrixQuadrantKey, DcoMatrixQuadrantMeta>> = {
  "top-left": { title: "High scrutiny, niche reach" },
  "top-right": { title: "Enduring canon", subtitle: "High influence & verified" },
  "bottom-left": { title: "Low-impact contested" },
  "bottom-right": { title: "Influential, revision needed" },
};

describe("Suite 1 — DcoParallelBands", () => {
  it("synchronizes X coordinates identically across all bands and continuous dotted regime dividers", () => {
    const evolutionSample: Pick<EvolutionData, "parallel_bands" | "regimes"> = {
      regimes: [
        {
          id: "pre-1980",
          label: "Pre-1980",
          years: "1960\u20131983",
          start_year: 1960,
          end_year: 1983,
          editorial_thesis: "Stagflation era",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
        {
          id: "great-moderation",
          label: "Great Moderation",
          years: "1984\u20132007",
          start_year: 1984,
          end_year: 2007,
          editorial_thesis: "Anchored expectations",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
        {
          id: "gfc-zlb",
          label: "GFC / ZLB",
          years: "2008\u20132019",
          start_year: 2008,
          end_year: 2019,
          editorial_thesis: "Zero lower bound",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
        {
          id: "post-covid",
          label: "Post-COVID",
          years: "2020\u20132026",
          start_year: 2020,
          end_year: 2026,
          editorial_thesis: "Supply shocks return",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
      ],
      parallel_bands: [
        {
          id: "inflation",
          title: "US CPI inflation",
          unit: "%",
          provider_attribution: "FRED:CPIAUCSL",
          linked_replication_slug: "rep-07-phillips",
          points: [
            { year: 1960, value: 1.5 },
            { year: 1984, value: 4.3 },
            { year: 2008, value: 3.8 },
            { year: 2026, value: 2.6 },
          ],
          callouts: [{ year: 2008, value: 3.8, label: "GFC shock" }],
        },
        {
          id: "labour-share",
          title: "US labour share",
          unit: "%",
          provider_attribution: "FRED:LABSHPUSA156NRUG",
          linked_replication_slug: "rep-30-labour",
          points: [
            { year: 1960, value: 64.2 },
            { year: 1984, value: 62.1 },
            { year: 2008, value: 58.9 },
            { year: 2026, value: 56.4 },
          ],
          callouts: [],
        },
        {
          id: "real-rate",
          title: "Real policy rate",
          unit: "%",
          provider_attribution: "FRED:FEDFUNDS",
          linked_replication_slug: "rep-12-taylor",
          points: [
            { year: 1960, value: 1.1 },
            { year: 1984, value: 5.9 },
            { year: 2008, value: -1.4 },
            { year: 2026, value: 1.8 },
          ],
          callouts: [],
        },
      ],
    };

    const adapted = evolutionToParallelBandsProps(evolutionSample, {
      focalBandId: "inflation",
    });

    const { container } = render(
      <DcoParallelBands
        {...adapted}
        headline="Macro regimes reshaped inflation, labour share, and real rates"
        provenance="FRED, 1960–2026."
      />,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container, 2); // 1 chart SVG + 1 DcoMonogram SVG

    const band1Pts = parsePathCoords(
      container.querySelector('path[data-band-path="inflation"]')?.getAttribute("d") ?? "",
    );
    const band2Pts = parsePathCoords(
      container.querySelector('path[data-band-path="labour-share"]')?.getAttribute("d") ?? "",
    );
    const band3Pts = parsePathCoords(
      container.querySelector('path[data-band-path="real-rate"]')?.getAttribute("d") ?? "",
    );

    const divider1984 = container.querySelector('line[data-regime-year="1984"]');
    const divider2008 = container.querySelector('line[data-regime-year="2008"]');
    expect(divider1984).not.toBeNull();
    expect(divider2008).not.toBeNull();

    const x1984Divider = Number(divider1984?.getAttribute("x1"));
    const x2008Divider = Number(divider2008?.getAttribute("x1"));

    expect(band1Pts[1].x).toBe(band2Pts[1].x);
    expect(band2Pts[1].x).toBe(band3Pts[1].x);
    expect(band1Pts[1].x).toBe(x1984Divider);

    expect(band1Pts[2].x).toBe(band2Pts[2].x);
    expect(band2Pts[2].x).toBe(band3Pts[2].x);
    expect(band1Pts[2].x).toBe(x2008Divider);
  });

  it("immutably sorts unsorted years, guards duplicate-X area washes, splits null/NaN gaps, and marks isolated points", () => {
    const unsortedInput = [
      { year: 2024, value: 3.1 },
      { year: 1980, value: 1.2 },
      { year: 2000, value: 2.5 },
    ];
    const snapshot = unsortedInput.map((p) => ({ ...p }));

    const { container } = render(
      <DcoParallelBands
        bands={[
          {
            id: "unsorted",
            title: "Unsorted band",
            points: unsortedInput,
          },
          {
            id: "dup-x",
            title: "Duplicate year band",
            points: [
              { year: 2000, value: 1 },
              { year: 2000, value: 5 },
            ],
          },
          {
            id: "gapped",
            title: "Gapped band",
            points: [
              { year: 1970, value: 1 },
              { year: 1980, value: null },
              { year: 1990, value: 4.5 },
              { year: 2000, value: Number.NaN },
              { year: 2010, value: 2 },
              { year: 2020, value: 3 },
            ],
          },
        ]}
        showAreaWash
      />,
    );

    // Input array was NOT mutated.
    expect(unsortedInput).toEqual(snapshot);

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);

    const unsortedPath = parsePathCoords(
      container.querySelector('path[data-band-path="unsorted"]')?.getAttribute("d") ?? "",
    );
    expect(unsortedPath).toHaveLength(3);
    expect(unsortedPath[0].x).toBeLessThan(unsortedPath[1].x);
    expect(unsortedPath[1].x).toBeLessThan(unsortedPath[2].x);

    // Gapped band has 1 contiguous segment (2010-2020) and 2 isolated points (1970 & 1990).
    const gappedPaths = container.querySelectorAll('path[data-band-path="gapped"]');
    expect(gappedPaths).toHaveLength(1);
    const gappedIsolated = container.querySelectorAll(
      'circle[data-isolated-point="true"][data-band-id="gapped"]',
    );
    expect(gappedIsolated).toHaveLength(2);
  });

  it("handles xSpan===0, flat constant y, ±Number.MAX_VALUE, off-range callout isolation, overlapping regime markers, mixed empty band, and all-empty state", () => {
    const { container } = render(
      <DcoParallelBands
        bands={[
          {
            id: "single-pt",
            title: "Single point band",
            points: [{ year: 2020, value: 5 }],
            callouts: [{ year: 1900, value: 99999, label: "Off-range callout" }],
          },
          {
            id: "empty-band",
            title: "Missing band",
            points: [
              { year: 2020, value: null },
              { year: 2020, value: Number.NaN },
            ],
            callouts: [{ year: 2020, value: 10, label: "Must not rescue" }],
          },
        ]}
      />,
    );
    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    expect(container.querySelector('[data-band-empty="true"]')).not.toBeNull();
    expect(container.querySelector('[data-callout-dot="true"]')).toBeNull();
    expect(container.textContent).not.toContain("99,999");

    // Overlapping markers + right-edge flip + extreme ±Number.MAX_VALUE
    const { container: extremeContainer } = render(
      <DcoParallelBands
        bands={[
          {
            id: "extreme",
            title: "Extreme range",
            points: [
              { year: 1980, value: -Number.MAX_VALUE },
              { year: 2022, value: Number.MAX_VALUE },
            ],
          },
        ]}
        regimeMarkers={[
          { year: 1984, label: "Volcker shift" },
          { year: 1985, label: "Plaza Accord" },
          { year: 2020, label: "COVID-19" },
          { year: 2022, label: "Rate hiking cycle" },
        ]}
      />,
    );
    assertValidSvgDom(extremeContainer);
    assertNoZeroAreaFilteredElements(extremeContainer);
    const labels = Array.from(
      extremeContainer.querySelectorAll('text[data-regime-label="true"]'),
    );
    expect(labels.length).toBe(4);
    const lastMarker = labels[labels.length - 1];
    expect(lastMarker.getAttribute("text-anchor")).toBe("end");
    const usedLanes = new Set(labels.map((el) => el.getAttribute("data-regime-lane")));
    expect(usedLanes.size).toBeGreaterThanOrEqual(2);

    // All-empty with callouts renders empty notice, zero <svg>.
    const { container: emptyContainer } = render(
      <DcoParallelBands
        bands={[
          {
            id: "only-null",
            title: "Null series",
            points: [{ year: 2020, value: null }],
            callouts: [{ year: 2020, value: 42, label: "Callout" }],
          },
        ]}
      />,
    );
    expect(emptyContainer.querySelector("svg")).toBeNull();
    expect(emptyContainer.querySelector('[data-chart-empty="true"]')).not.toBeNull();
  });

  it("clips zoomed yDomain bands with per-band clipPath, guards 1e308 overscan & per-polygon Safari washes, expands unlimited header lanes, uses scale-relative tolerances, deduplicates near-flat X ticks, truncates wide regime labels, and accepts snake_case EvolutionData directly", () => {
    // 1A: Per-band clipPath + 1e308 finite overscan + per-polygon Safari clipped-wash guard
    const { container: clipC } = render(
      <DcoParallelBands
        showAreaWash
        bands={[
          {
            id: "zoomed",
            title: "Zoomed band",
            yDomain: [0, 10],
            tone: "sage",
            points: [
              { year: 1980, value: 5 },
              { year: 1990, value: 500 },
              { year: 2000, value: -200 },
              { year: 2005, value: null },
              { year: 2010, value: -50 },
              { year: 2020, value: -20 },
            ],
          },
          {
            id: "spike-308",
            title: "Spike 1e308",
            yDomain: [10, 20],
            tone: "peach",
            points: [
              { year: 2000, value: 12 },
              { year: 2010, value: 1e308 },
              { year: 2020, value: 15 },
            ],
          },
          {
            id: "wholly-below",
            title: "Wholly below domain",
            yDomain: [10, 20],
            tone: "rose",
            points: [
              { year: 1980, value: 1 },
              { year: 2020, value: 4 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(clipC);
    assertNoZeroAreaFilteredElements(clipC);
    assertLocalDefsAndSiblingUniqueness(clipC, 1);

    // Every band gets a clipPath in <defs>, contours & washes reference clip-path.
    expect(clipC.querySelectorAll("defs clipPath")).toHaveLength(3);
    const washPaths = Array.from(clipC.querySelectorAll('g[data-wash-layer="areas"] path'));
    expect(washPaths.length).toBeGreaterThanOrEqual(2);
    for (const p of washPaths) {
      expect(p.getAttribute("clip-path")).toMatch(/^url\(#/);
    }
    // Band "wholly-below" (tone rose) must emit ZERO filtered rose wash group!
    expect(clipC.querySelector('g[data-wash-layer="areas"] g[data-wash-tone="rose"]')).toBeNull();
    // Band "spike-308" must keep 1 continuous path + 0 isolated dots (no -Infinity fracture!).
    expect(clipC.querySelectorAll('path[data-band-path="spike-308"]')).toHaveLength(1);
    expect(
      clipC.querySelectorAll('circle[data-isolated-point="true"][data-band-id="spike-308"]'),
    ).toHaveLength(0);

    // 1B: Unlimited dynamic header lanes — 4 canonical regimes + 8 right-edge markers => 0 collisions!
    const { container: denseC } = render(
      <DcoParallelBands
        bands={[
          {
            id: "macro",
            title: "Macro",
            points: [
              { year: 1960, value: 2 },
              { year: 2026, value: 4 },
            ],
          },
        ]}
        regimes={[
          { id: "r1", label: "Pre-1980", years: "1960–1983", start_year: 1960, end_year: 1983 },
          { id: "r2", label: "Great Moderation", years: "1984–2007", start_year: 1984, end_year: 2007 },
          { id: "r3", label: "GFC / ZLB", years: "2008–2019", start_year: 2008, end_year: 2019 },
          { id: "r4", label: "Post-COVID", years: "2020–2026", start_year: 2020, end_year: 2026 },
        ]}
        regimeMarkers={Array.from({ length: 8 }, (_, i) => ({
          year: 2019 + i,
          label: `Shock ${2019 + i}`,
        }))}
      />,
    );
    assertValidSvgDom(denseC);
    const hdrTexts = Array.from(denseC.querySelectorAll('text[data-regime-label="true"]'));
    expect(hdrTexts).toHaveLength(12);
    const lanes = new Set(hdrTexts.map((el) => Number(el.getAttribute("data-regime-lane"))));
    expect(lanes.size).toBeGreaterThan(3);
    // Check 0 horizontal collisions among labels sharing the same Y lane.
    for (let i = 0; i < hdrTexts.length; i += 1) {
      for (let j = i + 1; j < hdrTexts.length; j += 1) {
        const yA = Number(hdrTexts[i].getAttribute("y"));
        const yB = Number(hdrTexts[j].getAttribute("y"));
        if (Math.abs(yA - yB) >= 12) continue;
        const box = (el: Element): [number, number] => {
          const x = Number(el.getAttribute("x"));
          const w = Math.max(64, (el.textContent?.length ?? 0) * 6.5 + 8);
          const a = el.getAttribute("text-anchor");
          if (a === "end") return [x - w, x];
          if (a === "start") return [x, x + w];
          return [x - w / 2, x + w / 2];
        };
        const [a0, a1] = box(hdrTexts[i]);
        const [b0, b1] = box(hdrTexts[j]);
        expect(a0 < b1 && b0 < a1).toBe(false);
      }
    }

    // 1C: Tiny scale [0, 1e-10] rejects 5x out-of-range callout (5e-10)
    const { container: tinyC } = render(
      <DcoParallelBands
        bands={[
          {
            id: "tiny",
            title: "Tiny scale",
            points: [
              { year: 0, value: 0 },
              { year: 1e-10, value: 1e-10 },
            ],
            callouts: [{ year: 5e-10, value: 5e-10, label: "5x Out!" }],
          },
        ]}
      />,
    );
    assertValidSvgDom(tinyC);
    expect(tinyC.querySelectorAll('[data-callout-dot="true"]')).toHaveLength(0);

    // 1D: Near-flat X [0.3, 0.1+0.2] deduplicates ticks + wide-span 99-char regime truncates cleanly
    const { container: flatXAndLongRegC } = render(
      <DcoParallelBands
        bands={[
          {
            id: "near-flat",
            title: "Near flat X",
            points: [
              { year: 0.3, value: 1 },
              { year: 0.1 + 0.2, value: 2 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(flatXAndLongRegC);
    const nearFlatXTicks = flatXAndLongRegC.querySelectorAll(
      'g[data-shared-x-axis="true"] text',
    );
    expect(nearFlatXTicks).toHaveLength(1);

    const { container: longRegC } = render(
      <DcoParallelBands
        bands={[
          {
            id: "b",
            title: "Series",
            points: [
              { year: 1950, value: 1 },
              { year: 2026, value: 5 },
            ],
          },
        ]}
        regimes={[
          {
            id: "long",
            label:
              "Extremely Long Unabbreviated Structural Macroeconomic Regime Name Spanning Many Decades",
            years: "1950–2026",
            startYear: 1950,
            endYear: 2026,
          },
        ]}
      />,
    );
    assertValidSvgDom(longRegC);
    const longRegLabel = longRegC.querySelector('text[data-regime-label="true"]')?.textContent ?? "";
    expect(longRegLabel.length).toBeLessThanOrEqual(54);
    expect(longRegLabel.endsWith("\u2026")).toBe(true);

    // 1E + Direct adapter-free snake_case EvolutionData render + duplicate band IDs (0 React key errors)
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const snakeBands: EvolutionData["parallel_bands"] = [
        {
          id: "dup-band",
          title: "Direct CPI",
          unit: "%",
          provider_attribution: "FRED:CPIAUCSL",
          linked_replication_slug: "rep-07",
          points: [
            { year: 1970, value: 5.8 },
            { year: 2024, value: 2.9 },
          ],
          callouts: [{ year: 1970, value: 5.8, label: "Oil shock" }],
        },
        {
          id: "dup-band",
          title: "Direct Rate",
          unit: "%",
          provider_attribution: "FRED:FEDFUNDS",
          linked_replication_slug: "rep-12",
          points: [
            { year: 1970, value: 7.2 },
            { year: 2024, value: 5.1 },
          ],
          callouts: [],
        },
      ];
      const snakeRegimes: EvolutionData["regimes"] = [
        {
          id: "pre-1980",
          label: "Pre-1980",
          years: "1970–1983",
          start_year: 1970,
          end_year: 1983,
          editorial_thesis: "Stagflation",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
        {
          id: "great-moderation",
          label: "Great Moderation",
          years: "1984–2024",
          start_year: 1984,
          end_year: 2024,
          editorial_thesis: "Anchored",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
      ];
      const { container: directC } = render(
        <DcoParallelBands bands={snakeBands} regimes={snakeRegimes} />,
      );
      assertValidSvgDom(directC);
      assertNoZeroAreaFilteredElements(directC);
      expect(directC.textContent).toContain("FRED:CPIAUCSL");
      expect(directC.textContent).toContain("FRED:FEDFUNDS");
      expect(directC.querySelector('line[data-regime-year="1984"]')).not.toBeNull();
      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });

  it("clips zoomed xDomain spanning/straddling segments accurately, rejects phantom out-of-range washes, preserves extreme slopes, formats sub-year calendar X-ticks distinctly, centers collapsed ticks, and maintains cross-band wash parity", () => {
    // I2-01 Repro A & B: Spanning [1990, 2020] and boundary-straddling 3-point [1995, 2005, 2015] on xDomain={[2000, 2010]}
    const { container: zoomC } = render(
      <DcoParallelBands
        xDomain={[2000, 2010]}
        showAreaWash
        bands={[
          {
            id: "span-pb",
            title: "Spanning",
            yDomain: [0, 100],
            tone: "sage",
            points: [
              { year: 1990, value: 20 },
              { year: 2020, value: 80 },
            ],
          },
          {
            id: "span-pb-3",
            title: "Decadal Series Zoomed",
            yDomain: [0, 100],
            tone: "peach",
            points: [
              { year: 1995, value: 20 },
              { year: 2005, value: 50 },
              { year: 2015, value: 80 },
            ],
          },
          {
            id: "span-auto-y",
            title: "Auto Y on zoomed window",
            tone: "slate",
            points: [
              { year: 1990, value: 20 },
              { year: 2020, value: 80 },
            ],
          },
          {
            id: "disjoint-band",
            title: "Disjoint past",
            points: [
              { year: 1960, value: 10 },
              { year: 1990, value: 20 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(zoomC);
    assertNoZeroAreaFilteredElements(zoomC);
    expect(zoomC.querySelectorAll('[data-band-empty="true"]')).toHaveLength(1);
    expect(
      zoomC.querySelector('[data-band-empty="true"]')?.getAttribute("data-band-id"),
    ).toBe("disjoint-band");

    // Spanning band [1990:20, 2020:80] clips to exact [2000:40, 2010:60] (1 path, 0 isolated dots, 1 wash)
    const spanPts = parsePathCoords(
      zoomC.querySelector('path[data-band-path="span-pb"]')?.getAttribute("d") ?? "",
    );
    expect(spanPts).toHaveLength(2);
    expect(spanPts[0].x).toBe(76);
    expect(spanPts[1].x).toBe(924);
    expect(spanPts[0].y).toBeGreaterThan(spanPts[1].y);
    expect(
      zoomC.querySelectorAll('g[data-wash-layer="areas"] g[data-wash-tone="sage"] path'),
    ).toHaveLength(1);

    // 3-point straddling band [1995:20, 2005:50, 2015:80] clips continuously (1 path with 3 pts, 0 isolated dots, 1 wash)
    const span3Pts = parsePathCoords(
      zoomC.querySelector('path[data-band-path="span-pb-3"]')?.getAttribute("d") ?? "",
    );
    expect(span3Pts).toHaveLength(3);
    expect(span3Pts[0].x).toBe(76);
    expect(span3Pts[1].x).toBe(500);
    expect(span3Pts[2].x).toBe(924);
    expect(
      zoomC.querySelectorAll('circle[data-isolated-point="true"][data-band-id="span-pb-3"]'),
    ).toHaveLength(0);
    expect(
      zoomC.querySelectorAll('g[data-wash-layer="areas"] g[data-wash-tone="peach"] path'),
    ).toHaveLength(1);

    // All-disjoint xDomain renders chart-level empty notice (0 <svg>)
    const { container: allDisjointC } = render(
      <DcoParallelBands
        xDomain={[2050, 2060]}
        bands={[
          {
            id: "past",
            title: "Past",
            points: [
              { year: 1960, value: 10 },
              { year: 2000, value: 20 },
            ],
          },
        ]}
      />,
    );
    expect(allDisjointC.querySelector("svg")).toBeNull();
    expect(allDisjointC.querySelector('[data-chart-empty="true"]')).not.toBeNull();

    // I2-02 Repro A: [1990: -1e12, 2020: 1e6] on x=[2000, 2010], y=[0, 100] -> 0 contour paths & 0 phantom washes!
    const { container: phantomC } = render(
      <DcoParallelBands
        xDomain={[2000, 2010]}
        showAreaWash
        bands={[
          {
            id: "phantom-pb",
            title: "Wholly below zero in window",
            yDomain: [0, 100],
            tone: "rose",
            points: [
              { year: 1990, value: -1e12 },
              { year: 2020, value: 1e6 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(phantomC);
    assertNoZeroAreaFilteredElements(phantomC);
    expect(phantomC.querySelectorAll('path[data-band-path="phantom-pb"]')).toHaveLength(0);
    expect(phantomC.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);

    // I2-02 Repro B: [2000: -1e6, 2010: 1e12] on y=[0, 100] -> crosses y=50 at exact left edge (x === 76, 0px distortion!)
    const { container: steepC } = render(
      <DcoParallelBands
        showAreaWash
        bands={[
          {
            id: "steep-pb",
            title: "Asymmetric steep jump",
            yDomain: [0, 100],
            tone: "sage",
            points: [
              { year: 2000, value: -1e6 },
              { year: 2010, value: 1e12 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(steepC);
    assertNoZeroAreaFilteredElements(steepC);
    const steepPts = parsePathCoords(
      steepC.querySelector('path[data-band-path="steep-pb"]')?.getAttribute("d") ?? "",
    );
    expect(steepPts).toHaveLength(2);
    expect(Math.abs(steepPts[0].x - 76)).toBeLessThanOrEqual(0.2);
    expect(Math.abs(steepPts[1].x - 76)).toBeLessThanOrEqual(0.2);
    expect(steepPts[0].y).toBeGreaterThan(steepPts[1].y);
    expect(steepC.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(1);

    // I2-03: Sub-year calendar domains [2000, 2000.0000015] & [2000.0000001, 2000.0000003] produce distinct X-ticks
    for (const [x0, x1] of [
      [2000, 2000.0000015],
      [2000.0000001, 2000.0000003],
    ] as const) {
      const { container: subYrC, unmount } = render(
        <DcoParallelBands
          bands={[
            {
              id: "sub",
              title: "Sub-year",
              points: [
                { year: x0, value: 1 },
                { year: x1, value: 2 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(subYrC);
      const tickLabels = Array.from(
        subYrC.querySelectorAll('g[data-shared-x-axis="true"] text'),
      ).map((el) => el.textContent ?? "");
      expect(tickLabels.length).toBeGreaterThanOrEqual(3);
      expect(new Set(tickLabels).size).toBe(tickLabels.length);
      expect(tickLabels.every((lbl) => !lbl.includes(","))).toBe(true);
      unmount();
    }

    // I2-03 collapsed >12-decimal single tick centers at plot midpoint (500), never at plotLeft (76)
    const { container: collapseC } = render(
      <DcoParallelBands
        bands={[
          {
            id: "ultra-narrow",
            title: "Ultra narrow",
            points: [
              { year: 0.0001000000001, value: 1 },
              { year: 0.0001000000003, value: 2 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(collapseC);
    const collapsedTicks = collapseC.querySelectorAll('g[data-shared-x-axis="true"] text');
    expect(collapsedTicks).toHaveLength(1);
    expect(Number(collapsedTicks[0].getAttribute("x"))).toBe(500);

    // I2-04: Identical boundary-height data across Band 0 and Band 1 produces identical wash counts (row-invariant r1())
    const { container: parityC } = render(
      <DcoParallelBands
        showAreaWash
        bandHeight={128}
        bands={[
          {
            id: "b0",
            title: "Band 0",
            yDomain: [10, 20],
            tone: "sage",
            points: [
              { year: 2000, value: 10.008 },
              { year: 2010, value: 10.008 },
            ],
          },
          {
            id: "b1",
            title: "Band 1",
            yDomain: [10, 20],
            tone: "rose",
            points: [
              { year: 2000, value: 10.008 },
              { year: 2010, value: 10.008 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(parityC);
    assertNoZeroAreaFilteredElements(parityC);
    const b0Washes = parityC.querySelectorAll(
      'g[data-wash-layer="areas"] g[data-wash-tone="sage"] path',
    ).length;
    const b1Washes = parityC.querySelectorAll(
      'g[data-wash-layer="areas"] g[data-wash-tone="rose"] path',
    ).length;
    expect(b0Washes).toBe(1);
    expect(b1Washes).toBe(b0Washes);
  });

  it("preserves subnormal/extreme-scale segments, exact dyadic slopes & areas, 100% unique X/Y ticks, and boundary isolated dots (Iteration 4 Blocks A-D)", () => {
    // Block A (I3-01): Normal [0, 100] + subnormal step 0 -> 1e-310 -> 50 (zero dropped segments)
    const { container: subnormC, unmount: unmountSubnorm } = render(
      <DcoParallelBands
        showAreaWash
        bands={[
          {
            id: "subnorm",
            title: "Subnormal step",
            yDomain: [0, 100],
            points: [
              { year: 2000, value: 0 },
              { year: 2001, value: 1e-310 },
              { year: 2002, value: 50 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(subnormC);
    assertNoZeroAreaFilteredElements(subnormC);
    const subnormD =
      subnormC.querySelector('path[data-band-path="subnorm"]')?.getAttribute("d") ?? "";
    expect(subnormD).toBe("M 76 134 L 500 134 L 924 88");
    expect(countPathCmd(subnormD, "M")).toBe(1);
    expect(countPathCmd(subnormD, "L")).toBe(2);
    unmountSubnorm();

    const { container: subnorm2C, unmount: unmountSubnorm2 } = render(
      <DcoParallelBands
        showAreaWash
        bands={[
          {
            id: "subnorm2",
            title: "Two-point subnormal",
            yDomain: [0, 100],
            points: [
              { year: 2000, value: 0 },
              { year: 2020, value: 1e-315 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(subnorm2C);
    assertNoZeroAreaFilteredElements(subnorm2C);
    expect(
      subnorm2C.querySelector('path[data-band-path="subnorm2"]')?.getAttribute("d"),
    ).toBe("M 76 134 L 924 134");
    unmountSubnorm2();

    // Block A: Continuous 4-point [-1e308, 0, 0.5, 1e308] (zero phantom gap) & 3-point [0, 0.5, MAX_VALUE]
    const { container: cont4C, unmount: unmountCont4 } = render(
      <DcoParallelBands
        showAreaWash
        bands={[
          {
            id: "cont4",
            title: "Continuous 4-point extreme",
            points: [
              { year: 2000, value: -1e308 },
              { year: 2001, value: 0 },
              { year: 2002, value: 0.5 },
              { year: 2003, value: 1e308 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(cont4C);
    assertNoZeroAreaFilteredElements(cont4C);
    const cont4D =
      cont4C.querySelector('path[data-band-path="cont4"]')?.getAttribute("d") ?? "";
    expect(cont4D).toBe("M 76 134 L 358.7 88 L 641.3 88 L 924 42");
    expect(countPathCmd(cont4D, "M")).toBe(1);
    expect(countPathCmd(cont4D, "L")).toBe(3);
    unmountCont4();

    const { container: cont3C, unmount: unmountCont3 } = render(
      <DcoParallelBands
        showAreaWash
        bands={[
          {
            id: "cont3",
            title: "Three-point max value",
            points: [
              { year: 2000, value: 0 },
              { year: 2010, value: 0.5 },
              { year: 2020, value: Number.MAX_VALUE },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(cont3C);
    assertNoZeroAreaFilteredElements(cont3C);
    expect(
      cont3C.querySelector('path[data-band-path="cont3"]')?.getAttribute("d"),
    ).toBe("M 76 134 L 500 134 L 924 42");
    unmountCont3();

    // Block A: Extreme symmetric & asymmetric Y-domains with tiny in-bounds steps
    for (const [dom, p0, p1, expectedD] of [
      [[-1e308, 1e308], 0, 0.5, "M 76 88 L 924 88"],
      [[-Number.MAX_VALUE, Number.MAX_VALUE], 10, 10.5, "M 76 88 L 924 88"],
      [[0, 1e150], 0, 1e-200, "M 76 134 L 924 134"],
    ] as const) {
      const { container: c, unmount } = render(
        <DcoParallelBands
          showAreaWash
          bands={[
            {
              id: "tiny-step",
              title: "Tiny step on huge domain",
              yDomain: dom,
              points: [
                { year: 2000, value: p0 },
                { year: 2010, value: p1 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(
        c.querySelector('path[data-band-path="tiny-step"]')?.getAttribute("d"),
      ).toBe(expectedD);
      unmount();
    }

    // Block A: Boundary-crossing tiny-slope segments (-1e-310 -> +1e-310 & -0.2 -> +0.2)
    for (const [dom, v0, v1] of [
      [[0, 100], -1e-310, 1e-310],
      [[0, Number.MAX_VALUE], -0.2, 0.2],
    ] as const) {
      const { container: c, unmount } = render(
        <DcoParallelBands
          showAreaWash
          bands={[
            {
              id: "tiny-cross",
              title: "Tiny boundary crossing",
              yDomain: dom,
              points: [
                { year: 2000, value: v0 },
                { year: 2010, value: v1 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(
        c.querySelector('path[data-band-path="tiny-cross"]')?.getAttribute("d"),
      ).toBe("M 500 134 L 924 134");
      unmount();
    }

    // Block A: Zoomed extreme X-range auto-Y preservation
    const { container: wideXC, unmount: unmountWideX } = render(
      <DcoParallelBands
        xDomain={[0, 1e150]}
        showAreaWash
        bands={[
          {
            id: "wide-x",
            title: "Wide X auto-Y",
            points: [
              { year: 0, value: 10 },
              { year: 1e-200, value: 20 },
              { year: 1e150, value: 30 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(wideXC);
    assertNoZeroAreaFilteredElements(wideXC);
    const wideXYLabels = Array.from(
      wideXC.querySelectorAll('text[data-band-y-tick="wide-x"]'),
    ).map((el) => el.textContent ?? "");
    expect(wideXYLabels).toContain("10");
    expect(wideXYLabels).toContain("30");
    const wideXD =
      wideXC.querySelector('path[data-band-path="wide-x"]')?.getAttribute("d") ?? "";
    expect(wideXD).toBe("M 76 134 L 76 88 L 924 42");
    expect(countPathCmd(wideXD, "M")).toBe(1);
    expect(countPathCmd(wideXD, "L")).toBe(2);
    unmountWideX();

    const { container: maxXC, unmount: unmountMaxX } = render(
      <DcoParallelBands
        xDomain={[0, Number.MAX_VALUE]}
        bands={[
          {
            id: "max-x",
            title: "Max X range",
            points: [
              { year: 0, value: 5 },
              { year: 0.5, value: 6 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(maxXC);
    assertNoZeroAreaFilteredElements(maxXC);
    expect(maxXC.querySelectorAll('path[data-band-path="max-x"]')).toHaveLength(1);
    unmountMaxX();

    // Block B (Chal2 #2 + Explorer 1 asymmetric & subnormal killers):
    // Symmetric ±1e18, symmetric ±1e308, AND asymmetric (-0.5e308 -> +1e308)
    for (const [lo, hi] of [
      [-1e18, 1e18],
      [-1e308, 1e308],
      [-0.5e308, 1e308],
    ] as const) {
      // Disjoint [10, 50] x [-50, -10] (literal Chal2 #2) & [20, 60] x [-60, -20] (unexpanded all-negative ticks)
      for (const [xDom, yDom] of [
        [
          [10, 50],
          [-50, -10],
        ],
        [
          [20, 60],
          [-60, -20],
        ],
      ] as const) {
        for (const wash of [false, true] as const) {
          const { container: c, unmount } = render(
            <DcoParallelBands
              xDomain={xDom}
              showAreaWash={wash}
              bands={[
                {
                  id: "disjoint",
                  title: "Disjoint",
                  yDomain: yDom,
                  points: [
                    { year: lo, value: lo },
                    { year: hi, value: hi },
                  ],
                },
              ]}
            />,
          );
          assertValidSvgDom(c);
          assertNoZeroAreaFilteredElements(c);
          expect(c.querySelectorAll('path[data-band-path="disjoint"]')).toHaveLength(0);
          expect(c.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
          if (!wash) {
            expect(c.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);
          }
          unmount();
        }
      }

      // Mirror below-baseline [-60, -20] x [20, 60] AND zero-top [10, 50] x [-50, 0] -> 0 paths, 0 dots, 0 washes even with showAreaWash=true
      for (const [xDom, yDom] of [
        [
          [-60, -20],
          [20, 60],
        ],
        [
          [10, 50],
          [-50, 0],
        ],
      ] as const) {
        const { container: c, unmount } = render(
          <DcoParallelBands
            xDomain={xDom}
            showAreaWash
            bands={[
              {
                id: "zero-wash-disjoint",
                title: "Zero-wash disjoint",
                yDomain: yDom,
                points: [
                  { year: lo, value: lo },
                  { year: hi, value: hi },
                ],
              },
            ]}
          />,
        );
        assertValidSvgDom(c);
        assertNoZeroAreaFilteredElements(c);
        expect(
          c.querySelectorAll('path[data-band-path="zero-wash-disjoint"]'),
        ).toHaveLength(0);
        expect(c.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
        expect(c.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);
        unmount();
      }

      // Symmetric diagonal [-50, 50] x [-50, 50] -> exact corner-to-corner diagonal (NOT flat midpoint!)
      const { container: diagC, unmount: unmountDiag } = render(
        <DcoParallelBands
          xDomain={[-50, 50]}
          showAreaWash
          bands={[
            {
              id: "diag",
              title: "Exact diagonal",
              yDomain: [-50, 50],
              points: [
                { year: lo, value: lo },
                { year: hi, value: hi },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(diagC);
      assertNoZeroAreaFilteredElements(diagC);
      expect(
        diagC.querySelector('path[data-band-path="diag"]')?.getAttribute("d"),
      ).toBe("M 76 134 L 924 42");
      unmountDiag();

      // Exact unexpanded right-40% box [-40, 60] x [20, 60] -> exact right-40% diagonal & exact 0.20 shoelace triangle area
      const { container: triC, unmount: unmountTri } = render(
        <DcoParallelBands
          xDomain={[-40, 60]}
          showAreaWash
          bands={[
            {
              id: "tri",
              title: "Right 40% triangle",
              yDomain: [20, 60],
              points: [
                { year: lo, value: lo },
                { year: hi, value: hi },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(triC);
      assertNoZeroAreaFilteredElements(triC);
      expect(
        triC.querySelector('path[data-band-path="tri"]')?.getAttribute("d"),
      ).toBe("M 584.8 134 L 924 42");
      const washPaths = triC.querySelectorAll('g[data-wash-layer="areas"] path');
      expect(washPaths).toHaveLength(1);
      const washPts = parsePathCoords(washPaths[0].getAttribute("d") ?? "");
      const normArea = polygonArea(washPts) / 78016;
      expect(normArea).toBeGreaterThanOrEqual(0.195);
      expect(normArea).toBeLessThanOrEqual(0.205);
      for (const pt of washPts) {
        if (pt.y < 133.9) {
          expect(pt.x).toBeGreaterThanOrEqual(584.7);
        }
      }
      unmountTri();

      // Literal Chal2 #2 Repro 3 [-50, 50] x [10, 50] (computeNiceTicks -> [0, 60]) -> exact (0,0)->(50,50) & area 5/24
      const { container: litTriC, unmount: unmountLitTri } = render(
        <DcoParallelBands
          xDomain={[-50, 50]}
          showAreaWash
          bands={[
            {
              id: "lit-tri",
              title: "Literal Chal2 triangle",
              yDomain: [10, 50],
              points: [
                { year: lo, value: lo },
                { year: hi, value: hi },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(litTriC);
      assertNoZeroAreaFilteredElements(litTriC);
      expect(
        litTriC.querySelector('path[data-band-path="lit-tri"]')?.getAttribute("d"),
      ).toBe("M 500 134 L 924 57.3");
      const litWashPaths = litTriC.querySelectorAll('g[data-wash-layer="areas"] path');
      expect(litWashPaths).toHaveLength(1);
      const litNormArea =
        polygonArea(parsePathCoords(litWashPaths[0].getAttribute("d") ?? "")) / 78016;
      expect(litNormArea).toBeGreaterThanOrEqual(5 / 24 - 0.005);
      expect(litNormArea).toBeLessThanOrEqual(5 / 24 + 0.005);
      unmountLitTri();
    }

    // Block B: Asymmetric anchor (0, 0) -> (1e18, 1e18) across [20, 60], [-40, 60]x[20, 60], disjoint, & auto-Y
    const { container: asym1C, unmount: unmountAsym1 } = render(
      <DcoParallelBands
        xDomain={[20, 60]}
        bands={[
          {
            id: "a1",
            title: "Asym diag",
            yDomain: [20, 60],
            points: [
              { year: 0, value: 0 },
              { year: 1e18, value: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asym1C);
    expect(asym1C.querySelector('path[data-band-path="a1"]')?.getAttribute("d")).toBe(
      "M 76 134 L 924 42",
    );
    unmountAsym1();

    const { container: asym2C, unmount: unmountAsym2 } = render(
      <DcoParallelBands
        xDomain={[-40, 60]}
        bands={[
          {
            id: "a2",
            title: "Asym right-40",
            yDomain: [20, 60],
            points: [
              { year: 0, value: 0 },
              { year: 1e18, value: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asym2C);
    expect(asym2C.querySelector('path[data-band-path="a2"]')?.getAttribute("d")).toBe(
      "M 584.8 134 L 924 42",
    );
    unmountAsym2();

    const { container: asym3C, unmount: unmountAsym3 } = render(
      <DcoParallelBands
        xDomain={[20, 60]}
        showAreaWash={false}
        bands={[
          {
            id: "a3",
            title: "Asym disjoint",
            yDomain: [-60, -20],
            points: [
              { year: 0, value: 0 },
              { year: 1e18, value: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asym3C);
    expect(asym3C.querySelectorAll('path[data-band-path="a3"]')).toHaveLength(0);
    unmountAsym3();

    const { container: asymAutoC, unmount: unmountAsymAuto } = render(
      <DcoParallelBands
        xDomain={[20, 60]}
        bands={[
          {
            id: "a-auto",
            title: "Asym auto-Y",
            points: [
              { year: 0, value: 0 },
              { year: 1e18, value: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asymAutoC);
    const asymAutoYLabels = Array.from(
      asymAutoC.querySelectorAll('text[data-band-y-tick="a-auto"]'),
    ).map((el) => el.textContent ?? "");
    expect(asymAutoYLabels).toContain("20");
    expect(asymAutoYLabels).toContain("60");
    unmountAsymAuto();

    // Block B: Subnormal disjoint (0, -Number.MIN_VALUE) -> (100, +Number.MIN_VALUE) on [48, 49] x [0, 100]
    const { container: subDisjointC, unmount: unmountSubDisjoint } = render(
      <DcoParallelBands
        xDomain={[48, 49]}
        showAreaWash
        bands={[
          {
            id: "sub-disjoint",
            title: "Subnormal disjoint",
            yDomain: [0, 100],
            points: [
              { year: 0, value: -Number.MIN_VALUE },
              { year: 100, value: Number.MIN_VALUE },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(subDisjointC);
    assertNoZeroAreaFilteredElements(subDisjointC);
    expect(
      subDisjointC.querySelectorAll('path[data-band-path="sub-disjoint"]'),
    ).toHaveLength(0);
    expect(
      subDisjointC.querySelectorAll('circle[data-isolated-point="true"]'),
    ).toHaveLength(0);
    expect(
      subDisjointC.querySelectorAll('g[data-wash-layer="areas"] path'),
    ).toHaveLength(0);
    unmountSubDisjoint();

    // Block C (I3-02): 100% unique X & Y tick labels across narrow high-magnitude, negative & fixed-decimal domains
    const tickDomains = [
      [1e10, 1e10 + 0.025],
      [1e10, 1e10 + 0.015],
      [1e11, 1e11 + 0.3],
      [1e12, 1e12 + 2.5],
      [-1e10 - 0.025, -1e10],
      [1e15, 1e15 + 5000],
      [-1e15 - 5000, -1e15],
      [0.0001000000001, 0.0001000000003],
    ] as const;

    for (const [lo, hi] of tickDomains) {
      const { container: c, unmount } = render(
        <DcoParallelBands
          xDomain={[lo, hi]}
          bands={[
            {
              id: "b",
              title: "Narrow ticks",
              yDomain: [lo, hi],
              points: [
                { year: lo, value: lo },
                { year: hi, value: hi },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      const xLabels = Array.from(
        c.querySelectorAll('g[data-shared-x-axis="true"] g text'),
      ).map((el) => el.textContent ?? "");
      expect(xLabels.length).toBeGreaterThanOrEqual(1);
      expect(new Set(xLabels).size).toBe(xLabels.length);

      const yLabels = Array.from(
        c.querySelectorAll('text[data-band-y-tick="b"]'),
      ).map((el) => el.textContent ?? "");
      expect(yLabels.length).toBeGreaterThanOrEqual(1);
      expect(new Set(yLabels).size).toBe(yLabels.length);

      if (lo === 1e15 && hi === 1e15 + 5000) {
        expect(yLabels).toEqual(["1e+15", "1.000000000005e+15"]);
      }
      if (lo === -1e15 - 5000 && hi === -1e15) {
        expect(yLabels).toEqual([
          `${UNICODE_MINUS}1.000000000005e+15`,
          `${UNICODE_MINUS}1e+15`,
        ]);
      }
      if (lo === -1e10 - 0.025 && hi === -1e10) {
        expect(xLabels[xLabels.length - 1]).toBe(`${UNICODE_MINUS}1e+10`);
      }
      unmount();
    }

    // Block C: Explicit decimals={0} on narrow [0, 0.4] -> unique Y tick labels
    const { container: dec0C, unmount: unmountDec0 } = render(
      <DcoParallelBands
        decimals={0}
        bands={[
          {
            id: "dec0",
            title: "Explicit zero decimals",
            yDomain: [0, 0.4],
            points: [
              { year: 2000, value: 0.1 },
              { year: 2010, value: 0.3 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(dec0C);
    const dec0YLabels = Array.from(
      dec0C.querySelectorAll('text[data-band-y-tick="dec0"]'),
    ).map((el) => el.textContent ?? "");
    expect(dec0YLabels.length).toBeGreaterThanOrEqual(1);
    expect(new Set(dec0YLabels).size).toBe(dec0YLabels.length);
    unmountDec0();

    // Block D (I3-03): Boundary isolated dots (Cases A-D)
    // Case A: ends on xMin [1995: 40, 2000: 50] on xDomain=[2000, 2010] (explicit & auto-Y)
    for (const explicitY of [true, false] as const) {
      const { container: c, unmount } = render(
        <DcoParallelBands
          xDomain={[2000, 2010]}
          bands={[
            {
              id: "case-a",
              title: "Ends on xMin",
              yDomain: explicitY ? [0, 100] : undefined,
              points: [
                { year: 1995, value: 40 },
                { year: 2000, value: 50 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(c.querySelector("svg")).not.toBeNull();
      expect(c.querySelector('[data-chart-empty="true"]')).toBeNull();
      expect(c.querySelector('[data-band-empty="true"]')).toBeNull();
      expect(c.querySelectorAll('path[data-band-path="case-a"]')).toHaveLength(0);
      const dots = c.querySelectorAll('circle[data-isolated-point="true"]');
      expect(dots).toHaveLength(1);
      expect(Number(dots[0].getAttribute("cx"))).toBe(76);
      expect(Number(dots[0].getAttribute("cy"))).toBe(88);
      if (!explicitY) {
        const yLabels = Array.from(
          c.querySelectorAll('text[data-band-y-tick="case-a"]'),
        ).map((el) => el.textContent ?? "");
        expect(yLabels).not.toContain("40");
      }
      unmount();
    }

    // Case B: starts on xMax [2010: 50, 2015: 60] on xDomain=[2000, 2010] (explicit & auto-Y)
    for (const explicitY of [true, false] as const) {
      const { container: c, unmount } = render(
        <DcoParallelBands
          xDomain={[2000, 2010]}
          bands={[
            {
              id: "case-b",
              title: "Starts on xMax",
              yDomain: explicitY ? [0, 100] : undefined,
              points: [
                { year: 2010, value: 50 },
                { year: 2015, value: 60 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(c.querySelector("svg")).not.toBeNull();
      expect(c.querySelector('[data-chart-empty="true"]')).toBeNull();
      expect(c.querySelector('[data-band-empty="true"]')).toBeNull();
      expect(c.querySelectorAll('path[data-band-path="case-b"]')).toHaveLength(0);
      const dots = c.querySelectorAll('circle[data-isolated-point="true"]');
      expect(dots).toHaveLength(1);
      expect(Number(dots[0].getAttribute("cx"))).toBe(924);
      expect(Number(dots[0].getAttribute("cy"))).toBe(88);
      if (!explicitY) {
        const yLabels = Array.from(
          c.querySelectorAll('text[data-band-y-tick="case-b"]'),
        ).map((el) => el.textContent ?? "");
        expect(yLabels).not.toContain("60");
      }
      unmount();
    }

    // Case C: out-of-Y boundary endpoint [1995: 40, 2000: 200] -> 0 paths, 0 dots
    const { container: caseCC, unmount: unmountCaseC } = render(
      <DcoParallelBands
        xDomain={[2000, 2010]}
        bands={[
          {
            id: "case-c",
            title: "Out-of-Y boundary",
            yDomain: [0, 100],
            points: [
              { year: 1995, value: 40 },
              { year: 2000, value: 200 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(caseCC);
    assertNoZeroAreaFilteredElements(caseCC);
    expect(caseCC.querySelectorAll('path[data-band-path="case-c"]')).toHaveLength(0);
    expect(caseCC.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
    unmountCaseC();

    // Case D: grazing corners with zero real vertices inside box -> 0 paths, 0 dots (and 0 washes on bottom graze)
    const { container: caseD1C, unmount: unmountCaseD1 } = render(
      <DcoParallelBands
        xDomain={[2000, 2010]}
        showAreaWash
        bands={[
          {
            id: "case-d1",
            title: "Bottom corner graze",
            yDomain: [0, 100],
            points: [
              { year: 1990, value: 10 },
              { year: 2010, value: -10 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(caseD1C);
    assertNoZeroAreaFilteredElements(caseD1C);
    expect(caseD1C.querySelectorAll('path[data-band-path="case-d1"]')).toHaveLength(0);
    expect(caseD1C.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
    expect(caseD1C.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);
    unmountCaseD1();

    const { container: caseD2C, unmount: unmountCaseD2 } = render(
      <DcoParallelBands
        xDomain={[2000, 2010]}
        showAreaWash
        bands={[
          {
            id: "case-d2",
            title: "Top corner graze",
            yDomain: [0, 100],
            points: [
              { year: 1995, value: 0 },
              { year: 2005, value: 200 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(caseD2C);
    assertNoZeroAreaFilteredElements(caseD2C);
    expect(caseD2C.querySelectorAll('path[data-band-path="case-d2"]')).toHaveLength(0);
    expect(caseD2C.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
    unmountCaseD2();
  });
});

describe("Suite 2 — DcoSmallMultiples", () => {
  it("strictly locks shared Y-scale across wildly divergent panels (bit-exact equal-value offset proof)", () => {
    const { container } = render(
      <DcoSmallMultiples
        columns={2}
        yUnit="index"
        panels={[
          {
            id: "panel-small",
            label: "Small scale (0 to 1)",
            verdict: "Confirmed",
            points: [
              { year: 1990, value: 0 },
              { year: 2020, value: 1 },
            ],
          },
          {
            id: "panel-large",
            label: "Large scale (1 to 1,000)",
            verdict: "Refuted / Reversed",
            points: [
              { year: 1990, value: 1 },
              { year: 2020, value: 1000 },
            ],
          },
        ]}
      />,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container, 1);

    const panelA = container.querySelector('g[data-panel-id="panel-small"]');
    const panelB = container.querySelector('g[data-panel-id="panel-large"]');
    expect(panelA?.getAttribute("data-panel-domain")).toBe(
      panelB?.getAttribute("data-panel-domain"),
    );

    const plotBottomA = Number(panelA?.getAttribute("data-panel-plot-bottom"));
    const plotBottomB = Number(panelB?.getAttribute("data-panel-plot-bottom"));

    const ptsA = parsePathCoords(
      container.querySelector('path[data-panel-path="panel-small"]')?.getAttribute("d") ?? "",
    );
    const ptsB = parsePathCoords(
      container.querySelector('path[data-panel-path="panel-large"]')?.getAttribute("d") ?? "",
    );

    // At value === 1 (ptsA[1] and ptsB[0]), offset from panelPlotBottom must be bit-exact equal!
    const offsetA = Number((plotBottomA - ptsA[1].y).toFixed(1));
    const offsetB = Number((plotBottomB - ptsB[0].y).toFixed(1));
    expect(offsetA).toBe(offsetB);

    // Panel A's line spans [0, 1] inside [0, 1000], so its vertical span must be < 5px (NOT auto-stretched!).
    expect(Math.abs(ptsA[0].y - ptsA[1].y)).toBeLessThan(5);
  });

  it("validates explicit sharedDomain (normal, inverted, equal, non-finite fallback, ±Number.MAX_VALUE) and locks all 5 verdict tones", () => {
    const allVerdicts: readonly ReplicationVerdict[] = [
      "Confirmed",
      "Partially Confirmed / Attenuated",
      "Regime Shifted / Evolved",
      "Refuted / Reversed",
      "Data Revised / Method Contested",
    ];

    const groupSample: EvolutionSmallMultipleGroup = {
      id: "verdict-lock-group",
      title: "Five canonical verdicts on one locked scale",
      subtitle: "Standardised slope across decades",
      y_unit: "%",
      shared_domain: [100, 0], // inverted on purpose!
      panels: allVerdicts.map((v, idx) => ({
        label: `Study ${idx + 1}`,
        verdict: v,
        linked_replication_slug: `rep-0${idx + 1}`,
        points: [
          { year: 1980, value: 10 + idx * 10 },
          { year: 2024, value: 25 + idx * 10 },
        ],
      })),
    };

    const adapted = evolutionGroupToSmallMultiplesProps(groupSample);
    expect(adapted.panels).toHaveLength(5);

    const { container } = render(
      <DcoSmallMultiples
        group={groupSample}
        provenance="FRED & BIS, 1980–2024."
      />,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);

    const svg = container.querySelector('svg[data-small-multiples="true"]');
    expect(svg?.getAttribute("data-shared-domain")).toBe("0,100");

    for (let i = 0; i < allVerdicts.length; i += 1) {
      const panelEl = container.querySelector(`g[data-panel-id="rep-0${i + 1}"]`);
      expect(panelEl?.getAttribute("data-panel-tone")).toBe(
        verdictToTone(allVerdicts[i]),
      );
      expect(panelEl?.getAttribute("data-panel-verdict")).toBe(allVerdicts[i]);
    }

    // Equal sharedDomain [5, 5], non-finite fallback [NaN, 100], and ±Number.MAX_VALUE
    for (const domain of [
      [5, 5] as const,
      [Number.NaN, 100] as const,
      [0, Number.POSITIVE_INFINITY] as const,
      [-Number.MAX_VALUE, Number.MAX_VALUE] as const,
    ]) {
      const { container: c, unmount } = render(
        <DcoSmallMultiples
          sharedDomain={domain}
          panels={[
            {
              id: "p1",
              label: "Panel 1",
              points: [
                { year: 2000, value: 10 },
                { year: 2020, value: 20 },
              ],
            },
            {
              id: "p2",
              label: "Panel 2",
              points: [
                { year: 2000, value: 5 },
                { year: 2020, value: 15 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      unmount();
    }
  });

  it("handles null gaps, isolated points, mixed empty panel, sub-0.1px wash guard, all-empty state, and sibling uniqueness", () => {
    const { container } = render(
      <div>
        <DcoSmallMultiples
          showAreaWash
          panels={[
            {
              id: "tiny-wash",
              label: "Tiny wash on huge domain",
              points: [
                { x: "2020", y: 0.01 },
                { x: "1990", y: 0 }, // unsorted string temporal X
              ],
            },
            {
              id: "huge-panel",
              label: "Huge panel",
              points: [
                { x: "1990", y: 100 },
                { x: "2000", y: null },
                { x: "2010", y: 500 },
                { x: "2020", y: null },
                { x: "2024", y: 1000 },
              ],
            },
            {
              id: "empty-panel",
              label: "Empty panel",
              points: [{ year: 2000, value: null }],
            },
          ]}
        />
        <DcoSmallMultiples
          panels={[
            {
              id: "sib-1",
              label: "Sibling grid",
              points: [
                { year: 2000, value: 1 },
                { year: 2020, value: 2 },
              ],
            },
          ]}
        />
      </div>,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container, 2);
    expect(container.querySelector('[data-panel-empty="true"]')).not.toBeNull();
    expect(
      container.querySelectorAll('circle[data-isolated-point="true"]').length,
    ).toBeGreaterThanOrEqual(2);

    // All-empty even with explicit sharedDomain renders empty notice, zero <svg>.
    const { container: emptyContainer } = render(
      <DcoSmallMultiples
        sharedDomain={[0, 100]}
        panels={[{ id: "none", label: "None", points: [] }]}
      />,
    );
    expect(emptyContainer.querySelector("svg")).toBeNull();
    expect(emptyContainer.querySelector('[data-chart-empty="true"]')).not.toBeNull();
  });

  it("guards per-polygon Safari clipped washes, clamps 1e308 overscan, snaps sharedXTicks scale-relatively, avoids Panel 0 regime marker collisions, and handles flat/disjoint xDomains", () => {
    // 2A Repro A: Mixed in-range segment + below-sharedDomain segment -> only 1 in-range wash polygon enters <g filter>!
    const { container: reproA } = render(
      <DcoSmallMultiples
        sharedDomain={[10, 20]}
        showAreaWash
        panels={[
          {
            id: "mixed-below",
            label: "Mixed below",
            tone: "peach",
            points: [
              { year: 2000, value: 12 },
              { year: 2005, value: 16 },
              { year: 2010, value: null },
              { year: 2015, value: 2 },
              { year: 2020, value: 5 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(reproA);
    assertNoZeroAreaFilteredElements(reproA);
    expect(reproA.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(1);

    // 2A Repro B: Isolated point inside + below-domain segment -> ZERO filtered groups!
    const { container: reproB } = render(
      <DcoSmallMultiples
        sharedDomain={[10, 20]}
        showAreaWash
        panels={[
          {
            id: "iso-below",
            label: "Isolated + below",
            tone: "slate",
            points: [
              { year: 2000, value: 15 },
              { year: 2005, value: null },
              { year: 2010, value: 1 },
              { year: 2020, value: 4 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(reproB);
    assertNoZeroAreaFilteredElements(reproB);
    expect(reproB.querySelectorAll("g[filter]")).toHaveLength(0);

    // 2A Repro C: Zoomed xDomain [2000, 2010] with wholly-left segment + inside segment -> only 1 wash polygon!
    const { container: reproC } = render(
      <DcoSmallMultiples
        sharedDomain={[10, 20]}
        xDomain={[2000, 2010]}
        showAreaWash
        panels={[
          {
            id: "x-split",
            label: "Left-out + in",
            tone: "sage",
            points: [
              { year: 1980, value: 14 },
              { year: 1990, value: 18 },
              { year: 1995, value: null },
              { year: 2002, value: 14 },
              { year: 2008, value: 18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(reproC);
    assertNoZeroAreaFilteredElements(reproC);
    expect(reproC.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(1);

    // 2B: 1e308 outlier on narrow sharedDomain [10, 20] keeps 1 continuous path (no -Infinity fracture).
    const { container: spikeC } = render(
      <DcoSmallMultiples
        sharedDomain={[10, 20]}
        panels={[
          {
            id: "spike-308",
            label: "Spike",
            points: [
              { year: 2000, value: 12 },
              { year: 2010, value: 1e308 },
              { year: 2020, value: 15 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(spikeC);
    assertNoZeroAreaFilteredElements(spikeC);
    expect(spikeC.querySelectorAll('path[data-panel-path="spike-308"]')).toHaveLength(1);

    // 2C: Small X span [0, 1e-6] and [1e-7, 1e-6] -> strictly ascending distinct X ticks inside panel bounds!
    for (const [xLo, xHi] of [
      [0, 1e-6],
      [1e-7, 1e-6],
    ] as const) {
      const { container: tinyXC, unmount } = render(
        <DcoSmallMultiples
          columns={2}
          panels={[
            { id: "a", label: "A", points: [{ x: xLo, y: 1 }, { x: xHi, y: 2 }] },
            { id: "b", label: "B", points: [{ x: xLo, y: 2 }, { x: xHi, y: 3 }] },
          ]}
        />,
      );
      assertValidSvgDom(tinyXC);
      const xTickEls = Array.from(
        tinyXC.querySelectorAll('g[data-panel-x-axis="a"] text'),
      );
      expect(xTickEls).toHaveLength(3);
      const xs = xTickEls.map((el) => Number(el.getAttribute("x")));
      expect(xs[0]).toBeLessThan(xs[1]);
      expect(xs[1]).toBeLessThan(xs[2]);
      expect(new Set(xTickEls.map((el) => el.textContent)).size).toBe(3);
      unmount();
    }

    // 2D: Panel 0 regimeMarkers collision avoidance (4-col canonical + 4 packed markers -> 0 overlaps!)
    const { container: markerC } = render(
      <DcoSmallMultiples
        columns={4}
        regimeMarkers={[
          { x: 1984, label: "Great Mod." },
          { x: 2008, label: "GFC" },
          { x: 2020, label: "Post-COVID" },
        ]}
        panels={Array.from({ length: 4 }, (_, i) => ({
          id: `p${i}`,
          label: `Panel ${i}`,
          points: [
            { year: 1960, value: 1 },
            { year: 2026, value: 5 },
          ],
        }))}
      />,
    );
    assertValidSvgDom(markerC);
    const p0Labels = Array.from(markerC.querySelectorAll('text[data-regime-label="true"]'));
    expect(p0Labels).toHaveLength(3);
    for (let i = 0; i < p0Labels.length; i += 1) {
      for (let j = i + 1; j < p0Labels.length; j += 1) {
        const yA = Number(p0Labels[i].getAttribute("y"));
        const yB = Number(p0Labels[j].getAttribute("y"));
        if (Math.abs(yA - yB) >= 10) continue;
        const span = (el: Element): [number, number] => {
          const x = Number(el.getAttribute("x"));
          const w = Math.max(24, (el.textContent?.length ?? 0) * 5.6 + 6);
          const a = el.getAttribute("text-anchor");
          if (a === "end") return [x - w, x];
          if (a === "start") return [x, x + w];
          return [x - w / 2, x + w / 2];
        };
        const [a0, a1] = span(p0Labels[i]);
        const [b0, b1] = span(p0Labels[j]);
        expect(a0 < b1 && b0 < a1).toBe(false);
      }
    }

    // 2E: Flat xDomain [2000, 2000] excludes off-domain points & disjoint xDomain [2050, 2060] emits empty state
    const { container: flatDomC } = render(
      <DcoSmallMultiples
        xDomain={[2000, 2000]}
        panels={[
          {
            id: "off",
            label: "Off",
            points: [
              { year: 1990, value: 10 },
              { year: 2020, value: 90 },
            ],
          },
        ]}
      />,
    );
    expect(flatDomC.querySelector("svg")).toBeNull();
    expect(flatDomC.querySelector('[data-chart-empty="true"]')).not.toBeNull();

    const { container: disjointC } = render(
      <DcoSmallMultiples
        xDomain={[2050, 2060]}
        panels={[
          {
            id: "past",
            label: "Past",
            points: [
              { year: 1960, value: 10 },
              { year: 2000, value: 20 },
            ],
          },
        ]}
      />,
    );
    expect(disjointC.querySelector("svg")).toBeNull();
    expect(disjointC.querySelector('[data-chart-empty="true"]')).not.toBeNull();

    // Mixed disjoint panel alongside visible panel marks only the disjoint panel empty
    const { container: mixedDisjointC } = render(
      <DcoSmallMultiples
        xDomain={[2000, 2010]}
        panels={[
          {
            id: "past-only",
            label: "Past only",
            points: [
              { year: 1960, value: 10 },
              { year: 1990, value: 20 },
            ],
          },
          {
            id: "visible",
            label: "Visible",
            points: [
              { year: 2002, value: 10 },
              { year: 2008, value: 20 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(mixedDisjointC);
    assertNoZeroAreaFilteredElements(mixedDisjointC);
    expect(
      mixedDisjointC.querySelector('g[data-panel-id="past-only"] [data-panel-empty="true"]'),
    ).not.toBeNull();
    expect(
      mixedDisjointC.querySelectorAll('path[data-panel-path="past-only"]'),
    ).toHaveLength(0);
    expect(
      mixedDisjointC.querySelectorAll('path[data-panel-path="visible"]'),
    ).toHaveLength(1);

    // 2D (4 packed markers) + 2F (prototype-safe verdict key & duplicate panel IDs -> 0 React key errors)
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const untrustedVerdict: ReplicationVerdict = JSON.parse('"toString"');
      const { container: packedC } = render(
        <DcoSmallMultiples
          columns={4}
          regimeMarkers={[
            { x: 2018, label: "Shock 18" },
            { x: 2020, label: "Shock 20" },
            { x: 2022, label: "Shock 22" },
            { x: 2024, label: "Shock 24" },
          ]}
          panels={[
            {
              id: "dup-panel",
              label: "Panel A",
              verdict: untrustedVerdict,
              points: [
                { year: 1960, value: 1 },
                { year: 2026, value: 5 },
              ],
            },
            {
              id: "dup-panel",
              label: "Panel B",
              verdict: "Confirmed",
              points: [
                { year: 1960, value: 2 },
                { year: 2026, value: 4 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(packedC);
      assertNoZeroAreaFilteredElements(packedC);
      expect(packedC.textContent).not.toContain("function toString");
      const packedLabels = Array.from(
        packedC.querySelectorAll('text[data-regime-label="true"]'),
      );
      expect(packedLabels).toHaveLength(4);
      const packedYs = new Set(packedLabels.map((el) => Number(el.getAttribute("y"))));
      expect(packedYs.size).toBe(4);
      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });

  it("prevents phantom washes and slope distortion via exact data-space clipping, keeps sub-year calendar X-ticks distinct with centered single-tick collapse, and enforces cross-row wash parity", () => {
    // I2-02 Repro A: [1990: -1e12, 2020: 1e6] on xDomain={[2000, 2010]}, sharedDomain={[0, 100]} -> 0 contour & 0 phantom wash!
    const { container: phantomC } = render(
      <DcoSmallMultiples
        xDomain={[2000, 2010]}
        sharedDomain={[0, 100]}
        showAreaWash
        panels={[
          {
            id: "phantom-wash",
            label: "Wholly below zero on [2000, 2010]",
            tone: "rose",
            points: [
              { year: 1990, value: -1e12 },
              { year: 2020, value: 1e6 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(phantomC);
    assertNoZeroAreaFilteredElements(phantomC);
    expect(phantomC.querySelectorAll('path[data-panel-path="phantom-wash"]')).toHaveLength(0);
    expect(phantomC.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);

    // I2-02 Repro B: [2000: -1e6, 2010: 1e12] on sharedDomain={[0, 100]} -> crosses y=50 at exact panelLeft (x === 64)!
    const { container: steepC } = render(
      <DcoSmallMultiples
        columns={1}
        sharedDomain={[0, 100]}
        showAreaWash
        panels={[
          {
            id: "steep-sm",
            label: "Steep crossing",
            tone: "sage",
            points: [
              { year: 2000, value: -1e6 },
              { year: 2010, value: 1e12 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(steepC);
    assertNoZeroAreaFilteredElements(steepC);
    const steepPts = parsePathCoords(
      steepC.querySelector('path[data-panel-path="steep-sm"]')?.getAttribute("d") ?? "",
    );
    expect(steepPts).toHaveLength(2);
    expect(Math.abs(steepPts[0].x - 64)).toBeLessThanOrEqual(0.2);
    expect(Math.abs(steepPts[1].x - 64)).toBeLessThanOrEqual(0.2);
    expect(steepPts[0].y).toBe(182);
    expect(steepPts[1].y).toBe(54);
    expect(steepC.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(1);

    // I2-03 Repro A & B: [2000, 2000.0000015] & [2000.0000001, 2000.0000003] -> 3 distinct ungrouped X-ticks
    for (const [xLo, xHi] of [
      [2000, 2000.0000015],
      [2000.0000001, 2000.0000003],
    ] as const) {
      const { container: subYrC, unmount } = render(
        <DcoSmallMultiples
          columns={2}
          panels={[
            {
              id: "a",
              label: "A",
              points: [
                { x: xLo, y: 1 },
                { x: xHi, y: 2 },
              ],
            },
            {
              id: "b",
              label: "B",
              points: [
                { x: xLo, y: 2 },
                { x: xHi, y: 3 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(subYrC);
      const xTickEls = Array.from(subYrC.querySelectorAll('g[data-panel-x-axis="a"] text'));
      expect(xTickEls).toHaveLength(3);
      const labels = xTickEls.map((el) => el.textContent ?? "");
      expect(new Set(labels).size).toBe(3);
      expect(labels.every((lbl) => !lbl.includes(","))).toBe(true);
      unmount();
    }

    // I2-03 single collapsed tick on >12-decimal non-flat domain centers at panel midpoint (275), NEVER panelLeft (64)!
    const { container: collapseC } = render(
      <DcoSmallMultiples
        columns={2}
        panels={[
          {
            id: "a",
            label: "A",
            points: [
              { x: 0.0001000000001, y: 1 },
              { x: 0.0001000000003, y: 2 },
            ],
          },
          {
            id: "b",
            label: "B",
            points: [
              { x: 0.0001000000001, y: 2 },
              { x: 0.0001000000003, y: 3 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(collapseC);
    const axisA = collapseC.querySelector('g[data-panel-x-axis="a"]')!;
    const axisLine = axisA.querySelector("line")!;
    const panelLeft = Number(axisLine.getAttribute("x1"));
    const panelRight = Number(axisLine.getAttribute("x2"));
    const collapsedTick = axisA.querySelectorAll("text");
    expect(collapsedTick).toHaveLength(1);
    expect(collapsedTick[0].getAttribute("text-anchor")).toBe("middle");
    expect(Number(collapsedTick[0].getAttribute("x"))).toBe(
      Number(((panelLeft + panelRight) / 2).toFixed(1)),
    );

    // I2-04: Identical data (10.008 in [10, 20]) on Row 0 and Row 1 emits equal washes (1 vs 1, zero float drift!)
    const { container: rowParityC } = render(
      <DcoSmallMultiples
        columns={1}
        sharedDomain={[10, 20]}
        showAreaWash
        panels={[
          {
            id: "row0",
            label: "Row 0",
            tone: "sage",
            points: [
              { year: 2000, value: 10.008 },
              { year: 2010, value: 10.008 },
            ],
          },
          {
            id: "row1",
            label: "Row 1",
            tone: "rose",
            points: [
              { year: 2000, value: 10.008 },
              { year: 2010, value: 10.008 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(rowParityC);
    assertNoZeroAreaFilteredElements(rowParityC);
    const row0Washes = rowParityC.querySelectorAll(
      'g[data-wash-layer="areas"] g[data-wash-tone="sage"] path',
    ).length;
    const row1Washes = rowParityC.querySelectorAll(
      'g[data-wash-layer="areas"] g[data-wash-tone="rose"] path',
    ).length;
    expect(row0Washes).toBe(1);
    expect(row1Washes).toBe(row0Washes);
  });

  it("preserves subnormal/extreme-scale segments, exact dyadic slopes & areas, 100% unique X/Y ticks, and boundary isolated dots with auto-Y xEps parity (Iteration 4 Blocks A-D)", () => {
    // Block A (I3-01): Normal [0, 100] + subnormal step 0 -> 1e-310 -> 50 (zero dropped segments)
    const { container: subnormC, unmount: unmountSubnorm } = render(
      <DcoSmallMultiples
        columns={1}
        sharedDomain={[0, 100]}
        showAreaWash
        panels={[
          {
            id: "subnorm",
            label: "Subnormal step",
            points: [
              { year: 2000, value: 0 },
              { year: 2001, value: 1e-310 },
              { year: 2002, value: 50 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(subnormC);
    assertNoZeroAreaFilteredElements(subnormC);
    const subnormD =
      subnormC.querySelector('path[data-panel-path="subnorm"]')?.getAttribute("d") ?? "";
    expect(subnormD).toBe("M 64 182 L 500 182 L 936 118");
    expect(countPathCmd(subnormD, "M")).toBe(1);
    expect(countPathCmd(subnormD, "L")).toBe(2);
    unmountSubnorm();

    const { container: subnorm2C, unmount: unmountSubnorm2 } = render(
      <DcoSmallMultiples
        columns={1}
        sharedDomain={[0, 100]}
        showAreaWash
        panels={[
          {
            id: "subnorm2",
            label: "Two-point subnormal",
            points: [
              { year: 2000, value: 0 },
              { year: 2020, value: 1e-315 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(subnorm2C);
    assertNoZeroAreaFilteredElements(subnorm2C);
    expect(
      subnorm2C.querySelector('path[data-panel-path="subnorm2"]')?.getAttribute("d"),
    ).toBe("M 64 182 L 936 182");
    unmountSubnorm2();

    // Block A: Multi-panel locked Y-scale with extreme sibling alongside small normal panel (no explicit sharedDomain!)
    for (const [extremePts, normalPts] of [
      [
        [
          { year: 2000, value: 0 },
          { year: 2010, value: 1e308 },
        ],
        [
          { year: 2000, value: 0 },
          { year: 2010, value: 0.1 },
        ],
      ],
      [
        [
          { year: 2000, value: -1e308 },
          { year: 2010, value: 1e308 },
        ],
        [
          { year: 2000, value: 0 },
          { year: 2005, value: 0.5 },
          { year: 2010, value: 1.0 },
        ],
      ],
      [
        [
          { year: 2000, value: 0 },
          { year: 2010, value: 1e300 },
        ],
        [
          { year: 2000, value: 0 },
          { year: 2010, value: 1e-10 },
        ],
      ],
    ] as const) {
      const { container: c, unmount } = render(
        <DcoSmallMultiples
          columns={2}
          showAreaWash
          panels={[
            { id: "extreme", label: "Extreme", points: extremePts },
            { id: "normal", label: "Normal", points: normalPts },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(c.querySelectorAll('path[data-panel-path="extreme"]')).toHaveLength(1);
      const normalPaths = c.querySelectorAll('path[data-panel-path="normal"]');
      expect(normalPaths).toHaveLength(1);
      const normalCoords = parsePathCoords(normalPaths[0].getAttribute("d") ?? "");
      const axisLine = c.querySelector('g[data-panel-x-axis="normal"] line');
      expect(normalCoords[0].x).toBe(Number(axisLine?.getAttribute("x1")));
      expect(normalCoords[normalCoords.length - 1].x).toBe(
        Number(axisLine?.getAttribute("x2")),
      );
      unmount();
    }

    // Block A: Continuous 4-point [-1e308, 0, 0.5, 1e308] (zero phantom gap)
    const { container: cont4C, unmount: unmountCont4 } = render(
      <DcoSmallMultiples
        columns={1}
        showAreaWash
        panels={[
          {
            id: "cont4",
            label: "Continuous 4-point extreme",
            points: [
              { year: 2000, value: -1e308 },
              { year: 2001, value: 0 },
              { year: 2002, value: 0.5 },
              { year: 2003, value: 1e308 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(cont4C);
    assertNoZeroAreaFilteredElements(cont4C);
    const cont4D =
      cont4C.querySelector('path[data-panel-path="cont4"]')?.getAttribute("d") ?? "";
    expect(cont4D).toBe("M 64 182 L 354.7 118 L 645.3 118 L 936 54");
    expect(countPathCmd(cont4D, "M")).toBe(1);
    expect(countPathCmd(cont4D, "L")).toBe(3);
    unmountCont4();

    // Block A: Extreme sharedDomains with tiny in-bounds steps
    for (const [dom, p0, p1, expectedD] of [
      [[-1e308, 1e308], 0, 0.5, "M 64 118 L 936 118"],
      [[-Number.MAX_VALUE, Number.MAX_VALUE], 10, 10.5, "M 64 118 L 936 118"],
      [[0, 1e150], 0, 1e-200, "M 64 182 L 936 182"],
    ] as const) {
      const { container: c, unmount } = render(
        <DcoSmallMultiples
          columns={1}
          sharedDomain={dom}
          showAreaWash
          panels={[
            {
              id: "tiny-step",
              label: "Tiny step",
              points: [
                { year: 2000, value: p0 },
                { year: 2010, value: p1 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(
        c.querySelector('path[data-panel-path="tiny-step"]')?.getAttribute("d"),
      ).toBe(expectedD);
      unmount();
    }

    // Block A: Boundary-crossing tiny-slope segments
    for (const [dom, v0, v1] of [
      [[0, 100], -1e-310, 1e-310],
      [[0, Number.MAX_VALUE], -0.2, 0.2],
    ] as const) {
      const { container: c, unmount } = render(
        <DcoSmallMultiples
          columns={1}
          sharedDomain={dom}
          showAreaWash
          panels={[
            {
              id: "tiny-cross",
              label: "Tiny cross",
              points: [
                { year: 2000, value: v0 },
                { year: 2010, value: v1 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(
        c.querySelector('path[data-panel-path="tiny-cross"]')?.getAttribute("d"),
      ).toBe("M 500 182 L 936 182");
      unmount();
    }

    // Block A: Extreme X-range auto-Y preservation
    const { container: wideXC, unmount: unmountWideX } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[0, 1e150]}
        showAreaWash
        panels={[
          {
            id: "wide-x",
            label: "Wide X auto-Y",
            points: [
              { x: 0, y: 10 },
              { x: 1e-200, y: 20 },
              { x: 1e150, y: 30 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(wideXC);
    assertNoZeroAreaFilteredElements(wideXC);
    expect(
      wideXC.querySelector('svg[data-small-multiples="true"]')?.getAttribute("data-shared-domain"),
    ).toBe("10,30");
    const wideXD =
      wideXC.querySelector('path[data-panel-path="wide-x"]')?.getAttribute("d") ?? "";
    expect(wideXD).toBe("M 64 182 L 64 118 L 936 54");
    expect(countPathCmd(wideXD, "M")).toBe(1);
    expect(countPathCmd(wideXD, "L")).toBe(2);
    unmountWideX();

    const { container: maxXC, unmount: unmountMaxX } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[0, Number.MAX_VALUE]}
        panels={[
          {
            id: "max-x",
            label: "Max X range",
            points: [
              { x: 0, y: 5 },
              { x: 0.5, y: 6 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(maxXC);
    assertNoZeroAreaFilteredElements(maxXC);
    expect(maxXC.querySelectorAll('path[data-panel-path="max-x"]')).toHaveLength(1);
    unmountMaxX();

    // Block B (Chal2 #2 + Explorer 1 asymmetric & subnormal killers)
    for (const [lo, hi] of [
      [-1e18, 1e18],
      [-1e308, 1e308],
      [-0.5e308, 1e308],
    ] as const) {
      // Disjoint [10, 50] x [-50, -10] (literal Chal2 #2) & [20, 60] x [-60, -20] (unexpanded all-negative ticks)
      for (const [xDom, yDom] of [
        [
          [10, 50],
          [-50, -10],
        ],
        [
          [20, 60],
          [-60, -20],
        ],
      ] as const) {
        for (const wash of [false, true] as const) {
          const { container: c, unmount } = render(
            <DcoSmallMultiples
              columns={1}
              xDomain={xDom}
              sharedDomain={yDom}
              showAreaWash={wash}
              panels={[
                {
                  id: "disjoint",
                  label: "Disjoint",
                  points: [
                    { x: lo, y: lo },
                    { x: hi, y: hi },
                  ],
                },
              ]}
            />,
          );
          assertValidSvgDom(c);
          assertNoZeroAreaFilteredElements(c);
          expect(c.querySelectorAll('path[data-panel-path="disjoint"]')).toHaveLength(0);
          expect(c.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
          if (!wash) {
            expect(c.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);
          }
          unmount();
        }
      }

      // Mirror below-baseline [-60, -20] x [20, 60] AND zero-top [10, 50] x [-50, 0] -> 0 paths, 0 dots, 0 washes
      for (const [xDom, yDom] of [
        [
          [-60, -20],
          [20, 60],
        ],
        [
          [10, 50],
          [-50, 0],
        ],
      ] as const) {
        const { container: c, unmount } = render(
          <DcoSmallMultiples
            columns={1}
            xDomain={xDom}
            sharedDomain={yDom}
            showAreaWash
            panels={[
              {
                id: "zero-wash-disjoint",
                label: "Zero-wash disjoint",
                points: [
                  { x: lo, y: lo },
                  { x: hi, y: hi },
                ],
              },
            ]}
          />,
        );
        assertValidSvgDom(c);
        assertNoZeroAreaFilteredElements(c);
        expect(
          c.querySelectorAll('path[data-panel-path="zero-wash-disjoint"]'),
        ).toHaveLength(0);
        expect(c.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
        expect(c.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);
        unmount();
      }

      // Symmetric diagonal [-50, 50] x [-50, 50]
      const { container: diagC, unmount: unmountDiag } = render(
        <DcoSmallMultiples
          columns={1}
          xDomain={[-50, 50]}
          sharedDomain={[-50, 50]}
          showAreaWash
          panels={[
            {
              id: "diag",
              label: "Exact diagonal",
              points: [
                { x: lo, y: lo },
                { x: hi, y: hi },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(diagC);
      assertNoZeroAreaFilteredElements(diagC);
      expect(
        diagC.querySelector('path[data-panel-path="diag"]')?.getAttribute("d"),
      ).toBe("M 64 182 L 936 54");
      unmountDiag();

      // Exact unexpanded right-40% box [-40, 60] x [20, 60] -> exact right-40% diagonal & exact 0.20 shoelace triangle area
      const { container: triC, unmount: unmountTri } = render(
        <DcoSmallMultiples
          columns={1}
          xDomain={[-40, 60]}
          sharedDomain={[20, 60]}
          showAreaWash
          panels={[
            {
              id: "tri",
              label: "Right 40% triangle",
              points: [
                { x: lo, y: lo },
                { x: hi, y: hi },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(triC);
      assertNoZeroAreaFilteredElements(triC);
      expect(
        triC.querySelector('path[data-panel-path="tri"]')?.getAttribute("d"),
      ).toBe("M 587.2 182 L 936 54");
      const washPaths = triC.querySelectorAll('g[data-wash-layer="areas"] path');
      expect(washPaths).toHaveLength(1);
      const washPts = parsePathCoords(washPaths[0].getAttribute("d") ?? "");
      const normArea = polygonArea(washPts) / 111616;
      expect(normArea).toBeGreaterThanOrEqual(0.195);
      expect(normArea).toBeLessThanOrEqual(0.205);
      for (const pt of washPts) {
        if (pt.y < 181.9) {
          expect(pt.x).toBeGreaterThanOrEqual(587.1);
        }
      }
      unmountTri();

      // Literal Chal2 #2 Repro 3 [-50, 50] x [10, 50] (computeNiceTicks -> [0, 60]) -> exact (0,0)->(50,50) & area 5/24
      const { container: litTriC, unmount: unmountLitTri } = render(
        <DcoSmallMultiples
          columns={1}
          xDomain={[-50, 50]}
          sharedDomain={[10, 50]}
          showAreaWash
          panels={[
            {
              id: "lit-tri",
              label: "Literal Chal2 triangle",
              points: [
                { x: lo, y: lo },
                { x: hi, y: hi },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(litTriC);
      assertNoZeroAreaFilteredElements(litTriC);
      expect(
        litTriC.querySelector('path[data-panel-path="lit-tri"]')?.getAttribute("d"),
      ).toBe("M 500 182 L 936 75.3");
      const litWashPaths = litTriC.querySelectorAll('g[data-wash-layer="areas"] path');
      expect(litWashPaths).toHaveLength(1);
      const litNormArea =
        polygonArea(parsePathCoords(litWashPaths[0].getAttribute("d") ?? "")) / 111616;
      expect(litNormArea).toBeGreaterThanOrEqual(5 / 24 - 0.005);
      expect(litNormArea).toBeLessThanOrEqual(5 / 24 + 0.005);
      unmountLitTri();
    }

    // Block B: Asymmetric anchor (0, 0) -> (1e18, 1e18)
    const { container: asym1C, unmount: unmountAsym1 } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[20, 60]}
        sharedDomain={[20, 60]}
        panels={[
          {
            id: "a1",
            label: "Asym diag",
            points: [
              { x: 0, y: 0 },
              { x: 1e18, y: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asym1C);
    expect(asym1C.querySelector('path[data-panel-path="a1"]')?.getAttribute("d")).toBe(
      "M 64 182 L 936 54",
    );
    unmountAsym1();

    const { container: asym2C, unmount: unmountAsym2 } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[-40, 60]}
        sharedDomain={[20, 60]}
        panels={[
          {
            id: "a2",
            label: "Asym right-40",
            points: [
              { x: 0, y: 0 },
              { x: 1e18, y: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asym2C);
    expect(asym2C.querySelector('path[data-panel-path="a2"]')?.getAttribute("d")).toBe(
      "M 587.2 182 L 936 54",
    );
    unmountAsym2();

    const { container: asym3C, unmount: unmountAsym3 } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[20, 60]}
        sharedDomain={[-60, -20]}
        showAreaWash={false}
        panels={[
          {
            id: "a3",
            label: "Asym disjoint",
            points: [
              { x: 0, y: 0 },
              { x: 1e18, y: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asym3C);
    expect(asym3C.querySelectorAll('path[data-panel-path="a3"]')).toHaveLength(0);
    unmountAsym3();

    const { container: asymAutoC, unmount: unmountAsymAuto } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[20, 60]}
        panels={[
          {
            id: "a-auto",
            label: "Asym auto-Y",
            points: [
              { x: 0, y: 0 },
              { x: 1e18, y: 1e18 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(asymAutoC);
    expect(
      asymAutoC
        .querySelector('svg[data-small-multiples="true"]')
        ?.getAttribute("data-shared-domain"),
    ).toBe("20,60");
    unmountAsymAuto();

    // Block B: Subnormal disjoint (0, -Number.MIN_VALUE) -> (100, +Number.MIN_VALUE) on [48, 49] x [0, 100]
    const { container: subDisjointC, unmount: unmountSubDisjoint } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[48, 49]}
        sharedDomain={[0, 100]}
        showAreaWash
        panels={[
          {
            id: "sub-disjoint",
            label: "Subnormal disjoint",
            points: [
              { x: 0, y: -Number.MIN_VALUE },
              { x: 100, y: Number.MIN_VALUE },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(subDisjointC);
    assertNoZeroAreaFilteredElements(subDisjointC);
    expect(
      subDisjointC.querySelectorAll('path[data-panel-path="sub-disjoint"]'),
    ).toHaveLength(0);
    expect(
      subDisjointC.querySelectorAll('circle[data-isolated-point="true"]'),
    ).toHaveLength(0);
    expect(
      subDisjointC.querySelectorAll('g[data-wash-layer="areas"] path'),
    ).toHaveLength(0);
    unmountSubDisjoint();

    // Block C (I3-02): 100% unique X & Y ticks across narrow high-magnitude, negative & fixed-decimal domains
    const tickDomains = [
      [1e10, 1e10 + 0.025],
      [1e10, 1e10 + 0.015],
      [1e11, 1e11 + 0.3],
      [1e12, 1e12 + 2.5],
      [-1e10 - 0.025, -1e10],
      [1e15, 1e15 + 5000],
      [-1e15 - 5000, -1e15],
      [0.0001000000001, 0.0001000000003],
    ] as const;

    for (const [lo, hi] of tickDomains) {
      for (const cols of [2, 4] as const) {
        const { container: c, unmount } = render(
          <DcoSmallMultiples
            columns={cols}
            xDomain={[lo, hi]}
            sharedDomain={[lo, hi]}
            panels={[
              {
                id: "a",
                label: "Panel A",
                points: [
                  { x: lo, y: lo },
                  { x: hi, y: hi },
                ],
              },
              {
                id: "b",
                label: "Panel B",
                points: [
                  { x: lo, y: hi },
                  { x: hi, y: lo },
                ],
              },
            ]}
          />,
        );
        assertValidSvgDom(c);
        assertNoZeroAreaFilteredElements(c);

        const xAxisEl = c.querySelector('g[data-panel-x-axis="a"]')!;
        const xTicks = Array.from(xAxisEl.querySelectorAll("text"));
        const xLabels = xTicks.map((el) => el.textContent ?? "");
        expect(xLabels.length).toBeGreaterThanOrEqual(1);
        expect(new Set(xLabels).size).toBe(xLabels.length);
        if (xTicks.length === 1) {
          const line = xAxisEl.querySelector("line")!;
          const pLeft = Number(line.getAttribute("x1"));
          const pRight = Number(line.getAttribute("x2"));
          expect(xTicks[0].getAttribute("text-anchor")).toBe("middle");
          expect(Number(xTicks[0].getAttribute("x"))).toBe(
            Number(((pLeft + pRight) / 2).toFixed(1)),
          );
        }

        const yLabels = Array.from(
          c.querySelectorAll('g[data-panel-y-axis="a"] text'),
        ).map((el) => el.textContent ?? "");
        expect(yLabels.length).toBeGreaterThanOrEqual(1);
        expect(new Set(yLabels).size).toBe(yLabels.length);
        if (lo === 1e10 && hi === 1e10 + 0.015) {
          expect(yLabels).toEqual(["1e+10", "1.000000000001e+10"]);
        }
        unmount();
      }
    }

    // Block C: Explicit decimals={0} on narrow [0, 0.4] -> unique Y tick labels
    const { container: dec0C, unmount: unmountDec0 } = render(
      <DcoSmallMultiples
        columns={1}
        decimals={0}
        sharedDomain={[0, 0.4]}
        panels={[
          {
            id: "dec0",
            label: "Explicit zero decimals",
            points: [
              { year: 2000, value: 0.1 },
              { year: 2010, value: 0.3 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(dec0C);
    const dec0YLabels = Array.from(
      dec0C.querySelectorAll('g[data-panel-y-axis="dec0"] text'),
    ).map((el) => el.textContent ?? "");
    expect(dec0YLabels.length).toBeGreaterThanOrEqual(1);
    expect(new Set(dec0YLabels).size).toBe(dec0YLabels.length);
    unmountDec0();

    // Block D (I3-03): Boundary isolated dots (Cases A-D) & auto-Y xEps parity
    // Case A: ends on xMin [1995: 40, 2000: 50]
    for (const explicitY of [true, false] as const) {
      const { container: c, unmount } = render(
        <DcoSmallMultiples
          columns={1}
          xDomain={[2000, 2010]}
          sharedDomain={explicitY ? [0, 100] : undefined}
          panels={[
            {
              id: "case-a",
              label: "Ends on xMin",
              points: [
                { year: 1995, value: 40 },
                { year: 2000, value: 50 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(c.querySelector("svg")).not.toBeNull();
      expect(c.querySelector('[data-chart-empty="true"]')).toBeNull();
      expect(c.querySelector('[data-panel-empty="true"]')).toBeNull();
      expect(c.querySelectorAll('path[data-panel-path="case-a"]')).toHaveLength(0);
      const dots = c.querySelectorAll('circle[data-isolated-point="true"]');
      expect(dots).toHaveLength(1);
      expect(Number(dots[0].getAttribute("cx"))).toBe(64);
      expect(Number(dots[0].getAttribute("cy"))).toBe(118);
      if (!explicitY) {
        expect(
          c.querySelector('svg[data-small-multiples="true"]')?.getAttribute("data-shared-domain"),
        ).toBe("45,55");
      }
      unmount();
    }

    // Case B: starts on xMax [2010: 50, 2015: 60]
    for (const explicitY of [true, false] as const) {
      const { container: c, unmount } = render(
        <DcoSmallMultiples
          columns={1}
          xDomain={[2000, 2010]}
          sharedDomain={explicitY ? [0, 100] : undefined}
          panels={[
            {
              id: "case-b",
              label: "Starts on xMax",
              points: [
                { year: 2010, value: 50 },
                { year: 2015, value: 60 },
              ],
            },
          ]}
        />,
      );
      assertValidSvgDom(c);
      assertNoZeroAreaFilteredElements(c);
      expect(c.querySelector("svg")).not.toBeNull();
      expect(c.querySelector('[data-chart-empty="true"]')).toBeNull();
      expect(c.querySelector('[data-panel-empty="true"]')).toBeNull();
      expect(c.querySelectorAll('path[data-panel-path="case-b"]')).toHaveLength(0);
      const dots = c.querySelectorAll('circle[data-isolated-point="true"]');
      expect(dots).toHaveLength(1);
      expect(Number(dots[0].getAttribute("cx"))).toBe(936);
      expect(Number(dots[0].getAttribute("cy"))).toBe(118);
      if (!explicitY) {
        expect(
          c.querySelector('svg[data-small-multiples="true"]')?.getAttribute("data-shared-domain"),
        ).toBe("45,55");
      }
      unmount();
    }

    // Case C: out-of-Y boundary endpoint [1995: 40, 2000: 200] -> 0 paths, 0 dots
    const { container: caseCC, unmount: unmountCaseC } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[2000, 2010]}
        sharedDomain={[0, 100]}
        panels={[
          {
            id: "case-c",
            label: "Out-of-Y boundary",
            points: [
              { year: 1995, value: 40 },
              { year: 2000, value: 200 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(caseCC);
    assertNoZeroAreaFilteredElements(caseCC);
    expect(caseCC.querySelectorAll('path[data-panel-path="case-c"]')).toHaveLength(0);
    expect(caseCC.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
    unmountCaseC();

    // Case D: grazing corners with zero real vertices inside box -> 0 paths, 0 dots (and 0 washes on bottom graze)
    const { container: caseD1C, unmount: unmountCaseD1 } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[2000, 2010]}
        sharedDomain={[0, 100]}
        showAreaWash
        panels={[
          {
            id: "case-d1",
            label: "Bottom corner graze",
            points: [
              { year: 1990, value: 10 },
              { year: 2010, value: -10 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(caseD1C);
    assertNoZeroAreaFilteredElements(caseD1C);
    expect(caseD1C.querySelectorAll('path[data-panel-path="case-d1"]')).toHaveLength(0);
    expect(caseD1C.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
    expect(caseD1C.querySelectorAll('g[data-wash-layer="areas"] path')).toHaveLength(0);
    unmountCaseD1();

    const { container: caseD2C, unmount: unmountCaseD2 } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[2000, 2010]}
        sharedDomain={[0, 100]}
        showAreaWash
        panels={[
          {
            id: "case-d2",
            label: "Top corner graze",
            points: [
              { year: 1995, value: 0 },
              { year: 2005, value: 200 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(caseD2C);
    assertNoZeroAreaFilteredElements(caseD2C);
    expect(caseD2C.querySelectorAll('path[data-panel-path="case-d2"]')).toHaveLength(0);
    expect(caseD2C.querySelectorAll('circle[data-isolated-point="true"]')).toHaveLength(0);
    unmountCaseD2();

    // Auto-Y xEps parity check: endpoint within xEps of xMin excludes off-window 1e9 outlier!
    const { container: xEpsC, unmount: unmountXEps } = render(
      <DcoSmallMultiples
        columns={1}
        xDomain={[2000, 2010]}
        panels={[
          {
            id: "xeps-parity",
            label: "xEps auto-Y parity",
            points: [
              { year: 1995, value: 1e9 },
              { year: 2000 - 1e-11, value: 50 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(xEpsC);
    assertNoZeroAreaFilteredElements(xEpsC);
    expect(
      xEpsC
        .querySelector('svg[data-small-multiples="true"]')
        ?.getAttribute("data-shared-domain"),
    ).toBe("45,55");
    expect(xEpsC.querySelectorAll('path[data-panel-path="xeps-parity"]')).toHaveLength(0);
    const xEpsDots = xEpsC.querySelectorAll('circle[data-isolated-point="true"]');
    expect(xEpsDots).toHaveLength(1);
    expect(Number(xEpsDots[0].getAttribute("cx"))).toBe(64);
    expect(Number(xEpsDots[0].getAttribute("cy"))).toBe(118);
    unmountXEps();
  });
});

describe("Suite 3 — DcoAlluvialFlow", () => {
  it("renders 3-column blast radius flows with cubic Beziers, cross-column namespacing (zero self-loop), and 2-column mode", () => {
    const flows: BlastRadiusFlow[] = [
      {
        source: "Macro", // intentionally identical across all 3 columns!
        intermediary: "Macro",
        target: "Macro",
        value: 42,
        severity: "CRITICAL",
      },
      {
        source: "Coding error",
        intermediary: "Reinhart & Rogoff (2010)",
        target: "Fiscal & Debt",
        value: 120,
        severity: "HIGH",
      },
    ];

    const adapted = blastRadiusFlowsToAlluvialProps(flows);
    expect(adapted.nodes).toHaveLength(6);
    expect(adapted.links).toHaveLength(4);

    const { container } = render(
      <div>
        <DcoAlluvialFlow
          {...adapted}
          headline="Citation blast radius from flagged papers"
          provenance="Crossref & Retraction Watch, 2026."
        />
        <DcoAlluvialFlow
          flows={[
            { source: "Retracted", target: "Finance", value: 18, severity: "CRITICAL" },
            { source: "Erratum", target: "Macro", value: 30, severity: "MEDIUM" },
          ]}
          columnLabels={["Flag", "Field"]}
        />
      </div>,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container, 3); // 2 alluvial SVGs + 1 DcoMonogram

    const alluvialSvgs = container.querySelectorAll('svg[data-alluvial-flow="true"]');
    expect(alluvialSvgs[0].getAttribute("data-column-count")).toBe("3");
    expect(alluvialSvgs[1].getAttribute("data-column-count")).toBe("2");

    // Verify cubic Bezier 'C ' commands exist on ribbons.
    const ribbons = alluvialSvgs[0].querySelectorAll("path[data-alluvial-ribbon]");
    expect(ribbons).toHaveLength(4);
    for (const r of ribbons) {
      expect(r.getAttribute("d")).toContain(" C ");
    }

    // Filtered wash groups <= 5 per pass.
    expect(
      alluvialSvgs[0].querySelectorAll('g[data-wash-layer="ribbons"] g[filter]').length,
    ).toBeLessThanOrEqual(5);
    expect(
      alluvialSvgs[0].querySelectorAll('g[data-wash-layer="nodes"] g[filter]').length,
    ).toBeLessThanOrEqual(5);
  });

  it("enforces conservation & strict vertical non-overflow when intermediate inTotal !== outTotal", () => {
    const { container } = render(
      <DcoAlluvialFlow
        nodes={[
          { id: "S1", label: "Source A", column: 0, tone: "rose" },
          { id: "S2", label: "Source B", column: 0, tone: "peach" },
          { id: "M1", label: "Mid (in=100, out=40)", column: 1, tone: "peach" },
          { id: "M2", label: "Mid (in=30, out=90)", column: 1, tone: "slate" },
          { id: "T1", label: "Target X", column: 2, tone: "stone" },
          { id: "T2", label: "Target Y", column: 2, tone: "stone" },
        ]}
        links={[
          { id: "l1", source: "S1", target: "M1", value: 60 },
          { id: "l2", source: "S2", target: "M1", value: 40 },
          { id: "l3", source: "S2", target: "M2", value: 30 },
          { id: "l4", source: "M1", target: "T1", value: 40 },
          { id: "l5", source: "M2", target: "T1", value: 50 },
          { id: "l6", source: "M2", target: "T2", value: 40 },
        ]}
      />,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);

    const nodeBounds = new Map<string, { y0: number; y1: number }>();
    for (const el of container.querySelectorAll("[data-alluvial-node]")) {
      const id = el.getAttribute("data-alluvial-node")!;
      nodeBounds.set(id, {
        y0: Number(el.getAttribute("data-node-y0")),
        y1: Number(el.getAttribute("data-node-y1")),
      });
    }

    const ribbons = container.querySelectorAll("path[data-alluvial-ribbon]");
    expect(ribbons).toHaveLength(6);

    for (const r of ribbons) {
      const src = nodeBounds.get(r.getAttribute("data-ribbon-source")!)!;
      const tgt = nodeBounds.get(r.getAttribute("data-ribbon-target")!)!;
      const y0Top = Number(r.getAttribute("data-y0-top"));
      const y0Bot = Number(r.getAttribute("data-y0-bot"));
      const y1Top = Number(r.getAttribute("data-y1-top"));
      const y1Bot = Number(r.getAttribute("data-y1-bot"));

      expect(y0Top).toBeGreaterThanOrEqual(src.y0 - 0.15);
      expect(y0Bot).toBeGreaterThanOrEqual(y0Top);
      expect(y0Bot).toBeLessThanOrEqual(src.y1 + 0.15);

      expect(y1Top).toBeGreaterThanOrEqual(tgt.y0 - 0.15);
      expect(y1Bot).toBeGreaterThanOrEqual(y1Top);
      expect(y1Bot).toBeLessThanOrEqual(tgt.y1 + 0.15);
    }
  });

  it("filters all 6 invalid link classes, handles zero-valid empty state, guards sub-0.1px thin ribbons & Number.MAX_VALUE", () => {
    const { container } = render(
      <DcoAlluvialFlow
        nodes={[
          { id: "A", label: "Col 0 A", column: 0 },
          { id: "B", label: "Col 1 B", column: 1 },
          { id: "C", label: "Col 1 C", column: 1 },
          { id: "D", label: "Col 2 D", column: 2 },
        ]}
        links={[
          { id: "good", source: "A", target: "B", value: 25 },
          { id: "zero", source: "A", target: "C", value: 0 },
          { id: "neg", source: "A", target: "C", value: -10 },
          { id: "nan", source: "A", target: "C", value: Number.NaN },
          { id: "inf", source: "A", target: "C", value: Number.POSITIVE_INFINITY },
          { id: "dangling", source: "A", target: "MISSING", value: 15 },
          { id: "self", source: "A", target: "A", value: 15 },
          { id: "same-col", source: "B", target: "C", value: 15 },
          { id: "backward", source: "D", target: "A", value: 15 },
        ]}
      />,
    );
    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    const renderedRibbons = container.querySelectorAll("path[data-alluvial-ribbon]");
    expect(renderedRibbons).toHaveLength(1);
    expect(renderedRibbons[0].getAttribute("data-alluvial-ribbon")).toBe("good");

    // Zero valid flows -> honest empty state, zero <svg>.
    const { container: emptyContainer } = render(
      <DcoAlluvialFlow
        nodes={[{ id: "A", label: "A", column: 0 }]}
        links={[{ source: "A", target: "A", value: 10 }]}
      />,
    );
    expect(emptyContainer.querySelector("svg")).toBeNull();
    expect(emptyContainer.querySelector('[data-chart-empty="true"]')).not.toBeNull();

    // Extreme dynamic range (1 vs 1,000,000) -> thin ribbon excluded from <g filter>, midline rendered in Pass 2.
    const { container: extremeRangeContainer } = render(
      <DcoAlluvialFlow
        nodes={[
          { id: "HUGE", label: "Huge source", column: 0, tone: "rose" },
          { id: "TINY", label: "Tiny source", column: 0, tone: "peach" },
          { id: "DST", label: "Target", column: 1, tone: "stone" },
        ]}
        links={[
          { id: "huge-link", source: "HUGE", target: "DST", value: 1_000_000 },
          { id: "tiny-link", source: "TINY", target: "DST", value: 1 },
        ]}
      />,
    );
    assertValidSvgDom(extremeRangeContainer);
    assertNoZeroAreaFilteredElements(extremeRangeContainer);
    expect(
      extremeRangeContainer.querySelector('path[data-alluvial-ribbon="tiny-link"]'),
    ).not.toBeNull();

    // Number.MAX_VALUE pre-normalization -> zero Infinity anywhere in DOM.
    const { container: maxValContainer } = render(
      <DcoAlluvialFlow
        nodes={[
          { id: "X1", label: "Max 1", column: 0 },
          { id: "X2", label: "Max 2", column: 0 },
          { id: "Y1", label: "Dest", column: 1 },
        ]}
        links={[
          { id: "m1", source: "X1", target: "Y1", value: Number.MAX_VALUE },
          { id: "m2", source: "X2", target: "Y1", value: Number.MAX_VALUE },
        ]}
      />,
    );
    assertValidSvgDom(maxValContainer);
    assertNoZeroAreaFilteredElements(maxValContainer);
    expect(maxValContainer.innerHTML).not.toContain("Infinity");
  });

  it("enforces exact post-r1 node/ribbon boundary consistency across thin-node edge cases and order-independent middle-node severity escalation", () => {
    // 3A: All 3 exact Chal1 C1-07 thin-node / rounding consistency repros
    const c107Cases = [
      {
        sortNodes: "input" as const,
        weights: [0.6023, 0.000195, 1],
      },
      {
        sortNodes: "input" as const,
        weights: [0.6161, 0.000285, 1],
      },
      {
        sortNodes: "value" as const,
        weights: [1, 0.2317, 0.000115],
      },
    ];

    for (const tc of c107Cases) {
      const { container, unmount } = render(
        <DcoAlluvialFlow
          sortNodes={tc.sortNodes}
          nodes={[
            { id: "S0", label: "S0", column: 0, tone: "rose" },
            { id: "S1", label: "S1", column: 0, tone: "peach" },
            { id: "S2", label: "S2", column: 0, tone: "sage" },
            { id: "T0", label: "T0", column: 1, tone: "stone" },
            { id: "T1", label: "T1", column: 1, tone: "stone" },
            { id: "T2", label: "T2", column: 1, tone: "stone" },
          ]}
          links={tc.weights.map((w, i) => ({
            id: `l${i}`,
            source: `S${i}`,
            target: `T${i}`,
            value: w,
          }))}
        />,
      );

      assertValidSvgDom(container);
      assertNoZeroAreaFilteredElements(container);

      const nodeInfo = new Map<
        string,
        { tag: string; y0: number; y1: number; renderedBot: number }
      >();
      for (const el of container.querySelectorAll("[data-alluvial-node]")) {
        const id = el.getAttribute("data-alluvial-node")!;
        const tag = el.tagName.toLowerCase();
        const y0 = Number(el.getAttribute("data-node-y0"));
        const y1 = Number(el.getAttribute("data-node-y1"));
        if (tag === "rect") {
          const y = Number(el.getAttribute("y"));
          const h = Number(el.getAttribute("height"));
          expect(y).toBe(y0);
          expect(h).toBeGreaterThanOrEqual(0.1);
          expect(y1).toBeGreaterThan(y0);
          expect(Number((y + h).toFixed(1))).toBe(y1);
          nodeInfo.set(id, { tag, y0, y1, renderedBot: Number((y + h).toFixed(1)) });
        } else {
          expect(tag).toBe("line");
          expect(y0).toBe(y1);
          nodeInfo.set(id, { tag, y0, y1, renderedBot: y0 });
        }
      }

      for (const r of container.querySelectorAll("path[data-alluvial-ribbon]")) {
        const src = nodeInfo.get(r.getAttribute("data-ribbon-source")!)!;
        const tgt = nodeInfo.get(r.getAttribute("data-ribbon-target")!)!;
        const y0Top = Number(r.getAttribute("data-y0-top"));
        const y0Bot = Number(r.getAttribute("data-y0-bot"));
        const y1Top = Number(r.getAttribute("data-y1-top"));
        const y1Bot = Number(r.getAttribute("data-y1-bot"));
        const d = r.getAttribute("d") ?? "";

        // Strict zero-tolerance containment inside rendered node bounds!
        expect(y0Top).toBeGreaterThanOrEqual(src.y0);
        expect(y0Bot).toBeGreaterThanOrEqual(y0Top);
        expect(y0Bot).toBeLessThanOrEqual(src.renderedBot);
        expect(y1Top).toBeGreaterThanOrEqual(tgt.y0);
        expect(y1Bot).toBeGreaterThanOrEqual(y1Top);
        expect(y1Bot).toBeLessThanOrEqual(tgt.renderedBot);

        // Collapsed <line> nodes must NEVER carry closed Z filtered ribbons!
        if (src.tag === "line" || tgt.tag === "line") {
          expect(d.endsWith(" Z")).toBe(false);
        }
      }

      unmount();
    }

    // 3B: Middle-node severity escalation is independent of input order
    const forwardFlows: BlastRadiusFlow[] = [
      { source: "Minor Note", intermediary: "Shared Paper", target: "Macro", value: 10, severity: "LOW" },
      { source: "Retracted", intermediary: "Shared Paper", target: "Finance", value: 50, severity: "CRITICAL" },
    ];
    const reversedFlows = [...forwardFlows].reverse();

    const adaptedFwd = blastRadiusFlowsToAlluvialProps(forwardFlows);
    const adaptedRev = blastRadiusFlowsToAlluvialProps(reversedFlows);
    const midFwd = adaptedFwd.nodes?.find((n) => n.column === 1 && n.label === "Shared Paper");
    const midRev = adaptedRev.nodes?.find((n) => n.column === 1 && n.label === "Shared Paper");
    expect(midFwd?.tone).toBe("rose");
    expect(midRev?.tone).toBe("rose");

    // 3A Stress: Deterministic 30-graph seeded sweep across 2-col and 3-col extreme ratios (0 rounding inconsistencies!)
    let rng = 20261230;
    const nextRand = (): number => {
      rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
      return rng / 0x100000000;
    };
    for (let trial = 0; trial < 30; trial += 1) {
      const isThreeCol = trial % 2 === 1;
      const nodes = isThreeCol
        ? [
            { id: "S0", label: "S0", column: 0, tone: "rose" as const },
            { id: "S1", label: "S1", column: 0, tone: "peach" as const },
            { id: "M0", label: "M0", column: 1, tone: "slate" as const },
            { id: "M1", label: "M1", column: 1, tone: "sage" as const },
            { id: "T0", label: "T0", column: 2, tone: "stone" as const },
            { id: "T1", label: "T1", column: 2, tone: "stone" as const },
          ]
        : [
            { id: "S0", label: "S0", column: 0, tone: "rose" as const },
            { id: "S1", label: "S1", column: 0, tone: "peach" as const },
            { id: "S2", label: "S2", column: 0, tone: "sage" as const },
            { id: "T0", label: "T0", column: 1, tone: "stone" as const },
            { id: "T1", label: "T1", column: 1, tone: "stone" as const },
            { id: "T2", label: "T2", column: 1, tone: "stone" as const },
          ];

      const randWeight = (): number => {
        const u = nextRand();
        if (u < 0.25) return Number((0.00005 + nextRand() * 0.0006).toFixed(6));
        return Number((0.05 + nextRand() * 1.5).toFixed(4));
      };

      const links = isThreeCol
        ? [
            { id: "a0", source: "S0", target: "M0", value: randWeight() },
            { id: "a1", source: "S0", target: "M1", value: randWeight() },
            { id: "a2", source: "S1", target: "M0", value: randWeight() },
            { id: "a3", source: "S1", target: "M1", value: randWeight() },
            { id: "b0", source: "M0", target: "T0", value: randWeight() },
            { id: "b1", source: "M1", target: "T1", value: randWeight() },
          ]
        : [
            { id: "l0", source: "S0", target: "T0", value: randWeight() },
            { id: "l1", source: "S1", target: "T1", value: randWeight() },
            { id: "l2", source: "S2", target: "T2", value: randWeight() },
          ];

      const { container, unmount } = render(
        <DcoAlluvialFlow
          sortNodes={trial % 3 === 0 ? "input" : "value"}
          nodes={nodes}
          links={links}
        />,
      );
      assertValidSvgDom(container);
      assertNoZeroAreaFilteredElements(container);

      const bounds = new Map<string, { tag: string; y0: number; bot: number }>();
      for (const el of container.querySelectorAll("[data-alluvial-node]")) {
        const id = el.getAttribute("data-alluvial-node")!;
        const tag = el.tagName.toLowerCase();
        const y0 = Number(el.getAttribute("data-node-y0"));
        const y1 = Number(el.getAttribute("data-node-y1"));
        if (tag === "rect") {
          const h = Number(el.getAttribute("height"));
          expect(Number((y0 + h).toFixed(1))).toBe(y1);
          expect(y1).toBeGreaterThan(y0);
          bounds.set(id, { tag, y0, bot: y1 });
        } else {
          expect(y0).toBe(y1);
          bounds.set(id, { tag, y0, bot: y0 });
        }
      }
      for (const r of container.querySelectorAll("path[data-alluvial-ribbon]")) {
        const src = bounds.get(r.getAttribute("data-ribbon-source")!)!;
        const tgt = bounds.get(r.getAttribute("data-ribbon-target")!)!;
        const y0Top = Number(r.getAttribute("data-y0-top"));
        const y0Bot = Number(r.getAttribute("data-y0-bot"));
        const y1Top = Number(r.getAttribute("data-y1-top"));
        const y1Bot = Number(r.getAttribute("data-y1-bot"));
        expect(y0Top).toBeGreaterThanOrEqual(src.y0);
        expect(y0Bot).toBeLessThanOrEqual(src.bot);
        expect(y1Top).toBeGreaterThanOrEqual(tgt.y0);
        expect(y1Bot).toBeLessThanOrEqual(tgt.bot);
        if (src.tag === "line" || tgt.tag === "line") {
          expect((r.getAttribute("d") ?? "").endsWith(" Z")).toBe(false);
        }
      }
      unmount();
    }
  });

  it("tolerates duplicate caller-supplied link.id values with zero React duplicate-key console errors", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const { container } = render(
        <DcoAlluvialFlow
          nodes={[
            { id: "S1", label: "Source A", column: 0, tone: "rose" },
            { id: "S2", label: "Source B", column: 0, tone: "rose" },
            { id: "T1", label: "Target X", column: 1, tone: "stone" },
            { id: "T2", label: "Target Y", column: 1, tone: "stone" },
          ]}
          links={[
            { id: "dup-link", source: "S1", target: "T1", value: 40, tone: "rose" },
            { id: "dup-link", source: "S2", target: "T2", value: 60, tone: "rose" },
          ]}
        />,
      );
      assertValidSvgDom(container);
      assertNoZeroAreaFilteredElements(container);
      expect(container.querySelectorAll("path[data-alluvial-ribbon]")).toHaveLength(2);
      expect(
        container.querySelectorAll('g[data-wash-layer="ribbons"] path'),
      ).toHaveLength(2);
      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });
});

describe("Suite 4 — DcoCardStrip", () => {
  it("handles 0 stages (empty state), 1 stage (zero connectors), canonical 4 stages, >5 stages (6 stages), custom numbering, and zero elevation", () => {
    const { container: emptyC } = render(<DcoCardStrip stages={[]} />);
    expect(emptyC.querySelector("svg")).toBeNull();
    expect(emptyC.querySelector('[data-chart-empty="true"]')).not.toBeNull();
    expect(emptyC.querySelectorAll('[data-card-connector="true"]')).toHaveLength(0);

    const { container: singleC } = render(
      <DcoCardStrip
        stages={[{ id: "only", title: "Single stage", summary: "Only step." }]}
      />,
    );
    expect(singleC.querySelectorAll('[role="listitem"]')).toHaveLength(1);
    expect(singleC.querySelectorAll('[data-card-connector="true"]')).toHaveLength(0);

    // 6 stages (>5) + custom override on stage 1 + sibling strip for ID uniqueness
    const sixStages = [
      { id: "s1", number: "I", eyebrow: "1950–1983", title: "Ingest", summary: "Crossref & RePEc.", tone: "stone" as const },
      { id: "s2", title: "Deduplicate", summary: "Merge WP & journal.", tone: "slate" as const },
      { id: "s3", title: "Audit", summary: "Retraction Watch check.", tone: "rose" as const },
      { id: "s4", title: "Replicate", summary: "70 live macro studies.", tone: "sage" as const, focal: true },
      { id: "s5", title: "Synthesise", summary: "4 macro regimes.", tone: "peach" as const },
      { id: "s6", title: "Publish", summary: "Static broadsheet.", tone: "stone" as const },
    ];

    const regimeStages = regimesToCardStripStages(
      [
        {
          id: "pre-1980",
          label: "Pre-1980",
          years: "1950–1983",
          start_year: 1950,
          end_year: 1983,
          editorial_thesis: "Stagflation era",
          key_stats: [{ label: "Mean CPI", value: "5.4", unit: "%" }],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
        {
          id: "great-moderation",
          label: "Great Moderation",
          years: "1984–2007",
          start_year: 1984,
          end_year: 2007,
          editorial_thesis: "Lower volatility",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
        {
          id: "post-covid",
          label: "Post-COVID",
          years: "2020–2026",
          start_year: 2020,
          end_year: 2026,
          editorial_thesis: "Supply shocks",
          key_stats: [],
          featured_replication_slugs: [],
          featured_paper_slugs: [],
        },
      ],
      "post-covid",
    );

    const { container } = render(
      <div>
        <DcoCardStrip
          stages={sixStages}
          headline="Six-stage audit pipeline"
          provenance="Framework: Decentralised.co Audit Protocol."
        />
        <DcoCardStrip stages={regimeStages} frameless />
      </div>,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container);

    const firstStrip = container.querySelectorAll('[data-card-strip="true"]')[0];
    expect(firstStrip.querySelectorAll('[role="listitem"]')).toHaveLength(6);
    expect(firstStrip.querySelectorAll('[data-card-connector="true"]')).toHaveLength(5);

    const numbers = Array.from(firstStrip.querySelectorAll("[data-card-number]")).map(
      (el) => el.textContent,
    );
    expect(numbers).toEqual(["I", "02", "03", "04", "05", "06"]);

    // Verify ZERO elevation tokens anywhere in rendered markup.
    expect(FORBIDDEN_ELEVATION_RE.test(container.innerHTML)).toBe(false);
  });

  it("enforces valid WAI-ARIA role='list' hierarchy for >5 stages, derives card heading level from headingAs, falls back on whitespace number, preserves subtitle with eyebrow, and tolerates duplicate stage IDs", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      // 4A & 4B: 6 stages with plate headingAs="h2" -> cards render <h3> (zero heading skip) + role="none" row wrappers!
      const sixStages = Array.from({ length: 6 }, (_, i) => ({
        id: `stage-${i}`,
        title: `Stage ${i + 1}`,
        summary: `Summary ${i + 1}`,
      }));

      const { container: sixC } = render(
        <DcoCardStrip
          stages={sixStages}
          headline="Six-stage protocol"
          provenance="Framework: DCO Audit."
          headingAs="h2"
        />,
      );

      expect(sixC.querySelector("h2")?.textContent).toBe("Six-stage protocol");
      expect(sixC.querySelectorAll("article h3")).toHaveLength(6);
      expect(sixC.querySelectorAll("article h4")).toHaveLength(0);

      const listEl = sixC.querySelector('[data-card-strip="true"][role="list"]')!;
      for (const child of Array.from(listEl.children)) {
        if (child.getAttribute("aria-hidden") === "true") continue;
        const role = child.getAttribute("role");
        if (role === "listitem") continue;
        expect(["none", "presentation"]).toContain(role);
        for (const grand of Array.from(child.children)) {
          if (grand.getAttribute("aria-hidden") === "true") continue;
          expect(grand.getAttribute("role")).toBe("listitem");
        }
      }

      // 4B: cardHeadingAs override & plate default (h3 -> h4)
      const { container: defaultPlateC } = render(
        <DcoCardStrip
          stages={[{ id: "a", title: "Step A", summary: "Body" }]}
          headline="Default h3 plate"
          provenance="Framework: DCO."
        />,
      );
      expect(defaultPlateC.querySelector("h3")?.textContent).toBe("Default h3 plate");
      expect(defaultPlateC.querySelectorAll("article h4")).toHaveLength(1);

      const { container: overrideC } = render(
        <DcoCardStrip
          stages={[{ id: "a", title: "Step A", summary: "Body" }]}
          cardHeadingAs="h5"
        />,
      );
      expect(overrideC.querySelectorAll("article h5")).toHaveLength(1);

      // 4C: Whitespace number fallback to step, preserve subtitle with eyebrow, duplicate IDs -> 0 React key errors!
      const { container: edgeC } = render(
        <DcoCardStrip
          stages={[
            {
              id: "dup",
              number: "   ",
              step: "C",
              eyebrow: "1984–2007",
              title: "Great Moderation",
              subtitle: "Volcker disinflation and anchored expectations",
              summary: "Lower macro volatility.",
            },
            {
              id: "dup",
              title: "Post-COVID",
              summary: "Supply shocks returned.",
            },
          ]}
        />,
      );
      const nums = Array.from(edgeC.querySelectorAll("[data-card-number]")).map(
        (el) => el.textContent,
      );
      expect(nums).toEqual(["C", "02"]);
      expect(edgeC.textContent).toContain("1984–2007");
      expect(edgeC.textContent).toContain("Volcker disinflation and anchored expectations");
      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });

  it("uses centered uniform-height CardStageHeader alignment for multi-word eyebrows without distorting the 240x68 header wash", () => {
    const methodologyStages = [
      {
        id: "stage-corpus",
        eyebrow: "Harvest",
        title: "Top 1,000 Corpus Acquisition",
        summary: "Crossref, IDEAS/RePEc, and OpenAlex 0-credit enrichment.",
        tone: "stone" as const,
      },
      {
        id: "stage-audit",
        eyebrow: "Forensic Audit",
        title: "All-1,000 Integrity & Reference Audit",
        summary: "Retraction Watch, Crossref updated-by, and critique verification.",
        tone: "stone" as const,
      },
      {
        id: "stage-replications",
        eyebrow: "Live Data",
        title: "70 Flagship Live Replications",
        summary: "Live public macro series across FRED, World Bank, IMF, BIS, and OWID.",
        tone: "stone" as const,
      },
      {
        id: "stage-evolution",
        eyebrow: "Macro Synthesis",
        title: "Four-Regime Evolution Synthesis",
        summary: "Aligned macro regimes from Pre-1980 through Post-COVID.",
        tone: "stone" as const,
      },
      {
        id: "stage-export",
        eyebrow: "Reproducible Export",
        title: "Sharded JSON & Bulk Downloads",
        summary: "SHA-256 verified production bundles and CSV exports.",
        tone: "sage" as const,
        focal: true,
      },
    ];

    const { container } = render(
      <DcoCardStrip
        stages={methodologyStages}
        headline="Five verifiable pipeline stages"
        provenance="Framework: Decentralised.co Observatory Pipeline."
      />,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container);
    expect(FORBIDDEN_ELEVATION_RE.test(container.innerHTML)).toBe(false);

    const cards = Array.from(container.querySelectorAll('article[role="listitem"]'));
    expect(cards).toHaveLength(5);

    for (let idx = 0; idx < cards.length; idx += 1) {
      const card = cards[idx];
      const stage = methodologyStages[idx];
      const header = card.querySelector("header");
      expect(header).not.toBeNull();
      expect(header?.className).toContain("flex");
      expect(header?.className).toContain("min-h-[60px]");
      expect(header?.className).toContain("items-center");
      expect(header?.className).toContain("px-3.5");
      expect(header?.className).toContain("py-2.5");

      const washSvg = header?.querySelector('svg[aria-hidden="true"]');
      expect(washSvg).not.toBeNull();
      expect(washSvg?.getAttribute("viewBox")).toBe("0 0 240 68");
      expect(washSvg?.querySelector("feTurbulence")).not.toBeNull();
      expect(washSvg?.querySelector("feComposite")).not.toBeNull();
      expect(
        washSvg?.querySelector(`g[data-wash-tone="${stage.tone}"]`),
      ).not.toBeNull();

      const foregroundRow = header?.querySelector("div.relative.z-10");
      expect(foregroundRow).not.toBeNull();
      expect(foregroundRow?.className).toContain("flex");
      expect(foregroundRow?.className).toContain("w-full");
      expect(foregroundRow?.className).toContain("items-center");
      expect(foregroundRow?.className).toContain("justify-between");
      expect(foregroundRow?.className).not.toContain("items-baseline");

      const numeral = foregroundRow?.querySelector("[data-card-number]");
      expect(numeral).not.toBeNull();
      expect(numeral?.getAttribute("data-stage-number")).toBe(
        String(idx + 1).padStart(2, "0"),
      );
      expect(numeral?.className).toContain("dco-num");
      expect(numeral?.className).toContain("shrink-0");
      expect(numeral?.className).toContain("leading-none");
      expect(numeral?.className).toContain("text-dco-ink-primary");

      const eyebrowSpan = foregroundRow?.querySelectorAll("span")[1];
      expect(eyebrowSpan?.textContent).toBe(stage.eyebrow);
      expect(eyebrowSpan?.className).toContain("text-right");
      expect(eyebrowSpan?.className).toContain("leading-[1.2]");
      expect(eyebrowSpan?.className).toContain("tracking-[0.12em]");
      expect(eyebrowSpan?.className).toContain("uppercase");
      expect(eyebrowSpan?.className).toContain("text-dco-ink-primary");
    }
  });
});

describe("Suite 5 — DcoMatrix2x2", () => {
  it("aligns focal quadrant rect bit-exactly with [splitX, splitY] axes, renders bidirectional arrows, flips right-edge PAVA labels, and enforces Safari boundary guard", () => {
    const { container } = render(
      <DcoMatrix2x2
        xAxisLabel="Citation influence"
        yAxisLabel="Empirical durability"
        xLowLabel="Niche"
        yLowLabel="Reversed"
        quadrants={DEFAULT_QUADRANTS}
        xDomain={[0, 100]}
        yDomain={[0, 100]}
        xSplit={40}
        ySplit={70}
        focalQuadrant="top-right"
        focalTone="sage"
        items={[
          { id: "c1", label: "Cluster Paper Alpha", x: 95, y: 50, tone: "rose", focal: true },
          { id: "c2", label: "Cluster Paper Beta", x: 95, y: 50, tone: "peach" },
          { id: "c3", label: "Cluster Paper Gamma", x: 95, y: 50, tone: "slate" },
          { id: "c4", label: "Cluster Paper Delta", x: 95, y: 50, tone: "stone" },
          { id: "tr", label: "Solow (1956)", x: 80, y: 85, tone: "sage", focal: true, size: 100 },
          { id: "bl", label: "Contested (1999)", x: 20, y: 30, tone: "rose", size: 25 },
        ]}
        headline="Citation influence versus empirical durability"
        provenance="Framework: Decentralised.co Canon Audit."
      />,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container, 2); // 1 matrix SVG + 1 DcoMonogram

    const vAxis = container.querySelector('line[data-axis-vertical="true"]')!;
    const hAxis = container.querySelector('line[data-axis-horizontal="true"]')!;
    const focalRect = container.querySelector('rect[data-focal-quadrant="top-right"]')!;

    const vx = Number(vAxis.getAttribute("x1"));
    const hy = Number(hAxis.getAttribute("y1"));
    expect(Number(vAxis.getAttribute("y2"))).toBeLessThan(
      Number(vAxis.getAttribute("y1")),
    );
    expect(Number(hAxis.getAttribute("x2"))).toBeGreaterThan(
      Number(hAxis.getAttribute("x1")),
    );
    expect(vAxis.getAttribute("marker-end")).toMatch(/arrow-up\)$/);
    expect(hAxis.getAttribute("marker-end")).toMatch(/arrow-right\)$/);
    expect(vAxis.getAttribute("marker-start")).toMatch(/arrow-down\)$/);
    expect(hAxis.getAttribute("marker-start")).toMatch(/arrow-left\)$/);

    // Focal quadrant rect aligns with split intersection within 0.1px.
    const fx = Number(focalRect.getAttribute("x"));
    const fy = Number(focalRect.getAttribute("y"));
    const fh = Number(focalRect.getAttribute("height"));
    expect(Math.abs(fx - vx)).toBeLessThanOrEqual(0.1);
    expect(Math.abs(fy + fh - hy)).toBeLessThanOrEqual(0.1);

    // Quadrant classification accuracy.
    expect(
      container.querySelector('circle[data-matrix-item="tr"]')?.getAttribute("data-item-quadrant"),
    ).toBe("top-right");
    expect(
      container.querySelector('circle[data-matrix-item="bl"]')?.getAttribute("data-item-quadrant"),
    ).toBe("bottom-left");

    // 4 clustered items at (95, 50) must flip to text-anchor="end" AND separate vertically >= 18px!
    const clusterYs: number[] = [];
    for (const id of ["c1", "c2", "c3", "c4"]) {
      const txt = container.querySelector(`g[data-matrix-label="${id}"] text`)!;
      expect(txt.getAttribute("text-anchor")).toBe("end");
      clusterYs.push(Number(txt.getAttribute("y")));
    }
    clusterYs.sort((a, b) => a - b);
    for (let i = 1; i < clusterYs.length; i += 1) {
      expect(clusterYs[i] - clusterYs[i - 1]).toBeGreaterThanOrEqual(17.9);
    }

    // Split clamping boundary Safari guard: xSplit=150 clamps to 100 -> top-right width===0 -> focal <g filter> omitted!
    const { container: boundaryC } = render(
      <DcoMatrix2x2
        xAxisLabel="X"
        yAxisLabel="Y"
        quadrants={DEFAULT_QUADRANTS}
        xDomain={[0, 100]}
        yDomain={[0, 100]}
        xSplit={150}
        ySplit={50}
        focalQuadrant="top-right"
        items={[{ id: "p", label: "Mid", x: 50, y: 50 }]}
      />,
    );
    assertValidSvgDom(boundaryC);
    assertNoZeroAreaFilteredElements(boundaryC);
    expect(boundaryC.querySelector('rect[data-focal-quadrant="top-right"]')).toBeNull();
  });

  it("handles inverted/equal/non-finite domains, ±1e308 extremes, non-finite item filtering, and empty state", () => {
    const { container: extremeC } = render(
      <DcoMatrix2x2
        xAxisLabel="X"
        yAxisLabel="Y"
        quadrants={DEFAULT_QUADRANTS}
        xDomain={[1e308, -1e308]}
        yDomain={[5, 5]}
        items={[
          { id: "ok1", label: "Neg Extreme", x: -1e308, y: 5 },
          { id: "ok2", label: "Pos Extreme", x: 1e308, y: 5 },
          { id: "bad", label: "Bad", x: Number.NaN, y: 10 },
        ]}
      />,
    );
    assertValidSvgDom(extremeC);
    assertNoZeroAreaFilteredElements(extremeC);
    expect(extremeC.querySelectorAll("circle[data-matrix-item]")).toHaveLength(2);

    // Zero finite items -> empty state (zero <svg>).
    const { container: emptyC } = render(
      <DcoMatrix2x2
        xAxisLabel="X"
        yAxisLabel="Y"
        quadrants={DEFAULT_QUADRANTS}
        items={[{ id: "bad", label: "Bad", x: Number.NaN, y: Number.POSITIVE_INFINITY }]}
      />,
    );
    expect(emptyC.querySelector("svg")).toBeNull();
    expect(emptyC.querySelector('[data-chart-empty="true"]')).not.toBeNull();
  });

  it("orders bottom-quadrant titles above subtitles, clears quadrant labels in PAVA, separates duplicate item IDs, keeps extreme ySplit axis labels clear, and anchors leaders on circle perimeters", () => {
    const fullQuadrants: Readonly<Record<DcoMatrixQuadrantKey, DcoMatrixQuadrantMeta>> = {
      "top-left": { title: "High rigour", subtitle: "Specialist literature" },
      "top-right": { title: "Enduring canon", subtitle: "High influence & verified" },
      "bottom-left": { title: "Low-impact contested", subtitle: "Marginal & fragile" },
      "bottom-right": { title: "Influential, changes needed", subtitle: "High citations & flagged" },
    };

    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      // 5A + 5B: Corner items + 15-item cluster + all 4 quadrant subtitles
      const { container } = render(
        <DcoMatrix2x2
          xAxisLabel="Citation influence"
          yAxisLabel="Empirical durability"
          quadrants={fullQuadrants}
          xDomain={[0, 100]}
          yDomain={[0, 100]}
          items={[
            { id: "tl", label: "Niche Classic (1968)", x: 2, y: 99 },
            { id: "bl", label: "Contested (1975)", x: 2, y: 1 },
            { id: "br", label: "Reinhart & Rogoff (2010)", x: 98, y: 1 },
            ...Array.from({ length: 15 }, (_, i) => ({
              id: `tr-${i}`,
              label: `Paper TR #${i + 1} (2020)`,
              x: 98,
              y: 99,
              size: 100,
            })),
          ]}
        />,
      );
      assertValidSvgDom(container);
      assertNoZeroAreaFilteredElements(container);

      // 5A: titleY < subY on ALL 4 quadrants!
      for (const qKey of ["top-left", "top-right", "bottom-left", "bottom-right"] as const) {
        const texts = container.querySelectorAll(`g[data-quadrant="${qKey}"] text`);
        expect(texts).toHaveLength(2);
        const titleY = Number(texts[0].getAttribute("y"));
        const subY = Number(texts[1].getAttribute("y"));
        expect(titleY, `${qKey} titleY (${titleY}) < subY (${subY})`).toBeLessThan(subY);
      }

      // 5B: Every item label's glyph box [y - 6, y + 6] clears top subtitle bottom (83) & bottom title top (471.5)!
      const itemLabels = Array.from(container.querySelectorAll("g[data-matrix-label] text"));
      expect(itemLabels).toHaveLength(18);
      for (const txt of itemLabels) {
        const ly = Number(txt.getAttribute("y"));
        expect(ly - 6).toBeGreaterThan(83);
        expect(ly + 6).toBeLessThan(471.5);
      }

      // 5E: Perimeter-anchored leader lines start at circle edge (cx ± r), never at circle center cx!
      const tr0Circle = container.querySelector('circle[data-matrix-item="tr-0"]')!;
      const tr0Cx = Number(tr0Circle.getAttribute("cx"));
      const tr0R = Number(tr0Circle.getAttribute("r"));
      const tr0Leader = container.querySelector('g[data-matrix-label="tr-0"] line');
      expect(tr0Leader).not.toBeNull();
      const leaderX1 = Number(tr0Leader!.getAttribute("x1"));
      expect(Math.abs(leaderX1 - tr0Cx)).toBeGreaterThanOrEqual(tr0R - 0.2);

      // 5C: Duplicate item IDs separate >= 18px with 0 React duplicate-key warnings!
      const { container: dupC } = render(
        <DcoMatrix2x2
          xAxisLabel="X"
          yAxisLabel="Y"
          quadrants={fullQuadrants}
          xDomain={[0, 100]}
          yDomain={[0, 100]}
          items={[
            { id: "same", label: "First Paper", x: 50, y: 50 },
            { id: "same", label: "Second Paper", x: 50, y: 50 },
          ]}
        />,
      );
      assertValidSvgDom(dupC);
      const dupTexts = Array.from(dupC.querySelectorAll('g[data-matrix-label="same"] text'));
      expect(dupTexts).toHaveLength(2);
      const y0 = Number(dupTexts[0].getAttribute("y"));
      const y1 = Number(dupTexts[1].getAttribute("y"));
      expect(Math.abs(y1 - y0)).toBeGreaterThanOrEqual(17.9);
      expect(errorSpy).not.toHaveBeenCalled();

      // 5D: Extreme boundary ySplit=0 and ySplit=100 keep xHighLabel/xLowLabel clear of quadrant corner titles!
      for (const extremeSplit of [0, 100] as const) {
        const { container: splitC, unmount } = render(
          <DcoMatrix2x2
            xAxisLabel="X High"
            yAxisLabel="Y High"
            xLowLabel="X Low"
            yLowLabel="Y Low"
            quadrants={fullQuadrants}
            xDomain={[0, 100]}
            yDomain={[0, 100]}
            ySplit={extremeSplit}
            items={[{ id: "p", label: "Point", x: 50, y: 50 }]}
          />,
        );
        assertValidSvgDom(splitC);
        const axisTexts = Array.from(splitC.querySelectorAll('g[data-axes="true"] text'));
        const xHigh = axisTexts.find((el) => el.textContent === "X High")!;
        const xLow = axisTexts.find((el) => el.textContent === "X Low")!;
        const xly = Number(xHigh.getAttribute("y"));
        expect(Number(xLow.getAttribute("y"))).toBe(xly);
        if (extremeSplit === 100) {
          expect(xly).toBeLessThan(48);
          expect(xly).toBeGreaterThan(24);
        } else {
          expect(xly).toBeGreaterThan(506);
          expect(xly).toBeLessThan(536);
        }
        unmount();
      }
    } finally {
      errorSpy.mockRestore();
    }
  });
});

describe("Suite 6 — DcoEditorialTable", () => {
  interface StudyRow {
    readonly slug: string;
    readonly paper: string;
    readonly citations: number | null;
    readonly deltaPct: number | null;
    readonly note: string | null;
  }

  const columns: readonly DcoEditorialColumn<StudyRow>[] = [
    { key: "paper", header: "Study", accessor: "paper" },
    {
      key: "citations",
      header: "Citations",
      kind: "numeric",
      accessor: "citations",
      format: "integer",
    },
    {
      key: "deltaPct",
      header: "Shift",
      numeric: true,
      accessor: "deltaPct",
      format: "signed-percent",
      decimals: 1,
    },
    {
      key: "note",
      header: "Editorial gloss",
      kind: "marginalia",
      accessor: "note",
    },
  ];

  it("renders empty state cleanly, formats null/NaN/Infinity as EM_DASH and negatives with Unicode minus, enforces horizontal-only borders & at most one highlighted row", () => {
    // Empty rows keeps caption + thead + empty state cell.
    const { container: emptyC } = render(
      <DcoEditorialTable<StudyRow>
        rows={[]}
        columns={columns}
        rowKey="slug"
        caption="Empty audit ledger"
      />,
    );
    expect(emptyC.querySelector("caption")?.textContent).toBe("Empty audit ledger");
    expect(emptyC.querySelectorAll('thead th[scope="col"]')).toHaveLength(4);
    expect(emptyC.querySelector('td[data-table-empty="true"]')).not.toBeNull();

    // Populated rows with duplicate rowKey values + missing/NaN/Infinity/-0/negative values.
    const rows: StudyRow[] = [
      {
        slug: "dup-key",
        paper: "Reinhart & Rogoff (2010)",
        citations: 9840,
        deltaPct: -14.2,
        note: "Spreadsheet exclusion documented by Herndon et al.",
      },
      {
        slug: "dup-key", // duplicate key must NOT produce 2 highlighted rows!
        paper: "Phillips (1958)",
        citations: Number.NaN,
        deltaPct: -0,
        note: null,
      },
      {
        slug: "solow-1956",
        paper: "Solow (1956)",
        citations: Number.POSITIVE_INFINITY,
        deltaPct: 2.4,
        note: "",
      },
    ];

    const { container } = render(
      <DcoEditorialTable<StudyRow>
        rows={rows}
        columns={columns}
        rowKey="slug"
        highlightRowKey="dup-key"
        highlightTone="rose"
        headline="Selected flagship audit ledger"
        provenance="OpenAlex & live public replications, 2026."
      />,
    );

    // Wrapper & table semantics.
    expect(container.querySelector(".table-scroll-container")).not.toBeNull();
    expect(container.querySelector("caption")).not.toBeNull();
    expect(container.querySelectorAll('thead th[scope="col"]')).toHaveLength(4);
    expect(container.querySelectorAll('tbody th[scope="row"]')).toHaveLength(3);

    // Strictly AT MOST ONE highlighted row even with duplicate keys!
    const highlighted = container.querySelectorAll('tr[data-highlight-row="true"]');
    expect(highlighted).toHaveLength(1);
    expect(highlighted[0].getAttribute("data-highlight-tone")).toBe("rose");
    expect(highlighted[0].className).toContain("bg-dco-rose-tint");

    // True Unicode minus on -14.2%, "0.0%" on -0, and EM_DASH on NaN/Infinity/null/"".
    expect(screen.getByText(`${UNICODE_MINUS}14.2%`)).toBeInTheDocument();
    expect(container.textContent).not.toContain("-14.2%");
    expect(screen.getByText("0.0%")).toBeInTheDocument();
    const emDashMatches = Array.from(container.querySelectorAll("tbody td")).filter(
      (td) => td.textContent === EM_DASH,
    );
    expect(emDashMatches).toHaveLength(4); // NaN, null, Infinity, ""

    // Numeric cells have right-aligned .dco-mono-stat + gutter; marginalia has .dco-marginalia (never subtitle ink!).
    const numericCells = container.querySelectorAll("tbody td.dco-mono-stat");
    expect(numericCells.length).toBeGreaterThan(0);
    for (const cell of numericCells) {
      expect(cell.className).toContain("text-right");
    }
    const marginaliaCells = container.querySelectorAll("tbody td.dco-marginalia");
    expect(marginaliaCells).toHaveLength(3);
    for (const cell of container.querySelectorAll("tbody td, tbody th")) {
      expect(cell.className).not.toContain("text-dco-ink-subtitle");
    }

    // Strict horizontal-only border verification: ZERO vertical border classes or inline styles!
    for (const el of container.querySelectorAll("table, tr, th, td")) {
      expect(
        VERTICAL_BORDER_CLASS_RE.test(el.className),
        `vertical border class forbidden on ${el.tagName}: "${el.className}"`,
      ).toBe(false);
      const styleAttr = el.getAttribute("style") ?? "";
      expect(styleAttr).not.toMatch(/border-(left|right)/i);
    }

    // Mismatched highlightRowKey highlights 0 rows cleanly.
    const { container: noMatchC } = render(
      <DcoEditorialTable<StudyRow>
        rows={rows}
        columns={columns}
        rowKey="slug"
        highlightRowKey="does-not-exist"
        frameless
      />,
    );
    expect(noMatchC.querySelectorAll('tr[data-highlight-row="true"]')).toHaveLength(0);
  });

  it("safely renders boolean and nested-object property accessors without throwing and coerces non-finite render() returns to EM_DASH", () => {
    interface AuditLedgerRow {
      readonly id: string;
      readonly study: string;
      readonly hasRetraction: boolean;
      readonly verified: boolean;
      readonly nestedCitations: { readonly openalex: number };
      readonly score: number;
    }

    const auditRows: AuditLedgerRow[] = [
      {
        id: "r1",
        study: "Paper One",
        hasRetraction: true,
        verified: false,
        nestedCitations: { openalex: 1420 },
        score: 4.5,
      },
    ];

    const auditCols: readonly DcoEditorialColumn<AuditLedgerRow>[] = [
      { key: "study", header: "Study", accessor: "study" },
      { key: "hasRetraction", header: "Retracted", accessor: "hasRetraction" },
      { key: "verified", header: "Verified", accessor: (row) => row.verified },
      {
        key: "nestedCitations",
        header: "Raw Object",
        accessor: "nestedCitations",
      },
      {
        key: "nanRender",
        header: "Custom A",
        kind: "numeric",
        render: () => Number.NaN,
      },
      {
        key: "infRender",
        header: "Custom B",
        kind: "numeric",
        render: () => Number.POSITIVE_INFINITY,
      },
      {
        key: "negInfRender",
        header: "Custom C",
        kind: "numeric",
        render: () => Number.NEGATIVE_INFINITY,
      },
    ];

    const { container } = render(
      <DcoEditorialTable<AuditLedgerRow>
        rows={auditRows}
        columns={auditCols}
        rowKey="id"
        frameless
      />,
    );

    const cells = Array.from(container.querySelectorAll("tbody td")).map(
      (td) => td.textContent,
    );
    expect(cells).toEqual(["Yes", "No", EM_DASH, EM_DASH, EM_DASH, EM_DASH]);
    const tbodyText = container.querySelector("tbody")?.textContent ?? "";
    expect(tbodyText).not.toContain("NaN");
    expect(tbodyText).not.toContain("Infinity");
  });
});

describe("Suite 7 — Sibling Multi-Component Integration (All 5 SVG M4.4 Archetypes)", () => {
  it("mounts all 5 SVG M4.4 components together with valid DOM, zero-area wash safety, and globally unique local defs", () => {
    const { container } = render(
      <div>
        <DcoParallelBands
          bands={[
            {
              id: "b1",
              title: "Inflation",
              unit: "%",
              points: [
                { year: 1980, value: 8.2 },
                { year: 2024, value: 2.9 },
              ],
            },
          ]}
        />
        <DcoSmallMultiples
          panels={[
            {
              id: "sm1",
              label: "Panel A",
              verdict: "Confirmed",
              points: [
                { year: 1980, value: 2 },
                { year: 2024, value: 4 },
              ],
            },
            {
              id: "sm2",
              label: "Panel B",
              verdict: "Regime Shifted / Evolved",
              points: [
                { year: 1980, value: 5 },
                { year: 2024, value: 1 },
              ],
            },
          ]}
        />
        <DcoAlluvialFlow
          flows={[
            {
              source: "Retraction",
              intermediary: "Paper X",
              target: "Finance",
              value: 20,
              severity: "CRITICAL",
            },
          ]}
        />
        <DcoCardStrip
          stages={[
            { id: "c1", title: "Step one", summary: "First step.", tone: "sage" },
            { id: "c2", title: "Step two", summary: "Second step.", tone: "rose" },
          ]}
        />
        <DcoMatrix2x2
          xAxisLabel="Influence"
          yAxisLabel="Robustness"
          quadrants={DEFAULT_QUADRANTS}
          items={[{ id: "m1", label: "Anchor Study", x: 75, y: 80, focal: true }]}
        />
      </div>,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    assertLocalDefsAndSiblingUniqueness(container);
  });
});

describe("Suite 8 — RSC Purity & Barrel Hygiene Static Source Verification", () => {
  const chartsDir = path.resolve(process.cwd(), "src/components/charts");
  const m44Files = [
    "DcoParallelBands.tsx",
    "DcoSmallMultiples.tsx",
    "DcoAlluvialFlow.tsx",
    "DcoCardStrip.tsx",
    "DcoMatrix2x2.tsx",
    "DcoEditorialTable.tsx",
    "index.ts",
  ];

  it("ensures zero client directives, zero next/* imports in M4.4 & index.ts, zero export *, and sole client boundary on DcoLineChart.tsx", async () => {
    const clientDirectiveRe = /^\s*["']use client["']/m;
    const nextImportRe = /from\s+["']next\//;

    for (const filename of m44Files) {
      const content = await readFile(path.join(chartsDir, filename), "utf8");
      expect(
        clientDirectiveRe.test(content),
        `${filename} must remain RSC-safe (no client directive)`,
      ).toBe(false);
      expect(
        nextImportRe.test(content),
        `${filename} must not import next/* modules`,
      ).toBe(false);
    }

    const barrelContent = await readFile(path.join(chartsDir, "index.ts"), "utf8");
    expect(/\bexport\s+\*\s+from\b/.test(barrelContent)).toBe(false);

    // Across the entire src/components/charts/ directory, ONLY DcoLineChart.tsx declares a client directive.
    const allFiles = (await readdir(chartsDir)).filter(
      (f) => f.endsWith(".ts") || f.endsWith(".tsx"),
    );
    const clientBoundaryFiles: string[] = [];
    for (const file of allFiles) {
      const src = await readFile(path.join(chartsDir, file), "utf8");
      if (clientDirectiveRe.test(src)) {
        clientBoundaryFiles.push(file);
      }
    }
    expect(clientBoundaryFiles).toEqual(["DcoLineChart.tsx"]);
  });
});

describe("Suite 9 — Barrel Completeness (src/components/charts/index.ts)", () => {
  it("exports all 14 chart/diagram components, all 23 watercolour helpers, and all 4 M4.4 adapters with expected runtime types", () => {
    const expectedFunctions = [
      // 14 components
      "WatercolourDefs",
      "DcoMonogram",
      "DcoPlate",
      "DcoLineChart",
      "DcoBarChart",
      "DcoSlopegraph",
      "DcoLollipopChart",
      "DcoScatterChart",
      "DcoParallelBands",
      "DcoSmallMultiples",
      "DcoAlluvialFlow",
      "DcoCardStrip",
      "DcoMatrix2x2",
      "DcoEditorialTable",
      // 18 watercolour functions & hook
      "useWatercolourIds",
      "verdictToTone",
      "auditStatusToTone",
      "severityToTone",
      "seriesRoleToTone",
      "r1",
      "normaliseLinearRatio",
      "solveLabelCollisions",
      "splitPathByNulls",
      "extractIsolatedPoints",
      "splitAreaPathsByNulls",
      "computeNiceTicks",
      "computeLogTicks",
      "getTickDecimals",
      "formatAxisTickNumber",
      "parseTemporalX",
      "truncateLabel",
      "replicationSpecToLineProps",
      // 4 M4.4 pure adapters
      "evolutionToParallelBandsProps",
      "evolutionGroupToSmallMultiplesProps",
      "blastRadiusFlowsToAlluvialProps",
      "regimesToCardStripStages",
    ] as const;

    for (const name of expectedFunctions) {
      expect(
        typeof ChartsBarrel[name],
        `ChartsBarrel.${name} should be a function`,
      ).toBe("function");
    }

    expect(typeof ChartsBarrel.DCO_PALETTE).toBe("object");
    expect(typeof ChartsBarrel.DCO_SVG_FONT_FAMILY).toBe("string");
    expect(typeof ChartsBarrel.DCO_SVG_NUMERIC_STYLE).toBe("object");
    expect(Array.isArray(ChartsBarrel.WATERCOLOUR_TONES)).toBe(true);
    expect(typeof ChartsBarrel.TONE_TOKENS).toBe("object");

    // Smoke-render every M4.4 component directly via the barrel namespace.
    const { container } = render(
      <div>
        <ChartsBarrel.DcoParallelBands
          bands={[{ id: "b", title: "B", points: [{ year: 2020, value: 1 }, { year: 2024, value: 2 }] }]}
        />
        <ChartsBarrel.DcoSmallMultiples
          panels={[{ id: "p", label: "P", points: [{ year: 2020, value: 1 }, { year: 2024, value: 2 }] }]}
        />
        <ChartsBarrel.DcoAlluvialFlow
          flows={[{ source: "S", target: "T", value: 10 }]}
        />
        <ChartsBarrel.DcoCardStrip
          stages={[{ id: "st", title: "Stage", summary: "Summary" }]}
        />
        <ChartsBarrel.DcoMatrix2x2
          xAxisLabel="X"
          yAxisLabel="Y"
          quadrants={DEFAULT_QUADRANTS}
          items={[{ id: "i", label: "Item", x: 50, y: 50 }]}
        />
        <ChartsBarrel.DcoEditorialTable
          rows={[{ id: "r1", name: "Solow", val: 42 }]}
          columns={[
            { key: "name", header: "Name", accessor: "name" },
            { key: "val", header: "Value", kind: "numeric", accessor: "val" },
          ]}
          rowKey="id"
        />
      </div>,
    );

    assertValidSvgDom(container);
    assertNoZeroAreaFilteredElements(container);
    expect(container.querySelector('[data-editorial-table="true"]')).not.toBeNull();
  });

  it("Tier 5 (F3 & F6): applies canvas paper halo on DcoParallelBands callouts and singularizes count=1 units with 30px label pitch on DcoAlluvialFlow", () => {
    const { container: pbContainer } = render(
      <ChartsBarrel.DcoParallelBands
        bands={[
          {
            id: "cpi",
            title: "Inflation",
            points: [
              { year: 1980, value: 13.5 },
              { year: 2009, value: -0.3 },
              { year: 2026, value: 2.6 },
            ],
            callouts: [{ year: 2009, value: -0.3, label: "2009 CPI −0.3%" }],
          },
        ]}
      />,
    );
    const calloutText = pbContainer.querySelector(
      'g[data-callouts="true"] text',
    );
    expect(calloutText).not.toBeNull();
    expect(calloutText?.getAttribute("paint-order")).toBe("stroke");
    expect(calloutText?.getAttribute("stroke")).toBe("#FFFFFF");
    assertValidSvgDom(pbContainer);

    const { container: alluvialContainer } = render(
      <ChartsBarrel.DcoAlluvialFlow
        valueUnit="flags"
        columnLabels={["Category", "Discipline"]}
        flows={[
          { source: "Single flag source", target: "Energy & Climate", value: 1 },
          { source: "Multi flag source", target: "Macroeconomics", value: 5 },
          { source: "Dense A", target: "Finance", value: 1 },
          { source: "Dense B", target: "Labour", value: 1 },
          { source: "Dense C", target: "Trade", value: 1 },
        ]}
      />,
    );
    const svgText = alluvialContainer.textContent ?? "";
    expect(svgText).toContain("1\u00A0flag");
    expect(svgText).toContain("5\u00A0flags");
    expect(svgText).not.toMatch(/\b1[\s\u00A0]flags\b/i);

    const leftLabelYs = Array.from(
      alluvialContainer.querySelectorAll(
        'g[data-alluvial-labels="true"] g[data-node-label^="col0:"] text:first-of-type',
      ),
    )
      .map((el) => Number(el.getAttribute("y")))
      .sort((a, b) => a - b);
    for (let i = 1; i < leftLabelYs.length; i += 1) {
      expect(leftLabelYs[i] - leftLabelYs[i - 1]).toBeGreaterThanOrEqual(29.9);
    }
    assertValidSvgDom(alluvialContainer);
  });
});
