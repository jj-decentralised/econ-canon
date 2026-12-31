import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { EM_DASH, UNICODE_MINUS } from "@/lib/format";
import type {
  AuditStatus,
  ReplicationChartSpec,
  ReplicationVerdict,
} from "@/lib/types";
import { DcoBarChart } from "../charts/DcoBarChart";
import { DcoLineChart } from "../charts/DcoLineChart";
import { DcoLollipopChart } from "../charts/DcoLollipopChart";
import { DcoMonogram } from "../charts/DcoMonogram";
import { DcoPlate } from "../charts/DcoPlate";
import { DcoScatterChart } from "../charts/DcoScatterChart";
import { DcoSlopegraph } from "../charts/DcoSlopegraph";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  TONE_TOKENS,
  WatercolourDefs,
  auditStatusToTone,
  computeLogTicks,
  computeNiceTicks,
  extractIsolatedPoints,
  formatAxisTickNumber,
  getTickDecimals,
  normaliseLinearRatio,
  parseTemporalX,
  r1,
  replicationSpecToLineProps,
  seriesRoleToTone,
  severityToTone,
  solveLabelCollisions,
  splitAreaPathsByNulls,
  splitPathByNulls,
  truncateLabel,
  useWatercolourIds,
  verdictToTone,
  type WatercolourTone,
} from "../charts/watercolour";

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

describe("Suite 1 — r1, palette tokens, domain tone mappers & helpers", () => {
  it("rounds finite values cleanly to 1 decimal, normalises -0, and guards non-finite & extreme magnitudes", () => {
    expect(r1(12.34)).toBe(12.3);
    expect(r1(12.36)).toBe(12.4);
    expect(r1(-12.36)).toBe(-12.4);
    expect(Object.is(r1(-0), 0)).toBe(true);
    expect(Object.is(r1(-0.04), 0)).toBe(true);
    expect(Object.is(r1(-0.05), 0)).toBe(true);
    expect(r1(Number.NaN)).toBe(0);
    expect(r1(Number.POSITIVE_INFINITY)).toBe(0);
    expect(r1(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(Number.isFinite(r1(Number.MAX_VALUE))).toBe(true);
    expect(Number.isFinite(r1(-Number.MAX_VALUE))).toBe(true);

    for (const sample of [-99.96, -1.05, 0, 0.14, 15.75, 420.333]) {
      expect(r1(r1(sample))).toBe(r1(sample));
    }
  });

  it("maps every ReplicationVerdict, AuditStatus, FlagSeverity, and series role exhaustively", () => {
    const verdictExpectations: readonly [ReplicationVerdict, string][] = [
      ["Confirmed", "sage"],
      ["Partially Confirmed / Attenuated", "peach"],
      ["Regime Shifted / Evolved", "peach"],
      ["Refuted / Reversed", "rose"],
      ["Data Revised / Method Contested", "peach"],
    ];
    for (const [verdict, expected] of verdictExpectations) {
      expect(verdictToTone(verdict)).toBe(expected);
    }

    const auditExpectations: readonly [AuditStatus, string][] = [
      ["Retracted / Major Data Error", "rose"],
      ["Changes Needed / Contested", "peach"],
      ["Regime Shifted / Method Flags", "slate"],
      ["Verified / Low Risk", "stone"],
    ];
    for (const [status, expected] of auditExpectations) {
      expect(auditStatusToTone(status)).toBe(expected);
    }

    expect(severityToTone("CRITICAL")).toBe("rose");
    expect(severityToTone("HIGH")).toBe("peach");
    expect(severityToTone("MEDIUM")).toBe("peach");
    expect(severityToTone("LOW")).toBe("slate");
    expect(severityToTone("INFO")).toBe("slate");

    expect(seriesRoleToTone("focal", "rose")).toBe("rose");
    expect(seriesRoleToTone("baseline", "rose")).toBe("stone");
    expect(seriesRoleToTone("context")).toBe("stone");
    expect(seriesRoleToTone("threshold")).toBe("rose");

    expect(DCO_PALETTE.canvas).toBe("#FFFFFF");
    expect(TONE_TOKENS.sage.wash).toBe("#A5C8AE");
    expect(TONE_TOKENS.rose.ink).toBe("#8A3A47");
    expect(TONE_TOKENS.peach.wash).toBe("#EDB18E");
    expect(TONE_TOKENS.slate.ink).toBe("#2F4858");
    expect(TONE_TOKENS.stone.wash).toBe("#D4D1C8");
  });

  it("parses temporal strings deterministically and truncates Unicode strings without breaking surrogate pairs", () => {
    expect(parseTemporalX("1984")).toBe(1984);
    expect(parseTemporalX("2025-Q1")).toBe(2025);
    expect(parseTemporalX("2025-Q4")).toBe(2025.75);
    expect(parseTemporalX("2026-07")).toBeCloseTo(2026.5, 6);
    expect(parseTemporalX("2020-01-01")).toBe(2020);
    expect(parseTemporalX("2020-02-30")).toBeNull();
    expect(parseTemporalX("Pre-1980")).toBeNull();

    expect(truncateLabel("Short", 10)).toBe("Short");
    expect(truncateLabel("Phillips curve slope", 10)).toBe("Phillips\u2026");
    // Ensure astral code points are never split into lone surrogates.
    const astral = "A\u{1D4FD}B\u{1D4FD}C";
    const truncated = truncateLabel(astral, 3);
    expect(Array.from(truncated)).toHaveLength(3);
    expect(truncated.endsWith("\u2026")).toBe(true);

    // Fractional (0, 1), NaN, Infinity, zero, negative, and lone surrogate guards.
    expect(truncateLabel("Hello", 0.5)).toBe("");
    expect(truncateLabel("Phillips curve slope", 0.99)).toBe("");
    expect(truncateLabel("Hello", Number.NaN)).toBe("");
    expect(truncateLabel("", Number.NaN)).toBe("");
    expect(truncateLabel("Hello", Number.POSITIVE_INFINITY)).toBe("Hello");
    expect(truncateLabel("Hello", Number.NEGATIVE_INFINITY)).toBe("");
    expect(truncateLabel("Hello", 0)).toBe("");
    expect(truncateLabel("Hello", -1)).toBe("");
    expect(truncateLabel("Hello", 1)).toBe("\u2026");
    const loneSurrogateOut = truncateLabel("\uD800abcd", 3);
    expect(loneSurrogateOut.toWellFormed()).toBe(loneSurrogateOut);
    expect(Array.from(loneSurrogateOut)).toHaveLength(3);
  });

  it("formats tiny/extreme axis ticks concisely and guards WatercolourDefs & replicationSpecToLineProps on malformed inputs", () => {
    expect(getTickDecimals([1e-7, 2.5e-7, 5e-7])).toBe(8);
    expect(formatAxisTickNumber(0, 6)).toBe("0");
    expect(formatAxisTickNumber(1e-6, 6)).toBe(`1e${UNICODE_MINUS}6`);
    expect(formatAxisTickNumber(-2.5e-7, 8)).toBe(
      `${UNICODE_MINUS}2.5e${UNICODE_MINUS}7`,
    );
    expect(formatAxisTickNumber(1e12, 0)).toBe("1e+12");
    expect(formatAxisTickNumber(Number.NaN, 2)).toBe(EM_DASH);

    function DefsHarness() {
      const ids = useWatercolourIds();
      return (
        <svg>
          <WatercolourDefs
            ids={ids}
            tones={["sage", "bogus" as unknown as WatercolourTone]}
          />
        </svg>
      );
    }
    const { container } = render(<DefsHarness />);
    const turbulences = container.querySelectorAll("feTurbulence");
    expect(turbulences).toHaveLength(1);
    expect(turbulences[0].getAttribute("seed")).not.toBe("NaN");
    expect(Number.isFinite(Number(turbulences[0].getAttribute("seed")))).toBe(true);

    // Partial runtime payload without optional arrays and with null entries must never throw.
    const partialSpec = {
      archetype: "line",
      x_label: "Year",
      y_label: "Rate",
      y_unit: "%",
      zero_baseline: false,
      series: [
        null,
        { id: "s1", label: "S1", role: "focal" },
        {
          id: "s2",
          label: "S2",
          role: "context",
          points: [null, { x: "2020", y: 1.5 }],
        },
      ],
      regime_markers: [null, { x: "2020", label: "Shock" }],
      callouts: [null],
    } as unknown as ReplicationChartSpec;
    const adapted = replicationSpecToLineProps(partialSpec);
    expect(adapted.series).toHaveLength(2);
    expect(adapted.series[0].points).toEqual([]);
    expect(adapted.series[1].points).toEqual([{ x: "2020", y: 1.5 }]);
    expect(adapted.regimeMarkers).toEqual([{ x: "2020", label: "Shock" }]);
    expect(adapted.callouts).toEqual([]);
    expect(adapted.originalWindowBand).toBeNull();
  });

  it("normalises linear ratios without overflowing on extreme IEEE-754 spans", () => {
    expect(normaliseLinearRatio(50, 0, 100)).toBe(0.5);
    expect(normaliseLinearRatio(5, 5, 5)).toBe(0.5);
    expect(normaliseLinearRatio(Number.NaN, 0, 100)).toBe(0);
    expect(normaliseLinearRatio(10, Number.NEGATIVE_INFINITY, 100)).toBe(0);
    expect(normaliseLinearRatio(-1e308, -1e308, 1e308)).toBe(0);
    expect(normaliseLinearRatio(0, -1e308, 1e308)).toBe(0.5);
    expect(normaliseLinearRatio(1e308, -1e308, 1e308)).toBe(1);
    expect(
      normaliseLinearRatio(
        -Number.MAX_VALUE,
        -Number.MAX_VALUE,
        Number.MAX_VALUE,
      ),
    ).toBe(0);
    expect(
      normaliseLinearRatio(0, -Number.MAX_VALUE, Number.MAX_VALUE),
    ).toBe(0.5);
    expect(
      normaliseLinearRatio(
        Number.MAX_VALUE,
        -Number.MAX_VALUE,
        Number.MAX_VALUE,
      ),
    ).toBe(1);
    expect(normaliseLinearRatio(1e308, -1e308, 0)).toBe(2);
  });

  it("formats adjacent ticks distinctly across narrow decimal, basis-point, scientific, and extreme log domains", () => {
    const linearDomains: readonly [number, number, boolean][] = [
      [0.0001, 0.0002, false],
      [0, 0.0002, true],
      [0.0001, 0.00012, false],
      [1.00001, 1.00005, false],
      [1e9, 1.0004e9, false],
      [1e12, 1.0002e12, false],
      [1e-7, 1.0002e-7, false],
      [-1.0002e-7, -1e-7, false],
      [1.0001e308, 1.0002e308, false],
    ];

    for (const [lo, hi, forceZero] of linearDomains) {
      const ticks = computeNiceTicks(lo, hi, 5, forceZero);
      const dec = getTickDecimals(ticks);
      const labels = ticks.map((t) => formatAxisTickNumber(t, dec));
      expect(new Set(labels).size, `Colliding ticks for [${lo}, ${hi}]: ${labels.join(", ")}`).toBe(
        labels.length,
      );
      for (const lbl of labels) {
        expect(lbl).not.toContain("-");
        expect(lbl).not.toContain("NaN");
      }
    }

    const logExtreme = computeLogTicks(1.0001e308, 1.0002e308);
    const logExtremeLabels = logExtreme.map((t) =>
      formatAxisTickNumber(t, getTickDecimals(logExtreme)),
    );
    expect(new Set(logExtremeLabels).size).toBe(logExtremeLabels.length);
    expect(logExtremeLabels).toContain("1.0002e+308");

    // Non-terminating extreme values keep concise Unicode formatting without ASCII hyphen.
    expect(formatAxisTickNumber(Number.MAX_VALUE, 0)).toBe("1.797693e+308");
    expect(formatAxisTickNumber(-Number.MAX_VALUE, 0)).toBe(
      `${UNICODE_MINUS}1.797693e+308`,
    );
    expect(formatAxisTickNumber(Number.MIN_VALUE, 0)).toBe(
      `5e${UNICODE_MINUS}324`,
    );
    expect(formatAxisTickNumber(-0, 6)).toBe("0");

    // Deterministic 2,000-domain multi-scale distinctness sweep.
    let state = 0x5eed1234;
    const nextRand = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 0x100000000;
    };
    for (let i = 0; i < 2000; i += 1) {
      const exp = Math.floor(nextRand() * 24) - 10; // 1e-10 .. 1e13
      const base = (1 + nextRand() * 8.9) * Number(`1e${exp}`);
      const relSpan = Number(`1e${-Math.floor(nextRand() * 5) - 1}`) * (0.2 + nextRand() * 4);
      const sign = nextRand() < 0.25 ? -1 : 1;
      const lo = sign * base;
      const hi = lo + base * relSpan;
      const forceZero = i % 7 === 0;
      const ticks = computeNiceTicks(lo, hi, 5, forceZero);
      const dec = getTickDecimals(ticks);
      const labels = ticks.map((t) => formatAxisTickNumber(t, dec));
      expect(
        new Set(labels).size,
        `Trial ${i} [${lo}, ${hi}] ticks=${ticks.join(",")} labels=${labels.join(",")}`,
      ).toBe(labels.length);
      for (const lbl of labels) {
        expect(lbl).not.toContain("-");
        expect(lbl).not.toContain("NaN");
      }
    }
  });
});

describe("Suite 2 — solveLabelCollisions (box-constrained PAVA + tenth-grid lock)", () => {
  it("leaves uncollided labels untouched within bounds", () => {
    const res = solveLabelCollisions(
      [
        { id: "a", y: 20 },
        { id: "b", y: 80 },
        { id: "c", y: 150 },
      ],
      18,
      0,
      200,
    );
    expect(res.get("a")).toBe(20);
    expect(res.get("b")).toBe(80);
    expect(res.get("c")).toBe(150);
  });

  it("resolves a 5-label tie with exact separation both raw and after r1() while staying inside [minY, maxY]", () => {
    const items = ["s1", "s2", "s3", "s4", "s5"].map((id) => ({ id, y: 100 }));
    const res = solveLabelCollisions(items, 16, 10, 200);
    const ys = items.map((it) => res.get(it.id)!);

    for (let i = 0; i < ys.length; i += 1) {
      expect(ys[i]).toBeGreaterThanOrEqual(10);
      expect(ys[i]).toBeLessThanOrEqual(200);
      if (i > 0) {
        expect(ys[i] - ys[i - 1]).toBeGreaterThanOrEqual(16 - 1e-9);
        expect(r1(ys[i]) - r1(ys[i - 1])).toBeGreaterThanOrEqual(16 - 1e-9);
      }
    }
    // Centered around 100: [68, 84, 100, 116, 132]
    expect(ys[2]).toBeCloseTo(100, 1);
  });

  it("prevents r1() rounding contraction (16.0 -> 15.9) on tenth-grid layouts", () => {
    const res = solveLabelCollisions(
      [
        { id: "a", y: 10.05 },
        { id: "b", y: 10.05 },
        { id: "c", y: 10.05 },
      ],
      16,
      0,
      200,
    );
    const a = res.get("a")!;
    const b = res.get("b")!;
    const c = res.get("c")!;
    expect(r1(b) - r1(a)).toBeGreaterThanOrEqual(16 - 1e-9);
    expect(r1(c) - r1(b)).toBeGreaterThanOrEqual(16 - 1e-9);
  });

  it("handles exact tight fit, boundary crushes, out-of-bounds ordering, overcrowding, duplicates, and degenerate bounds", () => {
    // Exact tight fit: 5 labels * 20 gap = 80 span on [10, 90]
    const tight = solveLabelCollisions(
      [
        { id: "1", y: 50 },
        { id: "2", y: 50 },
        { id: "3", y: 50 },
        { id: "4", y: 50 },
        { id: "5", y: 50 },
      ],
      20,
      10,
      90,
    );
    expect([1, 2, 3, 4, 5].map((k) => tight.get(String(k)))).toEqual([
      10, 30, 50, 70, 90,
    ]);

    // Out-of-bounds items preserve relative order before clamping
    const oob = solveLabelCollisions(
      [
        { id: "farTop", y: -50 },
        { id: "nearTop", y: -10 },
        { id: "nearBot", y: 240 },
        { id: "farBot", y: 290 },
      ],
      18,
      10,
      200,
    );
    expect(oob.get("farTop")!).toBeLessThan(oob.get("nearTop")!);
    expect(oob.get("nearBot")!).toBeLessThan(oob.get("farBot")!);
    expect(oob.get("farTop")!).toBeGreaterThanOrEqual(10);
    expect(oob.get("farBot")!).toBeLessThanOrEqual(200);

    // Overcrowded: 6 labels need 100px gap inside [0, 50] -> evenly spread [0, 10, 20, 30, 40, 50]
    const crowded = solveLabelCollisions(
      Array.from({ length: 6 }, (_, i) => ({ id: `k${i}`, y: 25 })),
      20,
      0,
      50,
    );
    expect(crowded.get("k0")).toBe(0);
    expect(crowded.get("k5")).toBe(50);

    // Duplicate IDs deduplicated before solving (no phantom gap)
    const dup = solveLabelCollisions(
      [
        { id: "x", y: 10 },
        { id: "y", y: 30 },
        { id: "x", y: 30 },
      ],
      16,
      0,
      100,
    );
    expect(dup.size).toBe(2);
    expect(Math.abs(dup.get("x")! - dup.get("y")!)).toBeGreaterThanOrEqual(16 - 1e-9);

    // Empty, single, swapped bounds, minGap <= 0, non-finite y
    expect(solveLabelCollisions([], 16, 0, 100).size).toBe(0);
    expect(solveLabelCollisions([{ id: "solo", y: -5 }], 16, 100, 10).get("solo")).toBe(10);
    const zeroGap = solveLabelCollisions(
      [
        { id: "a", y: Number.NaN },
        { id: "b", y: Number.POSITIVE_INFINITY },
        { id: "c", y: Number.NEGATIVE_INFINITY },
      ],
      -5,
      10,
      90,
    );
    expect(zeroGap.get("c")).toBe(10);
    expect(zeroGap.get("a")).toBe(50);
    expect(zeroGap.get("b")).toBe(90);

    // Strict [low, high] containment on float-drifted near-tenth boundaries (0.1 + 0.2)
    const driftLow = 0.1 + 0.2;
    const driftHigh = 100 - 5e-11;
    const drifted = solveLabelCollisions(
      [
        { id: "bottom", y: -10 },
        { id: "top", y: 200 },
      ],
      16,
      driftLow,
      driftHigh,
    );
    expect(drifted.get("bottom")!).toBeGreaterThanOrEqual(driftLow);
    expect(drifted.get("top")!).toBeLessThanOrEqual(driftHigh);
    expect(drifted.get("top")! - drifted.get("bottom")!).toBeGreaterThanOrEqual(
      16 - 1e-9,
    );
  });
});

describe("Suite 3 — splitPathByNulls, extractIsolatedPoints & splitAreaPathsByNulls", () => {
  it("partitions multi-point runs cleanly without bridging across nulls or non-finite values", () => {
    const continuous = [
      { x: 0, y: 10 },
      { x: 10, y: 20 },
      { x: 20, y: 15 },
    ];
    expect(splitPathByNulls(continuous)).toEqual(["M 0 10 L 10 20 L 20 15"]);
    expect(extractIsolatedPoints(continuous)).toEqual([]);

    const split = [
      { x: 0, y: null },
      { x: 10, y: 20 },
      { x: 20, y: 30 },
      { x: 30, y: null },
      { x: 40, y: null },
      { x: 50, y: 40 },
      { x: 60, y: Number.NaN },
      { x: 70, y: 50 },
      { x: 80, y: 60 },
      { x: Number.POSITIVE_INFINITY, y: 70 },
    ];
    expect(splitPathByNulls(split)).toEqual([
      "M 10 20 L 20 30",
      "M 70 50 L 80 60",
    ]);
    expect(extractIsolatedPoints(split)).toEqual([{ x: 50, y: 40, index: 5 }]);

    expect(splitAreaPathsByNulls(split, 100)).toEqual([
      "M 10 100 L 10 20 L 20 30 L 20 100 Z",
      "M 70 100 L 70 50 L 80 60 L 80 100 Z",
    ]);

    expect(splitPathByNulls([])).toEqual([]);
    expect(
      splitPathByNulls([
        { x: 0, y: null },
        { x: 1, y: null },
      ]),
    ).toEqual([]);

    // Zero-height (flat along baseline) and zero-width (duplicate X) runs are omitted.
    expect(
      splitAreaPathsByNulls(
        [
          { x: 10, y: 100 },
          { x: 20, y: 100 },
          { x: 30, y: null },
          { x: 40, y: 20 },
        ],
        100,
      ),
    ).toEqual([]);
    expect(
      splitAreaPathsByNulls(
        [
          { x: 50, y: 20 },
          { x: 50, y: 60 },
        ],
        100,
      ),
    ).toEqual([]);
    expect(splitAreaPathsByNulls(continuous, Number.NaN)).toEqual([]);
    expect(splitAreaPathsByNulls(continuous, Number.POSITIVE_INFINITY)).toEqual([]);
  });
});

describe("Suite 4 — computeNiceTicks & computeLogTicks", () => {
  it("generates clean monotonic covering linear ticks without float noise or -0", () => {
    expect(computeNiceTicks(0, 100, 5, false)).toEqual([0, 25, 50, 75, 100]);

    const negPos = computeNiceTicks(-2.3, 6.8, 5, false);
    expect(negPos[0]).toBeLessThanOrEqual(-2.3);
    expect(negPos[negPos.length - 1]).toBeGreaterThanOrEqual(6.8);
    expect(negPos).toContain(0);

    const frac = computeNiceTicks(0.1, 0.3, 5, false);
    for (const t of frac) {
      expect(String(t)).not.toMatch(/0000000/);
      expect(Object.is(t, -0)).toBe(false);
    }
    expect(frac[0]).toBeLessThanOrEqual(0.1);
    expect(frac[frac.length - 1]).toBeGreaterThanOrEqual(0.3);

    // Strict forceZero anchoring
    const posZero = computeNiceTicks(85, 95, 5, true);
    expect(posZero[0]).toBe(0);
    expect(posZero[posZero.length - 1]).toBeGreaterThanOrEqual(95);

    const negZero = computeNiceTicks(-95, -85, 5, true);
    expect(negZero[negZero.length - 1]).toBe(0);
    expect(negZero[0]).toBeLessThanOrEqual(-95);

    // Flat, swapped, and non-finite domains
    expect(computeNiceTicks(0, 0).length).toBeGreaterThanOrEqual(2);
    const flatPos = computeNiceTicks(42, 42, 5, false);
    expect(flatPos[0]).toBeLessThan(42);
    expect(flatPos[flatPos.length - 1]).toBeGreaterThan(42);
    const flatNeg = computeNiceTicks(-7, -7, 5, false);
    expect(flatNeg[0]).toBeLessThan(-7);
    expect(flatNeg[flatNeg.length - 1]).toBeGreaterThan(-7);

    expect(computeNiceTicks(100, 20, 5, false)).toEqual(
      computeNiceTicks(20, 100, 5, false),
    );
    expect(computeNiceTicks(Number.NaN, Number.POSITIVE_INFINITY)).toEqual([
      0, 0.25, 0.5, 0.75, 1,
    ]);

    // Near-flat IEEE-754 drift, high-magnitude close spans, and extreme overflow bounds.
    const nearFlatAndExtreme: readonly [number, number][] = [
      [0.3, 0.1 + 0.2],
      [1000, 1000 + 5e-13],
      [1e21, 1e21 + 1e9],
      [1e21, 1e21 + 1e10],
      [1e-6, 1e-6 + 1e-18],
      [-1e308, 1e308],
      [-Number.MAX_VALUE, Number.MAX_VALUE],
      [Number.MAX_VALUE, Number.MAX_VALUE],
    ];
    for (const [lo, hi] of nearFlatAndExtreme) {
      const ticks = computeNiceTicks(lo, hi, 5, false);
      expect(ticks.length).toBeGreaterThanOrEqual(2);
      expect(ticks[0]).toBeLessThanOrEqual(lo);
      expect(ticks[ticks.length - 1]).toBeGreaterThanOrEqual(hi);
      for (let i = 0; i < ticks.length; i += 1) {
        expect(Number.isFinite(ticks[i])).toBe(true);
        expect(Object.is(ticks[i], -0)).toBe(false);
        if (i > 0) {
          expect(ticks[i]).toBeGreaterThan(ticks[i - 1]);
        }
      }
    }
  });

  it("generates accurate logarithmic ticks across sub-decade, multi-decade, flat, wide, extreme, and invalid inputs", () => {
    expect(computeLogTicks(0.01, 1000)).toEqual([0.01, 0.1, 1, 10, 100, 1000]);
    expect(computeLogTicks(10, 50)).toEqual([10, 20, 50]);
    expect(computeLogTicks(100, 100)).toEqual([10, 100, 1000]);

    const wide = computeLogTicks(1e-4, 1e8);
    expect(wide[0]).toBeLessThanOrEqual(1e-4);
    expect(wide[wide.length - 1]).toBeGreaterThanOrEqual(1e8);
    expect(wide.length).toBeLessThanOrEqual(8);

    expect(computeLogTicks(-5, 0)).toEqual([1, 10]);

    // Strict sub-decade coverage without slack drift
    const subDrift = computeLogTicks(2 - 1e-12, 5 + 1e-12);
    expect(subDrift[0]).toBeLessThanOrEqual(2 - 1e-12);
    expect(subDrift[subDrift.length - 1]).toBeGreaterThanOrEqual(5 + 1e-12);

    // Exact decimal powers (zero 10 ** 26 IEEE-754 drift)
    expect(computeLogTicks(1e24, 1e27).map(String)).toEqual([
      "1e+24",
      "1e+25",
      "1e+26",
      "1e+27",
    ]);

    // Extreme upper IEEE-754 range never collapses to length 1 or Infinity
    for (const [lo, hi] of [
      [1e301, 1e302],
      [Number.MAX_VALUE, Number.MAX_VALUE],
    ] as const) {
      const ticks = computeLogTicks(lo, hi);
      expect(ticks.length).toBeGreaterThanOrEqual(2);
      expect(ticks[0]).toBeLessThanOrEqual(lo);
      expect(ticks[ticks.length - 1]).toBeGreaterThanOrEqual(hi);
      for (let i = 0; i < ticks.length; i += 1) {
        expect(Number.isFinite(ticks[i])).toBe(true);
        if (i > 0) expect(ticks[i]).toBeGreaterThan(ticks[i - 1]);
      }
    }
  });
});

describe("Suite 5 — useId() multi-chart sibling SVG ID uniqueness", () => {
  it("produces strictly unique <defs> IDs across sibling charts and resolves every url(#...) locally", () => {
    const { container } = render(
      <div>
        <DcoBarChart
          variant="hbar"
          ariaTitle="First bar chart"
          data={[
            { id: "a", label: "Growth", value: 42, tone: "sage" },
            { id: "b", label: "Inflation", value: 28, tone: "peach" },
          ]}
        />
        <DcoLineChart
          ariaTitle="Sibling line chart"
          showAreaWash
          series={[
            {
              id: "s1",
              label: "US CPI",
              role: "focal",
              points: [
                { x: "2020", y: 1.4 },
                { x: "2022", y: 8.0 },
                { x: "2024", y: 2.9 },
              ],
            },
          ]}
        />
        <DcoBarChart
          variant="vbar"
          ariaTitle="Second bar chart"
          data={[
            { id: "c", label: "Trade", value: 19, tone: "rose" },
            { id: "d", label: "Labour", value: 31, tone: "slate" },
          ]}
        />
        <DcoScatterChart
          ariaTitle="Sibling scatter chart"
          points={[
            { id: "p1", label: "Paper A", x: 10, y: 20, tone: "stone" },
            { id: "p2", label: "Paper B", x: 30, y: 40, tone: "rose", focal: true },
          ]}
        />
      </div>,
    );

    const svgs = Array.from(container.querySelectorAll("svg"));
    expect(svgs.length).toBe(4);

    const allDefsIds: string[] = [];
    for (const svg of svgs) {
      const localIds = new Set<string>();
      const defsNodes = svg.querySelectorAll("defs [id]");
      expect(defsNodes.length).toBeGreaterThan(0);

      for (const node of defsNodes) {
        const id = node.getAttribute("id")!;
        expect(id).toMatch(/^[a-zA-Z][a-zA-Z0-9_-]*$/);
        localIds.add(id);
        allDefsIds.push(id);
      }

      // Every url(#...) reference inside this SVG resolves inside its own SVG.
      const refElements = svg.querySelectorAll(
        "[filter], [marker-end], [marker-start], [clip-path]",
      );
      for (const refEl of refElements) {
        for (const attr of ["filter", "marker-end", "marker-start", "clip-path"]) {
          const val = refEl.getAttribute(attr);
          if (!val) continue;
          const match = /^url\(#([^)]+)\)$/.exec(val);
          expect(match, `Invalid url ref ${attr}="${val}"`).not.toBeNull();
          expect(localIds.has(match![1])).toBe(true);
        }
      }
    }

    expect(new Set(allDefsIds).size).toBe(allDefsIds.length);
    assertValidSvgDom(container);
  });
});

describe("Suite 6 — <DcoPlate> & <DcoMonogram>", () => {
  it("renders museum-placard header, non-overlapping provenance + vector monogram footer, srTable, and empty state", () => {
    const { container, rerender } = render(
      <DcoPlate
        kicker="Flagship replication"
        headline="Sovereign debt thresholds shifted after 2008"
        subtitle="Annual real GDP growth above 90% debt-to-GDP, 1946–2026"
        provenance="IMF Global Debt Database & World Bank WDI, as of 2026-12."
        note="Note – 2026 figures are year to date."
        readout={<span>Latest · 2026: 2.1%</span>}
        srTable={{
          caption: "Mean growth by regime",
          headers: ["Regime", "Growth (%)"],
          rows: [
            ["1946–2009", "2.2"],
            ["2010–2026", "1.9"],
          ],
        }}
      >
        <div data-testid="plate-body">Chart content</div>
      </DcoPlate>,
    );

    expect(screen.getByText("Flagship replication")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", {
        name: "Sovereign debt thresholds shifted after 2008",
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "Data: IMF Global Debt Database & World Bank WDI, as of 2026-12.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Note – 2026 figures are year to date."),
    ).toBeInTheDocument();

    // Non-overlapping provenance & inline vector monogram in separate flex slots
    const footer = container.querySelector('[data-plate-footer="true"]');
    const provSlot = container.querySelector('[data-plate-provenance="true"]');
    const monoSlot = container.querySelector('[data-plate-monogram="true"]');
    expect(footer).not.toBeNull();
    expect(provSlot).not.toBeNull();
    expect(monoSlot).not.toBeNull();
    expect(provSlot?.contains(monoSlot)).toBe(false);
    expect(monoSlot?.querySelector("svg[data-dco-monogram='true']")).not.toBeNull();
    expect(container.querySelectorAll("img")).toHaveLength(0);

    // Accessible screen-reader table fallback
    expect(screen.getByRole("table", { name: "Mean growth by regime" })).toBeInTheDocument();

    // Archival empty state when emptyMessage supplied
    rerender(
      <DcoPlate
        headline="Pending observations"
        provenance="Data: FRED, as of 2026-12."
        emptyMessage="Series temporarily unavailable from upstream source."
      />,
    );
    expect(
      screen.getByText("Series temporarily unavailable from upstream source."),
    ).toBeInTheDocument();
  });

  it("renders decorative and non-decorative DcoMonogram cleanly", () => {
    const { container } = render(
      <div>
        <DcoMonogram height={28} />
        <DcoMonogram height={28} decorative={false} />
      </div>,
    );
    const svgs = container.querySelectorAll("svg[data-dco-monogram='true']");
    expect(svgs).toHaveLength(2);
    expect(svgs[0]).toHaveAttribute("aria-hidden", "true");
    expect(svgs[1]).toHaveAttribute("role", "img");
    expect(svgs[1]).toHaveAttribute("aria-label", "Decentralised.co");
    assertValidSvgDom(container);
  });

  it("normalises empty ariaTitle='' so DcoPlate relies cleanly on aria-labelledby", () => {
    const { container } = render(
      <DcoPlate
        headline="Corpus audit baseline"
        provenance="OpenAlex, as of 2026-12."
        ariaTitle=""
      >
        <div>Body</div>
      </DcoPlate>,
    );
    const fig = container.querySelector('figure[data-dco-plate="true"]')!;
    expect(fig.getAttribute("aria-label")).toBeNull();
    expect(fig.getAttribute("aria-labelledby")).toBeTruthy();
  });
});

describe("Suite 7 — <DcoBarChart> (hbar, vbar, stacked_bar)", () => {
  it("enforces strict zero-baseline proportions geometrically on [85, 90, 95] in both hbar and vbar", () => {
    const sample = [
      { id: "a", label: "Monetary", value: 85, tone: "stone" as const },
      { id: "b", label: "Fiscal", value: 90, tone: "peach" as const },
      { id: "c", label: "Growth", value: 95, tone: "sage" as const },
    ];

    const { container: hContainer } = render(
      <DcoBarChart variant="hbar" ariaTitle="Zero-baseline hbar" data={sample} />,
    );
    const hZero = hContainer.querySelector('[data-zero-baseline="true"]');
    expect(hZero).not.toBeNull();
    const hZeroX = Number(hZero!.getAttribute("x1"));
    const hBar85 = hContainer.querySelector('rect[data-bar-id="a"]')!;
    const hBar95 = hContainer.querySelector('rect[data-bar-id="c"]')!;
    expect(Number(hBar85.getAttribute("x"))).toBeCloseTo(hZeroX, 1);
    const w85 = Number(hBar85.getAttribute("width"));
    const w95 = Number(hBar95.getAttribute("width"));
    expect(Math.abs(w85 / w95 - 85 / 95)).toBeLessThan(0.02);
    expect(hContainer.querySelectorAll("g[filter]").length).toBeLessThanOrEqual(5);
    assertValidSvgDom(hContainer);

    const { container: vContainer } = render(
      <DcoBarChart variant="vbar" ariaTitle="Zero-baseline vbar" data={sample} />,
    );
    const vZero = vContainer.querySelector('[data-zero-baseline="true"]');
    expect(vZero).not.toBeNull();
    const vZeroY = Number(vZero!.getAttribute("y1"));
    const vBar85 = vContainer.querySelector('rect[data-bar-id="a"]')!;
    const vBar95 = vContainer.querySelector('rect[data-bar-id="c"]')!;
    const h85 = Number(vBar85.getAttribute("height"));
    const h95 = Number(vBar95.getAttribute("height"));
    expect(Number(vBar85.getAttribute("y")) + h85).toBeCloseTo(vZeroY, 1);
    expect(Math.abs(h85 / h95 - 85 / 95)).toBeLessThan(0.02);
    expect(vContainer.querySelectorAll("g[filter]").length).toBeLessThanOrEqual(5);
    assertValidSvgDom(vContainer);
  });

  it("handles negative bars with non-negative SVG dimensions, Unicode minus, stacked value/percent & all-zero stacks, and empty state", () => {
    const { container: negContainer } = render(
      <DcoBarChart
        variant="hbar"
        ariaTitle="Signed deltas"
        unit="%"
        data={[
          { id: "neg", label: "Reversed", value: -14.2, tone: "rose" },
          { id: "zero", label: "Unchanged", value: 0, tone: "stone" },
          { id: "pos", label: "Confirmed", value: 22.5, tone: "sage" },
        ]}
      />,
    );
    const negLabel = negContainer.querySelector('[data-direct-value="neg"]');
    expect(negLabel?.textContent).toContain(UNICODE_MINUS);
    expect(negLabel?.textContent).not.toContain("-");
    assertValidSvgDom(negContainer);

    const stackedRows = [
      {
        id: "macro",
        label: "Macroeconomics",
        segments: [
          { key: "clean", label: "Verified", value: 70, tone: "stone" as const },
          { key: "changes", label: "Changes needed", value: 20, tone: "peach" as const },
          { key: "crit", label: "Retracted", value: 10, tone: "rose" as const },
        ],
      },
      {
        id: "zeroRow",
        label: "Zero Row",
        segments: [
          { key: "clean", label: "Verified", value: 0, tone: "stone" as const },
          { key: "changes", label: "Changes needed", value: 0, tone: "peach" as const },
          { key: "crit", label: "Retracted", value: 0, tone: "rose" as const },
        ],
      },
    ];

    const { container: pctContainer } = render(
      <DcoBarChart
        variant="stacked_bar"
        stackMode="percent"
        ariaTitle="Audit share by discipline"
        stackedData={stackedRows}
      />,
    );
    expect(pctContainer.querySelector("svg")).toHaveAttribute("role", "img");
    expect(pctContainer.querySelectorAll("g[filter]").length).toBeLessThanOrEqual(5);
    assertValidSvgDom(pctContainer);

    const { container: valVertContainer } = render(
      <DcoBarChart
        variant="stacked_bar"
        stackOrientation="vertical"
        stackMode="value"
        ariaTitle="Audit counts vertical"
        stackedData={stackedRows}
      />,
    );
    assertValidSvgDom(valVertContainer);

    const { container: emptyContainer } = render(
      <DcoBarChart variant="hbar" data={[]} emptyMessage="No bars to display." />,
    );
    expect(screen.getByText("No bars to display.")).toBeInTheDocument();
    expect(emptyContainer.querySelector("svg")).toBeNull();
  });

  it("excludes post-r1 zero-area bars from filtered wash groups, deduplicates vertical y-tick units, handles 18 wrapped vertical stack keys, and formats fractional totals", () => {
    const extremeData = [
      { id: "tiny", label: "Tiny", value: 1, tone: "rose" as const },
      { id: "huge", label: "Huge", value: 100000, tone: "stone" as const },
    ];
    const extremeStacked = [
      {
        id: "r1",
        label: "Row 1",
        segments: [
          { key: "tiny", label: "Tiny", value: 1, tone: "rose" as const },
          { key: "huge", label: "Huge", value: 100000, tone: "stone" as const },
        ],
      },
    ];

    const assertNoZeroAreaFilteredRects = (root: HTMLElement) => {
      const filteredGroups = root.querySelectorAll("g[filter]");
      for (const grp of filteredGroups) {
        const rects = grp.querySelectorAll("rect");
        for (const rect of rects) {
          expect(Number(rect.getAttribute("width"))).toBeGreaterThan(0);
          expect(Number(rect.getAttribute("height"))).toBeGreaterThan(0);
        }
      }
      assertValidSvgDom(root);
    };

    assertNoZeroAreaFilteredRects(
      render(<DcoBarChart variant="hbar" data={extremeData} />).container,
    );
    assertNoZeroAreaFilteredRects(
      render(<DcoBarChart variant="vbar" data={extremeData} />).container,
    );
    assertNoZeroAreaFilteredRects(
      render(
        <DcoBarChart
          variant="stacked_bar"
          stackOrientation="horizontal"
          stackMode="value"
          stackedData={extremeStacked}
        />,
      ).container,
    );
    assertNoZeroAreaFilteredRects(
      render(
        <DcoBarChart
          variant="stacked_bar"
          stackOrientation="vertical"
          stackMode="percent"
          stackedData={extremeStacked}
        />,
      ).container,
    );

    // vbar & vertical stacked_bar must NOT repeat multi-char unit on y-axis ticks.
    const { container: vbarUnit } = render(
      <DcoBarChart
        variant="vbar"
        showDirectLabels={false}
        unit="papers"
        data={[
          { id: "a", label: "1990s", value: 400, tone: "stone" },
          { id: "b", label: "2000s", value: 1000, tone: "sage" },
        ]}
      />,
    );
    const vbarYTicks = Array.from(
      vbarUnit.querySelectorAll('text[data-y-tick="true"]'),
    ).map((el) => el.textContent ?? "");
    expect(vbarYTicks.length).toBeGreaterThanOrEqual(2);
    for (const label of vbarYTicks) {
      expect(label).not.toContain("papers");
    }
    expect(vbarUnit.textContent).toContain("papers");

    // 18 wrapped inline key items in vertical stacked_bar expand viewBox & render all segments.
    const manySegments = Array.from({ length: 18 }, (_, idx) => ({
      key: `k${idx}`,
      label: `Category segment number ${idx + 1}`,
      value: 10,
      tone: (idx % 2 === 0 ? "sage" : "slate") as WatercolourTone,
    }));
    const { container: manyVert } = render(
      <DcoBarChart
        variant="stacked_bar"
        stackOrientation="vertical"
        stackMode="value"
        unit="papers"
        stackedData={[{ id: "all", label: "All fields", segments: manySegments }]}
      />,
    );
    const svg = manyVert.querySelector("svg")!;
    const viewBoxParts = svg.getAttribute("viewBox")!.split(/\s+/).map(Number);
    expect(viewBoxParts[3]).toBeGreaterThan(450);
    const renderedSegs = manyVert.querySelectorAll("rect[data-segment-id]");
    expect(renderedSegs).toHaveLength(18);
    for (const seg of renderedSegs) {
      expect(Number(seg.getAttribute("height"))).toBeGreaterThan(0);
    }
    const vertStackYTicks = Array.from(
      manyVert.querySelectorAll('text[data-y-tick="true"]'),
    );
    expect(Number(vertStackYTicks[0].getAttribute("y"))).toBeGreaterThan(
      Number(vertStackYTicks[vertStackYTicks.length - 1].getAttribute("y")),
    );
    for (const tick of vertStackYTicks) {
      expect(tick.textContent).not.toContain("papers");
    }
    assertValidSvgDom(manyVert);

    // Fractional stacked total preserves 1 decimal place (12.5, not 13).
    const { container: fracStack } = render(
      <DcoBarChart
        variant="stacked_bar"
        stackOrientation="horizontal"
        stackMode="value"
        stackedData={[
          {
            id: "f1",
            label: "Fractional row",
            segments: [
              { key: "a", label: "Part A", value: 7.2, tone: "sage" },
              { key: "b", label: "Part B", value: 5.3, tone: "peach" },
            ],
          },
        ]}
      />,
    );
    expect(fracStack.textContent).toContain("12.5");
  });

  it("renders distinct fine-decimal ticks, accurate stacked value-mode inside labels, and overflow-safe ±1e308 / ±MAX_VALUE bars", () => {
    // 1. Distinct ticks on [0, 0.0002] vbar (zero duplicate "0.0002")
    const { container: fineVbar } = render(
      <DcoBarChart
        variant="vbar"
        showDirectLabels={false}
        data={[
          { id: "a", label: "Low", value: 0.0001, tone: "stone" },
          { id: "b", label: "High", value: 0.0002, tone: "sage" },
        ]}
      />,
    );
    const fineVbarTicks = Array.from(
      fineVbar.querySelectorAll('text[data-y-tick="true"]'),
    ).map((el) => el.textContent ?? "");
    expect(fineVbarTicks.length).toBeGreaterThanOrEqual(4);
    expect(new Set(fineVbarTicks).size).toBe(fineVbarTicks.length);
    assertValidSvgDom(fineVbar);

    // 2. stacked_bar value-mode inside-segment labels on [0.25, 0.35] (decimals={2}) & [1e9, 5e9]
    const fracRows = [
      {
        id: "r1",
        label: "Fractional share",
        segments: [
          { key: "a", label: "Part A", value: 0.25, tone: "sage" as const },
          { key: "b", label: "Part B", value: 0.35, tone: "peach" as const },
        ],
      },
    ];
    for (const orientation of ["horizontal", "vertical"] as const) {
      const { container } = render(
        <DcoBarChart
          variant="stacked_bar"
          stackOrientation={orientation}
          stackMode="value"
          decimals={2}
          stackedData={fracRows}
        />,
      );
      const insideTexts = Array.from(
        container.querySelectorAll('g[data-contour-layer="true"] text'),
      ).map((el) => el.textContent ?? "");
      expect(insideTexts).toEqual(["0.25", "0.35"]);
      expect(insideTexts).not.toContain("0");
      assertValidSvgDom(container);
    }

    const hugeRows = [
      {
        id: "h1",
        label: "Billions",
        segments: [
          { key: "a", label: "Tier 1", value: 1e9, tone: "slate" as const },
          { key: "b", label: "Tier 2", value: 5e9, tone: "sage" as const },
        ],
      },
    ];
    for (const orientation of ["horizontal", "vertical"] as const) {
      const { container } = render(
        <DcoBarChart
          variant="stacked_bar"
          stackOrientation={orientation}
          stackMode="value"
          stackedData={hugeRows}
        />,
      );
      const insideTexts = Array.from(
        container.querySelectorAll('g[data-contour-layer="true"] text'),
      ).map((el) => el.textContent ?? "");
      expect(insideTexts).toEqual(["1e+9", "5e+9"]);
      assertValidSvgDom(container);
    }

    // 3. Overflow-safe [-1e308, 1e308] vbar and [-MAX_VALUE, MAX_VALUE] hbar
    const { container: extremeVbar } = render(
      <DcoBarChart
        variant="vbar"
        data={[
          { id: "lo", label: "Min", value: -1e308, tone: "rose" },
          { id: "hi", label: "Max", value: 1e308, tone: "sage" },
        ]}
      />,
    );
    const vLo = extremeVbar.querySelector('rect[data-bar-id="lo"]')!;
    const vHi = extremeVbar.querySelector('rect[data-bar-id="hi"]')!;
    expect(Number(vLo.getAttribute("height"))).toBeGreaterThan(50);
    expect(Number(vHi.getAttribute("height"))).toBeGreaterThan(50);
    expect(Number(vHi.getAttribute("y"))).toBeGreaterThanOrEqual(40);
    assertValidSvgDom(extremeVbar);

    const { container: extremeHbar } = render(
      <DcoBarChart
        variant="hbar"
        data={[
          { id: "lo", label: "Min", value: -Number.MAX_VALUE, tone: "rose" },
          { id: "hi", label: "Max", value: Number.MAX_VALUE, tone: "sage" },
        ]}
      />,
    );
    const hLo = extremeHbar.querySelector('rect[data-bar-id="lo"]')!;
    const hHi = extremeHbar.querySelector('rect[data-bar-id="hi"]')!;
    expect(Number(hLo.getAttribute("width"))).toBeGreaterThan(50);
    expect(Number(hHi.getAttribute("width"))).toBeGreaterThan(50);
    assertValidSvgDom(extremeHbar);
  });
});

describe("Suite 8 — <DcoLineChart>", () => {
  it("splits paths across null gaps, renders isolated points, shaded original window, regime markers, callouts, and collision-free direct labels", () => {
    const spec: ReplicationChartSpec = {
      archetype: "line",
      x_label: "Year",
      y_label: "Slope",
      y_unit: "%",
      zero_baseline: false,
      original_window_band: ["1965", "1985"],
      regime_markers: [{ x: "1984", label: "Great Moderation" }],
      callouts: [
        {
          x: "2020",
          y: -1.5,
          title: "Post-COVID inflection",
          subtitle: "Supply shock reversal",
        },
      ],
      series: [
        {
          id: "focal",
          label: "Phillips slope",
          role: "focal",
          points: [
            { x: "1960", y: 2.0 },
            { x: "1970", y: 3.1 },
            { x: "1980", y: null },
            { x: "1990", y: 1.5 }, // isolated singleton flanked by nulls
            { x: "2000", y: null },
            { x: "2010", y: -0.4 },
            { x: "2020", y: -1.5 },
          ],
        },
        {
          id: "bench",
          label: "Original paper benchmark",
          role: "baseline",
          points: [
            { x: "1960", y: -1.5 },
            { x: "2020", y: -1.5 },
          ],
        },
        {
          id: "ctx",
          label: "OECD peer median",
          role: "context",
          points: [
            { x: "1960", y: -1.0 },
            { x: "2020", y: -1.5 },
          ],
        },
      ],
    };

    const adapted = replicationSpecToLineProps(spec, "Regime Shifted / Evolved");
    const { container } = render(
      <DcoLineChart
        {...adapted}
        showAreaWash
        headline="Phillips curve slope flattened after 1984"
        provenance="FRED (UNRATE, CPIAUCSL), as of 2026-12."
      />,
    );

    // Focal series has 2 multi-point segments + 1 isolated singleton marker
    const focalPaths = container.querySelectorAll('path[data-series-id="focal"]');
    expect(focalPaths).toHaveLength(2);
    const isolatedDots = container.querySelectorAll(
      'circle[data-isolated-point="true"][data-series-id="focal"]',
    );
    expect(isolatedDots).toHaveLength(1);

    // Shaded original study window band & regime markers & surgical callout dot
    expect(container.querySelector('[data-original-window-band="true"]')).not.toBeNull();
    expect(container.querySelector('[data-regime-markers="true"]')).not.toBeNull();
    expect(container.querySelectorAll('[data-callout-dot="true"]')).toHaveLength(1);

    // 3 series ending at identical y = -1.5 must be vertically separated by >= 18px
    const directLabels = Array.from(
      container.querySelectorAll('text[data-direct-label="true"]'),
    )
      .map((el) => Number(el.getAttribute("y")))
      .sort((a, b) => a - b);
    expect(directLabels).toHaveLength(3);
    expect(directLabels[1] - directLabels[0]).toBeGreaterThanOrEqual(18 - 1e-6);
    expect(directLabels[2] - directLabels[1]).toBeGreaterThanOrEqual(18 - 1e-6);

    // Interactive pointer hover + keyboard stepping updates plate readout bar
    const slot2 = container.querySelector('rect[data-slot-index="2"]')!;
    fireEvent.mouseEnter(slot2);
    const readout = container.querySelector('[data-plate-readout="true"]')!;
    expect(readout.textContent).toContain("1980");
    expect(readout.textContent).toContain(EM_DASH);

    const interactiveGroup = container.querySelector('div[role="group"][tabindex="0"]')!;
    fireEvent.keyDown(interactiveGroup, { key: "End" });
    expect(readout.textContent).toContain("2020");
    expect(readout.textContent).toContain(UNICODE_MINUS);

    fireEvent.keyDown(interactiveGroup, { key: "Home" });
    expect(readout.textContent).toContain("1960");

    fireEvent.keyDown(interactiveGroup, { key: "ArrowRight" });
    expect(readout.textContent).toContain("1970");

    fireEvent.keyDown(interactiveGroup, { key: "ArrowLeft" });
    expect(readout.textContent).toContain("1960");

    fireEvent.keyDown(interactiveGroup, { key: "Escape" });
    expect(
      container.querySelector('[data-readout-state="idle"]'),
    ).not.toBeNull();

    assertValidSvgDom(container);
  });

  it("supports categorical string X labels in standalone mode and renders calm empty state when all-null", () => {
    const { container } = render(
      <DcoLineChart
        ariaTitle="Regime trajectory"
        series={[
          {
            id: "r1",
            label: "Real neutral rate",
            role: "focal",
            points: [
              { x: "Pre-1980", y: 2.1 },
              { x: "Great Moderation", y: 2.8 },
              { x: "GFC / ZLB", y: 0.4 },
              { x: "Post-COVID", y: 1.2 },
            ],
          },
        ]}
      />,
    );
    expect(container.querySelector('[data-standalone-readout="true"]')).not.toBeNull();
    expect(screen.getByRole("img", { name: /Regime trajectory/i })).toBeInTheDocument();
    assertValidSvgDom(container);

    const { container: emptyContainer } = render(
      <DcoLineChart
        series={[
          {
            id: "empty",
            label: "Missing",
            role: "focal",
            points: [
              { x: "2020", y: null },
              { x: "2021", y: null },
            ],
          },
        ]}
      />,
    );
    expect(emptyContainer.querySelector('[data-chart-empty="true"]')).not.toBeNull();
  });

  it("enforces focus-visible solid ring, gates non-interactive ARIA, isolates callouts from empty-state/Y-domain, prevents zero-area wash, sorts continuous points, handles regime marker collisions, and renders tiny/near-flat/negative-X scales cleanly", () => {
    // 1. Focus-visible solid ring + interactive=false ARIA hygiene + ReactNode subtitle
    const { container: focusContainer } = render(
      <DcoLineChart
        headline="Focus ring verification"
        subtitle={
          <span>
            Inline <em>ReactNode</em> subtitle
          </span>
        }
        provenance="FRED, as of 2026-12."
        series={[
          {
            id: "s1",
            label: "Series",
            role: "focal",
            points: [
              { x: "2020", y: 1 },
              { x: "2021", y: 2 },
            ],
          },
        ]}
      />,
    );
    const focusTarget = focusContainer.querySelector('div[tabindex="0"]')!;
    expect(focusTarget.className).toContain("focus-visible:outline-solid");
    expect(focusTarget.className).toContain("focus-visible:outline-2");
    expect(focusTarget.className).toContain("focus-visible:outline-dco-sage-ink");
    expect(focusTarget.className).not.toMatch(/(?:^|\s)outline-none(?:\s|$)/);

    const { container: nonInteractive } = render(
      <DcoLineChart
        interactive={false}
        ariaTitle="Static line"
        series={[
          {
            id: "s1",
            label: "Static",
            role: "focal",
            points: [
              { x: "2020", y: 1 },
              { x: "2021", y: 2 },
            ],
          },
        ]}
      />,
    );
    expect(nonInteractive.querySelector('div[role="group"]')).toBeNull();
    expect(nonInteractive.querySelector('div[tabindex="0"]')).toBeNull();

    // 2. All-null series + callout must still show empty state; out-of-range callout must not distort Y scale
    const { container: nullWithCallout } = render(
      <DcoLineChart
        series={[
          {
            id: "s1",
            label: "Nulls",
            role: "focal",
            points: [
              { x: "2020", y: null },
              { x: "2021", y: null },
            ],
          },
        ]}
        callouts={[{ x: "2020", y: 10, title: "Ghost callout" }]}
      />,
    );
    expect(nullWithCallout.querySelector('[data-chart-empty="true"]')).not.toBeNull();
    expect(nullWithCallout.querySelector("svg")).toBeNull();

    const { container: outRangeCallout } = render(
      <DcoLineChart
        series={[
          {
            id: "s1",
            label: "Rate",
            role: "focal",
            points: [
              { x: "2000", y: 2 },
              { x: "2020", y: 4 },
            ],
          },
        ]}
        callouts={[{ x: "1900", y: 50000, title: "Off-range" }]}
      />,
    );
    expect(outRangeCallout.querySelectorAll('[data-callout-dot="true"]')).toHaveLength(0);
    expect(outRangeCallout.textContent).not.toContain("50,000");
    expect(outRangeCallout.textContent).not.toContain("20,000");

    // 3. Zero-area showAreaWash ([0, 0, null, 10] & duplicate X) must emit zero filtered <g>
    const { container: zeroAreaWash } = render(
      <DcoLineChart
        zeroBaseline
        showAreaWash
        series={[
          {
            id: "s1",
            label: "Flat + isolated",
            role: "focal",
            points: [
              { x: "2020", y: 0 },
              { x: "2021", y: 0 },
              { x: "2022", y: null },
              { x: "2023", y: 10 },
            ],
          },
        ]}
      />,
    );
    expect(zeroAreaWash.querySelectorAll("g[filter]")).toHaveLength(0);
    assertValidSvgDom(zeroAreaWash);

    const { container: dupXWash } = render(
      <DcoLineChart
        zeroBaseline
        showAreaWash
        series={[
          {
            id: "s1",
            label: "Duplicate X",
            role: "focal",
            points: [
              { x: "2020", y: 10 },
              { x: "2020", y: 20 },
            ],
          },
        ]}
      />,
    );
    expect(dupXWash.querySelectorAll("g[filter]")).toHaveLength(0);

    // 4. Canonical 1946–2026 regime markers: 2020 flips to text-anchor="end", in-band 1951 avoids band label
    const { container: macroMarkers } = render(
      <DcoLineChart
        originalWindowBand={["1946", "2009"]}
        originalWindowLabel="Original study window"
        regimeMarkers={[
          { x: "1951", label: "Fed-Treasury Accord" },
          { x: "2020", label: "Post-COVID 2020s" },
        ]}
        series={[
          {
            id: "s1",
            label: "Real GDP growth",
            role: "focal",
            points: [
              { x: "1946", y: 3.1 },
              { x: "1960", y: 3.5 },
              { x: "1984", y: 2.9 },
              { x: "2009", y: 1.8 },
              { x: "2020", y: -2.2 },
              { x: "2026", y: 2.1 },
            ],
          },
        ]}
      />,
    );
    const marker2020 = macroMarkers.querySelector('text[data-regime-marker="2020"]')!;
    expect(marker2020.getAttribute("text-anchor")).toBe("end");
    const marker1951 = macroMarkers.querySelector('text[data-regime-marker="1951"]')!;
    const bandLabel = macroMarkers.querySelector('text[data-original-window-label="true"]')!;
    expect(Number(marker1951.getAttribute("data-marker-row"))).toBeGreaterThanOrEqual(1);
    expect(Number(marker1951.getAttribute("y"))).toBeGreaterThan(
      Number(bandLabel.getAttribute("y")) + 8,
    );

    // 5. Unsorted continuous points draw left-to-right; single negative numeric X uses Unicode minus; near-constant & tiny Y-ticks
    const { container: unsortedCont } = render(
      <DcoLineChart
        series={[
          {
            id: "s1",
            label: "Sorted check",
            role: "focal",
            points: [
              { x: "2024", y: 10 },
              { x: "2020", y: 2 },
              { x: "2022", y: 6 },
            ],
          },
        ]}
      />,
    );
    const sortedPath = unsortedCont.querySelector('path[data-series-id="s1"]')!.getAttribute("d")!;
    const xs = Array.from(sortedPath.matchAll(/[ML]\s+([0-9.]+)/g)).map((m) => Number(m[1]));
    expect(xs).toHaveLength(3);
    expect(xs[0]).toBeLessThan(xs[1]);
    expect(xs[1]).toBeLessThan(xs[2]);

    const { container: negSingleX } = render(
      <DcoLineChart
        series={[
          {
            id: "s1",
            label: "Single neg X",
            role: "focal",
            points: [{ x: "-10", y: 5 }],
          },
        ]}
      />,
    );
    const xTexts = Array.from(negSingleX.querySelectorAll('g[data-axes="true"] text')).map(
      (el) => el.textContent ?? "",
    );
    expect(xTexts).toContain(`${UNICODE_MINUS}10`);
    expect(xTexts).not.toContain("-10");

    const { container: nearFlat } = render(
      <DcoLineChart
        zeroBaseline={false}
        series={[
          {
            id: "s1",
            label: "Near constant",
            role: "focal",
            points: [
              { x: "2020", y: 0.3 },
              { x: "2021", y: 0.1 + 0.2 },
            ],
          },
        ]}
      />,
    );
    assertValidSvgDom(nearFlat);

    const { container: tinyY } = render(
      <DcoLineChart
        zeroBaseline={false}
        series={[
          {
            id: "s1",
            label: "Tiny scale",
            role: "focal",
            points: [
              { x: "2020", y: 1e-6 },
              { x: "2021", y: 5e-6 },
            ],
          },
        ]}
      />,
    );
    const tinyTickTexts = Array.from(
      tinyY.querySelectorAll('g[data-axes="true"] text[text-anchor="end"]'),
    ).map((el) => el.textContent ?? "");
    expect(new Set(tinyTickTexts).size).toBe(tinyTickTexts.length);
    expect(tinyTickTexts.some((t) => t.includes(`e${UNICODE_MINUS}6`))).toBe(true);

    // 6. 7 -> 2 -> 7 rerender resets active slot cleanly without stale resurrection
    const sevenPts = [2018, 2019, 2020, 2021, 2022, 2023, 2024].map((yr, i) => ({
      x: String(yr),
      y: i + 1,
    }));
    const twoPts = sevenPts.slice(0, 2);
    const { container: dynContainer, rerender } = render(
      <DcoLineChart
        series={[{ id: "d1", label: "Dynamic", role: "focal", points: sevenPts }]}
      />,
    );
    fireEvent.mouseEnter(dynContainer.querySelector('rect[data-slot-index="5"]')!);
    expect(
      dynContainer.querySelector('[data-readout-state="active"]')?.getAttribute("data-readout-slot"),
    ).toBe("2023");
    rerender(
      <DcoLineChart
        series={[{ id: "d1", label: "Dynamic", role: "focal", points: twoPts }]}
      />,
    );
    expect(dynContainer.querySelector('[data-readout-state="idle"]')).not.toBeNull();
    rerender(
      <DcoLineChart
        series={[{ id: "d1", label: "Dynamic", role: "focal", points: sevenPts }]}
      />,
    );
    expect(dynContainer.querySelector('[data-readout-state="idle"]')).not.toBeNull();
  });

  it("preserves distinct ticks across fine-decimal/scientific raw and % modes, blocks out-of-range single-point callouts/markers, formats negative numeric X readouts with Unicode minus, and scales [-1e308, 1e308] without dropping vertices", () => {
    // 1. Distinct Y ticks on [0.0001, 0.0002] (raw & %), [1.00001, 1.00005], [1e9, 1.0004e9] (raw & %), [1e-7, 1.0002e-7]
    const tickCases: readonly [number, number, boolean][] = [
      [0.0001, 0.0002, false],
      [0.0001, 0.0002, true],
      [1.00001, 1.00005, false],
      [1e9, 1.0004e9, false],
      [1e9, 1.0004e9, true],
      [1e-7, 1.0002e-7, false],
    ];
    for (const [y0, y1, yIsPercent] of tickCases) {
      const { container } = render(
        <DcoLineChart
          zeroBaseline={false}
          yIsPercent={yIsPercent}
          series={[
            {
              id: "s1",
              label: "Series",
              role: "focal",
              points: [
                { x: "2020", y: y0 },
                { x: "2021", y: y1 },
              ],
            },
          ]}
        />,
      );
      const yTickTexts = Array.from(
        container.querySelectorAll('g[data-axes="true"] text[text-anchor="end"]'),
      ).map((el) => el.textContent ?? "");
      expect(yTickTexts.length).toBeGreaterThanOrEqual(2);
      expect(new Set(yTickTexts).size).toBe(yTickTexts.length);
      if (yIsPercent) {
        for (const t of yTickTexts) expect(t.endsWith("%")).toBe(true);
      }
      assertValidSvgDom(container);
    }

    // 2. Single-point continuous series blocks out-of-range callout & regime marker when span === 0
    const { container: singlePt } = render(
      <DcoLineChart
        series={[
          {
            id: "s1",
            label: "Solo obs",
            role: "focal",
            points: [{ x: "2020", y: 3 }],
          },
        ]}
        regimeMarkers={[{ x: "1900", label: "Off-range 1900" }]}
        callouts={[{ x: "1900", y: 50000, title: "Off-range callout" }]}
      />,
    );
    expect(singlePt.querySelectorAll('[data-callout-dot="true"]')).toHaveLength(0);
    expect(singlePt.querySelectorAll("text[data-regime-marker]")).toHaveLength(0);
    const soloYTicks = Array.from(
      singlePt.querySelectorAll('g[data-axes="true"] text[text-anchor="end"]'),
    ).map((el) => el.textContent ?? "");
    expect(soloYTicks.join(",")).not.toContain("20,000");
    expect(soloYTicks.join(",")).not.toContain("50,000");
    assertValidSvgDom(singlePt);

    // 3. Negative numeric X uses Unicode minus in readout bar (idle AND hovered)
    const { container: negXReadout } = render(
      <DcoLineChart
        series={[
          {
            id: "leadlag",
            label: "Lead-lag",
            role: "focal",
            points: [
              { x: "-10", y: 1.2 },
              { x: "-5", y: 3.4 },
            ],
          },
        ]}
      />,
    );
    const readoutEl = negXReadout.querySelector('[data-standalone-readout="true"]')!;
    expect(readoutEl.textContent).toContain(`${UNICODE_MINUS}5`);
    expect(readoutEl.textContent).not.toContain("-5");
    fireEvent.mouseEnter(negXReadout.querySelector('rect[data-slot-index="0"]')!);
    expect(readoutEl.textContent).toContain(`${UNICODE_MINUS}10`);
    expect(readoutEl.textContent).not.toContain("-10");

    // 4. Overflow-safe [-1e308, 0, 1e308] keeps all 3 vertices strictly inside [plotTop=40, plotBottom=436]
    const { container: extremeLine } = render(
      <DcoLineChart
        series={[
          {
            id: "ext",
            label: "Extreme",
            role: "focal",
            points: [
              { x: "2020", y: -1e308 },
              { x: "2021", y: 0 },
              { x: "2022", y: 1e308 },
            ],
          },
        ]}
      />,
    );
    const dAttr = extremeLine.querySelector('path[data-series-id="ext"]')!.getAttribute("d")!;
    const coords = Array.from(dAttr.matchAll(/[ML]\s+([0-9.-]+)\s+([0-9.-]+)/g)).map(
      (m) => ({ x: Number(m[1]), y: Number(m[2]) }),
    );
    expect(coords).toHaveLength(3);
    expect(coords[0].y).toBeGreaterThan(coords[1].y);
    expect(coords[1].y).toBeGreaterThan(coords[2].y);
    for (const pt of coords) {
      expect(pt.y).toBeGreaterThanOrEqual(40);
      expect(pt.y).toBeLessThanOrEqual(436);
    }
    assertValidSvgDom(extremeLine);
  });
});

describe("Suite 9 — <DcoSlopegraph>", () => {
  it("resolves colliding left and right labels independently, uses Unicode minus, and handles flat/single/empty inputs", () => {
    const { container } = render(
      <DcoSlopegraph
        ariaTitle="Elasticity shift"
        startPeriodLabel="Original sample"
        endPeriodLabel="Modern 2010–2026"
        unit="%"
        items={[
          { id: "a", label: "Study A", startValue: -2.5, endValue: 1.2, tone: "rose", focal: true },
          { id: "b", label: "Study B", startValue: -2.5, endValue: 1.2, tone: "peach", focal: true },
          { id: "c", label: "Study C", startValue: -2.5, endValue: 1.2, tone: "stone" },
        ]}
      />,
    );

    expect(screen.getByRole("img", { name: /Elasticity shift/i })).toBeInTheDocument();
    const leftYs = Array.from(
      container.querySelectorAll('text[data-slope-label="left"]'),
    )
      .map((el) => Number(el.getAttribute("y")))
      .sort((a, b) => a - b);
    const rightYs = Array.from(
      container.querySelectorAll('text[data-slope-label="right"]'),
    )
      .map((el) => Number(el.getAttribute("y")))
      .sort((a, b) => a - b);

    expect(leftYs[1] - leftYs[0]).toBeGreaterThanOrEqual(20 - 1e-6);
    expect(leftYs[2] - leftYs[1]).toBeGreaterThanOrEqual(20 - 1e-6);
    expect(rightYs[1] - rightYs[0]).toBeGreaterThanOrEqual(20 - 1e-6);
    expect(rightYs[2] - rightYs[1]).toBeGreaterThanOrEqual(20 - 1e-6);
    expect(container.textContent).toContain(UNICODE_MINUS);
    assertValidSvgDom(container);

    // Single flat identical row
    const { container: flatContainer } = render(
      <DcoSlopegraph
        ariaTitle="Flat single slope"
        startPeriodLabel="1980"
        endPeriodLabel="2026"
        items={[{ id: "flat", label: "Constant", startValue: 4.0, endValue: 4.0, tone: "sage" }]}
      />,
    );
    assertValidSvgDom(flatContainer);

    // Empty state
    const { container: emptyContainer } = render(
      <DcoSlopegraph
        startPeriodLabel="Original"
        endPeriodLabel="Modern"
        items={[]}
      />,
    );
    expect(emptyContainer.querySelector('[data-chart-empty="true"]')).not.toBeNull();

    // Overflow-safe [-MAX_VALUE, MAX_VALUE] keeps endpoints strictly inside plot bounds
    const { container: extremeSlope } = render(
      <DcoSlopegraph
        ariaTitle="Extreme slope"
        startPeriodLabel="Start"
        endPeriodLabel="End"
        items={[
          {
            id: "ext",
            label: "Span",
            startValue: -Number.MAX_VALUE,
            endValue: Number.MAX_VALUE,
            tone: "sage",
            focal: true,
          },
        ]}
      />,
    );
    const slopeLine = extremeSlope.querySelector('line[data-slope-id="ext"]')!;
    expect(Number(slopeLine.getAttribute("y1"))).toBeGreaterThan(200);
    expect(Number(slopeLine.getAttribute("y2"))).toBeGreaterThanOrEqual(58);
    expect(Number(slopeLine.getAttribute("y1"))).toBeGreaterThan(
      Number(slopeLine.getAttribute("y2")),
    );
    assertValidSvgDom(extremeSlope);
  });
});

describe("Suite 10 — <DcoLollipopChart>", () => {
  it("anchors diverging signed values on explicit zero baseline with + and Unicode minus across mixed, all-positive, all-negative, all-zero, and empty inputs", () => {
    const { container } = render(
      <DcoLollipopChart
        ariaTitle="Replication effect shifts"
        unit="%"
        negativePoleLabel="Attenuated / reversed"
        positivePoleLabel="Strengthened"
        items={[
          { id: "rev", label: "Debt threshold", value: -35.0, tone: "rose", focal: true },
          { id: "zero", label: "Okun law", value: 0, tone: "stone" },
          { id: "pos", label: "Equity premium", value: 21.4, tone: "sage", focal: true },
        ]}
      />,
    );

    expect(screen.getByRole("img", { name: /Replication effect shifts/i })).toBeInTheDocument();
    expect(container.querySelector('[data-zero-baseline="true"]')).not.toBeNull();
    expect(container.querySelector('[data-lollipop-label="rev"]')?.textContent).toBe(
      `${UNICODE_MINUS}35%`,
    );
    expect(container.querySelector('[data-lollipop-label="pos"]')?.textContent).toBe(
      "+21.4%",
    );
    expect(container.querySelector('[data-lollipop-label="zero"]')?.textContent).toBe(
      "0%",
    );
    assertValidSvgDom(container);

    // All-positive, all-negative, and all-zero datasets
    for (const dataset of [
      [{ id: "p1", label: "A", value: 12, tone: "sage" as const }],
      [{ id: "n1", label: "B", value: -8, tone: "rose" as const }],
      [{ id: "z1", label: "C", value: 0, tone: "stone" as const }],
    ]) {
      const { container: sub } = render(
        <DcoLollipopChart ariaTitle="Edge lollipop" items={dataset} />,
      );
      expect(sub.querySelector('[data-zero-baseline="true"]')).not.toBeNull();
      assertValidSvgDom(sub);
    }

    const { container: emptyContainer } = render(
      <DcoLollipopChart items={[]} />,
    );
    expect(emptyContainer.querySelector('[data-chart-empty="true"]')).not.toBeNull();

    // Overflow-safe [-MAX_VALUE, MAX_VALUE] places heads symmetrically inside plot bounds
    const { container: extremeLolli } = render(
      <DcoLollipopChart
        ariaTitle="Extreme lollipop"
        items={[
          { id: "lo", label: "Low", value: -Number.MAX_VALUE, tone: "rose" },
          { id: "hi", label: "High", value: Number.MAX_VALUE, tone: "sage" },
        ]}
      />,
    );
    const loHead = extremeLolli.querySelector('circle[data-lollipop-id="lo"]')!;
    const hiHead = extremeLolli.querySelector('circle[data-lollipop-id="hi"]')!;
    expect(Number(loHead.getAttribute("cx"))).toBeGreaterThanOrEqual(280);
    expect(Number(hiHead.getAttribute("cx"))).toBeGreaterThan(
      Number(loHead.getAttribute("cx")) + 100,
    );
    assertValidSvgDom(extremeLolli);
  });
});

describe("Suite 11 — <DcoScatterChart>", () => {
  it("encodes bubble areas proportionally via sqrt(size), renders stone peers beneath focal tones, and resolves outlier labels", () => {
    const { container } = render(
      <DcoScatterChart
        ariaTitle="Citation velocity vs publication year"
        xLabel="Publication year"
        yUnit="citations / yr"
        xIsYear
        referenceDiagonal={false}
        points={[
          { id: "peer", label: "Peer study", x: 1995, y: 80, size: 25, tone: "stone" },
          {
            id: "big",
            label: "Reinhart & Rogoff (2010)",
            x: 2010,
            y: 420,
            size: 100,
            tone: "rose",
            focal: true,
            subtitle: "Coding error",
          },
          {
            id: "mid",
            label: "Piketty & Saez (2003)",
            x: 2003,
            y: 418,
            size: 50,
            tone: "peach",
            labeled: true,
          },
        ]}
      />,
    );

    expect(
      screen.getByRole("img", { name: /Citation velocity vs publication year/i }),
    ).toBeInTheDocument();

    // Geometric sqrt area proof: size=100 vs size=25 => r100 / r25 ~= 2.0 (strictly < 3.0)
    const rBig = Number(
      container.querySelector('circle[data-point-id="big"]')!.getAttribute("r"),
    );
    const rPeer = Number(
      container.querySelector('circle[data-point-id="peer"]')!.getAttribute("r"),
    );
    expect(Math.abs(rBig / rPeer - 2.0)).toBeLessThanOrEqual(0.15);
    expect(rBig / rPeer).toBeLessThan(3.0);

    // Draw order: stone wash group appears before rose wash group
    const washOrder = Array.from(container.querySelectorAll("g[data-wash-tone]")).map(
      (g) => g.getAttribute("data-wash-tone"),
    );
    expect(washOrder.indexOf("stone")).toBeLessThan(washOrder.indexOf("rose"));

    // Outlier labels rendered without overlap
    expect(container.querySelectorAll("text[data-scatter-label]")).toHaveLength(2);
    assertValidSvgDom(container);
  });

  it("omits non-positive points cleanly on log scales with an honest omission note and handles all-excluded log input", () => {
    const { container } = render(
      <DcoScatterChart
        ariaTitle="Log citations scatter"
        xScale="log"
        yScale="log"
        points={[
          { id: "badX", label: "Zero X", x: 0, y: 10 },
          { id: "badY", label: "Neg Y", x: 10, y: -5 },
          { id: "ok1", label: "Valid A", x: 10, y: 100, tone: "sage", focal: true },
          { id: "ok2", label: "Valid B", x: 1000, y: 5000, tone: "stone" },
        ]}
      />,
    );

    expect(container.querySelectorAll("circle[data-point-id]")).toHaveLength(2);
    expect(container.querySelector('[data-omission-note="true"]')?.textContent).toContain(
      "2 observations with non-positive values omitted on logarithmic scale.",
    );
    assertValidSvgDom(container);

    // All points excluded under log scale -> calm empty state, zero NaN
    const { container: allBad } = render(
      <DcoScatterChart
        ariaTitle="All excluded log scatter"
        xScale="log"
        yScale="log"
        points={[
          { id: "z1", label: "Zero", x: 0, y: 0 },
          { id: "z2", label: "Negative", x: -10, y: -2 },
        ]}
      />,
    );
    expect(allBad.querySelector('[data-chart-empty="true"]')).not.toBeNull();
    expect(allBad.querySelector("svg")).toBeNull();
  });

  it("supports plate-wrapped mode across archetypes and prevents negative vbar label collisions", () => {
    const { container: vNeg } = render(
      <DcoBarChart
        variant="vbar"
        headline="Negative vertical bar shift"
        provenance="IMF WEO, as of 2026-12."
        unit="%"
        data={[
          { id: "neg", label: "Contraction", value: -30, tone: "rose" },
          { id: "pos", label: "Expansion", value: 15, tone: "sage" },
        ]}
      />,
    );
    const valEl = vNeg.querySelector('[data-direct-value="neg"]')!;
    const catEl = vNeg.querySelector('[data-category-label="neg"]')!;
    expect(valEl.textContent).toContain(UNICODE_MINUS);
    expect(Number(catEl.getAttribute("y")) - Number(valEl.getAttribute("y"))).toBeGreaterThanOrEqual(
      15,
    );
    expect(vNeg.querySelector('[data-dco-plate="true"]')).not.toBeNull();
    assertValidSvgDom(vNeg);

    const { container: scatterPlate } = render(
      <DcoScatterChart
        headline="Logarithmic citation distribution"
        provenance="OpenAlex & Crossref, as of 2026-12."
        xScale="log"
        yScale="log"
        points={[
          { id: "bad", label: "Zero", x: 0, y: 5 },
          { id: "good1", label: "Study 1", x: 10, y: 100, tone: "sage", focal: true },
          { id: "good2", label: "Study 2", x: 100, y: 1000, tone: "stone" },
        ]}
      />,
    );
    expect(scatterPlate.querySelector('[data-dco-plate="true"]')).not.toBeNull();
    expect(
      scatterPlate.querySelector('[data-plate-provenance="true"]')?.textContent,
    ).toContain("1 observation with non-positive values omitted on logarithmic scale.");
    assertValidSvgDom(scatterPlate);
  });

  it("renders distinct sub-1e-6 log ticks, counts only finite non-positive log exclusions, and renders DcoScatterTrendLine.label", () => {
    const { container } = render(
      <DcoScatterChart
        ariaTitle="Tiny log scatter with trend label"
        xScale="log"
        yScale="log"
        points={[
          { id: "nanPt", label: "NaN point", x: Number.NaN, y: 2e-7 },
          { id: "zeroPt", label: "Zero point", x: 0, y: 2e-7 },
          { id: "p1", label: "Obs A", x: 1e-7, y: 1e-7, tone: "sage", focal: true },
          { id: "p2", label: "Obs B", x: 5e-7, y: 5e-7, tone: "stone" },
        ]}
        trendLines={[
          {
            id: "ols",
            label: "OLS log-log slope",
            x1: 1e-7,
            y1: 1e-7,
            x2: 5e-7,
            y2: 5e-7,
            tone: "slate",
            dashed: true,
          },
        ]}
      />,
    );

    // Distinct scientific log ticks (no duplicate "0")
    const yTickLabels = Array.from(
      container.querySelectorAll('g[data-axes="true"] text[text-anchor="end"]'),
    ).map((el) => el.textContent ?? "");
    expect(yTickLabels.length).toBeGreaterThanOrEqual(2);
    expect(new Set(yTickLabels).size).toBe(yTickLabels.length);
    expect(yTickLabels).not.toContain("0");
    expect(yTickLabels.some((t) => t.includes(`e${UNICODE_MINUS}7`))).toBe(true);

    // Only the finite <= 0 point counts toward the log omission note (not the NaN point)
    expect(
      container.querySelector('[data-omission-note="true"]')?.textContent,
    ).toContain("1 observation with non-positive values omitted on logarithmic scale.");

    // Trend line label renders in italic EB Garamond inside plot bounds
    const trendLabel = container.querySelector('text[data-trend-label="ols"]')!;
    expect(trendLabel).not.toBeNull();
    expect(trendLabel.textContent).toBe("OLS log-log slope");
    expect(trendLabel.getAttribute("font-style")).toBe("italic");
    assertValidSvgDom(container);
  });

  it("renders distinct fine-decimal/scientific scatter ticks, scales ±MAX_VALUE inside plot bounds, and flips left-edge trendLine labels to text-anchor='start'", () => {
    // 1. Distinct X & Y ticks on [0.0001..0.0002] x [1e9..1.0004e9]
    const { container: multiScale } = render(
      <DcoScatterChart
        ariaTitle="Multi-scale linear scatter"
        points={[
          { id: "a", label: "A", x: 0.0001, y: 1e9, tone: "stone" },
          { id: "b", label: "B", x: 0.0002, y: 1.0004e9, tone: "sage", focal: true },
        ]}
      />,
    );
    const xTicks = Array.from(
      multiScale.querySelectorAll('g[data-axes="true"] text[text-anchor="middle"]'),
    ).map((el) => el.textContent ?? "");
    const yTicks = Array.from(
      multiScale.querySelectorAll('g[data-axes="true"] text[text-anchor="end"]'),
    ).map((el) => el.textContent ?? "");
    expect(xTicks.length).toBeGreaterThanOrEqual(2);
    expect(yTicks.length).toBeGreaterThanOrEqual(2);
    expect(new Set(xTicks).size).toBe(xTicks.length);
    expect(new Set(yTicks).size).toBe(yTicks.length);
    assertValidSvgDom(multiScale);

    // 2. Overflow-safe [-MAX_VALUE, MAX_VALUE] plots strictly inside [72, 904] x [42, 454]
    const { container: maxScatter } = render(
      <DcoScatterChart
        ariaTitle="Extreme span scatter"
        points={[
          { id: "lo", label: "Min", x: -Number.MAX_VALUE, y: -Number.MAX_VALUE, tone: "rose" },
          { id: "hi", label: "Max", x: Number.MAX_VALUE, y: Number.MAX_VALUE, tone: "sage" },
        ]}
      />,
    );
    const loPt = maxScatter.querySelector('circle[data-point-id="lo"]')!;
    const hiPt = maxScatter.querySelector('circle[data-point-id="hi"]')!;
    expect(Number(loPt.getAttribute("cx"))).toBeGreaterThanOrEqual(72);
    expect(Number(loPt.getAttribute("cy"))).toBeLessThanOrEqual(454);
    expect(Number(hiPt.getAttribute("cx"))).toBeGreaterThan(800);
    expect(Number(hiPt.getAttribute("cx"))).toBeLessThanOrEqual(904);
    expect(Number(hiPt.getAttribute("cy"))).toBeGreaterThanOrEqual(42);
    expect(Number(hiPt.getAttribute("cy"))).toBeLessThan(100);
    assertValidSvgDom(maxScatter);

    // 3. Left-edge trendLine.label flips text-anchor to "start" cleanly inside plot bounds
    const { container: leftTrend } = render(
      <DcoScatterChart
        ariaTitle="Left trend label scatter"
        points={[
          { id: "p1", label: "P1", x: 0, y: 10, tone: "stone" },
          { id: "p2", label: "P2", x: 100, y: 90, tone: "sage" },
        ]}
        trendLines={[
          {
            id: "early",
            label: "Early pre-1980 OLS sub-sample",
            x1: 0,
            y1: 20,
            x2: 4,
            y2: 26,
            tone: "slate",
          },
        ]}
      />,
    );
    const earlyLbl = leftTrend.querySelector('text[data-trend-label="early"]')!;
    expect(earlyLbl).not.toBeNull();
    expect(earlyLbl.getAttribute("text-anchor")).toBe("start");
    expect(Number(earlyLbl.getAttribute("x"))).toBeGreaterThanOrEqual(78);
    expect(Number(earlyLbl.getAttribute("x"))).toBeLessThanOrEqual(898);
    assertValidSvgDom(leftTrend);
  });

  it("Tier 5 (F1, F3, F7): solves 2D line callout/marker/band collisions with paper halo, guards categorical last-tick proximity, expands negative hbar gutter, and separates overlapping scatter trend labels", () => {
    // 1. DcoLineChart: aligned band baseline (plotTop+13=53), dynamic >=4 marker lanes (19px pitch),
    //    2D collision-free callouts with 16px title/sub pitch and paper stroke halo.
    const { container: denseLine } = render(
      <DcoLineChart
        ariaTitle="Dense collision stress plate"
        originalWindowBand={["1978", "1999"]}
        originalWindowLabel="Original sample (1978–1999)"
        regimeMarkers={[
          { x: "1980", label: "Volcker disinflation" },
          { x: "1981", label: "Second shock marker" },
          { x: "1982", label: "Third overlapping shock" },
          { x: "1983", label: "Fourth dynamic lane" },
        ]}
        callouts={[
          {
            x: "1980",
            y: 14.6,
            title: "1980 CPI peak (14.6%)",
            subtitle: "Peak headline inflation spike",
          },
          {
            x: "1981",
            y: 14.1,
            title: "1981 second peak (14.1%)",
            subtitle: "Sibling callout near same locus",
          },
        ]}
        series={[
          {
            id: "cpi",
            label: "Headline CPI",
            role: "focal",
            points: [
              { x: "1978", y: 7.5 },
              { x: "1980", y: 14.6 },
              { x: "1981", y: 14.1 },
              { x: "1982", y: 6.2 },
              { x: "1999", y: 2.2 },
              { x: "2026", y: 2.8 },
            ],
          },
        ]}
      />,
    );

    const bandLbl = denseLine.querySelector(
      'text[data-original-window-label="true"]',
    );
    expect(bandLbl).not.toBeNull();
    expect(Number(bandLbl!.getAttribute("y"))).toBe(53);

    const markerTexts = Array.from(
      denseLine.querySelectorAll("text[data-regime-marker]"),
    );
    expect(markerTexts).toHaveLength(4);
    const markerRows = markerTexts.map((el) =>
      Number(el.getAttribute("data-marker-row")),
    );
    expect(Math.max(...markerRows)).toBeGreaterThanOrEqual(3);
    const distinctMarkerYs = Array.from(
      new Set(markerTexts.map((el) => Number(el.getAttribute("y")))),
    ).sort((a, b) => a - b);
    for (let i = 1; i < distinctMarkerYs.length; i += 1) {
      expect(distinctMarkerYs[i] - distinctMarkerYs[i - 1]).toBeGreaterThanOrEqual(
        19,
      );
    }

    const calloutGroups = Array.from(
      denseLine.querySelectorAll('g[data-callouts="true"] > g'),
    );
    expect(calloutGroups).toHaveLength(2);
    for (const grp of calloutGroups) {
      const texts = Array.from(grp.querySelectorAll("text"));
      expect(texts).toHaveLength(2);
      const yTitle = Number(texts[0].getAttribute("y"));
      const ySub = Number(texts[1].getAttribute("y"));
      expect(ySub - yTitle).toBe(16);
      expect(texts[0].getAttribute("paint-order")).toBe("stroke");
      expect(texts[1].getAttribute("paint-order")).toBe("stroke");
      expect(yTitle).toBeGreaterThanOrEqual(40);
      expect(ySub).toBeLessThanOrEqual(436);
    }
    // Sibling callouts must not sit on identical coordinates
    const c0TitleY = Number(
      calloutGroups[0].querySelectorAll("text")[0].getAttribute("y"),
    );
    const c1TitleY = Number(
      calloutGroups[1].querySelectorAll("text")[0].getAttribute("y"),
    );
    const c0TitleX = Number(
      calloutGroups[0].querySelectorAll("text")[0].getAttribute("x"),
    );
    const c1TitleX = Number(
      calloutGroups[1].querySelectorAll("text")[0].getAttribute("x"),
    );
    expect(Math.abs(c0TitleY - c1TitleY) >= 24 || Math.abs(c0TitleX - c1TitleX) >= 80).toBe(
      true,
    );
    assertValidSvgDom(denseLine);

    // 2. F7.1: Categorical X-axis skips crowded lastSlot when adjacent to previous strided tick
    const { container: catLine } = render(
      <DcoLineChart
        ariaTitle="Categorical tick guard"
        series={[
          {
            id: "cat",
            label: "Cohort",
            role: "focal",
            points: Array.from({ length: 14 }, (_, idx) => ({
              x: `LongCategory-${idx + 1}`,
              y: idx * 2 + 1,
            })),
          },
        ]}
      />,
    );
    const catXTicks = Array.from(
      catLine.querySelectorAll('g[data-axes="true"] g text[text-anchor="middle"]'),
    );
    const catTickXs = catXTicks.map((el) => Number(el.getAttribute("x")));
    for (let i = 1; i < catTickXs.length; i += 1) {
      expect(catTickXs[i] - catTickXs[i - 1]).toBeGreaterThanOrEqual(60);
    }
    assertValidSvgDom(catLine);

    // 3. F7.2: DcoBarChart hbar negative value with long secondaryLabel expands negGutter > 72
    const { container: negBar } = render(
      <DcoBarChart
        variant="hbar"
        ariaTitle="Negative hbar gutter"
        showDirectLabels={true}
        data={[
          {
            id: "neg1",
            label: "Declining regime",
            value: -14.8,
            secondaryLabel: "1970–1989 benchmark",
            tone: "rose",
          },
          { id: "pos1", label: "Expanding regime", value: 12.2, tone: "sage" },
        ]}
      />,
    );
    const negBarRect = negBar.querySelector('rect[data-bar-id="neg1"]')!;
    expect(Number(negBarRect.getAttribute("x"))).toBeGreaterThan(200 + 72);
    assertValidSvgDom(negBar);

    // 4. F3 & F7.3: DcoScatterChart paper halo on outlier + trend labels AND pairwise vertical separation of overlapping trendLines
    const { container: multiTrend } = render(
      <DcoScatterChart
        ariaTitle="Overlapping trend lines scatter"
        points={[
          {
            id: "focal-pt",
            label: "Modern slope β = 1.00",
            x: 50,
            y: 50,
            tone: "sage",
            focal: true,
            labeled: true,
          },
          { id: "p0", label: "P0", x: 0, y: 0, tone: "stone" },
          { id: "p1", label: "P1", x: 100, y: 100, tone: "stone" },
        ]}
        trendLines={[
          {
            id: "t1",
            label: "Original OLS (β = 1.00)",
            x1: 0,
            y1: 0,
            x2: 100,
            y2: 100,
            tone: "slate",
          },
          {
            id: "t2",
            label: "Modern OLS (β = 0.99)",
            x1: 0,
            y1: 1,
            x2: 100,
            y2: 100,
            tone: "sage",
          },
        ]}
      />,
    );
    const outlierLbl = multiTrend.querySelector(
      'text[data-scatter-label="focal-pt"]',
    )!;
    expect(outlierLbl.getAttribute("paint-order")).toBe("stroke");

    const contourLayer = multiTrend.querySelector(
      'g[data-contour-layer="true"]',
    )!;
    const trendLabelsGroup = multiTrend.querySelector(
      'g[data-trend-labels="true"]',
    )!;
    expect(contourLayer).not.toBeNull();
    expect(trendLabelsGroup).not.toBeNull();
    expect(
      contourLayer.compareDocumentPosition(trendLabelsGroup) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeGreaterThan(0);

    const t1Lbl = multiTrend.querySelector('text[data-trend-label="t1"]')!;
    const t2Lbl = multiTrend.querySelector('text[data-trend-label="t2"]')!;
    expect(t1Lbl.getAttribute("paint-order")).toBe("stroke");
    expect(t2Lbl.getAttribute("paint-order")).toBe("stroke");
    expect(
      Math.abs(Number(t1Lbl.getAttribute("y")) - Number(t2Lbl.getAttribute("y"))),
    ).toBeGreaterThanOrEqual(16);
    assertValidSvgDom(multiTrend);
  });
});

