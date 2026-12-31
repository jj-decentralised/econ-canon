import { useId } from "react";
import { EM_DASH, UNICODE_MINUS, formatNumber } from "@/lib/format";
import type {
  AuditStatus,
  FlagSeverity,
  ReplicationChartSpec,
  ReplicationSeriesRole,
  ReplicationVerdict,
} from "@/lib/types";

/**
 * Canonical Decentralised.co Oct 2026 textured palette tokens (1:1 parity with
 * src/app/globals.css).
 */
export const DCO_PALETTE = {
  canvas: "#FFFFFF",
  paper: "#FAF8F4",
  stoneSoft: "#ECEAE4",
  stone: "#D4D1C8",
  gridline: "#D8D6D0",
  controlBorder: "#8A8781",
  inkPrimary: "#16130E",
  inkContour: "#2B2926",
  inkQuiet: "#55524D",
  inkSubtitle: "#6D6B68",
  inkFooterPlate: "#8A8781",
  sageWash: "#A5C8AE",
  sageInk: "#2B5439",
  sageTint: "#E4EFE7",
  roseWash: "#CF9AA3",
  roseInk: "#8A3A47",
  roseTint: "#F4E4E7",
  peachWash: "#EDB18E",
  peachInk: "#8C4E2B",
  peachTint: "#FAF1EA",
  slateWash: "#9FB3C2",
  slateInk: "#2F4858",
  slateTint: "#EBF0F4",
} as const;

export type DcoPalette = typeof DCO_PALETTE;

export const DCO_SVG_FONT_FAMILY =
  "var(--font-garamond), Georgia, serif" as const;

export const DCO_SVG_NUMERIC_STYLE = {
  fontVariantNumeric: "lining-nums tabular-nums",
  fontFeatureSettings: '"lnum" 1, "tnum" 1',
} as const;

export type WatercolourTone = "sage" | "rose" | "peach" | "slate" | "stone";

export const WATERCOLOUR_TONES: readonly WatercolourTone[] = [
  "sage",
  "rose",
  "peach",
  "slate",
  "stone",
] as const;

export interface WatercolourToneToken {
  readonly wash: string;
  readonly ink: string;
  readonly tint: string;
}

export const TONE_TOKENS: Record<WatercolourTone, WatercolourToneToken> = {
  sage: {
    wash: DCO_PALETTE.sageWash,
    ink: DCO_PALETTE.sageInk,
    tint: DCO_PALETTE.sageTint,
  },
  rose: {
    wash: DCO_PALETTE.roseWash,
    ink: DCO_PALETTE.roseInk,
    tint: DCO_PALETTE.roseTint,
  },
  peach: {
    wash: DCO_PALETTE.peachWash,
    ink: DCO_PALETTE.peachInk,
    tint: DCO_PALETTE.peachTint,
  },
  slate: {
    wash: DCO_PALETTE.slateWash,
    ink: DCO_PALETTE.slateInk,
    tint: DCO_PALETTE.slateTint,
  },
  stone: {
    wash: DCO_PALETTE.stone,
    ink: DCO_PALETTE.inkQuiet,
    tint: DCO_PALETTE.stoneSoft,
  },
} as const;

const VERDICT_TONE_MAP = {
  Confirmed: "sage",
  "Partially Confirmed / Attenuated": "peach",
  "Regime Shifted / Evolved": "peach",
  "Refuted / Reversed": "rose",
  "Data Revised / Method Contested": "peach",
} as const satisfies Record<ReplicationVerdict, WatercolourTone>;

const AUDIT_STATUS_TONE_MAP = {
  "Retracted / Major Data Error": "rose",
  "Changes Needed / Contested": "peach",
  "Regime Shifted / Method Flags": "slate",
  "Verified / Low Risk": "stone",
} as const satisfies Record<AuditStatus, WatercolourTone>;

const SEVERITY_TONE_MAP = {
  CRITICAL: "rose",
  HIGH: "peach",
  MEDIUM: "peach",
  LOW: "slate",
  INFO: "slate",
} as const satisfies Record<FlagSeverity, WatercolourTone>;

export function verdictToTone(verdict: ReplicationVerdict): WatercolourTone {
  if (Object.hasOwn(VERDICT_TONE_MAP, verdict)) {
    return VERDICT_TONE_MAP[verdict];
  }
  return "stone";
}

export function auditStatusToTone(status: AuditStatus): WatercolourTone {
  if (Object.hasOwn(AUDIT_STATUS_TONE_MAP, status)) {
    return AUDIT_STATUS_TONE_MAP[status];
  }
  return "stone";
}

export function severityToTone(severity: FlagSeverity): WatercolourTone {
  if (Object.hasOwn(SEVERITY_TONE_MAP, severity)) {
    return SEVERITY_TONE_MAP[severity];
  }
  return "stone";
}

export function seriesRoleToTone(
  role: ReplicationSeriesRole,
  focalTone: WatercolourTone = "sage",
): WatercolourTone {
  switch (role) {
    case "focal":
      return focalTone;
    case "threshold":
      return "rose";
    case "baseline":
    case "context":
    default:
      return "stone";
  }
}

/**
 * Deterministic 1-decimal coordinate rounding for crisp SVG geometry.
 * Non-finite inputs return 0; negative zero normalises to 0; very large
 * finite values avoid *10 overflow.
 */
export function r1(n: number): number {
  if (typeof n !== "number" || !Number.isFinite(n)) {
    return 0;
  }
  if (Math.abs(n) >= 1e15) {
    const roundedLarge = Math.round(n);
    return roundedLarge === 0 ? 0 : roundedLarge;
  }
  const rounded = Math.round(n * 10) / 10;
  return rounded === 0 ? 0 : rounded;
}

/**
 * Overflow-safe linear scale normalisation mapping `value` on `[min, max]` to
 * `[0, 1]` without overflowing `max - min` to `Infinity` on extreme IEEE-754
 * spans such as `[-1e308, 1e308]` or `[-Number.MAX_VALUE, Number.MAX_VALUE]`.
 */
export function normaliseLinearRatio(
  value: number,
  min: number,
  max: number,
): number {
  if (
    typeof value !== "number" ||
    !Number.isFinite(value) ||
    typeof min !== "number" ||
    !Number.isFinite(min) ||
    typeof max !== "number" ||
    !Number.isFinite(max)
  ) {
    return 0;
  }
  if (min === max) {
    return 0.5;
  }
  const span = max - min;
  const delta = value - min;
  if (Number.isFinite(span) && Number.isFinite(delta)) {
    return delta / span;
  }
  const halfSpan = max / 2 - min / 2;
  if (!Number.isFinite(halfSpan) || halfSpan === 0) {
    return 0.5;
  }
  return (value / 2 - min / 2) / halfSpan;
}

export interface WatercolourIds {
  readonly prefix: string;
  readonly filterId: (tone: WatercolourTone) => string;
  readonly clipId: (name: string) => string;
  readonly arrowUpId: string;
  readonly arrowRightId: string;
}

/**
 * Generates collision-free SVG `<defs>` IDs scoped to the React render instance.
 * Intentionally avoids `useMemo` so universal RSC + Client modules stay portable.
 */
export function useWatercolourIds(): WatercolourIds {
  const raw = useId();
  const clean = raw.replace(/[^a-zA-Z0-9_-]/g, "");
  const prefix = `dco-${clean || "chart"}`;

  return {
    prefix,
    filterId: (tone: WatercolourTone) => `${prefix}-wc-${tone}`,
    clipId: (name: string) => {
      const sanitized = String(name).replace(/[^a-zA-Z0-9_-]/g, "-");
      return `${prefix}-clip-${sanitized || "region"}`;
    },
    arrowUpId: `${prefix}-arrow-up`,
    arrowRightId: `${prefix}-arrow-right`,
  };
}

const TONE_SEED_OFFSETS: Record<WatercolourTone, number> = {
  sage: 11,
  rose: 23,
  peach: 37,
  slate: 53,
  stone: 71,
};

function isWatercolourTone(value: unknown): value is WatercolourTone {
  return typeof value === "string" && Object.hasOwn(TONE_SEED_OFFSETS, value);
}

export interface WatercolourDefsProps {
  readonly ids: WatercolourIds;
  readonly seed?: number;
  readonly tones?: readonly WatercolourTone[];
}

export function WatercolourDefs({
  ids,
  seed = 17,
  tones = WATERCOLOUR_TONES,
}: WatercolourDefsProps) {
  const rawSeed =
    typeof seed === "number" && Number.isFinite(seed) ? Math.trunc(seed) : 17;
  const baseSeed = Math.abs(rawSeed) % 100000;

  const uniqueTones: WatercolourTone[] = [];
  if (Array.isArray(tones)) {
    for (const tone of tones) {
      if (isWatercolourTone(tone) && !uniqueTones.includes(tone)) {
        uniqueTones.push(tone);
      }
    }
  }

  return (
    <defs>
      {uniqueTones.map((tone) => (
        <filter
          key={tone}
          id={ids.filterId(tone)}
          x="-5%"
          y="-5%"
          width="110%"
          height="110%"
          filterUnits="objectBoundingBox"
          colorInterpolationFilters="sRGB"
        >
          <feTurbulence
            type="fractalNoise"
            baseFrequency="0.04 0.055"
            numOctaves={3}
            seed={baseSeed + TONE_SEED_OFFSETS[tone]}
            result="grain"
          />
          <feColorMatrix
            in="grain"
            type="matrix"
            values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 0.22 0.78"
            result="alphaMask"
          />
          <feComposite in="SourceGraphic" in2="alphaMask" operator="in" />
        </filter>
      ))}

      <marker
        id={ids.arrowUpId}
        viewBox="0 0 8 8"
        refX={4}
        refY={0.8}
        markerWidth={8}
        markerHeight={8}
        markerUnits="userSpaceOnUse"
        orient="0"
      >
        <path
          d="M 1.3 6.6 L 4.0 0.8 L 6.7 6.6"
          fill="none"
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1.1}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </marker>

      <marker
        id={ids.arrowRightId}
        viewBox="0 0 8 8"
        refX={7.2}
        refY={4}
        markerWidth={8}
        markerHeight={8}
        markerUnits="userSpaceOnUse"
        orient="0"
      >
        <path
          d="M 1.4 1.3 L 7.2 4.0 L 1.4 6.7"
          fill="none"
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1.1}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </marker>
    </defs>
  );
}

export interface LabelCollisionItem {
  readonly id: string;
  readonly y: number;
}

function isOnTenthGrid(x: number): boolean {
  return (
    Number.isFinite(x) &&
    Math.abs(x) < 1e12 &&
    Math.abs(x * 10 - Math.round(x * 10)) < 1e-9
  );
}

function normaliseZero(v: number): number {
  return v === 0 ? 0 : v;
}

function spreadEvenly(
  sorted: readonly { id: string }[],
  low: number,
  high: number,
): Map<string, number> {
  const result = new Map<string, number>();
  const n = sorted.length;
  if (n === 0) return result;
  if (n === 1) {
    result.set(sorted[0].id, normaliseZero(low / 2 + high / 2));
    return result;
  }
  const denom = n - 1;
  for (let i = 0; i < n; i += 1) {
    const t = i / denom;
    const raw = i === 0 ? low : i === n - 1 ? high : low * (1 - t) + high * t;
    const clamped = Math.min(high, Math.max(low, raw));
    result.set(sorted[i].id, normaliseZero(clamped));
  }
  return result;
}

/**
 * Deterministic O(n log n) box-constrained Pool-Adjacent-Violators (PAVA)
 * 1D vertical label collision solver with tenth-grid precision lock.
 *
 * Guarantees:
 * - Preserves input target ordering (stable tie-breaking by input order)
 * - Clamps every coordinate strictly within [min(minY, maxY), max(minY, maxY)]
 * - Guarantees p[i+1] - p[i] >= minGap whenever feasible, both raw and after r1()
 * - Distributes evenly across [low, high] without overflow when overcrowded
 * - Deduplicates repeated IDs before solving so no phantom gap holes appear
 */
export function solveLabelCollisions(
  items: readonly LabelCollisionItem[],
  minGap: number,
  minY: number,
  maxY: number,
): Map<string, number> {
  const result = new Map<string, number>();
  if (!items || items.length === 0) {
    return result;
  }

  const finMin = typeof minY === "number" && Number.isFinite(minY);
  const finMax = typeof maxY === "number" && Number.isFinite(maxY);
  let low: number;
  let high: number;
  if (finMin && finMax) {
    low = Math.min(minY, maxY);
    high = Math.max(minY, maxY);
  } else if (finMin) {
    low = minY;
    high = minY;
  } else if (finMax) {
    low = maxY;
    high = maxY;
  } else {
    low = 0;
    high = 0;
  }

  const gap =
    typeof minGap === "number" && Number.isFinite(minGap) && minGap > 0
      ? minGap
      : 0;

  // Deduplicate IDs before solving (last-write-wins matching Map semantics).
  const dedup = new Map<string, { id: string; rawY: number; order: number }>();
  const mid = low / 2 + high / 2;

  for (let idx = 0; idx < items.length; idx += 1) {
    const item = items[idx];
    let rawY: number;
    if (typeof item.y !== "number" || Number.isNaN(item.y)) {
      rawY = mid;
    } else if (item.y === Infinity) {
      rawY = high;
    } else if (item.y === -Infinity) {
      rawY = low;
    } else {
      rawY = item.y;
    }
    dedup.set(item.id, { id: item.id, rawY, order: idx });
  }

  const entries = Array.from(dedup.values());
  const n = entries.length;

  if (n === 1) {
    const clamped = Math.min(high, Math.max(low, entries[0].rawY));
    result.set(entries[0].id, normaliseZero(clamped));
    return result;
  }

  // Sort before clamping so out-of-bounds items preserve their relative order.
  const sorted = entries.toSorted((a, b) => {
    if (a.rawY !== b.rawY) {
      return a.rawY - b.rawY;
    }
    return a.order - b.order;
  });

  if (gap === 0) {
    for (const entry of sorted) {
      const clamped = Math.min(high, Math.max(low, entry.rawY));
      result.set(entry.id, normaliseZero(clamped));
    }
    return result;
  }

  const candidateTenthGrid =
    isOnTenthGrid(gap) && isOnTenthGrid(low) && isOnTenthGrid(high);
  const low10 = candidateTenthGrid ? Math.round(low * 10) : 0;
  const high10 = candidateTenthGrid ? Math.round(high * 10) : 0;
  const gap10 = candidateTenthGrid ? Math.round(gap * 10) : 0;
  const useTenthGrid =
    candidateTenthGrid &&
    low10 / 10 >= low &&
    high10 / 10 <= high &&
    gap10 / 10 >= gap;

  let overcrowded: boolean;
  if (useTenthGrid) {
    overcrowded = (n - 1) * gap10 > high10 - low10;
  } else {
    const span = high - low;
    if (Number.isFinite(span)) {
      overcrowded = span / (n - 1) < gap;
    } else {
      overcrowded = high / (n - 1) - low / (n - 1) < gap;
    }
  }

  if (overcrowded) {
    return spreadEvenly(sorted, low, high);
  }

  // Shifted targets z[i] = clamp(y[i], low, high) - i * gap.
  const z: number[] = new Array<number>(n);
  for (let i = 0; i < n; i += 1) {
    const clampedTarget = Math.min(high, Math.max(low, sorted[i].rawY));
    const shifted = clampedTarget - i * gap;
    if (!Number.isFinite(shifted)) {
      return spreadEvenly(sorted, low, high);
    }
    z[i] = shifted;
  }

  // Box-constrained PAVA with overflow-free running weighted means.
  interface PavaBlock {
    start: number;
    end: number;
    count: number;
    mean: number;
  }

  const blocks: PavaBlock[] = [];
  for (let i = 0; i < n; i += 1) {
    blocks.push({ start: i, end: i, count: 1, mean: z[i] });
    while (
      blocks.length >= 2 &&
      blocks[blocks.length - 2].mean > blocks[blocks.length - 1].mean
    ) {
      const curr = blocks.pop()!;
      const prev = blocks[blocks.length - 1];
      const total = prev.count + curr.count;
      prev.mean = prev.mean + (curr.mean - prev.mean) * (curr.count / total);
      prev.count = total;
      prev.end = curr.end;
    }
  }

  if (useTenthGrid) {
    const upperQ10 = high10 - (n - 1) * gap10;
    for (const blk of blocks) {
      const q10 = Math.min(
        upperQ10,
        Math.max(low10, Math.round(blk.mean * 10)),
      );
      for (let i = blk.start; i <= blk.end; i += 1) {
        const pos = (q10 + i * gap10) / 10;
        result.set(sorted[i].id, normaliseZero(pos));
      }
    }
    return result;
  }

  const upperQ = high - (n - 1) * gap;
  if (!Number.isFinite(upperQ)) {
    return spreadEvenly(sorted, low, high);
  }

  for (const blk of blocks) {
    const clampedQ = Math.min(upperQ, Math.max(low, blk.mean));
    for (let i = blk.start; i <= blk.end; i += 1) {
      const pos = Math.min(high, Math.max(low, clampedQ + i * gap));
      result.set(sorted[i].id, normaliseZero(pos));
    }
  }

  return result;
}

export interface IsolatedPoint {
  readonly x: number;
  readonly y: number;
  readonly index: number;
}

interface ValidRunPoint {
  readonly x: number;
  readonly y: number;
  readonly index: number;
}

function partitionValidRuns(
  points: readonly { x: number; y: number | null }[],
): ValidRunPoint[][] {
  const runs: ValidRunPoint[][] = [];
  let current: ValidRunPoint[] = [];

  for (let i = 0; i < points.length; i += 1) {
    const pt = points[i];
    const isValid =
      pt !== null &&
      pt !== undefined &&
      typeof pt.x === "number" &&
      Number.isFinite(pt.x) &&
      typeof pt.y === "number" &&
      Number.isFinite(pt.y);

    if (isValid) {
      current.push({ x: pt.x, y: pt.y as number, index: i });
    } else if (current.length > 0) {
      runs.push(current);
      current = [];
    }
  }

  if (current.length > 0) {
    runs.push(current);
  }

  return runs;
}

/**
 * Splits a series at null or non-finite coordinates into separate SVG path `d`
 * strings strictly for contiguous valid runs of length >= 2. Never interpolates
 * across missing observations.
 */
export function splitPathByNulls(
  points: readonly { x: number; y: number | null }[],
): string[] {
  const runs = partitionValidRuns(points);
  const paths: string[] = [];

  for (const run of runs) {
    if (run.length < 2) {
      continue;
    }
    const commands: string[] = [`M ${r1(run[0].x)} ${r1(run[0].y)}`];
    for (let i = 1; i < run.length; i += 1) {
      commands.push(`L ${r1(run[i].x)} ${r1(run[i].y)}`);
    }
    paths.push(commands.join(" "));
  }

  return paths;
}

/**
 * Extracts isolated single valid observations (contiguous run length === 1)
 * flanked by nulls, non-finite values, or array boundaries so renderers display
 * visible markers instead of silently dropping them.
 */
export function extractIsolatedPoints(
  points: readonly { x: number; y: number | null }[],
): IsolatedPoint[] {
  const runs = partitionValidRuns(points);
  const isolated: IsolatedPoint[] = [];

  for (const run of runs) {
    if (run.length === 1) {
      isolated.push({
        x: r1(run[0].x),
        y: r1(run[0].y),
        index: run[0].index,
      });
    }
  }

  return isolated;
}

/**
 * Builds closed area polygon SVG path `d` strings anchored at `baselineY` for
 * each contiguous valid run of length >= 2. Guarantees watercolour area washes
 * break cleanly across missing data gaps.
 */
export function splitAreaPathsByNulls(
  points: readonly { x: number; y: number | null }[],
  baselineY: number,
): string[] {
  if (typeof baselineY !== "number" || !Number.isFinite(baselineY)) {
    return [];
  }
  const runs = partitionValidRuns(points);
  const baseY = r1(baselineY);
  const polygons: string[] = [];

  for (const run of runs) {
    if (run.length < 2) {
      continue;
    }
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = baseY;
    let maxY = baseY;
    for (let i = 0; i < run.length; i += 1) {
      const px = r1(run[i].x);
      const py = r1(run[i].y);
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    // Skip zero-width (duplicate X) or zero-height (flat along baseline) runs
    // post-r1 so filterUnits="objectBoundingBox" never collapses on 0-area paths.
    if (maxX - minX < 0.05 || maxY - minY < 0.05) {
      continue;
    }
    const firstX = r1(run[0].x);
    const lastX = r1(run[run.length - 1].x);
    const commands: string[] = [`M ${firstX} ${baseY}`];
    for (let i = 0; i < run.length; i += 1) {
      commands.push(`L ${r1(run[i].x)} ${r1(run[i].y)}`);
    }
    commands.push(`L ${lastX} ${baseY} Z`);
    polygons.push(commands.join(" "));
  }

  return polygons;
}

function pow10Clean(exp: number): number {
  return Number(`1e${exp}`);
}

function buildLinearFallbackTicks(
  effLo: number,
  effHi: number,
  forceZero: boolean,
): number[] {
  const a = normaliseZero(effLo);
  const b = normaliseZero(effHi);
  if (a < b) {
    const out: number[] = [a];
    if (a < 0 && b > 0) {
      const halfA = normaliseZero(a / 2);
      const halfB = normaliseZero(b / 2);
      if (halfA > a && halfA < 0) out.push(halfA);
      out.push(0);
      if (halfB > 0 && halfB < b) out.push(halfB);
    } else if (forceZero && a === 0) {
      const mid = normaliseZero(b / 2);
      if (mid > a && mid < b) out.push(mid);
    } else if (forceZero && b === 0) {
      const mid = normaliseZero(a / 2);
      if (mid > a && mid < b) out.push(mid);
    }
    out.push(b);
    return out;
  }
  if (a === 0) {
    return [0, 1];
  }
  const pad = Math.abs(a) * 0.1 || 1;
  const candLo = a - pad;
  const candHi = a + pad;
  if (Number.isFinite(candLo) && Number.isFinite(candHi) && candLo < candHi) {
    const out: number[] = [normaliseZero(candLo)];
    if (forceZero && candLo < 0 && candHi > 0) {
      out.push(0);
    }
    out.push(normaliseZero(candHi));
    return out;
  }
  if (a > 0) {
    return [normaliseZero(a * 0.8), a];
  }
  return [a, normaliseZero(a * 0.8)];
}

/**
 * Heckbert / Wilkinson nice axis tick generator with {1, 2, 2.5, 5, 10} steps.
 * Guarantees strictly ascending finite ticks covering the domain, zero -0,
 * near-flat domain expansion, overflow-safe stepping, and optional forceZero.
 */
export function computeNiceTicks(
  min: number,
  max: number,
  targetCount = 5,
  forceZero = false,
): number[] {
  const finMin = typeof min === "number" && Number.isFinite(min);
  const finMax = typeof max === "number" && Number.isFinite(max);

  let lo: number;
  let hi: number;
  if (finMin && finMax) {
    lo = Math.min(min, max);
    hi = Math.max(min, max);
  } else if (finMin) {
    lo = min;
    hi = min;
  } else if (finMax) {
    lo = max;
    hi = max;
  } else {
    lo = 0;
    hi = 1;
  }

  if (forceZero) {
    lo = Math.min(0, lo);
    hi = Math.max(0, hi);
  }

  const effLo = lo;
  const effHi = hi;

  const count =
    typeof targetCount === "number" && Number.isFinite(targetCount)
      ? Math.max(2, Math.min(20, Math.round(targetCount)))
      : 5;

  const rawSpan = hi - lo;
  const maxAbs = Math.max(Math.abs(lo), Math.abs(hi));
  const isNearFlat =
    lo === hi || (Number.isFinite(rawSpan) && rawSpan <= maxAbs * 1e-12);

  if (isNearFlat) {
    const mid = lo / 2 + hi / 2;
    if (mid === 0) {
      lo = 0;
      hi = 1;
    } else {
      const pad = Math.abs(mid) * 0.1 || 1;
      const candLo = mid - pad;
      const candHi = mid + pad;
      if (Number.isFinite(candLo) && Number.isFinite(candHi) && candLo < candHi) {
        lo = Math.min(effLo, candLo);
        hi = Math.max(effHi, candHi);
      } else if (mid > 0) {
        lo = mid * 0.8;
        hi = effHi;
      } else {
        lo = effLo;
        hi = mid * 0.8;
      }
    }
    if (forceZero) {
      lo = Math.min(0, lo);
      hi = Math.max(0, hi);
    }
  }

  const span = hi - lo;
  const roughStep = Number.isFinite(span)
    ? span / (count - 1)
    : hi / (count - 1) - lo / (count - 1);

  if (!Number.isFinite(roughStep) || roughStep <= 0) {
    return buildLinearFallbackTicks(effLo, effHi, forceZero);
  }

  const exponent = Math.floor(Math.log10(roughStep));
  const magnitude = pow10Clean(exponent);
  if (!Number.isFinite(magnitude) || magnitude <= 0) {
    return buildLinearFallbackTicks(effLo, effHi, forceZero);
  }
  const fraction = roughStep / magnitude;

  let niceFraction: number;
  if (fraction <= 1.2) {
    niceFraction = 1;
  } else if (fraction <= 2.1) {
    niceFraction = 2;
  } else if (fraction <= 3.0) {
    niceFraction = 2.5;
  } else if (fraction <= 6.5) {
    niceFraction = 5;
  } else {
    niceFraction = 10;
  }

  const step = niceFraction * magnitude;
  if (!Number.isFinite(step) || step <= 0) {
    return buildLinearFallbackTicks(effLo, effHi, forceZero);
  }

  const stepDecimals = Math.max(
    0,
    -Math.floor(Math.log10(step)) + (niceFraction === 2.5 ? 1 : 0),
  );

  const clean = (v: number): number => {
    if (!Number.isFinite(v)) {
      return v;
    }
    if (Math.abs(v) < step * 1e-9) {
      return 0;
    }
    if (stepDecimals <= 15 && Math.abs(v) < 1e20) {
      const rounded = Number(v.toFixed(stepDecimals));
      return rounded === 0 ? 0 : rounded;
    }
    const precise = Number(v.toPrecision(15));
    return precise === 0 ? 0 : precise;
  };

  let startIdx = Math.floor(lo / step + 1e-12);
  if (Number.isFinite(startIdx * step) && clean(startIdx * step) > lo) {
    startIdx -= 1;
  }

  let endIdx = Math.ceil(hi / step - 1e-12);
  if (Number.isFinite(endIdx * step) && clean(endIdx * step) < hi) {
    endIdx += 1;
  }

  const stepCount = Math.round(endIdx - startIdx);
  if (
    !Number.isSafeInteger(startIdx) ||
    !Number.isSafeInteger(endIdx) ||
    stepCount <= 0 ||
    stepCount > 100
  ) {
    return buildLinearFallbackTicks(effLo, effHi, forceZero);
  }

  const ticks: number[] = [];
  for (let k = 0; k <= stepCount; k += 1) {
    const idx = startIdx + k;
    const raw = idx * step;
    const val = Number.isFinite(raw)
      ? clean(raw)
      : idx < 0
        ? normaliseZero(effLo)
        : normaliseZero(effHi);
    if (Number.isFinite(val) && (ticks.length === 0 || val > ticks[ticks.length - 1])) {
      ticks.push(normaliseZero(val));
    }
  }

  if (ticks.length === 0 || ticks[0] > effLo) {
    ticks.unshift(normaliseZero(effLo));
  }
  if (ticks[ticks.length - 1] < effHi) {
    ticks.push(normaliseZero(effHi));
  }

  const strictTicks: number[] = [];
  for (const t of ticks) {
    if (!Number.isFinite(t)) continue;
    const nt = normaliseZero(t);
    if (strictTicks.length === 0 || nt > strictTicks[strictTicks.length - 1]) {
      strictTicks.push(nt);
    }
  }

  if (forceZero && !strictTicks.includes(0) && effLo <= 0 && effHi >= 0) {
    strictTicks.push(0);
    strictTicks.sort((a, b) => a - b);
  }

  if (strictTicks.length < 2) {
    return buildLinearFallbackTicks(effLo, effHi, forceZero);
  }

  return strictTicks;
}

/**
 * Logarithmic base-10 tick generator with 1-2-5 subdivisions on single-decade
 * spans and automatic decade striding on ultra-wide ranges. Safely falls back
 * to [1, 10] when given non-positive or non-finite inputs, and guarantees
 * exact decimal-exponent values, strict coverage, and length >= 2 across the
 * full IEEE-754 positive range.
 */
export function computeLogTicks(min: number, max: number): number[] {
  const posMin = typeof min === "number" && Number.isFinite(min) && min > 0;
  const posMax = typeof max === "number" && Number.isFinite(max) && max > 0;

  let lo: number;
  let hi: number;
  if (posMin && posMax) {
    lo = Math.min(min, max);
    hi = Math.max(min, max);
  } else if (posMin) {
    lo = min;
    hi = min;
  } else if (posMax) {
    lo = max;
    hi = max;
  } else {
    return [1, 10];
  }

  const origLo = lo;
  const origHi = hi;

  if (lo === hi) {
    const lower = lo / 2;
    const upper = hi * 2;
    lo = Number.isFinite(lower) && lower > 0 ? lower : lo;
    hi = Number.isFinite(upper) && upper > lo ? upper : hi;
  }

  let minExp = Math.max(-323, Math.min(308, Math.floor(Math.log10(lo))));
  while (minExp > -323 && pow10Clean(minExp) > lo) {
    minExp -= 1;
  }

  let maxExp = Math.max(-323, Math.min(308, Math.ceil(Math.log10(hi))));
  while (maxExp < 308 && pow10Clean(maxExp) < hi) {
    maxExp += 1;
  }

  if (maxExp <= minExp) {
    if (maxExp < 308) {
      maxExp = minExp + 1;
    } else {
      minExp = maxExp - 1;
    }
  }

  const decades = maxExp - minExp;
  let ticks: number[];

  if (decades === 1) {
    const mults = [1, 2, 5, 10];
    const candidates = mults
      .map((m) => Number(`${m}e${minExp}`))
      .filter((v) => Number.isFinite(v) && v > 0);

    let startIdx = 0;
    for (let i = candidates.length - 1; i >= 0; i -= 1) {
      if (candidates[i] <= lo * (1 + 1e-12)) {
        startIdx = i;
        break;
      }
    }

    let endIdx = candidates.length - 1;
    for (let i = 0; i < candidates.length; i += 1) {
      if (candidates[i] >= hi * (1 - 1e-12)) {
        endIdx = i;
        break;
      }
    }

    // Strictly cover [lo, hi] without slack drift.
    while (startIdx > 0 && candidates[startIdx] > lo) {
      startIdx -= 1;
    }
    while (endIdx < candidates.length - 1 && candidates[endIdx] < hi) {
      endIdx += 1;
    }

    if (endIdx <= startIdx) {
      if (endIdx < candidates.length - 1) {
        endIdx += 1;
      } else if (startIdx > 0) {
        startIdx -= 1;
      }
    }

    ticks = candidates.slice(startIdx, endIdx + 1);
  } else if (decades <= 6) {
    ticks = [];
    for (let e = minExp; e <= maxExp; e += 1) {
      ticks.push(pow10Clean(e));
    }
  } else {
    const stride = Math.ceil(decades / 6);
    ticks = [];
    for (let e = minExp; e <= maxExp; e += stride) {
      ticks.push(pow10Clean(e));
    }
    const topTick = pow10Clean(maxExp);
    if (ticks.length === 0 || ticks[ticks.length - 1] < topTick) {
      ticks.push(topTick);
    }
  }

  // Strictly cover extreme IEEE-754 subnormals (< 1e-323) and > 1e308 (e.g. MAX_VALUE).
  if (ticks.length === 0 || ticks[0] > origLo) {
    ticks.unshift(origLo);
  }
  if (ticks[ticks.length - 1] < origHi) {
    ticks.push(origHi);
  }

  const strictTicks: number[] = [];
  for (const t of ticks) {
    if (!Number.isFinite(t) || t <= 0) continue;
    if (strictTicks.length === 0 || t > strictTicks[strictTicks.length - 1]) {
      strictTicks.push(t);
    }
  }

  if (strictTicks.length < 2) {
    return origLo < origHi ? [origLo, origHi] : [1, 10];
  }

  return strictTicks;
}

/**
 * Computes the minimal decimal precision needed to distinguish a tick array
 * without trailing `.0` clutter (Craft Law #5), including scientific notation.
 */
export function getTickDecimals(ticks: readonly number[]): number {
  let maxDecimals = 0;
  for (const tick of ticks) {
    if (!Number.isFinite(tick) || tick === 0) continue;
    const text = String(tick);
    const expMatch = /^[-+]?(\d+)(?:\.(\d+))?[eE]([+-]?\d+)$/.exec(text);
    if (expMatch) {
      const fracLen = expMatch[2]?.length ?? 0;
      const exp = Number(expMatch[3]);
      if (exp < 0) {
        maxDecimals = Math.max(maxDecimals, fracLen - exp);
      }
      continue;
    }
    const dotIdx = text.indexOf(".");
    if (dotIdx !== -1) {
      maxDecimals = Math.max(maxDecimals, text.length - dotIdx - 1);
    }
  }
  return Math.min(12, maxDecimals);
}

/**
 * Formats axis tick numbers concisely across both ordinary and extreme scales
 * (tiny `< 1e-4` or large `>= 1e9`), using true Unicode minus (`−`) on both
 * negative values and negative scientific exponents.
 */
export function formatAxisTickNumber(
  value: number,
  decimals: number,
  useGrouping = true,
): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return EM_DASH;
  }
  if (value === 0) {
    return "0";
  }
  const absVal = Math.abs(value);
  if (absVal < 1e-4 || absVal >= 1e9) {
    const sign = value < 0 ? UNICODE_MINUS : "";
    const rawExp = absVal.toExponential();
    const rawParts = /^(\d+)(?:\.(\d+))?e([+-]\d+)$/.exec(rawExp);
    if (rawParts) {
      const fracLen = rawParts[2]?.length ?? 0;
      const expStr = fracLen <= 12 ? rawExp : absVal.toExponential(6);
      const parts = /^(\d+(?:\.\d+)?)e([+-]\d+)$/.exec(expStr);
      if (parts) {
        const rawMantissa = parts[1];
        const mantissa = rawMantissa.includes(".")
          ? rawMantissa.replace(/0+$/, "").replace(/\.$/, "")
          : rawMantissa;
        const expNum = Number(parts[2]);
        const expSign = expNum < 0 ? UNICODE_MINUS : "+";
        return `${sign}${mantissa}e${expSign}${Math.abs(expNum)}`;
      }
    }
  }
  const safeDec =
    typeof decimals === "number" && Number.isFinite(decimals)
      ? Math.min(12, Math.max(0, Math.trunc(decimals)))
      : 0;
  return formatNumber(value, { decimals: safeDec, useGrouping });
}

const TEMPORAL_YEAR_RE = /^(\d{4})$/;
const TEMPORAL_QUARTER_RE = /^(\d{4})-[Qq]([1-4])$/;
const TEMPORAL_MONTH_RE = /^(\d{4})-(\d{2})$/;
const TEMPORAL_DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;

/**
 * Parses deterministic temporal labels ("YYYY", "YYYY-Qn", "YYYY-MM",
 * "YYYY-MM-DD") into UTC fractional years (e.g. "2025-Q4" -> 2025.75),
 * returning null for non-temporal or invalid calendar strings.
 */
export function parseTemporalX(value: string): number | null {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  if (trimmed.length === 0) {
    return null;
  }

  const yearMatch = TEMPORAL_YEAR_RE.exec(trimmed);
  if (yearMatch) {
    const yr = Number(yearMatch[1]);
    return yr >= 100 && yr <= 9999 ? yr : null;
  }

  const quarterMatch = TEMPORAL_QUARTER_RE.exec(trimmed);
  if (quarterMatch) {
    const yr = Number(quarterMatch[1]);
    const q = Number(quarterMatch[2]);
    if (yr < 100 || yr > 9999) return null;
    return yr + (q - 1) * 0.25;
  }

  const monthMatch = TEMPORAL_MONTH_RE.exec(trimmed);
  if (monthMatch) {
    const yr = Number(monthMatch[1]);
    const mo = Number(monthMatch[2]);
    if (yr < 100 || yr > 9999 || mo < 1 || mo > 12) return null;
    return yr + (mo - 1) / 12;
  }

  const dateMatch = TEMPORAL_DATE_RE.exec(trimmed);
  if (dateMatch) {
    const yr = Number(dateMatch[1]);
    const mo = Number(dateMatch[2]);
    const dy = Number(dateMatch[3]);
    if (yr < 100 || yr > 9999 || mo < 1 || mo > 12 || dy < 1 || dy > 31) {
      return null;
    }
    const dt = new Date(Date.UTC(yr, mo - 1, dy));
    if (
      dt.getUTCFullYear() !== yr ||
      dt.getUTCMonth() !== mo - 1 ||
      dt.getUTCDate() !== dy
    ) {
      return null;
    }
    const yearStart = Date.UTC(yr, 0, 1);
    const nextYearStart = Date.UTC(yr + 1, 0, 1);
    return yr + (dt.getTime() - yearStart) / (nextYearStart - yearStart);
  }

  return null;
}

/**
 * Truncates text cleanly using Unicode code points (preserving astral surrogate
 * pairs) and appends Unicode ellipsis ('…') when shortened.
 */
export function truncateLabel(text: string, maxChars: number): string {
  if (
    typeof text !== "string" ||
    typeof maxChars !== "number" ||
    Number.isNaN(maxChars)
  ) {
    return "";
  }
  const safeText =
    typeof text.toWellFormed === "function" ? text.toWellFormed() : text;
  if (maxChars === Number.POSITIVE_INFINITY) {
    return safeText;
  }
  const limit = Math.trunc(maxChars);
  if (limit <= 0) {
    return "";
  }
  const chars = Array.from(safeText);
  if (chars.length <= limit) {
    return safeText;
  }
  if (limit === 1) {
    return "\u2026";
  }
  return `${chars.slice(0, limit - 1).join("").trimEnd()}\u2026`;
}

// Shared Chart Data Contracts & Pure ReplicationChartSpec Adapter
export interface DcoLinePoint {
  readonly x: string;
  readonly y: number | null;
}

export interface DcoLineSeries {
  readonly id: string;
  readonly label: string;
  readonly role: ReplicationSeriesRole;
  readonly points: readonly DcoLinePoint[];
  readonly tone?: WatercolourTone;
  readonly areaWash?: boolean;
  readonly seriesId?: string;
}

export interface DcoRegimeMarker {
  readonly x: string;
  readonly label: string;
}

export interface DcoLineCallout {
  readonly x: string;
  readonly y: number;
  readonly title: string;
  readonly subtitle?: string;
}

export interface AdaptedLineChartProps {
  readonly series: DcoLineSeries[];
  readonly focalTone: WatercolourTone;
  readonly xLabel: string;
  readonly yLabel: string;
  readonly yUnit: string;
  readonly zeroBaseline: boolean;
  readonly originalWindowBand: readonly [string, string] | null;
  readonly regimeMarkers: DcoRegimeMarker[];
  readonly callouts: DcoLineCallout[];
}

function isNonNullObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function replicationSpecToLineProps(
  spec: ReplicationChartSpec,
  verdict?: ReplicationVerdict,
): AdaptedLineChartProps {
  const focalTone: WatercolourTone = verdict ? verdictToTone(verdict) : "sage";
  const rawSeries = Array.isArray(spec?.series) ? spec.series : [];
  const rawMarkers = Array.isArray(spec?.regime_markers)
    ? spec.regime_markers
    : [];
  const rawCallouts = Array.isArray(spec?.callouts) ? spec.callouts : [];
  const rawBand = spec?.original_window_band;
  const validBand: readonly [string, string] | null =
    Array.isArray(rawBand) &&
    rawBand.length >= 2 &&
    typeof rawBand[0] === "string" &&
    typeof rawBand[1] === "string"
      ? [rawBand[0], rawBand[1]]
      : null;

  return {
    series: rawSeries
      .filter(
        (s): s is ReplicationChartSpec["series"][number] => isNonNullObject(s),
      )
      .map((s) => ({
        id: s.id,
        label: s.label,
        role: s.role,
        points: Array.isArray(s.points)
          ? s.points
              .filter(
                (pt): pt is ReplicationChartSpec["series"][number]["points"][number] =>
                  isNonNullObject(pt),
              )
              .map((pt) => ({ x: pt.x, y: pt.y }))
          : [],
      })),
    focalTone,
    xLabel: typeof spec?.x_label === "string" ? spec.x_label : "",
    yLabel: typeof spec?.y_label === "string" ? spec.y_label : "",
    yUnit: typeof spec?.y_unit === "string" ? spec.y_unit : "",
    zeroBaseline: Boolean(spec?.zero_baseline),
    originalWindowBand: validBand,
    regimeMarkers: rawMarkers
      .filter(
        (m): m is ReplicationChartSpec["regime_markers"][number] =>
          isNonNullObject(m),
      )
      .map((m) => ({
        x: m.x,
        label: m.label,
      })),
    callouts: rawCallouts
      .filter(
        (c): c is ReplicationChartSpec["callouts"][number] =>
          isNonNullObject(c),
      )
      .map((c) => ({
        x: c.x,
        y: c.y,
        title: c.title,
        subtitle: c.subtitle,
      })),
  };
}
