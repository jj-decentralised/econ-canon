import type { ReactNode } from "react";
import { UNICODE_MINUS, formatPercent } from "@/lib/format";
import type { EvolutionSmallMultipleGroup, ReplicationVerdict } from "@/lib/types";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  DCO_SVG_NUMERIC_STYLE,
  TONE_TOKENS,
  WatercolourDefs,
  computeNiceTicks,
  formatAxisTickNumber,
  getTickDecimals,
  normaliseLinearRatio,
  parseTemporalX,
  r1,
  splitAreaPathsByNulls,
  truncateLabel,
  useWatercolourIds,
  verdictToTone,
  type WatercolourTone,
} from "./watercolour";

export type DcoSmallMultiplePoint =
  | { readonly year: number; readonly value: number | null }
  | { readonly x: number | string; readonly y: number | null };

export interface DcoSmallMultiplePanel {
  readonly id?: string;
  readonly label: string;
  readonly subtitle?: string;
  readonly verdict?: ReplicationVerdict;
  readonly tone?: WatercolourTone;
  readonly linkedReplicationSlug?: string;
  /** Direct structural alias for `EvolutionSmallMultipleGroup['panels'][number]['linked_replication_slug']`. */
  readonly linked_replication_slug?: string;
  readonly points: readonly DcoSmallMultiplePoint[];
  /** Optional horizontal reference value drawn inside the locked shared Y-scale. */
  readonly referenceValue?: number | null;
}

export interface DcoSmallMultipleRegimeMarker {
  readonly x: number | string;
  readonly label: string;
}

export interface DcoSmallMultiplesProps extends DcoPlateMetaProps {
  readonly panels?: readonly DcoSmallMultiplePanel[];
  /** Optional convenience prop accepting an `EvolutionSmallMultipleGroup` verbatim. */
  readonly group?: EvolutionSmallMultipleGroup;
  /** Strictly locked shared Y-domain [min, max] applied identically across every panel. */
  readonly sharedDomain?: readonly [number, number];
  /** Grid column count (1..4). Auto-derived from panel count when omitted. */
  readonly columns?: 1 | 2 | 3 | 4;
  /** Optional shared X-domain [minX, maxX]; auto-derived globally when omitted. */
  readonly xDomain?: readonly [number, number];
  /** Optional warm-stone shaded original study period band repeated across panels. */
  readonly originalWindowBand?: readonly [number | string, number | string] | null;
  /** Optional vertical dotted regime markers repeated across panels. */
  readonly regimeMarkers?: readonly DcoSmallMultipleRegimeMarker[];
  /** Optional numeric regime years repeated across panels. */
  readonly regimeYears?: readonly number[];
  readonly yUnit?: string;
  readonly yIsPercent?: boolean;
  readonly xLabel?: string;
  readonly decimals?: number;
  /** Render grouped clipped watercolour area washes beneath each curve. Default: true */
  readonly showAreaWash?: boolean;
  readonly zeroBaseline?: boolean;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

const VERDICT_BADGE_TEXT: Record<ReplicationVerdict, string> = {
  Confirmed: "\u25CF Confirmed",
  "Partially Confirmed / Attenuated": "\u25D1 Partial",
  "Regime Shifted / Evolved": "\u25D0 Evolved",
  "Refuted / Reversed": "\u2715 Reversed",
  "Data Revised / Method Contested": "\u25B2 Contested",
};

const SMALL_MULTIPLES_DRAW_ORDER: readonly WatercolourTone[] = [
  "stone",
  "slate",
  "peach",
  "sage",
  "rose",
] as const;

function isNonNullObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function resolveTone(tone: WatercolourTone | undefined, fallback: WatercolourTone): WatercolourTone {
  if (tone && Object.hasOwn(TONE_TOKENS, tone)) {
    return tone;
  }
  return Object.hasOwn(TONE_TOKENS, fallback) ? fallback : "stone";
}

function parseNumericCoord(raw: number | string): number | null {
  if (typeof raw === "number") {
    return Number.isFinite(raw) ? raw : null;
  }
  if (typeof raw === "string") {
    const temporal = parseTemporalX(raw);
    if (temporal !== null) {
      return temporal;
    }
    const trimmed = raw.trim();
    if (trimmed.length === 0) return null;
    const asNum = Number(trimmed);
    return Number.isFinite(asNum) ? asNum : null;
  }
  return null;
}

function extractPointCoords(
  pt: DcoSmallMultiplePoint,
): { rawX: number | string; value: number | null } | null {
  if (!isNonNullObject(pt)) return null;
  if ("year" in pt) {
    const rawYear = pt.year;
    const rawVal = pt.value;
    if (typeof rawYear !== "number" || !Number.isFinite(rawYear)) {
      return null;
    }
    const val =
      typeof rawVal === "number" && Number.isFinite(rawVal) ? rawVal : null;
    return { rawX: rawYear, value: val };
  }
  if ("x" in pt) {
    const rawX = pt.x;
    const rawY = pt.y;
    if (typeof rawX !== "number" && typeof rawX !== "string") {
      return null;
    }
    if (typeof rawX === "number" && !Number.isFinite(rawX)) {
      return null;
    }
    const val = typeof rawY === "number" && Number.isFinite(rawY) ? rawY : null;
    return { rawX, value: val };
  }
  return null;
}

function deriveColumns(
  explicitColumns: number | undefined,
  panelCount: number,
): number {
  if (
    typeof explicitColumns === "number" &&
    Number.isFinite(explicitColumns)
  ) {
    return Math.max(1, Math.min(4, Math.trunc(explicitColumns)));
  }
  if (panelCount <= 1) return 1;
  if (panelCount === 2 || panelCount === 4) return 2;
  if (panelCount === 7 || panelCount === 8) return 4;
  return 3;
}

function formatPanelTickY(
  val: number,
  decimals: number,
  isPercent: boolean,
): string {
  if (isPercent) {
    if (val !== 0 && (Math.abs(val) < 1e-4 || Math.abs(val) >= 1e9)) {
      return `${formatAxisTickNumber(val, decimals)}%`;
    }
    return formatPercent(val, { decimals: Math.min(12, decimals) });
  }
  return formatAxisTickNumber(val, decimals);
}

function formatPanelTickX(val: number, decimals: number): string {
  if (
    decimals === 0 &&
    Number.isFinite(val) &&
    Math.abs(val - Math.round(val)) < 1e-6 &&
    val >= 1000 &&
    val <= 9999
  ) {
    return String(Math.round(val));
  }
  const isCalendarYear = Math.abs(val) >= 1000 && Math.abs(val) <= 9999;
  return formatAxisTickNumber(val, decimals, !isCalendarYear);
}

function parseFormattedTickNumber(label: string): number {
  const normalised = label
    .replaceAll(UNICODE_MINUS, "-")
    .replaceAll(",", "")
    .replace(/%$/, "");
  return Number(normalised);
}

/**
 * Guarantees 100% unique axis tick labels (eliminating both adjacent and
 * non-adjacent duplicates from scientific precision fallbacks or fixed
 * decimals) while preserving exact domain endpoints whenever distinct.
 */
function deduplicateTicksByLabel<
  T extends { readonly value: number; readonly label: string },
>(ticks: readonly T[]): T[] {
  if (ticks.length <= 1) {
    return [...ticks];
  }
  const first = ticks[0];
  const last = ticks[ticks.length - 1];
  let keepFirst = true;
  let keepLast = last.label !== first.label;
  if (!keepLast) {
    const parsed = parseFormattedTickNumber(first.label);
    if (Number.isFinite(parsed)) {
      const errFirst = Math.abs(first.value - parsed);
      const errLast = Math.abs(last.value - parsed);
      if (Number.isFinite(errFirst) && Number.isFinite(errLast) && errLast < errFirst) {
        keepFirst = false;
        keepLast = true;
      }
    }
  }
  const seen = new Set<string>();
  if (keepFirst) seen.add(first.label);
  if (keepLast) seen.add(last.label);

  const out: T[] = [];
  if (keepFirst) {
    out.push(first);
  }
  for (let i = 1; i < ticks.length - 1; i += 1) {
    const tick = ticks[i];
    if (!seen.has(tick.label)) {
      seen.add(tick.label);
      out.push(tick);
    }
  }
  if (keepLast) {
    out.push(last);
  }
  return out;
}

interface FiniteDataPoint {
  readonly x: number;
  readonly y: number;
  readonly index: number;
}

interface ClippedDataSegment {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

type ClipEdge = "none" | "xMin" | "xMax" | "yMin" | "yMax";

interface DyadicFloat {
  readonly m: bigint;
  readonly e: number;
}

interface ClipBoundState {
  n: bigint;
  d: bigint;
  edge: ClipEdge;
}

const F64_MASK_52 = (1n << 52n) - 1n;
const F64_IMPLICIT_BIT = 1n << 52n;
const F64_CARRY_NORMAL = 1n << 53n;
const F64_SIGN_BIT = 1n << 63n;

/**
 * Losslessly decomposes any finite IEEE-754 binary64 number into its exact
 * dyadic rational representation `m * 2^e` (`e in [-1074, 971]`).
 */
function floatToDyadic(v: number): DyadicFloat {
  if (v === 0) {
    return { m: 0n, e: 0 };
  }
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, v, false);
  const bits = view.getBigUint64(0, false);
  const neg = (bits & F64_SIGN_BIT) !== 0n;
  const biasedExp = Number((bits >> 52n) & 0x7ffn);
  const frac = bits & F64_MASK_52;
  if (biasedExp === 0) {
    return { m: neg ? -frac : frac, e: -1074 };
  }
  const mantissa = F64_IMPLICIT_BIT | frac;
  return { m: neg ? -mantissa : mantissa, e: biasedExp - 1075 };
}

function bigIntBitLength(n: bigint): number {
  const hex = n.toString(16);
  const topNibble = Number.parseInt(hex[0], 16);
  return (hex.length - 1) * 4 + (32 - Math.clz32(topNibble));
}

/**
 * Converts exact rational `(num / den) * 2^exp2` (`den > 0n`) to its exact
 * IEEE-754 round-to-nearest-even binary64 double across the full normal and
 * subnormal exponent range.
 */
function rationalPow2ToNumber(num: bigint, den: bigint, exp2: number): number {
  if (num === 0n) {
    return 0;
  }
  const neg = num < 0n;
  const absNum = neg ? -num : num;
  const diff = bigIntBitLength(absNum) - bigIntBitLength(den);
  const geDiff =
    diff >= 0
      ? absNum >= den << BigInt(diff)
      : absNum << BigInt(-diff) >= den;
  const p = geDiff ? diff : diff - 1;
  const exp = exp2 + p;
  if (exp < -1075) {
    return 0;
  }
  if (exp > 1023) {
    return neg ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  }

  const ulpExp = exp >= -1022 ? exp - 52 : -1074;
  const shift = exp2 - ulpExp;
  const sNum = shift >= 0 ? absNum << BigInt(shift) : absNum;
  const sDen = shift >= 0 ? den : den << BigInt(-shift);
  let q = sNum / sDen;
  const rem = sNum % sDen;
  const twiceRem = rem << 1n;
  if (twiceRem > sDen || (twiceRem === sDen && (q & 1n) === 1n)) {
    q += 1n;
  }
  if (q === 0n) {
    return 0;
  }

  let bits: bigint;
  if (exp < -1022) {
    bits = (neg ? F64_SIGN_BIT : 0n) | q;
  } else {
    let biasedExp = exp + 1023;
    if (q === F64_CARRY_NORMAL) {
      q >>= 1n;
      biasedExp += 1;
    }
    if (biasedExp >= 2047) {
      return neg ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
    }
    bits = (neg ? F64_SIGN_BIT : 0n) | (BigInt(biasedExp) << 52n) | (q & F64_MASK_52);
  }
  const view = new DataView(new ArrayBuffer(8));
  view.setBigUint64(0, bits, false);
  return view.getFloat64(0, false);
}

function alignDyadicValues(values: readonly number[]): {
  readonly ints: readonly bigint[];
  readonly baseExp: number;
} {
  const dyadics = values.map(floatToDyadic);
  let minExp = Number.POSITIVE_INFINITY;
  for (const d of dyadics) {
    if (d.m !== 0n && d.e < minExp) {
      minExp = d.e;
    }
  }
  const baseExp = Number.isFinite(minExp) ? minExp : 0;
  const ints = dyadics.map((d) =>
    d.m === 0n ? 0n : d.m << BigInt(d.e - baseExp),
  );
  return { ints, baseExp };
}

/**
 * Exact overflow-, underflow-, and cancellation-free affine coordinate
 * evaluator. Computes `b(aTarget) = b0 + ((aTarget - a0) / (a1 - a0)) * (b1 - b0)`
 * via exact IEEE-754 dyadic BigInt rationals with single round-to-nearest-even
 * conversion and strict `[min(b0, b1), max(b0, b1)]` clamping.
 */
function evalOtherCoord(
  a0: number,
  b0: number,
  a1: number,
  b1: number,
  aTarget: number,
): number {
  if (
    !Number.isFinite(a0) ||
    !Number.isFinite(b0) ||
    !Number.isFinite(a1) ||
    !Number.isFinite(b1) ||
    !Number.isFinite(aTarget)
  ) {
    return b0;
  }
  if (b0 === b1 || a0 === a1 || aTarget === a0) {
    return b0;
  }
  if (aTarget === a1) {
    return b1;
  }
  const { ints: aInts } = alignDyadicValues([a0, a1, aTarget]);
  const { ints: bInts, baseExp: eb } = alignDyadicValues([b0, b1]);
  const [A0, A1, At] = aInts;
  const [B0, B1] = bInts;

  let den = A1 - A0;
  if (den === 0n) {
    return b0;
  }
  let num = B0 * (A1 - At) + B1 * (At - A0);
  if (den < 0n) {
    den = -den;
    num = -num;
  }
  const raw = rationalPow2ToNumber(num, den, eb);
  const bMin = Math.min(b0, b1);
  const bMax = Math.max(b0, b1);
  return Math.min(bMax, Math.max(bMin, raw));
}

/**
 * Exact overflow- and cancellation-free X-interval clipping of segment
 * `(x0, y0) -> (x1, y1)` against `[xMin, xMax]`. Evaluates each clipped
 * endpoint independently from the original unperturbed segment and never
 * solves crossings on non-straddled bounds.
 */
function clipSegmentToXRange(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  xMin: number,
  xMax: number,
): ClippedDataSegment | null {
  if (
    !Number.isFinite(x0) ||
    !Number.isFinite(y0) ||
    !Number.isFinite(x1) ||
    !Number.isFinite(y1) ||
    !Number.isFinite(xMin) ||
    !Number.isFinite(xMax) ||
    xMin > xMax
  ) {
    return null;
  }
  if ((x0 < xMin && x1 < xMin) || (x0 > xMax && x1 > xMax)) {
    return null;
  }
  if (x0 >= xMin && x0 <= xMax && x1 >= xMin && x1 <= xMax) {
    return { x0, y0, x1, y1 };
  }
  const cx0 = x0 < xMin ? xMin : x0 > xMax ? xMax : x0;
  const cy0 =
    x0 < xMin
      ? evalOtherCoord(x0, y0, x1, y1, xMin)
      : x0 > xMax
        ? evalOtherCoord(x0, y0, x1, y1, xMax)
        : y0;
  const cx1 = x1 < xMin ? xMin : x1 > xMax ? xMax : x1;
  const cy1 =
    x1 < xMin
      ? evalOtherCoord(x0, y0, x1, y1, xMin)
      : x1 > xMax
        ? evalOtherCoord(x0, y0, x1, y1, xMax)
        : y1;
  return { x0: cx0, y0: cy0, x1: cx1, y1: cy1 };
}

/**
 * Exact overflow-, underflow-, and cancellation-free 2D data-box segment
 * clipping against `[xMin, xMax] x [yMin, yMax]`. Uses zero-allocation fast
 * paths for wholly in-box, wholly out-of-box, vertical, and horizontal
 * segments, and exact IEEE-754 dyadic BigInt rationals with single final
 * rounding for oblique boundary crossings so extreme symmetric or asymmetric
 * spans preserve exact slopes and never fabricate phantom lines.
 */
function clipSegmentToDataBox(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
): ClippedDataSegment | null {
  if (
    !Number.isFinite(x0) ||
    !Number.isFinite(y0) ||
    !Number.isFinite(x1) ||
    !Number.isFinite(y1) ||
    !Number.isFinite(xMin) ||
    !Number.isFinite(xMax) ||
    !Number.isFinite(yMin) ||
    !Number.isFinite(yMax) ||
    xMin > xMax ||
    yMin > yMax
  ) {
    return null;
  }
  if (
    (x0 < xMin && x1 < xMin) ||
    (x0 > xMax && x1 > xMax) ||
    (y0 < yMin && y1 < yMin) ||
    (y0 > yMax && y1 > yMax)
  ) {
    return null;
  }
  if (
    x0 >= xMin &&
    x0 <= xMax &&
    x1 >= xMin &&
    x1 <= xMax &&
    y0 >= yMin &&
    y0 <= yMax &&
    y1 >= yMin &&
    y1 <= yMax
  ) {
    return { x0, y0, x1, y1 };
  }
  if (x0 === x1) {
    return {
      x0,
      y0: Math.min(yMax, Math.max(yMin, y0)),
      x1,
      y1: Math.min(yMax, Math.max(yMin, y1)),
    };
  }
  if (y0 === y1) {
    return {
      x0: Math.min(xMax, Math.max(xMin, x0)),
      y0,
      x1: Math.min(xMax, Math.max(xMin, x1)),
      y1,
    };
  }

  const { ints: xInts, baseExp: ex } = alignDyadicValues([x0, x1, xMin, xMax]);
  const { ints: yInts, baseExp: ey } = alignDyadicValues([y0, y1, yMin, yMax]);
  const [X0, X1, XMin, XMax] = xInts;
  const [Y0, Y1, YMin, YMax] = yInts;

  const dx = X1 - X0;
  const dy = Y1 - Y0;

  const start: ClipBoundState = { n: 0n, d: 1n, edge: "none" };
  const end: ClipBoundState = { n: 1n, d: 1n, edge: "none" };

  const tightenStart = (n: bigint, d: bigint, edge: ClipEdge): void => {
    if (n * start.d > start.n * d) {
      start.n = n;
      start.d = d;
      start.edge = edge;
    }
  };
  const tightenEnd = (n: bigint, d: bigint, edge: ClipEdge): void => {
    if (n * end.d < end.n * d) {
      end.n = n;
      end.d = d;
      end.edge = edge;
    }
  };

  if (dx > 0n) {
    if (X0 < XMin) tightenStart(XMin - X0, dx, "xMin");
    if (X1 > XMax) tightenEnd(XMax - X0, dx, "xMax");
  } else {
    const negDx = -dx;
    if (X0 > XMax) tightenStart(X0 - XMax, negDx, "xMax");
    if (X1 < XMin) tightenEnd(X0 - XMin, negDx, "xMin");
  }

  if (dy > 0n) {
    if (Y0 < YMin) tightenStart(YMin - Y0, dy, "yMin");
    if (Y1 > YMax) tightenEnd(YMax - Y0, dy, "yMax");
  } else {
    const negDy = -dy;
    if (Y0 > YMax) tightenStart(Y0 - YMax, negDy, "yMax");
    if (Y1 < YMin) tightenEnd(Y0 - YMin, negDy, "yMin");
  }

  if (start.n * end.d > end.n * start.d) {
    return null;
  }

  const clampX = (v: number): number => Math.min(xMax, Math.max(xMin, v));
  const clampY = (v: number): number => Math.min(yMax, Math.max(yMin, v));

  const cx0 =
    start.edge === "xMin"
      ? xMin
      : start.edge === "xMax"
        ? xMax
        : start.edge === "none"
          ? x0
          : clampX(rationalPow2ToNumber(X0 * start.d + dx * start.n, start.d, ex));
  const cy0 =
    start.edge === "yMin"
      ? yMin
      : start.edge === "yMax"
        ? yMax
        : start.edge === "none"
          ? y0
          : clampY(rationalPow2ToNumber(Y0 * start.d + dy * start.n, start.d, ey));

  const cx1 =
    end.edge === "xMin"
      ? xMin
      : end.edge === "xMax"
        ? xMax
        : end.edge === "none"
          ? x1
          : clampX(rationalPow2ToNumber(X0 * end.d + dx * end.n, end.d, ex));
  const cy1 =
    end.edge === "yMin"
      ? yMin
      : end.edge === "yMax"
        ? yMax
        : end.edge === "none"
          ? y1
          : clampY(rationalPow2ToNumber(Y0 * end.d + dy * end.n, end.d, ey));

  return { x0: cx0, y0: cy0, x1: cx1, y1: cy1 };
}

function extractFiniteDataRuns(
  points: readonly { x: number; y: number | null; origIdx: number }[],
): FiniteDataPoint[][] {
  const runs: FiniteDataPoint[][] = [];
  let current: FiniteDataPoint[] = [];
  for (const pt of points) {
    if (
      pt &&
      typeof pt.x === "number" &&
      Number.isFinite(pt.x) &&
      typeof pt.y === "number" &&
      Number.isFinite(pt.y)
    ) {
      current.push({ x: pt.x, y: pt.y, index: pt.origIdx });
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

function buildClippedContourAndIsolated(
  runs: readonly (readonly FiniteDataPoint[])[],
  xMin: number,
  xMax: number,
  xEps: number,
  isNearFlatX: boolean,
  yMin: number,
  yMax: number,
  yEps: number,
  mapXStrict: (x: number) => number,
  mapYStrict: (y: number) => number,
): {
  linePaths: string[];
  isolatedPoints: { x: number; y: number; index: number }[];
} {
  const linePaths: string[] = [];
  const isolatedPoints: { x: number; y: number; index: number }[] = [];
  const seenIsoCoords = new Set<string>();

  const isVertexInBox = (pt: FiniteDataPoint): boolean => {
    const xIn = isNearFlatX
      ? pt.x === xMin ||
        (Number.isFinite(pt.x - xMin) && Math.abs(pt.x - xMin) <= xEps)
      : pt.x >= xMin - xEps && pt.x <= xMax + xEps;
    const yIn = pt.y >= yMin - yEps && pt.y <= yMax + yEps;
    return xIn && yIn;
  };

  const pushIsolatedVertex = (pt: FiniteDataPoint) => {
    const sx = r1(mapXStrict(pt.x));
    const sy = r1(mapYStrict(pt.y));
    const key = `${sx},${sy}`;
    if (seenIsoCoords.has(key)) {
      return;
    }
    seenIsoCoords.add(key);
    isolatedPoints.push({ x: sx, y: sy, index: pt.index });
  };

  for (const run of runs) {
    if (run.length === 1) {
      if (isVertexInBox(run[0])) {
        pushIsolatedVertex(run[0]);
      }
      continue;
    }

    const clippedSegs: { sx0: number; sy0: number; sx1: number; sy1: number }[] = [];
    for (let i = 0; i + 1 < run.length; i += 1) {
      const a = run[i];
      const b = run[i + 1];
      if (isNearFlatX) {
        if ((a.y < yMin && b.y < yMin) || (a.y > yMax && b.y > yMax)) {
          continue;
        }
        const cy0 = Math.min(yMax, Math.max(yMin, a.y));
        const cy1 = Math.min(yMax, Math.max(yMin, b.y));
        const hasOut = a.y < yMin || a.y > yMax || b.y < yMin || b.y > yMax;
        if (hasOut && cy0 === cy1) {
          continue;
        }
        const cx = r1(mapXStrict(xMin));
        clippedSegs.push({
          sx0: cx,
          sy0: r1(mapYStrict(cy0)),
          sx1: cx,
          sy1: r1(mapYStrict(cy1)),
        });
        continue;
      }

      const clipped = clipSegmentToDataBox(a.x, a.y, b.x, b.y, xMin, xMax, yMin, yMax);
      if (!clipped) {
        continue;
      }
      const hadOutEndpoint =
        a.x < xMin ||
        a.x > xMax ||
        b.x < xMin ||
        b.x > xMax ||
        a.y < yMin ||
        a.y > yMax ||
        b.y < yMin ||
        b.y > yMax;
      if (hadOutEndpoint && clipped.x0 === clipped.x1 && clipped.y0 === clipped.y1) {
        continue;
      }
      clippedSegs.push({
        sx0: r1(mapXStrict(clipped.x0)),
        sy0: r1(mapYStrict(clipped.y0)),
        sx1: r1(mapXStrict(clipped.x1)),
        sy1: r1(mapYStrict(clipped.y1)),
      });
    }

    if (clippedSegs.length > 0) {
      const commands: string[] = [];
      let prevX = Number.NaN;
      let prevY = Number.NaN;
      for (const seg of clippedSegs) {
        if (
          commands.length === 0 ||
          Math.abs(seg.sx0 - prevX) > 1e-6 ||
          Math.abs(seg.sy0 - prevY) > 1e-6
        ) {
          commands.push(`M ${seg.sx0} ${seg.sy0}`);
        }
        commands.push(`L ${seg.sx1} ${seg.sy1}`);
        prevX = seg.sx1;
        prevY = seg.sy1;
      }
      linePaths.push(commands.join(" "));
    } else {
      // I3-03 fix: recover genuine in-box boundary observations (e.g. a series
      // terminating right on xMin or starting on xMax) without fabricating dots
      // for grazing segments that have no real vertex inside the plotted box.
      for (const pt of run) {
        if (isVertexInBox(pt)) {
          pushIsolatedVertex(pt);
        }
      }
    }
  }

  return { linePaths, isolatedPoints };
}

function buildClippedAreaScreenRun(
  run: readonly FiniteDataPoint[],
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
  baseDataY: number,
  mapXStrict: (x: number) => number,
  mapYStrict: (y: number) => number,
): { x: number; y: number }[] {
  const out: { x: number; y: number }[] = [];
  const pushVertex = (sx: number, sy: number) => {
    const rx = r1(sx);
    const ry = r1(sy);
    const last = out[out.length - 1];
    if (last && r1(last.x) === rx && r1(last.y) === ry) {
      return;
    }
    out.push({ x: sx, y: sy });
  };

  const clampY = (v: number): number => Math.min(yMax, Math.max(yMin, v));
  const yLevels =
    baseDataY > yMin && baseDataY < yMax ? [yMin, baseDataY, yMax] : [yMin, yMax];

  for (let i = 0; i + 1 < run.length; i += 1) {
    const a = run[i];
    const b = run[i + 1];
    const seg = clipSegmentToXRange(a.x, a.y, b.x, b.y, xMin, xMax);
    if (!seg) {
      continue;
    }
    pushVertex(mapXStrict(seg.x0), mapYStrict(clampY(seg.y0)));
    if (seg.y0 !== seg.y1) {
      const xLo = Math.min(seg.x0, seg.x1);
      const xHi = Math.max(seg.x0, seg.x1);
      const clampSegX = (v: number): number => Math.min(xHi, Math.max(xLo, v));
      if (seg.y0 < seg.y1) {
        for (let k = 0; k < yLevels.length; k += 1) {
          const level = yLevels[k];
          if (level > seg.y0 && level < seg.y1) {
            const px = clampSegX(evalOtherCoord(a.y, a.x, b.y, b.x, level));
            pushVertex(mapXStrict(px), mapYStrict(level));
          }
        }
      } else {
        for (let k = yLevels.length - 1; k >= 0; k -= 1) {
          const level = yLevels[k];
          if (level > seg.y1 && level < seg.y0) {
            const px = clampSegX(evalOtherCoord(a.y, a.x, b.y, b.x, level));
            pushVertex(mapXStrict(px), mapYStrict(level));
          }
        }
      }
    }
    pushVertex(mapXStrict(seg.x1), mapYStrict(clampY(seg.y1)));
  }

  return out;
}

/**
 * Analytically checks whether a contiguous x-monotone area run anchored at
 * `baselineY` retains strictly positive visible area (`>= 0.1px` in both X and
 * Y) after clipping against `[clipLeft, clipRight] x [clipTop, clipBottom]`.
 * Prevents Safari `<feTurbulence>` filter collapse on wholly clipped polygons
 * while remaining exact for zero-crossing (bowtie) area polygons.
 */
function runHasVisibleClippedArea(
  run: readonly { x: number; y: number }[],
  baselineY: number,
  clipLeft: number,
  clipRight: number,
  clipTop: number,
  clipBottom: number,
): boolean {
  if (run.length < 2 || !Number.isFinite(baselineY)) {
    return false;
  }
  const cLeft = r1(Math.min(clipLeft, clipRight));
  const cRight = r1(Math.max(clipLeft, clipRight));
  const cTop = r1(Math.min(clipTop, clipBottom));
  const cBottom = r1(Math.max(clipTop, clipBottom));
  const baseY = r1(baselineY);

  let visMinX = Number.POSITIVE_INFINITY;
  let visMaxX = Number.NEGATIVE_INFINITY;
  let visMinY = Number.POSITIVE_INFINITY;
  let visMaxY = Number.NEGATIVE_INFINITY;

  const thresholds = [baseY, cTop, cBottom];

  for (let i = 0; i + 1 < run.length; i += 1) {
    const ax = r1(run[i].x);
    const ay = r1(run[i].y);
    const bx = r1(run[i + 1].x);
    const by = r1(run[i + 1].y);

    const x0 = Math.min(ax, bx);
    const x1 = Math.max(ax, bx);
    const y0 = ax <= bx ? ay : by;
    const y1 = ax <= bx ? by : ay;

    if (x1 <= cLeft || x0 >= cRight || x1 === x0) {
      continue;
    }
    const sx0 = Math.max(x0, cLeft);
    const sx1 = Math.min(x1, cRight);
    if (sx1 <= sx0) {
      continue;
    }

    const dx = x1 - x0;
    const dy = y1 - y0;
    const evalY = (x: number): number => y0 + ((x - x0) / dx) * dy;

    const breaks: number[] = [sx0, sx1];
    if (dy !== 0) {
      for (const th of thresholds) {
        const xCross = x0 + ((th - y0) / dy) * dx;
        if (xCross > sx0 && xCross < sx1) {
          breaks.push(xCross);
        }
      }
    }
    breaks.sort((u, v) => u - v);

    for (let k = 0; k + 1 < breaks.length; k += 1) {
      const xa = breaks[k];
      const xb = breaks[k + 1];
      if (xb - xa <= 1e-9) {
        continue;
      }
      const ym = evalY(xa / 2 + xb / 2);
      const tMid = Math.max(cTop, Math.min(ym, baseY));
      const bMid = Math.min(cBottom, Math.max(ym, baseY));
      if (bMid - tMid <= 1e-9) {
        continue;
      }

      const ya = evalY(xa);
      const yb = evalY(xb);
      const ta = Math.max(cTop, Math.min(ya, baseY));
      const ba = Math.min(cBottom, Math.max(ya, baseY));
      const tb = Math.max(cTop, Math.min(yb, baseY));
      const bb = Math.min(cBottom, Math.max(yb, baseY));

      if (xa < visMinX) visMinX = xa;
      if (xb > visMaxX) visMaxX = xb;
      const segMinY = Math.min(tMid, ta, tb);
      const segMaxY = Math.max(bMid, ba, bb);
      if (segMinY < visMinY) visMinY = segMinY;
      if (segMaxY > visMaxY) visMaxY = segMaxY;
    }
  }

  if (visMaxX <= visMinX || visMaxY <= visMinY) {
    return false;
  }
  return r1(visMaxX - visMinX) >= 0.1 && r1(visMaxY - visMinY) >= 0.1;
}

function markerIntervalsOverlap(
  a: readonly [number, number],
  b: readonly [number, number],
): boolean {
  return a[0] < b[1] + 4 && b[0] < a[1] + 4;
}

/**
 * Pure defensive adapter mapping `EvolutionSmallMultipleGroup` verbatim into
 * `DcoSmallMultiples` props.
 */
export function evolutionGroupToSmallMultiplesProps(
  group: EvolutionSmallMultipleGroup,
): Pick<
  DcoSmallMultiplesProps,
  "panels" | "sharedDomain" | "yUnit" | "headline" | "subtitle"
> {
  const rawPanels = Array.isArray(group?.panels) ? group.panels : [];
  const panels: DcoSmallMultiplePanel[] = rawPanels
    .filter((p): p is EvolutionSmallMultipleGroup["panels"][number] => isNonNullObject(p))
    .map((p, idx) => ({
      id: p.linked_replication_slug || `${group?.id ?? "panel"}-${idx}`,
      label: p.label,
      verdict: p.verdict,
      linkedReplicationSlug: p.linked_replication_slug,
      points: Array.isArray(p.points)
        ? p.points
            .filter(
              (pt): pt is EvolutionSmallMultipleGroup["panels"][number]["points"][number] =>
                isNonNullObject(pt),
            )
            .map((pt) => ({ year: pt.year, value: pt.value }))
        : [],
    }));

  const rawDomain = group?.shared_domain;
  const sharedDomain: readonly [number, number] | undefined =
    Array.isArray(rawDomain) &&
    rawDomain.length >= 2 &&
    typeof rawDomain[0] === "number" &&
    Number.isFinite(rawDomain[0]) &&
    typeof rawDomain[1] === "number" &&
    Number.isFinite(rawDomain[1])
      ? [rawDomain[0], rawDomain[1]]
      : undefined;

  return {
    panels,
    sharedDomain,
    yUnit: typeof group?.y_unit === "string" ? group.y_unit : undefined,
    headline: typeof group?.title === "string" ? group.title : undefined,
    subtitle: typeof group?.subtitle === "string" ? group.subtitle : undefined,
  };
}

/**
 * Constant-scale DCO Small Multiples grid (`2×3`, `2×4`, `3×3`, etc.) rendered
 * as one cohesive accessible SVG with strictly locked shared Y-scale across
 * every panel, per-panel `<clipPath>` outlier clipping, verdict tone locking
 * with redundant geometric glyphs, grouped `<= 5` watercolour washes + crisp
 * `1.1px #2B2926` contours, and Craft Law #7 null-gap splitting.
 * Universal RSC + Client component.
 */
export function DcoSmallMultiples({
  panels,
  group,
  sharedDomain,
  columns,
  xDomain,
  originalWindowBand = null,
  regimeMarkers = [],
  regimeYears = [],
  yUnit,
  yIsPercent = false,
  xLabel,
  decimals,
  showAreaWash = true,
  zeroBaseline = false,
  seed = 41,
  ariaTitle,
  ariaDescription,
  className,
  kicker,
  headline,
  subtitle,
  provenance,
  note,
  srTable,
  emptyMessage,
  headingAs = "h3",
}: DcoSmallMultiplesProps) {
  const ids = useWatercolourIds();

  const adaptedGroup = group ? evolutionGroupToSmallMultiplesProps(group) : null;
  const resolvedPanels = panels ?? adaptedGroup?.panels ?? [];
  const resolvedSharedDomain = sharedDomain ?? adaptedGroup?.sharedDomain;
  const resolvedYUnit = (yUnit ?? adaptedGroup?.yUnit ?? "").trim();
  const resolvedHeadline = headline ?? adaptedGroup?.headline;
  const resolvedSubtitle = subtitle ?? adaptedGroup?.subtitle;

  const isPlateWrapped = Boolean(resolvedHeadline?.trim() && provenance?.trim());
  const resolvedAriaTitle =
    ariaTitle ?? resolvedHeadline ?? "Constant-scale small multiples chart";
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof resolvedSubtitle === "string" ? resolvedSubtitle : undefined) ??
    `Small multiples grid comparing ${resolvedPanels.length} panels on a strictly locked shared vertical scale.`;

  const wrapPlateIfNeeded = (body: ReactNode, explicitEmpty?: string) => {
    if (isPlateWrapped && resolvedHeadline && provenance) {
      return (
        <DcoPlate
          kicker={kicker}
          headline={resolvedHeadline}
          subtitle={resolvedSubtitle}
          provenance={provenance}
          note={note}
          ariaTitle={ariaTitle}
          ariaDescription={ariaDescription}
          srTable={srTable}
          emptyMessage={explicitEmpty}
          headingAs={headingAs}
          className={className}
        >
          {body}
        </DcoPlate>
      );
    }
    return (
      <div className={className ? `w-full ${className}` : "w-full"}>{body}</div>
    );
  };

  // Sanitize all panels and collect global finite ranges (never using Math.min(...arr)).
  let totalFinitePoints = 0;
  let globalDataMinY = Number.POSITIVE_INFINITY;
  let globalDataMaxY = Number.NEGATIVE_INFINITY;
  let globalDataMinX = Number.POSITIVE_INFINITY;
  let globalDataMaxX = Number.NEGATIVE_INFINITY;

  const rawSanitizedPanels: {
    readonly panel: DcoSmallMultiplePanel;
    readonly panelIdx: number;
    readonly panelId: string;
    readonly tone: WatercolourTone;
    readonly sortedPoints: { x: number; y: number | null; origIdx: number }[];
    readonly hasAnyFinite: boolean;
  }[] = [];

  for (let panelIdx = 0; panelIdx < resolvedPanels.length; panelIdx += 1) {
    const panel = resolvedPanels[panelIdx];
    const rawPts: readonly DcoSmallMultiplePoint[] = Array.isArray(panel.points)
      ? panel.points
      : [];
    const unsorted: { x: number; y: number | null; origIdx: number }[] = [];
    let panelFiniteCount = 0;

    for (let i = 0; i < rawPts.length; i += 1) {
      const extracted = extractPointCoords(rawPts[i]);
      if (!extracted) continue;
      const numericX = parseNumericCoord(extracted.rawX);
      if (numericX === null) continue;
      unsorted.push({ x: numericX, y: extracted.value, origIdx: i });
      if (extracted.value !== null) {
        panelFiniteCount += 1;
        totalFinitePoints += 1;
        if (extracted.value < globalDataMinY) globalDataMinY = extracted.value;
        if (extracted.value > globalDataMaxY) globalDataMaxY = extracted.value;
        if (numericX < globalDataMinX) globalDataMinX = numericX;
        if (numericX > globalDataMaxX) globalDataMaxX = numericX;
      }
    }

    const sortedPoints = unsorted.toSorted((a, b) => {
      if (a.x !== b.x) {
        return a.x < b.x ? -1 : 1;
      }
      return a.origIdx - b.origIdx;
    });

    const panelId =
      panel.id?.trim() ||
      panel.linkedReplicationSlug?.trim() ||
      panel.linked_replication_slug?.trim() ||
      `panel-${panelIdx}`;
    const tone: WatercolourTone = panel.tone
      ? resolveTone(panel.tone, "stone")
      : panel.verdict
        ? verdictToTone(panel.verdict)
        : "stone";

    rawSanitizedPanels.push({
      panel,
      panelIdx,
      panelId,
      tone,
      sortedPoints,
      hasAnyFinite: panelFiniteCount > 0,
    });
  }

  const renderEmptyNotice = () => {
    const resolvedEmpty =
      emptyMessage ?? "No verified small-multiple observations available.";
    if (isPlateWrapped) {
      return wrapPlateIfNeeded(null, resolvedEmpty);
    }
    return wrapPlateIfNeeded(
      <div
        role="status"
        data-chart-empty="true"
        className="border-y border-dco-gridline bg-dco-paper px-4 py-8 text-center"
      >
        <p className="font-serif text-base italic text-dco-ink-quiet">
          {resolvedEmpty}
        </p>
      </div>,
    );
  };

  if (rawSanitizedPanels.length === 0 || totalFinitePoints === 0) {
    return renderEmptyNotice();
  }

  // Shared X-domain across all panels (resolved before panel visibility filtering).
  let globalXMin = globalDataMinX;
  let globalXMax = globalDataMaxX;
  if (
    xDomain &&
    xDomain.length >= 2 &&
    typeof xDomain[0] === "number" &&
    Number.isFinite(xDomain[0]) &&
    typeof xDomain[1] === "number" &&
    Number.isFinite(xDomain[1])
  ) {
    globalXMin = Math.min(xDomain[0], xDomain[1]);
    globalXMax = Math.max(xDomain[0], xDomain[1]);
  }

  const xSpan = globalXMax - globalXMin;
  const xMaxAbs = Math.max(Math.abs(globalXMin), Math.abs(globalXMax));
  const isNearFlatX =
    globalXMin === globalXMax ||
    (Number.isFinite(xSpan) && xSpan <= xMaxAbs * 1e-12);
  const xEps = isNearFlatX
    ? xMaxAbs * 1e-12
    : Number.isFinite(xSpan)
      ? xSpan * 1e-9
      : 0;

  // Enforce exact-equality filtering on flat xDomain & detect panels with zero observations intersecting [globalXMin, globalXMax].
  let visiblePanelCount = 0;
  const sanitizedPanels = rawSanitizedPanels.map((entry) => {
    if (!entry.hasAnyFinite) {
      return {
        panel: entry.panel,
        panelIdx: entry.panelIdx,
        panelId: entry.panelId,
        tone: entry.tone,
        sortedPoints: entry.sortedPoints,
        isEmpty: true,
      };
    }

    if (isNearFlatX) {
      const matchedPoints = entry.sortedPoints.filter(
        (pt) =>
          pt.x === globalXMin ||
          (Number.isFinite(pt.x - globalXMin) && Math.abs(pt.x - globalXMin) <= xEps),
      );
      const hasMatchedFinite = matchedPoints.some((pt) => pt.y !== null);
      if (hasMatchedFinite) {
        visiblePanelCount += 1;
      }
      return {
        panel: entry.panel,
        panelIdx: entry.panelIdx,
        panelId: entry.panelId,
        tone: entry.tone,
        sortedPoints: matchedPoints,
        isEmpty: !hasMatchedFinite,
      };
    }

    let hasVisibleObservation = false;
    const pts = entry.sortedPoints;
    for (let i = 0; i < pts.length; i += 1) {
      const curr = pts[i];
      if (curr.y === null) continue;
      if (curr.x >= globalXMin - xEps && curr.x <= globalXMax + xEps) {
        hasVisibleObservation = true;
        break;
      }
      if (i + 1 < pts.length) {
        const next = pts[i + 1];
        if (
          next.y !== null &&
          curr.x <= globalXMax + xEps &&
          next.x >= globalXMin - xEps
        ) {
          hasVisibleObservation = true;
          break;
        }
      }
    }

    if (hasVisibleObservation) {
      visiblePanelCount += 1;
    }

    return {
      panel: entry.panel,
      panelIdx: entry.panelIdx,
      panelId: entry.panelId,
      tone: entry.tone,
      sortedPoints: pts,
      isEmpty: !hasVisibleObservation,
    };
  });

  if (visiblePanelCount === 0) {
    return renderEmptyNotice();
  }

  // Strictly locked shared Y-scale across EVERY panel (validated for inverted/equal/non-finite).
  const hasExplicitSharedDomain =
    resolvedSharedDomain &&
    resolvedSharedDomain.length >= 2 &&
    typeof resolvedSharedDomain[0] === "number" &&
    Number.isFinite(resolvedSharedDomain[0]) &&
    typeof resolvedSharedDomain[1] === "number" &&
    Number.isFinite(resolvedSharedDomain[1]);

  let yDomRawLo = globalDataMinY;
  let yDomRawHi = globalDataMaxY;
  if (hasExplicitSharedDomain && resolvedSharedDomain) {
    yDomRawLo = Math.min(resolvedSharedDomain[0], resolvedSharedDomain[1]);
    yDomRawHi = Math.max(resolvedSharedDomain[0], resolvedSharedDomain[1]);
  } else {
    let visMinY = Number.POSITIVE_INFINITY;
    let visMaxY = Number.NEGATIVE_INFINITY;
    const includeVisY = (v: number) => {
      if (v < visMinY) visMinY = v;
      if (v > visMaxY) visMaxY = v;
    };
    for (const entry of sanitizedPanels) {
      if (entry.isEmpty) continue;
      const runs = extractFiniteDataRuns(entry.sortedPoints);
      if (isNearFlatX) {
        for (const run of runs) {
          for (const pt of run) {
            includeVisY(pt.y);
          }
        }
      } else {
        for (const run of runs) {
          if (run.length === 1) {
            if (run[0].x >= globalXMin - xEps && run[0].x <= globalXMax + xEps) {
              includeVisY(run[0].y);
            }
            continue;
          }
          for (let i = 0; i + 1 < run.length; i += 1) {
            const xClipped = clipSegmentToXRange(
              run[i].x,
              run[i].y,
              run[i + 1].x,
              run[i + 1].y,
              globalXMin,
              globalXMax,
            );
            if (xClipped) {
              includeVisY(xClipped.y0);
              includeVisY(xClipped.y1);
            }
          }
        }
      }
    }
    if (!Number.isFinite(visMinY) || !Number.isFinite(visMaxY)) {
      for (const entry of sanitizedPanels) {
        if (entry.isEmpty) continue;
        const runs = extractFiniteDataRuns(entry.sortedPoints);
        for (const run of runs) {
          for (const pt of run) {
            if (pt.x >= globalXMin - xEps && pt.x <= globalXMax + xEps) {
              includeVisY(pt.y);
            }
          }
        }
      }
    }
    if (Number.isFinite(visMinY) && Number.isFinite(visMaxY)) {
      yDomRawLo = visMinY;
      yDomRawHi = visMaxY;
    }
  }

  const sharedYTicks = computeNiceTicks(yDomRawLo, yDomRawHi, 4, zeroBaseline);
  const yTickMin = sharedYTicks[0];
  const yTickMax = sharedYTicks[sharedYTicks.length - 1];
  const isPercentMode = yIsPercent || resolvedYUnit === "%";
  const yTickDecimals =
    typeof decimals === "number" && Number.isFinite(decimals)
      ? Math.max(0, Math.min(12, Math.trunc(decimals)))
      : getTickDecimals(sharedYTicks);
  const displayedSharedYTicks = deduplicateTicksByLabel(
    sharedYTicks.map((value) => ({
      value,
      label: formatPanelTickY(value, yTickDecimals, isPercentMode),
    })),
  );

  // Grid geometry (all vertical offsets are exact integers so cross-panel offsets stay bit-exact).
  const viewWidth = 960;
  const cols = deriveColumns(columns, sanitizedPanels.length);
  const rows = Math.ceil(sanitizedPanels.length / cols);

  const topPad = resolvedYUnit.length > 0 ? 34 : 18;
  const outerLeft = 64;
  const outerRight = 24;
  const colGap = 28;
  const rowGap = 32;
  const bottomPad = xLabel ? 52 : 34;

  const panelW = (viewWidth - outerLeft - outerRight - (cols - 1) * colGap) / cols;
  const panelHeaderH = 36;
  const panelPlotH = 128;
  const panelTotalH = panelHeaderH + panelPlotH;
  const viewHeight = r1(
    topPad + rows * panelTotalH + Math.max(0, rows - 1) * rowGap + bottomPad,
  );

  // Resolve optional originalWindowBand & regimeMarkers on shared numeric X.
  let windowBandRange: readonly [number, number] | null = null;
  if (originalWindowBand && originalWindowBand.length >= 2) {
    const startX = parseNumericCoord(originalWindowBand[0]);
    const endX = parseNumericCoord(originalWindowBand[1]);
    if (startX !== null && endX !== null) {
      const lo = Math.max(globalXMin, Math.min(startX, endX));
      const hi = Math.min(globalXMax, Math.max(startX, endX));
      if (hi > lo) {
        windowBandRange = [lo, hi];
      }
    }
  }

  const rawParsedRegimeMarkers: { x: number; label: string }[] = [];
  const seenMarkerX = new Set<number>();
  for (const yr of regimeYears) {
    if (typeof yr === "number" && Number.isFinite(yr) && yr >= globalXMin && yr <= globalXMax) {
      if (!seenMarkerX.has(yr)) {
        seenMarkerX.add(yr);
        rawParsedRegimeMarkers.push({ x: yr, label: String(Math.round(yr)) });
      }
    }
  }
  for (const m of regimeMarkers) {
    const mx = parseNumericCoord(m.x);
    if (mx !== null && mx >= globalXMin && mx <= globalXMax && !seenMarkerX.has(mx)) {
      seenMarkerX.add(mx);
      rawParsedRegimeMarkers.push({ x: mx, label: m.label });
    }
  }
  const parsedRegimeMarkers = rawParsedRegimeMarkers.toSorted((a, b) => a.x - b.x);

  // Shared bottom X-ticks for bottom-most panel in each column (scale-relative midpoint snapping).
  let sharedXTicks: number[] = [];
  if (isNearFlatX) {
    sharedXTicks.push(globalXMin);
  } else {
    sharedXTicks.push(globalXMin);
    if (panelW >= 220) {
      const midX = globalXMin / 2 + globalXMax / 2;
      if (Number.isFinite(midX) && midX > globalXMin && midX < globalXMax) {
        const rounded = Math.round(midX);
        const snapped =
          Number.isFinite(xSpan) &&
          Math.abs(midX - rounded) < xSpan * 1e-4 &&
          rounded > globalXMin &&
          rounded < globalXMax
            ? rounded
            : midX;
        sharedXTicks.push(snapped);
      }
    }
    sharedXTicks.push(globalXMax);
  }
  let xTickDecimals = getTickDecimals(sharedXTicks);
  if (sharedXTicks.length === 3) {
    const l0 = formatPanelTickX(sharedXTicks[0], xTickDecimals);
    const l1 = formatPanelTickX(sharedXTicks[1], xTickDecimals);
    const l2 = formatPanelTickX(sharedXTicks[2], xTickDecimals);
    if (l0 === l2) {
      sharedXTicks = [globalXMin / 2 + globalXMax / 2];
      xTickDecimals = getTickDecimals(sharedXTicks);
    } else if (l0 === l1 || l1 === l2) {
      sharedXTicks = [sharedXTicks[0], sharedXTicks[2]];
      xTickDecimals = getTickDecimals(sharedXTicks);
    }
  }
  if (
    sharedXTicks.length === 2 &&
    formatPanelTickX(sharedXTicks[0], xTickDecimals) ===
      formatPanelTickX(sharedXTicks[1], xTickDecimals)
  ) {
    sharedXTicks = [globalXMin / 2 + globalXMax / 2];
    xTickDecimals = getTickDecimals(sharedXTicks);
  }

  // Pre-compute panel geometry & grouped area washes (<= 5 <g filter> total).
  const areaWashesByTone: Record<
    WatercolourTone,
    { key: string; d: string; clipId: string }[]
  > = {
    sage: [],
    rose: [],
    peach: [],
    slate: [],
    stone: [],
  };

  const laidOutPanels = sanitizedPanels.map((entry) => {
    const row = Math.floor(entry.panelIdx / cols);
    const col = entry.panelIdx % cols;
    const panelLeft = outerLeft + col * (panelW + colGap);
    const panelRight = panelLeft + panelW;
    const panelTop = topPad + row * (panelTotalH + rowGap);
    const panelPlotTop = panelTop + panelHeaderH;
    const panelPlotBottom = panelPlotTop + panelPlotH;
    const clipId = ids.clipId(`panel-${entry.panelIdx}`);
    const isBottomInColumn = entry.panelIdx + cols >= sanitizedPanels.length;

    const mapPanelX = (val: number): number => {
      if (isNearFlatX) {
        return panelLeft + panelW / 2;
      }
      const rawRatio = normaliseLinearRatio(val, globalXMin, globalXMax);
      const clampedRatio = Number.isFinite(rawRatio)
        ? Math.min(1, Math.max(0, rawRatio))
        : 0.5;
      return panelLeft + clampedRatio * panelW;
    };

    const mapPanelY = (val: number): number => {
      const rawRatio = normaliseLinearRatio(val, yTickMin, yTickMax);
      const clampedRatio = Number.isFinite(rawRatio)
        ? Math.min(1, Math.max(0, rawRatio))
        : 0.5;
      return panelPlotBottom - clampedRatio * panelPlotH;
    };

    if (entry.isEmpty) {
      const emptyLinePaths: string[] = [];
      const emptyIsolatedPoints: { x: number; y: number; index: number }[] = [];
      return {
        ...entry,
        row,
        col,
        panelLeft,
        panelRight,
        panelTop,
        panelPlotTop,
        panelPlotBottom,
        clipId,
        isBottomInColumn,
        mapPanelX,
        mapPanelY,
        linePaths: emptyLinePaths,
        isolatedPoints: emptyIsolatedPoints,
      };
    }

    const dataRuns = extractFiniteDataRuns(entry.sortedPoints);
    const ySpan = yTickMax - yTickMin;
    const yEps = Number.isFinite(ySpan) ? Math.abs(ySpan) * 1e-9 : 0;

    // Exact overflow-safe data-space clipped contours & isolated points (zero slope distortion).
    const { linePaths, isolatedPoints } = buildClippedContourAndIsolated(
      dataRuns,
      globalXMin,
      globalXMax,
      xEps,
      isNearFlatX,
      yTickMin,
      yTickMax,
      yEps,
      mapPanelX,
      mapPanelY,
    );

    if (showAreaWash && !isNearFlatX) {
      const baseDataY = yTickMin <= 0 && yTickMax >= 0 ? 0 : yTickMin;
      const areaBaselineY = mapPanelY(baseDataY);
      // Evaluate clip-rect visible overlap strictly per clipped contiguous run so Safari never filters empty clip output.
      let polyCounter = 0;
      for (const run of dataRuns) {
        if (run.length < 2) continue;
        const clippedScreenRun = buildClippedAreaScreenRun(
          run,
          globalXMin,
          globalXMax,
          yTickMin,
          yTickMax,
          baseDataY,
          mapPanelX,
          mapPanelY,
        );
        if (
          clippedScreenRun.length < 2 ||
          !runHasVisibleClippedArea(
            clippedScreenRun,
            areaBaselineY,
            panelLeft,
            panelRight,
            panelPlotTop,
            panelPlotBottom,
          )
        ) {
          continue;
        }
        const polygons = splitAreaPathsByNulls(clippedScreenRun, areaBaselineY);
        for (const poly of polygons) {
          areaWashesByTone[entry.tone].push({
            key: `${entry.panelId}-${entry.panelIdx}-wash-${polyCounter}`,
            d: poly,
            clipId,
          });
          polyCounter += 1;
        }
      }
    }

    return {
      ...entry,
      row,
      col,
      panelLeft,
      panelRight,
      panelTop,
      panelPlotTop,
      panelPlotBottom,
      clipId,
      isBottomInColumn,
      mapPanelX,
      mapPanelY,
      linePaths,
      isolatedPoints,
    };
  });

  // Panel 0 regime marker label collision avoidance (multi-lane vertical stagger + right-edge flip).
  const panel0MarkerLabelMap = new Map<
    number,
    { tx: number; ty: number; anchor: "start" | "middle" | "end"; text: string; lane: number }
  >();
  if (laidOutPanels.length > 0 && parsedRegimeMarkers.length > 0) {
    const p0 = laidOutPanels[0];
    const laneStep = 12;
    const firstLaneY = p0.panelPlotTop + 10;
    const maxLaneY = p0.panelPlotBottom - 10;
    const maxLanes = Math.max(1, Math.floor((maxLaneY - firstLaneY) / laneStep) + 1);
    const laneIntervals: [number, number][][] = Array.from({ length: maxLanes }, () => []);

    for (let mIdx = 0; mIdx < parsedRegimeMarkers.length; mIdx += 1) {
      const m = parsedRegimeMarkers[mIdx];
      const mx = p0.mapPanelX(m.x);
      const text = truncateLabel(m.label, 12);
      if (text.length === 0) continue;
      const estW = Math.max(24, text.length * 5.6 + 6);

      let anchor: "start" | "middle" | "end" = "middle";
      let tx = mx;
      let interval: [number, number] = [mx - estW / 2, mx + estW / 2];

      if (mx + estW / 2 > p0.panelRight - 4) {
        anchor = "end";
        tx = Math.min(p0.panelRight - 4, Math.max(p0.panelLeft + estW + 2, mx - 2));
        interval = [tx - estW, tx];
      } else if (mx - estW / 2 < p0.panelLeft + 2) {
        anchor = "start";
        tx = Math.max(p0.panelLeft + 2, Math.min(p0.panelRight - estW - 4, mx + 2));
        interval = [tx, tx + estW];
      }

      for (let lane = 0; lane < maxLanes; lane += 1) {
        if (!laneIntervals[lane].some((ex) => markerIntervalsOverlap(ex, interval))) {
          laneIntervals[lane].push([interval[0], interval[1]]);
          panel0MarkerLabelMap.set(mIdx, {
            tx,
            ty: firstLaneY + lane * laneStep,
            anchor,
            text,
            lane,
          });
          break;
        }
      }
    }
  }

  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;
  const sharedDomainAttr = `${yTickMin},${yTickMax}`;

  const svgElement = (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-labelledby={`${titleId} ${descId}`}
      viewBox={`0 0 ${viewWidth} ${viewHeight}`}
      preserveAspectRatio="xMidYMid meet"
      data-small-multiples="true"
      data-shared-domain={sharedDomainAttr}
      data-shared-y-min={String(yTickMin)}
      data-shared-y-max={String(yTickMax)}
      data-columns={String(cols)}
      className="block h-auto w-full bg-dco-canvas"
    >
      <title id={titleId}>{resolvedAriaTitle}</title>
      <desc id={descId}>{resolvedAriaDesc}</desc>

      <WatercolourDefs ids={ids} seed={seed} />

      <defs>
        {laidOutPanels.map((p) => (
          <clipPath key={p.clipId} id={p.clipId}>
            <rect
              x={r1(p.panelLeft)}
              y={r1(p.panelPlotTop)}
              width={r1(panelW)}
              height={r1(panelPlotH)}
            />
          </clipPath>
        ))}
      </defs>

      {/* Shared top-left horizontal italic yUnit beside top ↑ arrowhead (never rotated 90 degrees) */}
      {resolvedYUnit.length > 0 ? (
        <g data-shared-y-unit="true">
          <line
            x1={r1(outerLeft)}
            y1={24}
            x2={r1(outerLeft)}
            y2={8}
            stroke={DCO_PALETTE.inkContour}
            strokeWidth={1}
            markerEnd={`url(#${ids.arrowUpId})`}
          />
          <text
            x={r1(outerLeft + 10)}
            y={14}
            textAnchor="start"
            dominantBaseline="middle"
            fontFamily={DCO_SVG_FONT_FAMILY}
            fontSize={12}
            fontStyle="italic"
            fill={DCO_PALETTE.inkQuiet}
          >
            {resolvedYUnit}
          </text>
        </g>
      ) : null}

      {/* Per-panel backgrounds, gridlines, reference guides, headers & minimal outer-edge axes */}
      <g data-panel-frames="true">
        {laidOutPanels.map((p) => {
          const maxLabelChars = Math.max(12, Math.floor(panelW / 6.8));
          const displayLabel = truncateLabel(p.panel.label, maxLabelChars);
          const verdictText =
            p.panel.verdict && Object.hasOwn(VERDICT_BADGE_TEXT, p.panel.verdict)
              ? VERDICT_BADGE_TEXT[p.panel.verdict]
              : p.panel.subtitle
                ? truncateLabel(p.panel.subtitle, maxLabelChars + 4)
                : null;
          const zeroLineY =
            yTickMin < 0 && yTickMax > 0 ? p.mapPanelY(0) : null;

          return (
            <g key={`bg-${p.panelId}-${p.panelIdx}`}>
              {/* Panel Header */}
              <text
                x={r1(p.panelLeft)}
                y={r1(p.panelTop + 13)}
                textAnchor="start"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontWeight={600}
                fill={DCO_PALETTE.inkPrimary}
              >
                {displayLabel}
              </text>

              {verdictText ? (
                <text
                  x={r1(p.panelLeft)}
                  y={r1(p.panelTop + 27)}
                  textAnchor="start"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={11}
                  fontStyle="italic"
                  fill={
                    p.panel.verdict
                      ? TONE_TOKENS[p.tone].ink
                      : DCO_PALETTE.inkQuiet
                  }
                >
                  {verdictText}
                </text>
              ) : null}

              {/* Optional shaded original window band */}
              {windowBandRange ? (
                <g>
                  <rect
                    x={r1(p.mapPanelX(windowBandRange[0]))}
                    y={r1(p.panelPlotTop)}
                    width={r1(
                      Math.max(
                        0,
                        p.mapPanelX(windowBandRange[1]) -
                          p.mapPanelX(windowBandRange[0]),
                      ),
                    )}
                    height={r1(panelPlotH)}
                    fill={DCO_PALETTE.stoneSoft}
                  />
                  <line
                    x1={r1(p.mapPanelX(windowBandRange[0]))}
                    y1={r1(p.panelPlotTop)}
                    x2={r1(p.mapPanelX(windowBandRange[0]))}
                    y2={r1(p.panelPlotBottom)}
                    stroke={DCO_PALETTE.stone}
                    strokeWidth={0.85}
                    strokeDasharray="2 3"
                  />
                  <line
                    x1={r1(p.mapPanelX(windowBandRange[1]))}
                    y1={r1(p.panelPlotTop)}
                    x2={r1(p.mapPanelX(windowBandRange[1]))}
                    y2={r1(p.panelPlotBottom)}
                    stroke={DCO_PALETTE.stone}
                    strokeWidth={0.85}
                    strokeDasharray="2 3"
                  />
                </g>
              ) : null}

              {/* Shared horizontal dotted gridlines */}
              {displayedSharedYTicks.map((tick) => {
                const ty = p.mapPanelY(tick.value);
                return (
                  <line
                    key={`grid-${p.panelIdx}-${tick.value}`}
                    x1={r1(p.panelLeft)}
                    y1={r1(ty)}
                    x2={r1(p.panelRight)}
                    y2={r1(ty)}
                    stroke={DCO_PALETTE.gridline}
                    strokeWidth={0.8}
                    strokeDasharray="2 3"
                  />
                );
              })}

              {/* Solid quiet zero baseline when locked domain spans negative & positive */}
              {zeroLineY !== null ? (
                <line
                  x1={r1(p.panelLeft)}
                  y1={r1(zeroLineY)}
                  x2={r1(p.panelRight)}
                  y2={r1(zeroLineY)}
                  stroke={DCO_PALETTE.inkQuiet}
                  strokeWidth={0.9}
                  data-zero-baseline="true"
                />
              ) : null}

              {/* Optional per-panel horizontal reference line inside locked Y-scale */}
              {typeof p.panel.referenceValue === "number" &&
              Number.isFinite(p.panel.referenceValue) &&
              p.panel.referenceValue >= yTickMin &&
              p.panel.referenceValue <= yTickMax ? (
                <line
                  x1={r1(p.panelLeft)}
                  y1={r1(p.mapPanelY(p.panel.referenceValue))}
                  x2={r1(p.panelRight)}
                  y2={r1(p.mapPanelY(p.panel.referenceValue))}
                  stroke={DCO_PALETTE.controlBorder}
                  strokeWidth={0.9}
                  strokeDasharray="3 3"
                />
              ) : null}

              {/* Optional vertical dotted regime markers */}
              {parsedRegimeMarkers.map((m, mIdx) => {
                const mx = p.mapPanelX(m.x);
                const p0Label =
                  p.panelIdx === 0 ? panel0MarkerLabelMap.get(mIdx) : undefined;
                return (
                  <g key={`rm-${p.panelIdx}-${mIdx}`}>
                    <line
                      x1={r1(mx)}
                      y1={r1(p.panelPlotTop)}
                      x2={r1(mx)}
                      y2={r1(p.panelPlotBottom)}
                      stroke={DCO_PALETTE.gridline}
                      strokeWidth={0.85}
                      strokeDasharray="2 3"
                    />
                    {p0Label ? (
                      <text
                        x={r1(p0Label.tx)}
                        y={r1(p0Label.ty)}
                        textAnchor={p0Label.anchor}
                        fontFamily={DCO_SVG_FONT_FAMILY}
                        fontSize={10}
                        fontStyle="italic"
                        fill={DCO_PALETTE.inkQuiet}
                        data-regime-label="true"
                        data-regime-lane={String(p0Label.lane)}
                      >
                        {p0Label.text}
                      </text>
                    ) : null}
                  </g>
                );
              })}

              {/* Left-column shared Y-axis spine & right-aligned ticks */}
              {p.col === 0 ? (
                <g data-panel-y-axis={p.panelId}>
                  <line
                    x1={r1(p.panelLeft)}
                    y1={r1(p.panelPlotBottom)}
                    x2={r1(p.panelLeft)}
                    y2={r1(p.panelPlotTop)}
                    stroke={DCO_PALETTE.inkContour}
                    strokeWidth={0.9}
                  />
                  {displayedSharedYTicks.map((tick) => (
                    <text
                      key={`ylbl-${p.panelIdx}-${tick.value}`}
                      x={r1(p.panelLeft - 8)}
                      y={r1(p.mapPanelY(tick.value))}
                      textAnchor="end"
                      dominantBaseline="middle"
                      fontFamily={DCO_SVG_FONT_FAMILY}
                      fontSize={11}
                      fill={DCO_PALETTE.inkQuiet}
                      style={DCO_SVG_NUMERIC_STYLE}
                    >
                      {tick.label}
                    </text>
                  ))}
                </g>
              ) : null}

              {/* Bottom-most panel in each column gets crisp X-axis spine & ticks */}
              {p.isBottomInColumn ? (
                <g data-panel-x-axis={p.panelId}>
                  <line
                    x1={r1(p.panelLeft)}
                    y1={r1(p.panelPlotBottom)}
                    x2={r1(p.panelRight)}
                    y2={r1(p.panelPlotBottom)}
                    stroke={DCO_PALETTE.inkContour}
                    strokeWidth={0.9}
                  />
                  {sharedXTicks.map((xv, xIdx) => {
                    const px = p.mapPanelX(xv);
                    const anchor =
                      sharedXTicks.length === 1
                        ? "middle"
                        : xIdx === 0
                          ? "start"
                          : xIdx === sharedXTicks.length - 1
                            ? "end"
                            : "middle";
                    return (
                      <text
                        key={`xlbl-${p.panelIdx}-${xIdx}`}
                        x={r1(px)}
                        y={r1(p.panelPlotBottom + 16)}
                        textAnchor={anchor}
                        fontFamily={DCO_SVG_FONT_FAMILY}
                        fontSize={11}
                        fill={DCO_PALETTE.inkQuiet}
                        style={DCO_SVG_NUMERIC_STYLE}
                      >
                        {formatPanelTickX(xv, xTickDecimals)}
                      </text>
                    );
                  })}
                </g>
              ) : (
                <line
                  x1={r1(p.panelLeft)}
                  y1={r1(p.panelPlotBottom)}
                  x2={r1(p.panelRight)}
                  y2={r1(p.panelPlotBottom)}
                  stroke={DCO_PALETTE.gridline}
                  strokeWidth={0.85}
                />
              )}
            </g>
          );
        })}
      </g>

      {/* Pass 1: Grouped clipped watercolour area washes (<= 5 filter groups total) */}
      {showAreaWash ? (
        <g data-wash-layer="areas">
          {SMALL_MULTIPLES_DRAW_ORDER.map((tone) => {
            const items = areaWashesByTone[tone];
            if (items.length === 0) return null;
            return (
              <g
                key={`sm-wash-${tone}`}
                filter={`url(#${ids.filterId(tone)})`}
                data-wash-tone={tone}
              >
                {items.map((item) => (
                  <path
                    key={item.key}
                    d={item.d}
                    clipPath={`url(#${item.clipId})`}
                    fill={TONE_TOKENS[tone].wash}
                    fillOpacity={0.38}
                    stroke="none"
                  />
                ))}
              </g>
            );
          })}
        </g>
      ) : null}

      {/* Pass 2: Unfiltered 1.1px #2B2926 contours, isolated dots & empty panel notices */}
      <g data-contour-layer="true">
        {laidOutPanels.map((p) => (
          <g
            key={`panel-${p.panelId}-${p.panelIdx}`}
            data-panel-id={p.panelId}
            data-panel-tone={p.tone}
            data-panel-verdict={p.panel.verdict}
            data-panel-domain={sharedDomainAttr}
            data-panel-plot-top={String(r1(p.panelPlotTop))}
            data-panel-plot-bottom={String(r1(p.panelPlotBottom))}
          >
            {p.isEmpty ? (
              <text
                x={r1(p.panelLeft + panelW / 2)}
                y={r1(p.panelPlotTop + panelPlotH / 2)}
                textAnchor="middle"
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={11.5}
                fontStyle="italic"
                fill={DCO_PALETTE.inkQuiet}
                data-panel-empty="true"
              >
                No verified observations
              </text>
            ) : (
              <g clipPath={`url(#${p.clipId})`}>
                {p.linePaths.map((d, segIdx) => (
                  <path
                    key={`seg-${p.panelId}-${p.panelIdx}-${segIdx}`}
                    d={d}
                    fill="none"
                    stroke={DCO_PALETTE.inkContour}
                    strokeWidth={1.1}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    data-series-path="true"
                    data-panel-path={p.panelId}
                  />
                ))}
                {p.isolatedPoints.map((pt) => (
                  <circle
                    key={`iso-${p.panelId}-${p.panelIdx}-${pt.index}`}
                    cx={pt.x}
                    cy={pt.y}
                    r={2.8}
                    fill={TONE_TOKENS[p.tone].wash}
                    stroke={DCO_PALETTE.inkContour}
                    strokeWidth={1.1}
                    data-isolated-point="true"
                    data-panel-id={p.panelId}
                  />
                ))}
              </g>
            )}
          </g>
        ))}
      </g>

      {xLabel ? (
        <text
          x={r1(outerLeft + (viewWidth - outerLeft - outerRight) / 2)}
          y={r1(viewHeight - 12)}
          textAnchor="middle"
          fontFamily={DCO_SVG_FONT_FAMILY}
          fontSize={12}
          fontStyle="italic"
          fill={DCO_PALETTE.inkQuiet}
        >
          {xLabel}
        </text>
      ) : null}
    </svg>
  );

  return wrapPlateIfNeeded(svgElement);
}
