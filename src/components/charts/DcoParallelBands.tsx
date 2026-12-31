import type { ReactNode } from "react";
import { UNICODE_MINUS, formatPercent } from "@/lib/format";
import type { EvolutionData } from "@/lib/types";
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
  r1,
  solveLabelCollisions,
  splitAreaPathsByNulls,
  truncateLabel,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export interface DcoParallelBandPoint {
  readonly year: number;
  readonly value: number | null;
}

export interface DcoParallelBandCallout {
  readonly year: number;
  readonly value: number;
  readonly label: string;
}

export interface DcoParallelBandItem {
  readonly id: string;
  readonly title: string;
  readonly unit?: string;
  readonly providerAttribution?: string;
  /** Direct structural alias for `EvolutionParallelBand['provider_attribution']`. */
  readonly provider_attribution?: string;
  readonly linkedReplicationSlug?: string;
  /** Direct structural alias for `EvolutionParallelBand['linked_replication_slug']`. */
  readonly linked_replication_slug?: string;
  readonly points: readonly DcoParallelBandPoint[];
  readonly callouts?: readonly DcoParallelBandCallout[];
  readonly tone?: WatercolourTone;
  readonly focal?: boolean;
  readonly zeroBaseline?: boolean;
  readonly yDomain?: readonly [number, number];
}

export interface DcoParallelRegime {
  readonly id: string;
  readonly label: string;
  readonly years?: string;
  readonly startYear?: number;
  /** Direct structural alias for `EvolutionRegime['start_year']`. */
  readonly start_year?: number;
  readonly endYear?: number;
  /** Direct structural alias for `EvolutionRegime['end_year']`. */
  readonly end_year?: number;
}

export interface DcoParallelRegimeMarker {
  readonly id?: string;
  readonly year: number;
  readonly label: string;
}

export interface DcoParallelBandsProps extends DcoPlateMetaProps {
  readonly bands: readonly DcoParallelBandItem[];
  readonly regimes?: readonly DcoParallelRegime[];
  readonly regimeMarkers?: readonly DcoParallelRegimeMarker[];
  /** Explicit shared X year domain [minYear, maxYear]; auto-derived across all bands when omitted. */
  readonly xDomain?: readonly [number, number];
  /** Per-band inner plot height in viewBox units (clamped 64..180). Default: 92 */
  readonly bandHeight?: number;
  /** Render clipped watercolour area washes beneath each band curve. Default: true */
  readonly showAreaWash?: boolean;
  /** Default tone for focal or undifferentiated bands. Default: "sage" */
  readonly defaultTone?: WatercolourTone;
  /** Optional single focal band ID (Imhof quiet-ground rule). */
  readonly focalBandId?: string;
  readonly xLabel?: string;
  readonly decimals?: number;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

const BAND_WASH_DRAW_ORDER: readonly WatercolourTone[] = [
  "stone",
  "slate",
  "peach",
  "sage",
  "rose",
] as const;

function resolveTone(tone: WatercolourTone | undefined, fallback: WatercolourTone): WatercolourTone {
  if (tone && Object.hasOwn(TONE_TOKENS, tone)) {
    return tone;
  }
  return Object.hasOwn(TONE_TOKENS, fallback) ? fallback : "sage";
}

function isNonNullObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Pure defensive adapter mapping `EvolutionData` parallel bands and macro
 * regimes directly to `DcoParallelBands` props.
 */
export function evolutionToParallelBandsProps(
  data: Pick<EvolutionData, "parallel_bands" | "regimes">,
  options?: {
    readonly focalBandId?: string;
    readonly bandTones?: Readonly<Partial<Record<string, WatercolourTone>>>;
  },
): Pick<DcoParallelBandsProps, "bands" | "regimes"> {
  const rawBands = Array.isArray(data?.parallel_bands) ? data.parallel_bands : [];
  const rawRegimes = Array.isArray(data?.regimes) ? data.regimes : [];
  const focalId = options?.focalBandId;
  const bandTones = options?.bandTones;

  const bands: DcoParallelBandItem[] = rawBands
    .filter((b): b is EvolutionData["parallel_bands"][number] => isNonNullObject(b))
    .map((b) => {
      const explicitTone = bandTones && Object.hasOwn(bandTones, b.id) ? bandTones[b.id] : undefined;
      return {
        id: b.id,
        title: b.title,
        unit: b.unit,
        providerAttribution: b.provider_attribution,
        linkedReplicationSlug: b.linked_replication_slug,
        points: Array.isArray(b.points)
          ? b.points
              .filter(
                (pt): pt is EvolutionData["parallel_bands"][number]["points"][number] =>
                  isNonNullObject(pt),
              )
              .map((pt) => ({ year: pt.year, value: pt.value }))
          : [],
        callouts: Array.isArray(b.callouts)
          ? b.callouts
              .filter(
                (c): c is EvolutionData["parallel_bands"][number]["callouts"][number] =>
                  isNonNullObject(c),
              )
              .map((c) => ({ year: c.year, value: c.value, label: c.label }))
          : [],
        tone: explicitTone,
        focal: focalId ? b.id === focalId : undefined,
      };
    });

  const regimes: DcoParallelRegime[] = rawRegimes
    .filter((r): r is EvolutionData["regimes"][number] => isNonNullObject(r))
    .map((r) => ({
      id: r.id,
      label: r.label,
      years: r.years,
      startYear: r.start_year,
      endYear: r.end_year,
    }));

  return { bands, regimes };
}

interface SanitizedBandPoint {
  readonly year: number;
  readonly value: number | null;
  readonly origIdx: number;
}

interface HeaderLabelLayout {
  readonly id: string;
  readonly text: string;
  readonly x: number;
  readonly y: number;
  readonly anchor: "start" | "middle" | "end";
  readonly lane: number;
}

interface RegimeDivider {
  readonly id: string;
  readonly year: number;
  readonly px: number;
}

function intervalsOverlap(
  a: readonly [number, number],
  b: readonly [number, number],
): boolean {
  return a[0] < b[1] + 6 && b[0] < a[1] + 6;
}

function formatYearTick(val: number, decimals: number): string {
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

function formatBandTickY(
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

function selectConciseBandTicks(ticks: readonly number[]): number[] {
  if (ticks.length <= 4) {
    return [...ticks];
  }
  const first = ticks[0];
  const last = ticks[ticks.length - 1];
  const out: number[] = [first];
  if (first < 0 && last > 0) {
    out.push(0);
  } else {
    const mid = ticks[Math.floor(ticks.length / 2)];
    if (mid > first && mid < last) {
      out.push(mid);
    }
  }
  out.push(last);
  return out;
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
  points: readonly SanitizedBandPoint[],
): FiniteDataPoint[][] {
  const runs: FiniteDataPoint[][] = [];
  let current: FiniteDataPoint[] = [];
  for (const pt of points) {
    if (
      pt &&
      typeof pt.year === "number" &&
      Number.isFinite(pt.year) &&
      typeof pt.value === "number" &&
      Number.isFinite(pt.value)
    ) {
      current.push({ x: pt.year, y: pt.value, index: pt.origIdx });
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

/**
 * Multi-regime stacked parallel-band space-time narrative sharing ONE common
 * synchronized X-axis, continuous vertical dotted regime boundaries, per-band
 * independent local Y-scales, grouped clipped watercolour washes + crisp 1.1px
 * `#2B2926` contours, null-gap splitting, and surgical `●` callouts.
 * Universal RSC + Client component.
 */
export function DcoParallelBands({
  bands,
  regimes = [],
  regimeMarkers = [],
  xDomain,
  bandHeight = 92,
  showAreaWash = true,
  defaultTone = "sage",
  focalBandId,
  xLabel,
  decimals,
  seed = 31,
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
}: DcoParallelBandsProps) {
  const ids = useWatercolourIds();
  const isPlateWrapped = Boolean(headline?.trim() && provenance?.trim());
  const safeDefaultTone = resolveTone(defaultTone, "sage");
  const resolvedAriaTitle =
    ariaTitle ?? headline ?? "Multi-regime parallel bands chart";
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    `Parallel-band space-time narrative comparing ${bands.length} macroeconomic series on a shared timeline.`;

  const wrapPlateIfNeeded = (body: ReactNode, explicitEmpty?: string) => {
    if (isPlateWrapped && headline && provenance) {
      return (
        <DcoPlate
          kicker={kicker}
          headline={headline}
          subtitle={subtitle}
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

  // Sanitize bands & compute global finite point count (callouts never rescue empty bands).
  const safeBands: readonly DcoParallelBandItem[] = Array.isArray(bands)
    ? bands
    : [];
  let totalFinitePoints = 0;
  let dataXMin = Number.POSITIVE_INFINITY;
  let dataXMax = Number.NEGATIVE_INFINITY;

  const sanitizedBands: {
    readonly band: DcoParallelBandItem;
    readonly bandIdx: number;
    readonly sortedPoints: SanitizedBandPoint[];
  }[] = [];

  for (let bandIdx = 0; bandIdx < safeBands.length; bandIdx += 1) {
    const band = safeBands[bandIdx];
    const rawPts: readonly DcoParallelBandPoint[] = Array.isArray(band.points)
      ? band.points
      : [];
    const unsorted: SanitizedBandPoint[] = [];
    for (let i = 0; i < rawPts.length; i += 1) {
      const pt = rawPts[i];
      if (!pt || typeof pt.year !== "number" || !Number.isFinite(pt.year)) {
        continue;
      }
      const finiteVal =
        typeof pt.value === "number" && Number.isFinite(pt.value)
          ? pt.value
          : null;
      unsorted.push({ year: pt.year, value: finiteVal, origIdx: i });
      if (finiteVal !== null) {
        totalFinitePoints += 1;
        if (pt.year < dataXMin) dataXMin = pt.year;
        if (pt.year > dataXMax) dataXMax = pt.year;
      }
    }

    const sortedPoints = unsorted.toSorted((a, b) => {
      if (a.year !== b.year) {
        return a.year < b.year ? -1 : 1;
      }
      return a.origIdx - b.origIdx;
    });

    sanitizedBands.push({
      band,
      bandIdx,
      sortedPoints,
    });
  }

  const renderEmptyNotice = () => {
    const resolvedEmpty =
      emptyMessage ?? "No verified multi-regime observations available.";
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

  if (safeBands.length === 0 || totalFinitePoints === 0) {
    return renderEmptyNotice();
  }

  // Resolve shared X-domain across all bands.
  let globalXMin = dataXMin;
  let globalXMax = dataXMax;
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

  // Single shared X-domain tolerance & per-band visibility intersection check (matches DcoSmallMultiples).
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

  let visibleBandCount = 0;
  const visibilityFilteredBands = sanitizedBands.map(({ band, bandIdx, sortedPoints }) => {
    if (isNearFlatX) {
      const matchedPoints = sortedPoints.filter(
        (pt) =>
          pt.year === globalXMin ||
          (Number.isFinite(pt.year - globalXMin) && Math.abs(pt.year - globalXMin) <= xEps),
      );
      const hasMatchedFinite = matchedPoints.some((pt) => pt.value !== null);
      if (hasMatchedFinite) {
        visibleBandCount += 1;
      }
      return {
        band,
        bandIdx,
        sortedPoints: matchedPoints,
        isEmpty: !hasMatchedFinite,
      };
    }

    let hasVisibleObservation = false;
    for (let i = 0; i < sortedPoints.length; i += 1) {
      const curr = sortedPoints[i];
      if (curr.value === null) continue;
      if (curr.year >= globalXMin - xEps && curr.year <= globalXMax + xEps) {
        hasVisibleObservation = true;
        break;
      }
      if (i + 1 < sortedPoints.length) {
        const next = sortedPoints[i + 1];
        if (
          next.value !== null &&
          curr.year <= globalXMax + xEps &&
          next.year >= globalXMin - xEps
        ) {
          hasVisibleObservation = true;
          break;
        }
      }
    }
    if (hasVisibleObservation) {
      visibleBandCount += 1;
    }
    return {
      band,
      bandIdx,
      sortedPoints,
      isEmpty: !hasVisibleObservation,
    };
  });

  if (visibleBandCount === 0) {
    return renderEmptyNotice();
  }

  // Layout constants.
  const viewWidth = 960;
  const plotLeft = 76;
  const plotRight = 924;
  const plotW = plotRight - plotLeft;
  const axisRight = plotRight + 12;

  const resolvedBandPlotH =
    typeof bandHeight === "number" && Number.isFinite(bandHeight)
      ? Math.max(64, Math.min(180, Math.round(bandHeight)))
      : 92;
  const bandHeaderH = 26;
  const bandPadBottom = 16;
  const bandSlotH = bandHeaderH + resolvedBandPlotH + bandPadBottom;
  const bandGap = 8;

  // Strict in-domain X mapper for regimes, regimeMarkers, and callouts (rejects off-domain coords).
  const mapXInDomain = (val: number): number | null => {
    if (typeof val !== "number" || !Number.isFinite(val)) {
      return null;
    }
    if (isNearFlatX) {
      const eq =
        val === globalXMin ||
        (Number.isFinite(val - globalXMin) && Math.abs(val - globalXMin) <= xEps);
      return eq ? plotLeft + plotW / 2 : null;
    }
    if (val < globalXMin - xEps || val > globalXMax + xEps) {
      return null;
    }
    const rawRatio = normaliseLinearRatio(val, globalXMin, globalXMax);
    const clampedRatio = Number.isFinite(rawRatio)
      ? Math.min(1, Math.max(0, rawRatio))
      : 0.5;
    return plotLeft + clampedRatio * plotW;
  };

  // Strict [0, 1] X mapper for data coordinates already clipped to [globalXMin, globalXMax].
  const mapXStrict = (val: number): number => {
    if (isNearFlatX) {
      return plotLeft + plotW / 2;
    }
    const rawRatio = normaliseLinearRatio(val, globalXMin, globalXMax);
    const clampedRatio = Number.isFinite(rawRatio)
      ? Math.min(1, Math.max(0, rawRatio))
      : 0.5;
    return plotLeft + clampedRatio * plotW;
  };

  // Resolve top regime headers & synchronized vertical dotted dividers.
  const dividerByRoundedPx = new Map<number, RegimeDivider>();
  const registerDivider = (id: string, year: number, px: number) => {
    const rx = r1(px);
    if (rx <= plotLeft + 1 || rx >= plotRight - 1) {
      return;
    }
    if (!dividerByRoundedPx.has(rx)) {
      dividerByRoundedPx.set(rx, { id, year, px });
    }
  };

  const laneIntervals: [number, number][][] = [];
  const headerLabels: HeaderLabelLayout[] = [];
  let maxUsedLane = -1;

  const assignLane = (
    interval: readonly [number, number],
  ): number => {
    for (let lane = 0; lane < laneIntervals.length; lane += 1) {
      if (!laneIntervals[lane].some((ex) => intervalsOverlap(ex, interval))) {
        laneIntervals[lane].push([interval[0], interval[1]]);
        if (lane > maxUsedLane) maxUsedLane = lane;
        return lane;
      }
    }
    const newLane = laneIntervals.length;
    laneIntervals.push([[interval[0], interval[1]]]);
    if (newLane > maxUsedLane) maxUsedLane = newLane;
    return newLane;
  };

  // Process regime spans.
  const safeRegimes = Array.isArray(regimes) ? regimes : [];
  for (let i = 0; i < safeRegimes.length; i += 1) {
    const reg = safeRegimes[i];
    if (!reg) continue;
    const rawStart =
      typeof reg.startYear === "number" && Number.isFinite(reg.startYear)
        ? reg.startYear
        : typeof reg.start_year === "number" && Number.isFinite(reg.start_year)
          ? reg.start_year
          : null;
    const rawEnd =
      typeof reg.endYear === "number" && Number.isFinite(reg.endYear)
        ? reg.endYear
        : typeof reg.end_year === "number" && Number.isFinite(reg.end_year)
          ? reg.end_year
          : null;
    if (rawStart === null || rawEnd === null) continue;
    const regLo = Math.min(rawStart, rawEnd);
    const regHi = Math.max(rawStart, rawEnd);

    if (regHi < globalXMin || regLo > globalXMax) {
      continue;
    }

    const startPx = mapXInDomain(Math.max(globalXMin, regLo));
    const endPx = mapXInDomain(Math.min(globalXMax, regHi));
    if (startPx === null || endPx === null) {
      continue;
    }

    if (regLo > globalXMin && regLo < globalXMax) {
      const boundPx = mapXInDomain(regLo);
      if (boundPx !== null) {
        registerDivider(reg.id, regLo, boundPx);
      }
    }

    const clampedStartX = Math.min(startPx, endPx);
    const clampedEndX = Math.max(startPx, endPx);
    const spanW = clampedEndX - clampedStartX;
    const centerX = clampedStartX / 2 + clampedEndX / 2;

    const rawFullText =
      reg.years && reg.years.trim().length > 0 && spanW >= 180
        ? `${reg.label} (${reg.years})`
        : reg.label;
    const maxRegimeChars =
      spanW >= 180
        ? Math.min(54, Math.max(18, Math.floor((spanW - 12) / 6.6)))
        : 22;
    const fullText = truncateLabel(rawFullText, maxRegimeChars);
    const estW = Math.max(64, Math.min(plotW - 4, fullText.length * 6.5 + 8));

    let anchor: "start" | "middle" | "end" = "middle";
    let tx = centerX;
    let interval: [number, number] = [centerX - estW / 2, centerX + estW / 2];

    if (centerX + estW / 2 > plotRight - 2) {
      anchor = "end";
      tx = plotRight - 2;
      interval = [tx - estW, tx];
    } else if (centerX - estW / 2 < plotLeft + 2) {
      anchor = "start";
      tx = plotLeft + 2;
      interval = [tx, tx + estW];
    }

    const lane = assignLane(interval);
    headerLabels.push({
      id: `regime-${reg.id}-${i}`,
      text: fullText,
      x: tx,
      y: 18 + lane * 15,
      anchor,
      lane,
    });
  }

  // Process explicit point regime markers (sorted ascending by px for clean staggering).
  const safeMarkers = (Array.isArray(regimeMarkers) ? regimeMarkers : [])
    .map((m, idx) => {
      if (!m || typeof m.year !== "number" || !Number.isFinite(m.year)) {
        return null;
      }
      const px = mapXInDomain(m.year);
      if (px === null) return null;
      return {
        id: m.id ?? `marker-${idx}`,
        year: m.year,
        label: m.label,
        px,
      };
    })
    .filter((m): m is NonNullable<typeof m> => m !== null)
    .toSorted((a, b) => a.px - b.px);

  for (let i = 0; i < safeMarkers.length; i += 1) {
    const marker = safeMarkers[i];
    // Include marker divider even if on plot interior (and allow boundary markers too).
    const rx = r1(marker.px);
    if (!dividerByRoundedPx.has(rx)) {
      dividerByRoundedPx.set(rx, {
        id: marker.id,
        year: marker.year,
        px: marker.px,
      });
    }

    const displayLabel = truncateLabel(marker.label, 22);
    const estW = Math.max(68, displayLabel.length * 6.5 + 10);

    let nearRight = marker.px + 4 + estW > plotRight - 2;
    if (nearRight && marker.px - 4 - estW < plotLeft + 2) {
      nearRight = marker.px - plotLeft > plotRight - marker.px;
    }

    const anchor: "start" | "end" = nearRight ? "end" : "start";
    const tx = nearRight
      ? Math.min(plotRight - 2, Math.max(plotLeft + estW + 2, marker.px - 4))
      : Math.max(plotLeft + 2, Math.min(plotRight - estW - 2, marker.px + 4));
    const interval: [number, number] = nearRight
      ? [tx - estW, tx]
      : [tx, tx + estW];

    const lane = assignLane(interval);
    headerLabels.push({
      id: `marker-${marker.id}-${i}`,
      text: displayLabel,
      x: tx,
      y: 18 + lane * 15,
      anchor,
      lane,
    });
  }

  const regimeDividers = Array.from(dividerByRoundedPx.values()).toSorted(
    (a, b) => a.px - b.px,
  );

  const usedLanes = maxUsedLane + 1;
  const bandsTop = usedLanes > 0 ? 14 + usedLanes * 15 + 12 : 16;
  const bandsBottom =
    bandsTop +
    sanitizedBands.length * bandSlotH +
    Math.max(0, sanitizedBands.length - 1) * bandGap;
  const bottomAxisH = xLabel ? 56 : 42;
  const viewHeight = r1(bandsBottom + bottomAxisH);

  // Determine whether any band explicitly flags focal status.
  const anyBandFocal =
    Boolean(focalBandId) || sanitizedBands.some((entry) => entry.band.focal === true);

  // Compute per-band geometry, per-band clipPaths, area washes, paths, isolated points, and callouts.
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

  const renderedBands = visibilityFilteredBands.map(({ band, bandIdx, sortedPoints, isEmpty }) => {
    const bandTop = bandsTop + bandIdx * (bandSlotH + bandGap);
    const bandPlotTop = bandTop + bandHeaderH;
    const bandPlotBottom = bandPlotTop + resolvedBandPlotH;
    const clipId = ids.clipId(`band-${bandIdx}`);

    const inferredTone: WatercolourTone = band.tone
      ? resolveTone(band.tone, safeDefaultTone)
      : anyBandFocal
        ? band.id === focalBandId || band.focal === true
          ? safeDefaultTone
          : "stone"
        : safeDefaultTone;

    const providerText =
      (band.providerAttribution ?? band.provider_attribution)?.trim() || "";
    const unitText = band.unit?.trim() || "";
    const isPercent = unitText === "%";

    if (isEmpty) {
      return {
        band,
        bandIdx,
        clipId,
        tone: inferredTone,
        providerText,
        unitText,
        isPercent,
        bandTop,
        bandPlotTop,
        bandPlotBottom,
        isEmpty: true as const,
      };
    }

    // Filter callouts strictly to finite values inside the plotted X domain.
    const rawCallouts: readonly DcoParallelBandCallout[] = Array.isArray(
      band.callouts,
    )
      ? band.callouts
      : [];
    const inRangeCallouts = rawCallouts
      .map((c, cIdx) => {
        if (
          !c ||
          typeof c.year !== "number" ||
          !Number.isFinite(c.year) ||
          typeof c.value !== "number" ||
          !Number.isFinite(c.value)
        ) {
          return null;
        }
        const cx = mapXInDomain(c.year);
        if (cx === null) return null;
        return { callout: c, idx: cIdx, cx };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);

    // Partition sorted series into contiguous finite runs (breaking cleanly at null/non-finite gaps).
    const dataRuns = extractFiniteDataRuns(sortedPoints);

    // Local Y-scale derived from X-clipped visible values (or explicit band.yDomain).
    const hasExplicitYDomain =
      band.yDomain &&
      band.yDomain.length >= 2 &&
      typeof band.yDomain[0] === "number" &&
      Number.isFinite(band.yDomain[0]) &&
      typeof band.yDomain[1] === "number" &&
      Number.isFinite(band.yDomain[1]);

    let rawMinY = Number.POSITIVE_INFINITY;
    let rawMaxY = Number.NEGATIVE_INFINITY;
    if (!hasExplicitYDomain) {
      const includeY = (v: number) => {
        if (v < rawMinY) rawMinY = v;
        if (v > rawMaxY) rawMaxY = v;
      };
      if (isNearFlatX) {
        for (const run of dataRuns) {
          for (const pt of run) {
            includeY(pt.y);
          }
        }
      } else {
        for (const run of dataRuns) {
          if (run.length === 1) {
            if (run[0].x >= globalXMin - xEps && run[0].x <= globalXMax + xEps) {
              includeY(run[0].y);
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
              includeY(xClipped.y0);
              includeY(xClipped.y1);
            }
          }
        }
        if (!Number.isFinite(rawMinY) || !Number.isFinite(rawMaxY)) {
          for (const run of dataRuns) {
            for (const pt of run) {
              if (pt.x >= globalXMin - xEps && pt.x <= globalXMax + xEps) {
                includeY(pt.y);
              }
            }
          }
        }
        if (!Number.isFinite(rawMinY) || !Number.isFinite(rawMaxY)) {
          for (const run of dataRuns) {
            for (const pt of run) {
              includeY(pt.y);
            }
          }
        }
      }
    }

    const yTicks = hasExplicitYDomain && band.yDomain
      ? computeNiceTicks(band.yDomain[0], band.yDomain[1], 3, Boolean(band.zeroBaseline))
      : computeNiceTicks(rawMinY, rawMaxY, 3, Boolean(band.zeroBaseline));

    const yTickMin = yTicks[0];
    const yTickMax = yTicks[yTicks.length - 1];
    const conciseYTicks = selectConciseBandTicks(yTicks);
    const yDec =
      typeof decimals === "number" && Number.isFinite(decimals)
        ? Math.max(0, Math.min(12, Math.trunc(decimals)))
        : getTickDecimals(conciseYTicks);
    const displayedYTicks = deduplicateTicksByLabel(
      conciseYTicks.map((value) => ({
        value,
        label: formatBandTickY(value, yDec, isPercent),
      })),
    );

    // Strict [0, 1] Y mapper for data coordinates already clipped to [yTickMin, yTickMax].
    const mapBandY = (val: number): number => {
      const rawRatio = normaliseLinearRatio(val, yTickMin, yTickMax);
      const clampedRatio = Number.isFinite(rawRatio)
        ? Math.min(1, Math.max(0, rawRatio))
        : 0.5;
      return bandPlotBottom - clampedRatio * resolvedBandPlotH;
    };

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
      mapXStrict,
      mapBandY,
    );

    if (showAreaWash && !isNearFlatX) {
      const baseDataY = yTickMin <= 0 && yTickMax >= 0 ? 0 : yTickMin;
      const areaBaselineY = mapBandY(baseDataY);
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
          mapXStrict,
          mapBandY,
        );
        if (
          clippedScreenRun.length < 2 ||
          !runHasVisibleClippedArea(
            clippedScreenRun,
            areaBaselineY,
            plotLeft,
            plotRight,
            bandPlotTop,
            bandPlotBottom,
          )
        ) {
          continue;
        }
        const polygons = splitAreaPathsByNulls(clippedScreenRun, areaBaselineY);
        for (const poly of polygons) {
          areaWashesByTone[inferredTone].push({
            key: `${band.id}-${bandIdx}-area-${polyCounter}`,
            d: poly,
            clipId,
          });
          polyCounter += 1;
        }
      }
    }

    // Keep only callouts whose Y also falls inside the band's plotted Y domain (scale-relative tolerance).
    const plottedCallouts = inRangeCallouts
      .filter((item) => {
        const y = item.callout.value;
        return y >= yTickMin - yEps && y <= yTickMax + yEps;
      })
      .map((item) => {
        const cy = mapBandY(item.callout.value);
        const alignEnd = item.cx > plotLeft + plotW * 0.65;
        return {
          id: `${band.id}-${bandIdx}-callout-${item.idx}`,
          cx: item.cx,
          cy,
          alignEnd,
          label: truncateLabel(item.callout.label, 26),
        };
      });

    const leftCallouts = plottedCallouts.filter((c) => !c.alignEnd);
    const rightCallouts = plottedCallouts.filter((c) => c.alignEnd);
    const solvedLeft = solveLabelCollisions(
      leftCallouts.map((c) => ({ id: c.id, y: c.cy - 8 })),
      15,
      bandPlotTop + 10,
      bandPlotBottom - 10,
    );
    const solvedRight = solveLabelCollisions(
      rightCallouts.map((c) => ({ id: c.id, y: c.cy - 8 })),
      15,
      bandPlotTop + 10,
      bandPlotBottom - 10,
    );

    const laidOutCallouts = plottedCallouts.map((c) => {
      const solvedY = c.alignEnd
        ? (solvedRight.get(c.id) ?? c.cy)
        : (solvedLeft.get(c.id) ?? c.cy);
      const tx = c.alignEnd
        ? Math.max(plotLeft + 8, c.cx - 10)
        : Math.min(plotRight - 8, c.cx + 10);
      return { ...c, solvedY, tx };
    });

    const zeroLineY =
      yTickMin < 0 && yTickMax > 0 ? mapBandY(0) : null;

    return {
      band,
      bandIdx,
      clipId,
      tone: inferredTone,
      providerText,
      unitText,
      isPercent,
      bandTop,
      bandPlotTop,
      bandPlotBottom,
      isEmpty: false as const,
      yTickMin,
      yTickMax,
      displayedYTicks,
      mapBandY,
      linePaths,
      isolatedPoints,
      laidOutCallouts,
      zeroLineY,
    };
  });

  // Shared bottom X-axis ticks (collapses near-flat X & deduplicates all identical tick labels).
  const rawXAxisTicks: { value: number; px: number; label: string }[] = [];
  if (isNearFlatX) {
    const dec = getTickDecimals([globalXMin]);
    rawXAxisTicks.push({
      value: globalXMin,
      px: plotLeft + plotW / 2,
      label: formatYearTick(globalXMin, dec),
    });
  } else {
    const candidateXTicks = computeNiceTicks(globalXMin, globalXMax, 7, false);
    const xDec = getTickDecimals(candidateXTicks);
    for (const tv of candidateXTicks) {
      if (tv < globalXMin - xEps || tv > globalXMax + xEps) continue;
      const rawRatio = normaliseLinearRatio(tv, globalXMin, globalXMax);
      const clampedRatio = Number.isFinite(rawRatio)
        ? Math.min(1, Math.max(0, rawRatio))
        : 0.5;
      const px = plotLeft + clampedRatio * plotW;
      rawXAxisTicks.push({ value: tv, px, label: formatYearTick(tv, xDec) });
    }
    if (rawXAxisTicks.length < 2) {
      rawXAxisTicks.length = 0;
      const fallbackDec = getTickDecimals([globalXMin, globalXMax]);
      const startLabel = formatYearTick(globalXMin, fallbackDec);
      const endLabel = formatYearTick(globalXMax, fallbackDec);
      if (startLabel === endLabel) {
        rawXAxisTicks.push({
          value: globalXMin / 2 + globalXMax / 2,
          px: plotLeft + plotW / 2,
          label: startLabel,
        });
      } else {
        rawXAxisTicks.push(
          { value: globalXMin, px: plotLeft, label: startLabel },
          { value: globalXMax, px: plotRight, label: endLabel },
        );
      }
    }
  }

  const xAxisTicks = deduplicateTicksByLabel(rawXAxisTicks);
  if (xAxisTicks.length === 1) {
    xAxisTicks[0] = {
      value: globalXMin / 2 + globalXMax / 2,
      px: plotLeft + plotW / 2,
      label: xAxisTicks[0].label,
    };
  }

  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;

  const svgElement = (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-labelledby={`${titleId} ${descId}`}
      viewBox={`0 0 ${viewWidth} ${viewHeight}`}
      preserveAspectRatio="xMidYMid meet"
      data-parallel-bands="true"
      data-shared-x-domain={`${globalXMin},${globalXMax}`}
      className="block h-auto w-full bg-dco-canvas"
    >
      <title id={titleId}>{resolvedAriaTitle}</title>
      <desc id={descId}>{resolvedAriaDesc}</desc>

      <WatercolourDefs ids={ids} seed={seed} />

      <defs>
        {renderedBands.map((entry) => (
          <clipPath key={entry.clipId} id={entry.clipId}>
            <rect
              x={r1(plotLeft)}
              y={r1(entry.bandPlotTop)}
              width={r1(plotW)}
              height={r1(resolvedBandPlotH)}
            />
          </clipPath>
        ))}
      </defs>

      {/* Alternating band paper washes and horizontal dividers */}
      <g data-band-surfaces="true">
        {renderedBands.map((entry) => (
          <g key={`surface-${entry.band.id}-${entry.bandIdx}`}>
            {entry.bandIdx % 2 === 1 ? (
              <rect
                x={r1(plotLeft)}
                y={r1(entry.bandTop)}
                width={r1(plotW)}
                height={r1(bandSlotH)}
                fill={DCO_PALETTE.stoneSoft}
                fillOpacity={0.45}
              />
            ) : null}
            {entry.bandIdx > 0 ? (
              <line
                x1={r1(plotLeft)}
                y1={r1(entry.bandTop - bandGap / 2)}
                x2={r1(plotRight)}
                y2={r1(entry.bandTop - bandGap / 2)}
                stroke={DCO_PALETTE.gridline}
                strokeWidth={0.9}
              />
            ) : null}
          </g>
        ))}
        <line
          x1={r1(plotLeft)}
          y1={r1(bandsTop)}
          x2={r1(plotRight)}
          y2={r1(bandsTop)}
          stroke={DCO_PALETTE.gridline}
          strokeWidth={0.9}
        />
      </g>

      {/* Top regime headers & continuous vertical dotted regime dividers across all bands */}
      <g data-regime-dividers="true">
        {regimeDividers.map((div) => (
          <line
            key={`divider-${div.id}-${r1(div.px)}`}
            x1={r1(div.px)}
            y1={r1(bandsTop)}
            x2={r1(div.px)}
            y2={r1(bandsBottom)}
            stroke={DCO_PALETTE.gridline}
            strokeWidth={1}
            strokeDasharray="2 3"
            data-regime-divider={div.id}
            data-regime-year={String(div.year)}
          />
        ))}
        {headerLabels.map((lbl) => (
          <text
            key={lbl.id}
            x={r1(lbl.x)}
            y={r1(lbl.y)}
            textAnchor={lbl.anchor}
            fontFamily={DCO_SVG_FONT_FAMILY}
            fontSize={11.5}
            fontStyle="italic"
            fill={DCO_PALETTE.inkQuiet}
            data-regime-label="true"
            data-regime-lane={String(lbl.lane)}
          >
            {lbl.text}
          </text>
        ))}
      </g>

      {/* Per-band horizontal gridlines, local Y-axis spines, band titles & empty band notices */}
      <g data-band-frames="true">
        {renderedBands.map((entry) => {
          const headerY = r1(entry.bandTop + 17);
          const maxTitleChars = entry.providerText ? 48 : 68;
          const displayTitle = truncateLabel(entry.band.title, maxTitleChars);

          return (
            <g key={`frame-${entry.band.id}-${entry.bandIdx}`}>
              {/* Horizontal band header (never rotated 90 degrees) */}
              <text
                x={r1(plotLeft + 6)}
                y={headerY}
                textAnchor="start"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={13}
                fontWeight={600}
                fill={DCO_PALETTE.inkPrimary}
              >
                {displayTitle}
                {entry.unitText ? (
                  <tspan
                    fontWeight={400}
                    fontStyle="italic"
                    fill={DCO_PALETTE.inkQuiet}
                  >
                    {`  (${entry.unitText})`}
                  </tspan>
                ) : null}
              </text>

              {entry.providerText ? (
                <text
                  x={r1(plotRight - 4)}
                  y={headerY}
                  textAnchor="end"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={11}
                  fontStyle="italic"
                  fill={DCO_PALETTE.inkQuiet}
                >
                  {truncateLabel(entry.providerText, 36)}
                </text>
              ) : null}

              {/* Local left vertical axis spine */}
              <line
                x1={r1(plotLeft)}
                y1={r1(entry.bandPlotBottom)}
                x2={r1(plotLeft)}
                y2={r1(entry.bandPlotTop)}
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={0.9}
              />

              {entry.isEmpty ? (
                <text
                  x={r1(plotLeft + plotW / 2)}
                  y={r1(entry.bandPlotTop + resolvedBandPlotH / 2)}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12}
                  fontStyle="italic"
                  fill={DCO_PALETTE.inkQuiet}
                  data-band-empty="true"
                  data-band-id={entry.band.id}
                >
                  No verified observations
                </text>
              ) : (
                <>
                  {entry.displayedYTicks.map((tick) => {
                    const ty = entry.mapBandY(tick.value);
                    const isZeroBottom = tick.value === 0 && entry.yTickMin === 0;
                    return (
                      <g key={`ytick-${entry.band.id}-${entry.bandIdx}-${tick.value}`}>
                        <line
                          x1={r1(plotLeft)}
                          y1={r1(ty)}
                          x2={r1(plotRight)}
                          y2={r1(ty)}
                          stroke={DCO_PALETTE.gridline}
                          strokeWidth={0.8}
                          strokeDasharray="2 3"
                          data-zero-baseline={isZeroBottom ? "true" : undefined}
                        />
                        <text
                          x={r1(plotLeft - 10)}
                          y={r1(ty)}
                          textAnchor="end"
                          dominantBaseline="middle"
                          fontFamily={DCO_SVG_FONT_FAMILY}
                          fontSize={11.5}
                          fill={DCO_PALETTE.inkQuiet}
                          style={DCO_SVG_NUMERIC_STYLE}
                          data-band-y-tick={entry.band.id}
                        >
                          {tick.label}
                        </text>
                      </g>
                    );
                  })}

                  {entry.zeroLineY !== null ? (
                    <line
                      x1={r1(plotLeft)}
                      y1={r1(entry.zeroLineY)}
                      x2={r1(plotRight)}
                      y2={r1(entry.zeroLineY)}
                      stroke={DCO_PALETTE.inkQuiet}
                      strokeWidth={0.9}
                      data-zero-baseline="true"
                    />
                  ) : null}
                </>
              )}
            </g>
          );
        })}
      </g>

      {/* Pass 1: Grouped clipped watercolour area washes (<= 5 filter groups total) */}
      {showAreaWash ? (
        <g data-wash-layer="areas">
          {BAND_WASH_DRAW_ORDER.map((tone) => {
            const items = areaWashesByTone[tone];
            if (items.length === 0) return null;
            return (
              <g
                key={`wash-${tone}`}
                filter={`url(#${ids.filterId(tone)})`}
                data-wash-tone={tone}
              >
                {items.map((item) => (
                  <path
                    key={item.key}
                    d={item.d}
                    clipPath={`url(#${item.clipId})`}
                    fill={TONE_TOKENS[tone].wash}
                    fillOpacity={0.34}
                    stroke="none"
                  />
                ))}
              </g>
            );
          })}
        </g>
      ) : null}

      {/* Pass 2: Crisp unfiltered 1.1px #2B2926 contours, isolated dots & surgical callouts */}
      <g data-contour-layer="true">
        {renderedBands.map((entry) => {
          if (entry.isEmpty) return null;
          return (
            <g
              key={`contour-${entry.band.id}-${entry.bandIdx}`}
              data-band-id={entry.band.id}
              data-band-tone={entry.tone}
            >
              <g clipPath={`url(#${entry.clipId})`}>
                {entry.linePaths.map((d, pIdx) => (
                  <path
                    key={`path-${entry.band.id}-${entry.bandIdx}-${pIdx}`}
                    d={d}
                    fill="none"
                    stroke={DCO_PALETTE.inkContour}
                    strokeWidth={1.1}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    data-band-path={entry.band.id}
                  />
                ))}

                {entry.isolatedPoints.map((pt) => (
                  <circle
                    key={`iso-${entry.band.id}-${entry.bandIdx}-${pt.index}`}
                    cx={pt.x}
                    cy={pt.y}
                    r={3}
                    fill={TONE_TOKENS[entry.tone].wash}
                    stroke={DCO_PALETTE.inkContour}
                    strokeWidth={1.1}
                    data-isolated-point="true"
                    data-band-id={entry.band.id}
                  />
                ))}
              </g>

              {entry.laidOutCallouts.length > 0 ? (
                <g data-callouts="true">
                  {entry.laidOutCallouts.map((c) => (
                    <g key={c.id} data-callout-id={c.id}>
                      <line
                        x1={r1(c.cx)}
                        y1={r1(c.cy)}
                        x2={r1(c.tx)}
                        y2={r1(c.solvedY)}
                        stroke={DCO_PALETTE.inkContour}
                        strokeWidth={0.9}
                      />
                      <circle
                        cx={r1(c.cx)}
                        cy={r1(c.cy)}
                        r={3.2}
                        fill={DCO_PALETTE.inkContour}
                        stroke={DCO_PALETTE.canvas}
                        strokeWidth={1}
                        data-callout-dot="true"
                      />
                      <text
                        x={r1(c.alignEnd ? c.tx - 4 : c.tx + 4)}
                        y={r1(c.solvedY)}
                        textAnchor={c.alignEnd ? "end" : "start"}
                        dominantBaseline="middle"
                        fontFamily={DCO_SVG_FONT_FAMILY}
                        fontSize={11.5}
                        fontWeight={600}
                        fill={DCO_PALETTE.inkPrimary}
                        paintOrder="stroke"
                        stroke={DCO_PALETTE.canvas}
                        strokeWidth={3.5}
                        strokeLinejoin="round"
                      >
                        {c.label}
                      </text>
                    </g>
                  ))}
                </g>
              ) : null}
            </g>
          );
        })}
      </g>

      {/* Single shared bottom X-axis with arrow tip */}
      <g data-shared-x-axis="true">
        <line
          x1={r1(plotLeft)}
          y1={r1(bandsBottom)}
          x2={r1(axisRight)}
          y2={r1(bandsBottom)}
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1}
          markerEnd={`url(#${ids.arrowRightId})`}
        />
        {xAxisTicks.map((tick, idx) => (
          <g key={`xtick-${idx}-${tick.label}`}>
            <line
              x1={r1(tick.px)}
              y1={r1(bandsBottom)}
              x2={r1(tick.px)}
              y2={r1(bandsBottom + 5)}
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={0.9}
            />
            <text
              x={r1(tick.px)}
              y={r1(bandsBottom + 20)}
              textAnchor="middle"
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12}
              fill={DCO_PALETTE.inkQuiet}
              style={DCO_SVG_NUMERIC_STYLE}
            >
              {tick.label}
            </text>
          </g>
        ))}
        {xLabel ? (
          <text
            x={r1(plotLeft + plotW / 2)}
            y={r1(bandsBottom + 42)}
            textAnchor="middle"
            fontFamily={DCO_SVG_FONT_FAMILY}
            fontSize={12}
            fontStyle="italic"
            fill={DCO_PALETTE.inkQuiet}
          >
            {xLabel}
          </text>
        ) : null}
      </g>
    </svg>
  );

  return wrapPlateIfNeeded(svgElement);
}
