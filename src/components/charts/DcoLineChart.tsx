"use client";

import { useState, type KeyboardEvent, type ReactNode } from "react";
import {
  EM_DASH,
  formatNumber,
  formatPercent,
  formatWithUnit,
} from "@/lib/format";
import { DcoPlate, type DcoSrTable } from "./DcoPlate";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  DCO_SVG_NUMERIC_STYLE,
  TONE_TOKENS,
  WATERCOLOUR_TONES,
  WatercolourDefs,
  computeNiceTicks,
  extractIsolatedPoints,
  formatAxisTickNumber,
  getTickDecimals,
  normaliseLinearRatio,
  parseTemporalX,
  r1,
  seriesRoleToTone,
  solveLabelCollisions,
  splitAreaPathsByNulls,
  splitPathByNulls,
  truncateLabel,
  useWatercolourIds,
  type DcoLineCallout,
  type DcoLineSeries,
  type DcoRegimeMarker,
  type WatercolourTone,
} from "./watercolour";

export type {
  DcoLineCallout,
  DcoLinePoint,
  DcoLineSeries,
  DcoRegimeMarker,
} from "./watercolour";

export interface DcoLineChartProps {
  readonly series: readonly DcoLineSeries[];
  readonly focalTone?: WatercolourTone;
  readonly xLabel?: string;
  readonly yLabel?: string;
  readonly yUnit?: string;
  readonly zeroBaseline?: boolean;
  readonly originalWindowBand?: readonly [string, string] | null;
  readonly originalWindowLabel?: string;
  readonly regimeMarkers?: readonly DcoRegimeMarker[];
  readonly callouts?: readonly DcoLineCallout[];
  readonly yDomain?: readonly [number, number];
  readonly yDecimals?: number;
  readonly yIsPercent?: boolean;
  readonly showAreaWash?: boolean;
  readonly interactive?: boolean;
  readonly showReadout?: boolean;
  readonly seed?: number;
  readonly aspect?: "wide" | "panorama" | "compact";
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
  // Optional RSC-serializable plate-wrapping metadata (zero function props)
  readonly kicker?: string;
  readonly headline?: string;
  readonly subtitle?: ReactNode;
  readonly provenance?: string;
  readonly note?: string;
  readonly srTable?: DcoSrTable;
  readonly emptyMessage?: string;
  readonly headingAs?: "h2" | "h3" | "h4" | "p";
}

interface ParsedContinuousX {
  readonly value: number;
  readonly isTemporal: boolean;
}

const PLAIN_NUMBER_RE = /^-?\d+(?:\.\d+)?$/;

function parseContinuousX(raw: string): ParsedContinuousX | null {
  const temporal = parseTemporalX(raw);
  if (temporal !== null) {
    return { value: temporal, isTemporal: true };
  }
  const trimmed = raw.trim();
  if (PLAIN_NUMBER_RE.test(trimmed)) {
    const num = Number(trimmed);
    if (Number.isFinite(num)) {
      return { value: num, isTemporal: false };
    }
  }
  return null;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

interface SvgBox {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

const MARKER_LANE_PITCH = 19;

/**
 * Conservative EB Garamond text-width estimator in SVG viewBox units.
 * Applies glyph-class weighting and safety headroom so both 1440px desktop
 * and 375px scaled mobile viewports remain strictly collision-free.
 */
function estimateGaramondWidth(
  text: string,
  fontSize: number,
  options?: { readonly bold?: boolean; readonly italic?: boolean },
): number {
  if (!text) return 0;
  let units = 0;
  for (const ch of text) {
    if ("ilI1|!.,:;'` ".includes(ch)) {
      units += 0.34;
    } else if ("fjrt()[]{}-–—/\\".includes(ch)) {
      units += 0.42;
    } else if ("mwMW@%&_".includes(ch)) {
      units += 0.86;
    } else if (ch >= "A" && ch <= "Z") {
      units += 0.68;
    } else if (ch >= "0" && ch <= "9") {
      units += 0.56;
    } else {
      units += 0.52;
    }
  }
  const weightMul = options?.bold ? 1.07 : 1.0;
  const styleMul = options?.italic ? 1.02 : 1.0;
  return Math.ceil(units * fontSize * weightMul * styleMul * 1.15) + 6;
}

function boxesOverlapArea(a: SvgBox, b: SvgBox, padX = 0, padY = 0): number {
  const ix = Math.min(a.x1 + padX, b.x1) - Math.max(a.x0 - padX, b.x0);
  if (ix <= 0) return 0;
  const iy = Math.min(a.y1 + padY, b.y1) - Math.max(a.y0 - padY, b.y0);
  if (iy <= 0) return 0;
  return ix * iy;
}

function roleOrder(role: DcoLineSeries["role"]): number {
  switch (role) {
    case "context":
      return 0;
    case "baseline":
      return 1;
    case "threshold":
      return 2;
    case "focal":
    default:
      return 3;
  }
}

interface XSlot {
  readonly key: string;
  readonly label: string;
  readonly px: number;
  readonly numericX: number | null;
  readonly isTemporal: boolean;
}

export function DcoLineChart({
  series,
  focalTone = "sage",
  xLabel,
  yLabel,
  yUnit,
  zeroBaseline = false,
  originalWindowBand = null,
  originalWindowLabel = "Original study window",
  regimeMarkers = [],
  callouts = [],
  yDomain,
  yDecimals,
  yIsPercent = false,
  showAreaWash = false,
  interactive = true,
  showReadout = true,
  seed = 17,
  aspect = "wide",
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
}: DcoLineChartProps) {
  // Gather finite Y observations strictly from series points (never callouts).
  const seriesFiniteY: number[] = [];
  const rawXOrder: string[] = [];
  const rawXSeen = new Set<string>();

  for (const s of series) {
    for (const pt of s.points) {
      if (!rawXSeen.has(pt.x)) {
        rawXSeen.add(pt.x);
        rawXOrder.push(pt.x);
      }
      if (pt.y !== null && typeof pt.y === "number" && Number.isFinite(pt.y)) {
        seriesFiniteY.push(pt.y);
      }
    }
  }

  const slotSignature = rawXOrder.join("\u001F");
  const ids = useWatercolourIds();
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [prevSlotSignature, setPrevSlotSignature] =
    useState<string>(slotSignature);

  if (prevSlotSignature !== slotSignature) {
    setPrevSlotSignature(slotSignature);
    if (activeIndex !== null) {
      setActiveIndex(null);
    }
  }

  const isPlateWrapped = Boolean(headline && provenance);
  const resolvedAriaTitle =
    ariaTitle ?? headline ?? yLabel ?? "Time-series line chart";
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    `Single-axis DCO line chart comparing ${series.length} ${series.length === 1 ? "series" : "series"}.`;

  const viewWidth = 960;
  const viewHeight =
    aspect === "panorama" ? 400 : aspect === "compact" ? 360 : 480;

  const margin = { top: 40, right: 178, bottom: xLabel ? 58 : 44, left: 64 };
  const plotLeft = margin.left;
  const plotRight = viewWidth - margin.right;
  const plotTop = margin.top;
  const plotBottom = viewHeight - margin.bottom;
  const plotW = plotRight - plotLeft;
  const plotH = plotBottom - plotTop;
  const axisTop = plotTop - 16;
  const axisRight = plotRight + 10;

  const wrapPlateIfNeeded = (
    body: ReactNode,
    readoutNode?: ReactNode,
    explicitEmpty?: string,
  ) => {
    if (isPlateWrapped && headline && provenance) {
      return (
        <DcoPlate
          kicker={kicker}
          headline={headline}
          subtitle={subtitle}
          provenance={provenance}
          note={note}
          readout={readoutNode}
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
    return <div className={className ? `w-full ${className}` : "w-full"}>{body}</div>;
  };

  if (series.length === 0 || seriesFiniteY.length === 0 || rawXOrder.length === 0) {
    const resolvedEmpty =
      emptyMessage ?? "No verified time-series observations available.";
    if (isPlateWrapped) {
      return wrapPlateIfNeeded(null, undefined, resolvedEmpty);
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
  }

  // Dual-mode X scale: continuous (temporal / numeric) vs ordered categorical.
  const parsedContinuous = rawXOrder.map((key) => ({
    key,
    parsed: parseContinuousX(key),
  }));
  const isContinuousX =
    parsedContinuous.length > 0 &&
    parsedContinuous.every((entry) => entry.parsed !== null);
  const isTemporalX =
    isContinuousX &&
    parsedContinuous.every((entry) => entry.parsed?.isTemporal === true);

  let slots: XSlot[];
  const slotPxMap = new Map<string, number>();
  let xMinNum = 0;
  let xMaxNum = 1;

  if (isContinuousX) {
    const sortedEntries = parsedContinuous.toSorted((a, b) => {
      const av = (a.parsed as ParsedContinuousX).value;
      const bv = (b.parsed as ParsedContinuousX).value;
      return av < bv ? -1 : av > bv ? 1 : 0;
    });
    xMinNum = (sortedEntries[0].parsed as ParsedContinuousX).value;
    xMaxNum = (
      sortedEntries[sortedEntries.length - 1].parsed as ParsedContinuousX
    ).value;

    slots = sortedEntries.map((entry) => {
      const parsed = entry.parsed as ParsedContinuousX;
      const numericVal = parsed.value;
      const px =
        plotLeft + normaliseLinearRatio(numericVal, xMinNum, xMaxNum) * plotW;
      slotPxMap.set(entry.key, px);
      return {
        key: entry.key,
        label: entry.key,
        px,
        numericX: numericVal,
        isTemporal: parsed.isTemporal,
      };
    });
  } else {
    const count = rawXOrder.length;
    slots = rawXOrder.map((key, idx) => {
      const px =
        count === 1
          ? plotLeft + plotW / 2
          : plotLeft + (idx / (count - 1)) * plotW;
      slotPxMap.set(key, px);
      return {
        key,
        label: key,
        px,
        numericX: null,
        isTemporal: false,
      };
    });
  }

  const mapStringX = (raw: string): number | null => {
    const exact = slotPxMap.get(raw);
    if (exact !== undefined) {
      return exact;
    }
    if (isContinuousX) {
      const parsed = parseContinuousX(raw);
      if (parsed !== null) {
        if (xMinNum === xMaxNum) {
          return Math.abs(parsed.value - xMinNum) < 1e-9
            ? plotLeft + plotW / 2
            : null;
        }
        return (
          plotLeft +
          normaliseLinearRatio(parsed.value, xMinNum, xMaxNum) * plotW
        );
      }
    }
    return null;
  };

  // Include ONLY callouts whose X maps strictly inside the plotted domain.
  const inRangeCallouts = callouts
    .map((c, idx) => {
      const cx = mapStringX(c.x);
      if (
        cx === null ||
        cx < plotLeft - 0.5 ||
        cx > plotRight + 0.5 ||
        typeof c.y !== "number" ||
        !Number.isFinite(c.y)
      ) {
        return null;
      }
      return { callout: c, idx, cx };
    })
    .filter((item): item is NonNullable<typeof item> => item !== null);

  const allFiniteY: number[] = [...seriesFiniteY];
  for (const item of inRangeCallouts) {
    allFiniteY.push(item.callout.y);
  }

  // Single shared Y-axis scale (never dual-y).
  const minRawY = Math.min(...allFiniteY);
  const maxRawY = Math.max(...allFiniteY);
  const yTicks =
    yDomain &&
    Number.isFinite(yDomain[0]) &&
    Number.isFinite(yDomain[1])
      ? computeNiceTicks(yDomain[0], yDomain[1], 5, zeroBaseline)
      : computeNiceTicks(minRawY, maxRawY, 5, zeroBaseline);

  const yTickMin = yTicks[0];
  const yTickMax = yTicks[yTicks.length - 1];
  const yScale = (val: number): number =>
    plotBottom - normaliseLinearRatio(val, yTickMin, yTickMax) * plotH;

  const isPercentMode = yIsPercent || yUnit?.trim() === "%";
  const tickDecimals =
    typeof yDecimals === "number" && Number.isFinite(yDecimals)
      ? Math.max(0, Math.trunc(yDecimals))
      : getTickDecimals(yTicks);
  const readoutDecimals =
    typeof yDecimals === "number" && Number.isFinite(yDecimals)
      ? Math.max(0, Math.trunc(yDecimals))
      : Math.max(1, tickDecimals);

  const formatTickY = (val: number): string => {
    if (isPercentMode) {
      if (val !== 0 && (Math.abs(val) < 1e-4 || Math.abs(val) >= 1e9)) {
        return `${formatAxisTickNumber(val, tickDecimals)}%`;
      }
      return formatPercent(val, { decimals: Math.min(12, tickDecimals) });
    }
    return formatAxisTickNumber(val, tickDecimals);
  };

  const formatReadoutY = (val: number | null | undefined): string => {
    if (val === null || val === undefined || !Number.isFinite(val)) {
      return EM_DASH;
    }
    const isExtreme =
      val !== 0 && (Math.abs(val) < 1e-4 || Math.abs(val) >= 1e9);
    if (isPercentMode) {
      if (isExtreme) {
        return `${formatAxisTickNumber(val, readoutDecimals)}%`;
      }
      return formatPercent(val, { decimals: Math.min(12, readoutDecimals) });
    }
    if (isExtreme) {
      const formatted = formatAxisTickNumber(val, readoutDecimals);
      return yUnit && yUnit.trim().length > 0
        ? `${formatted}\u00A0${yUnit.trim()}`
        : formatted;
    }
    if (yUnit && yUnit.trim().length > 0) {
      return formatWithUnit(val, yUnit, {
        decimals: Math.min(12, readoutDecimals),
      });
    }
    return formatNumber(val, { decimals: Math.min(12, readoutDecimals) });
  };

  const formatSlotFallbackX = (slot: XSlot): string => {
    if (
      isContinuousX &&
      !slot.isTemporal &&
      slot.numericX !== null &&
      Number.isFinite(slot.numericX)
    ) {
      const dec = getTickDecimals([slot.numericX]);
      return formatAxisTickNumber(slot.numericX, dec, true);
    }
    return slot.label;
  };

  // X-axis ticks (clean, non-overlapping, never comma-grouping calendar years).
  const xAxisTicks: { px: number; label: string }[] = [];
  if (isContinuousX) {
    if (xMinNum === xMaxNum) {
      xAxisTicks.push({
        px: plotLeft + plotW / 2,
        label: formatSlotFallbackX(slots[0]),
      });
    } else {
      const candidateTicks = computeNiceTicks(xMinNum, xMaxNum, 6, false);
      const xDec = getTickDecimals(candidateTicks);
      for (const tv of candidateTicks) {
        if (tv < xMinNum - 1e-9 || tv > xMaxNum + 1e-9) {
          continue;
        }
        const px =
          plotLeft + normaliseLinearRatio(tv, xMinNum, xMaxNum) * plotW;
        const label =
          isTemporalX && Math.abs(tv - Math.round(tv)) < 1e-6
            ? String(Math.round(tv))
            : formatAxisTickNumber(tv, xDec, !isTemporalX);
        xAxisTicks.push({ px, label });
      }
      if (xAxisTicks.length < 2) {
        xAxisTicks.length = 0;
        xAxisTicks.push(
          { px: slots[0].px, label: formatSlotFallbackX(slots[0]) },
          {
            px: slots[slots.length - 1].px,
            label: formatSlotFallbackX(slots[slots.length - 1]),
          },
        );
      }
    }
  } else {
    const stride = slots.length > 7 ? Math.ceil(slots.length / 6) : 1;
    for (let i = 0; i < slots.length; i += stride) {
      xAxisTicks.push({ px: slots[i].px, label: slots[i].label });
    }
    const lastSlot = slots[slots.length - 1];
    if (
      xAxisTicks.length > 0 &&
      xAxisTicks[xAxisTicks.length - 1].label !== lastSlot.label
    ) {
      const prev = xAxisTicks[xAxisTicks.length - 1];
      const minGap = Math.max(
        48,
        (estimateGaramondWidth(prev.label, 12.5) +
          estimateGaramondWidth(lastSlot.label, 12.5)) /
          2 +
          8,
      );
      if (lastSlot.px - prev.px >= minGap) {
        xAxisTicks.push({ px: lastSlot.px, label: lastSlot.label });
      }
    }
  }

  // Original study window band geometry.
  let windowBandRect: { x: number; width: number } | null = null;
  if (originalWindowBand && originalWindowBand.length === 2) {
    const startPx = mapStringX(originalWindowBand[0]);
    const endPx = mapStringX(originalWindowBand[1]);
    if (startPx !== null && endPx !== null) {
      const clampedStart = clamp(startPx, plotLeft, plotRight);
      const clampedEnd = clamp(endPx, plotLeft, plotRight);
      const bx = Math.min(clampedStart, clampedEnd);
      const bw = Math.abs(clampedEnd - clampedStart);
      if (bw > 0.5) {
        windowBandRect = { x: bx, width: bw };
      }
    }
  }

  const renderedBandLabel =
    windowBandRect && windowBandRect.width >= 56
      ? truncateLabel(
          originalWindowLabel,
          Math.max(8, Math.floor((windowBandRect.width - 14) / 6.2)),
        )
      : null;

  const bandLabelWidth = renderedBandLabel
    ? estimateGaramondWidth(renderedBandLabel, 11.5, { italic: true })
    : 0;

  const bandLabelInterval: readonly [number, number] | null =
    windowBandRect && renderedBandLabel
      ? [
          windowBandRect.x + 6,
          Math.min(plotRight, windowBandRect.x + 8 + bandLabelWidth + 4),
        ]
      : null;

  // Regime markers sorted by x with dynamic right-edge flip & dynamic lane allocation.
  const resolvedMarkers = regimeMarkers
    .map((m) => ({ ...m, px: mapStringX(m.x) }))
    .filter(
      (m): m is DcoRegimeMarker & { px: number } =>
        m.px !== null && m.px >= plotLeft - 0.5 && m.px <= plotRight + 0.5,
    )
    .toSorted((a, b) => a.px - b.px);

  const maxDynamicLanes = Math.max(
    3,
    Math.floor((plotBottom - (plotTop + 26)) / MARKER_LANE_PITCH),
  );
  const laneIntervals: [number, number][][] = [
    bandLabelInterval ? [[bandLabelInterval[0], bandLabelInterval[1]]] : [],
  ];

  const intervalsOverlap = (
    a: readonly [number, number],
    b: readonly [number, number],
  ): boolean => a[0] < b[1] + 8 && b[0] < a[1] + 8;

  const layoutMarkers = resolvedMarkers.map((m) => {
    const displayLabel = truncateLabel(m.label, 24);
    const estMarkerW = estimateGaramondWidth(displayLabel, 11.5, {
      italic: true,
    });
    let nearRight = m.px + 5 + estMarkerW > plotRight - 4;
    if (nearRight && m.px - 5 - estMarkerW < plotLeft + 4) {
      nearRight = m.px - plotLeft >= plotRight - m.px;
    }
    const textX = nearRight
      ? clamp(
          m.px - 5,
          Math.min(plotRight - 4, plotLeft + 4 + estMarkerW),
          plotRight - 4,
        )
      : clamp(
          m.px + 5,
          plotLeft + 4,
          Math.max(plotLeft + 4, plotRight - 4 - estMarkerW),
        );
    const interval: [number, number] = nearRight
      ? [Math.max(plotLeft, textX - estMarkerW), textX + 2]
      : [textX - 2, Math.min(plotRight, textX + estMarkerW)];

    let chosenRow = -1;
    for (let lane = 0; lane < laneIntervals.length; lane += 1) {
      const collides = laneIntervals[lane].some((occ) =>
        intervalsOverlap(interval, occ),
      );
      if (!collides) {
        chosenRow = lane;
        break;
      }
    }
    if (chosenRow === -1) {
      if (laneIntervals.length < maxDynamicLanes) {
        chosenRow = laneIntervals.length;
        laneIntervals.push([]);
      } else {
        chosenRow = laneIntervals.length - 1;
      }
    }
    laneIntervals[chosenRow].push(interval);

    return {
      x: m.x,
      label: displayLabel,
      px: m.px,
      nearRight,
      textX,
      estW: estMarkerW,
      row: chosenRow,
    };
  });

  // Prepare ordered series render models (focal topmost) + per-slot lookup.
  const orderedSeries = series
    .map((s, idx) => ({
      series: s,
      originalIndex: idx,
      tone: s.tone ?? seriesRoleToTone(s.role, focalTone),
    }))
    .toSorted((a, b) => {
      const ro = roleOrder(a.series.role) - roleOrder(b.series.role);
      return ro !== 0 ? ro : a.originalIndex - b.originalIndex;
    });

  const areaBaselineY =
    yTickMin <= 0 && yTickMax >= 0 ? yScale(0) : plotBottom;

  const areaPathsByTone = new Map<WatercolourTone, string[]>();
  const seriesModels = orderedSeries.map(({ series: s, tone }) => {
    const valueByKey = new Map<string, number | null>();
    const mappedPoints: { x: number; y: number | null; rawY: number | null }[] =
      [];

    // Ensure continuous X series draw strictly left-to-right without mutating props.
    const orderedPoints = isContinuousX
      ? s.points
          .map((pt, idx) => ({
            pt,
            idx,
            parsed: parseContinuousX(pt.x),
          }))
          .toSorted((a, b) => {
            const av = a.parsed?.value ?? Number.POSITIVE_INFINITY;
            const bv = b.parsed?.value ?? Number.POSITIVE_INFINITY;
            if (av !== bv) return av < bv ? -1 : 1;
            return a.idx - b.idx;
          })
          .map((entry) => entry.pt)
      : s.points;

    for (const pt of orderedPoints) {
      const px = mapStringX(pt.x);
      if (px === null) continue;
      const validY =
        pt.y !== null && typeof pt.y === "number" && Number.isFinite(pt.y)
          ? pt.y
          : null;
      valueByKey.set(pt.x, validY);
      mappedPoints.push({
        x: px,
        y: validY !== null ? yScale(validY) : null,
        rawY: validY,
      });
    }

    const segments = splitPathByNulls(mappedPoints);
    const isolated = extractIsolatedPoints(mappedPoints);

    if (s.areaWash || (showAreaWash && s.role === "focal")) {
      const areaPaths = splitAreaPathsByNulls(mappedPoints, areaBaselineY);
      if (areaPaths.length > 0) {
        const list = areaPathsByTone.get(tone) ?? [];
        list.push(...areaPaths);
        areaPathsByTone.set(tone, list);
      }
    }

    let lastValid: { px: number; py: number; rawY: number } | null = null;
    for (let i = mappedPoints.length - 1; i >= 0; i -= 1) {
      const mp = mappedPoints[i];
      if (mp.y !== null && mp.rawY !== null) {
        lastValid = { px: mp.x, py: mp.y, rawY: mp.rawY };
        break;
      }
    }

    return {
      series: s,
      tone,
      segments,
      isolated,
      lastValid,
      valueByKey,
    };
  });

  // Right-edge direct labels via box-constrained PAVA collision solver.
  const rightLabelInputs = seriesModels
    .filter((m) => m.lastValid !== null)
    .map((m) => ({
      id: m.series.id,
      y: (m.lastValid as { px: number; py: number }).py,
    }));
  const solvedRightLabels = solveLabelCollisions(
    rightLabelInputs,
    18,
    plotTop + 8,
    plotBottom - 8,
  );

  // Unified 2D obstacle-aware callout solver: zero overlap with window band
  // label, regime markers, and sibling callouts, fully clamped inside plot bounds.
  const calloutObstacles: SvgBox[] = [];
  if (windowBandRect && renderedBandLabel) {
    calloutObstacles.push({
      x0: windowBandRect.x + 6,
      y0: plotTop + 13 - 14,
      x1: Math.min(plotRight, windowBandRect.x + 8 + bandLabelWidth + 4),
      y1: plotTop + 13 + 7,
    });
  }
  for (const marker of layoutMarkers) {
    const labelY = plotTop + 13 + marker.row * MARKER_LANE_PITCH;
    calloutObstacles.push({
      x0: marker.nearRight ? marker.textX - marker.estW - 4 : marker.textX - 4,
      y0: labelY - 14,
      x1: marker.nearRight ? marker.textX + 4 : marker.textX + marker.estW + 4,
      y1: labelY + 7,
    });
  }

  let topHeaderBottom = plotTop + 16;
  for (const obs of calloutObstacles) {
    if (obs.y1 < plotTop + 160 && obs.y1 > topHeaderBottom) {
      topHeaderBottom = obs.y1;
    }
  }

  const calloutDots = inRangeCallouts.map(({ callout: c, cx }) => ({
    cx,
    cy: clamp(yScale(c.y), plotTop, plotBottom),
  }));

  const resolvedCallouts = inRangeCallouts.map(({ callout: c, idx, cx }) => {
    const cy = clamp(yScale(c.y), plotTop, plotBottom);
    const titleDisplay = truncateLabel(c.title, 34);
    const subtitleDisplay = c.subtitle ? truncateLabel(c.subtitle, 36) : "";
    const hasSub = subtitleDisplay.length > 0;
    const titleW = estimateGaramondWidth(titleDisplay, 12, { bold: true });
    const subW = hasSub
      ? estimateGaramondWidth(subtitleDisplay, 11.5, { italic: true })
      : 0;
    const textW = Math.max(titleW, subW);

    const minTy = Math.min(plotTop + 20, (plotTop + plotBottom) / 2);
    const maxTy = Math.max(minTy, plotBottom - (hasSub ? 23 : 8));
    const preferredAlignEnd =
      cx > plotLeft + plotW * 0.62 || cx + 24 + textW > plotRight - 4;
    const preferredDy = cy < topHeaderBottom + 36 ? 26 : -24;

    const dxSteps = [20, 36, 56, 84, 120, 168, 224];
    const dyOffsets = [
      preferredDy,
      -preferredDy,
      26,
      -26,
      46,
      -46,
      70,
      -70,
      98,
      -98,
      130,
      -130,
      166,
      -166,
    ];
    const anchorYs = [
      topHeaderBottom + 22,
      topHeaderBottom + 62,
      topHeaderBottom + 104,
      topHeaderBottom + 148,
      plotBottom - (hasSub ? 26 : 12),
      plotBottom - (hasSub ? 70 : 52),
      (plotTop + plotBottom) / 2,
    ];

    let bestScore = Number.POSITIVE_INFINITY;
    let bestTx = clamp(cx + (preferredAlignEnd ? -20 : 20), plotLeft + 10, plotRight - 10);
    let bestTy = clamp(cy + preferredDy, minTy, maxTy);
    let bestAlignEnd = preferredAlignEnd;
    let bestBox: SvgBox = {
      x0: plotLeft + 4,
      y0: bestTy - 16,
      x1: Math.min(plotRight - 4, plotLeft + 4 + textW),
      y1: hasSub ? bestTy + 19 : bestTy + 3,
    };

    const sides: readonly boolean[] = [preferredAlignEnd, !preferredAlignEnd];
    for (const alignEnd of sides) {
      const minTx = alignEnd
        ? Math.min(plotRight - 4, plotLeft + 8 + textW)
        : plotLeft + 4;
      const maxTx = alignEnd
        ? plotRight - 4
        : Math.max(plotLeft + 4, plotRight - 8 - textW);

      const candidateXs = new Set<number>();
      for (const mag of dxSteps) {
        const rawTx = alignEnd ? cx - mag : cx + mag;
        candidateXs.add(r1(clamp(rawTx, minTx, maxTx)));
      }
      candidateXs.add(r1(minTx));
      candidateXs.add(r1(maxTx));
      candidateXs.add(r1(clamp((minTx + maxTx) / 2, minTx, maxTx)));

      const candidateYs = new Set<number>();
      for (const dy of dyOffsets) {
        candidateYs.add(r1(clamp(cy + dy, minTy, maxTy)));
      }
      for (const ay of anchorYs) {
        candidateYs.add(r1(clamp(ay, minTy, maxTy)));
      }

      const sidePenalty = alignEnd === preferredAlignEnd ? 0 : 14;

      for (const tx of candidateXs) {
        const anchorX = alignEnd ? tx - 4 : tx + 4;
        const bx0 = alignEnd ? anchorX - textW : anchorX;
        const bx1 = alignEnd ? anchorX : anchorX + textW;
        for (const ty of candidateYs) {
          const box: SvgBox = {
            x0: bx0,
            y0: ty - 16,
            x1: bx1,
            y1: hasSub ? ty + 19 : ty + 3,
          };

          let overlapArea = 0;
          for (const obs of calloutObstacles) {
            overlapArea += boxesOverlapArea(box, obs, 6, 4);
          }

          let dotPenalty = 0;
          for (const dot of calloutDots) {
            if (
              dot.cx >= box.x0 - 6 &&
              dot.cx <= box.x1 + 6 &&
              dot.cy >= box.y0 - 6 &&
              dot.cy <= box.y1 + 6
            ) {
              dotPenalty += 35;
            }
          }

          const dist = Math.hypot(tx - cx, ty - cy);
          const score =
            overlapArea === 0
              ? dist + sidePenalty + dotPenalty
              : 1_000_000 + overlapArea * 100 + dist;

          if (score < bestScore) {
            bestScore = score;
            bestTx = tx;
            bestTy = ty;
            bestAlignEnd = alignEnd;
            bestBox = box;
          }
        }
      }
    }

    calloutObstacles.push({
      x0: bestBox.x0 - 4,
      y0: bestBox.y0 - 3,
      x1: bestBox.x1 + 4,
      y1: bestBox.y1 + 3,
    });

    return {
      key: `${c.x}-${idx}`,
      cx,
      cy,
      tx: bestTx,
      ty: bestTy,
      alignEnd: bestAlignEnd,
      title: titleDisplay,
      subtitle: subtitleDisplay,
    };
  });

  // Derive clamped interactive slot index during render (zero setState in useEffect).
  const safeActiveIndex =
    interactive &&
    activeIndex !== null &&
    activeIndex >= 0 &&
    activeIndex < slots.length
      ? activeIndex
      : null;

  const activeSlot = safeActiveIndex !== null ? slots[safeActiveIndex] : null;
  const fallbackSlot = slots[slots.length - 1];
  const readoutSlot = activeSlot ?? fallbackSlot;

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!interactive || slots.length === 0) return;
    switch (event.key) {
      case "ArrowRight": {
        event.preventDefault();
        const next =
          safeActiveIndex === null
            ? 0
            : Math.min(slots.length - 1, safeActiveIndex + 1);
        setActiveIndex(next);
        break;
      }
      case "ArrowLeft": {
        event.preventDefault();
        const next =
          safeActiveIndex === null
            ? slots.length - 1
            : Math.max(0, safeActiveIndex - 1);
        setActiveIndex(next);
        break;
      }
      case "Home": {
        event.preventDefault();
        setActiveIndex(0);
        break;
      }
      case "End": {
        event.preventDefault();
        setActiveIndex(slots.length - 1);
        break;
      }
      case "Escape": {
        event.preventDefault();
        setActiveIndex(null);
        break;
      }
      default:
        break;
    }
  };

  // Preserve caller series order in the quiet readout bar.
  const seriesById = new Map(seriesModels.map((m) => [m.series.id, m]));
  const readoutSlotLabel = formatSlotFallbackX(readoutSlot);
  const readoutNode: ReactNode =
    interactive && showReadout ? (
      <div
        className="flex flex-wrap items-center gap-x-4 gap-y-1"
        data-readout-state={activeSlot ? "active" : "idle"}
        data-readout-slot={readoutSlot.label}
      >
        <span className="font-semibold text-dco-ink-primary">
          {activeSlot ? readoutSlotLabel : `Latest · ${readoutSlotLabel}`}
        </span>
        {series.map((s) => {
          const model = seriesById.get(s.id);
          const rawVal = model?.valueByKey.get(readoutSlot.key);
          const tone = model?.tone ?? seriesRoleToTone(s.role, focalTone);
          return (
            <span
              key={s.id}
              className="inline-flex items-baseline gap-1.5 text-dco-ink-contour"
            >
              <span
                aria-hidden="true"
                className="inline-block h-2 w-2 rounded-full border border-dco-ink-contour"
                style={{ backgroundColor: TONE_TOKENS[tone].wash }}
              />
              <span className="text-dco-ink-quiet">{s.label}:</span>
              <span className="font-semibold text-dco-ink-primary dco-num">
                {formatReadoutY(rawVal)}
              </span>
              {s.seriesId ? (
                <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
                  [{s.seriesId}]
                </span>
              ) : null}
            </span>
          );
        })}
      </div>
    ) : undefined;

  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;
  const yAxisHeader = yUnit && yUnit.trim().length > 0 ? yUnit : yLabel;
  const zeroInsidePlot = yTickMin < 0 && yTickMax > 0;

  const chartBody = (
    <div className="w-full">
      {!isPlateWrapped && interactive && showReadout ? (
        <div
          role="status"
          aria-live="polite"
          aria-atomic="true"
          data-standalone-readout="true"
          className="mb-2 flex min-h-[2.25rem] flex-wrap items-center gap-x-4 gap-y-1 border-y border-dco-gridline bg-dco-paper px-3 py-1.5 text-sm text-dco-ink-primary dco-num"
        >
          {readoutNode}
        </div>
      ) : null}

      <div
        role={interactive ? "group" : undefined}
        aria-label={
          interactive ? `${resolvedAriaTitle} interactive timeline` : undefined
        }
        tabIndex={interactive ? 0 : undefined}
        onKeyDown={interactive ? handleKeyDown : undefined}
        onMouseLeave={interactive ? () => setActiveIndex(null) : undefined}
        onBlur={interactive ? () => setActiveIndex(null) : undefined}
        className={
          interactive
            ? "w-full focus:outline-none focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            : "w-full"
        }
      >
        <svg
          xmlns="http://www.w3.org/2000/svg"
          role="img"
          aria-labelledby={`${titleId} ${descId}`}
          viewBox={`0 0 ${viewWidth} ${viewHeight}`}
          preserveAspectRatio="xMidYMid meet"
          className="block h-auto w-full bg-dco-canvas"
        >
          <title id={titleId}>{resolvedAriaTitle}</title>
          <desc id={descId}>{resolvedAriaDesc}</desc>

          <WatercolourDefs ids={ids} seed={seed} />

          {/* Original study window shaded warm-stone band (#ECEAE4 + #55524D AA italic label) */}
          {windowBandRect ? (
            <g data-original-window-band="true">
              <rect
                x={r1(windowBandRect.x)}
                y={r1(plotTop)}
                width={r1(windowBandRect.width)}
                height={r1(plotH)}
                fill={DCO_PALETTE.stoneSoft}
              />
              <line
                x1={r1(windowBandRect.x)}
                y1={r1(plotTop)}
                x2={r1(windowBandRect.x)}
                y2={r1(plotBottom)}
                stroke={DCO_PALETTE.stone}
                strokeWidth={0.9}
                strokeDasharray="2 3"
              />
              <line
                x1={r1(windowBandRect.x + windowBandRect.width)}
                y1={r1(plotTop)}
                x2={r1(windowBandRect.x + windowBandRect.width)}
                y2={r1(plotBottom)}
                stroke={DCO_PALETTE.stone}
                strokeWidth={0.9}
                strokeDasharray="2 3"
              />
              {renderedBandLabel ? (
                <text
                  x={r1(windowBandRect.x + 8)}
                  y={r1(plotTop + 13)}
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={11.5}
                  fontStyle="italic"
                  fill={DCO_PALETTE.inkQuiet}
                  data-original-window-label="true"
                >
                  {renderedBandLabel}
                </text>
              ) : null}
            </g>
          ) : null}

          {/* Dotted horizontal gridlines */}
          <g data-gridlines="true">
            {yTicks.map((tick) => {
              const py = yScale(tick);
              const isZero = tick === 0;
              return (
                <line
                  key={`grid-${tick}`}
                  x1={r1(plotLeft)}
                  y1={r1(py)}
                  x2={r1(plotRight)}
                  y2={r1(py)}
                  stroke={
                    isZero && zeroInsidePlot
                      ? DCO_PALETTE.inkQuiet
                      : DCO_PALETTE.gridline
                  }
                  strokeWidth={isZero && zeroInsidePlot ? 0.9 : 0.85}
                  strokeDasharray={isZero && zeroInsidePlot ? undefined : "2 3"}
                  data-zero-baseline={isZero ? "true" : undefined}
                />
              );
            })}
          </g>

          {/* Vertical dotted regime markers */}
          {layoutMarkers.length > 0 ? (
            <g data-regime-markers="true">
              {layoutMarkers.map((marker, idx) => {
                const labelY = plotTop + 13 + marker.row * MARKER_LANE_PITCH;
                return (
                  <g key={`${marker.x}-${idx}`}>
                    <line
                      x1={r1(marker.px)}
                      y1={r1(plotTop)}
                      x2={r1(marker.px)}
                      y2={r1(plotBottom)}
                      stroke={DCO_PALETTE.controlBorder}
                      strokeWidth={1}
                      strokeDasharray="2 3"
                    />
                    <text
                      x={r1(marker.textX)}
                      y={r1(labelY)}
                      textAnchor={marker.nearRight ? "end" : "start"}
                      fontFamily={DCO_SVG_FONT_FAMILY}
                      fontSize={11.5}
                      fontStyle="italic"
                      fill={DCO_PALETTE.inkQuiet}
                      data-regime-marker={marker.x}
                      data-marker-row={marker.row}
                    >
                      {marker.label}
                    </text>
                  </g>
                );
              })}
            </g>
          ) : null}

          {/* Pass 1: Optional grouped watercolour area washes (max 5 filtered groups) */}
          {WATERCOLOUR_TONES.map((tone) => {
            const paths = areaPathsByTone.get(tone);
            if (!paths || paths.length === 0) return null;
            return (
              <g
                key={`area-${tone}`}
                filter={`url(#${ids.filterId(tone)})`}
                data-wash-tone={tone}
              >
                {paths.map((d, idx) => (
                  <path
                    key={`area-${tone}-${idx}`}
                    d={d}
                    fill={TONE_TOKENS[tone].wash}
                    fillOpacity={0.32}
                    stroke="none"
                  />
                ))}
              </g>
            );
          })}

          {/* Pass 2: Crisp unfiltered series strokes & isolated point markers */}
          <g data-series-layer="true">
            {seriesModels.map((model) => {
              const { series: s, tone, segments, isolated, lastValid } = model;
              const isFocal = s.role === "focal";
              const isBaseline = s.role === "baseline";
              const isThreshold = s.role === "threshold";
              const strokeColor = isFocal
                ? TONE_TOKENS[tone].ink
                : isThreshold
                  ? tone === "rose"
                    ? DCO_PALETTE.roseInk
                    : DCO_PALETTE.inkQuiet
                  : isBaseline
                    ? DCO_PALETTE.inkQuiet
                    : DCO_PALETTE.inkSubtitle;
              const strokeWidth = isFocal
                ? 2.4
                : isBaseline
                  ? 1.6
                  : isThreshold
                    ? 1.25
                    : 1.3;
              const dashArray = isBaseline
                ? "5 3"
                : isThreshold
                  ? "3 3"
                  : undefined;

              return (
                <g
                  key={s.id}
                  data-series-group={s.id}
                  data-series-role={s.role}
                >
                  {segments.map((d, segIdx) => (
                    <path
                      key={`${s.id}-seg-${segIdx}`}
                      d={d}
                      fill="none"
                      stroke={strokeColor}
                      strokeWidth={strokeWidth}
                      strokeDasharray={dashArray}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      data-series-id={s.id}
                      data-segment-index={segIdx}
                    />
                  ))}

                  {isolated.map((pt) => (
                    <circle
                      key={`${s.id}-iso-${pt.index}`}
                      cx={pt.x}
                      cy={pt.y}
                      r={isFocal ? 3.5 : 3}
                      fill={TONE_TOKENS[tone].wash}
                      stroke={DCO_PALETTE.inkContour}
                      strokeWidth={1.1}
                      data-isolated-point="true"
                      data-series-id={s.id}
                    />
                  ))}

                  {isFocal && lastValid && segments.length > 0 ? (
                    <circle
                      cx={r1(lastValid.px)}
                      cy={r1(lastValid.py)}
                      r={3.5}
                      fill={TONE_TOKENS[tone].wash}
                      stroke={DCO_PALETTE.inkContour}
                      strokeWidth={1.1}
                    />
                  ) : null}
                </g>
              );
            })}
          </g>

          {/* Arrow-tipped axes (↑ y-axis with horizontal italic yUnit beside arrowhead, → x-axis) */}
          <g data-axes="true">
            <line
              x1={r1(plotLeft)}
              y1={r1(plotBottom)}
              x2={r1(plotLeft)}
              y2={r1(axisTop)}
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1}
              markerEnd={`url(#${ids.arrowUpId})`}
            />
            <line
              x1={r1(plotLeft)}
              y1={r1(plotBottom)}
              x2={r1(axisRight)}
              y2={r1(plotBottom)}
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1}
              markerEnd={`url(#${ids.arrowRightId})`}
              data-zero-baseline={yTickMin === 0 ? "true" : undefined}
            />

            {yAxisHeader ? (
              <text
                x={r1(plotLeft + 10)}
                y={r1(axisTop + 4)}
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontStyle="italic"
                fill={DCO_PALETTE.inkQuiet}
              >
                {yAxisHeader}
              </text>
            ) : null}

            {yTicks.map((tick) => {
              const py = yScale(tick);
              return (
                <text
                  key={`ytick-${tick}`}
                  x={r1(plotLeft - 10)}
                  y={r1(py)}
                  textAnchor="end"
                  dominantBaseline="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12.5}
                  fill={DCO_PALETTE.inkQuiet}
                  style={DCO_SVG_NUMERIC_STYLE}
                >
                  {formatTickY(tick)}
                </text>
              );
            })}

            {xAxisTicks.map((xt, idx) => (
              <g key={`xtick-${xt.label}-${idx}`}>
                <line
                  x1={r1(xt.px)}
                  y1={r1(plotBottom)}
                  x2={r1(xt.px)}
                  y2={r1(plotBottom + 4)}
                  stroke={DCO_PALETTE.inkContour}
                  strokeWidth={0.9}
                />
                <text
                  x={r1(xt.px)}
                  y={r1(plotBottom + 18)}
                  textAnchor="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12.5}
                  fill={DCO_PALETTE.inkQuiet}
                  style={DCO_SVG_NUMERIC_STYLE}
                >
                  {xt.label}
                </text>
              </g>
            ))}

            {xLabel ? (
              <text
                x={r1(plotLeft + plotW / 2)}
                y={r1(viewHeight - 10)}
                textAnchor="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontStyle="italic"
                fill={DCO_PALETTE.inkQuiet}
              >
                {xLabel}
              </text>
            ) : null}
          </g>

          {/* Right-edge collision-avoided direct series labels (zero boxed legend) */}
          <g data-direct-labels="true">
            {seriesModels.map((model) => {
              if (!model.lastValid) return null;
              const solvedY = solvedRightLabels.get(model.series.id);
              if (solvedY === undefined) return null;
              const isFocal = model.series.role === "focal";
              const labelColor = isFocal
                ? TONE_TOKENS[model.tone].ink
                : DCO_PALETTE.inkQuiet;
              const needsLeader =
                Math.abs(solvedY - model.lastValid.py) > 2 ||
                model.lastValid.px < plotRight - 2;
              const leaderPath =
                model.lastValid.px < plotRight - 4
                  ? `M ${r1(model.lastValid.px + 4)} ${r1(model.lastValid.py)} L ${r1(plotRight - 2)} ${r1(model.lastValid.py)} L ${r1(plotRight + 4)} ${r1(solvedY)} L ${r1(plotRight + 8)} ${r1(solvedY)}`
                  : `M ${r1(model.lastValid.px + 4)} ${r1(model.lastValid.py)} L ${r1(plotRight + 5)} ${r1(solvedY)} L ${r1(plotRight + 8)} ${r1(solvedY)}`;

              return (
                <g key={`label-${model.series.id}`}>
                  {needsLeader ? (
                    <path
                      d={leaderPath}
                      fill="none"
                      stroke={DCO_PALETTE.controlBorder}
                      strokeWidth={0.85}
                    />
                  ) : null}
                  <text
                    x={r1(plotRight + 11)}
                    y={r1(solvedY)}
                    dominantBaseline="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12.5}
                    fontWeight={isFocal ? 600 : 400}
                    fill={labelColor}
                    data-direct-label="true"
                    data-series-id={model.series.id}
                  >
                    {truncateLabel(model.series.label, 23)}
                  </text>
                </g>
              );
            })}
          </g>

          {/* Surgical callouts (● dot + 1px ink leader + bold title + italic sub-line) */}
          {resolvedCallouts.length > 0 ? (
            <g data-callouts="true">
              {resolvedCallouts.map((c) => (
                <g key={c.key}>
                  <line
                    x1={r1(c.cx)}
                    y1={r1(c.cy)}
                    x2={r1(c.tx)}
                    y2={r1(c.ty)}
                    stroke={DCO_PALETTE.inkContour}
                    strokeWidth={1}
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
                    y={r1(c.ty - 3)}
                    textAnchor={c.alignEnd ? "end" : "start"}
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12}
                    fontWeight={600}
                    fill={DCO_PALETTE.inkPrimary}
                    paintOrder="stroke"
                    stroke={DCO_PALETTE.canvas}
                    strokeWidth={3}
                    strokeLinejoin="round"
                  >
                    {c.title}
                  </text>
                  {c.subtitle ? (
                    <text
                      x={r1(c.alignEnd ? c.tx - 4 : c.tx + 4)}
                      y={r1(c.ty + 13)}
                      textAnchor={c.alignEnd ? "end" : "start"}
                      fontFamily={DCO_SVG_FONT_FAMILY}
                      fontSize={11.5}
                      fontStyle="italic"
                      fill={DCO_PALETTE.inkQuiet}
                      paintOrder="stroke"
                      stroke={DCO_PALETTE.canvas}
                      strokeWidth={3}
                      strokeLinejoin="round"
                    >
                      {c.subtitle}
                    </text>
                  ) : null}
                </g>
              ))}
            </g>
          ) : null}

          {/* Unfiltered interactive crosshair hairline & active rings */}
          {activeSlot ? (
            <g
              className="dco-svg-interactive dco-fade-only pointer-events-none"
              data-crosshair="true"
            >
              <line
                x1={r1(activeSlot.px)}
                y1={r1(plotTop)}
                x2={r1(activeSlot.px)}
                y2={r1(plotBottom)}
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={1}
                strokeDasharray="2 2"
              />
              {seriesModels.map((model) => {
                const rawVal = model.valueByKey.get(activeSlot.key);
                if (
                  rawVal === null ||
                  rawVal === undefined ||
                  !Number.isFinite(rawVal)
                ) {
                  return null;
                }
                return (
                  <circle
                    key={`crosshair-pt-${model.series.id}`}
                    cx={r1(activeSlot.px)}
                    cy={r1(yScale(rawVal))}
                    r={4.2}
                    fill={DCO_PALETTE.canvas}
                    stroke={
                      model.series.role === "focal"
                        ? TONE_TOKENS[model.tone].ink
                        : DCO_PALETTE.inkContour
                    }
                    strokeWidth={1.8}
                  />
                );
              })}
            </g>
          ) : null}

          {/* Full-height discrete interactive hit-target columns (deterministic in jsdom + browser) */}
          {interactive ? (
            <g data-hit-targets="true">
              {slots.map((slot, i) => {
                const leftEdge =
                  i === 0 ? plotLeft : (slots[i - 1].px + slot.px) / 2;
                const rightEdge =
                  i === slots.length - 1
                    ? plotRight
                    : (slot.px + slots[i + 1].px) / 2;
                const colWidth = Math.max(0, rightEdge - leftEdge);
                return (
                  <rect
                    key={`hit-${slot.key}-${i}`}
                    x={r1(leftEdge)}
                    y={r1(plotTop)}
                    width={r1(colWidth)}
                    height={r1(plotH)}
                    fill="transparent"
                    data-slot-index={i}
                    data-slot-label={slot.label}
                    onMouseEnter={() => setActiveIndex(i)}
                    onPointerEnter={() => setActiveIndex(i)}
                    onClick={() => setActiveIndex(i)}
                  />
                );
              })}
            </g>
          ) : null}
        </svg>
      </div>
    </div>
  );

  return wrapPlateIfNeeded(chartBody, readoutNode);
}
