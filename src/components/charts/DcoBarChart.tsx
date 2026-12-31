import type { ReactNode } from "react";
import { formatNumber, formatPercent, formatWithUnit } from "@/lib/format";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  DCO_SVG_NUMERIC_STYLE,
  TONE_TOKENS,
  WATERCOLOUR_TONES,
  WatercolourDefs,
  computeNiceTicks,
  formatAxisTickNumber,
  getTickDecimals,
  normaliseLinearRatio,
  r1,
  truncateLabel,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export type DcoBarVariant = "hbar" | "vbar" | "stacked_bar";

export interface DcoBarDatum {
  readonly id: string;
  readonly label: string;
  readonly value: number;
  readonly tone?: WatercolourTone;
  readonly secondaryLabel?: string;
}

export interface DcoStackedBarSegment {
  readonly key: string;
  readonly label: string;
  readonly value: number;
  readonly tone: WatercolourTone;
}

export interface DcoStackedBarDatum {
  readonly id: string;
  readonly label: string;
  readonly segments: readonly DcoStackedBarSegment[];
}

export interface DcoBarChartProps extends DcoPlateMetaProps {
  readonly variant: DcoBarVariant;
  readonly data?: readonly DcoBarDatum[];
  readonly stackedData?: readonly DcoStackedBarDatum[];
  readonly stackOrientation?: "horizontal" | "vertical";
  readonly stackMode?: "value" | "percent";
  readonly unit?: string;
  readonly valueIsPercent?: boolean;
  readonly decimals?: number;
  readonly showDirectLabels?: boolean;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

interface BarRectSpec {
  readonly id: string;
  readonly value: number;
  readonly tone: WatercolourTone;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly segmentKey?: string;
  readonly insideLabel?: string;
}

/**
 * Deterministic DCO Oct 2026 bar chart (`hbar`, `vbar`, `stacked_bar`) with
 * strict zero-baseline enforcement, grouped watercolour washes (max 5 filtered
 * `<g>` layers), unfiltered 1.1px `#2B2926` vector contours, and Craft Law #5
 * direct labelling. Universal RSC + Client compatible.
 */
export function DcoBarChart({
  variant,
  data = [],
  stackedData = [],
  stackOrientation = "horizontal",
  stackMode = "value",
  unit,
  valueIsPercent = false,
  decimals,
  showDirectLabels = true,
  seed = 29,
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
}: DcoBarChartProps) {
  const ids = useWatercolourIds();
  const isPlateWrapped = Boolean(headline && provenance);
  const resolvedAriaTitle =
    ariaTitle ?? headline ?? `DCO ${variant} chart`;
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    "Zero-baseline watercolour bar chart rendered in Decentralised.co editorial style.";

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
    return <div className={className ? `w-full ${className}` : "w-full"}>{body}</div>;
  };

  const renderEmpty = () => {
    const msg = emptyMessage ?? "No verified categorical observations available.";
    if (isPlateWrapped) {
      return wrapPlateIfNeeded(null, msg);
    }
    return wrapPlateIfNeeded(
      <div
        role="status"
        data-chart-empty="true"
        className="border-y border-dco-gridline bg-dco-paper px-4 py-8 text-center"
      >
        <p className="font-serif text-base italic text-dco-ink-quiet">{msg}</p>
      </div>,
    );
  };

  const isPercentMode = valueIsPercent || unit?.trim() === "%";
  const formatVal = (val: number, fallbackDecimals: number): string => {
    const dec =
      typeof decimals === "number" && Number.isFinite(decimals)
        ? Math.max(0, Math.trunc(decimals))
        : fallbackDecimals;
    const isExtreme =
      val !== 0 && (Math.abs(val) < 1e-4 || Math.abs(val) >= 1e9);
    if (isPercentMode) {
      if (isExtreme) {
        return `${formatAxisTickNumber(val, dec)}%`;
      }
      return formatPercent(val, { decimals: Math.min(12, dec) });
    }
    if (isExtreme) {
      const formatted = formatAxisTickNumber(val, dec);
      return unit && unit.trim().length > 0
        ? `${formatted}\u00A0${unit.trim()}`
        : formatted;
    }
    if (unit && unit.trim().length > 0) {
      return formatWithUnit(val, unit, { decimals: Math.min(12, dec) });
    }
    return formatNumber(val, { decimals: Math.min(12, dec) });
  };

  // Vertical y-axis tick formatter: never duplicates `{unit}` already placed beside `↑`.
  const formatAxisTickY = (val: number, fallbackDecimals: number): string => {
    const dec =
      typeof decimals === "number" && Number.isFinite(decimals)
        ? Math.max(0, Math.trunc(decimals))
        : fallbackDecimals;
    if (isPercentMode) {
      if (val !== 0 && (Math.abs(val) < 1e-4 || Math.abs(val) >= 1e9)) {
        return `${formatAxisTickNumber(val, dec)}%`;
      }
      return formatPercent(val, { decimals: Math.min(12, dec) });
    }
    return formatAxisTickNumber(val, dec);
  };

  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;

  // =========================================================================
  // Variant 1: Horizontal Bars (`hbar`) — strict zero-baseline
  // =========================================================================
  if (variant === "hbar") {
    const validItems = data.filter(
      (d) => typeof d.value === "number" && Number.isFinite(d.value),
    );
    if (validItems.length === 0) {
      return renderEmpty();
    }

    const values = validItems.map((d) => d.value);
    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const ticks = computeNiceTicks(minVal, maxVal, 5, true);
    const domainMin = ticks[0];
    const domainMax = ticks[ticks.length - 1];
    const tickDecimals = getTickDecimals(ticks);

    const viewWidth = 960;
    const rowStep = 36;
    const barHeight = 22;
    const hasNeg = minVal < 0;
    const categoryRight = 200;
    let negGutter = 12;
    if (hasNeg && showDirectLabels) {
      let maxNegLabelW = 0;
      for (const item of validItems) {
        if (item.value >= 0) continue;
        const valText = formatVal(
          item.value,
          Math.abs(item.value - Math.round(item.value)) < 1e-6
            ? 0
            : Math.max(1, tickDecimals),
        );
        const fullText = item.secondaryLabel
          ? `${valText} (${item.secondaryLabel})`
          : valText;
        const estW = Math.ceil(fullText.length * 7.0) + 18;
        if (estW > maxNegLabelW) {
          maxNegLabelW = estW;
        }
      }
      negGutter = Math.min(220, Math.max(72, maxNegLabelW));
    }
    const plotLeft = categoryRight + negGutter;
    const plotRight = showDirectLabels ? 844 : 912;
    const plotTop = 24;
    const plotBottom = plotTop + validItems.length * rowStep;
    const viewHeight = Math.max(
      180,
      plotBottom + (showDirectLabels ? 24 : 44),
    );
    const plotW = plotRight - plotLeft;
    const xScale = (v: number): number =>
      plotLeft + normaliseLinearRatio(v, domainMin, domainMax) * plotW;
    const zeroX = xScale(0);

    const barRects: BarRectSpec[] = validItems.map((item, idx) => {
      const y = plotTop + idx * rowStep + (rowStep - barHeight) / 2;
      const tone: WatercolourTone = item.tone ?? "stone";
      const targetX = xScale(item.value);
      const x = item.value >= 0 ? zeroX : targetX;
      const width = Math.max(0, Math.abs(targetX - zeroX));
      return {
        id: item.id,
        value: item.value,
        tone,
        x,
        y,
        width,
        height: barHeight,
      };
    });

    const washByTone = new Map<WatercolourTone, BarRectSpec[]>();
    for (const rect of barRects) {
      if (r1(rect.width) <= 0 || r1(rect.height) <= 0) continue;
      const list = washByTone.get(rect.tone) ?? [];
      list.push(rect);
      washByTone.set(rect.tone, list);
    }

    return wrapPlateIfNeeded(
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

        {/* Strip redundant gridlines/ticks when direct labels suffice (Craft Law #5) */}
        {!showDirectLabels ? (
          <g data-gridlines="true">
            {ticks.map((tick) => {
              const px = xScale(tick);
              return (
                <g key={`xgrid-${tick}`}>
                  {tick !== 0 ? (
                    <line
                      x1={r1(px)}
                      y1={r1(plotTop)}
                      x2={r1(px)}
                      y2={r1(plotBottom)}
                      stroke={DCO_PALETTE.gridline}
                      strokeWidth={0.85}
                      strokeDasharray="2 3"
                    />
                  ) : null}
                  <text
                    x={r1(px)}
                    y={r1(plotBottom + 18)}
                    textAnchor="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12.5}
                    fill={DCO_PALETTE.inkQuiet}
                    style={DCO_SVG_NUMERIC_STYLE}
                  >
                    {formatVal(tick, tickDecimals)}
                  </text>
                </g>
              );
            })}
            <line
              x1={r1(plotLeft)}
              y1={r1(plotBottom)}
              x2={r1(plotRight + 10)}
              y2={r1(plotBottom)}
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1}
              markerEnd={`url(#${ids.arrowRightId})`}
            />
          </g>
        ) : null}

        {/* Pass 1: Grouped watercolour fills (max 5 filtered groups, skipping 0-width) */}
        {WATERCOLOUR_TONES.map((tone) => {
          const groupRects = washByTone.get(tone);
          if (!groupRects || groupRects.length === 0) return null;
          return (
            <g
              key={`wash-${tone}`}
              filter={`url(#${ids.filterId(tone)})`}
              data-wash-tone={tone}
            >
              {groupRects.map((rect) => (
                <rect
                  key={`fill-${rect.id}`}
                  x={r1(rect.x)}
                  y={r1(rect.y)}
                  width={r1(rect.width)}
                  height={r1(rect.height)}
                  fill={TONE_TOKENS[tone].wash}
                  stroke="none"
                />
              ))}
            </g>
          );
        })}

        {/* Pass 2: Unfiltered crisp 1.1px #2B2926 vector contours on top */}
        <g data-contour-layer="true">
          {barRects.map((rect) => (
            <rect
              key={`contour-${rect.id}`}
              x={r1(rect.x)}
              y={r1(rect.y)}
              width={r1(rect.width)}
              height={r1(rect.height)}
              fill="none"
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1.1}
              data-bar-id={rect.id}
              data-bar-value={rect.value}
            />
          ))}
        </g>

        {/* Strict zero-baseline spine */}
        <line
          x1={r1(zeroX)}
          y1={r1(plotTop - 4)}
          x2={r1(zeroX)}
          y2={r1(plotBottom + 4)}
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1.2}
          data-zero-baseline="true"
          data-baseline="zero"
        />

        {/* Category labels & direct formatted values */}
        <g data-labels="true">
          {validItems.map((item, idx) => {
            const rect = barRects[idx];
            const cy = rect.y + rect.height / 2;
            const valueText = formatVal(
              item.value,
              Math.abs(item.value - Math.round(item.value)) < 1e-6
                ? 0
                : Math.max(1, tickDecimals),
            );
            const labelX =
              item.value >= 0 ? rect.x + rect.width + 8 : rect.x - 8;
            const anchor = item.value >= 0 ? "start" : "end";

            return (
              <g key={`lbl-${item.id}`}>
                <text
                  x={r1(categoryRight - 10)}
                  y={r1(cy)}
                  textAnchor="end"
                  dominantBaseline="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={13}
                  fill={DCO_PALETTE.inkPrimary}
                >
                  {truncateLabel(item.label, 28)}
                </text>
                {showDirectLabels ? (
                  <text
                    x={r1(labelX)}
                    y={r1(cy)}
                    textAnchor={anchor}
                    dominantBaseline="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12.5}
                    fontWeight={600}
                    fill={DCO_PALETTE.inkPrimary}
                    style={DCO_SVG_NUMERIC_STYLE}
                    data-direct-value={item.id}
                  >
                    {valueText}
                    {item.secondaryLabel ? (
                      <tspan
                        fontWeight={400}
                        fill={DCO_PALETTE.inkQuiet}
                      >{` (${item.secondaryLabel})`}</tspan>
                    ) : null}
                  </text>
                ) : null}
              </g>
            );
          })}
        </g>
      </svg>,
    );
  }

  // =========================================================================
  // Variant 2: Vertical Bars (`vbar`) — strict zero-baseline
  // =========================================================================
  if (variant === "vbar") {
    const validItems = data.filter(
      (d) => typeof d.value === "number" && Number.isFinite(d.value),
    );
    if (validItems.length === 0) {
      return renderEmpty();
    }

    const values = validItems.map((d) => d.value);
    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const ticks = computeNiceTicks(minVal, maxVal, 5, true);
    const domainMin = ticks[0];
    const domainMax = ticks[ticks.length - 1];
    const tickDecimals = getTickDecimals(ticks);

    const directOnBars = showDirectLabels && validItems.length <= 12;
    const hasNeg = minVal < 0;
    const viewWidth = 960;
    const viewHeight = 440;
    const plotLeft = directOnBars ? 48 : 68;
    const plotRight = 924;
    const plotTop = 40;
    const plotBottom = hasNeg && directOnBars ? viewHeight - 68 : viewHeight - 54;
    const categoryLabelY = hasNeg && directOnBars ? plotBottom + 36 : plotBottom + 20;
    const plotW = plotRight - plotLeft;
    const plotH = plotBottom - plotTop;
    const axisTop = plotTop - 16;

    const yScale = (v: number): number =>
      plotBottom - normaliseLinearRatio(v, domainMin, domainMax) * plotH;
    const zeroY = yScale(0);

    const slotW = plotW / validItems.length;
    const barW = Math.max(8, Math.min(54, slotW * 0.62));

    const barRects: BarRectSpec[] = validItems.map((item, idx) => {
      const cx = plotLeft + (idx + 0.5) * slotW;
      const x = cx - barW / 2;
      const targetY = yScale(item.value);
      const y = item.value >= 0 ? targetY : zeroY;
      const height = Math.max(0, Math.abs(targetY - zeroY));
      const tone: WatercolourTone = item.tone ?? "stone";
      return {
        id: item.id,
        value: item.value,
        tone,
        x,
        y,
        width: barW,
        height,
      };
    });

    const washByTone = new Map<WatercolourTone, BarRectSpec[]>();
    for (const rect of barRects) {
      if (r1(rect.width) <= 0 || r1(rect.height) <= 0) continue;
      const list = washByTone.get(rect.tone) ?? [];
      list.push(rect);
      washByTone.set(rect.tone, list);
    }

    return wrapPlateIfNeeded(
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

        {/* Show dotted gridlines & ↑ y-axis only when direct labels do not suffice */}
        {!directOnBars ? (
          <g data-gridlines="true">
            {ticks.map((tick) => {
              const py = yScale(tick);
              return (
                <g key={`ygrid-${tick}`}>
                  {tick !== 0 ? (
                    <line
                      x1={r1(plotLeft)}
                      y1={r1(py)}
                      x2={r1(plotRight)}
                      y2={r1(py)}
                      stroke={DCO_PALETTE.gridline}
                      strokeWidth={0.85}
                      strokeDasharray="2 3"
                    />
                  ) : null}
                  <text
                    x={r1(plotLeft - 10)}
                    y={r1(py)}
                    textAnchor="end"
                    dominantBaseline="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12.5}
                    fill={DCO_PALETTE.inkQuiet}
                    style={DCO_SVG_NUMERIC_STYLE}
                    data-y-tick="true"
                  >
                    {formatAxisTickY(tick, tickDecimals)}
                  </text>
                </g>
              );
            })}
            <line
              x1={r1(plotLeft)}
              y1={r1(plotBottom)}
              x2={r1(plotLeft)}
              y2={r1(axisTop)}
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1}
              markerEnd={`url(#${ids.arrowUpId})`}
            />
            {unit && unit.trim() !== "%" ? (
              <text
                x={r1(plotLeft + 10)}
                y={r1(axisTop + 4)}
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontStyle="italic"
                fill={DCO_PALETTE.inkQuiet}
              >
                {unit}
              </text>
            ) : null}
          </g>
        ) : null}

        {/* Pass 1: Grouped watercolour fills */}
        {WATERCOLOUR_TONES.map((tone) => {
          const groupRects = washByTone.get(tone);
          if (!groupRects || groupRects.length === 0) return null;
          return (
            <g
              key={`wash-${tone}`}
              filter={`url(#${ids.filterId(tone)})`}
              data-wash-tone={tone}
            >
              {groupRects.map((rect) => (
                <rect
                  key={`fill-${rect.id}`}
                  x={r1(rect.x)}
                  y={r1(rect.y)}
                  width={r1(rect.width)}
                  height={r1(rect.height)}
                  fill={TONE_TOKENS[tone].wash}
                  stroke="none"
                />
              ))}
            </g>
          );
        })}

        {/* Pass 2: Unfiltered crisp contours */}
        <g data-contour-layer="true">
          {barRects.map((rect) => (
            <rect
              key={`contour-${rect.id}`}
              x={r1(rect.x)}
              y={r1(rect.y)}
              width={r1(rect.width)}
              height={r1(rect.height)}
              fill="none"
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1.1}
              data-bar-id={rect.id}
              data-bar-value={rect.value}
            />
          ))}
        </g>

        {/* Strict zero-baseline */}
        <line
          x1={r1(plotLeft)}
          y1={r1(zeroY)}
          x2={r1(plotRight)}
          y2={r1(zeroY)}
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1.2}
          data-zero-baseline="true"
          data-baseline="zero"
        />

        {/* Category labels & direct top/bottom value labels */}
        <g data-labels="true">
          {validItems.map((item, idx) => {
            const rect = barRects[idx];
            const cx = rect.x + rect.width / 2;
            const valueText = formatVal(
              item.value,
              Math.abs(item.value - Math.round(item.value)) < 1e-6
                ? 0
                : Math.max(1, tickDecimals),
            );
            const valueY =
              item.value >= 0 ? rect.y - 8 : rect.y + rect.height + 15;

            return (
              <g key={`lbl-${item.id}`}>
                <text
                  x={r1(cx)}
                  y={r1(categoryLabelY)}
                  textAnchor="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12.5}
                  fill={DCO_PALETTE.inkPrimary}
                  data-category-label={item.id}
                >
                  {truncateLabel(
                    item.label,
                    Math.max(6, Math.floor(slotW / 7.2)),
                  )}
                </text>
                {directOnBars ? (
                  <text
                    x={r1(cx)}
                    y={r1(valueY)}
                    textAnchor="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12.5}
                    fontWeight={600}
                    fill={DCO_PALETTE.inkPrimary}
                    style={DCO_SVG_NUMERIC_STYLE}
                    data-direct-value={item.id}
                  >
                    {valueText}
                  </text>
                ) : null}
              </g>
            );
          })}
        </g>
      </svg>,
    );
  }

  // =========================================================================
  // Variant 3: Stacked Bars (`stacked_bar`) — value or 100% composition
  // =========================================================================
  if (stackedData.length === 0) {
    return renderEmpty();
  }

  // Build ordered unboxed inline colour key.
  const keyItems: { key: string; label: string; tone: WatercolourTone }[] = [];
  const seenKeys = new Set<string>();
  const sanitizedRows = stackedData.map((row) => {
    const segs = row.segments.map((seg) => {
      if (!seenKeys.has(seg.key)) {
        seenKeys.add(seg.key);
        keyItems.push({ key: seg.key, label: seg.label, tone: seg.tone });
      }
      const safeValue =
        typeof seg.value === "number" && Number.isFinite(seg.value) && seg.value > 0
          ? seg.value
          : 0;
      return { ...seg, safeValue };
    });
    const total = segs.reduce((sum, s) => sum + s.safeValue, 0);
    return { id: row.id, label: row.label, segments: segs, total };
  });

  const isPercentStack = stackMode === "percent";
  const maxRowTotal = Math.max(0, ...sanitizedRows.map((r) => r.total));
  const stackTicks = isPercentStack
    ? [0, 25, 50, 75, 100]
    : computeNiceTicks(0, maxRowTotal > 0 ? maxRowTotal : 1, 5, true);
  const stackDomainMax = stackTicks[stackTicks.length - 1] || 1;
  const stackTickDecimals = getTickDecimals(stackTicks);

  const formatStackedInsideLabel = (
    displayVal: number,
    availWidth: number,
  ): string | undefined => {
    if (displayVal <= 0 || !Number.isFinite(displayVal)) {
      return undefined;
    }
    let candidate: string;
    if (isPercentStack) {
      candidate = formatPercent(displayVal, { decimals: 0 });
    } else {
      const segDec =
        typeof decimals === "number" && Number.isFinite(decimals)
          ? Math.max(0, Math.trunc(decimals))
          : Math.abs(displayVal - Math.round(displayVal)) < 1e-6
            ? 0
            : Math.max(
                1,
                stackTickDecimals,
                Math.min(2, getTickDecimals([displayVal])),
              );
      candidate = formatAxisTickNumber(displayVal, segDec);
    }
    const digitsOnly = candidate.replace(/[^0-9]/g, "");
    if (
      candidate === "0" ||
      candidate === "0%" ||
      (digitsOnly.length > 0 && /^0+$/.test(digitsOnly))
    ) {
      return undefined;
    }
    if (candidate.length * 6.5 + 8 > availWidth) {
      return undefined;
    }
    return candidate;
  };

  // Horizontal inline key positioning (zero enclosing box!).
  const keyEntries: {
    key: string;
    label: string;
    tone: WatercolourTone;
    x: number;
    y: number;
  }[] = [];
  const keyStartX = stackOrientation === "vertical" ? 68 : 200;
  let cursorX = keyStartX;
  let cursorY = 18;
  for (const ki of keyItems) {
    const approxW = 22 + ki.label.length * 7.2 + 18;
    if (cursorX + approxW > 920 && cursorX > keyStartX) {
      cursorX = keyStartX;
      cursorY += 22;
    }
    keyEntries.push({ ...ki, x: cursorX, y: cursorY });
    cursorX += approxW;
  }
  const keyBottomY = keyEntries.length > 0 ? cursorY + 18 : 16;

  if (stackOrientation === "vertical") {
    const viewWidth = 960;
    const plotLeft = 68;
    const plotRight = 924;
    const plotTop = Math.max(54, keyBottomY + 26);
    const plotH = 336;
    const plotBottom = plotTop + plotH;
    const viewHeight = plotBottom + 56;
    const plotW = plotRight - plotLeft;
    const axisTop = plotTop - 16;

    const yScale = (v: number): number =>
      plotBottom - normaliseLinearRatio(v, 0, stackDomainMax) * plotH;

    const slotW = plotW / sanitizedRows.length;
    const barW = Math.max(12, Math.min(56, slotW * 0.6));

    const segRects: BarRectSpec[] = [];
    for (let rIdx = 0; rIdx < sanitizedRows.length; rIdx += 1) {
      const row = sanitizedRows[rIdx];
      const cx = plotLeft + (rIdx + 0.5) * slotW;
      const x = cx - barW / 2;
      let acc = 0;

      for (const seg of row.segments) {
        const displayVal = isPercentStack
          ? row.total > 0
            ? (seg.safeValue / row.total) * 100
            : 0
          : seg.safeValue;
        const nextAcc = acc + displayVal;
        const yTop = yScale(nextAcc);
        const yBot = yScale(acc);
        const height = Math.max(0, yBot - yTop);
        const insideLabel =
          height >= 22 && barW >= 34 && displayVal > 0
            ? formatStackedInsideLabel(displayVal, barW)
            : undefined;
        segRects.push({
          id: `${row.id}-${seg.key}`,
          value: displayVal,
          tone: seg.tone,
          x,
          y: yTop,
          width: barW,
          height,
          segmentKey: seg.key,
          insideLabel,
        });
        acc = nextAcc;
      }
    }

    const washByTone = new Map<WatercolourTone, BarRectSpec[]>();
    for (const rect of segRects) {
      if (r1(rect.width) <= 0 || r1(rect.height) <= 0) continue;
      const list = washByTone.get(rect.tone) ?? [];
      list.push(rect);
      washByTone.set(rect.tone, list);
    }

    return wrapPlateIfNeeded(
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

        {/* Unboxed inline colour key */}
        <g data-inline-key="true">
          {keyEntries.map((ki) => (
            <g key={`key-${ki.key}`}>
              <rect
                x={r1(ki.x)}
                y={r1(ki.y - 8)}
                width={10}
                height={10}
                fill={TONE_TOKENS[ki.tone].wash}
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={1}
              />
              <text
                x={r1(ki.x + 15)}
                y={r1(ki.y + 1)}
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fill={DCO_PALETTE.inkPrimary}
              >
                {ki.label}
              </text>
            </g>
          ))}
        </g>

        <g data-gridlines="true">
          {stackTicks.map((tick) => {
            const py = yScale(tick);
            return (
              <g key={`sygrid-${tick}`}>
                {tick !== 0 ? (
                  <line
                    x1={r1(plotLeft)}
                    y1={r1(py)}
                    x2={r1(plotRight)}
                    y2={r1(py)}
                    stroke={DCO_PALETTE.gridline}
                    strokeWidth={0.85}
                    strokeDasharray="2 3"
                  />
                ) : null}
                <text
                  x={r1(plotLeft - 10)}
                  y={r1(py)}
                  textAnchor="end"
                  dominantBaseline="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12.5}
                  fill={DCO_PALETTE.inkQuiet}
                  style={DCO_SVG_NUMERIC_STYLE}
                  data-y-tick="true"
                >
                  {isPercentStack
                    ? formatPercent(tick, { decimals: 0 })
                    : formatAxisTickY(tick, stackTickDecimals)}
                </text>
              </g>
            );
          })}
          <line
            x1={r1(plotLeft)}
            y1={r1(plotBottom)}
            x2={r1(plotLeft)}
            y2={r1(axisTop)}
            stroke={DCO_PALETTE.inkContour}
            strokeWidth={1}
            markerEnd={`url(#${ids.arrowUpId})`}
          />
          {!isPercentStack && unit && unit.trim() !== "%" ? (
            <text
              x={r1(plotLeft + 10)}
              y={r1(axisTop + 4)}
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12.5}
              fontStyle="italic"
              fill={DCO_PALETTE.inkQuiet}
            >
              {unit}
            </text>
          ) : null}
        </g>

        {/* Pass 1: Grouped washes */}
        {WATERCOLOUR_TONES.map((tone) => {
          const groupRects = washByTone.get(tone);
          if (!groupRects || groupRects.length === 0) return null;
          return (
            <g
              key={`wash-${tone}`}
              filter={`url(#${ids.filterId(tone)})`}
              data-wash-tone={tone}
            >
              {groupRects.map((rect) => (
                <rect
                  key={`fill-${rect.id}`}
                  x={r1(rect.x)}
                  y={r1(rect.y)}
                  width={r1(rect.width)}
                  height={r1(rect.height)}
                  fill={TONE_TOKENS[tone].wash}
                  stroke="none"
                />
              ))}
            </g>
          );
        })}

        {/* Pass 2: Unfiltered crisp contours + AAA #16130E inside labels */}
        <g data-contour-layer="true">
          {segRects.map((rect) => (
            <g key={`contour-${rect.id}`}>
              {r1(rect.width) > 0 && r1(rect.height) > 0 ? (
                <rect
                  x={r1(rect.x)}
                  y={r1(rect.y)}
                  width={r1(rect.width)}
                  height={r1(rect.height)}
                  fill="none"
                  stroke={DCO_PALETTE.inkContour}
                  strokeWidth={1.1}
                  data-segment-id={rect.id}
                />
              ) : null}
              {rect.insideLabel ? (
                <text
                  x={r1(rect.x + rect.width / 2)}
                  y={r1(rect.y + rect.height / 2)}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={11.5}
                  fontWeight={600}
                  fill={DCO_PALETTE.inkPrimary}
                  style={DCO_SVG_NUMERIC_STYLE}
                >
                  {rect.insideLabel}
                </text>
              ) : null}
            </g>
          ))}
        </g>

        <line
          x1={r1(plotLeft)}
          y1={r1(plotBottom)}
          x2={r1(plotRight)}
          y2={r1(plotBottom)}
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1.2}
          data-zero-baseline="true"
          data-baseline="zero"
        />

        <g data-labels="true">
          {sanitizedRows.map((row, idx) => {
            const cx = plotLeft + (idx + 0.5) * slotW;
            const totalY = yScale(
              isPercentStack ? (row.total > 0 ? 100 : 0) : row.total,
            );
            return (
              <g key={`vrow-${row.id}`}>
                <text
                  x={r1(cx)}
                  y={r1(plotBottom + 20)}
                  textAnchor="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12.5}
                  fill={DCO_PALETTE.inkPrimary}
                >
                  {truncateLabel(row.label, Math.max(6, Math.floor(slotW / 7)))}
                </text>
                {showDirectLabels && !isPercentStack ? (
                  <text
                    x={r1(cx)}
                    y={r1(totalY - 8)}
                    textAnchor="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12}
                    fontWeight={600}
                    fill={DCO_PALETTE.inkPrimary}
                    style={DCO_SVG_NUMERIC_STYLE}
                  >
                    {formatVal(
                      row.total,
                      Math.abs(row.total - Math.round(row.total)) < 1e-6
                        ? 0
                        : Math.max(1, stackTickDecimals),
                    )}
                  </text>
                ) : null}
              </g>
            );
          })}
        </g>
      </svg>,
    );
  }

  // Horizontal stacked_bar (default)
  const viewWidth = 960;
  const rowStep = 38;
  const barHeight = 24;
  const plotLeft = 200;
  const plotRight = isPercentStack ? 896 : 856;
  const plotTop = keyBottomY + 8;
  const plotBottom = plotTop + sanitizedRows.length * rowStep;
  const viewHeight = Math.max(200, plotBottom + 40);
  const plotW = plotRight - plotLeft;
  const xScale = (v: number): number =>
    plotLeft + normaliseLinearRatio(v, 0, stackDomainMax) * plotW;

  const segRects: BarRectSpec[] = [];
  for (let rIdx = 0; rIdx < sanitizedRows.length; rIdx += 1) {
    const row = sanitizedRows[rIdx];
    const y = plotTop + rIdx * rowStep + (rowStep - barHeight) / 2;
    let acc = 0;

    for (const seg of row.segments) {
      const displayVal = isPercentStack
        ? row.total > 0
          ? (seg.safeValue / row.total) * 100
          : 0
        : seg.safeValue;
      const xStart = xScale(acc);
      const nextAcc = acc + displayVal;
      const xEnd = xScale(nextAcc);
      const width = Math.max(0, xEnd - xStart);
      const insideLabel =
        width >= 42 && displayVal > 0
          ? formatStackedInsideLabel(displayVal, width)
          : undefined;
      segRects.push({
        id: `${row.id}-${seg.key}`,
        value: displayVal,
        tone: seg.tone,
        x: xStart,
        y,
        width,
        height: barHeight,
        segmentKey: seg.key,
        insideLabel,
      });
      acc = nextAcc;
    }
  }

  const washByTone = new Map<WatercolourTone, BarRectSpec[]>();
  for (const rect of segRects) {
    if (r1(rect.width) <= 0 || r1(rect.height) <= 0) continue;
    const list = washByTone.get(rect.tone) ?? [];
    list.push(rect);
    washByTone.set(rect.tone, list);
  }

  return wrapPlateIfNeeded(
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

      {/* Unboxed inline colour key */}
      <g data-inline-key="true">
        {keyEntries.map((ki) => (
          <g key={`key-${ki.key}`}>
            <rect
              x={r1(ki.x)}
              y={r1(ki.y - 8)}
              width={10}
              height={10}
              fill={TONE_TOKENS[ki.tone].wash}
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1}
            />
            <text
              x={r1(ki.x + 15)}
              y={r1(ki.y + 1)}
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12.5}
              fill={DCO_PALETTE.inkPrimary}
            >
              {ki.label}
            </text>
          </g>
        ))}
      </g>

      {/* Subtle dotted ticks along stacked scale */}
      <g data-gridlines="true">
        {stackTicks.map((tick) => {
          const px = xScale(tick);
          return (
            <g key={`stgrid-${tick}`}>
              {tick !== 0 ? (
                <line
                  x1={r1(px)}
                  y1={r1(plotTop)}
                  x2={r1(px)}
                  y2={r1(plotBottom)}
                  stroke={DCO_PALETTE.gridline}
                  strokeWidth={0.85}
                  strokeDasharray="2 3"
                />
              ) : null}
              <text
                x={r1(px)}
                y={r1(plotBottom + 18)}
                textAnchor="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12}
                fill={DCO_PALETTE.inkQuiet}
                style={DCO_SVG_NUMERIC_STYLE}
              >
                {isPercentStack
                  ? formatPercent(tick, { decimals: 0 })
                  : formatVal(tick, stackTickDecimals)}
              </text>
            </g>
          );
        })}
      </g>

      {/* Pass 1: Grouped watercolour washes (max 5 filtered groups) */}
      {WATERCOLOUR_TONES.map((tone) => {
        const groupRects = washByTone.get(tone);
        if (!groupRects || groupRects.length === 0) return null;
        return (
          <g
            key={`wash-${tone}`}
            filter={`url(#${ids.filterId(tone)})`}
            data-wash-tone={tone}
          >
            {groupRects.map((rect) => (
              <rect
                key={`fill-${rect.id}`}
                x={r1(rect.x)}
                y={r1(rect.y)}
                width={r1(rect.width)}
                height={r1(rect.height)}
                fill={TONE_TOKENS[tone].wash}
                stroke="none"
              />
            ))}
          </g>
        );
      })}

      {/* Pass 2: Unfiltered 1.1px #2B2926 contours + AAA #16130E inside-segment labels */}
      <g data-contour-layer="true">
        {segRects.map((rect) => (
          <g key={`contour-${rect.id}`}>
            {r1(rect.width) > 0 && r1(rect.height) > 0 ? (
              <rect
                x={r1(rect.x)}
                y={r1(rect.y)}
                width={r1(rect.width)}
                height={r1(rect.height)}
                fill="none"
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={1.1}
                data-segment-id={rect.id}
              />
            ) : null}
            {rect.insideLabel ? (
              <text
                x={r1(rect.x + rect.width / 2)}
                y={r1(rect.y + rect.height / 2)}
                textAnchor="middle"
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={11.5}
                fontWeight={600}
                fill={DCO_PALETTE.inkPrimary}
                style={DCO_SVG_NUMERIC_STYLE}
              >
                {rect.insideLabel}
              </text>
            ) : null}
          </g>
        ))}
      </g>

      {/* Strict zero-baseline */}
      <line
        x1={r1(plotLeft)}
        y1={r1(plotTop - 4)}
        x2={r1(plotLeft)}
        y2={r1(plotBottom + 4)}
        stroke={DCO_PALETTE.inkContour}
        strokeWidth={1.2}
        data-zero-baseline="true"
        data-baseline="zero"
      />

      {/* Row category names & direct end totals */}
      <g data-labels="true">
        {sanitizedRows.map((row, rIdx) => {
          const cy = plotTop + rIdx * rowStep + rowStep / 2;
          const endX = xScale(
            isPercentStack ? (row.total > 0 ? 100 : 0) : row.total,
          );
          return (
            <g key={`hrow-${row.id}`}>
              <text
                x={r1(plotLeft - 12)}
                y={r1(cy)}
                textAnchor="end"
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={13}
                fill={DCO_PALETTE.inkPrimary}
              >
                {truncateLabel(row.label, 28)}
              </text>
              {showDirectLabels && !isPercentStack ? (
                <text
                  x={r1(endX + 8)}
                  y={r1(cy)}
                  textAnchor="start"
                  dominantBaseline="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12.5}
                  fontWeight={600}
                  fill={DCO_PALETTE.inkPrimary}
                  style={DCO_SVG_NUMERIC_STYLE}
                >
                  {formatVal(
                    row.total,
                    Math.abs(row.total - Math.round(row.total)) < 1e-6
                      ? 0
                      : Math.max(1, stackTickDecimals),
                  )}
                </text>
              ) : null}
            </g>
          );
        })}
      </g>
    </svg>,
  );
}
