import type { ReactNode } from "react";
import { formatNumber } from "@/lib/format";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  DCO_SVG_NUMERIC_STYLE,
  TONE_TOKENS,
  WatercolourDefs,
  computeLogTicks,
  computeNiceTicks,
  formatAxisTickNumber,
  getTickDecimals,
  normaliseLinearRatio,
  r1,
  solveLabelCollisions,
  truncateLabel,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export interface DcoScatterPoint {
  readonly id: string;
  readonly label: string;
  readonly x: number;
  readonly y: number;
  readonly size?: number;
  readonly tone?: WatercolourTone;
  readonly focal?: boolean;
  readonly labeled?: boolean;
  readonly subtitle?: string;
}

export interface DcoScatterTrendLine {
  readonly id: string;
  readonly label?: string;
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
  readonly tone?: WatercolourTone;
  readonly dashed?: boolean;
}

export interface DcoScatterChartProps extends DcoPlateMetaProps {
  readonly points: readonly DcoScatterPoint[];
  readonly xLabel?: string;
  readonly yLabel?: string;
  readonly xUnit?: string;
  readonly yUnit?: string;
  readonly xScale?: "linear" | "log";
  readonly yScale?: "linear" | "log";
  readonly xDecimals?: number;
  readonly yDecimals?: number;
  readonly xIsYear?: boolean;
  readonly trendLines?: readonly DcoScatterTrendLine[];
  readonly referenceDiagonal?: boolean;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

// Stone peers rendered beneath focal semantic washes (Imhof quiet-ground order).
const SCATTER_DRAW_ORDER: readonly WatercolourTone[] = [
  "stone",
  "slate",
  "peach",
  "sage",
  "rose",
] as const;

function formatAxisTick(
  tick: number,
  isLog: boolean,
  linearDecimals: number,
  useGrouping: boolean,
): string {
  const safeDec =
    typeof linearDecimals === "number" && Number.isFinite(linearDecimals)
      ? Math.min(12, Math.max(0, Math.trunc(linearDecimals)))
      : 0;
  if (tick !== 0 && (Math.abs(tick) < 1e-4 || Math.abs(tick) >= 1e9)) {
    return formatAxisTickNumber(tick, safeDec, useGrouping);
  }
  if (isLog) {
    if (Math.abs(tick - Math.round(tick)) < 1e-9) {
      return formatNumber(tick, { decimals: 0, useGrouping });
    }
    return formatNumber(tick, {
      minimumFractionDigits: 0,
      maximumFractionDigits: 12,
      useGrouping: tick >= 1 ? useGrouping : false,
    });
  }
  return formatAxisTickNumber(tick, safeDec, useGrouping);
}

/**
 * Deterministic 2D DCO scatter & proportional-area (`sqrt`) bubble plot with
 * optional logarithmic axes (safely omitting `<= 0` observations with an honest
 * omission note), arrow-tipped axes with horizontal italic `yUnit`, grouped
 * watercolour washes (`stone` beneath focal tones) + unfiltered 1.1px `#2B2926`
 * contours, and PAVA collision-avoided outlier labels. Universal RSC + Client.
 */
export function DcoScatterChart({
  points,
  xLabel,
  yLabel,
  xUnit,
  yUnit,
  xScale = "linear",
  yScale = "linear",
  xDecimals,
  yDecimals,
  xIsYear = false,
  trendLines = [],
  referenceDiagonal = false,
  seed = 73,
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
}: DcoScatterChartProps) {
  const ids = useWatercolourIds();
  const isPlateWrapped = Boolean(headline && provenance);
  const resolvedAriaTitle =
    ariaTitle ?? headline ?? "Two-dimensional scatter plot";
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    `DCO scatter chart plotting ${points.length} observations across ${xLabel ?? "x"} and ${yLabel ?? "y"}.`;

  // Filter valid points; count finite non-positive log exclusions separately from non-finite values.
  let logExcludedCount = 0;
  const validPoints: DcoScatterPoint[] = [];
  for (const pt of points) {
    if (
      typeof pt.x !== "number" ||
      !Number.isFinite(pt.x) ||
      typeof pt.y !== "number" ||
      !Number.isFinite(pt.y)
    ) {
      continue;
    }
    if ((xScale === "log" && pt.x <= 0) || (yScale === "log" && pt.y <= 0)) {
      logExcludedCount += 1;
      continue;
    }
    validPoints.push(pt);
  }

  const logUsed = xScale === "log" || yScale === "log";
  const omissionNote =
    logExcludedCount > 0 && logUsed
      ? `Note \u2013 ${logExcludedCount} ${logExcludedCount === 1 ? "observation" : "observations"} with non-positive values omitted on logarithmic scale.`
      : undefined;
  const combinedNote =
    [note, omissionNote].filter((s) => Boolean(s && s.trim().length > 0)).join(" ") ||
    undefined;

  const wrapPlateIfNeeded = (body: ReactNode, explicitEmpty?: string) => {
    if (isPlateWrapped && headline && provenance) {
      return (
        <DcoPlate
          kicker={kicker}
          headline={headline}
          subtitle={subtitle}
          provenance={provenance}
          note={combinedNote}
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

  if (validPoints.length === 0) {
    const resolvedEmpty =
      emptyMessage ??
      (omissionNote
        ? `No plottable observations remain. ${omissionNote}`
        : "No verified scatter observations available.");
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
  }

  const viewWidth = 960;
  const viewHeight = 500;
  const margin = { top: 42, right: 56, bottom: xLabel ? 60 : 46, left: 72 };
  const plotLeft = margin.left;
  const plotRight = viewWidth - margin.right;
  const plotTop = margin.top;
  const plotBottom = viewHeight - margin.bottom;
  const plotW = plotRight - plotLeft;
  const plotH = plotBottom - plotTop;
  const axisTop = plotTop - 16;
  const axisRight = plotRight + 12;

  const xs = validPoints.map((p) => p.x);
  const ys = validPoints.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  const xTicks =
    xScale === "log"
      ? computeLogTicks(minX, maxX)
      : computeNiceTicks(minX, maxX, 6, false);
  const yTicks =
    yScale === "log"
      ? computeLogTicks(minY, maxY)
      : computeNiceTicks(minY, maxY, 5, false);

  const xTickMin = xTicks[0];
  const xTickMax = xTicks[xTicks.length - 1];
  const yTickMin = yTicks[0];
  const yTickMax = yTicks[yTicks.length - 1];

  const mapX = (val: number): number => {
    if (xScale === "log") {
      const lMin = Math.log10(xTickMin);
      const lMax = Math.log10(xTickMax);
      const lSpan = lMax - lMin;
      if (!Number.isFinite(lSpan) || lSpan === 0) {
        return plotLeft + plotW / 2;
      }
      return plotLeft + ((Math.log10(val) - lMin) / lSpan) * plotW;
    }
    return plotLeft + normaliseLinearRatio(val, xTickMin, xTickMax) * plotW;
  };

  const mapY = (val: number): number => {
    if (yScale === "log") {
      const lMin = Math.log10(yTickMin);
      const lMax = Math.log10(yTickMax);
      const lSpan = lMax - lMin;
      if (!Number.isFinite(lSpan) || lSpan === 0) {
        return plotBottom - plotH / 2;
      }
      return plotBottom - ((Math.log10(val) - lMin) / lSpan) * plotH;
    }
    return plotBottom - normaliseLinearRatio(val, yTickMin, yTickMax) * plotH;
  };

  // Proportional 2D area bubble radius scaling: r proportional to sqrt(size).
  const positiveSizes = validPoints
    .map((p) => p.size)
    .filter((s): s is number => typeof s === "number" && Number.isFinite(s) && s > 0);
  const hasSizes = positiveSizes.length > 0;
  const maxSize = hasSizes ? Math.max(...positiveSizes) : 1;
  const minSize = hasSizes ? Math.min(...positiveSizes) : 1;
  const MAX_R = 20;
  const MIN_R = 3.5;

  const computeRadius = (pt: DcoScatterPoint): number => {
    if (!hasSizes) {
      return pt.focal ? 6.5 : 4.8;
    }
    if (typeof pt.size !== "number" || !Number.isFinite(pt.size) || pt.size <= 0) {
      return MIN_R;
    }
    if (maxSize === minSize) {
      return 9;
    }
    return r1(Math.max(MIN_R, Math.min(MAX_R, MAX_R * Math.sqrt(pt.size / maxSize))));
  };

  const pointModels = validPoints.map((pt) => {
    const tone: WatercolourTone = pt.tone ?? "stone";
    return {
      pt,
      tone,
      cx: mapX(pt.x),
      cy: mapY(pt.y),
      r: computeRadius(pt),
    };
  });

  const pointsByTone = new Map<WatercolourTone, typeof pointModels>();
  for (const m of pointModels) {
    const list = pointsByTone.get(m.tone) ?? [];
    list.push(m);
    pointsByTone.set(m.tone, list);
  }

  // Collision-avoided direct labels for focal / labeled outliers.
  const labeledModels = pointModels.filter(
    (m) => m.pt.labeled === true || m.pt.focal === true,
  );
  const rightAnchored = labeledModels.filter(
    (m) => m.cx < plotLeft + plotW * 0.64,
  );
  const leftAnchored = labeledModels.filter(
    (m) => m.cx >= plotLeft + plotW * 0.64,
  );

  const solvedRightSide = solveLabelCollisions(
    rightAnchored.map((m) => ({ id: m.pt.id, y: m.cy })),
    20,
    plotTop + 12,
    plotBottom - 12,
  );
  const solvedLeftSide = solveLabelCollisions(
    leftAnchored.map((m) => ({ id: m.pt.id, y: m.cy })),
    20,
    plotTop + 12,
    plotBottom - 12,
  );

  // Reference diagonal y = x when linear/log domains overlap.
  let diagCoords: { x1: number; y1: number; x2: number; y2: number } | null = null;
  if (referenceDiagonal) {
    const dLow = Math.max(xTickMin, yTickMin);
    const dHigh = Math.min(xTickMax, yTickMax);
    const validDiag =
      dHigh > dLow &&
      (xScale !== "log" || dLow > 0) &&
      (yScale !== "log" || dLow > 0);
    if (validDiag) {
      diagCoords = {
        x1: mapX(dLow),
        y1: mapY(dLow),
        x2: mapX(dHigh),
        y2: mapY(dHigh),
      };
    }
  }

  const xTickDec =
    typeof xDecimals === "number" && Number.isFinite(xDecimals)
      ? Math.max(0, Math.trunc(xDecimals))
      : getTickDecimals(xTicks);
  const yTickDec =
    typeof yDecimals === "number" && Number.isFinite(yDecimals)
      ? Math.max(0, Math.trunc(yDecimals))
      : getTickDecimals(yTicks);
  const yearLikeX =
    xIsYear ||
    Boolean(xLabel && /\byear\b/i.test(xLabel)) ||
    Boolean(xUnit && /\byear\b/i.test(xUnit));

  const yHeader = yUnit && yUnit.trim().length > 0 ? yUnit : yLabel;
  const xFooter =
    xLabel && xUnit
      ? `${xLabel} (${xUnit})`
      : xLabel ?? xUnit;

  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;
  const plotClipId = ids.clipId("scatter-plot");

  return wrapPlateIfNeeded(
    <div className="w-full">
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
        <defs>
          <clipPath id={plotClipId}>
            <rect
              x={r1(plotLeft)}
              y={r1(plotTop)}
              width={r1(plotW)}
              height={r1(plotH)}
            />
          </clipPath>
        </defs>

        {/* Fine dotted gridlines */}
        <g data-gridlines="true">
          {yTicks.map((tick) => {
            const py = mapY(tick);
            return (
              <line
                key={`ygrid-${tick}`}
                x1={r1(plotLeft)}
                y1={r1(py)}
                x2={r1(plotRight)}
                y2={r1(py)}
                stroke={DCO_PALETTE.gridline}
                strokeWidth={0.85}
                strokeDasharray="2 3"
              />
            );
          })}
          {xTicks.map((tick) => {
            const px = mapX(tick);
            return (
              <line
                key={`xgrid-${tick}`}
                x1={r1(px)}
                y1={r1(plotTop)}
                x2={r1(px)}
                y2={r1(plotBottom)}
                stroke={DCO_PALETTE.gridline}
                strokeWidth={0.85}
                strokeDasharray="2 3"
              />
            );
          })}
        </g>

        {/* Optional diagonal & trend lines clipped to plot box */}
        <g clipPath={`url(#${plotClipId})`} data-reference-lines="true">
          {diagCoords ? (
            <line
              x1={r1(diagCoords.x1)}
              y1={r1(diagCoords.y1)}
              x2={r1(diagCoords.x2)}
              y2={r1(diagCoords.y2)}
              stroke={DCO_PALETTE.controlBorder}
              strokeWidth={1}
              strokeDasharray="4 3"
            />
          ) : null}

          {trendLines.map((tl) => {
            const validTl =
              Number.isFinite(tl.x1) &&
              Number.isFinite(tl.y1) &&
              Number.isFinite(tl.x2) &&
              Number.isFinite(tl.y2) &&
              (xScale !== "log" || (tl.x1 > 0 && tl.x2 > 0)) &&
              (yScale !== "log" || (tl.y1 > 0 && tl.y2 > 0));
            if (!validTl) return null;
            const tone: WatercolourTone = tl.tone ?? "slate";
            return (
              <line
                key={`trend-${tl.id}`}
                x1={r1(mapX(tl.x1))}
                y1={r1(mapY(tl.y1))}
                x2={r1(mapX(tl.x2))}
                y2={r1(mapY(tl.y2))}
                stroke={TONE_TOKENS[tone].ink}
                strokeWidth={1.6}
                strokeDasharray={tl.dashed ? "5 3" : undefined}
              />
            );
          })}
        </g>

        {/* Optional italic trend line labels placed cleanly inside plot bounds with pairwise vertical separation */}
        {(() => {
          const rawTrendLabels = trendLines
            .map((tl) => {
              const labelText = tl.label?.trim();
              if (!labelText) return null;
              const validTl =
                Number.isFinite(tl.x1) &&
                Number.isFinite(tl.y1) &&
                Number.isFinite(tl.x2) &&
                Number.isFinite(tl.y2) &&
                (xScale !== "log" || (tl.x1 > 0 && tl.x2 > 0)) &&
                (yScale !== "log" || (tl.y1 > 0 && tl.y2 > 0));
              if (!validTl) return null;
              const px1 = mapX(tl.x1);
              const py1 = mapY(tl.y1);
              const px2 = mapX(tl.x2);
              const py2 = mapY(tl.y2);
              const rightEnd =
                px2 >= px1 ? { x: px2, y: py2 } : { x: px1, y: py1 };
              const flipToStart = rightEnd.x < plotLeft + plotW * 0.38;
              const textAnchor = flipToStart ? ("start" as const) : ("end" as const);
              const lx = flipToStart
                ? Math.max(plotLeft + 6, Math.min(plotRight - 60, rightEnd.x))
                : Math.min(plotRight - 6, Math.max(plotLeft + 60, rightEnd.x));
              const ly = Math.min(
                plotBottom - 8,
                Math.max(plotTop + 14, rightEnd.y - 6),
              );
              const display = truncateLabel(labelText, 28);
              const estW = display.length * 6.5 + 8;
              const x0 = flipToStart ? lx : lx - estW;
              const x1 = flipToStart ? lx + estW : lx;
              return { id: tl.id, display, textAnchor, lx, ly, x0, x1 };
            })
            .filter((item): item is NonNullable<typeof item> => item !== null);

          if (rawTrendLabels.length === 0) {
            return null;
          }

          const solvedTrendY = new Map<string, number>(
            rawTrendLabels.map((item) => [item.id, item.ly]),
          );
          if (rawTrendLabels.length >= 2) {
            // Check whether any two trend labels overlap horizontally; if so,
            // solve their vertical spacing with PAVA to avoid collisions.
            const overlapping = new Set<string>();
            for (let i = 0; i < rawTrendLabels.length; i += 1) {
              for (let j = i + 1; j < rawTrendLabels.length; j += 1) {
                const a = rawTrendLabels[i];
                const b = rawTrendLabels[j];
                if (a.x0 < b.x1 + 6 && b.x0 < a.x1 + 6) {
                  overlapping.add(a.id);
                  overlapping.add(b.id);
                }
              }
            }
            if (overlapping.size >= 2) {
              const subset = rawTrendLabels.filter((item) =>
                overlapping.has(item.id),
              );
              const solved = solveLabelCollisions(
                subset.map((item) => ({ id: item.id, y: item.ly })),
                16,
                plotTop + 14,
                plotBottom - 8,
              );
              for (const [id, y] of solved.entries()) {
                solvedTrendY.set(id, y);
              }
            }
          }

          return (
            <g data-trend-labels="true">
              {rawTrendLabels.map((item) => (
                <text
                  key={`trend-lbl-${item.id}`}
                  x={r1(item.lx)}
                  y={r1(solvedTrendY.get(item.id) ?? item.ly)}
                  textAnchor={item.textAnchor}
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={11.5}
                  fontStyle="italic"
                  fill={DCO_PALETTE.inkQuiet}
                  paintOrder="stroke"
                  stroke={DCO_PALETTE.canvas}
                  strokeWidth={3.5}
                  strokeLinejoin="round"
                  data-trend-label={item.id}
                >
                  {item.display}
                </text>
              ))}
            </g>
          );
        })()}

        {/* Arrow-tipped axes (↑ with horizontal italic yUnit, → x-axis) */}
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
          />

          {yHeader ? (
            <text
              x={r1(plotLeft + 10)}
              y={r1(axisTop + 4)}
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12.5}
              fontStyle="italic"
              fill={DCO_PALETTE.inkQuiet}
            >
              {yHeader}
            </text>
          ) : null}

          {yTicks.map((tick) => (
            <text
              key={`ytick-${tick}`}
              x={r1(plotLeft - 10)}
              y={r1(mapY(tick))}
              textAnchor="end"
              dominantBaseline="middle"
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12.5}
              fill={DCO_PALETTE.inkQuiet}
              style={DCO_SVG_NUMERIC_STYLE}
            >
              {formatAxisTick(tick, yScale === "log", yTickDec, true)}
            </text>
          ))}

          {xTicks.map((tick) => {
            const px = mapX(tick);
            return (
              <g key={`xtick-${tick}`}>
                <line
                  x1={r1(px)}
                  y1={r1(plotBottom)}
                  x2={r1(px)}
                  y2={r1(plotBottom + 4)}
                  stroke={DCO_PALETTE.inkContour}
                  strokeWidth={0.9}
                />
                <text
                  x={r1(px)}
                  y={r1(plotBottom + 18)}
                  textAnchor="middle"
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={12.5}
                  fill={DCO_PALETTE.inkQuiet}
                  style={DCO_SVG_NUMERIC_STYLE}
                >
                  {formatAxisTick(tick, xScale === "log", xTickDec, !yearLikeX)}
                </text>
              </g>
            );
          })}

          {xFooter ? (
            <text
              x={r1(plotLeft + plotW / 2)}
              y={r1(viewHeight - 10)}
              textAnchor="middle"
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12.5}
              fontStyle="italic"
              fill={DCO_PALETTE.inkQuiet}
            >
              {xFooter}
            </text>
          ) : null}
        </g>

        {/* Pass 1: Grouped watercolour washes (stone peers drawn beneath focal tones) */}
        {SCATTER_DRAW_ORDER.map((tone) => {
          const group = pointsByTone.get(tone);
          if (!group || group.length === 0) return null;
          return (
            <g
              key={`wash-${tone}`}
              filter={`url(#${ids.filterId(tone)})`}
              data-wash-tone={tone}
            >
              {group.map((m) => (
                <circle
                  key={`fill-${m.pt.id}`}
                  cx={r1(m.cx)}
                  cy={r1(m.cy)}
                  r={r1(m.r)}
                  fill={TONE_TOKENS[tone].wash}
                  fillOpacity={tone === "stone" ? 0.72 : 0.88}
                  stroke="none"
                />
              ))}
            </g>
          );
        })}

        {/* Pass 2: Unfiltered crisp 1.1px #2B2926 vector contours on top */}
        <g data-contour-layer="true">
          {SCATTER_DRAW_ORDER.map((tone) => {
            const group = pointsByTone.get(tone);
            if (!group || group.length === 0) return null;
            return group.map((m) => (
              <circle
                key={`contour-${m.pt.id}`}
                cx={r1(m.cx)}
                cy={r1(m.cy)}
                r={r1(m.r)}
                fill="none"
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={1.1}
                data-point-id={m.pt.id}
                data-point-tone={tone}
                data-point-size={m.pt.size}
              />
            ));
          })}
        </g>

        {/* Collision-avoided direct labels for focal / labeled outliers */}
        {labeledModels.length > 0 ? (
          <g data-outlier-labels="true">
            {rightAnchored.map((m) => {
              const labelY = solvedRightSide.get(m.pt.id) ?? m.cy;
              const labelX = Math.min(plotRight - 8, m.cx + m.r + 10);
              const needsLeader = Math.abs(labelY - m.cy) > 2;
              return (
                <g key={`lbl-r-${m.pt.id}`}>
                  {needsLeader ? (
                    <line
                      x1={r1(m.cx + m.r)}
                      y1={r1(m.cy)}
                      x2={r1(labelX - 3)}
                      y2={r1(labelY)}
                      stroke={DCO_PALETTE.inkContour}
                      strokeWidth={0.85}
                    />
                  ) : null}
                  <text
                    x={r1(labelX)}
                    y={r1(labelY)}
                    textAnchor="start"
                    dominantBaseline="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12}
                    fontWeight={600}
                    fill={DCO_PALETTE.inkPrimary}
                    paintOrder="stroke"
                    stroke={DCO_PALETTE.canvas}
                    strokeWidth={3.5}
                    strokeLinejoin="round"
                    data-scatter-label={m.pt.id}
                  >
                    {truncateLabel(m.pt.label, 28)}
                    {m.pt.subtitle ? (
                      <tspan
                        fontWeight={400}
                        fontStyle="italic"
                        fill={DCO_PALETTE.inkQuiet}
                      >{` · ${truncateLabel(m.pt.subtitle, 20)}`}</tspan>
                    ) : null}
                  </text>
                </g>
              );
            })}

            {leftAnchored.map((m) => {
              const labelY = solvedLeftSide.get(m.pt.id) ?? m.cy;
              const labelX = Math.max(plotLeft + 8, m.cx - m.r - 10);
              const needsLeader = Math.abs(labelY - m.cy) > 2;
              return (
                <g key={`lbl-l-${m.pt.id}`}>
                  {needsLeader ? (
                    <line
                      x1={r1(m.cx - m.r)}
                      y1={r1(m.cy)}
                      x2={r1(labelX + 3)}
                      y2={r1(labelY)}
                      stroke={DCO_PALETTE.inkContour}
                      strokeWidth={0.85}
                    />
                  ) : null}
                  <text
                    x={r1(labelX)}
                    y={r1(labelY)}
                    textAnchor="end"
                    dominantBaseline="middle"
                    fontFamily={DCO_SVG_FONT_FAMILY}
                    fontSize={12}
                    fontWeight={600}
                    fill={DCO_PALETTE.inkPrimary}
                    paintOrder="stroke"
                    stroke={DCO_PALETTE.canvas}
                    strokeWidth={3.5}
                    strokeLinejoin="round"
                    data-scatter-label={m.pt.id}
                  >
                    {truncateLabel(m.pt.label, 28)}
                    {m.pt.subtitle ? (
                      <tspan
                        fontWeight={400}
                        fontStyle="italic"
                        fill={DCO_PALETTE.inkQuiet}
                      >{` · ${truncateLabel(m.pt.subtitle, 20)}`}</tspan>
                    ) : null}
                  </text>
                </g>
              );
            })}
          </g>
        ) : null}
      </svg>

      {!isPlateWrapped && omissionNote ? (
        <p
          data-omission-note="true"
          className="mt-2 font-serif text-xs italic text-dco-ink-quiet"
        >
          {omissionNote}
        </p>
      ) : null}
    </div>,
  );
}
