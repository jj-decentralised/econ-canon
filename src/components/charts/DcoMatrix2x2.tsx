import type { ReactNode } from "react";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  TONE_TOKENS,
  WatercolourDefs,
  computeNiceTicks,
  normaliseLinearRatio,
  r1,
  solveLabelCollisions,
  truncateLabel,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export type DcoMatrixQuadrantKey =
  | "top-left"
  | "top-right"
  | "bottom-left"
  | "bottom-right";

export interface DcoMatrixQuadrantMeta {
  readonly title: string;
  readonly subtitle?: string;
}

export interface DcoMatrixItem {
  readonly id: string;
  readonly label: string;
  readonly x: number;
  readonly y: number;
  readonly subtitle?: string;
  readonly tone?: WatercolourTone;
  readonly focal?: boolean;
  /** Optional proportional weight for bubble area scaling (`sqrt(size / maxSize)`). */
  readonly size?: number;
  /** Set to false to plot marker without a direct text label. Default: true */
  readonly labeled?: boolean;
}

export interface DcoMatrix2x2Props extends DcoPlateMetaProps {
  readonly items: readonly DcoMatrixItem[];
  readonly xAxisLabel: string;
  readonly yAxisLabel: string;
  readonly xLowLabel?: string;
  readonly xHighLabel?: string;
  readonly yLowLabel?: string;
  readonly yHighLabel?: string;
  readonly quadrants: Readonly<Record<DcoMatrixQuadrantKey, DcoMatrixQuadrantMeta>>;
  /** Single focal quadrant receiving a soft clipped watercolour wash. Default: "top-right". Pass null for none. */
  readonly focalQuadrant?: DcoMatrixQuadrantKey | null;
  /** Watercolour wash tone for the single focal quadrant. Default: "sage" */
  readonly focalTone?: WatercolourTone;
  /** Explicit X domain [min, max]; auto-derived from items when omitted or invalid. */
  readonly xDomain?: readonly [number, number];
  /** Explicit Y domain [min, max]; auto-derived from items when omitted or invalid. */
  readonly yDomain?: readonly [number, number];
  /** X split dividing left/right quadrants; defaults to domain midpoint. */
  readonly xSplit?: number;
  /** Y split dividing bottom/top quadrants; defaults to domain midpoint. */
  readonly ySplit?: number;
  /** Render arrowheads at all 4 axis ends (`↑ ↓ ← →`) using dedicated local markers. Default: true */
  readonly bidirectionalAxes?: boolean;
  /** Render subtle dotted outer frame around the 2x2 plot box. Default: false */
  readonly showFrame?: boolean;
  /** Render the labeled 2x2 quadrant diagram even when zero items are plotted. Default: false */
  readonly allowEmptyItems?: boolean;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

const MATRIX_DRAW_ORDER: readonly WatercolourTone[] = [
  "stone",
  "slate",
  "peach",
  "sage",
  "rose",
] as const;

const QUADRANT_KEYS: readonly DcoMatrixQuadrantKey[] = [
  "top-left",
  "top-right",
  "bottom-left",
  "bottom-right",
] as const;

function resolveTone(
  tone: WatercolourTone | undefined,
  fallback: WatercolourTone,
): WatercolourTone {
  if (tone && Object.hasOwn(TONE_TOKENS, tone)) {
    return tone;
  }
  return Object.hasOwn(TONE_TOKENS, fallback) ? fallback : "sage";
}

function resolveAxisDomain(
  explicitDomain: readonly [number, number] | undefined,
  values: readonly number[],
): readonly [number, number] {
  if (
    explicitDomain &&
    explicitDomain.length >= 2 &&
    typeof explicitDomain[0] === "number" &&
    Number.isFinite(explicitDomain[0]) &&
    typeof explicitDomain[1] === "number" &&
    Number.isFinite(explicitDomain[1])
  ) {
    const lo = Math.min(explicitDomain[0], explicitDomain[1]);
    const hi = Math.max(explicitDomain[0], explicitDomain[1]);
    const span = hi - lo;
    const maxAbs = Math.max(Math.abs(lo), Math.abs(hi));
    if (lo === hi || (Number.isFinite(span) && span <= maxAbs * 1e-12)) {
      const ticks = computeNiceTicks(lo, hi, 3, false);
      return [ticks[0], ticks[ticks.length - 1]];
    }
    return [lo, hi];
  }

  if (values.length > 0) {
    let minV = Number.POSITIVE_INFINITY;
    let maxV = Number.NEGATIVE_INFINITY;
    for (const v of values) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const ticks = computeNiceTicks(minV, maxV, 4, false);
    return [ticks[0], ticks[ticks.length - 1]];
  }

  return [0, 100];
}

function classifyQuadrant(
  x: number,
  y: number,
  xSplit: number,
  ySplit: number,
): DcoMatrixQuadrantKey {
  const isRight = x >= xSplit;
  const isTop = y >= ySplit;
  if (isTop && isRight) return "top-right";
  if (isTop && !isRight) return "top-left";
  if (!isTop && isRight) return "bottom-right";
  return "bottom-left";
}

/**
 * Intersecting arrow-tipped 2×2 Strategic Trade-Off Cartography diagram with
 * ONE clipped watercolour focal quadrant (at WCAG-verified `fillOpacity={0.28}`),
 * dedicated bidirectional open-chevron arrow markers (`↑ ↓ ← →`), horizontal
 * axis titles, grouped watercolour item washes + `1.1px #2B2926` contours, and
 * PAVA collision-avoided direct labels with right-edge anchor flipping.
 * Universal RSC + Client component.
 */
export function DcoMatrix2x2({
  items,
  xAxisLabel,
  yAxisLabel,
  xLowLabel,
  xHighLabel,
  yLowLabel,
  yHighLabel,
  quadrants,
  focalQuadrant = "top-right",
  focalTone = "sage",
  xDomain,
  yDomain,
  xSplit,
  ySplit,
  bidirectionalAxes = true,
  showFrame = false,
  allowEmptyItems = false,
  seed = 61,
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
}: DcoMatrix2x2Props) {
  const ids = useWatercolourIds();
  const isPlateWrapped = Boolean(headline?.trim() && provenance?.trim());
  const safeFocalTone = resolveTone(focalTone, "sage");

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

  // Filter strictly finite item coordinates.
  const safeItems = Array.isArray(items) ? items : [];
  const validItems: DcoMatrixItem[] = [];
  const finiteXs: number[] = [];
  const finiteYs: number[] = [];
  let maxSize = 0;

  for (const item of safeItems) {
    if (
      !item ||
      typeof item.x !== "number" ||
      !Number.isFinite(item.x) ||
      typeof item.y !== "number" ||
      !Number.isFinite(item.y)
    ) {
      continue;
    }
    validItems.push(item);
    finiteXs.push(item.x);
    finiteYs.push(item.y);
    if (
      typeof item.size === "number" &&
      Number.isFinite(item.size) &&
      item.size > maxSize
    ) {
      maxSize = item.size;
    }
  }

  if (validItems.length === 0 && !allowEmptyItems) {
    const resolvedEmpty =
      emptyMessage ?? "No verified quadrant observations available.";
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

  // Resolve domains & overflow-free splits clamped inside domain.
  const [xDomMin, xDomMax] = resolveAxisDomain(xDomain, finiteXs);
  const [yDomMin, yDomMax] = resolveAxisDomain(yDomain, finiteYs);

  const rawXSplit =
    typeof xSplit === "number" && Number.isFinite(xSplit)
      ? xSplit
      : xDomMin / 2 + xDomMax / 2;
  const rawYSplit =
    typeof ySplit === "number" && Number.isFinite(ySplit)
      ? ySplit
      : yDomMin / 2 + yDomMax / 2;

  const safeXSplit = Math.min(xDomMax, Math.max(xDomMin, rawXSplit));
  const safeYSplit = Math.min(yDomMax, Math.max(yDomMin, rawYSplit));

  // Canvas & plot geometry.
  const viewWidth = 960;
  const viewHeight = 560;
  const plotLeft = 64;
  const plotRight = 896;
  const plotTop = 48;
  const plotBottom = 506;
  const plotW = plotRight - plotLeft;
  const plotH = plotBottom - plotTop;
  const axisTop = 32;
  const axisBottom = 522;
  const axisLeft = 48;
  const axisRight = 912;

  const mapX = (val: number): number =>
    plotLeft + normaliseLinearRatio(val, xDomMin, xDomMax) * plotW;
  const mapY = (val: number): number =>
    plotBottom - normaliseLinearRatio(val, yDomMin, yDomMax) * plotH;

  // Compute rounded intersection FIRST so axes and focal quadrant share bit-exact pixels.
  const splitX = r1(mapX(safeXSplit));
  const splitY = r1(mapY(safeYSplit));

  const quadrantRects: Record<
    DcoMatrixQuadrantKey,
    { x: number; y: number; width: number; height: number }
  > = {
    "top-left": {
      x: r1(plotLeft),
      y: r1(plotTop),
      width: r1(Math.max(0, splitX - plotLeft)),
      height: r1(Math.max(0, splitY - plotTop)),
    },
    "top-right": {
      x: splitX,
      y: r1(plotTop),
      width: r1(Math.max(0, plotRight - splitX)),
      height: r1(Math.max(0, splitY - plotTop)),
    },
    "bottom-left": {
      x: r1(plotLeft),
      y: splitY,
      width: r1(Math.max(0, splitX - plotLeft)),
      height: r1(Math.max(0, plotBottom - splitY)),
    },
    "bottom-right": {
      x: splitX,
      y: splitY,
      width: r1(Math.max(0, plotRight - splitX)),
      height: r1(Math.max(0, plotBottom - splitY)),
    },
  };

  const validFocalKey =
    focalQuadrant && Object.hasOwn(quadrantRects, focalQuadrant)
      ? focalQuadrant
      : null;
  const focalRect = validFocalKey ? quadrantRects[validFocalKey] : null;
  const renderFocalWash = Boolean(
    validFocalKey &&
      focalRect &&
      focalRect.width >= 0.1 &&
      focalRect.height >= 0.1,
  );

  // Map items & group watercolour marker washes by tone (index-qualified internalKey handles duplicate item IDs safely).
  const hasProportionalSize = maxSize > 0;
  const mappedItems = validItems.map((item, idx) => {
    const internalKey = `${item.id}::${idx}`;
    const cx = mapX(item.x);
    const cy = mapY(item.y);
    const inBounds =
      cx >= plotLeft - 0.5 &&
      cx <= plotRight + 0.5 &&
      cy >= plotTop - 0.5 &&
      cy <= plotBottom + 0.5;
    const quadrant = classifyQuadrant(item.x, item.y, safeXSplit, safeYSplit);
    const tone: WatercolourTone = item.tone
      ? resolveTone(item.tone, "stone")
      : item.focal
        ? safeFocalTone
        : "stone";

    let radius: number;
    if (
      hasProportionalSize &&
      typeof item.size === "number" &&
      Number.isFinite(item.size) &&
      item.size > 0
    ) {
      radius = 4.5 + Math.sqrt(item.size / maxSize) * 11.5;
    } else {
      radius = item.focal ? 6.5 : 5;
    }

    return {
      item,
      internalKey,
      cx,
      cy,
      r: r1(radius),
      inBounds,
      quadrant,
      tone,
    };
  });

  const inBoundsItems = mappedItems.filter((m) => m.inBounds);
  const circleWashesByTone: Record<
    WatercolourTone,
    { key: string; cx: number; cy: number; r: number }[]
  > = {
    sage: [],
    rose: [],
    peach: [],
    slate: [],
    stone: [],
  };

  for (const m of inBoundsItems) {
    if (m.r >= 0.1) {
      circleWashesByTone[m.tone].push({
        key: m.internalKey,
        cx: r1(m.cx),
        cy: r1(m.cy),
        r: m.r,
      });
    }
  }

  // Width-aware right-edge anchor flip + independent left/right PAVA collision avoidance.
  interface LabeledEntry {
    readonly internalKey: string;
    readonly itemId: string;
    readonly text: string;
    readonly cx: number;
    readonly cy: number;
    readonly r: number;
    readonly focal: boolean;
    readonly side: "left" | "right";
    readonly labelX: number;
  }

  const rightSideLabels: LabeledEntry[] = [];
  const leftSideLabels: LabeledEntry[] = [];

  for (const m of inBoundsItems) {
    if (m.item.labeled === false) continue;
    const text = truncateLabel(m.item.label, 24);
    if (text.length === 0) continue;
    const estW = text.length * 6.5 + 8;

    if (m.cx + m.r + 8 + estW <= plotRight - 6) {
      rightSideLabels.push({
        internalKey: m.internalKey,
        itemId: m.item.id,
        text,
        cx: m.cx,
        cy: m.cy,
        r: m.r,
        focal: Boolean(m.item.focal),
        side: "right",
        labelX: Math.min(plotRight - 8, m.cx + m.r + 8),
      });
    } else {
      leftSideLabels.push({
        internalKey: m.internalKey,
        itemId: m.item.id,
        text,
        cx: m.cx,
        cy: m.cy,
        r: m.r,
        focal: Boolean(m.item.focal),
        side: "left",
        labelX: Math.max(plotLeft + 8, m.cx - m.r - 8),
      });
    }
  }

  const hasTopSub = Boolean(
    quadrants["top-left"]?.subtitle?.trim() ||
      quadrants["top-right"]?.subtitle?.trim(),
  );
  const hasBottomSub = Boolean(
    quadrants["bottom-left"]?.subtitle?.trim() ||
      quadrants["bottom-right"]?.subtitle?.trim(),
  );
  const labelMinY = plotTop + (hasTopSub ? 46 : 32);
  const labelMaxY = plotBottom - (hasBottomSub ? 44 : 30);

  const solvedRightY = solveLabelCollisions(
    rightSideLabels.map((l) => ({ id: l.internalKey, y: l.cy })),
    18,
    labelMinY,
    labelMaxY,
  );
  const solvedLeftY = solveLabelCollisions(
    leftSideLabels.map((l) => ({ id: l.internalKey, y: l.cy })),
    18,
    labelMinY,
    labelMaxY,
  );

  const allLaidOutLabels = [
    ...rightSideLabels.map((l) => ({
      ...l,
      labelY: solvedRightY.get(l.internalKey) ?? l.cy,
    })),
    ...leftSideLabels.map((l) => ({
      ...l,
      labelY: solvedLeftY.get(l.internalKey) ?? l.cy,
    })),
  ];

  // Local bidirectional markers (orient="0" matching watercolour.tsx 1:1 — never reuse arrowUp/arrowRight on markerStart!).
  const arrowDownId = `${ids.prefix}-arrow-down`;
  const arrowLeftId = `${ids.prefix}-arrow-left`;
  const plotClipId = ids.clipId("matrix-plot");
  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;

  const clampedTopLabelX = Math.max(plotLeft + 52, Math.min(plotRight - 52, splitX));
  // Keep xHighLabel/xLowLabel strictly clear of quadrant corner titles & yHighLabel/yLowLabel even at ySplit=0 or ySplit=100.
  const xLabelY =
    splitY <= labelMinY + 10
      ? plotTop - 10
      : splitY >= labelMaxY + 10
        ? plotBottom + 16
        : splitY - 10;

  const resolvedAriaTitle =
    ariaTitle ?? headline ?? "Two-by-two strategic quadrant map";
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    `2x2 quadrant matrix mapping ${validItems.length} observations across ${xAxisLabel} and ${yAxisLabel}.`;

  const resolveQuadrantLabelCoords = (
    qKey: DcoMatrixQuadrantKey,
    hasSub: boolean,
  ): { x: number; y: number; subY: number; anchor: "start" | "end" } => {
    switch (qKey) {
      case "top-left":
        return {
          x: plotLeft + 12,
          y: plotTop + 18,
          subY: plotTop + 32,
          anchor: "start",
        };
      case "top-right":
        return {
          x: plotRight - 12,
          y: plotTop + 18,
          subY: plotTop + 32,
          anchor: "end",
        };
      case "bottom-left":
        return {
          x: plotLeft + 12,
          y: hasSub ? plotBottom - 24 : plotBottom - 10,
          subY: plotBottom - 10,
          anchor: "start",
        };
      case "bottom-right":
        return {
          x: plotRight - 12,
          y: hasSub ? plotBottom - 24 : plotBottom - 10,
          subY: plotBottom - 10,
          anchor: "end",
        };
    }
  };

  const svgElement = (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-labelledby={`${titleId} ${descId}`}
      viewBox={`0 0 ${viewWidth} ${viewHeight}`}
      preserveAspectRatio="xMidYMid meet"
      data-matrix-2x2="true"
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

        {bidirectionalAxes ? (
          <>
            <marker
              id={arrowDownId}
              viewBox="0 0 8 8"
              refX={4}
              refY={7.2}
              markerWidth={8}
              markerHeight={8}
              markerUnits="userSpaceOnUse"
              orient="0"
            >
              <path
                d="M 1.3 1.4 L 4.0 7.2 L 6.7 1.4"
                fill="none"
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={1.1}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </marker>

            <marker
              id={arrowLeftId}
              viewBox="0 0 8 8"
              refX={0.8}
              refY={4}
              markerWidth={8}
              markerHeight={8}
              markerUnits="userSpaceOnUse"
              orient="0"
            >
              <path
                d="M 6.6 1.3 L 0.8 4.0 L 6.6 6.7"
                fill="none"
                stroke={DCO_PALETTE.inkContour}
                strokeWidth={1.1}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </marker>
          </>
        ) : null}
      </defs>

      {/* Single focal watercolour quadrant wash (strictly Safari post-r1 zero-area guarded, fillOpacity 0.28 for WCAG AA/AAA) */}
      {renderFocalWash && validFocalKey && focalRect ? (
        <g
          filter={`url(#${ids.filterId(safeFocalTone)})`}
          data-wash-layer="focal-quadrant"
          data-wash-tone={safeFocalTone}
        >
          <rect
            x={focalRect.x}
            y={focalRect.y}
            width={focalRect.width}
            height={focalRect.height}
            fill={TONE_TOKENS[safeFocalTone].wash}
            fillOpacity={0.28}
            stroke="none"
            data-focal-quadrant={validFocalKey}
          />
        </g>
      ) : null}

      {/* Optional quiet dotted outer frame */}
      {showFrame ? (
        <rect
          x={r1(plotLeft)}
          y={r1(plotTop)}
          width={r1(plotW)}
          height={r1(plotH)}
          fill="none"
          stroke={DCO_PALETTE.gridline}
          strokeWidth={0.8}
          strokeDasharray="2 3"
        />
      ) : null}

      {/* Intersecting arrow-tipped #2B2926 1px axes */}
      <g data-axes="true">
        <line
          x1={splitX}
          y1={r1(bidirectionalAxes ? axisBottom : plotBottom)}
          x2={splitX}
          y2={r1(axisTop)}
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1}
          markerEnd={`url(#${ids.arrowUpId})`}
          markerStart={bidirectionalAxes ? `url(#${arrowDownId})` : undefined}
          data-axis-vertical="true"
        />
        <line
          x1={r1(bidirectionalAxes ? axisLeft : plotLeft)}
          y1={splitY}
          x2={r1(axisRight)}
          y2={splitY}
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1}
          markerEnd={`url(#${ids.arrowRightId})`}
          markerStart={bidirectionalAxes ? `url(#${arrowLeftId})` : undefined}
          data-axis-horizontal="true"
        />

        {/* Horizontal axis labels (never rotated 90 degrees) */}
        <text
          x={r1(clampedTopLabelX)}
          y={18}
          textAnchor="middle"
          fontFamily={DCO_SVG_FONT_FAMILY}
          fontSize={12.5}
          fontWeight={600}
          fill={DCO_PALETTE.inkPrimary}
        >
          {yHighLabel ?? yAxisLabel}
        </text>

        {yLowLabel ? (
          <text
            x={r1(clampedTopLabelX)}
            y={r1(viewHeight - 12)}
            textAnchor="middle"
            fontFamily={DCO_SVG_FONT_FAMILY}
            fontSize={12}
            fontStyle="italic"
            fill={DCO_PALETTE.inkQuiet}
          >
            {yLowLabel}
          </text>
        ) : null}

        <text
          x={r1(axisRight - 2)}
          y={r1(xLabelY)}
          textAnchor="end"
          fontFamily={DCO_SVG_FONT_FAMILY}
          fontSize={12.5}
          fontWeight={600}
          fill={DCO_PALETTE.inkPrimary}
        >
          {xHighLabel ?? xAxisLabel}
        </text>

        {xLowLabel ? (
          <text
            x={r1(axisLeft + 2)}
            y={r1(xLabelY)}
            textAnchor="start"
            fontFamily={DCO_SVG_FONT_FAMILY}
            fontSize={12}
            fontStyle="italic"
            fill={DCO_PALETTE.inkQuiet}
          >
            {xLowLabel}
          </text>
        ) : null}
      </g>

      {/* Italic EB Garamond quadrant corner labels */}
      <g data-quadrant-labels="true">
        {QUADRANT_KEYS.map((qKey) => {
          const meta = quadrants[qKey];
          if (!meta) return null;
          const subText = meta.subtitle?.trim() || "";
          const coords = resolveQuadrantLabelCoords(qKey, subText.length > 0);
          const isFocal = qKey === validFocalKey;
          return (
            <g
              key={qKey}
              data-quadrant={qKey}
              data-focal-quadrant-label={isFocal ? "true" : "false"}
            >
              <text
                x={r1(coords.x)}
                y={r1(coords.y)}
                textAnchor={coords.anchor}
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={isFocal ? 12.5 : 12}
                fontWeight={isFocal ? 600 : 400}
                fontStyle="italic"
                fill={
                  isFocal
                    ? TONE_TOKENS[safeFocalTone].ink
                    : DCO_PALETTE.inkQuiet
                }
              >
                {meta.title}
              </text>
              {subText.length > 0 ? (
                <text
                  x={r1(coords.x)}
                  y={r1(coords.subY)}
                  textAnchor={coords.anchor}
                  fontFamily={DCO_SVG_FONT_FAMILY}
                  fontSize={10.5}
                  fontStyle="italic"
                  fill={DCO_PALETTE.inkQuiet}
                >
                  {truncateLabel(subText, 34)}
                </text>
              ) : null}
            </g>
          );
        })}
      </g>

      {/* Pass 1: Grouped watercolour item marker washes (stone peers beneath focal tones) */}
      <g clipPath={`url(#${plotClipId})`} data-wash-layer="items">
        {MATRIX_DRAW_ORDER.map((tone) => {
          const list = circleWashesByTone[tone];
          if (list.length === 0) return null;
          return (
            <g
              key={`matrix-wash-${tone}`}
              filter={`url(#${ids.filterId(tone)})`}
              data-wash-tone={tone}
            >
              {list.map((c) => (
                <circle
                  key={`mw-${c.key}`}
                  cx={c.cx}
                  cy={c.cy}
                  r={c.r}
                  fill={TONE_TOKENS[tone].wash}
                  fillOpacity={tone === "stone" ? 0.72 : 0.88}
                  stroke="none"
                />
              ))}
            </g>
          );
        })}
      </g>

      {/* Pass 2: Unfiltered crisp 1.1px #2B2926 item contours on top */}
      <g clipPath={`url(#${plotClipId})`} data-contour-layer="true">
        {inBoundsItems.map((m) => (
          <circle
            key={`mc-${m.internalKey}`}
            cx={r1(m.cx)}
            cy={r1(m.cy)}
            r={m.r}
            fill="none"
            stroke={DCO_PALETTE.inkContour}
            strokeWidth={1.1}
            data-matrix-item={m.item.id}
            data-item-quadrant={m.quadrant}
            data-item-tone={m.tone}
          />
        ))}
      </g>

      {/* PAVA collision-avoided direct item labels + perimeter-anchored #2B2926 leaders */}
      <g data-matrix-labels="true">
        {allLaidOutLabels.map((lbl) => {
          const needsLeader = Math.abs(lbl.labelY - lbl.cy) > 2;
          const anchor: "start" | "end" =
            lbl.side === "right" ? "start" : "end";
          const leaderStartX =
            lbl.side === "right" ? lbl.cx + lbl.r : lbl.cx - lbl.r;
          return (
            <g key={`mlbl-${lbl.internalKey}`} data-matrix-label={lbl.itemId}>
              {needsLeader ? (
                <line
                  x1={r1(leaderStartX)}
                  y1={r1(lbl.cy)}
                  x2={r1(lbl.side === "right" ? lbl.labelX - 3 : lbl.labelX + 3)}
                  y2={r1(lbl.labelY)}
                  stroke={DCO_PALETTE.inkContour}
                  strokeWidth={0.85}
                />
              ) : null}
              <text
                x={r1(lbl.labelX)}
                y={r1(lbl.labelY)}
                textAnchor={anchor}
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12}
                fontWeight={lbl.focal ? 600 : 400}
                fill={DCO_PALETTE.inkPrimary}
              >
                {lbl.text}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );

  return wrapPlateIfNeeded(svgElement);
}
