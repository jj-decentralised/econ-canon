import type { ReactNode } from "react";
import {
  formatNumber,
  formatPercent,
  formatSignedNumber,
  formatSignedPercent,
  formatWithUnit,
} from "@/lib/format";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import {
  DCO_PALETTE,
  DCO_SVG_FONT_FAMILY,
  DCO_SVG_NUMERIC_STYLE,
  TONE_TOKENS,
  WATERCOLOUR_TONES,
  WatercolourDefs,
  computeNiceTicks,
  normaliseLinearRatio,
  r1,
  solveLabelCollisions,
  truncateLabel,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export interface DcoSlopegraphItem {
  readonly id: string;
  readonly label: string;
  readonly startValue: number;
  readonly endValue: number;
  readonly tone?: WatercolourTone;
  readonly focal?: boolean;
  readonly subtitle?: string;
}

export interface DcoSlopegraphProps extends DcoPlateMetaProps {
  readonly items: readonly DcoSlopegraphItem[];
  readonly startPeriodLabel: string;
  readonly endPeriodLabel: string;
  readonly unit?: string;
  readonly isPercent?: boolean;
  readonly decimals?: number;
  readonly showDelta?: boolean;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

/**
 * Deterministic 2-period DCO slopegraph comparing original vs modern estimates
 * across two vertical spines with independent PAVA label collision avoidance on
 * both left and right edges, grouped watercolour endpoints + unfiltered 1.1px
 * `#2B2926` contours, and true Unicode minus formatting. Universal RSC + Client.
 */
export function DcoSlopegraph({
  items,
  startPeriodLabel,
  endPeriodLabel,
  unit,
  isPercent = false,
  decimals,
  showDelta = true,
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
}: DcoSlopegraphProps) {
  const ids = useWatercolourIds();
  const isPlateWrapped = Boolean(headline && provenance);
  const resolvedAriaTitle =
    ariaTitle ??
    headline ??
    `Slopegraph comparing ${startPeriodLabel} and ${endPeriodLabel}`;
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    `Two-period slopegraph comparing ${items.length} observations between ${startPeriodLabel} and ${endPeriodLabel}.`;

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

  const validItems = items.filter(
    (item) =>
      typeof item.startValue === "number" &&
      Number.isFinite(item.startValue) &&
      typeof item.endValue === "number" &&
      Number.isFinite(item.endValue),
  );

  if (validItems.length === 0) {
    const msg =
      emptyMessage ?? "No verified two-period observations available.";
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
  }

  const allValues: number[] = [];
  for (const item of validItems) {
    allValues.push(item.startValue, item.endValue);
  }
  const minVal = Math.min(...allValues);
  const maxVal = Math.max(...allValues);
  const ticks = computeNiceTicks(minVal, maxVal, 5, false);
  const domainMin = ticks[0];
  const domainMax = ticks[ticks.length - 1];

  const viewWidth = 960;
  const viewHeight = Math.max(360, 112 + validItems.length * 38);
  const xLeft = 264;
  const xRight = 684;
  const plotTop = 58;
  const plotBottom = viewHeight - 30;
  const plotH = plotBottom - plotTop;

  const yScale = (v: number): number =>
    plotBottom - normaliseLinearRatio(v, domainMin, domainMax) * plotH;

  const isPercentMode = isPercent || unit?.trim() === "%";
  const resolvedDecimals =
    typeof decimals === "number" && Number.isFinite(decimals)
      ? Math.max(0, Math.trunc(decimals))
      : 1;

  const formatValue = (v: number): string => {
    if (isPercentMode) {
      return formatPercent(v, { decimals: resolvedDecimals });
    }
    if (unit && unit.trim().length > 0) {
      return formatWithUnit(v, unit, { decimals: resolvedDecimals });
    }
    return formatNumber(v, { decimals: resolvedDecimals });
  };

  const formatDelta = (delta: number): string => {
    if (isPercentMode) {
      return formatSignedPercent(delta, { decimals: resolvedDecimals });
    }
    return formatSignedNumber(delta, { decimals: resolvedDecimals });
  };

  // Independent PAVA collision solving on left AND right label columns.
  const leftSolved = solveLabelCollisions(
    validItems.map((item) => ({ id: item.id, y: yScale(item.startValue) })),
    20,
    plotTop + 8,
    plotBottom - 8,
  );
  const rightSolved = solveLabelCollisions(
    validItems.map((item) => ({ id: item.id, y: yScale(item.endValue) })),
    20,
    plotTop + 8,
    plotBottom - 8,
  );

  // Order stone peers first so focal semantic slopes sit cleanly on top.
  const orderedModels = validItems
    .map((item, idx) => {
      const tone: WatercolourTone = item.tone ?? "stone";
      const isFocal = item.focal ?? tone !== "stone";
      const y1 = yScale(item.startValue);
      const y2 = yScale(item.endValue);
      const leftLabelY = leftSolved.get(item.id) ?? y1;
      const rightLabelY = rightSolved.get(item.id) ?? y2;
      const radius = isFocal ? 5.2 : 4.2;
      return {
        item,
        idx,
        tone,
        isFocal,
        y1,
        y2,
        leftLabelY,
        rightLabelY,
        radius,
      };
    })
    .toSorted((a, b) => {
      if (a.isFocal !== b.isFocal) {
        return a.isFocal ? 1 : -1;
      }
      return a.idx - b.idx;
    });

  const dotsByTone = new Map<
    WatercolourTone,
    { key: string; cx: number; cy: number; r: number }[]
  >();
  for (const m of orderedModels) {
    const list = dotsByTone.get(m.tone) ?? [];
    list.push(
      { key: `${m.item.id}-l`, cx: xLeft, cy: m.y1, r: m.radius },
      { key: `${m.item.id}-r`, cx: xRight, cy: m.y2, r: m.radius },
    );
    dotsByTone.set(m.tone, list);
  }

  const zeroInside = domainMin < 0 && domainMax > 0;
  const zeroY = zeroInside ? yScale(0) : null;
  const titleId = `${ids.prefix}-title`;
  const descId = `${ids.prefix}-desc`;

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

      {/* Period column headings & vertical spines */}
      <g data-period-spines="true">
        <text
          x={r1(xLeft)}
          y={28}
          textAnchor="middle"
          fontFamily={DCO_SVG_FONT_FAMILY}
          fontSize={14}
          fontWeight={600}
          fill={DCO_PALETTE.inkPrimary}
        >
          {startPeriodLabel}
        </text>
        <text
          x={r1(xRight)}
          y={28}
          textAnchor="middle"
          fontFamily={DCO_SVG_FONT_FAMILY}
          fontSize={14}
          fontWeight={600}
          fill={DCO_PALETTE.inkPrimary}
        >
          {endPeriodLabel}
        </text>
        {unit ? (
          <text
            x={r1((xLeft + xRight) / 2)}
            y={28}
            textAnchor="middle"
            fontFamily={DCO_SVG_FONT_FAMILY}
            fontSize={12}
            fontStyle="italic"
            fill={DCO_PALETTE.inkQuiet}
          >
            {unit}
          </text>
        ) : null}

        <line
          x1={r1(xLeft)}
          y1={r1(plotTop - 10)}
          x2={r1(xLeft)}
          y2={r1(plotBottom + 6)}
          stroke={DCO_PALETTE.gridline}
          strokeWidth={1.1}
        />
        <line
          x1={r1(xRight)}
          y1={r1(plotTop - 10)}
          x2={r1(xRight)}
          y2={r1(plotBottom + 6)}
          stroke={DCO_PALETTE.gridline}
          strokeWidth={1.1}
        />
      </g>

      {/* Optional zero reference hairline when spanning negative and positive */}
      {zeroY !== null ? (
        <g data-zero-reference="true">
          <line
            x1={r1(xLeft - 10)}
            y1={r1(zeroY)}
            x2={r1(xRight + 10)}
            y2={r1(zeroY)}
            stroke={DCO_PALETTE.controlBorder}
            strokeWidth={0.9}
            strokeDasharray="2 3"
            data-zero-baseline="true"
          />
          <text
            x={r1((xLeft + xRight) / 2)}
            y={r1(zeroY - 5)}
            textAnchor="middle"
            fontFamily={DCO_SVG_FONT_FAMILY}
            fontSize={11}
            fontStyle="italic"
            fill={DCO_PALETTE.inkQuiet}
            style={DCO_SVG_NUMERIC_STYLE}
          >
            0
          </text>
        </g>
      ) : null}

      {/* Connecting slope lines */}
      <g data-slopes="true">
        {orderedModels.map((m) => (
          <line
            key={`slope-${m.item.id}`}
            x1={r1(xLeft)}
            y1={r1(m.y1)}
            x2={r1(xRight)}
            y2={r1(m.y2)}
            stroke={
              m.tone === "stone" && !m.isFocal
                ? DCO_PALETTE.inkSubtitle
                : TONE_TOKENS[m.tone].ink
            }
            strokeWidth={m.isFocal ? 2.3 : 1.45}
            strokeLinecap="round"
            data-slope-id={m.item.id}
          />
        ))}
      </g>

      {/* Pass 1: Grouped watercolour endpoint washes (max 5 filtered groups) */}
      {WATERCOLOUR_TONES.map((tone) => {
        const dots = dotsByTone.get(tone);
        if (!dots || dots.length === 0) return null;
        return (
          <g
            key={`wash-${tone}`}
            filter={`url(#${ids.filterId(tone)})`}
            data-wash-tone={tone}
          >
            {dots.map((d) => (
              <circle
                key={`fill-${d.key}`}
                cx={r1(d.cx)}
                cy={r1(d.cy)}
                r={r1(d.r)}
                fill={TONE_TOKENS[tone].wash}
                stroke="none"
              />
            ))}
          </g>
        );
      })}

      {/* Pass 2: Unfiltered crisp 1.1px #2B2926 endpoint contours */}
      <g data-contour-layer="true">
        {orderedModels.map((m) => (
          <g key={`contours-${m.item.id}`}>
            <circle
              cx={r1(xLeft)}
              cy={r1(m.y1)}
              r={r1(m.radius)}
              fill="none"
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1.1}
            />
            <circle
              cx={r1(xRight)}
              cy={r1(m.y2)}
              r={r1(m.radius)}
              fill="none"
              stroke={DCO_PALETTE.inkContour}
              strokeWidth={1.1}
            />
          </g>
        ))}
      </g>

      {/* Left & right collision-avoided labels with elbow leaders */}
      <g data-slope-labels="true">
        {orderedModels.map((m) => {
          const leftNeedsLeader = Math.abs(m.leftLabelY - m.y1) > 2;
          const rightNeedsLeader = Math.abs(m.rightLabelY - m.y2) > 2;
          const labelInk = m.isFocal
            ? DCO_PALETTE.inkPrimary
            : DCO_PALETTE.inkQuiet;
          const valueInk = m.isFocal
            ? TONE_TOKENS[m.tone].ink
            : DCO_PALETTE.inkQuiet;
          const delta = m.item.endValue - m.item.startValue;

          return (
            <g key={`lbl-${m.item.id}`}>
              {leftNeedsLeader ? (
                <path
                  d={`M ${r1(xLeft - m.radius - 2)} ${r1(m.y1)} L ${r1(xLeft - 14)} ${r1(m.leftLabelY)} L ${r1(xLeft - 20)} ${r1(m.leftLabelY)}`}
                  fill="none"
                  stroke={DCO_PALETTE.controlBorder}
                  strokeWidth={0.85}
                />
              ) : null}
              <text
                x={r1(xLeft - 24)}
                y={r1(m.leftLabelY)}
                textAnchor="end"
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontWeight={m.isFocal ? 600 : 400}
                fill={labelInk}
                style={DCO_SVG_NUMERIC_STYLE}
                data-slope-label="left"
                data-item-id={m.item.id}
              >
                {`${truncateLabel(m.item.label, 22)}  `}
                <tspan fill={valueInk}>{formatValue(m.item.startValue)}</tspan>
              </text>

              {rightNeedsLeader ? (
                <path
                  d={`M ${r1(xRight + m.radius + 2)} ${r1(m.y2)} L ${r1(xRight + 14)} ${r1(m.rightLabelY)} L ${r1(xRight + 20)} ${r1(m.rightLabelY)}`}
                  fill="none"
                  stroke={DCO_PALETTE.controlBorder}
                  strokeWidth={0.85}
                />
              ) : null}
              <text
                x={r1(xRight + 24)}
                y={r1(m.rightLabelY)}
                textAnchor="start"
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontWeight={m.isFocal ? 600 : 400}
                fill={valueInk}
                style={DCO_SVG_NUMERIC_STYLE}
                data-slope-label="right"
                data-item-id={m.item.id}
              >
                {formatValue(m.item.endValue)}
                {showDelta ? (
                  <tspan
                    fontWeight={400}
                    fill={DCO_PALETTE.inkQuiet}
                  >{` (${formatDelta(delta)})`}</tspan>
                ) : null}
              </text>
            </g>
          );
        })}
      </g>
    </svg>,
  );
}
