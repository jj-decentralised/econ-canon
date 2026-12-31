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
  truncateLabel,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export interface DcoLollipopItem {
  readonly id: string;
  readonly label: string;
  readonly value: number;
  readonly tone?: WatercolourTone;
  readonly focal?: boolean;
  readonly subtitle?: string;
}

export interface DcoLollipopChartProps extends DcoPlateMetaProps {
  readonly items: readonly DcoLollipopItem[];
  readonly unit?: string;
  readonly isPercent?: boolean;
  readonly signed?: boolean;
  readonly decimals?: number;
  readonly negativePoleLabel?: string;
  readonly positivePoleLabel?: string;
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

/**
 * Deterministic diverging DCO lollipop chart anchored strictly on an explicit
 * `#2B2926` zero baseline with dedicated negative-value gutter protection,
 * grouped watercolour heads + unfiltered 1.1px ink contours, and explicit
 * `+` / true Unicode minus (`−`) polarity labels. Universal RSC + Client.
 */
export function DcoLollipopChart({
  items,
  unit,
  isPercent = false,
  signed = true,
  decimals,
  negativePoleLabel,
  positivePoleLabel,
  seed = 59,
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
}: DcoLollipopChartProps) {
  const ids = useWatercolourIds();
  const isPlateWrapped = Boolean(headline && provenance);
  const resolvedAriaTitle =
    ariaTitle ?? headline ?? "Diverging lollipop chart";
  const resolvedAriaDesc =
    ariaDescription ??
    (typeof subtitle === "string" ? subtitle : undefined) ??
    `Zero-anchored diverging lollipop chart across ${items.length} observations.`;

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
    (item) => typeof item.value === "number" && Number.isFinite(item.value),
  );

  if (validItems.length === 0) {
    const msg =
      emptyMessage ?? "No verified polarity observations available.";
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

  const values = validItems.map((i) => i.value);
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);

  // Strict zero baseline enforcement.
  const ticks = computeNiceTicks(minVal, maxVal, 5, true);
  const domainMin = ticks[0];
  const domainMax = ticks[ticks.length - 1];

  const viewWidth = 960;
  const rowStep = 36;
  const hasNegative = minVal < 0;
  const hasPoleHeaders = Boolean(negativePoleLabel || positivePoleLabel);
  const categoryRight = 212;
  const negValueGutter = hasNegative ? 76 : 16;
  const plotLeft = categoryRight + negValueGutter;
  const plotRight = 852;
  const plotTop = hasPoleHeaders ? 44 : 24;
  const plotBottom = plotTop + validItems.length * rowStep;
  const viewHeight = Math.max(190, plotBottom + 34);
  const plotW = plotRight - plotLeft;

  const xScale = (v: number): number =>
    plotLeft + normaliseLinearRatio(v, domainMin, domainMax) * plotW;
  const zeroX = xScale(0);

  const isPercentMode = isPercent || unit?.trim() === "%";
  const formatValue = (v: number): string => {
    const dec =
      typeof decimals === "number" && Number.isFinite(decimals)
        ? Math.max(0, Math.trunc(decimals))
        : Math.abs(v - Math.round(v)) < 1e-6
          ? 0
          : 1;

    if (isPercentMode) {
      return signed
        ? formatSignedPercent(v, { decimals: dec })
        : formatPercent(v, { decimals: dec });
    }
    if (unit && unit.trim().length > 0) {
      return formatWithUnit(v, unit, { signed, decimals: dec });
    }
    return signed
      ? formatSignedNumber(v, { decimals: dec })
      : formatNumber(v, { decimals: dec });
  };

  const models = validItems.map((item, idx) => {
    const cy = plotTop + idx * rowStep + rowStep / 2;
    const dotX = xScale(item.value);
    const tone: WatercolourTone = item.tone ?? "stone";
    const isFocal = item.focal ?? tone !== "stone";
    const radius = isFocal ? 6.6 : 5.6;
    return {
      item,
      cy,
      dotX,
      tone,
      isFocal,
      radius,
    };
  });

  const dotsByTone = new Map<WatercolourTone, typeof models>();
  for (const m of models) {
    const list = dotsByTone.get(m.tone) ?? [];
    list.push(m);
    dotsByTone.set(m.tone, list);
  }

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

      {/* Optional italic polarity labels above zero baseline */}
      {hasPoleHeaders ? (
        <g data-pole-labels="true">
          {negativePoleLabel ? (
            <text
              x={r1(Math.max(plotLeft, zeroX - 10))}
              y={22}
              textAnchor="end"
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12}
              fontStyle="italic"
              fill={DCO_PALETTE.inkQuiet}
            >
              {negativePoleLabel}
            </text>
          ) : null}
          {positivePoleLabel ? (
            <text
              x={r1(Math.min(plotRight, zeroX + 10))}
              y={22}
              textAnchor="start"
              fontFamily={DCO_SVG_FONT_FAMILY}
              fontSize={12}
              fontStyle="italic"
              fill={DCO_PALETTE.inkQuiet}
            >
              {positivePoleLabel}
            </text>
          ) : null}
        </g>
      ) : null}

      {/* Quiet horizontal row guide hairlines */}
      <g data-row-guides="true">
        {models.map((m) => (
          <line
            key={`guide-${m.item.id}`}
            x1={r1(categoryRight)}
            y1={r1(m.cy)}
            x2={r1(plotRight)}
            y2={r1(m.cy)}
            stroke={DCO_PALETTE.stoneSoft}
            strokeWidth={0.8}
          />
        ))}
      </g>

      {/* Explicit zero baseline */}
      <g data-zero-axis="true">
        <line
          x1={r1(zeroX)}
          y1={r1(plotTop - 6)}
          x2={r1(zeroX)}
          y2={r1(plotBottom + 4)}
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1.25}
          data-zero-baseline="true"
          data-baseline="zero"
        />
        <text
          x={r1(zeroX)}
          y={r1(plotBottom + 20)}
          textAnchor="middle"
          fontFamily={DCO_SVG_FONT_FAMILY}
          fontSize={12}
          fill={DCO_PALETTE.inkQuiet}
          style={DCO_SVG_NUMERIC_STYLE}
        >
          0
        </text>
      </g>

      {/* Crisp stems */}
      <g data-stems="true">
        {models.map((m) => (
          <line
            key={`stem-${m.item.id}`}
            x1={r1(zeroX)}
            y1={r1(m.cy)}
            x2={r1(m.dotX)}
            y2={r1(m.cy)}
            stroke={
              m.tone === "stone"
                ? DCO_PALETTE.inkQuiet
                : TONE_TOKENS[m.tone].ink
            }
            strokeWidth={m.isFocal ? 2.1 : 1.6}
            strokeLinecap="round"
            data-stem-id={m.item.id}
          />
        ))}
      </g>

      {/* Pass 1: Grouped watercolour heads (max 5 filtered groups) */}
      {WATERCOLOUR_TONES.map((tone) => {
        const group = dotsByTone.get(tone);
        if (!group || group.length === 0) return null;
        return (
          <g
            key={`wash-${tone}`}
            filter={`url(#${ids.filterId(tone)})`}
            data-wash-tone={tone}
          >
            {group.map((m) => (
              <circle
                key={`head-${m.item.id}`}
                cx={r1(m.dotX)}
                cy={r1(m.cy)}
                r={r1(m.radius)}
                fill={TONE_TOKENS[tone].wash}
                stroke="none"
              />
            ))}
          </g>
        );
      })}

      {/* Pass 2: Unfiltered crisp 1.1px #2B2926 contours */}
      <g data-contour-layer="true">
        {models.map((m) => (
          <circle
            key={`contour-${m.item.id}`}
            cx={r1(m.dotX)}
            cy={r1(m.cy)}
            r={r1(m.radius)}
            fill="none"
            stroke={DCO_PALETTE.inkContour}
            strokeWidth={1.1}
            data-lollipop-id={m.item.id}
            data-lollipop-value={m.item.value}
          />
        ))}
      </g>

      {/* Category labels & direct signed polarity values */}
      <g data-labels="true">
        {models.map((m) => {
          const isNeg = m.item.value < 0;
          const labelX = isNeg
            ? m.dotX - m.radius - 8
            : m.dotX + m.radius + 8;
          const textAnchor = isNeg ? "end" : "start";
          const formatted = formatValue(m.item.value);

          return (
            <g key={`lbl-${m.item.id}`}>
              <text
                x={r1(categoryRight - 10)}
                y={r1(m.cy)}
                textAnchor="end"
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={13}
                fontWeight={m.isFocal ? 600 : 400}
                fill={DCO_PALETTE.inkPrimary}
              >
                {truncateLabel(m.item.label, 28)}
              </text>
              <text
                x={r1(labelX)}
                y={r1(m.cy)}
                textAnchor={textAnchor}
                dominantBaseline="middle"
                fontFamily={DCO_SVG_FONT_FAMILY}
                fontSize={12.5}
                fontWeight={600}
                fill={
                  m.tone === "stone"
                    ? DCO_PALETTE.inkPrimary
                    : TONE_TOKENS[m.tone].ink
                }
                style={DCO_SVG_NUMERIC_STYLE}
                data-lollipop-label={m.item.id}
              >
                {formatted}
              </text>
            </g>
          );
        })}
      </g>
    </svg>,
  );
}
