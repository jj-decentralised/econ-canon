import { Fragment, type ReactNode } from "react";
import type { EvolutionRegime } from "@/lib/types";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import {
  DCO_PALETTE,
  TONE_TOKENS,
  WatercolourDefs,
  useWatercolourIds,
  type WatercolourTone,
} from "./watercolour";

export interface DcoCardStripDetail {
  readonly label: string;
  readonly value: string;
}

export interface DcoCardStripMetric {
  readonly label: string;
  readonly value: string;
}

export interface DcoCardStripStage {
  readonly id: string;
  /** Optional explicit step override (e.g. "I", "A"). Auto-numbers "01".."05" when omitted. */
  readonly number?: string;
  /** Alias for `number`. */
  readonly step?: string;
  /** Optional tracked uppercase eyebrow rendered inside header wash in AAA `#16130E`. */
  readonly eyebrow?: string;
  readonly title: string;
  readonly subtitle?: string;
  readonly summary?: string;
  /** Alias for `summary`. */
  readonly description?: string;
  readonly details?: readonly DcoCardStripDetail[];
  readonly bullets?: readonly string[];
  readonly metric?: DcoCardStripMetric;
  readonly footnote?: string;
  readonly badge?: ReactNode;
  readonly footer?: ReactNode;
  /** Header watercolour wash tone. Default: "sage" when focal, else "stone". */
  readonly tone?: WatercolourTone;
  readonly focal?: boolean;
}

export interface DcoCardStripProps extends DcoPlateMetaProps {
  readonly stages: readonly DcoCardStripStage[];
  /** Render crisp `#2B2926` directional arrow connectors between cards. Default: true */
  readonly showConnectors?: boolean;
  /** Starting integer for auto zero-padded stage numbers. Default: 1 */
  readonly startNumber?: number;
  /** Skip `<DcoPlate>` wrapper even when headline and provenance are supplied. Default: false */
  readonly frameless?: boolean;
  /** Optional explicit heading tag for card titles; derived automatically from `headingAs` when omitted. */
  readonly cardHeadingAs?: "h3" | "h4" | "h5";
  readonly seed?: number;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

function resolveTone(
  tone: WatercolourTone | undefined,
  focal: boolean | undefined,
): WatercolourTone {
  if (tone && Object.hasOwn(TONE_TOKENS, tone)) {
    return tone;
  }
  return focal ? "sage" : "stone";
}

function isNonNullObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Pure defensive adapter mapping `EvolutionData['regimes']` into a numbered
 * Oct 2026 DCO watercolour era card strip.
 */
export function regimesToCardStripStages(
  regimes: readonly EvolutionRegime[],
  focalRegimeId?: EvolutionRegime["id"],
): DcoCardStripStage[] {
  const safeRegimes = Array.isArray(regimes) ? regimes : [];
  return safeRegimes
    .filter((r): r is EvolutionRegime => isNonNullObject(r))
    .map((regime) => {
      const isFocal = focalRegimeId ? regime.id === focalRegimeId : false;
      const details: DcoCardStripDetail[] = Array.isArray(regime.key_stats)
        ? regime.key_stats
            .filter(
              (s): s is EvolutionRegime["key_stats"][number] =>
                isNonNullObject(s),
            )
            .map((s) => ({
              label: s.label,
              value: s.unit ? `${s.value}\u00A0${s.unit}` : s.value,
            }))
        : [];
      return {
        id: regime.id,
        eyebrow: regime.years,
        title: regime.label,
        summary: regime.editorial_thesis,
        details: details.length > 0 ? details : undefined,
        tone: isFocal ? "sage" : "stone",
        focal: isFocal,
      };
    });
}

interface CardStageHeaderProps {
  readonly displayNumber: string;
  readonly eyebrow?: string;
  readonly tone: WatercolourTone;
  readonly seed: number;
}

/**
 * Self-contained card header wash component calling `useWatercolourIds()`
 * unconditionally so every card SVG carries its own Safari-safe local `<defs>`
 * with globally unique `<filter>` and `<clipPath>` IDs across sibling cards
 * and sibling strips.
 */
function CardStageHeader({
  displayNumber,
  eyebrow,
  tone,
  seed,
}: CardStageHeaderProps) {
  const ids = useWatercolourIds();
  const clipId = ids.clipId("header-wash");

  return (
    <header className="relative flex min-h-[60px] items-center overflow-hidden border-b border-dco-ink-contour px-3.5 py-2.5">
      <svg
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 240 68"
        preserveAspectRatio="none"
        className="pointer-events-none absolute inset-0 h-full w-full"
      >
        <WatercolourDefs ids={ids} seed={seed} tones={[tone]} />
        <defs>
          <clipPath id={clipId}>
            <rect x={0} y={0} width={240} height={68} />
          </clipPath>
        </defs>
        <g
          clipPath={`url(#${clipId})`}
          filter={`url(#${ids.filterId(tone)})`}
          data-wash-tone={tone}
        >
          <rect
            x={0}
            y={0}
            width={240}
            height={68}
            fill={TONE_TOKENS[tone].wash}
            stroke="none"
          />
        </g>
      </svg>

      {/* Foreground numeral & optional eyebrow strictly in #16130E (AAA across all 5 washes) */}
      <div className="relative z-10 flex w-full items-center justify-between gap-2">
        <span
          data-card-number={displayNumber}
          data-stage-number={displayNumber}
          className="dco-num shrink-0 font-serif text-[2rem] font-semibold leading-none tracking-[-0.02em] text-dco-ink-primary"
        >
          {displayNumber}
        </span>
        {eyebrow ? (
          <span className="text-right font-serif text-[0.75rem] font-semibold uppercase leading-[1.2] tracking-[0.12em] text-dco-ink-primary">
            {eyebrow}
          </span>
        ) : null}
      </div>
    </header>
  );
}

function CardConnector({ verticalOnly = false }: { readonly verticalOnly?: boolean }) {
  return (
    <div
      aria-hidden="true"
      data-card-connector="true"
      data-stage-connector="true"
      className={
        verticalOnly
          ? "flex shrink-0 items-center justify-center py-2.5"
          : "flex shrink-0 items-center justify-center py-2 lg:px-2 lg:py-0"
      }
    >
      {!verticalOnly ? (
        <svg
          xmlns="http://www.w3.org/2000/svg"
          aria-hidden="true"
          focusable="false"
          viewBox="0 0 24 16"
          width={24}
          height={16}
          className="hidden lg:block"
        >
          <path
            d="M 1.0 8.0 L 21.5 8.0 M 15.8 3.2 L 21.5 8.0 L 15.8 12.8"
            fill="none"
            stroke={DCO_PALETTE.inkContour}
            strokeWidth={1.2}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      ) : null}
      <svg
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 16 24"
        width={16}
        height={24}
        className={verticalOnly ? "block" : "block lg:hidden"}
      >
        <path
          d="M 8.0 1.0 L 8.0 21.5 M 3.2 15.8 L 8.0 21.5 L 12.8 15.8"
          fill="none"
          stroke={DCO_PALETTE.inkContour}
          strokeWidth={1.2}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </div>
  );
}

/**
 * Numbered Oct 2026 DCO watercolour pipeline, rubric, and era card strip
 * (`01`..`05`, scaling cleanly to `1..8` stages) with clipped per-card
 * `<feTurbulence>` header washes, crisp `1px #2B2926` outlines, directional
 * `#2B2926` arrow connectors, AAA `#16130E` wash typography, and zero elevation.
 * Universal RSC + Client component.
 */
export function DcoCardStrip({
  stages,
  showConnectors = true,
  startNumber = 1,
  frameless = false,
  cardHeadingAs,
  seed = 53,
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
  headingAs,
}: DcoCardStripProps) {
  const isPlateWrapped =
    !frameless && Boolean(headline?.trim() && provenance?.trim());
  const plateHeadingAs = headingAs ?? "h3";
  const CardHeadingTag: "h3" | "h4" | "h5" = cardHeadingAs
    ? cardHeadingAs
    : isPlateWrapped
      ? plateHeadingAs === "h2"
        ? "h3"
        : plateHeadingAs === "h4"
          ? "h5"
          : plateHeadingAs === "p"
            ? "h3"
            : "h4"
      : headingAs === "h3"
        ? "h4"
        : headingAs === "h4"
          ? "h5"
          : "h3";
  const safeStages = Array.isArray(stages) ? stages : [];
  const safeStart =
    typeof startNumber === "number" && Number.isFinite(startNumber)
      ? Math.max(1, Math.trunc(startNumber))
      : 1;
  const safeSeed =
    typeof seed === "number" && Number.isFinite(seed) ? Math.trunc(seed) : 53;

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
          headingAs={plateHeadingAs}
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

  if (safeStages.length === 0) {
    const resolvedEmpty =
      emptyMessage ?? "No verified process stages available.";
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

  const listAriaLabel =
    ariaTitle ?? headline ?? "Numbered methodology stage strip";

  const preparedStages = safeStages.map((stage, idx) => {
    const customNum = stage.number?.trim() || stage.step?.trim() || "";
    const displayNumber =
      customNum.length > 0
        ? customNum
        : String(safeStart + idx).padStart(2, "0");
    const tone = resolveTone(stage.tone, stage.focal);
    const bodyText = stage.summary?.trim() || stage.description?.trim() || "";
    const eyebrowText = stage.eyebrow?.trim() || undefined;
    const subtitleText = stage.subtitle?.trim() || undefined;
    return {
      stage,
      idx,
      displayNumber,
      tone,
      bodyText,
      eyebrowText,
      subtitleText,
    };
  });

  const renderCard = (entry: (typeof preparedStages)[number]) => {
    const {
      stage,
      idx,
      displayNumber,
      tone,
      bodyText,
      eyebrowText,
      subtitleText,
    } = entry;
    const stageDetails: readonly DcoCardStripDetail[] = Array.isArray(stage.details)
      ? stage.details
      : [];
    const stageBullets: readonly string[] = Array.isArray(stage.bullets)
      ? stage.bullets
      : [];
    const hasDetails = stageDetails.length > 0;
    const hasBullets = stageBullets.length > 0;
    const hasFooterBlock = Boolean(stage.metric || stage.footnote || stage.footer);

    return (
      <article
        key={`${stage.id}-${idx}`}
        role="listitem"
        data-card-id={stage.id}
        data-stage-id={stage.id}
        data-card-index={String(idx)}
        data-card-tone={tone}
        data-stage-tone={tone}
        className="flex flex-1 flex-col border border-dco-ink-contour bg-dco-canvas"
      >
        <CardStageHeader
          displayNumber={displayNumber}
          eyebrow={eyebrowText}
          tone={tone}
          seed={safeSeed + idx * 13}
        />

        <div className="flex flex-1 flex-col gap-2.5 bg-dco-canvas px-4 py-4">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <CardHeadingTag className="font-serif text-[1.125rem] font-semibold leading-[1.25] text-dco-ink-primary">
              {stage.title}
            </CardHeadingTag>
            {stage.badge ? <div className="shrink-0">{stage.badge}</div> : null}
          </div>

          {subtitleText ? (
            <p className="font-serif text-[0.875rem] italic leading-[1.4] text-dco-ink-quiet">
              {subtitleText}
            </p>
          ) : null}

          {bodyText ? (
            <p className="font-serif text-[0.96875rem] leading-[1.52] text-dco-ink-contour">
              {bodyText}
            </p>
          ) : null}

          {hasDetails ? (
            <dl className="mt-1 space-y-1.5 border-t border-dco-gridline pt-2.5">
              {stageDetails.map((item, dIdx) => (
                <div
                  key={`${stage.id}-${idx}-detail-${dIdx}`}
                  className="flex items-baseline justify-between gap-3 text-[0.875rem]"
                >
                  <dt className="font-serif text-dco-ink-quiet">{item.label}</dt>
                  <dd className="dco-mono-stat shrink-0 font-medium text-dco-ink-primary">
                    {item.value}
                  </dd>
                </div>
              ))}
            </dl>
          ) : null}

          {hasBullets ? (
            <ul className="mt-1 list-disc space-y-1 pl-4 font-serif text-[0.90625rem] leading-[1.45] text-dco-ink-contour">
              {stageBullets.map((bullet, bIdx) => (
                <li key={`${stage.id}-${idx}-bullet-${bIdx}`}>{bullet}</li>
              ))}
            </ul>
          ) : null}
        </div>

        {hasFooterBlock ? (
          <footer className="flex flex-col gap-1.5 border-t border-dco-gridline bg-dco-canvas px-4 py-2.5">
            {stage.metric ? (
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-serif text-[0.8125rem] italic text-dco-ink-quiet">
                  {stage.metric.label}
                </span>
                <span className="dco-mono-stat text-[0.8125rem] font-medium text-dco-ink-primary">
                  {stage.metric.value}
                </span>
              </div>
            ) : null}
            {stage.footnote ? (
              <p className="font-serif text-[0.8125rem] italic text-dco-ink-quiet">
                {stage.footnote}
              </p>
            ) : null}
            {stage.footer ? <div>{stage.footer}</div> : null}
          </footer>
        ) : null}
      </article>
    );
  };

  // <= 5 stages: single horizontal desktop row (vertical stack on mobile).
  if (preparedStages.length <= 5) {
    return wrapPlateIfNeeded(
      <div
        role="list"
        aria-label={listAriaLabel}
        data-card-strip="true"
        className="flex flex-col items-stretch lg:flex-row"
      >
        {preparedStages.map((entry, idx) => (
          <Fragment key={`${entry.stage.id}-${entry.idx}`}>
            {renderCard(entry)}
            {showConnectors && idx < preparedStages.length - 1 ? (
              <CardConnector />
            ) : null}
          </Fragment>
        ))}
      </div>,
    );
  }

  // > 5 stages (e.g. 6..8): balanced rows so cards never crush horizontally,
  // preserving exact n - 1 directional connectors across rows and strict WAI-ARIA list hierarchy.
  const perRow = Math.ceil(preparedStages.length / 2);
  const rows: (typeof preparedStages)[] = [];
  for (let start = 0; start < preparedStages.length; start += perRow) {
    rows.push(preparedStages.slice(start, start + perRow));
  }

  return wrapPlateIfNeeded(
    <div
      role="list"
      aria-label={listAriaLabel}
      data-card-strip="true"
      className="flex flex-col"
    >
      {rows.map((rowItems, rowIdx) => (
        <Fragment key={`strip-row-${rowIdx}`}>
          <div role="none" className="flex flex-col items-stretch lg:flex-row">
            {rowItems.map((entry, itemIdx) => (
              <Fragment key={`${entry.stage.id}-${entry.idx}`}>
                {renderCard(entry)}
                {showConnectors && itemIdx < rowItems.length - 1 ? (
                  <CardConnector />
                ) : null}
              </Fragment>
            ))}
          </div>
          {showConnectors && rowIdx < rows.length - 1 ? (
            <CardConnector verticalOnly />
          ) : null}
        </Fragment>
      ))}
    </div>,
  );
}
