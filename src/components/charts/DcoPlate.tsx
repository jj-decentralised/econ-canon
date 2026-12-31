import { useId, type ReactNode } from "react";
import { DcoMonogram } from "./DcoMonogram";

export interface DcoSrTable {
  readonly caption: string;
  readonly headers: readonly string[];
  readonly rows: readonly (readonly (string | number)[])[];
}

export interface DcoPlateMetaProps {
  readonly kicker?: string;
  readonly headline?: string;
  readonly subtitle?: ReactNode;
  readonly provenance?: string;
  readonly note?: string;
  readonly srTable?: DcoSrTable;
  readonly emptyMessage?: string;
  readonly headingAs?: "h2" | "h3" | "h4" | "p";
}

export interface DcoPlateProps {
  readonly kicker?: string;
  readonly headline: string;
  readonly subtitle?: ReactNode;
  readonly provenance: string;
  readonly note?: string;
  readonly readout?: ReactNode;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly srTable?: DcoSrTable;
  readonly emptyMessage?: string;
  readonly headingAs?: "h2" | "h3" | "h4" | "p";
  readonly className?: string;
  readonly children?: ReactNode;
}

const PROVENANCE_PREFIX_RE = /^(Data|Framework|Source|Illustrative model):/i;

function formatProvenanceLine(provenance: string): string {
  const trimmed = provenance.trim();
  if (trimmed.length === 0) {
    return "Data: Decentralised.co Economic Canon Audit.";
  }
  if (PROVENANCE_PREFIX_RE.test(trimmed)) {
    return trimmed;
  }
  return `Data: ${trimmed}`;
}

/**
 * Pure white (#FFFFFF) Decentralised.co Oct 2026 museum-placard plate wrapper
 * with top-left kicker/action headline/subtitle, fixed-height quiet readout
 * slot, screen-reader fallback table, archival empty state, and non-overlapping
 * bottom-left provenance + bottom-right DCo monogram footer.
 */
export function DcoPlate({
  kicker,
  headline,
  subtitle,
  provenance,
  note,
  readout,
  ariaTitle,
  ariaDescription,
  srTable,
  emptyMessage,
  headingAs = "h3",
  className,
  children,
}: DcoPlateProps) {
  const rawId = useId();
  const safeId = rawId.replace(/[^a-zA-Z0-9_-]/g, "") || "plate";
  const headlineId = `dco-plate-heading-${safeId}`;
  const descId = `dco-plate-desc-${safeId}`;

  const HeadingTag = headingAs;
  const hasChildren =
    children !== null && children !== undefined && children !== false;
  const showEmptyState = Boolean(emptyMessage && emptyMessage.trim().length > 0) || !hasChildren;
  const resolvedEmptyMessage =
    emptyMessage && emptyMessage.trim().length > 0
      ? emptyMessage
      : "No verified observations available for this plate.";
  const formattedProvenance = formatProvenanceLine(provenance);
  const figureClassName = className
    ? `bg-dco-canvas border-y border-dco-gridline py-6 sm:py-8 ${className}`
    : "bg-dco-canvas border-y border-dco-gridline py-6 sm:py-8";

  const cleanAriaTitle =
    typeof ariaTitle === "string" && ariaTitle.trim().length > 0
      ? ariaTitle.trim()
      : undefined;
  const cleanAriaDescription =
    typeof ariaDescription === "string" && ariaDescription.trim().length > 0
      ? ariaDescription.trim()
      : undefined;

  return (
    <figure
      role="group"
      aria-labelledby={cleanAriaTitle ? undefined : headlineId}
      aria-label={cleanAriaTitle}
      aria-describedby={cleanAriaDescription ? descId : undefined}
      data-dco-plate="true"
      className={figureClassName}
    >
      {cleanAriaDescription ? (
        <p id={descId} className="sr-only">
          {cleanAriaDescription}
        </p>
      ) : null}

      <header className="mb-4">
        {kicker ? <p className="dco-kicker mb-1.5">{kicker}</p> : null}
        <HeadingTag
          id={headlineId}
          className="font-serif text-[clamp(1.375rem,1.15rem+0.9vw,1.875rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary [text-wrap:balance]"
        >
          {headline}
        </HeadingTag>
        {subtitle ? (
          <div className="mt-1.5 text-[clamp(1rem,0.96rem+0.25vw,1.125rem)] leading-[1.42] text-dco-ink-subtitle [text-wrap:pretty]">
            {subtitle}
          </div>
        ) : null}
        {readout !== undefined && readout !== null && readout !== false ? (
          <div
            role="status"
            aria-live="polite"
            aria-atomic="true"
            data-plate-readout="true"
            className="mt-3 flex min-h-[2.25rem] flex-wrap items-center gap-x-4 gap-y-1 border-y border-dco-gridline bg-dco-paper px-3 py-1.5 text-sm text-dco-ink-primary dco-num"
          >
            {readout}
          </div>
        ) : null}
      </header>

      {showEmptyState ? (
        <div
          role="status"
          data-plate-empty="true"
          className="my-4 border-y border-dco-gridline bg-dco-paper px-4 py-8 text-center"
        >
          <p className="font-serif text-base italic text-dco-ink-quiet">
            {resolvedEmptyMessage}
          </p>
        </div>
      ) : (
        <div className="my-4 w-full">{children}</div>
      )}

      {srTable && srTable.headers.length > 0 ? (
        <div className="sr-only">
          <table>
            <caption>{srTable.caption}</caption>
            <thead>
              <tr>
                {srTable.headers.map((header, idx) => (
                  <th key={`${header}-${idx}`} scope="col">
                    {header}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {srTable.rows.map((row, rIdx) => (
                <tr key={rIdx}>
                  {row.map((cell, cIdx) =>
                    cIdx === 0 ? (
                      <th key={cIdx} scope="row">
                        {cell}
                      </th>
                    ) : (
                      <td key={cIdx}>{cell}</td>
                    ),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      <figcaption
        data-plate-footer="true"
        className="mt-3 flex flex-wrap items-end justify-between gap-x-6 gap-y-3 border-t border-dco-gridline pt-3"
      >
        <div
          data-plate-provenance="true"
          className="min-w-0 flex-1 text-[0.875rem] leading-[1.45] text-dco-ink-subtitle"
        >
          <p>{formattedProvenance}</p>
          {note ? (
            <p className="mt-0.5 italic text-dco-ink-quiet">{note}</p>
          ) : null}
        </div>
        <div data-plate-monogram="true" className="shrink-0 pl-2">
          <DcoMonogram height={24} />
        </div>
      </figcaption>
    </figure>
  );
}
