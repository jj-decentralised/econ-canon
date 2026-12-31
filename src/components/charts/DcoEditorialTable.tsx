import { isValidElement, type ReactNode } from "react";
import {
  EM_DASH,
  formatBytes,
  formatCompactNumber,
  formatInteger,
  formatNumber,
  formatPValue,
  formatPercent,
  formatSignedNumber,
  formatSignedPercent,
  formatWithUnit,
} from "@/lib/format";
import { DcoPlate, type DcoPlateMetaProps } from "./DcoPlate";
import type { WatercolourTone } from "./watercolour";

export type DcoEditorialColumnKind = "text" | "numeric" | "mono" | "marginalia";
export type DcoEditorialColumnAlign = "left" | "right" | "center";
export type DcoEditorialColumnFormat =
  | "number"
  | "integer"
  | "signed"
  | "percent"
  | "signed-percent"
  | "compact"
  | "pvalue"
  | "bytes";
export type DcoEditorialHighlightTone = Exclude<WatercolourTone, "stone">;

export interface DcoEditorialColumn<T extends object> {
  readonly key: string;
  /** Bold EB Garamond column heading (plain string, or interactive sort control inside Client Components). */
  readonly header: ReactNode;
  /** Semantic column typography: text (default), numeric, mono, or Roland Allen italic marginalia. */
  readonly kind?: DcoEditorialColumnKind;
  /** Convenience shorthand for `kind: "numeric"`. */
  readonly numeric?: boolean;
  /** Convenience shorthand for `kind: "mono"`. */
  readonly mono?: boolean;
  /** Convenience shorthand for `kind: "marginalia"`. */
  readonly marginalia?: boolean;
  readonly align?: DcoEditorialColumnAlign;
  /** Marks this column to render semantic `<th scope="row">` cells (defaults to col 0 when text). */
  readonly rowHeader?: boolean;
  readonly ariaSort?: "ascending" | "descending" | "none" | "other";
  /** Property key or extractor function used when `render` is omitted. */
  readonly accessor?: (keyof T & string) | ((row: T, rowIndex: number) => ReactNode);
  /** Full custom cell renderer (works cleanly in both Server Components and Client Components). */
  readonly render?: (row: T, rowIndex: number) => ReactNode;
  /** Formatter applied to raw finite numeric values when `render` is omitted. */
  readonly format?: DcoEditorialColumnFormat;
  readonly decimals?: number;
  readonly unit?: string;
  readonly isRatio?: boolean;
  readonly headerClassName?: string;
  readonly cellClassName?: string;
  readonly widthClassName?: string;
  readonly nowrap?: boolean;
}

export interface DcoEditorialTableProps<T extends object> extends DcoPlateMetaProps {
  readonly rows: readonly T[];
  readonly columns: readonly DcoEditorialColumn<T>[];
  /** Stable React row key extractor (property name or function); defaults to row index. */
  readonly rowKey?: (keyof T & string) | ((row: T, index: number) => string);
  /** Semantic HTML `<caption>` (defaults to `ariaTitle ?? headline ?? "Editorial ledger"`). */
  readonly caption?: string;
  /** Visibly render `<caption>` above table (default: false -> `sr-only`). */
  readonly showCaption?: boolean;
  /** Key of AT MOST ONE focal highlighted row (Craft Law #2). */
  readonly highlightRowKey?: string | null;
  /** Predicate selecting AT MOST ONE focal highlighted row (first match wins). */
  readonly isHighlightRow?: (row: T, index: number) => boolean;
  /** Soft watercolour tint for the single highlighted row. Default: "sage" */
  readonly highlightTone?: DcoEditorialHighlightTone;
  /** Quiet alternating `#FAF8F4` archival paper stripe on odd rows. Default: true */
  readonly striped?: boolean;
  /** Compact vertical padding. Default: false */
  readonly dense?: boolean;
  /** Applies `.dco-ledger-row` (`content-visibility: auto; contain-intrinsic-size: 0 72px;`). Default: true */
  readonly virtualizeRows?: boolean;
  /** Skip `<DcoPlate>` wrapper even when headline and provenance are supplied. Default: false */
  readonly frameless?: boolean;
  readonly ariaTitle?: string;
  readonly ariaDescription?: string;
  readonly className?: string;
}

const HIGHLIGHT_ROW_STYLES: Record<
  DcoEditorialHighlightTone,
  { readonly bgClass: string; readonly numericInkClass: string }
> = {
  sage: {
    bgClass: "bg-dco-sage-tint",
    numericInkClass: "text-dco-sage-ink",
  },
  rose: {
    bgClass: "bg-dco-rose-tint",
    numericInkClass: "text-dco-rose-ink",
  },
  peach: {
    bgClass: "bg-dco-peach-tint",
    numericInkClass: "text-dco-peach-ink",
  },
  slate: {
    bgClass: "bg-dco-slate-tint",
    numericInkClass: "text-dco-slate-ink",
  },
};

function resolveHighlightTone(
  tone: DcoEditorialHighlightTone | undefined,
): DcoEditorialHighlightTone {
  if (tone && Object.hasOwn(HIGHLIGHT_ROW_STYLES, tone)) {
    return tone;
  }
  return "sage";
}

function resolveColumnKind<T extends object>(
  col: DcoEditorialColumn<T>,
): DcoEditorialColumnKind {
  if (col.kind) return col.kind;
  if (col.numeric) return "numeric";
  if (col.marginalia) return "marginalia";
  if (col.mono) return "mono";
  return "text";
}

function resolveColumnAlign<T extends object>(
  col: DcoEditorialColumn<T>,
  kind: DcoEditorialColumnKind,
): DcoEditorialColumnAlign {
  if (col.align) return col.align;
  return kind === "numeric" ? "right" : "left";
}

function formatNumericCellValue<T extends object>(
  value: number,
  col: DcoEditorialColumn<T>,
): string {
  if (!Number.isFinite(value)) {
    return EM_DASH;
  }
  const unit = col.unit?.trim();
  switch (col.format) {
    case "integer":
      return unit
        ? formatWithUnit(value, unit, { decimals: 0 })
        : formatInteger(value);
    case "signed":
      return unit
        ? formatWithUnit(value, unit, { signed: true, decimals: col.decimals })
        : formatSignedNumber(value, { decimals: col.decimals });
    case "percent":
      return formatPercent(value, {
        decimals: col.decimals,
        isRatio: col.isRatio,
      });
    case "signed-percent":
      return formatSignedPercent(value, {
        decimals: col.decimals,
        isRatio: col.isRatio,
      });
    case "compact":
      return unit
        ? formatWithUnit(value, unit, { compact: true, decimals: col.decimals })
        : formatCompactNumber(value, {
            maximumFractionDigits: col.decimals ?? 1,
          });
    case "pvalue":
      return formatPValue(value, { decimals: col.decimals });
    case "bytes":
      return formatBytes(value, { decimals: col.decimals });
    case "number":
    default:
      return unit
        ? formatWithUnit(value, unit, { decimals: col.decimals })
        : formatNumber(value, { decimals: col.decimals });
  }
}

function resolveCellContent<T extends object>(
  row: T,
  rowIndex: number,
  col: DcoEditorialColumn<T>,
): ReactNode {
  if (col.render) {
    const rendered = col.render(row, rowIndex);
    if (rendered === null || rendered === undefined || rendered === "") {
      return EM_DASH;
    }
    if (typeof rendered === "number" && !Number.isFinite(rendered)) {
      return EM_DASH;
    }
    return rendered;
  }

  if (typeof col.accessor === "function") {
    const val = col.accessor(row, rowIndex);
    if (val === null || val === undefined || val === "") {
      return EM_DASH;
    }
    if (typeof val === "number") {
      return formatNumericCellValue(val, col);
    }
    if (typeof val === "boolean") {
      return val ? "Yes" : "No";
    }
    return val;
  }

  const propKey = typeof col.accessor === "string" ? col.accessor : col.key;
  const raw: unknown = Reflect.get(row, propKey);
  if (raw === null || raw === undefined || raw === "") {
    return EM_DASH;
  }
  if (typeof raw === "number") {
    return formatNumericCellValue(raw, col);
  }
  if (typeof raw === "string") {
    return raw;
  }
  if (typeof raw === "boolean") {
    return raw ? "Yes" : "No";
  }
  if (isValidElement(raw)) {
    return raw;
  }
  return EM_DASH;
}

function extractRowKey<T extends object>(
  row: T,
  index: number,
  rowKey?: (keyof T & string) | ((row: T, index: number) => string),
): string {
  if (typeof rowKey === "function") {
    const extracted = rowKey(row, index);
    return typeof extracted === "string" && extracted.length > 0
      ? extracted
      : String(index);
  }
  if (typeof rowKey === "string") {
    const val = Reflect.get(row, rowKey);
    if (val !== null && val !== undefined && String(val).length > 0) {
      return String(val);
    }
  }
  return String(index);
}

/**
 * Double-Entry Notebook Ledger table (Studio #10) with bold EB Garamond
 * headers, strictly horizontal `1px #D8D6D0` hairlines (zero vertical borders),
 * optional single focal row watercolour tint (sage / rose / peach / slate),
 * right-aligned JetBrains Mono `.dco-mono-stat` numeric columns with 24–32px
 * gutters, Roland Allen italic `.dco-marginalia` column support, and
 * `.table-scroll-container` horizontal touch scrolling.
 * Universal RSC + Client component.
 */
export function DcoEditorialTable<T extends object>({
  rows,
  columns,
  rowKey,
  caption,
  showCaption = false,
  highlightRowKey,
  isHighlightRow,
  highlightTone = "sage",
  striped = true,
  dense = false,
  virtualizeRows = true,
  frameless = false,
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
}: DcoEditorialTableProps<T>) {
  const isPlateWrapped =
    !frameless && Boolean(headline?.trim() && provenance?.trim());
  const safeRows = Array.isArray(rows) ? rows : [];
  const safeColumns = Array.isArray(columns) ? columns : [];
  const safeTone = resolveHighlightTone(highlightTone);
  const resolvedCaption =
    caption?.trim() || ariaTitle?.trim() || headline?.trim() || "Editorial ledger";
  const resolvedEmpty =
    emptyMessage ?? "No verified ledger records available.";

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

  if (safeColumns.length === 0) {
    if (isPlateWrapped) {
      return wrapPlateIfNeeded(null, resolvedEmpty);
    }
    return wrapPlateIfNeeded(
      <div
        role="status"
        data-table-empty="true"
        className="border-y border-dco-gridline bg-dco-paper px-4 py-8 text-center"
      >
        <p className="font-serif text-base italic text-dco-ink-quiet">
          {resolvedEmpty}
        </p>
      </div>,
    );
  }

  // Pre-compute column metadata & gutter rules (24–32px separating right-aligned numbers from text/marginalia).
  const columnMeta = safeColumns.map((col, idx) => {
    const kind = resolveColumnKind(col);
    const align = resolveColumnAlign(col, kind);
    return { col, idx, kind, align };
  });

  const explicitRowHeaderIdx = columnMeta.findIndex((m) => m.col.rowHeader === true);
  const rowHeaderColIdx =
    explicitRowHeaderIdx !== -1
      ? explicitRowHeaderIdx
      : columnMeta[0] &&
          columnMeta[0].kind !== "numeric" &&
          columnMeta[0].kind !== "marginalia"
        ? 0
        : -1;

  const getHorizontalPaddingClass = (idx: number): string => {
    const curr = columnMeta[idx];
    const prev = idx > 0 ? columnMeta[idx - 1] : null;
    const next = idx < columnMeta.length - 1 ? columnMeta[idx + 1] : null;

    let padLeft: string;
    if (idx === 0) {
      padLeft = "pl-3";
    } else if (curr.align === "right" && prev && prev.align !== "right") {
      // 24px mobile / 28px desktop gutter before right-aligned numeric column
      padLeft = "pl-6 sm:pl-7";
    } else if (curr.align !== "right" && prev && prev.align === "right") {
      padLeft = "pl-2";
    } else {
      padLeft = "pl-4";
    }

    let padRight: string;
    if (idx === columnMeta.length - 1) {
      padRight = "pr-3";
    } else if (curr.align === "right" && next && next.align !== "right") {
      // 24px mobile / 28px desktop gutter separating numbers from adjacent left-aligned text/marginalia
      padRight = "pr-6 sm:pr-7";
    } else {
      padRight = "pr-4";
    }

    return `${padLeft} ${padRight}`;
  };

  // Resolve AT MOST ONE focal highlighted row index (Craft Law #2).
  const rowKeys = safeRows.map((row, idx) => extractRowKey(row, idx, rowKey));
  let highlightIndex = -1;
  const trimmedHighlightKey =
    typeof highlightRowKey === "string" && highlightRowKey.length > 0
      ? highlightRowKey
      : null;

  if (trimmedHighlightKey !== null) {
    highlightIndex = rowKeys.findIndex((k) => k === trimmedHighlightKey);
  }
  if (highlightIndex === -1 && typeof isHighlightRow === "function") {
    highlightIndex = safeRows.findIndex((row, idx) => isHighlightRow(row, idx));
  }

  const pyClass = dense ? "py-2" : "py-3";
  const highlightStyle = HIGHLIGHT_ROW_STYLES[safeTone];

  const tableElement = (
    <div
      className="table-scroll-container"
      data-editorial-table-scroll="true"
    >
      <table
        className="w-full border-collapse text-left font-serif"
        data-editorial-table="true"
      >
        <caption
          className={
            showCaption
              ? "px-3 pb-2.5 pt-3 text-left font-serif text-[0.9375rem] italic text-dco-ink-quiet"
              : "sr-only"
          }
        >
          {resolvedCaption}
        </caption>

        <thead>
          <tr className="border-b border-dco-ink-contour bg-dco-canvas">
            {columnMeta.map(({ col, idx, align }) => {
              const alignClass =
                align === "right"
                  ? "text-right"
                  : align === "center"
                    ? "text-center"
                    : "text-left";
              const padX = getHorizontalPaddingClass(idx);
              const parts = [
                "font-serif text-[0.9375rem] font-semibold leading-[1.35] text-dco-ink-primary align-bottom",
                pyClass,
                padX,
                alignClass,
                col.widthClassName ?? "",
                col.headerClassName ?? "",
              ].filter(Boolean);

              return (
                <th
                  key={col.key}
                  scope="col"
                  aria-sort={col.ariaSort}
                  className={parts.join(" ")}
                >
                  {col.header}
                </th>
              );
            })}
          </tr>
        </thead>

        <tbody>
          {safeRows.length === 0 ? (
            <tr>
              <td
                colSpan={safeColumns.length}
                data-table-empty="true"
                className="bg-dco-paper px-4 py-8 text-center font-serif text-base italic text-dco-ink-quiet"
              >
                {resolvedEmpty}
              </td>
            </tr>
          ) : (
            safeRows.map((row, rowIdx) => {
              const keyStr = rowKeys[rowIdx];
              const reactKey = `${keyStr}-${rowIdx}`;
              const isHighlighted = rowIdx === highlightIndex;
              const rowSurfaceClass = isHighlighted
                ? highlightStyle.bgClass
                : striped && rowIdx % 2 === 1
                  ? "bg-dco-paper"
                  : "";
              const rowBaseClass = virtualizeRows
                ? "dco-ledger-row"
                : "border-b border-dco-gridline";
              const trClassName = [rowBaseClass, rowSurfaceClass]
                .filter(Boolean)
                .join(" ");

              return (
                <tr
                  key={reactKey}
                  data-highlight-row={isHighlighted ? "true" : undefined}
                  data-highlight-tone={isHighlighted ? safeTone : undefined}
                  className={trClassName}
                >
                  {columnMeta.map(({ col, idx, kind, align }) => {
                    const padX = getHorizontalPaddingClass(idx);
                    const alignClass =
                      align === "right"
                        ? "text-right"
                        : align === "center"
                          ? "text-center"
                          : "text-left";
                    const shouldNowrap =
                      col.nowrap ?? kind === "numeric";
                    const nowrapClass = shouldNowrap ? "whitespace-nowrap" : "";

                    let typographyClass: string;
                    if (kind === "numeric") {
                      typographyClass = `dco-mono-stat text-[0.875rem] ${
                        isHighlighted
                          ? `${highlightStyle.numericInkClass} font-medium`
                          : "text-dco-ink-primary"
                      }`;
                    } else if (kind === "mono") {
                      typographyClass =
                        "dco-mono-stat text-[0.84375rem] text-dco-ink-contour";
                    } else if (kind === "marginalia") {
                      // Strictly #55524D via .dco-marginalia (WCAG AA >= 6.33:1 on all soft tints; never #6D6B68)
                      typographyClass =
                        "dco-marginalia min-w-[14rem] max-w-[26rem]";
                    } else if (idx === rowHeaderColIdx) {
                      typographyClass =
                        "font-serif text-[0.96875rem] font-semibold leading-[1.45] text-dco-ink-primary";
                    } else {
                      typographyClass =
                        "font-serif text-[0.96875rem] leading-[1.45] text-dco-ink-contour";
                    }

                    const cellClass = [
                      "align-top",
                      pyClass,
                      padX,
                      alignClass,
                      nowrapClass,
                      typographyClass,
                      col.widthClassName ?? "",
                      col.cellClassName ?? "",
                    ]
                      .filter(Boolean)
                      .join(" ");

                    const content = resolveCellContent(row, rowIdx, col);

                    if (idx === rowHeaderColIdx) {
                      return (
                        <th key={col.key} scope="row" className={cellClass}>
                          {content}
                        </th>
                      );
                    }

                    return (
                      <td key={col.key} className={cellClass}>
                        {content}
                      </td>
                    );
                  })}
                </tr>
              );
            })
          )}
        </tbody>
      </table>
    </div>
  );

  return wrapPlateIfNeeded(tableElement);
}
