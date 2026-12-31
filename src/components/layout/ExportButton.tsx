"use client";

import { useRef, useState } from "react";
import type { JSX } from "react";
import {
  formatBytes,
  toCsv,
  triggerClientDownload,
  type CsvColumn,
  type ToCsvOptions,
} from "@/lib/format";

export type ExportFormat = "csv" | "json" | "bibtex" | "text";

export interface ExportResult {
  readonly ok: boolean;
  readonly filename: string;
  readonly format: ExportFormat;
  readonly bytes: number;
  readonly error?: string;
}

export interface ExportButtonBaseProps {
  filename: string;
  label?: string;
  ariaLabel?: string;
  mimeType?: string;
  disabled?: boolean;
  className?: string;
  onExport?: (result: ExportResult) => void;
}

export interface CsvRowsExportProps<T = Record<string, unknown>>
  extends ExportButtonBaseProps {
  format: "csv";
  rows: readonly T[];
  columns: readonly CsvColumn<T>[];
  csvOptions?: ToCsvOptions;
  content?: never;
  data?: never;
}

export interface CsvContentExportProps extends ExportButtonBaseProps {
  format: "csv";
  content: string | (() => string);
  rows?: never;
  columns?: never;
  csvOptions?: never;
  data?: never;
}

export interface JsonDataExportProps extends ExportButtonBaseProps {
  format: "json";
  data: unknown;
  indent?: number;
  pretty?: boolean;
  content?: never;
  rows?: never;
  columns?: never;
}

export interface JsonContentExportProps extends ExportButtonBaseProps {
  format: "json";
  content: string | (() => string);
  data?: never;
  indent?: never;
  pretty?: never;
  rows?: never;
  columns?: never;
}

export interface TextLikeExportProps extends ExportButtonBaseProps {
  format: "bibtex" | "text";
  content: string | (() => string);
  data?: never;
  rows?: never;
  columns?: never;
}

export type ExportButtonProps<T = Record<string, unknown>> =
  | CsvRowsExportProps<T>
  | CsvContentExportProps
  | JsonDataExportProps
  | JsonContentExportProps
  | TextLikeExportProps;

const DEFAULT_LABELS: Readonly<Record<ExportFormat, string>> = Object.freeze({
  csv: "Export CSV",
  json: "Export JSON",
  bibtex: "Export BibTeX",
  text: "Export text",
});

const DEFAULT_MIME_TYPES: Readonly<Record<ExportFormat, string>> =
  Object.freeze({
    csv: "text/csv;charset=utf-8",
    json: "application/json;charset=utf-8",
    bibtex: "application/x-bibtex;charset=utf-8",
    text: "text/plain;charset=utf-8",
  });

const CANONICAL_EXTENSIONS: Readonly<Record<ExportFormat, string>> =
  Object.freeze({
    csv: ".csv",
    json: ".json",
    bibtex: ".bib",
    text: ".txt",
  });

const ACCEPTED_EXTENSIONS: Readonly<Record<ExportFormat, readonly string[]>> =
  Object.freeze({
    csv: Object.freeze([".csv"]),
    json: Object.freeze([".json"]),
    bibtex: Object.freeze([".bib", ".bibtex"]),
    text: Object.freeze([".txt"]),
  });

function normalizeExportFormat(format: unknown): ExportFormat {
  if (
    typeof format === "string" &&
    Object.hasOwn(CANONICAL_EXTENSIONS, format)
  ) {
    return format as ExportFormat;
  }
  return "text";
}

export function resolveExportFilename(
  raw: string,
  format: ExportFormat,
): string {
  const input = typeof raw === "string" ? raw : "";
  const sanitized = input
    .replace(/[\x00-\x1f\x7f]/g, "")
    .replace(/[\\/:*?"<>|]/g, "")
    .replace(/\.{2,}/g, "")
    .trim()
    .replace(/^[\s.]+|[\s.]+$/g, "");

  const safeFormat = normalizeExportFormat(format);
  const canonicalExt = CANONICAL_EXTENSIONS[safeFormat];
  const accepted = ACCEPTED_EXTENSIONS[safeFormat];

  if (sanitized.length === 0) {
    return `export${canonicalExt}`;
  }

  const lower = sanitized.toLowerCase();
  const hasAcceptedExt = accepted.some(
    (ext) => lower.endsWith(ext) && sanitized.length > ext.length,
  );
  if (hasAcceptedExt) {
    return sanitized;
  }

  return `${sanitized}${canonicalExt}`;
}

type StatusTone = "idle" | "success" | "error";

interface ExportStatusState {
  readonly tone: StatusTone;
  readonly message: string;
}

function evaluateStringContent(
  source: string | (() => string),
): { ok: true; payload: string } | { ok: false; error: string } {
  let resolved: unknown;
  try {
    resolved = typeof source === "function" ? source() : source;
  } catch {
    return {
      ok: false,
      error: "Export failed \u2014 unable to prepare export content.",
    };
  }

  if (typeof resolved !== "string" || resolved.trim().length === 0) {
    return {
      ok: false,
      error: "No content available to export.",
    };
  }

  return { ok: true, payload: resolved };
}

function buildPayload<T>(
  props: ExportButtonProps<T>,
): { ok: true; payload: string } | { ok: false; error: string } {
  if (props.format === "csv") {
    if ("content" in props && props.content !== undefined) {
      return evaluateStringContent(props.content);
    }
    const rows = props.rows;
    const columns = props.columns;
    if (
      !Array.isArray(rows) ||
      rows.length === 0 ||
      !Array.isArray(columns) ||
      columns.length === 0
    ) {
      return { ok: false, error: "No data available to export." };
    }
    try {
      const csv = toCsv(rows, columns, props.csvOptions);
      if (csv.trim().length === 0) {
        return { ok: false, error: "No data available to export." };
      }
      return { ok: true, payload: csv };
    } catch {
      return {
        ok: false,
        error: "Export failed \u2014 unable to serialise CSV data.",
      };
    }
  }

  if (props.format === "json") {
    if ("content" in props && props.content !== undefined) {
      return evaluateStringContent(props.content);
    }
    const data = props.data;
    if (
      data === undefined ||
      data === null ||
      (Array.isArray(data) && data.length === 0)
    ) {
      return { ok: false, error: "No data available to export." };
    }
    const indent =
      props.indent !== undefined
        ? props.indent
        : props.pretty === false
          ? undefined
          : 2;
    try {
      const serialized = JSON.stringify(data, null, indent);
      if (typeof serialized !== "string" || serialized.length === 0) {
        return {
          ok: false,
          error: "Export failed \u2014 unable to serialise JSON data.",
        };
      }
      return { ok: true, payload: serialized };
    } catch {
      return {
        ok: false,
        error: "Export failed \u2014 unable to serialise JSON data.",
      };
    }
  }

  return evaluateStringContent(props.content);
}

function DownloadGlyph(): JSX.Element {
  return (
    <svg
      width={16}
      height={16}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.25}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      className="shrink-0"
    >
      <path d="M8 2.5V10.5" />
      <path d="M4.8 7.5L8 10.7L11.2 7.5" />
      <path d="M2.5 11.5V13.5H13.5V11.5" />
    </svg>
  );
}

export function ExportButton<T = Record<string, unknown>>(
  props: ExportButtonProps<T>,
): JSX.Element {
  const {
    format,
    filename,
    label,
    ariaLabel,
    mimeType,
    disabled = false,
    className,
    onExport,
  } = props;

  const [status, setStatus] = useState<ExportStatusState>({
    tone: "idle",
    message: "",
  });
  const attemptCountRef = useRef(0);

  const safeFormat = normalizeExportFormat(format);

  const resolvedLabel =
    typeof label === "string" && label.trim().length > 0
      ? label.trim()
      : DEFAULT_LABELS[safeFormat];

  function announce(tone: StatusTone, baseMessage: string): void {
    attemptCountRef.current += 1;
    const count = attemptCountRef.current;
    const formatted =
      count > 1
        ? baseMessage.replace(/\.$/, ` (${count}).`)
        : baseMessage;
    setStatus({ tone, message: formatted });
  }

  function handleClick(): void {
    if (disabled) {
      return;
    }

    const resolvedName = resolveExportFilename(filename, safeFormat);
    const resolvedMime = mimeType ?? DEFAULT_MIME_TYPES[safeFormat];
    const built = buildPayload(props);

    if (!built.ok) {
      announce("error", built.error);
      onExport?.({
        ok: false,
        filename: resolvedName,
        format: safeFormat,
        bytes: 0,
        error: built.error,
      });
      return;
    }

    let bytes = 0;
    let downloaded = false;
    try {
      const blob = new Blob([built.payload], { type: resolvedMime });
      bytes = blob.size;
      downloaded = triggerClientDownload(resolvedName, blob, resolvedMime);
    } catch {
      downloaded = false;
    }

    if (!downloaded) {
      const error = "Export unavailable in this browser environment.";
      announce("error", error);
      onExport?.({
        ok: false,
        filename: resolvedName,
        format: safeFormat,
        bytes: 0,
        error,
      });
      return;
    }

    const sizeText = formatBytes(bytes);
    announce("success", `Exported ${resolvedName} (${sizeText}).`);
    onExport?.({
      ok: true,
      filename: resolvedName,
      format: safeFormat,
      bytes,
    });
  }

  const wrapperClasses = ["inline-flex flex-wrap items-center gap-2", className]
    .filter(Boolean)
    .join(" ");

  const buttonClasses = [
    "dco-btn-secondary min-h-[44px] lg:min-h-[36px] rounded-[2px] px-3 py-1.5 text-[0.9375rem]",
    "disabled:cursor-not-allowed disabled:bg-dco-paper disabled:text-dco-ink-subtitle disabled:border-dco-control-border disabled:active:transform-none",
  ].join(" ");

  const statusClass =
    status.message.length === 0
      ? "sr-only"
      : status.tone === "success"
        ? "text-[0.875rem] leading-snug text-dco-sage-ink"
        : status.tone === "error"
          ? "text-[0.875rem] leading-snug text-dco-rose-ink"
          : "text-[0.875rem] leading-snug text-dco-ink-quiet";

  return (
    <span className={wrapperClasses} data-print-hide="true">
      <button
        type="button"
        disabled={disabled}
        aria-label={ariaLabel}
        onClick={handleClick}
        className={buttonClasses}
      >
        <DownloadGlyph />
        <span>{resolvedLabel}</span>
      </button>
      <span
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className={statusClass}
      >
        {status.message}
      </span>
    </span>
  );
}
