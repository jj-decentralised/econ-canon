// Hydration-safe British English ('en-GB') & UTC formatters, RFC 4180 CSV
// serializer, and client download helper. Safe across RSC, Client Components,
// Node, and jsdom.

export const UNICODE_MINUS = "\u2212" as const; // −
export const EN_DASH = "\u2013" as const; // –
export const EM_DASH = "\u2014" as const; // —
export const NBSP = "\u00A0" as const; // non-breaking space
export const ELLIPSIS = "\u2026" as const; // …
export const FORMAT_LOCALE = "en-GB" as const;
export const FORMAT_TIME_ZONE = "UTC" as const;

export interface FormatNumberOptions {
  /** Shorthand fixing both minimumFractionDigits and maximumFractionDigits (0..20). */
  decimals?: number;
  minimumFractionDigits?: number;
  maximumFractionDigits?: number;
  /** Default: true */
  useGrouping?: boolean;
  /** Returned for null, undefined, NaN, Infinity, -Infinity. Default: EM_DASH ('—') */
  fallback?: string;
}

export interface FormatPercentOptions {
  /** Default: 1 */
  decimals?: number;
  minimumFractionDigits?: number;
  maximumFractionDigits?: number;
  /**
   * Scale convention:
   * - false (default): input is already in percentage points (e.g. 12.3 -> "12.3%").
   * - true: input is a 0..1 ratio (e.g. 0.853 -> "85.3%").
   */
  isRatio?: boolean;
  /** Default: EM_DASH ('—') */
  fallback?: string;
}

export interface FormatCompactOptions {
  /** Default: 1 */
  maximumFractionDigits?: number;
  /** If true, adds '+' for strictly positive rounded values. Default: false */
  signed?: boolean;
  /** Default: EM_DASH ('—') */
  fallback?: string;
}

export interface FormatWithUnitOptions extends FormatNumberOptions {
  /** Adds '+' on strictly positive non-zero values. Default: false */
  signed?: boolean;
  /** Uses British compact notation (1.3k, 1.5m, 1.5bn). Default: false */
  compact?: boolean;
  /** Places unit before magnitude (after any leading +/− sign), e.g. "−£12.50". Default: false */
  prefix?: boolean;
}

export interface FormatYearRangeOptions {
  /** Label appended after EN_DASH when end is null/undefined and openEnded !== false. Default: 'present' */
  presentLabel?: string;
  /** When false and end is null/undefined, returns just "1984". Default: true */
  openEnded?: boolean;
  /** Default: EM_DASH ('—') */
  fallback?: string;
}

export type DateUtcStyle = "short" | "long" | "month-year" | "iso";

export interface FormatDateUtcOptions {
  /** Default: 'short' ("30 Dec 2026" / "Dec 2026" / "2026") */
  style?: DateUtcStyle;
  /** Default: EM_DASH ('—') */
  fallback?: string;
}

export interface FormatPValueOptions {
  /** Lower bound threshold below which "<\u00A0{threshold}" is shown. Default: 0.001 */
  threshold?: number;
  /** Fixed decimal places for values >= threshold. Default: 3 */
  decimals?: number;
  /** If true, prefixes "p\u00A0<\u00A00.001" or "p\u00A0=\u00A00.042". Default: false */
  includePrefix?: boolean;
  /** Default: EM_DASH ('—') */
  fallback?: string;
}

export interface FormatBytesOptions {
  /** Decimal places for KB/MB/GB/TB (bytes < base always use 0 decimals). Default: 1 */
  decimals?: number;
  /** false (default): SI base 1000 (B, KB, MB, GB, TB, PB); true: IEC base 1024 (B, KiB, MiB, GiB, TiB, PiB) */
  binary?: boolean;
  /** Default: EM_DASH ('—') */
  fallback?: string;
}

export type CsvCellValue = string | number | boolean | null | undefined;

export interface CsvColumn<T> {
  key: string;
  header: string;
  /** Optional explicit extractor; defaults to reading (row as Record<string, unknown>)[key] */
  value?: (row: T) => CsvCellValue;
}

export interface ToCsvOptions {
  /** Default: true */
  includeHeader?: boolean;
  /** Prepend UTF-8 BOM '\uFEFF' for Excel compatibility. Default: false */
  includeBom?: boolean;
  /** Default: '\r\n' (RFC 4180 §2) */
  lineEnding?: "\r\n" | "\n";
}

const MAX_FORMATTER_CACHE = 128;
const numberFormatterCache = new Map<string, Intl.NumberFormat>();

const SHORT_DATE_FMT = new Intl.DateTimeFormat(FORMAT_LOCALE, {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: FORMAT_TIME_ZONE,
});

const LONG_DATE_FMT = new Intl.DateTimeFormat(FORMAT_LOCALE, {
  day: "numeric",
  month: "long",
  year: "numeric",
  timeZone: FORMAT_TIME_ZONE,
});

const SHORT_MONTH_YEAR_FMT = new Intl.DateTimeFormat(FORMAT_LOCALE, {
  month: "short",
  year: "numeric",
  timeZone: FORMAT_TIME_ZONE,
});

const LONG_MONTH_YEAR_FMT = new Intl.DateTimeFormat(FORMAT_LOCALE, {
  month: "long",
  year: "numeric",
  timeZone: FORMAT_TIME_ZONE,
});

const YEAR_ONLY_RE = /^(\d{4})$/;
const YEAR_QUARTER_RE = /^(\d{4})-[Qq]([1-4])$/;
const YEAR_MONTH_RE = /^(\d{4})-(\d{2})$/;
const ISO_DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;
const ISO_DATETIME_RE =
  /^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?(?:([Zz])|([+-])(\d{2}):?(\d{2}))?$/;

const SI_BYTE_UNITS = ["B", "KB", "MB", "GB", "TB", "PB"] as const;
const IEC_BYTE_UNITS = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"] as const;
const NO_SPACE_SUFFIX_UNITS = new Set(["%", "\u00D7"]);

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function normalizeNegativeZero(value: number): number {
  return Object.is(value, -0) ? 0 : value;
}

function clampFractionDigits(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(20, Math.max(0, Math.trunc(value)));
}

function resolveFractionDigits(
  options:
    | {
        decimals?: number;
        minimumFractionDigits?: number;
        maximumFractionDigits?: number;
      }
    | undefined,
  defaultMin: number,
  defaultMax: number,
): { minFD: number; maxFD: number } {
  const optDec = options?.decimals;
  const optMin = options?.minimumFractionDigits;
  const optMax = options?.maximumFractionDigits;

  let minFD: number;
  let maxFD: number;

  if (isFiniteNumber(optDec)) {
    const base = clampFractionDigits(optDec);
    minFD = isFiniteNumber(optMin) ? clampFractionDigits(optMin) : base;
    maxFD = isFiniteNumber(optMax) ? clampFractionDigits(optMax) : base;
  } else if (isFiniteNumber(optMax) && !isFiniteNumber(optMin)) {
    maxFD = clampFractionDigits(optMax);
    minFD = Math.min(defaultMin, maxFD);
  } else if (isFiniteNumber(optMin) && !isFiniteNumber(optMax)) {
    minFD = clampFractionDigits(optMin);
    maxFD = Math.max(defaultMax, minFD);
  } else {
    minFD = isFiniteNumber(optMin) ? clampFractionDigits(optMin) : defaultMin;
    maxFD = isFiniteNumber(optMax) ? clampFractionDigits(optMax) : defaultMax;
  }

  if (minFD > maxFD) {
    maxFD = minFD;
  }

  return { minFD, maxFD };
}

interface NumberFormatterKeyOptions {
  minFD?: number;
  maxFD?: number;
  useGrouping?: boolean;
  signDisplay?: "auto" | "exceptZero";
  notation?: "standard" | "compact";
  compactDisplay?: "short";
}

function getNumberFormatter(opts: NumberFormatterKeyOptions): Intl.NumberFormat {
  const key = [
    opts.minFD ?? "",
    opts.maxFD ?? "",
    opts.useGrouping === false ? "0" : "1",
    opts.signDisplay ?? "auto",
    opts.notation ?? "standard",
    opts.compactDisplay ?? "",
  ].join("|");

  const cached = numberFormatterCache.get(key);
  if (cached) {
    return cached;
  }

  const intlOpts: Intl.NumberFormatOptions = {
    useGrouping: opts.useGrouping ?? true,
    signDisplay: opts.signDisplay ?? "auto",
    notation: opts.notation ?? "standard",
  };
  if (opts.minFD !== undefined) {
    intlOpts.minimumFractionDigits = opts.minFD;
  }
  if (opts.maxFD !== undefined) {
    intlOpts.maximumFractionDigits = opts.maxFD;
  }
  if (opts.compactDisplay !== undefined) {
    intlOpts.compactDisplay = opts.compactDisplay;
  }

  const formatter = new Intl.NumberFormat(FORMAT_LOCALE, intlOpts);
  if (numberFormatterCache.size >= MAX_FORMATTER_CACHE) {
    const oldestKey = numberFormatterCache.keys().next().value;
    if (oldestKey !== undefined) {
      numberFormatterCache.delete(oldestKey);
    }
  }
  numberFormatterCache.set(key, formatter);
  return formatter;
}

function normalizeFormattedNumeric(raw: string): string {
  const digits = raw.replace(/[^0-9]/g, "");
  if (digits.length > 0 && /^0+$/.test(digits)) {
    return raw.replace(/^[+-]/, "");
  }
  return raw.replace(/^-/, UNICODE_MINUS);
}

export function formatNumber(
  value: number | null | undefined,
  options?: FormatNumberOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }
  const { minFD, maxFD } = resolveFractionDigits(options, 0, 2);
  const formatter = getNumberFormatter({
    minFD,
    maxFD,
    useGrouping: options?.useGrouping ?? true,
    signDisplay: "auto",
  });
  return normalizeFormattedNumeric(
    formatter.format(normalizeNegativeZero(value)),
  );
}

export function formatInteger(
  value: number | null | undefined,
  options?: { useGrouping?: boolean; fallback?: string },
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }
  const formatter = getNumberFormatter({
    minFD: 0,
    maxFD: 0,
    useGrouping: options?.useGrouping ?? true,
    signDisplay: "auto",
  });
  return normalizeFormattedNumeric(
    formatter.format(normalizeNegativeZero(value)),
  );
}

export function formatSignedNumber(
  value: number | null | undefined,
  options?: FormatNumberOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }
  const { minFD, maxFD } = resolveFractionDigits(options, 0, 2);
  const formatter = getNumberFormatter({
    minFD,
    maxFD,
    useGrouping: options?.useGrouping ?? true,
    signDisplay: "exceptZero",
  });
  return normalizeFormattedNumeric(
    formatter.format(normalizeNegativeZero(value)),
  );
}

export function formatPercent(
  value: number | null | undefined,
  options?: FormatPercentOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }
  const scaled = options?.isRatio ? value * 100 : value;
  if (!isFiniteNumber(scaled)) {
    return fallback;
  }
  const { minFD, maxFD } = resolveFractionDigits(options, 1, 1);
  const formatter = getNumberFormatter({
    minFD,
    maxFD,
    useGrouping: true,
    signDisplay: "auto",
  });
  return `${normalizeFormattedNumeric(formatter.format(normalizeNegativeZero(scaled)))}%`;
}

export function formatSignedPercent(
  value: number | null | undefined,
  options?: FormatPercentOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }
  const scaled = options?.isRatio ? value * 100 : value;
  if (!isFiniteNumber(scaled)) {
    return fallback;
  }
  const { minFD, maxFD } = resolveFractionDigits(options, 1, 1);
  const formatter = getNumberFormatter({
    minFD,
    maxFD,
    useGrouping: true,
    signDisplay: "exceptZero",
  });
  return `${normalizeFormattedNumeric(formatter.format(normalizeNegativeZero(scaled)))}%`;
}

export function formatCompactNumber(
  value: number | null | undefined,
  options?: FormatCompactOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }
  const maxFD =
    options?.maximumFractionDigits !== undefined &&
    Number.isFinite(options.maximumFractionDigits)
      ? clampFractionDigits(options.maximumFractionDigits)
      : 1;
  const formatter = getNumberFormatter({
    maxFD,
    useGrouping: true,
    notation: "compact",
    compactDisplay: "short",
    signDisplay: options?.signed ? "exceptZero" : "auto",
  });
  return normalizeFormattedNumeric(
    formatter.format(normalizeNegativeZero(value)),
  );
}

export function formatWithUnit(
  value: number | null | undefined,
  unit: string,
  options?: FormatWithUnitOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }

  let formatted: string;
  if (options?.compact) {
    const maxFD = isFiniteNumber(options.maximumFractionDigits)
      ? options.maximumFractionDigits
      : isFiniteNumber(options.decimals)
        ? options.decimals
        : 1;
    formatted = formatCompactNumber(value, {
      maximumFractionDigits: maxFD,
      signed: options.signed,
      fallback,
    });
  } else if (options?.signed) {
    formatted = formatSignedNumber(value, options);
  } else {
    formatted = formatNumber(value, options);
  }

  const trimmedUnit = typeof unit === "string" ? unit.trim() : "";
  if (trimmedUnit.length === 0) {
    return formatted;
  }

  if (options?.prefix) {
    if (
      formatted.startsWith("+") ||
      formatted.startsWith(UNICODE_MINUS)
    ) {
      return `${formatted[0]}${trimmedUnit}${formatted.slice(1)}`;
    }
    return `${trimmedUnit}${formatted}`;
  }

  if (NO_SPACE_SUFFIX_UNITS.has(trimmedUnit)) {
    return `${formatted}${trimmedUnit}`;
  }

  return `${formatted}${NBSP}${trimmedUnit}`;
}

function isValidYear(value: unknown): value is number {
  return (
    typeof value === "number" &&
    Number.isFinite(value) &&
    Number.isInteger(value) &&
    value >= 1 &&
    value <= 9999
  );
}

export function formatYearRange(
  start: number | null | undefined,
  end?: number | null,
  options?: FormatYearRangeOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  const startAbsent = start === null || start === undefined;
  const endAbsent = end === null || end === undefined;

  if (!startAbsent && !isValidYear(start)) {
    return fallback;
  }
  if (!endAbsent && !isValidYear(end)) {
    return fallback;
  }
  if (startAbsent && endAbsent) {
    return fallback;
  }
  if (startAbsent && isValidYear(end)) {
    return `${EN_DASH}${String(end)}`;
  }
  if (isValidYear(start) && endAbsent) {
    if (options?.openEnded === false) {
      return String(start);
    }
    const presentLabel = options?.presentLabel ?? "present";
    return `${String(start)}${EN_DASH}${presentLabel}`;
  }

  const s = start as number;
  const e = end as number;
  if (s === e) {
    return String(s);
  }
  const low = Math.min(s, e);
  const high = Math.max(s, e);
  return `${String(low)}${EN_DASH}${String(high)}`;
}

function isValidUtcDateParts(year: number, month: number, day: number): boolean {
  if (
    year < 100 ||
    year > 9999 ||
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31
  ) {
    return false;
  }
  const dt = new Date(Date.UTC(year, month - 1, day));
  return (
    Number.isFinite(dt.getTime()) &&
    dt.getUTCFullYear() === year &&
    dt.getUTCMonth() === month - 1 &&
    dt.getUTCDate() === day
  );
}

function formatUtcDateObject(dt: Date, style: DateUtcStyle): string {
  switch (style) {
    case "long":
      return LONG_DATE_FMT.format(dt);
    case "month-year":
      return SHORT_MONTH_YEAR_FMT.format(dt);
    case "iso": {
      const y = String(dt.getUTCFullYear()).padStart(4, "0");
      const m = String(dt.getUTCMonth() + 1).padStart(2, "0");
      const d = String(dt.getUTCDate()).padStart(2, "0");
      return `${y}-${m}-${d}`;
    }
    case "short":
    default:
      return SHORT_DATE_FMT.format(dt);
  }
}

export function formatDateUtc(
  input: string | Date | null | undefined,
  options?: FormatDateUtcOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  const style: DateUtcStyle = options?.style ?? "short";

  if (input === null || input === undefined) {
    return fallback;
  }

  if (input instanceof Date) {
    if (!Number.isFinite(input.getTime())) {
      return fallback;
    }
    return formatUtcDateObject(input, style);
  }

  if (typeof input !== "string") {
    return fallback;
  }

  const trimmed = input.trim();
  if (trimmed.length === 0) {
    return fallback;
  }

  const yearMatch = YEAR_ONLY_RE.exec(trimmed);
  if (yearMatch) {
    const yr = Number(yearMatch[1]);
    if (yr < 100 || yr > 9999) {
      return fallback;
    }
    return yearMatch[1];
  }

  const quarterMatch = YEAR_QUARTER_RE.exec(trimmed);
  if (quarterMatch) {
    const [, yrStr, q] = quarterMatch;
    const yr = Number(yrStr);
    if (yr < 100 || yr > 9999) {
      return fallback;
    }
    return style === "iso" ? `${yrStr}-Q${q}` : `Q${q} ${yrStr}`;
  }

  const monthMatch = YEAR_MONTH_RE.exec(trimmed);
  if (monthMatch) {
    const yr = Number(monthMatch[1]);
    const mo = Number(monthMatch[2]);
    if (!isValidUtcDateParts(yr, mo, 1)) {
      return fallback;
    }
    if (style === "iso") {
      return `${monthMatch[1]}-${monthMatch[2]}`;
    }
    const dt = new Date(Date.UTC(yr, mo - 1, 1));
    return style === "long"
      ? LONG_MONTH_YEAR_FMT.format(dt)
      : SHORT_MONTH_YEAR_FMT.format(dt);
  }

  const dateMatch = ISO_DATE_RE.exec(trimmed);
  if (dateMatch) {
    const yr = Number(dateMatch[1]);
    const mo = Number(dateMatch[2]);
    const dy = Number(dateMatch[3]);
    if (!isValidUtcDateParts(yr, mo, dy)) {
      return fallback;
    }
    if (style === "iso") {
      return `${dateMatch[1]}-${dateMatch[2]}-${dateMatch[3]}`;
    }
    const dt = new Date(Date.UTC(yr, mo - 1, dy));
    return formatUtcDateObject(dt, style);
  }

  const dtMatch = ISO_DATETIME_RE.exec(trimmed);
  if (dtMatch) {
    const yr = Number(dtMatch[1]);
    const mo = Number(dtMatch[2]);
    const dy = Number(dtMatch[3]);
    const hh = Number(dtMatch[4]);
    const mm = Number(dtMatch[5]);
    const ss = dtMatch[6] !== undefined ? Number(dtMatch[6]) : 0;

    if (
      !isValidUtcDateParts(yr, mo, dy) ||
      hh > 23 ||
      mm > 59 ||
      ss > 59
    ) {
      return fallback;
    }

    const ms =
      dtMatch[7] !== undefined
        ? Number(dtMatch[7].padEnd(3, "0").slice(0, 3))
        : 0;

    let offsetMinutes = 0;
    if (dtMatch[9] !== undefined) {
      const offH = Number(dtMatch[10]);
      const offM = Number(dtMatch[11]);
      if (offH > 23 || offM > 59) {
        return fallback;
      }
      offsetMinutes = (dtMatch[9] === "+" ? 1 : -1) * (offH * 60 + offM);
    }

    const utcMs = Date.UTC(yr, mo - 1, dy, hh, mm, ss, ms) - offsetMinutes * 60_000;
    const dt = new Date(utcMs);
    if (!Number.isFinite(dt.getTime())) {
      return fallback;
    }
    return formatUtcDateObject(dt, style);
  }

  return fallback;
}

function resolvePValueThresholdDecimals(
  threshold: number,
  minDecimals: number,
): number {
  let d = minDecimals;
  while (d < 20 && Number(threshold.toFixed(d)) === 0) {
    d += 1;
  }
  return d;
}

export function formatPValue(
  value: number | null | undefined,
  options?: FormatPValueOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(value)) {
    return fallback;
  }
  const normalized = normalizeNegativeZero(value);
  if (normalized < 0 || normalized > 1) {
    return fallback;
  }

  const decimals =
    options?.decimals !== undefined && isFiniteNumber(options.decimals)
      ? Math.min(20, Math.max(1, Math.trunc(options.decimals)))
      : 3;

  const defaultThreshold = 10 ** -decimals;

  let threshold = defaultThreshold;
  const rawThreshold = options?.threshold;
  if (
    rawThreshold !== undefined &&
    isFiniteNumber(rawThreshold) &&
    rawThreshold >= 1e-20 &&
    rawThreshold < 1
  ) {
    const candidateDecimals = resolvePValueThresholdDecimals(
      rawThreshold,
      decimals,
    );
    const candidateFmt = getNumberFormatter({
      minFD: candidateDecimals,
      maxFD: candidateDecimals,
      useGrouping: false,
      signDisplay: "auto",
    });
    if (/[1-9]/.test(candidateFmt.format(rawThreshold))) {
      threshold = rawThreshold;
    }
  }

  const thresholdDecimals = resolvePValueThresholdDecimals(threshold, decimals);
  const includePrefix = options?.includePrefix === true;

  const formatBelowThreshold = (): string => {
    const thresholdFmt = getNumberFormatter({
      minFD: thresholdDecimals,
      maxFD: thresholdDecimals,
      useGrouping: false,
      signDisplay: "auto",
    });
    const thresholdText = thresholdFmt.format(threshold);
    return includePrefix
      ? `p${NBSP}<${NBSP}${thresholdText}`
      : `<${NBSP}${thresholdText}`;
  };

  if (normalized < threshold) {
    return formatBelowThreshold();
  }

  const valueDecimals = Math.max(decimals, thresholdDecimals);
  const valueFmt = getNumberFormatter({
    minFD: valueDecimals,
    maxFD: valueDecimals,
    useGrouping: false,
    signDisplay: "auto",
  });
  const valueText = normalizeFormattedNumeric(valueFmt.format(normalized));
  if (!/[1-9]/.test(valueText)) {
    return formatBelowThreshold();
  }
  return includePrefix ? `p${NBSP}=${NBSP}${valueText}` : valueText;
}

export function formatBytes(
  bytes: number | null | undefined,
  options?: FormatBytesOptions,
): string {
  const fallback = options?.fallback ?? EM_DASH;
  if (!isFiniteNumber(bytes)) {
    return fallback;
  }
  const normalized = normalizeNegativeZero(bytes);
  if (normalized < 0) {
    return fallback;
  }

  const binary = options?.binary === true;
  const base = binary ? 1024 : 1000;
  const units = binary ? IEC_BYTE_UNITS : SI_BYTE_UNITS;
  const decimals =
    options?.decimals !== undefined && isFiniteNumber(options.decimals)
      ? clampFractionDigits(options.decimals)
      : 1;

  if (normalized < base) {
    const roundedBytes = Math.round(normalized);
    if (roundedBytes < base) {
      return `${formatInteger(roundedBytes)}${NBSP}${units[0]}`;
    }
    const promoted = formatNumber(1, { decimals });
    return `${promoted}${NBSP}${units[1]}`;
  }

  let unitIndex = Math.min(
    units.length - 1,
    Math.floor(Math.log(normalized) / Math.log(base)),
  );
  let scaled = normalized / base ** unitIndex;

  if (
    unitIndex < units.length - 1 &&
    Number(scaled.toFixed(decimals)) >= base
  ) {
    unitIndex += 1;
    scaled = normalized / base ** unitIndex;
  }

  return `${formatNumber(scaled, { decimals })}${NBSP}${units[unitIndex]}`;
}

const PURE_SIGNED_NUMERIC_RE = /^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/;
const CSV_FORMULA_TRIGGER_RE = /^(?:[\t\r]|[\s]*[=+\-@])/;

function escapeCsvCell(value: CsvCellValue): string {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      return "";
    }
    return String(normalizeNegativeZero(value));
  }
  if (typeof value === "boolean") {
    return String(value);
  }
  if (typeof value !== "string") {
    return "";
  }
  const trimmed = value.trim();
  const isPureSignedNumeric =
    !/^[\t\r]/.test(value) &&
    /^[\s]*[+-]/.test(value) &&
    PURE_SIGNED_NUMERIC_RE.test(trimmed) &&
    Number.isFinite(Number(trimmed));
  const text =
    CSV_FORMULA_TRIGGER_RE.test(value) && !isPureSignedNumeric
      ? `'${value}`
      : value;
  if (
    text.includes(",") ||
    text.includes('"') ||
    text.includes("\r") ||
    text.includes("\n")
  ) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

export function toCsv<T>(
  rows: readonly T[],
  columns: readonly CsvColumn<T>[],
  options?: ToCsvOptions,
): string {
  if (columns.length === 0) {
    return "";
  }

  const includeHeader = options?.includeHeader !== false;
  const includeBom = options?.includeBom === true;
  const lineEnding = options?.lineEnding ?? "\r\n";

  const lines: string[] = [];
  if (includeHeader) {
    lines.push(columns.map((col) => escapeCsvCell(col.header)).join(","));
  }

  for (const row of rows) {
    const cells = columns.map((col) => {
      const rawValue = col.value
        ? col.value(row)
        : row !== null && typeof row === "object" && Object.hasOwn(row, col.key)
          ? ((row as Record<string, unknown>)[col.key] as CsvCellValue)
          : undefined;
      return escapeCsvCell(rawValue);
    });
    lines.push(cells.join(","));
  }

  const body = lines.join(lineEnding);
  return includeBom ? `\uFEFF${body}` : body;
}

export function isSafeHttpUrl(value: unknown): value is string {
  if (typeof value !== "string") {
    return false;
  }
  const trimmed = value.trim();
  if (trimmed.length === 0) {
    return false;
  }
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

export function formatDoiHref(doi: string): string {
  const trimmed = typeof doi === "string" ? doi.trim() : "";
  return `https://doi.org/${encodeURI(trimmed)}`;
}

function sanitizeDownloadFilename(filename: string): string {
  const raw = typeof filename === "string" ? filename : "";
  const cleaned = raw
    .replace(/[\x00-\x1f\x7f]/g, "")
    .replace(/[\\/:*?"<>|]/g, "")
    .replace(/\.{2,}/g, "")
    .trim()
    .replace(/^[\s.]+|[\s.]+$/g, "");
  return cleaned.length > 0 ? cleaned : "download.txt";
}

export function triggerClientDownload(
  filename: string,
  content: string | Blob,
  mimeType?: string,
): boolean {
  if (
    typeof window === "undefined" ||
    typeof document === "undefined" ||
    !document.body ||
    typeof URL === "undefined" ||
    typeof URL.createObjectURL !== "function"
  ) {
    return false;
  }

  const safeName = sanitizeDownloadFilename(filename);
  let objectUrl: string | null = null;
  let anchor: HTMLAnchorElement | null = null;

  try {
    const blob =
      content instanceof Blob
        ? content
        : new Blob([content], { type: mimeType ?? "text/plain;charset=utf-8" });

    objectUrl = URL.createObjectURL(blob);
    anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = safeName;
    anchor.rel = "noopener";
    anchor.style.display = "none";

    document.body.appendChild(anchor);
    anchor.click();
    return true;
  } catch {
    return false;
  } finally {
    if (anchor) {
      try {
        anchor.remove();
      } catch {
        // Ignore cleanup errors on detached nodes.
      }
    }
    if (objectUrl !== null && typeof URL.revokeObjectURL === "function") {
      const urlToRevoke = objectUrl;
      window.setTimeout(() => {
        try {
          URL.revokeObjectURL(urlToRevoke);
        } catch {
          // Ignore revocation errors after document teardown.
        }
      }, 1000);
    }
  }
}
