import type { JSX } from "react";
import type {
  AuditStatus,
  FlagSeverity,
  ReplicationVerdict,
} from "@/lib/types";

export const STATUS_BADGE_VARIANTS = Object.freeze([
  "verified",
  "evolved",
  "partial",
  "reversed",
  "structural",
  "clean",
  "erratum",
  "changes_needed",
  "critical",
] as const);

export type StatusBadgeVariant = (typeof STATUS_BADGE_VARIANTS)[number];

export type StatusBadgeTone = "sage" | "peach" | "rose" | "slate" | "stone";

export interface StatusBadgeSpec {
  readonly variant: StatusBadgeVariant;
  readonly glyph: string;
  readonly label: string;
  readonly tone: StatusBadgeTone;
  readonly bgClass: string;
  readonly textClass: string;
  readonly borderClass: string;
  readonly hex: {
    readonly bg: string;
    readonly text: string;
    readonly border: string;
  };
}

function freezeBadgeSpec(spec: StatusBadgeSpec): StatusBadgeSpec {
  return Object.freeze({
    ...spec,
    hex: Object.freeze({ ...spec.hex }),
  });
}

export const STATUS_BADGE_CONFIG: Readonly<
  Record<StatusBadgeVariant, StatusBadgeSpec>
> = Object.freeze({
  verified: freezeBadgeSpec({
    variant: "verified",
    glyph: "\u25CF", // ●
    label: "Verified",
    tone: "sage",
    bgClass: "bg-dco-sage-tint",
    textClass: "text-dco-sage-ink",
    borderClass: "border-dco-sage-wash",
    hex: { bg: "#E4EFE7", text: "#2B5439", border: "#A5C8AE" },
  }),
  evolved: freezeBadgeSpec({
    variant: "evolved",
    glyph: "\u25D0", // ◐
    label: "Evolved",
    tone: "peach",
    bgClass: "bg-dco-peach-tint",
    textClass: "text-dco-peach-ink",
    borderClass: "border-dco-peach-wash",
    hex: { bg: "#FAF1EA", text: "#8C4E2B", border: "#EDB18E" },
  }),
  partial: freezeBadgeSpec({
    variant: "partial",
    glyph: "\u25D1", // ◑
    label: "Partial",
    tone: "peach",
    bgClass: "bg-dco-peach-tint",
    textClass: "text-dco-peach-ink",
    borderClass: "border-dco-peach-wash",
    hex: { bg: "#FAF1EA", text: "#8C4E2B", border: "#EDB18E" },
  }),
  reversed: freezeBadgeSpec({
    variant: "reversed",
    glyph: "\u2715", // ✕
    label: "Reversed",
    tone: "rose",
    bgClass: "bg-dco-rose-tint",
    textClass: "text-dco-rose-ink",
    borderClass: "border-dco-rose-wash",
    hex: { bg: "#F4E4E7", text: "#8A3A47", border: "#CF9AA3" },
  }),
  structural: freezeBadgeSpec({
    variant: "structural",
    glyph: "\u25CB", // ○
    label: "Structural",
    tone: "slate",
    bgClass: "bg-dco-slate-tint",
    textClass: "text-dco-slate-ink",
    borderClass: "border-dco-slate-wash",
    hex: { bg: "#EBF0F4", text: "#2F4858", border: "#9FB3C2" },
  }),
  clean: freezeBadgeSpec({
    variant: "clean",
    glyph: "\u2014", // —
    label: "Clean",
    tone: "stone",
    bgClass: "bg-dco-stone-soft",
    textClass: "text-dco-ink-quiet",
    borderClass: "border-dco-stone",
    hex: { bg: "#ECEAE4", text: "#55524D", border: "#D4D1C8" },
  }),
  erratum: freezeBadgeSpec({
    variant: "erratum",
    glyph: "\u25B3", // △
    label: "Erratum / Ref",
    tone: "slate",
    bgClass: "bg-dco-slate-tint",
    textClass: "text-dco-slate-ink",
    borderClass: "border-dco-slate-wash",
    hex: { bg: "#EBF0F4", text: "#2F4858", border: "#9FB3C2" },
  }),
  changes_needed: freezeBadgeSpec({
    variant: "changes_needed",
    glyph: "\u25B2", // ▲
    label: "Changes Needed",
    tone: "peach",
    bgClass: "bg-dco-peach-tint",
    textClass: "text-dco-peach-ink",
    borderClass: "border-dco-peach-wash",
    hex: { bg: "#FAF1EA", text: "#8C4E2B", border: "#EDB18E" },
  }),
  critical: freezeBadgeSpec({
    variant: "critical",
    glyph: "\u25C6", // ◆
    label: "Critical Flag",
    tone: "rose",
    bgClass: "bg-dco-rose-tint",
    textClass: "text-dco-rose-ink",
    borderClass: "border-dco-rose-wash",
    hex: { bg: "#F4E4E7", text: "#8A3A47", border: "#CF9AA3" },
  }),
});

const VERDICT_TO_VARIANT: Readonly<
  Record<ReplicationVerdict, StatusBadgeVariant>
> = Object.freeze({
  Confirmed: "verified",
  "Regime Shifted / Evolved": "evolved",
  "Partially Confirmed / Attenuated": "partial",
  "Refuted / Reversed": "reversed",
  "Data Revised / Method Contested": "changes_needed",
});

const AUDIT_STATUS_TO_VARIANT: Readonly<
  Record<AuditStatus, StatusBadgeVariant>
> = Object.freeze({
  "Verified / Low Risk": "clean",
  "Regime Shifted / Method Flags": "erratum",
  "Changes Needed / Contested": "changes_needed",
  "Retracted / Major Data Error": "critical",
});

const SEVERITY_TO_VARIANT: Readonly<Record<FlagSeverity, StatusBadgeVariant>> =
  Object.freeze({
    CRITICAL: "critical",
    HIGH: "changes_needed",
    MEDIUM: "changes_needed",
    LOW: "erratum",
    INFO: "erratum",
  });

function isKnownVariant(value: unknown): value is StatusBadgeVariant {
  return (
    typeof value === "string" && Object.hasOwn(STATUS_BADGE_CONFIG, value)
  );
}

function isKnownVerdict(value: unknown): value is ReplicationVerdict {
  return (
    typeof value === "string" && Object.hasOwn(VERDICT_TO_VARIANT, value)
  );
}

function isKnownAuditStatus(value: unknown): value is AuditStatus {
  return (
    typeof value === "string" && Object.hasOwn(AUDIT_STATUS_TO_VARIANT, value)
  );
}

function isKnownSeverity(value: unknown): value is FlagSeverity {
  return (
    typeof value === "string" && Object.hasOwn(SEVERITY_TO_VARIANT, value)
  );
}

export function mapVerdictToVariant(
  verdict: ReplicationVerdict,
): StatusBadgeVariant {
  if (isKnownVerdict(verdict)) {
    return VERDICT_TO_VARIANT[verdict];
  }
  return "clean";
}

export function mapAuditStatusToVariant(
  status: AuditStatus,
): StatusBadgeVariant {
  if (isKnownAuditStatus(status)) {
    return AUDIT_STATUS_TO_VARIANT[status];
  }
  return "clean";
}

export function mapSeverityToVariant(
  severity: FlagSeverity,
): StatusBadgeVariant {
  if (isKnownSeverity(severity)) {
    return SEVERITY_TO_VARIANT[severity];
  }
  return "clean";
}

export interface StatusBadgeResolutionInput {
  variant?: StatusBadgeVariant | null;
  verdict?: ReplicationVerdict | null;
  auditStatus?: AuditStatus | null;
  severity?: FlagSeverity | null;
}

interface ResolvedBadgeSelection {
  readonly variant: StatusBadgeVariant;
  readonly sourceTitle?: string;
}

function resolveBadgeSelection(
  input: StatusBadgeResolutionInput | null | undefined,
): ResolvedBadgeSelection {
  if (!input || typeof input !== "object") {
    return { variant: "clean" };
  }
  if (isKnownVariant(input.variant)) {
    return { variant: input.variant };
  }
  if (isKnownVerdict(input.verdict)) {
    return {
      variant: VERDICT_TO_VARIANT[input.verdict],
      sourceTitle: input.verdict,
    };
  }
  if (isKnownAuditStatus(input.auditStatus)) {
    return {
      variant: AUDIT_STATUS_TO_VARIANT[input.auditStatus],
      sourceTitle: input.auditStatus,
    };
  }
  if (isKnownSeverity(input.severity)) {
    return {
      variant: SEVERITY_TO_VARIANT[input.severity],
      sourceTitle: input.severity,
    };
  }
  return { variant: "clean" };
}

export function resolveStatusBadgeVariant(
  input: StatusBadgeResolutionInput,
): StatusBadgeVariant {
  return resolveBadgeSelection(input).variant;
}

export interface StatusBadgeProps extends StatusBadgeResolutionInput {
  /** Optional text override; keeps the locked geometric glyph and DCO colour triple. */
  label?: string;
  /** Optional tooltip title; defaults to the full source domain string when mapped from verdict, auditStatus, or severity. */
  title?: string;
  size?: "sm" | "md";
  className?: string;
}

const SIZE_CLASSES: Readonly<Record<"sm" | "md", string>> = Object.freeze({
  sm: "px-2 py-0.5 text-[0.8125rem]",
  md: "px-2.5 py-1 text-[0.875rem]",
});

export function StatusBadge({
  variant,
  verdict,
  auditStatus,
  severity,
  label,
  title,
  size = "sm",
  className,
}: StatusBadgeProps): JSX.Element {
  const selection = resolveBadgeSelection({
    variant,
    verdict,
    auditStatus,
    severity,
  });
  const spec = STATUS_BADGE_CONFIG[selection.variant];
  const resolvedLabel =
    typeof label === "string" && label.trim().length > 0
      ? label.trim()
      : spec.label;
  const resolvedTitle =
    typeof title === "string" && title.trim().length > 0
      ? title.trim()
      : selection.sourceTitle;
  const sizeClass = size === "md" ? SIZE_CLASSES.md : SIZE_CLASSES.sm;

  const classes = [
    "inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-[2px] border font-medium leading-[1.3]",
    sizeClass,
    spec.bgClass,
    spec.textClass,
    spec.borderClass,
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <span data-variant={spec.variant} title={resolvedTitle} className={classes}>
      <span aria-hidden="true" className="leading-none">
        {spec.glyph}
      </span>
      <span>{resolvedLabel}</span>
    </span>
  );
}
