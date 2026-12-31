import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import type { JSX } from "react";
import {
  DcoAlluvialFlow,
  DcoBarChart,
  blastRadiusFlowsToAlluvialProps,
  severityToTone,
  type DcoBarDatum,
  type WatercolourTone,
} from "@/components/charts";
import { getAuditSummary, getStudiesIndex } from "@/lib/data";
import { EM_DASH, formatDateUtc, formatInteger, formatPercent } from "@/lib/format";
import type { EpistemicTier, FlagSeverity } from "@/lib/types";
import { AuditHubClient } from "../_components/AuditHubClient";
import { QuickJumpHydratorClient } from "../_components/QuickJumpHydratorClient";

export const metadata: Metadata = {
  title: "Changes Needed & Integrity Audit",
  description:
    "Forensic six-pillar integrity audit of 1,000 landmark economics and finance papers, tiered transparently by epistemic provenance with flag distributions, discipline rates and blast-radius flows.",
};

interface FlagCodeDisplaySpec {
  readonly shortLabel: string;
  readonly severity: FlagSeverity;
}

const FLAG_CODE_DISPLAY: Readonly<Record<string, FlagCodeDisplaySpec>> = {
  PRE_MANDATORY_DATA_POLICY_ERA: {
    shortLabel: "Pre-data-policy era",
    severity: "INFO",
  },
  CITATION_METADATA_DISCREPANCY: {
    shortLabel: "Citation metadata gap",
    severity: "INFO",
  },
  LOW_REFERENCE_RESOLUTION: {
    shortLabel: "Low reference DOI rate",
    severity: "LOW",
  },
  PUBLISHED_COMMENT_REPLY_DEBATE: {
    shortLabel: "Published debate",
    severity: "MEDIUM",
  },
  REGIME_EXTRAPOLATION_FALLACY: {
    shortLabel: "Regime extrapolation",
    severity: "MEDIUM",
  },
  LIVE_REPLICATED_CONFIRMED: {
    shortLabel: "Live rep: confirmed",
    severity: "INFO",
  },
  CONTESTED_REPLICATION_RECORD: {
    shortLabel: "Contested replication",
    severity: "HIGH",
  },
  LIVE_REPLICATED_REGIME_SHIFTED: {
    shortLabel: "Live rep: regime shifted",
    severity: "MEDIUM",
  },
  MULTIPLE_TESTING_DECAY_RISK: {
    shortLabel: "Multiple-testing risk",
    severity: "MEDIUM",
  },
  LIVE_REPLICATED_REFUTED: {
    shortLabel: "Live rep: reversed",
    severity: "HIGH",
  },
  FORMAL_CORRIGENDUM_ERRATUM: {
    shortLabel: "Corrigendum / erratum",
    severity: "MEDIUM",
  },
  SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS: {
    shortLabel: "Survivorship / selection",
    severity: "MEDIUM",
  },
  LIVE_REPLICATED_PARTIAL: {
    shortLabel: "Live rep: attenuated",
    severity: "INFO",
  },
  SMALL_N_OR_SINGLE_REGIME_POWER: {
    shortLabel: "Small-N / single regime",
    severity: "LOW",
  },
  CITES_RETRACTED_WORK: {
    shortLabel: "Cites retracted work",
    severity: "HIGH",
  },
  CORRELATION_CAUSATION_GAP: {
    shortLabel: "Correlation vs causation",
    severity: "MEDIUM",
  },
  DOCUMENTED_DATA_CODING_ERROR: {
    shortLabel: "Data / coding error",
    severity: "CRITICAL",
  },
  REVERSE_CAUSALITY_ENDOGENEITY: {
    shortLabel: "Reverse causality risk",
    severity: "MEDIUM",
  },
  LIVE_REPLICATED_DATA_REVISED: {
    shortLabel: "Live rep: data revised",
    severity: "HIGH",
  },
};

const FIELD_SHORT_LABELS: Readonly<Record<string, string>> = {
  "Energy, Climate & Structural Change": "Energy & Climate",
  "Trade, FX & International Macro": "Trade, FX & Intl Macro",
  "Fiscal Policy & Public Finance": "Fiscal & Public Finance",
  "Labor Markets & Demographics": "Labour & Demographics",
  "Inequality & Wealth Distribution": "Inequality & Wealth",
  "Asset Pricing & Corporate Finance": "Asset Pricing & Corp Fin",
  "Macroeconomic Growth & Institutions": "Macro Growth & Inst.",
  "Banking, Credit & Financial Crises": "Banking & Crises",
  "Industrial Organization & Behavioral": "Ind. Org. & Behavioural",
  "Inflation, Monetary Policy & Cycles": "Monetary Policy & Cycles",
  "Econometrics & Methods": "Econometrics & Methods",
  "Microeconomic Theory & Game Theory": "Micro & Game Theory",
};

interface EpistemicTierCard {
  readonly tier: EpistemicTier;
  readonly group: string;
  readonly guidance: string;
}

const EPISTEMIC_TIER_FRAMEWORK: readonly EpistemicTierCard[] = [
  {
    tier: "Official Retraction / Publisher Notice",
    group: "Tier 1 · Formal publisher record",
    guidance:
      "Publisher retractions, expressions of concern and formal corrigenda verified via Retraction Watch and Crossref updates.",
  },
  {
    tier: "Published Peer-Reviewed Critique / Coding Error",
    group: "Tier 2 · Peer-reviewed scrutiny",
    guidance:
      "Documented data or spreadsheet coding errors, contested replication records and formal comment–reply exchanges published in scholarly venues.",
  },
  {
    tier: "Live Empirical Replication Divergence",
    group: "Tier 3 · Modern data re-estimation",
    guidance:
      "Direct re-testing against updated public series showing whether an empirical relationship holds, attenuates, regime-shifts or reverses.",
  },
  {
    tier: "Automated Bibliographic / Reference Check",
    group: "Tier 4 · Bibliographic provenance",
    guidance:
      "Automated verification of cited retracted works, post-1995 DOI resolution rates and cross-database citation discrepancies.",
  },
  {
    tier: "Evidence-Grounded Methodological Risk",
    group: "Tier 5 · Contextual risk note",
    guidance:
      "Structural caveats such as pre-mandatory data-policy era, multiple-testing decay or single-regime power — methodological context, never an allegation of misconduct.",
  },
];

function toneForFlagCode(code: string): WatercolourTone {
  const spec = Object.hasOwn(FLAG_CODE_DISPLAY, code)
    ? FLAG_CODE_DISPLAY[code]
    : null;
  if (!spec) {
    return "stone";
  }
  if (spec.severity === "INFO") {
    return "stone";
  }
  return severityToTone(spec.severity);
}

function AuditHubFallback({ total }: { total: number }): JSX.Element {
  return (
    <div className="border-y border-dco-gridline bg-dco-paper px-6 py-8">
      <p className="dco-kicker">Preparing Forensic Dossier</p>
      <p className="mt-2 text-base text-dco-ink-quiet">
        {`Loading ${formatInteger(total)} flagged study records and severity tiers.`}
      </p>
    </div>
  );
}

export default async function AuditPage(): Promise<JSX.Element> {
  const [auditSummary, studies] = await Promise.all([
    getAuditSummary(),
    getStudiesIndex(),
  ]);

  const flaggedStudies = studies.filter((study) => study.flag_count > 0);
  const totalAudited = auditSummary?.total_audited ?? studies.length;
  const totalFlagged = auditSummary?.total_flagged ?? flaggedStudies.length;
  const totalFlagsEmitted =
    auditSummary?.total_flags_emitted ??
    Object.values(auditSummary?.flag_code_counts ?? {}).reduce(
      (sum, count) => sum + count,
      0,
    );

  const criticalCount = studies.filter(
    (study) => study.audit_status === "Retracted / Major Data Error",
  ).length;
  const changesNeededCount = studies.filter(
    (study) => study.audit_status === "Changes Needed / Contested",
  ).length;
  const criticalOrChangesTotal = criticalCount + changesNeededCount;
  const regimeOrMethodCount = studies.filter(
    (study) => study.audit_status === "Regime Shifted / Method Flags",
  ).length;
  const directRetractionCount = studies.filter(
    (study) => study.has_retraction,
  ).length;
  const codingErrorCount =
    auditSummary?.flag_code_counts.DOCUMENTED_DATA_CODING_ERROR ?? 0;

  const flagCodeEntries = Object.entries(
    auditSummary?.flag_code_counts ?? {},
  ).sort((a, b) => b[1] - a[1]);

  const flagCodeBars: DcoBarDatum[] = flagCodeEntries.map(([code, count]) => {
    const spec = Object.hasOwn(FLAG_CODE_DISPLAY, code)
      ? FLAG_CODE_DISPLAY[code]
      : null;
    return {
      id: code,
      label: spec ? spec.shortLabel : code.slice(0, 26),
      value: count,
      tone: toneForFlagCode(code),
    };
  });

  const fieldRates = auditSummary?.field_flag_rates ?? [];
  const fieldRateBars: DcoBarDatum[] = fieldRates.map((row) => ({
    id: row.field,
    label: Object.hasOwn(FIELD_SHORT_LABELS, row.field)
      ? FIELD_SHORT_LABELS[row.field]
      : row.field.slice(0, 26),
    // FieldFlagRate.flag_rate is a 0..1 proportion; DcoBarChart expects 0..100 percentage points.
    value: row.flag_rate * 100,
    tone:
      row.critical > 0
        ? "rose"
        : row.flag_rate >= 0.7
          ? "peach"
          : row.flag_rate >= 0.5
            ? "slate"
            : "stone",
  }));

  const mappedBlastRadiusFlows = (auditSummary?.blast_radius_flows ?? []).map(
    (flow) => ({
      ...flow,
      target: Object.hasOwn(FIELD_SHORT_LABELS, flow.target)
        ? FIELD_SHORT_LABELS[flow.target]
        : flow.target,
    }),
  );

  const alluvialProps =
    mappedBlastRadiusFlows.length > 0
      ? blastRadiusFlowsToAlluvialProps(mappedBlastRadiusFlows)
      : null;

  const auditTimestamp = formatDateUtc(auditSummary?.generated_at, {
    style: "short",
  });

  return (
    <div className="space-y-12">
      <QuickJumpHydratorClient />

      {/* Editorial Header */}
      <section aria-labelledby="audit-hub-heading" className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-dco-gridline pb-3">
          <p className="dco-kicker">Forensic Audit Hub · Six Pillars</p>
          <p className="text-xs text-dco-ink-subtitle">
            Audit snapshot compiled{" "}
            <span className="dco-mono-stat text-dco-ink-quiet">
              {auditTimestamp}
            </span>
          </p>
        </div>

        <h1
          id="audit-hub-heading"
          className="dco-headline text-dco-ink-primary"
        >
          Papers needing changes across one thousand studies
        </h1>

        <p className="dco-subtitle max-w-[66ch]">
          Every paper in the top-cited corpus has been checked across six
          independent audit pillars. Across all{" "}
          {formatInteger(totalAudited)} studies,{" "}
          {formatInteger(directRetractionCount)} carry an official publisher
          retraction, {formatInteger(codingErrorCount)} carry documented
          peer-reviewed coding errors, and {formatInteger(changesNeededCount)}{" "}
          carry contested replication records, formal corrigenda/errata,
          retracted citations or reversed live replications.
        </p>
      </section>

      {/* Headline Counters */}
      <section aria-label="Audit summary counters">
        <dl className="grid grid-cols-1 border-y border-dco-gridline sm:grid-cols-2 lg:grid-cols-4">
          <div className="min-w-0 border-b border-dco-gridline py-5 sm:border-r sm:pr-6 lg:border-b-0">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Papers audited
            </dt>
            <dd className="dco-display mt-1.5 text-dco-ink-primary">
              {formatInteger(totalAudited)}
            </dd>
            <dd className="mt-1.5 text-sm text-dco-ink-quiet">
              100% coverage across six bibliographic, statistical and
              replication pillars.
            </dd>
          </div>

          <div className="min-w-0 border-b border-dco-gridline py-5 sm:pl-6 lg:border-b-0 lg:border-r lg:px-6">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Critical or changes needed
            </dt>
            <dd className="dco-display mt-1.5 text-dco-rose-ink">
              {formatInteger(criticalOrChangesTotal)}
            </dd>
            <dd className="mt-1.5 text-sm text-dco-ink-quiet">
              {`${formatInteger(criticalCount)} coding-error critical records + ${formatInteger(changesNeededCount)} changes needed / contested (${formatInteger(directRetractionCount)} official retractions).`}
            </dd>
          </div>

          <div className="min-w-0 border-b border-dco-gridline py-5 sm:border-b-0 sm:border-r sm:pr-6 lg:border-r lg:px-6">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Regime or method flags
            </dt>
            <dd className="dco-display mt-1.5 text-dco-slate-ink">
              {formatInteger(regimeOrMethodCount)}
            </dd>
            <dd className="mt-1.5 text-sm text-dco-ink-quiet">
              Empirical findings that evolved across macro regimes or carry
              medium-severity econometric caveats.
            </dd>
          </div>

          <div className="min-w-0 py-5 sm:pl-6">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Papers with any audit note
            </dt>
            <dd className="dco-display mt-1.5 text-dco-ink-primary">
              {formatInteger(totalFlagged)}
            </dd>
            <dd className="mt-1.5 text-sm text-dco-ink-quiet">
              {`${formatInteger(totalFlagsEmitted)} total flags emitted (including ${formatInteger(auditSummary?.severity_counts.INFO ?? 0)} informational context notes).`}
            </dd>
          </div>
        </dl>
      </section>

      {/* Mandatory Epistemic Provenance Tiers Framework */}
      <section
        aria-labelledby="epistemic-tiers-heading"
        className="space-y-4 border-b border-dco-gridline pb-8"
      >
        <div>
          <p className="dco-kicker">Epistemic Standard</p>
          <h2
            id="epistemic-tiers-heading"
            className="mt-1 text-2xl font-semibold text-dco-ink-primary"
          >
            Five explicit epistemic provenance tiers
          </h2>
          <p className="dco-prose mt-2 text-dco-ink-quiet">
            Every flag in this observatory is bound to one of five verifiable
            provenance tiers so formal publisher actions and peer-reviewed
            coding corrections are never conflated with automated citation
            checks or historical methodological context.
          </p>
        </div>

        <ol className="grid grid-cols-1 gap-6 border-t border-dco-gridline pt-5 md:grid-cols-2 lg:grid-cols-5">
          {EPISTEMIC_TIER_FRAMEWORK.map((item) => (
            <li key={item.tier} className="min-w-0 space-y-1.5">
              <p className="dco-mono-stat text-xs text-dco-ink-subtitle">
                {item.group}
              </p>
              <h3 className="text-sm font-semibold leading-snug text-dco-ink-primary">
                {item.tier}
              </h3>
              <p className="text-xs leading-relaxed text-dco-ink-quiet">
                {item.guidance}
              </p>
            </li>
          ))}
        </ol>
      </section>

      {/* Visual Plate 1 & Plate 2: Flag Codes + Field Flag Rates */}
      <section
        aria-label="Audit flag distributions by code and discipline"
        className="space-y-10"
      >
        <DcoBarChart
          variant="hbar"
          data={flagCodeBars}
          decimals={0}
          showDirectLabels={true}
          kicker="Flag Taxonomy"
          headline="Audit flags emitted across nineteen canonical codes"
          subtitle="Rose marks critical coding errors, muted peach marks high or medium scrutiny flags, slate marks low-severity checks and warm stone marks informational context notes"
          provenance={`Data: DCo Economic Canon audit summary (${formatInteger(totalFlagsEmitted)} flags across ${formatInteger(totalAudited)} studies).`}
          headingAs="h2"
          srTable={{
            caption: "Count of emitted audit flags by canonical flag code",
            headers: ["Flag code", "Label", "Severity", "Flags"],
            rows: flagCodeEntries.map(([code, count]) => {
              const spec = Object.hasOwn(FLAG_CODE_DISPLAY, code)
                ? FLAG_CODE_DISPLAY[code]
                : null;
              return [
                code,
                spec ? spec.shortLabel : code,
                spec ? spec.severity : "INFO",
                formatInteger(count),
              ];
            }),
          }}
        />

        <DcoBarChart
          variant="hbar"
          data={fieldRateBars}
          valueIsPercent={true}
          decimals={1}
          showDirectLabels={true}
          kicker="Disciplinary Distribution"
          headline="Share of studies carrying at least one audit flag"
          subtitle="Percentage of top-cited papers in each field carrying one or more recorded audit notes across all five epistemic tiers"
          provenance="Data: DCo Economic Canon discipline-level audit summary."
          headingAs="h2"
          srTable={{
            caption: "Share of audited papers with at least one audit flag by discipline",
            headers: ["Discipline", "Flagged", "Total", "Flag rate"],
            rows: fieldRates.map((row) => [
              row.field,
              formatInteger(row.flagged),
              formatInteger(row.total),
              formatPercent(row.flag_rate, { isRatio: true, decimals: 1 }),
            ]),
          }}
        />
      </section>

      {/* Visual Plate 3: Blast Radius Alluvial Flow */}
      {alluvialProps?.nodes &&
      alluvialProps.nodes.length > 0 &&
      alluvialProps.links ? (
        <section aria-label="Audit blast radius flow">
          <DcoAlluvialFlow
            nodes={alluvialProps.nodes}
            links={alluvialProps.links}
            columnLabels={["Flag Category", "Audit Pillar", "Affected Fields"]}
            valueUnit="flags"
            valueUnitSingular="flag"
            kicker="Blast-Radius Topology"
            headline="Non-informational audit flags traced from cause to discipline"
            subtitle="Flow ribbons connect critical, high, medium and low severity flag categories through their audit pillar to affected economic disciplines"
            provenance="Data: DCo Economic Canon blast-radius flow table (excluding INFO context notes)."
            srTable={{
              caption:
                "Non-informational audit flags traced from flag category through audit pillar to affected economic discipline",
              headers: [
                "Flag category",
                "Audit pillar",
                "Affected discipline",
                "Severity",
                "Flags",
              ],
              rows: mappedBlastRadiusFlows.map((flow) => [
                flow.source,
                flow.intermediary,
                flow.target,
                flow.severity ?? EM_DASH,
                formatInteger(flow.value),
              ]),
            }}
            headingAs="h2"
          />
        </section>
      ) : null}

      {/* Filterable Severity-Tiered Audit Dossier */}
      <Suspense fallback={<AuditHubFallback total={flaggedStudies.length} />}>
        <AuditHubClient flaggedStudies={flaggedStudies} />
      </Suspense>

      {/* Bulk Audit Downloads Footer Callout */}
      <section
        aria-label="Bulk audit dataset downloads"
        className="flex flex-wrap items-center justify-between gap-4 border-t border-dco-gridline pt-6 text-sm text-dco-ink-quiet"
      >
        <div className="max-w-[64ch] space-y-1">
          <p className="font-semibold text-dco-ink-primary">
            Download the complete flag-level audit dataset
          </p>
          <p>
            Every one of the {formatInteger(totalFlagsEmitted)} emitted flags
            with verbatim evidence payloads, epistemic provenance tiers and
            source URLs is archived in machine-readable CSV and JSON formats.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <a
            href="/data/downloads/audit-flags.csv"
            download
            className="dco-btn-secondary"
          >
            Download audit-flags.csv
          </a>
          <a
            href="/data/downloads/audit-flags.json"
            download
            className="dco-btn-secondary"
          >
            Download audit-flags.json
          </a>
          <Link href="/methodology#downloads" className="dco-btn-secondary">
            Methodology & checksums →
          </Link>
        </div>
      </section>
    </div>
  );
}
