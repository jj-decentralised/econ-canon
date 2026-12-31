import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";
import {
  DcoParallelBands,
  evolutionToParallelBandsProps,
} from "@/components/charts";
import { StatusBadge } from "@/components/layout";
import {
  getEvolutionData,
  getReplicationsIndex,
  getStudiesIndex,
  getSummary,
} from "@/lib/data";
import {
  EM_DASH,
  NBSP,
  formatDateUtc,
  formatInteger,
  formatPercent,
  formatWithUnit,
} from "@/lib/format";
import type { ReplicationSummary, StudyIndexItem } from "@/lib/types";
import { QuickJumpHydratorClient } from "./_components/QuickJumpHydratorClient";

export const metadata: Metadata = {
  title: {
    absolute:
      "Economic Canon \u2014 Audit & Live Replication Observatory | Decentralised.co",
  },
  description:
    "Forensic integrity audit of the 1,000 most-cited economics and finance papers alongside 70 live empirical replications against public FRED, World Bank, IMF, BIS and Our World in Data series.",
};

export default async function HomePage(): Promise<JSX.Element> {
  const [summary, studies, replications, evolution] = await Promise.all([
    getSummary(),
    getStudiesIndex(),
    getReplicationsIndex(),
    getEvolutionData(),
  ]);

  const corpusCount = summary?.corpus_count ?? studies.length;
  const criticalCount =
    summary?.critical_count ??
    studies.filter((study) => study.highest_severity === "CRITICAL").length;
  const changesNeededCount =
    summary?.flagged_changes_needed_count ??
    studies.filter(
      (study) =>
        study.audit_status === "Retracted / Major Data Error" ||
        study.audit_status === "Changes Needed / Contested",
    ).length;
  const contestedOnlyCount = Math.max(0, changesNeededCount - criticalCount);

  const replicationsCount = summary?.replications_count ?? replications.length;
  const shiftedCount =
    summary?.verdict_counts["Regime Shifted / Evolved"] ??
    replications.filter((rep) => rep.verdict === "Regime Shifted / Evolved").length;
  const reversedCount =
    summary?.verdict_counts["Refuted / Reversed"] ??
    replications.filter((rep) => rep.verdict === "Refuted / Reversed").length;
  const confirmedCount =
    summary?.verdict_counts.Confirmed ??
    replications.filter((rep) => rep.verdict === "Confirmed").length;
  const shiftedOrReversedCount = shiftedCount + reversedCount;
  const shiftedOrReversedRatio =
    replicationsCount > 0 ? shiftedOrReversedCount / replicationsCount : 0;

  const studyBySlug = new Map<string, StudyIndexItem>(
    studies.map((study) => [study.slug, study]),
  );
  const replicationBySlug = new Map<string, ReplicationSummary>(
    replications.map((rep) => [rep.slug, rep]),
  );

  const spotlightAuditStudies: StudyIndexItem[] = (
    summary?.spotlight_audit_slugs ?? []
  )
    .map((slug) => studyBySlug.get(slug))
    .filter((item): item is StudyIndexItem => item !== undefined);

  const spotlightReplications: ReplicationSummary[] = (
    summary?.spotlight_replication_slugs ?? []
  )
    .map((slug) => replicationBySlug.get(slug))
    .filter((item): item is ReplicationSummary => item !== undefined);

  const regimes = evolution?.regimes ?? [];
  const latestObservationLabel = formatDateUtc(
    summary?.data_freshness.latest_observation_date ??
      summary?.data_freshness.replications_as_of ??
      summary?.generated_at,
    { style: "short" },
  );
  const auditDateLabel = formatDateUtc(
    summary?.data_freshness.audit_as_of ?? summary?.generated_at,
    { style: "short" },
  );
  const retractionWatchRows = summary?.data_freshness.retraction_watch_rows;

  const parallelBandsProps = evolution
    ? evolutionToParallelBandsProps(evolution, {
        focalBandId: "us-cpi-inflation",
        bandTones: {
          "us-cpi-inflation": "rose",
        },
      })
    : null;

  const parallelBandsSrTable =
    evolution && evolution.parallel_bands.length > 0
      ? {
          caption:
            "Six post-war macroeconomic gauges with earliest and latest observed values and data sources",
          headers: [
            "Macroeconomic gauge",
            "Earliest observation",
            "Latest observation",
            "Data source",
          ] as const,
          rows: evolution.parallel_bands.map((band) => {
            const validPoints = band.points.filter(
              (pt): pt is { year: number; value: number } =>
                typeof pt.value === "number" && Number.isFinite(pt.value),
            );
            const earliest = validPoints[0];
            const latest = validPoints[validPoints.length - 1];
            const earliestLabel = earliest
              ? `${formatWithUnit(earliest.value, band.unit, { decimals: 1 })} (${earliest.year})`
              : EM_DASH;
            const latestLabel = latest
              ? `${formatWithUnit(latest.value, band.unit, { decimals: 1 })} (${latest.year})`
              : EM_DASH;
            return [
              band.title,
              earliestLabel,
              latestLabel,
              band.provider_attribution,
            ] as const;
          }),
        }
      : undefined;

  return (
    <div className="space-y-12 lg:space-y-16">
      <QuickJumpHydratorClient />

      {/* Editorial Broadsheet Thesis Deck (Zero passive search inputs) */}
      <section aria-labelledby="home-thesis-heading" className="space-y-6">
        <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-dco-gridline pb-3">
          <p className="dco-kicker">Archival Empirical Observatory</p>
          <p className="text-xs text-dco-ink-subtitle">
            Audit ledger updated{" "}
            <span className="dco-mono-stat text-dco-ink-quiet">
              {auditDateLabel}
            </span>
            {" · "}Live macro series through{" "}
            <span className="dco-mono-stat text-dco-ink-quiet">
              {latestObservationLabel}
            </span>
          </p>
        </div>

        <div className="max-w-4xl space-y-4">
          <h1
            id="home-thesis-heading"
            className="dco-headline text-dco-ink-primary"
          >
            One thousand landmark economic studies audited and re-tested
          </h1>
          <p className="dco-subtitle max-w-[64ch]">
            Every top-cited economics and finance paper cross-checked for
            retractions, reference integrity, peer-reviewed critiques and
            methodological caveats, paired with live empirical replications
            against current public macroeconomic data.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <Link href="/audit" className="dco-btn-primary">
            Inspect papers needing changes
          </Link>
          <Link href="/studies" className="dco-btn-secondary">
            {`Browse ${formatInteger(corpusCount)}${NBSP}studies`}
          </Link>
          <Link href="/replications" className="dco-btn-secondary">
            {`Explore ${formatInteger(replicationsCount)}${NBSP}replications`}
          </Link>
        </div>
      </section>

      {/* Monumental Big-Number Hairline Plates */}
      <section aria-label="Observatory headline counts">
        <dl className="grid grid-cols-1 border-y border-dco-gridline sm:grid-cols-2 lg:grid-cols-4">
          <div className="min-w-0 border-b border-dco-gridline py-6 sm:border-r sm:pr-6 lg:border-b-0">
            <dt className="text-xs font-medium uppercase tracking-[0.14em] text-dco-ink-subtitle">
              Papers audited
            </dt>
            <dd className="dco-display mt-2 text-dco-ink-primary">
              {formatInteger(corpusCount)}
            </dd>
            <dd className="mt-2 text-sm text-dco-ink-quiet">
              Top-cited economics and finance studies across twelve disciplines,
              1920s–2020s.{" "}
              <Link
                href="/studies"
                className="font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
              >
                Open ledger →
              </Link>
            </dd>
          </div>

          <div className="min-w-0 border-b border-dco-gridline py-6 sm:pl-6 lg:border-b-0 lg:border-r lg:px-6">
            <dt className="text-xs font-medium uppercase tracking-[0.14em] text-dco-ink-subtitle">
              Critical or changes needed
            </dt>
            <dd className="dco-display mt-2 text-dco-rose-ink">
              {formatInteger(changesNeededCount)}
            </dd>
            <dd className="mt-2 text-sm text-dco-ink-quiet">
              {`${formatInteger(criticalCount)} documented coding errors and ${formatInteger(contestedOnlyCount)} contested or retracted-citation records. `}
              <Link
                href="/audit"
                className="font-medium text-dco-rose-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
              >
                Review audit →
              </Link>
            </dd>
          </div>

          <div className="min-w-0 border-b border-dco-gridline py-6 sm:border-b-0 sm:border-r sm:pr-6 lg:border-r lg:px-6">
            <dt className="text-xs font-medium uppercase tracking-[0.14em] text-dco-ink-subtitle">
              Live replications
            </dt>
            <dd className="dco-display mt-2 text-dco-ink-primary">
              {formatInteger(replicationsCount)}
            </dd>
            <dd className="mt-2 text-sm text-dco-ink-quiet">
              Flagship empirical claims re-estimated on FRED, World Bank, IMF,
              BIS, OWID and Shiller series.{" "}
              <Link
                href="/replications"
                className="font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
              >
                View plates →
              </Link>
            </dd>
          </div>

          <div className="min-w-0 py-6 sm:pl-6">
            <dt className="text-xs font-medium uppercase tracking-[0.14em] text-dco-ink-subtitle">
              Regime-shifted or reversed
            </dt>
            <dd className="dco-display mt-2 text-dco-peach-ink">
              {formatInteger(shiftedOrReversedCount)}
            </dd>
            <dd className="mt-2 text-sm text-dco-ink-quiet">
              {`${formatPercent(shiftedOrReversedRatio, { isRatio: true, decimals: 0 })} of replicated findings (${formatInteger(shiftedCount)} shifted, ${formatInteger(reversedCount)} reversed; ${formatInteger(confirmedCount)} confirmed). `}
              <Link
                href="/evolution"
                className="font-medium text-dco-peach-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
              >
                See regimes →
              </Link>
            </dd>
          </div>
        </dl>
      </section>

      {/* Hero Six-Band Macroeconomic Evolution Plate */}
      {parallelBandsProps && parallelBandsProps.bands.length > 0 ? (
        <section aria-label="Post-war macroeconomic evolution overview">
          <DcoParallelBands
            bands={parallelBandsProps.bands}
            regimes={parallelBandsProps.regimes}
            focalBandId="us-cpi-inflation"
            defaultTone="rose"
            kicker="Long-Run Macro Context · 1950–2026"
            headline="Six macroeconomic gauges across four post-war regimes"
            subtitle="Annual US inflation, policy rates, sovereign debt, private credit, top-income share and equity valuations plotted across four structural eras"
            provenance={`Data: FRED, BIS, IMF, Shiller, OWID and JST Macrohistory, as of ${latestObservationLabel}.`}
            srTable={parallelBandsSrTable}
            headingAs="h2"
          />
        </section>
      ) : null}

      {/* Curated 3-Column Broadsheet Shelves */}
      <section
        aria-label="Curated editorial spotlights"
        className="border-t border-dco-gridline pt-10"
      >
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-3 lg:gap-8">
          {/* Column 1: Highest-impact changes needed */}
          <div className="min-w-0 space-y-5 lg:border-r lg:border-dco-gridline lg:pr-8">
            <div className="flex items-baseline justify-between gap-3 border-b border-dco-gridline pb-3">
              <div>
                <p className="dco-kicker">Forensic Spotlight</p>
                <h2 className="mt-1 text-xl font-semibold text-dco-ink-primary">
                  Highest-impact changes needed
                </h2>
              </div>
              <Link
                href="/audit"
                className="shrink-0 text-sm font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
              >
                All flagged →
              </Link>
            </div>

            <ol className="divide-y divide-dco-gridline">
              {spotlightAuditStudies.map((study) => (
                <li key={study.slug} className="min-w-0 py-4 first:pt-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
                      {`#${formatInteger(study.rank)} · ${study.year}`}
                    </span>
                    <StatusBadge auditStatus={study.audit_status} size="sm" />
                  </div>
                  <h3 className="mt-1.5 text-base font-semibold leading-snug text-dco-ink-primary">
                    <Link
                      href={`/studies/${study.slug}`}
                      className="break-words transition-colors hover:text-dco-sage-ink hover:underline hover:underline-offset-4"
                    >
                      {study.title}
                    </Link>
                  </h3>
                  <p className="mt-1 text-xs text-dco-ink-subtitle">
                    {`${study.authors_short} · ${study.field}`}
                  </p>
                  <p className="mt-1.5 text-sm leading-relaxed text-dco-ink-quiet">
                    {study.core_claim_short}
                  </p>
                  <p className="mt-2 text-xs text-dco-ink-subtitle">
                    <span className="dco-mono-stat text-dco-ink-quiet">
                      {`${formatInteger(study.flag_count)} ${study.flag_count === 1 ? "flag" : "flags"}`}
                    </span>
                    {study.replication_slug ? (
                      <>
                        {" · "}
                        <Link
                          href={`/replications/${study.replication_slug}`}
                          className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
                        >
                          Linked live replication
                        </Link>
                      </>
                    ) : null}
                  </p>
                </li>
              ))}
            </ol>
          </div>

          {/* Column 2: Flagship replications */}
          <div className="min-w-0 space-y-5 lg:border-r lg:border-dco-gridline lg:pr-8">
            <div className="flex items-baseline justify-between gap-3 border-b border-dco-gridline pb-3">
              <div>
                <p className="dco-kicker">Empirical Re-Tests</p>
                <h2 className="mt-1 text-xl font-semibold text-dco-ink-primary">
                  Flagship replications: holds vs reversed
                </h2>
              </div>
              <Link
                href="/replications"
                className="shrink-0 text-sm font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
              >
                {`All ${formatInteger(replicationsCount)} →`}
              </Link>
            </div>

            <ol className="divide-y divide-dco-gridline">
              {spotlightReplications.map((rep) => (
                <li key={rep.slug} className="min-w-0 py-4 first:pt-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
                      {rep.id}
                    </span>
                    <StatusBadge verdict={rep.verdict} size="sm" />
                  </div>
                  <h3 className="mt-1.5 text-base font-semibold leading-snug text-dco-ink-primary">
                    <Link
                      href={`/replications/${rep.slug}`}
                      className="break-words transition-colors hover:text-dco-sage-ink hover:underline hover:underline-offset-4"
                    >
                      {rep.headline_takeaway}
                    </Link>
                  </h3>
                  <p className="mt-1 text-xs text-dco-ink-subtitle">
                    {`${rep.paper_authors} (${rep.paper_year}) · ${rep.theme}`}
                  </p>
                  <p className="mt-2 dco-mono-stat text-xs text-dco-ink-quiet">
                    {`${formatWithUnit(rep.original_estimate, rep.metric_unit)} (${rep.original_window}) → ${formatWithUnit(rep.modern_estimate, rep.metric_unit)} (${rep.modern_window})`}
                  </p>
                </li>
              ))}
            </ol>
          </div>

          {/* Column 3: Four macroeconomic regimes */}
          <div className="min-w-0 space-y-5">
            <div className="flex items-baseline justify-between gap-3 border-b border-dco-gridline pb-3">
              <div>
                <p className="dco-kicker">Structural Eras</p>
                <h2 className="mt-1 text-xl font-semibold text-dco-ink-primary">
                  Four macroeconomic regimes
                </h2>
              </div>
              <Link
                href="/evolution"
                className="shrink-0 text-sm font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
              >
                Monograph →
              </Link>
            </div>

            <ol className="divide-y divide-dco-gridline">
              {regimes.map((regime, idx) => (
                <li key={regime.id} className="min-w-0 py-4 first:pt-1">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
                      {`0${idx + 1} · ${regime.years}`}
                    </span>
                    <span className="text-xs text-dco-ink-subtitle">
                      {`${formatInteger(regime.featured_replication_slugs.length)} linked plates`}
                    </span>
                  </div>
                  <h3 className="mt-1.5 text-base font-semibold leading-snug text-dco-ink-primary">
                    <Link
                      href={`/evolution#${regime.id}`}
                      className="transition-colors hover:text-dco-sage-ink hover:underline hover:underline-offset-4"
                    >
                      {regime.label}
                    </Link>
                  </h3>
                  <p className="mt-1.5 text-sm leading-relaxed text-dco-ink-quiet">
                    {regime.editorial_thesis}
                  </p>
                  {regime.key_stats.length > 0 ? (
                    <dl className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-xs">
                      {regime.key_stats.slice(0, 2).map((stat) => (
                        <div
                          key={`${regime.id}-${stat.label}`}
                          className="flex items-baseline gap-1.5"
                        >
                          <dt className="text-dco-ink-subtitle">{stat.label}:</dt>
                          <dd className="dco-mono-stat font-medium text-dco-ink-primary">
                            {stat.value}
                            {stat.unit
                              ? stat.unit === "%" || stat.unit === "\u00D7"
                                ? stat.unit
                                : `${NBSP}${stat.unit}`
                              : ""}
                          </dd>
                        </div>
                      ))}
                    </dl>
                  ) : null}
                </li>
              ))}
            </ol>
          </div>
        </div>
      </section>

      {/* Archival Provenance & Downloads Strip */}
      <section
        aria-label="Methodology and open dataset provenance"
        className="flex flex-wrap items-center justify-between gap-4 border-t border-dco-gridline pt-6 text-sm text-dco-ink-quiet"
      >
        <p className="max-w-[66ch]">
          Every bibliographic record, audit flag and replication series is
          cross-checked against OpenAlex, Crossref, RePEc
          {retractionWatchRows
            ? ` and ${formatInteger(retractionWatchRows)} Retraction Watch notices`
            : " and Retraction Watch"}
          , with transparent epistemic provenance tiers and downloadable JSON
          and CSV bundles.
        </p>
        <div className="flex flex-wrap items-center gap-4">
          <Link
            href="/methodology"
            className="font-medium text-dco-ink-primary underline underline-offset-4 transition-colors hover:text-dco-sage-ink"
          >
            Audit rubric & methodology
          </Link>
          <span aria-hidden="true" className="text-dco-ink-subtitle">
            {EM_DASH}
          </span>
          <Link
            href="/methodology#downloads"
            className="font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
          >
            Bulk CSV & JSON downloads →
          </Link>
        </div>
      </section>
    </div>
  );
}
