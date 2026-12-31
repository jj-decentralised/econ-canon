import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import {
  DcoBarChart,
  verdictToTone,
  type DcoBarDatum,
  type DcoSrTable,
} from "@/components/charts";
import { StatusBadge } from "@/components/layout";
import { QuickJumpHydratorClient } from "@/app/_components/QuickJumpHydratorClient";
import { ReplicationsGalleryClient } from "@/app/_components/ReplicationsGalleryClient";
import { getReplicationsIndex } from "@/lib/data";
import {
  formatDateUtc,
  formatInteger,
  formatPercent,
} from "@/lib/format";
import { REPLICATION_VERDICTS } from "@/lib/search";
import type { ReplicationVerdict } from "@/lib/types";

export const metadata: Metadata = {
  title: "70 Flagship Live Replications",
  description:
    "Original-window empirical claims from 70 canonical economics and finance studies re-estimated against live public series from FRED, World Bank, IMF, BIS, OWID, Ken French, Shiller, and JST Macrohistory.",
};

const VERDICT_DISPLAY_NAMES: Readonly<Record<ReplicationVerdict, string>> = {
  Confirmed: "Confirmed",
  "Regime Shifted / Evolved": "Regime Shifted / Evolved",
  "Refuted / Reversed": "Refuted / Reversed",
  "Partially Confirmed / Attenuated": "Partially Confirmed",
  "Data Revised / Method Contested": "Data Revised / Contested",
};

function renderVerdictBadge(verdict: ReplicationVerdict) {
  if (verdict === "Data Revised / Method Contested") {
    return <StatusBadge verdict={verdict} label="Data Revised" title={verdict} />;
  }
  return <StatusBadge verdict={verdict} />;
}

export default async function ReplicationsPage() {
  const replications = await getReplicationsIndex();
  const total = replications.length;

  const countsByVerdict = new Map<ReplicationVerdict, number>();
  for (const verdict of REPLICATION_VERDICTS) {
    countsByVerdict.set(verdict, 0);
  }

  let directCount = 0;
  let aggregateCount = 0;
  const providerSet = new Set<string>();
  let latestAsOf = "";

  for (const rep of replications) {
    countsByVerdict.set(
      rep.verdict,
      (countsByVerdict.get(rep.verdict) ?? 0) + 1,
    );
    if (rep.replication_scope === "Direct Macro/Financial Replication") {
      directCount += 1;
    } else {
      aggregateCount += 1;
    }
    for (const provider of rep.providers) {
      providerSet.add(provider);
    }
    if (rep.data_as_of > latestAsOf) {
      latestAsOf = rep.data_as_of;
    }
  }

  const orderedVerdicts = [...REPLICATION_VERDICTS].toSorted(
    (a, b) => (countsByVerdict.get(b) ?? 0) - (countsByVerdict.get(a) ?? 0),
  );

  const barData: DcoBarDatum[] = orderedVerdicts.map((verdict) => {
    const count = countsByVerdict.get(verdict) ?? 0;
    const share = total > 0 ? count / total : 0;
    return {
      id: verdict.toLowerCase().replace(/[^a-z0-9]+/g, "-"),
      label: VERDICT_DISPLAY_NAMES[verdict],
      value: count,
      tone: verdictToTone(verdict),
      secondaryLabel: formatPercent(share, { isRatio: true, decimals: 1 }),
    };
  });

  const barSrTable: DcoSrTable = {
    caption: "Verdict distribution across flagship empirical replications",
    headers: ["Empirical verdict", "Studies", "Share of replications"],
    rows: orderedVerdicts.map((verdict) => {
      const count = countsByVerdict.get(verdict) ?? 0;
      const share = total > 0 ? count / total : 0;
      return [
        verdict,
        formatInteger(count),
        formatPercent(share, { isRatio: true, decimals: 1 }),
      ];
    }),
  };

  const shiftedOrReversedCount =
    (countsByVerdict.get("Regime Shifted / Evolved") ?? 0) +
    (countsByVerdict.get("Refuted / Reversed") ?? 0) +
    (countsByVerdict.get("Data Revised / Method Contested") ?? 0);

  const formattedAsOf = latestAsOf
    ? formatDateUtc(latestAsOf, { style: "iso" })
    : "2026-12-30";

  return (
    <div className="space-y-10">
      <QuickJumpHydratorClient replications={replications} />

      {/* Editorial Broadsheet Header */}
      <header className="border-b border-dco-gridline pb-8">
        <p className="dco-kicker">
          Flagship empirical replications · Live public data
        </p>
        <h1 className="dco-headline mt-2">
          Seventy canonical findings re-estimated on live data
        </h1>
        <p className="dco-subtitle mt-3 max-w-3xl">
          Every flagship study below is re-estimated across its original sample
          window and modern public time series through 2026 — spanning{" "}
          {formatInteger(directCount)} direct macro-financial replications and{" "}
          {formatInteger(aggregateCount)} aggregate macro structural benchmarks
          across {formatInteger(providerSet.size)} open repositories.
        </p>

        <div className="mt-6 flex flex-wrap items-center gap-3">
          <Link href="/evolution" className="dco-btn-primary">
            Read the four-regime monograph
          </Link>
          <Link href="/methodology#downloads" className="dco-btn-secondary">
            Download replication CSV &amp; JSON
          </Link>
        </div>
      </header>

      {/* Hairline Monumental Verdict Counter Strip (Zero Boxed KPI Cages) */}
      <section aria-label="Replication verdict summary counters">
        <dl className="grid grid-cols-2 gap-x-8 gap-y-6 border-b border-dco-gridline pb-8 sm:grid-cols-3 lg:grid-cols-5">
          {orderedVerdicts.map((verdict) => {
            const count = countsByVerdict.get(verdict) ?? 0;
            const share = total > 0 ? count / total : 0;
            return (
              <div
                key={verdict}
                className="flex flex-col justify-between gap-2 border-t border-dco-gridline pt-3"
              >
                <dt className="flex flex-col items-start gap-2">
                  {renderVerdictBadge(verdict)}
                  <span className="text-xs leading-snug text-dco-ink-subtitle">
                    {verdict}
                  </span>
                </dt>
                <dd className="flex items-baseline gap-2.5 pt-1">
                  <span className="font-serif text-[clamp(2.25rem,1.8rem+1.6vw,3.25rem)] font-semibold leading-none tracking-[-0.025em] text-dco-ink-primary dco-num">
                    {formatInteger(count)}
                  </span>
                  <span className="dco-mono-stat text-sm text-dco-ink-quiet">
                    {formatPercent(share, { isRatio: true, decimals: 1 })}
                  </span>
                </dd>
              </div>
            );
          })}
        </dl>
      </section>

      {/* Verdict Breakdown Plate */}
      <DcoBarChart
        variant="hbar"
        data={barData}
        kicker="Empirical verdict ledger"
        headline="Almost half of flagship findings shifted or reversed"
        subtitle={`Classification of ${formatInteger(total)} canonical empirical relationships on live public series (${formatInteger(shiftedOrReversedCount)} shifted, reversed or data-revised)`}
        provenance={`Data: FRED, World Bank, IMF, BIS, OWID, Ken French, Shiller and JST Macrohistory, as of ${formattedAsOf}.`}
        note="Note – Verdicts follow strict priority evaluation on modern sign, magnitude ratio [0.65×, 1.35×], structural break p-values, and historical data revisions."
        srTable={barSrTable}
        headingAs="h2"
      />

      {/* Interactive Filterable Gallery inside Suspense for static prerendering */}
      <Suspense
        fallback={
          <div className="border-t border-dco-gridline py-8 text-base text-dco-ink-quiet">
            Loading replication ledger…
          </div>
        }
      >
        <ReplicationsGalleryClient replications={replications} />
      </Suspense>
    </div>
  );
}
