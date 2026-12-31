import type { Metadata } from "next";
import { Suspense } from "react";
import type { JSX } from "react";
import { getStudiesIndex } from "@/lib/data";
import { formatInteger } from "@/lib/format";
import { QuickJumpHydratorClient } from "../_components/QuickJumpHydratorClient";
import { StudiesLedgerClient } from "../_components/StudiesLedgerClient";

export const metadata: Metadata = {
  title: "1,000 Studies Ledger",
  description:
    "Search, sort and export the 1,000 most-cited economics and finance studies with forensic integrity flags, bibliographic metrics and live replication verdicts.",
};

function StudiesLedgerFallback({ total }: { total: number }): JSX.Element {
  return (
    <div className="border-y border-dco-gridline bg-dco-paper px-6 py-8">
      <p className="dco-kicker">Preparing Archival Ledger</p>
      <p className="mt-2 text-base text-dco-ink-quiet">
        {`Loading ${formatInteger(total)} indexed economics and finance studies and facet counts.`}
      </p>
    </div>
  );
}

export default async function StudiesPage(): Promise<JSX.Element> {
  const studies = await getStudiesIndex();

  return (
    <div className="space-y-8">
      <QuickJumpHydratorClient studies={studies} />

      <section aria-labelledby="studies-ledger-heading" className="space-y-3">
        <p className="dco-kicker">Corpus Ledger · 1920s–2020s</p>
        <h1
          id="studies-ledger-heading"
          className="dco-headline text-dco-ink-primary"
        >
          One thousand most-cited economics and finance studies
        </h1>
        <p className="dco-subtitle max-w-[64ch]">
          Ranked by verified OpenAlex citations across twelve disciplines,
          annotated with six-pillar integrity audit statuses and cross-linked to
          live empirical replications.
        </p>
      </section>

      <Suspense fallback={<StudiesLedgerFallback total={studies.length} />}>
        <StudiesLedgerClient studies={studies} />
      </Suspense>
    </div>
  );
}
