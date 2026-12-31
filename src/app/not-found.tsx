import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";
import { QuickJumpHydratorClient } from "@/app/_components/QuickJumpHydratorClient";
import { NBSP } from "@/lib/format";

export const metadata: Metadata = {
  title: "Record Not Found",
  description:
    "The requested study dossier, live replication plate or archival section could not be located in the DCo Economic Canon corpus.",
};

export default function NotFound(): JSX.Element {
  return (
    <section
      aria-labelledby="not-found-heading"
      className="mx-auto max-w-prose border-t border-dco-gridline py-12 lg:py-20"
    >
      <QuickJumpHydratorClient />
      <p className="dco-kicker">HTTP 404 · Archival Index</p>

      <h1 id="not-found-heading" className="dco-headline mt-3 text-dco-ink-primary">
        Archival record not found
      </h1>

      <p className="dco-prose mt-5 text-dco-ink-quiet">
        The requested study dossier, live replication plate or editorial section could
        not be located within the 1,000-paper corpus. The slug may have been mistyped
        or may fall outside the indexed top-cited economics and finance canon.
      </p>

      <div className="mt-8 flex flex-wrap items-center gap-4">
        <Link href="/studies" className="dco-btn-primary">
          Browse 1,000 studies
        </Link>
        <Link href="/" className="dco-btn-secondary">
          Return to Overview
        </Link>
      </div>

      <p className="mt-8 border-t border-dco-gridline pt-5 text-sm text-dco-ink-subtitle">
        Press{" "}
        <kbd className="dco-mono-stat rounded-[2px] border border-dco-control-border bg-dco-paper px-1.5 py-0.5 text-xs text-dco-ink-primary">
          {`⌘${NBSP}K`}
        </kbd>{" "}
        anywhere in the masthead to jump directly to any indexed study, DOI, live
        replication or public economic series identifier.
      </p>
    </section>
  );
}
