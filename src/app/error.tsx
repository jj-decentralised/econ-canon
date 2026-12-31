"use client";

import Link from "next/link";
import type { JSX } from "react";

export interface RouteErrorProps {
  error: unknown;
  reset?: () => void;
  retry?: () => void;
}

function extractDigest(error: unknown): string | null {
  if (
    typeof error === "object" &&
    error !== null &&
    "digest" in error &&
    typeof (error as { digest?: unknown }).digest === "string"
  ) {
    const trimmed = (error as { digest: string }).digest.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  return null;
}

export default function RouteError({
  error,
  reset,
  retry,
}: RouteErrorProps): JSX.Element {
  const digest = extractDigest(error);

  function handleRetry(): void {
    if (typeof retry === "function") {
      retry();
      return;
    }
    if (typeof reset === "function") {
      reset();
    }
  }

  return (
    <section
      role="alert"
      aria-labelledby="route-error-heading"
      className="mx-auto max-w-prose border-t border-dco-gridline py-12 lg:py-20"
    >
      <p className="dco-kicker">Archival Plate Interruption</p>

      <h1
        id="route-error-heading"
        className="dco-headline mt-3 text-dco-ink-primary"
      >
        Unable to render this archival plate
      </h1>

      <p className="dco-prose mt-5 text-dco-ink-quiet">
        An unexpected interruption prevented this page segment from completing cleanly.
        You may retry loading this dossier or return to the observatory overview while
        the remaining ledger stays available.
      </p>

      {digest ? (
        <p className="mt-5 border-y border-dco-gridline py-3 text-sm text-dco-ink-subtitle">
          Reference digest:{" "}
          <span className="dco-mono-stat break-all text-dco-ink-primary">
            {digest}
          </span>
        </p>
      ) : null}

      <div className="mt-8 flex flex-wrap items-center gap-4">
        <button
          type="button"
          onClick={handleRetry}
          className="dco-btn-primary cursor-pointer"
        >
          Try again
        </button>
        <Link href="/" className="dco-btn-secondary">
          Return to Overview
        </Link>
      </div>
    </section>
  );
}
