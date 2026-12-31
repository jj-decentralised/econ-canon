import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import {
  DcoEditorialTable,
  type DcoEditorialColumn,
} from "@/components/charts";
import { ExportButton, StatusBadge } from "@/components/layout";
import { QuickJumpHydratorClient } from "@/app/_components/QuickJumpHydratorClient";
import { ReplicationPlateCard } from "@/app/_components/ReplicationPlateCard";
import { getReplicationBySlug, getReplicationsIndex } from "@/lib/data";
import {
  EM_DASH,
  formatDateUtc,
  formatDoiHref,
  formatInteger,
  formatNumber,
  formatPValue,
  formatSignedPercent,
  formatWithUnit,
  isSafeHttpUrl,
} from "@/lib/format";
import type {
  ReplicationDataSource,
  ReplicationVerdict,
} from "@/lib/types";

interface ReplicationDetailPageProps {
  readonly params: Promise<{ slug: string }>;
}

interface ComparisonLedgerRow {
  readonly id: string;
  readonly metric: string;
  readonly original: string;
  readonly modern: string;
  readonly note: string;
}

interface SeriesCsvRow {
  readonly series_id: string;
  readonly series_label: string;
  readonly role: string;
  readonly x: string;
  readonly y: string | number;
}

const SERIES_CSV_COLUMNS = [
  { key: "series_id", header: "series_id" },
  { key: "series_label", header: "series_label" },
  { key: "role", header: "role" },
  { key: "x", header: "x" },
  { key: "y", header: "y" },
] as const;

function renderVerdictBadge(
  verdict: ReplicationVerdict,
  size: "sm" | "md" = "md",
) {
  if (verdict === "Data Revised / Method Contested") {
    return (
      <StatusBadge
        verdict={verdict}
        label="Data Revised"
        title={verdict}
        size={size}
      />
    );
  }
  return <StatusBadge verdict={verdict} size={size} />;
}

export async function generateStaticParams(): Promise<Array<{ slug: string }>> {
  const replications = await getReplicationsIndex();
  return replications.map((rep) => ({ slug: rep.slug }));
}

export async function generateMetadata({
  params,
}: ReplicationDetailPageProps): Promise<Metadata> {
  const { slug } = await params;
  const detail = await getReplicationBySlug(slug);

  if (!detail) {
    return {
      title: "Replication Not Found",
      description:
        "The requested flagship empirical replication could not be found in the Economic Canon archive.",
    };
  }

  return {
    title: `${detail.id}: ${detail.title}`,
    description: `${detail.headline_takeaway}. Live empirical replication of ${detail.paper_authors} (${detail.paper_year}) using ${detail.providers.join(", ")}.`,
  };
}

export default async function ReplicationDetailPage({
  params,
}: ReplicationDetailPageProps) {
  const { slug } = await params;
  const detail = await getReplicationBySlug(slug);

  if (!detail) {
    notFound();
  }

  const orig = detail.statistics.original;
  const mod = detail.statistics.modern;
  const breakTest = detail.statistics.structural_break_test;

  const seriesCsvRows: SeriesCsvRow[] = [];
  for (const series of detail.chart_spec.series) {
    for (const pt of series.points) {
      seriesCsvRows.push({
        series_id: series.id,
        series_label: series.label,
        role: series.role,
        x: pt.x,
        y: pt.y === null ? "" : pt.y,
      });
    }
  }

  const jsonExportPayload = {
    id: detail.id,
    slug: detail.slug,
    title: detail.title,
    paper_title: detail.paper_title,
    paper_authors: detail.paper_authors,
    paper_year: detail.paper_year,
    paper_doi: detail.paper_doi,
    theme: detail.theme,
    replication_scope: detail.replication_scope,
    scope_caveat: detail.scope_caveat,
    verdict: detail.verdict,
    verdict_rationale: detail.verdict_rationale,
    headline_takeaway: detail.headline_takeaway,
    data_as_of: detail.data_as_of,
    statistics: detail.statistics,
    chart_spec: detail.chart_spec,
    data_sources: detail.data_sources,
  };

  const comparisonRows: ComparisonLedgerRow[] = [
    {
      id: "window",
      metric: "Sample window",
      original: orig.window,
      modern: mod.window,
      note: "Original sample versus out-of-sample live extension",
    },
    {
      id: "n-obs",
      metric: "Observations (n)",
      original: formatInteger(orig.n_obs),
      modern: formatInteger(mod.n_obs),
      note: "Non-missing empirical observations",
    },
    {
      id: "estimate",
      metric: detail.metric_name,
      original: formatWithUnit(orig.estimate, detail.metric_unit),
      modern: formatWithUnit(mod.estimate, detail.metric_unit),
      note: `Delta: ${formatWithUnit(detail.delta_abs, detail.metric_unit, { signed: true })} (${detail.delta_pct === null ? EM_DASH : formatSignedPercent(detail.delta_pct)})`,
    },
    {
      id: "std-error",
      metric: "Standard error",
      original:
        orig.std_error === null
          ? EM_DASH
          : formatNumber(orig.std_error, { decimals: 3 }),
      modern:
        mod.std_error === null
          ? EM_DASH
          : formatNumber(mod.std_error, { decimals: 3 }),
      note: "HAC / robust standard error where applicable",
    },
    {
      id: "p-value",
      metric: "Two-sided p-value",
      original: formatPValue(orig.p_value, { includePrefix: true }),
      modern: formatPValue(mod.p_value, { includePrefix: true }),
      note: "Null hypothesis of zero effect",
    },
    {
      id: "r-squared",
      metric: "Goodness of fit (R²)",
      original:
        orig.r_squared === null
          ? EM_DASH
          : formatNumber(orig.r_squared, { decimals: 3 }),
      modern:
        mod.r_squared === null
          ? EM_DASH
          : formatNumber(mod.r_squared, { decimals: 3 }),
      note:
        orig.r_squared === null && mod.r_squared === null
          ? "Not applicable for mean-comparison or non-OLS estimator"
          : "In-sample variance explained",
    },
  ];

  const comparisonColumns: readonly DcoEditorialColumn<ComparisonLedgerRow>[] =
    [
      {
        key: "metric",
        header: "Empirical parameter",
        accessor: "metric",
        rowHeader: true,
      },
      {
        key: "original",
        header: `Original (${orig.window})`,
        kind: "mono",
        align: "right",
        accessor: "original",
      },
      {
        key: "modern",
        header: `Modern (${mod.window})`,
        kind: "mono",
        align: "right",
        accessor: "modern",
      },
      {
        key: "note",
        header: "Statistical gloss",
        marginalia: true,
        accessor: "note",
      },
    ];

  const provenanceColumns: readonly DcoEditorialColumn<ReplicationDataSource>[] =
    [
      {
        key: "provider",
        header: "Provider",
        accessor: "provider",
        rowHeader: true,
      },
      {
        key: "series_id",
        header: "Series ID & live endpoint",
        mono: true,
        render: (src) =>
          isSafeHttpUrl(src.url) ? (
            <a
              href={src.url.trim()}
              target="_blank"
              rel="noopener noreferrer"
              className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            >
              {src.series_id} ↗
            </a>
          ) : (
            <span className="dco-mono-stat text-dco-ink-quiet">
              {src.series_id}
            </span>
          ),
      },
      {
        key: "label",
        header: "Series description",
        accessor: "label",
      },
      {
        key: "span",
        header: "Coverage",
        mono: true,
        nowrap: true,
        render: (src) => `${src.start_date}–${src.end_date}`,
      },
      {
        key: "observation_count",
        header: "Obs.",
        numeric: true,
        format: "integer",
        accessor: "observation_count",
      },
      {
        key: "transformation",
        header: "Transformation",
        marginalia: true,
        accessor: "transformation",
      },
      {
        key: "fetched_at",
        header: "Pulled (UTC)",
        mono: true,
        nowrap: true,
        render: (src) => formatDateUtc(src.fetched_at, { style: "iso" }),
      },
    ];

  const narrativeParagraphs = detail.evolution_narrative
    .split(/\n\n+/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0);

  return (
    <article className="space-y-10">
      <QuickJumpHydratorClient />

      {/* Top Archival Breadcrumb */}
      <nav
        aria-label="Replication breadcrumb"
        className="flex flex-wrap items-center justify-between gap-3 border-b border-dco-gridline pb-4 text-sm"
      >
        <Link
          href="/replications"
          className="inline-flex min-h-[44px] lg:min-h-[32px] items-center text-dco-ink-quiet underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-ink-primary hover:decoration-dco-ink-contour focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
        >
          ← All 70 replications
        </Link>
        {detail.paper_slug ? (
          <Link
            href={`/studies/${detail.paper_slug}`}
            className="inline-flex min-h-[44px] lg:min-h-[32px] items-center font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            Inspect full study dossier →
          </Link>
        ) : null}
      </nav>

      {/* Museum-Placard Header */}
      <header className="border-b border-dco-gridline pb-8">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <span className="dco-mono-stat text-xs font-medium text-dco-ink-quiet">
            {detail.id}
          </span>
          <span className="dco-kicker">{detail.theme}</span>
          <span aria-hidden="true" className="text-dco-ink-subtitle">
            ·
          </span>
          <span className="text-xs text-dco-ink-subtitle">
            {detail.replication_scope}
          </span>
        </div>

        <h1 className="dco-headline mt-2">{detail.title}</h1>

        <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2">
          {renderVerdictBadge(detail.verdict, "md")}
          <span className="text-sm font-medium text-dco-ink-primary">
            {detail.verdict}
          </span>
          <span aria-hidden="true" className="text-dco-ink-subtitle">
            ·
          </span>
          <span className="text-sm text-dco-ink-quiet">
            Live data as of{" "}
            <span className="dco-mono-stat">
              {formatDateUtc(detail.data_as_of)}
            </span>
          </span>
        </div>

        <p className="mt-4 text-base leading-relaxed text-dco-ink-contour">
          Anchor paper: <strong>{detail.paper_authors}</strong> (
          {detail.paper_year}), “{detail.paper_title}”{" "}
          <a
            href={formatDoiHref(detail.paper_doi)}
            target="_blank"
            rel="noopener noreferrer"
            className="dco-mono-stat ml-1 break-all text-sm text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            doi:{detail.paper_doi} ↗
          </a>
        </p>

        {/* Action Strip: At most ONE solid #2B5439 primary button per viewport */}
        <div className="mt-6 flex flex-wrap items-start gap-3">
          {detail.paper_slug ? (
            <Link
              href={`/studies/${detail.paper_slug}`}
              className="dco-btn-primary"
            >
              Open full study dossier
            </Link>
          ) : null}

          <ExportButton
            format="csv"
            filename={`${detail.slug}-series`}
            label="Export series CSV"
            rows={seriesCsvRows}
            columns={SERIES_CSV_COLUMNS}
          />
          <ExportButton
            format="json"
            filename={detail.slug}
            label="Export replication JSON"
            data={jsonExportPayload}
          />
        </div>
      </header>

      {/* Primary Empirical Visual Plate (Dispatches Line vs Scatter) */}
      <ReplicationPlateCard detail={detail} />

      {/* Explicit Scope Caveat Callout Well (when non-null) */}
      {detail.scope_caveat ? (
        <aside
          aria-label="Replication scope caveat"
          className="border-y border-dco-gridline border-l-2 border-l-dco-peach-ink bg-dco-paper px-5 py-4"
        >
          <p className="dco-kicker text-dco-peach-ink">
            Scope disclosure · {detail.replication_scope}
          </p>
          <p className="dco-prose mt-1.5">{detail.scope_caveat}</p>
        </aside>
      ) : null}

      {/* Side-by-Side Original Paper vs Modern Recreation Ledger */}
      <section aria-label="Original paper versus modern recreation comparison" className="space-y-6">
        <DcoEditorialTable
          rows={comparisonRows}
          columns={comparisonColumns}
          rowKey="id"
          highlightRowKey="estimate"
          highlightTone={
            detail.verdict === "Confirmed"
              ? "sage"
              : detail.verdict === "Refuted / Reversed"
                ? "rose"
                : "peach"
          }
          virtualizeRows={false}
          kicker="Side-by-side statistical ledger"
          headline="Original paper sample versus modern live recreation"
          subtitle={`${detail.metric_name} (${detail.metric_unit}) estimated across ${orig.window} and ${mod.window}`}
          provenance={`Data: ${detail.providers.join(", ")}, pulled ${formatDateUtc(detail.data_as_of, { style: "iso" })}.`}
          headingAs="h2"
          ariaTitle="Original paper sample versus modern live recreation"
        />

        {/* Structural Break & Verdict Rationale Strip */}
        <div className="grid grid-cols-1 gap-6 border-b border-dco-gridline pb-8 lg:grid-cols-4">
          <div className="space-y-1">
            <p className="dco-kicker">Absolute &amp; relative shift</p>
            <p className="dco-mono-stat text-xl font-semibold text-dco-ink-primary">
              {formatWithUnit(detail.delta_abs, detail.metric_unit, {
                signed: true,
              })}
            </p>
            <p className="dco-mono-stat text-sm text-dco-ink-quiet">
              {detail.delta_pct === null
                ? EM_DASH
                : formatSignedPercent(detail.delta_pct)}{" "}
              versus original window
            </p>
          </div>

          <div className="space-y-1">
            <p className="dco-kicker">Structural break test</p>
            <p className="text-base font-medium text-dco-ink-primary">
              {breakTest.test_name}
            </p>
            <p className="dco-mono-stat text-sm text-dco-ink-quiet">
              Stat:{" "}
              {breakTest.statistic === null
                ? EM_DASH
                : formatNumber(breakTest.statistic, { decimals: 2 })}{" "}
              · {formatPValue(breakTest.p_value, { includePrefix: true })}
              {breakTest.break_year !== null
                ? ` · Break ${breakTest.break_year}`
                : ""}
            </p>
          </div>

          <div className="space-y-1.5 lg:col-span-2">
            <p className="dco-kicker">Verdict rationale</p>
            <p className="text-base leading-relaxed text-dco-ink-contour">
              {detail.verdict_rationale}
            </p>
          </div>
        </div>
      </section>

      {/* Editorial Narrative & Econometric Specification */}
      <section
        aria-labelledby="evolution-commentary-heading"
        className="grid grid-cols-1 gap-8 border-b border-dco-gridline pb-10 lg:grid-cols-[minmax(0,60ch)_minmax(0,1fr)]"
      >
        <div className="space-y-6">
          <div>
            <p className="dco-kicker">Anchor paper thesis</p>
            <h2
              id="evolution-commentary-heading"
              className="mt-1 font-serif text-[clamp(1.375rem,1.15rem+0.9vw,1.875rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
            >
              Original claim and how the economy evolved
            </h2>
            <p className="dco-prose mt-3 font-medium text-dco-ink-primary">
              {detail.original_claim}
            </p>
          </div>

          <div className="dco-prose space-y-4">
            {narrativeParagraphs.map((paragraph, idx) => (
              <p key={idx}>{paragraph}</p>
            ))}
          </div>
        </div>

        <aside className="space-y-4 border-t border-dco-gridline pt-6 lg:border-t-0 lg:border-l lg:pl-6 lg:pt-0">
          <p className="dco-kicker">Econometric specification</p>
          <p className="dco-marginalia">{detail.methodology_summary}</p>
          <div className="pt-2">
            <Link
              href="/evolution"
              className="inline-flex min-h-[44px] lg:min-h-[32px] items-center text-sm font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            >
              See how this fits the four-regime monograph →
            </Link>
          </div>
        </aside>
      </section>

      {/* Clickable Live Data Provenance Ledger */}
      <section aria-label="Verifiable live data provenance ledger">
        <DcoEditorialTable
          rows={detail.data_sources}
          columns={provenanceColumns}
          rowKey={(src, idx) => `${src.provider}-${src.series_id}-${idx}`}
          virtualizeRows={false}
          kicker="Verifiable public series provenance"
          headline="Exact data endpoints and transformations used"
          subtitle={`${formatInteger(detail.data_sources.length)} live public series across ${detail.providers.join(", ")}`}
          provenance={`Data: Official open-access APIs and bulk repositories pulled ${formatDateUtc(detail.data_as_of, { style: "iso" })}.`}
          headingAs="h2"
          ariaTitle="Exact data endpoints and transformations used"
        />
      </section>
    </article>
  );
}
