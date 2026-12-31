import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import type { JSX, ReactNode } from "react";
import {
  DcoLineChart,
  auditStatusToTone,
  type DcoLineCallout,
} from "@/components/charts";
import { ExportButton, StatusBadge } from "@/components/layout";
import {
  getReplicationBySlug,
  getStudiesIndex,
  getStudyBySlug,
} from "@/lib/data";
import {
  EM_DASH,
  EN_DASH,
  formatDateUtc,
  formatInteger,
  formatNumber,
  formatPValue,
  formatPercent,
  formatSignedPercent,
  formatWithUnit,
} from "@/lib/format";
import type {
  FlagSeverity,
  PublishedCritiqueCategory,
} from "@/lib/types";
import { QuickJumpHydratorClient } from "../../_components/QuickJumpHydratorClient";

export const dynamicParams = true;

interface StudyDossierPageProps {
  params: Promise<{ slug: string }>;
}

const SEVERITY_LABELS: Readonly<Record<FlagSeverity, string>> = {
  CRITICAL: "Critical",
  HIGH: "High",
  MEDIUM: "Medium",
  LOW: "Low",
  INFO: "Info",
};

const CRITIQUE_CATEGORY_LABELS: Readonly<
  Record<PublishedCritiqueCategory, string>
> = {
  data_coding_error: "Documented coding error",
  replication_critique: "Replication critique",
  comment_reply: "Comment / reply debate",
  erratum: "Formal erratum",
};

function isSafeHttpUrl(value: unknown): value is string {
  return typeof value === "string" && /^https?:\/\//i.test(value.trim());
}

function isDoiString(value: string): boolean {
  return /^10\.\d{4,9}\/\S+$/i.test(value.trim());
}

function formatDoiHref(doi: string): string {
  return `https://doi.org/${encodeURI(doi.trim())}`;
}

function humaniseEvidenceKey(rawKey: string): string {
  const cleaned = rawKey.replaceAll("_", " ").trim();
  if (cleaned.length === 0) {
    return rawKey;
  }
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

function formatEvidenceNumber(key: string, value: number): string {
  if (!Number.isFinite(value)) {
    return EM_DASH;
  }
  if (
    /(year|cutoff|start|end)$/i.test(key) &&
    Number.isInteger(value) &&
    value >= 1800 &&
    value <= 2100
  ) {
    return String(value);
  }
  if (/(^|_)p_?value($|_)/i.test(key) && value >= 0 && value <= 1) {
    return formatPValue(value);
  }
  if (/(ratio|rate|share)$/i.test(key) && value >= 0 && value <= 1) {
    return formatPercent(value, { isRatio: true, decimals: 1 });
  }
  if (/_pct$/i.test(key)) {
    return formatSignedPercent(value, { decimals: 1 });
  }
  if (Number.isInteger(value)) {
    return formatInteger(value);
  }
  return formatNumber(value, { maximumFractionDigits: 3 });
}

function renderEvidenceRecord(
  record: Record<string, unknown>,
  keyPrefix: string,
): ReactNode {
  const title =
    (typeof record.title === "string" && record.title.trim()) ||
    (typeof record.notice_title === "string" && record.notice_title.trim()) ||
    (typeof record.retracted_ref_title === "string" &&
      record.retracted_ref_title.trim()) ||
    null;

  const doi =
    (typeof record.doi === "string" && record.doi.trim()) ||
    (typeof record.notice_doi === "string" && record.notice_doi.trim()) ||
    (typeof record.retracted_ref_doi === "string" &&
      record.retracted_ref_doi.trim()) ||
    null;

  const sourceUrl =
    typeof record.source_url === "string" && isSafeHttpUrl(record.source_url)
      ? record.source_url.trim()
      : null;

  const yearOrDate =
    (typeof record.year === "number" && Number.isFinite(record.year)
      ? String(record.year)
      : null) ||
    (typeof record.notice_date === "string" && record.notice_date.trim()
      ? formatDateUtc(record.notice_date, { style: "short" })
      : null) ||
    (typeof record.retraction_date === "string" && record.retraction_date.trim()
      ? formatDateUtc(record.retraction_date, { style: "short" })
      : null);

  const venue =
    (typeof record.journal === "string" && record.journal.trim()) ||
    (typeof record.notice_label === "string" && record.notice_label.trim()) ||
    (typeof record.notice_type === "string" && record.notice_type.trim()) ||
    null;

  const reason =
    (typeof record.rw_reason === "string" && record.rw_reason.trim()) ||
    (typeof record.reason === "string" && record.reason.trim()) ||
    null;

  const citations =
    typeof record.citations === "number" && Number.isFinite(record.citations)
      ? record.citations
      : null;

  const recordId =
    typeof record.rw_record_id === "string" && record.rw_record_id.trim()
      ? record.rw_record_id.trim()
      : null;

  if (title || doi || sourceUrl) {
    const primaryHref = doi
      ? formatDoiHref(doi)
      : sourceUrl
        ? sourceUrl
        : null;
    return (
      <div className="space-y-1">
        <p className="text-sm text-dco-ink-primary">
          {primaryHref ? (
            <a
              href={primaryHref}
              target="_blank"
              rel="noopener noreferrer"
              className="break-words font-medium underline underline-offset-4 transition-colors hover:text-dco-sage-ink"
            >
              {title ?? doi ?? sourceUrl}
            </a>
          ) : (
            <span className="break-words font-medium">{title}</span>
          )}
        </p>
        <p className="text-xs text-dco-ink-subtitle">
          {[
            venue,
            yearOrDate,
            citations !== null
              ? `${formatInteger(citations)} citations`
              : null,
            recordId ? `RW #${recordId}` : null,
            doi ? `DOI: ${doi}` : null,
          ]
            .filter(Boolean)
            .join(" · ")}
        </p>
        {reason ? (
          <p className="text-xs text-dco-ink-quiet">
            {`Retraction Watch reason for cited work: ${reason}`}
          </p>
        ) : null}
      </div>
    );
  }

  const entries = Object.entries(record);
  if (entries.length === 0) {
    return EM_DASH;
  }
  return (
    <dl className="space-y-1 text-xs">
      {entries.map(([subKey, subVal]) => (
        <div
          key={`${keyPrefix}-${subKey}`}
          className="flex flex-wrap items-baseline gap-x-2"
        >
          <dt className="font-medium text-dco-ink-subtitle">
            {`${humaniseEvidenceKey(subKey)}:`}
          </dt>
          <dd className="min-w-0 break-words text-dco-ink-primary">
            {renderEvidenceValue(subKey, subVal, `${keyPrefix}-${subKey}`)}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function renderEvidenceValue(
  key: string,
  value: unknown,
  keyPrefix: string,
): ReactNode {
  if (value === null || value === undefined) {
    return <span className="text-dco-ink-subtitle">{EM_DASH}</span>;
  }
  if (typeof value === "boolean") {
    return value ? "Yes" : "No";
  }
  if (typeof value === "number") {
    return (
      <span className="dco-mono-stat">{formatEvidenceNumber(key, value)}</span>
    );
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (trimmed.length === 0) {
      return <span className="text-dco-ink-subtitle">{EM_DASH}</span>;
    }
    if (isSafeHttpUrl(trimmed)) {
      return (
        <a
          href={trimmed}
          target="_blank"
          rel="noopener noreferrer"
          className="dco-mono-stat break-all text-xs text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
        >
          {trimmed}
        </a>
      );
    }
    if (isDoiString(trimmed)) {
      return (
        <a
          href={formatDoiHref(trimmed)}
          target="_blank"
          rel="noopener noreferrer"
          className="dco-mono-stat break-all text-xs text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
        >
          {trimmed}
        </a>
      );
    }
    return <span className="break-words">{trimmed}</span>;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <span className="text-dco-ink-subtitle">{EM_DASH}</span>;
    }
    const allPrimitive = value.every(
      (item) =>
        item === null ||
        typeof item === "string" ||
        typeof item === "number" ||
        typeof item === "boolean",
    );
    if (allPrimitive) {
      const hasUrls = value.some((item) => isSafeHttpUrl(item));
      if (hasUrls) {
        return (
          <ul className="space-y-1">
            {value.map((item, idx) => (
              <li key={`${keyPrefix}-${idx}`}>
                {renderEvidenceValue(key, item, `${keyPrefix}-${idx}`)}
              </li>
            ))}
          </ul>
        );
      }
      return (
        <span className="break-words">
          {value
            .map((item) => {
              if (item === null) return EM_DASH;
              if (typeof item === "number") return formatEvidenceNumber(key, item);
              if (typeof item === "boolean") return item ? "Yes" : "No";
              return String(item);
            })
            .join(", ")}
        </span>
      );
    }
    return (
      <ul className="space-y-2.5">
        {value.map((item, idx) => (
          <li
            key={`${keyPrefix}-item-${idx}`}
            className="border-l border-dco-gridline pl-3"
          >
            {typeof item === "object" && item !== null && !Array.isArray(item)
              ? renderEvidenceRecord(
                  item as Record<string, unknown>,
                  `${keyPrefix}-item-${idx}`,
                )
              : renderEvidenceValue(key, item, `${keyPrefix}-item-${idx}`)}
          </li>
        ))}
      </ul>
    );
  }
  if (typeof value === "object") {
    return renderEvidenceRecord(value as Record<string, unknown>, keyPrefix);
  }
  return EM_DASH;
}

export async function generateStaticParams(): Promise<Array<{ slug: string }>> {
  const studies = await getStudiesIndex();
  const selected = new Set<string>();
  for (const study of studies) {
    if (
      study.rank <= 150 ||
      study.audit_status === "Retracted / Major Data Error" ||
      study.audit_status === "Changes Needed / Contested" ||
      study.replication_slug !== null
    ) {
      selected.add(study.slug);
    }
  }
  return [...selected].map((slug) => ({ slug }));
}

export async function generateMetadata({
  params,
}: StudyDossierPageProps): Promise<Metadata> {
  const { slug } = await params;
  const study = await getStudyBySlug(slug);

  if (!study) {
    return {
      title: "Study Not Found",
      description:
        "The requested study dossier could not be located in the DCo Economic Canon 1,000-paper corpus.",
    };
  }

  return {
    title: `${study.title} (${study.year})`,
    description: `Rank #${formatInteger(study.rank)} (${study.authors_short}, ${study.year}, ${study.journal}): ${study.core_claim_short} Audit classification: ${study.audit_status}.`,
  };
}

export default async function StudyDossierPage({
  params,
}: StudyDossierPageProps): Promise<JSX.Element> {
  const { slug } = await params;
  const study = await getStudyBySlug(slug);

  if (!study) {
    notFound();
  }

  const replication = study.replication_slug
    ? await getReplicationBySlug(study.replication_slug)
    : null;

  const sortedCitationYears = [...study.citations.counts_by_year].sort(
    (a, b) => a.year - b.year,
  );

  const peakCitationYear = sortedCitationYears.reduce<
    { year: number; count: number } | null
  >((best, entry) => {
    if (best === null || entry.count > best.count) {
      return entry;
    }
    return best;
  }, null);

  const citationCallouts: DcoLineCallout[] = peakCitationYear
    ? [
        {
          x: String(peakCitationYear.year),
          y: peakCitationYear.count,
          title: `Peak · ${formatInteger(peakCitationYear.count)}`,
          subtitle: String(peakCitationYear.year),
        },
      ]
    : [];

  const statusTone = auditStatusToTone(study.audit_status);
  const chartFocalTone = statusTone === "stone" ? "sage" : statusTone;
  const openAccessUrl =
    study.open_access.is_oa && isSafeHttpUrl(study.open_access.url)
      ? study.open_access.url.trim()
      : null;

  return (
    <div className="space-y-10 lg:space-y-12">
      <QuickJumpHydratorClient />

      {/* Breadcrumb Navigation */}
      <nav aria-label="Breadcrumb" className="text-sm text-dco-ink-subtitle">
        <ol className="flex flex-wrap items-center gap-2">
          <li>
            <Link
              href="/"
              className="inline-flex min-h-[44px] min-w-[44px] items-center transition-colors hover:text-dco-ink-primary hover:underline hover:underline-offset-4 lg:min-h-[32px]"
            >
              Overview
            </Link>
          </li>
          <li aria-hidden="true">/</li>
          <li>
            <Link
              href="/studies"
              className="inline-flex min-h-[44px] min-w-[44px] items-center transition-colors hover:text-dco-ink-primary hover:underline hover:underline-offset-4 lg:min-h-[32px]"
            >
              1,000 Studies
            </Link>
          </li>
          <li aria-hidden="true">/</li>
          <li aria-current="page" className="dco-mono-stat text-dco-ink-primary">
            {`Rank #${formatInteger(study.rank)}`}
          </li>
        </ol>
      </nav>

      {/* Museum-Placard Header */}
      <section aria-labelledby="study-dossier-heading" className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="dco-kicker">
            {`Rank #${formatInteger(study.rank)} · ${study.field} · ${study.decade}`}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge auditStatus={study.audit_status} size="md" />
            {study.replication_verdict ? (
              <StatusBadge verdict={study.replication_verdict} size="md" />
            ) : null}
          </div>
        </div>

        <h1
          id="study-dossier-heading"
          className="dco-headline break-words text-dco-ink-primary"
        >
          {study.title}
        </h1>

        <div className="space-y-2 text-base text-dco-ink-quiet">
          <p className="leading-relaxed">
            {study.authors.map((author, idx) => (
              <span key={`${author.name}-${idx}`}>
                {idx > 0 ? ", " : ""}
                <span className="font-medium text-dco-ink-primary">
                  {author.name}
                </span>
                {author.institution ? (
                  <span className="text-sm text-dco-ink-subtitle">
                    {` (${author.institution})`}
                  </span>
                ) : null}
              </span>
            ))}
          </p>
          <p className="text-sm text-dco-ink-subtitle">
            <span className="italic text-dco-ink-primary">{study.journal}</span>
            {` · ${study.year}`}
            {study.repec_journal_if !== null
              ? ` · RePEc Journal IF ${formatNumber(study.repec_journal_if, { decimals: 1 })}`
              : ""}
            {` · Audit status: ${study.audit_status}`}
          </p>
        </div>

        {/* Export Controls (Serializable props across RSC boundary) */}
        <div
          data-print-hide="true"
          className="flex flex-wrap items-center gap-3"
        >
          <ExportButton
            format="bibtex"
            filename={`${study.slug}.bib`}
            content={study.bibtex}
            label="Export BibTeX"
          />
          <ExportButton
            format="json"
            filename={`${study.slug}.json`}
            data={study}
            label="Export JSON"
          />
          <Link href="/studies" className="dco-btn-secondary">
            Back to ledger
          </Link>
        </div>

        {/* Bibliographic & Citation Provenance Hairline Grid */}
        <dl className="grid grid-cols-1 gap-6 border-y border-dco-gridline py-5 sm:grid-cols-2 lg:grid-cols-4">
          <div className="min-w-0 space-y-1">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              OpenAlex citations
            </dt>
            <dd className="dco-mono-stat text-2xl font-semibold text-dco-ink-primary">
              {formatInteger(study.citations.openalex)}
            </dd>
            <dd className="dco-mono-stat text-xs text-dco-ink-subtitle">
              {`${formatNumber(study.citation_velocity, { decimals: 1 })}/yr · Crossref ${formatInteger(study.citations.crossref)} · RePEc ${formatInteger(study.citations.repec)}`}
            </dd>
          </div>

          <div className="min-w-0 space-y-1">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Field standing
            </dt>
            <dd className="dco-mono-stat text-2xl font-semibold text-dco-ink-primary">
              {formatPercent(study.citations.percentile, {
                isRatio: true,
                decimals: 1,
              })}
            </dd>
            <dd className="dco-mono-stat text-xs text-dco-ink-subtitle">
              {`FWCI ${formatNumber(study.citations.fwci, { decimals: 2 })} · RePEc IF ${formatNumber(study.repec_journal_if, { decimals: 1 })}`}
            </dd>
          </div>

          <div className="min-w-0 space-y-1.5">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Canonical identifiers
            </dt>
            <dd className="space-y-1 text-xs">
              <div className="break-all">
                <span className="text-dco-ink-subtitle">DOI: </span>
                <a
                  href={formatDoiHref(study.doi)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="dco-mono-stat text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
                >
                  {study.doi}
                </a>
              </div>
              {study.paper_id.startsWith("W") ? (
                <div className="break-all">
                  <span className="text-dco-ink-subtitle">OpenAlex: </span>
                  <a
                    href={`https://openalex.org/${encodeURIComponent(study.paper_id)}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="dco-mono-stat text-dco-ink-primary underline underline-offset-4 transition-colors hover:text-dco-sage-ink"
                  >
                    {study.paper_id}
                  </a>
                </div>
              ) : null}
              {study.nber_wp_id ? (
                <div className="break-all">
                  <span className="text-dco-ink-subtitle">NBER WP: </span>
                  <a
                    href={`https://www.nber.org/papers/${encodeURIComponent(study.nber_wp_id)}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="dco-mono-stat text-dco-ink-primary underline underline-offset-4 transition-colors hover:text-dco-sage-ink"
                  >
                    {study.nber_wp_id}
                  </a>
                </div>
              ) : null}
              {study.repec_handle ? (
                <div className="break-all text-dco-ink-quiet">
                  <span className="text-dco-ink-subtitle">RePEc: </span>
                  <span className="dco-mono-stat">{study.repec_handle}</span>
                </div>
              ) : null}
            </dd>
          </div>

          <div className="min-w-0 space-y-1.5">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Access & audit stamp
            </dt>
            <dd className="text-sm text-dco-ink-primary">
              {openAccessUrl ? (
                <a
                  href={openAccessUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
                >
                  {`Open-access copy (${study.open_access.status}) ↗`}
                </a>
              ) : (
                <span className="text-dco-ink-quiet">
                  {`Access status: ${study.open_access.status}`}
                </span>
              )}
            </dd>
            <dd className="text-xs text-dco-ink-subtitle">
              {`Audited ${formatDateUtc(study.audited_at, { style: "short" })} · ${formatInteger(study.flags.length)} recorded ${study.flags.length === 1 ? "flag" : "flags"}`}
            </dd>
          </div>
        </dl>
      </section>

      {/* Annual Citation Trajectory Plate */}
      {sortedCitationYears.length > 0 ? (
        <section aria-label="Annual citation trajectory">
          <DcoLineChart
            series={[
              {
                id: "annual-citations",
                label: "OpenAlex citations",
                role: "focal",
                areaWash: true,
                points: sortedCitationYears.map((entry) => ({
                  x: String(entry.year),
                  y: entry.count,
                })),
              },
            ]}
            focalTone={chartFocalTone}
            xLabel="Year"
            yLabel="Annual citations"
            yUnit="citations"
            yDecimals={0}
            zeroBaseline={true}
            showAreaWash={true}
            aspect="compact"
            callouts={citationCallouts}
            kicker="Citation Trajectory"
            headline="Annual citation trajectory across indexed years"
            subtitle={`OpenAlex annual citations from ${sortedCitationYears[0].year}${EN_DASH}${sortedCitationYears[sortedCitationYears.length - 1].year} (${formatInteger(study.citations.openalex)} cumulative)`}
            provenance="Data: OpenAlex annual citation counts."
            headingAs="h2"
            srTable={{
              caption: `Annual OpenAlex citations for ${study.title}`,
              headers: ["Year", "Citations"],
              rows: sortedCitationYears.map((entry) => [
                String(entry.year),
                formatInteger(entry.count),
              ]),
            }}
          />
        </section>
      ) : null}

      {/* What the Study Says: Structured Breakdown & Abstract */}
      <section
        aria-labelledby="what-study-says-heading"
        className="space-y-6 border-t border-dco-gridline pt-8"
      >
        <div>
          <p className="dco-kicker">Analytical Breakdown</p>
          <h2
            id="what-study-says-heading"
            className="mt-1 text-2xl font-semibold text-dco-ink-primary"
          >
            What the study says
          </h2>
        </div>

        <dl className="grid grid-cols-1 gap-6 border-y border-dco-gridline py-5 sm:grid-cols-2 lg:grid-cols-4">
          <div className="min-w-0">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Study type
            </dt>
            <dd className="mt-1 text-sm font-medium text-dco-ink-primary">
              {study.breakdown.study_type}
            </dd>
          </div>

          <div className="min-w-0">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Identification strategy
            </dt>
            <dd className="mt-1 text-sm font-medium text-dco-ink-primary">
              {study.breakdown.identification_strategy}
            </dd>
          </div>

          <div className="min-w-0">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Data era
            </dt>
            <dd className="mt-1 text-sm font-medium text-dco-ink-primary">
              {study.breakdown.data_era}
            </dd>
          </div>

          <div className="min-w-0">
            <dt className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Primary topic
            </dt>
            <dd className="mt-1 text-sm font-medium text-dco-ink-primary">
              {study.primary_topic}
            </dd>
          </div>
        </dl>

        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
          <div className="min-w-0 space-y-5 lg:col-span-8">
            <div>
              <h3 className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
                Core empirical or theoretical claim
              </h3>
              <p className="dco-prose mt-2 text-dco-ink-primary">
                {study.breakdown.core_claim}
              </p>
            </div>

            <div data-section="abstract" className="border-t border-dco-gridline pt-5">
              <h3 className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
                Indexed abstract
              </h3>
              {study.abstract ? (
                <p className="dco-prose mt-2 text-dco-ink-quiet">
                  {study.abstract}
                </p>
              ) : (
                <p className="dco-marginalia mt-2">
                  Abstract unavailable in upstream pre-digital index.
                </p>
              )}
            </div>
          </div>

          <div className="min-w-0 space-y-3 border-t border-dco-gridline pt-5 lg:col-span-4 lg:border-l lg:border-t-0 lg:pl-6 lg:pt-0">
            <h3 className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
              Key variables & concepts
            </h3>
            <ul className="flex flex-wrap gap-2">
              {study.breakdown.key_variables.map((variable) => (
                <li
                  key={variable}
                  className="rounded-[2px] border border-dco-stone bg-dco-paper px-2.5 py-1 text-xs text-dco-ink-primary"
                >
                  {variable}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>

      {/* Inline Linked Live Replication Callout */}
      {study.replication_slug && replication ? (
        <section
          aria-labelledby="linked-replication-heading"
          className="border-y border-dco-gridline bg-dco-paper px-6 py-6"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="dco-kicker">
              {`Live Empirical Replication · ${replication.id}`}
            </p>
            <div className="flex flex-wrap items-center gap-2.5">
              <StatusBadge verdict={replication.verdict} size="md" />
              <span className="text-xs font-medium text-dco-ink-quiet">
                {`Verdict: ${replication.verdict}`}
              </span>
            </div>
          </div>

          <h2
            id="linked-replication-heading"
            className="mt-2 text-2xl font-semibold text-dco-ink-primary"
          >
            {replication.headline_takeaway}
          </h2>

          <p className="dco-prose mt-3 text-dco-ink-quiet">
            {replication.verdict_rationale}
          </p>

          <dl className="mt-5 grid grid-cols-1 gap-4 border-y border-dco-gridline py-4 sm:grid-cols-3">
            <div className="min-w-0">
              <dt className="text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                {`Original window (${replication.original_window})`}
              </dt>
              <dd className="dco-mono-stat mt-1 text-lg font-semibold text-dco-ink-primary">
                {formatWithUnit(
                  replication.original_estimate,
                  replication.metric_unit,
                )}
              </dd>
            </div>
            <div className="min-w-0">
              <dt className="text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                {`Modern window (${replication.modern_window})`}
              </dt>
              <dd className="dco-mono-stat mt-1 text-lg font-semibold text-dco-ink-primary">
                {formatWithUnit(
                  replication.modern_estimate,
                  replication.metric_unit,
                )}
              </dd>
            </div>
            <div className="min-w-0">
              <dt className="text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                Public data sources
              </dt>
              <dd className="mt-1 text-sm font-medium text-dco-ink-primary">
                {replication.providers.join(", ")}
              </dd>
              <dd className="text-xs text-dco-ink-subtitle">
                {replication.metric_name}
              </dd>
            </div>
          </dl>

          <div className="mt-5 flex flex-wrap items-center gap-4">
            <Link
              href={`/replications/${study.replication_slug}`}
              className="dco-btn-primary"
            >
              Inspect full live replication plate →
            </Link>
            <span className="text-xs text-dco-ink-subtitle">
              {`Live pull as of ${formatDateUtc(replication.data_as_of, { style: "short" })}`}
            </span>
          </div>
        </section>
      ) : null}

      {/* Reference Integrity & Forensic Audit Evidence */}
      <section
        aria-labelledby="audit-evidence-heading"
        className="space-y-8 border-t border-dco-gridline pt-8"
      >
        <div>
          <p className="dco-kicker">Forensic Record · Six Audit Pillars</p>
          <h2
            id="audit-evidence-heading"
            className="mt-1 text-2xl font-semibold text-dco-ink-primary"
          >
            Reference integrity and audit evidence
          </h2>
          <p className="dco-prose mt-2 text-dco-ink-quiet">
            Every audit flag carries an explicit epistemic provenance tier
            distinguishing publisher notices and peer-reviewed critiques from
            automated bibliographic checks, live empirical re-tests and
            methodological context notes.
          </p>
        </div>

        {/* Reference Audit Summary */}
        <div className="space-y-4">
          <h3 className="text-lg font-semibold text-dco-ink-primary">
            Bibliographic reference audit
          </h3>

          <dl className="grid grid-cols-2 gap-6 border-y border-dco-gridline py-4 lg:grid-cols-4">
            <div className="min-w-0">
              <dt className="text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                Crossref references
              </dt>
              <dd className="dco-mono-stat mt-1 text-xl font-semibold text-dco-ink-primary">
                {formatInteger(study.reference_audit.crossref_reference_count)}
              </dd>
            </div>

            <div className="min-w-0">
              <dt className="text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                OpenAlex references
              </dt>
              <dd className="dco-mono-stat mt-1 text-xl font-semibold text-dco-ink-primary">
                {formatInteger(study.reference_audit.openalex_reference_count)}
              </dd>
            </div>

            <div className="min-w-0">
              <dt className="text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                References with DOI
              </dt>
              <dd className="dco-mono-stat mt-1 text-xl font-semibold text-dco-ink-primary">
                {formatInteger(study.reference_audit.refs_with_doi)}
              </dd>
            </div>

            <div className="min-w-0">
              <dt className="text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                DOI resolution rate
              </dt>
              <dd className="dco-mono-stat mt-1 text-xl font-semibold text-dco-ink-primary">
                {formatPercent(study.reference_audit.resolved_ratio, {
                  isRatio: true,
                  decimals: 1,
                })}
              </dd>
            </div>
          </dl>

          {study.reference_audit.age_adjusted_exempt ? (
            <p className="dco-marginalia">
              Exempt from automated DOI resolution threshold (pre-1995
              publication or fewer than 10 Crossref references).
            </p>
          ) : null}

          {study.reference_audit.malformed_dois.length > 0 ? (
            <div className="space-y-1 text-sm text-dco-ink-quiet">
              <p className="font-medium text-dco-ink-primary">
                Malformed reference DOIs detected:
              </p>
              <ul className="dco-mono-stat list-disc pl-5 text-xs">
                {study.reference_audit.malformed_dois.map((badDoi) => (
                  <li key={badDoi} className="break-all">
                    {badDoi}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>

        {/* Cited Retracted Works Table */}
        {study.reference_audit.retracted_references.length > 0 ? (
          <div className="space-y-3">
            <h3 className="text-lg font-semibold text-dco-ink-primary">
              Cited retracted works
            </h3>
            <p className="text-sm text-dco-ink-quiet">
              Cross-checking this paper’s reference list against Retraction Watch
              identified the following retracted cited work
              {study.reference_audit.retracted_references.length === 1
                ? ""
                : "s"}
              . The retraction reasons below pertain strictly to the cited
              publication, not to this paper itself.
            </p>
            <div className="table-scroll-container">
              <table className="w-full min-w-[680px] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-dco-ink-contour text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                    <th scope="col" className="py-2.5 pr-4">
                      Cited retracted work & DOI
                    </th>
                    <th scope="col" className="py-2.5 px-3">
                      RW Record
                    </th>
                    <th scope="col" className="py-2.5 px-3">
                      Retracted
                    </th>
                    <th scope="col" className="py-2.5 pl-3">
                      Attributed reason
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-dco-gridline">
                  {study.reference_audit.retracted_references.map((ref) => (
                    <tr key={`${ref.doi}-${ref.rw_record_id}`} className="align-top">
                      <th scope="row" className="py-3 pr-4 font-normal">
                        <p className="font-medium text-dco-ink-primary">
                          {ref.title}
                        </p>
                        <a
                          href={formatDoiHref(ref.doi)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="dco-mono-stat mt-1 inline-block break-all text-xs text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
                        >
                          {ref.doi}
                        </a>
                      </th>
                      <td className="dco-mono-stat whitespace-nowrap py-3 px-3 text-xs text-dco-ink-quiet">
                        {ref.rw_record_id}
                      </td>
                      <td className="dco-mono-stat whitespace-nowrap py-3 px-3 text-xs text-dco-ink-quiet">
                        {formatDateUtc(ref.retraction_date, { style: "short" })}
                      </td>
                      <td className="py-3 pl-3 text-xs leading-relaxed text-dco-ink-quiet">
                        {`Retraction Watch reason for cited work: ${ref.reason}`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}

        {/* Published Critiques, Errata & Debates */}
        {study.published_critiques.length > 0 ? (
          <div className="space-y-3">
            <h3 className="text-lg font-semibold text-dco-ink-primary">
              Published critiques, errata and comment debates
            </h3>
            <div className="table-scroll-container">
              <table className="w-full min-w-[680px] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-dco-ink-contour text-xs uppercase tracking-[0.12em] text-dco-ink-subtitle">
                    <th scope="col" className="py-2.5 pr-4">
                      Critique or notice
                    </th>
                    <th scope="col" className="py-2.5 px-3">
                      Category
                    </th>
                    <th scope="col" className="py-2.5 px-3 text-right">
                      Year
                    </th>
                    <th scope="col" className="py-2.5 px-3 text-right">
                      Citations
                    </th>
                    <th scope="col" className="py-2.5 pl-3">
                      Source
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-dco-gridline">
                  {study.published_critiques.map((critique, idx) => (
                    <tr
                      key={`${critique.doi ?? critique.title}-${idx}`}
                      className="align-top"
                    >
                      <th scope="row" className="py-3 pr-4 font-normal">
                        {critique.doi ? (
                          <a
                            href={formatDoiHref(critique.doi)}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="break-words font-medium text-dco-ink-primary underline underline-offset-4 transition-colors hover:text-dco-sage-ink"
                          >
                            {critique.title}
                          </a>
                        ) : (
                          <span className="break-words font-medium text-dco-ink-primary">
                            {critique.title}
                          </span>
                        )}
                        <p className="mt-1 text-xs text-dco-ink-subtitle">
                          {[
                            critique.journal,
                            critique.doi ? `DOI: ${critique.doi}` : null,
                          ]
                            .filter(Boolean)
                            .join(" · ") || EM_DASH}
                        </p>
                      </th>
                      <td className="whitespace-nowrap py-3 px-3 text-xs text-dco-ink-quiet">
                        {CRITIQUE_CATEGORY_LABELS[critique.category]}
                      </td>
                      <td className="dco-mono-stat whitespace-nowrap py-3 px-3 text-right text-xs text-dco-ink-primary">
                        {critique.year !== null ? critique.year : EM_DASH}
                      </td>
                      <td className="dco-mono-stat whitespace-nowrap py-3 px-3 text-right text-xs text-dco-ink-primary">
                        {formatInteger(critique.citations)}
                      </td>
                      <td className="dco-mono-stat whitespace-nowrap py-3 pl-3 text-xs text-dco-ink-subtitle">
                        {critique.source}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}

        {/* Recorded Audit Flags */}
        <div className="space-y-4">
          <h3 className="text-lg font-semibold text-dco-ink-primary">
            {study.flags.length > 0
              ? `Recorded audit flags (${formatInteger(study.flags.length)})`
              : "Recorded audit flags"}
          </h3>

          {study.flags.length === 0 ? (
            <div className="border-y border-dco-gridline bg-dco-paper px-5 py-5">
              <p className="dco-prose text-dco-ink-quiet">
                No publisher retractions, documented coding errors, contested
                replications, retracted citations or automated methodological
                caveats were recorded for this paper across all six audit
                pillars.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-dco-gridline border-y border-dco-gridline">
              {study.flags.map((flag, idx) => {
                const evidenceEntries = Object.entries(flag.evidence ?? {});
                const safeUrls = flag.source_urls.filter((url) =>
                  isSafeHttpUrl(url),
                );
                return (
                  <article
                    key={`${flag.code}-${idx}`}
                    data-flag-code={flag.code}
                    className="space-y-4 py-6"
                  >
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
                      <StatusBadge
                        severity={flag.severity}
                        label={SEVERITY_LABELS[flag.severity]}
                        size="sm"
                      />
                      <span className="dco-mono-stat min-w-0 break-all text-xs font-medium text-dco-ink-primary">
                        {flag.code}
                      </span>
                      <span className="text-xs text-dco-ink-subtitle">
                        {`Pillar: ${flag.pillar}`}
                      </span>
                      <span className="rounded-[2px] border border-dco-stone bg-dco-paper px-2 py-0.5 text-xs text-dco-ink-quiet">
                        {`Epistemic provenance: ${flag.epistemic_tier}`}
                      </span>
                    </div>

                    <h4 className="text-lg font-semibold text-dco-ink-primary">
                      {flag.title}
                    </h4>

                    <p className="dco-prose text-dco-ink-quiet">
                      {flag.summary}
                    </p>

                    <p className="border-l-2 border-dco-sage-ink pl-4 text-sm leading-relaxed text-dco-ink-primary">
                      <span className="font-semibold">
                        Recommended change:{" "}
                      </span>
                      {flag.recommended_change}
                    </p>

                    {evidenceEntries.length > 0 ? (
                      <div className="space-y-2">
                        <h5 className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
                          Verifiable evidence record
                        </h5>
                        <div className="table-scroll-container">
                          <table className="w-full min-w-[520px] border-collapse text-left text-sm">
                            <tbody className="divide-y divide-dco-gridline">
                              {evidenceEntries.map(([evKey, evVal]) => (
                                <tr key={evKey} className="align-top">
                                  <th
                                    scope="row"
                                    className="w-48 whitespace-nowrap py-2.5 pr-4 text-xs font-medium text-dco-ink-subtitle"
                                  >
                                    {humaniseEvidenceKey(evKey)}
                                  </th>
                                  <td className="min-w-0 py-2.5 text-sm text-dco-ink-primary">
                                    {renderEvidenceValue(
                                      evKey,
                                      evVal,
                                      `${flag.code}-${idx}-${evKey}`,
                                    )}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    ) : null}

                    {safeUrls.length > 0 ? (
                      <div className="space-y-1.5">
                        <h5 className="text-xs font-medium uppercase tracking-[0.12em] text-dco-ink-subtitle">
                          Provenance source links
                        </h5>
                        <ul className="space-y-1">
                          {safeUrls.map((url) => (
                            <li key={url}>
                              <a
                                href={url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="dco-mono-stat break-all text-xs text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary"
                              >
                                {url}
                              </a>
                            </li>
                          ))}
                        </ul>
                      </div>
                    ) : null}
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
