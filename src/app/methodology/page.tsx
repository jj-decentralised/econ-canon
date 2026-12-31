import type { Metadata } from "next";
import Link from "next/link";
import {
  DcoCardStrip,
  DcoEditorialTable,
  DcoMatrix2x2,
  verdictToTone,
  type DcoCardStripStage,
  type DcoEditorialColumn,
  type DcoMatrixItem,
  type DcoMatrixQuadrantKey,
  type DcoMatrixQuadrantMeta,
  type DcoSrTable,
} from "@/components/charts";
import { StatusBadge } from "@/components/layout";
import { QuickJumpHydratorClient } from "@/app/_components/QuickJumpHydratorClient";
import {
  getAuditSummary,
  getDownloadManifest,
  getEvolutionData,
  getGeneratedManifest,
  getReplicationsIndex,
  getStudiesIndex,
  getSummary,
} from "@/lib/data";
import {
  EM_DASH,
  formatBytes,
  formatDateUtc,
  formatInteger,
  formatPercent,
  isSafeHttpUrl,
} from "@/lib/format";
import { AUDIT_STATUSES } from "@/lib/search";
import type {
  AuditPillar,
  AuditStatus,
  DataProvider,
  DownloadFileEntry,
  EpistemicTier,
  ReplicationSummary,
  ReplicationVerdict,
  StudyIndexItem,
} from "@/lib/types";

export const metadata: Metadata = {
  title: "Methodology, Audit Rubric & Downloads",
  description:
    "Full methodological specification of the 1,000-study corpus harvest, six-pillar audit rubric, five epistemic provenance tiers, replication verdict thresholds, keyless open data feeds, and SHA-256 bulk downloads.",
};

interface PillarRubricRow {
  readonly pillar: AuditPillar;
  readonly flagsEmitted: number;
  readonly flagCodes: string;
  readonly scopeNote: string;
}

interface EpistemicTierRow {
  readonly tier: EpistemicTier;
  readonly severityRange: string;
  readonly sourceBasis: string;
  readonly boundaryNote: string;
}

interface VerdictThresholdRow {
  readonly priority: string;
  readonly verdict: ReplicationVerdict;
  readonly count: number;
  readonly rule: string;
}

interface ProviderLedgerRow {
  readonly provider: DataProvider;
  readonly studiesUsing: number;
  readonly latestObservation: string;
  readonly endpointKey: string;
  readonly url: string;
  readonly coverageNote: string;
}

interface ScholarlyFeedRow {
  readonly name: string;
  readonly role: string;
  readonly url: string;
  readonly note: string;
}

interface MatrixCandidateSpec {
  readonly repId: string;
  readonly shortLabel: string;
}

const MATRIX_LANDMARK_CANDIDATES: readonly MatrixCandidateSpec[] = [
  // Top-Right (3): 2 Confirmed + 1 Partially Confirmed
  { repId: "REP-03", shortLabel: "Mankiw et al. (1992)" },
  { repId: "REP-42", shortLabel: "Mehra–Prescott ’85" },
  { repId: "REP-46", shortLabel: "Jegadeesh–Titman ’93" },
  // Top-Left (3): 2 Confirmed + 1 Partially Confirmed
  { repId: "REP-62", shortLabel: "Rodrik (2016)" },
  { repId: "REP-52", shortLabel: "Goldin (2006)" },
  { repId: "REP-05", shortLabel: "Acemoğlu et al. (2019)" },
  // Bottom-Right (3): 1 Regime Shifted + 1 Refuted + 1 Data Revised
  { repId: "REP-01", shortLabel: "Solow (1957)" },
  { repId: "REP-12", shortLabel: "Taylor ’93" },
  { repId: "REP-19", shortLabel: "Reinhart–Rogoff ’10" },
  // Bottom-Left (3): 2 Regime Shifted + 1 Refuted
  { repId: "REP-49", shortLabel: "Feldstein–Horioka ’80" },
  { repId: "REP-16", shortLabel: "Stock & Watson (2002)" },
  { repId: "REP-26", shortLabel: "Kuznets (1963)" },
] as const;

const MATRIX_QUADRANTS: Readonly<
  Record<DcoMatrixQuadrantKey, DcoMatrixQuadrantMeta>
> = {
  "top-right": {
    title: "Durable Canon Pillars",
    subtitle: "Top-half cites · Holds today",
  },
  "top-left": {
    title: "Robust Specialists",
    subtitle: "Specialised rank · Holds today",
  },
  "bottom-right": {
    title: "High-Impact Shifts",
    subtitle: "Top-half cites · Shifted/revised",
  },
  "bottom-left": {
    title: "Regime-Bound Diagnostics",
    subtitle: "Specialised rank · Shifted",
  },
};

function computeRobustnessScore(
  rep: ReplicationSummary,
  study: StudyIndexItem,
): number {
  const baseByVerdict: Record<ReplicationVerdict, number> = {
    Confirmed: 82,
    "Partially Confirmed / Attenuated": 60,
    "Regime Shifted / Evolved": 40,
    "Refuted / Reversed": 20,
    "Data Revised / Method Contested": 14,
  };
  const auditAdjustment: Record<AuditStatus, number> = {
    "Verified / Low Risk": 5,
    "Regime Shifted / Method Flags": 0,
    "Changes Needed / Contested": -4,
    "Retracted / Major Data Error": -6,
  };
  const deltaPenalty = Math.min(Math.abs(rep.delta_pct ?? 0), 100) * 0.04;
  const raw =
    baseByVerdict[rep.verdict] + auditAdjustment[study.audit_status] - deltaPenalty;
  return Number(Math.max(6, Math.min(94, raw)).toFixed(1));
}

function renderVerdictBadge(verdict: ReplicationVerdict) {
  if (verdict === "Data Revised / Method Contested") {
    return (
      <StatusBadge verdict={verdict} label="Data Revised" title={verdict} />
    );
  }
  return <StatusBadge verdict={verdict} />;
}

interface PillarMetadataSpec {
  readonly pillar: AuditPillar;
  readonly flagCodes: string;
  readonly scopeNote: string;
}

function buildPillarMetadata(counts: {
  readonly rwRows: number;
  readonly replicationsCount: number;
  readonly corpusCount: number;
}): readonly PillarMetadataSpec[] {
  return [
    {
      pillar: "Retraction & Correction",
      flagCodes:
        "DIRECT_RETRACTION · EXPRESSION_OF_CONCERN · FORMAL_CORRIGENDUM_ERRATUM",
      scopeNote: `Verified strictly against Crossref update-to notices, OpenAlex retraction flags, and ${formatInteger(counts.rwRows)} Retraction Watch records.`,
    },
    {
      pillar: "Reference Integrity",
      flagCodes:
        "CITES_RETRACTED_WORK · LOW_REFERENCE_RESOLUTION · CITATION_METADATA_DISCREPANCY",
      scopeNote:
        "Automated bibliographic cross-checking of DOI resolution, retracted downstream citations, and Crossref/OpenAlex count parity.",
    },
    {
      pillar: "Published Critiques & Replications",
      flagCodes:
        "DOCUMENTED_DATA_CODING_ERROR · CONTESTED_REPLICATION_RECORD · PUBLISHED_COMMENT_REPLY_DEBATE",
      scopeNote:
        "Curated peer-reviewed comment/reply literature, formal errata, and verified spreadsheet/coding error disclosures.",
    },
    {
      pillar: "Statistical & Econometric Risk",
      flagCodes:
        "MULTIPLE_TESTING_DECAY_RISK · SMALL_N_OR_SINGLE_REGIME_POWER · TWFE_HETEROGENEOUS_TREATMENT_RISK · PRE_MANDATORY_DATA_POLICY_ERA",
      scopeNote:
        "Evidence-grounded econometric risk indicators; pre-2005 data-availability era carries INFO severity and never escalates status.",
    },
    {
      pillar: "Causal Inference & Logical Fallacy Risk",
      flagCodes:
        "REGIME_EXTRAPOLATION_FALLACY · SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS · CORRELATION_CAUSATION_GAP · REVERSE_CAUSALITY_ENDOGENEITY",
      scopeNote:
        "Documents structural extrapolation hazards and published identification critiques without inferring author intent.",
    },
    {
      pillar: "Live Replication Outcome",
      flagCodes:
        "LIVE_REPLICATED_CONFIRMED · LIVE_REPLICATED_PARTIAL · LIVE_REPLICATED_REGIME_SHIFTED · LIVE_REPLICATED_REFUTED · LIVE_REPLICATED_DATA_REVISED",
      scopeNote: `Links all ${formatInteger(counts.replicationsCount)} out-of-sample live empirical replications back into the ${formatInteger(counts.corpusCount)}-study audit ledger with exact parameter evidence.`,
    },
  ];
}

function buildEpistemicTiers(counts: {
  readonly directRetractionCount: number;
  readonly errataCount: number;
  readonly corpusCount: number;
  readonly replicationsCount: number;
  readonly liveProvidersCount: number;
}): readonly EpistemicTierRow[] {
  return [
    {
      tier: "Official Retraction / Publisher Notice",
      severityRange: "CRITICAL – MEDIUM",
      sourceBasis:
        "Retraction Watch CSV, Crossref update-to notices, OpenAlex",
      boundaryNote: `Formal publisher actions only; ${formatInteger(counts.directRetractionCount)} direct retractions appear in this top-${formatInteger(counts.corpusCount)} corpus (${formatInteger(counts.errataCount)} formal errata/corrigenda).`,
    },
    {
      tier: "Published Peer-Reviewed Critique / Coding Error",
      severityRange: "CRITICAL – MEDIUM",
      sourceBasis:
        "Peer-reviewed comments, replies, and published errata DOIs",
      boundaryNote:
        "Every flag cites specific published critiques (e.g. Herndon, Ash & Pollin 2014; Aiken et al. 2015; Davey et al. 2015).",
    },
    {
      tier: "Automated Bibliographic / Reference Check",
      severityRange: "HIGH – INFO",
      sourceBasis:
        "Crossref reference lists, OpenAlex works, Retraction Watch DOI join",
      boundaryNote:
        "Pre-digital articles (pre-1995, or fewer than 10 Crossref references) are age-adjusted so incomplete OCR DOI capture is never misclassified as error.",
    },
    {
      tier: "Evidence-Grounded Methodological Risk",
      severityRange: "MEDIUM – INFO",
      sourceBasis:
        "Factor-zoo replication literature, publication era, sample scope",
      boundaryNote:
        "Indicates external-validity or multiple-testing risk; never implies data fabrication or misconduct.",
    },
    {
      tier: "Live Empirical Replication Divergence",
      severityRange: "HIGH – INFO",
      sourceBasis: `${formatInteger(counts.replicationsCount)} deterministic Python econometric scripts on ${formatInteger(counts.liveProvidersCount)} open data feeds`,
      boundaryNote:
        "Measures whether original-window estimates hold on modern 2000s–2026 macro-financial series.",
    },
  ];
}

const LIVE_PROVIDER_SPECS: readonly {
  readonly provider: DataProvider;
  readonly endpointKey: string;
  readonly fallbackUrl: string;
  readonly coverageNote: string;
}[] = [
  {
    provider: "FRED",
    endpointKey: "fred",
    fallbackUrl: "https://fred.stlouisfed.org/graph/fredgraph.csv",
    coverageNote: "US inflation, policy rates, GDP, labour, credit & spreads (keyless CSV)",
  },
  {
    provider: "World Bank",
    endpointKey: "world_bank",
    fallbackUrl: "https://api.worldbank.org/v2",
    coverageNote: "Cross-country GDP per capita, trade openness, poverty, urban & labour shares",
  },
  {
    provider: "OWID",
    endpointKey: "owid",
    fallbackUrl: "https://ourworldindata.org/grapher",
    coverageNote: "WID top-1% income shares, Maddison long-run GDP, CO₂ & energy intensity",
  },
  {
    provider: "IMF",
    endpointKey: "imf_datamapper",
    fallbackUrl: "https://www.imf.org/external/datamapper/api/v1",
    coverageNote: "Global public debt/GDP (WEO & Global Debt Database) and real output growth",
  },
  {
    provider: "JST Macrohistory",
    endpointKey: "jst_macrohistory",
    fallbackUrl: "https://www.macrohistory.net/database/",
    coverageNote: "18 advanced economies (1870–2020): credit, crises, housing, equity & debt",
  },
  {
    provider: "BIS",
    endpointKey: "bis_bulk",
    fallbackUrl: "https://data.bis.org/static/bulk",
    coverageNote: "Total private credit, household debt, credit-to-GDP gaps & effective FX rates",
  },
  {
    provider: "Ken French",
    endpointKey: "ken_french",
    fallbackUrl:
      "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
    coverageNote: "US five-factor asset pricing (Mkt-RF, SMB, HML, RMW, CMA) and momentum",
  },
  {
    provider: "Shiller",
    endpointKey: "shiller",
    fallbackUrl:
      "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv",
    coverageNote: "Long-run S&P 500 real prices, dividends, earnings and CAPE (PE10) since 1871",
  },
];

export default async function MethodologyPage() {
  const [
    downloadManifest,
    generatedManifest,
    summary,
    auditSummary,
    studiesIndex,
    replicationsIndex,
    evolutionData,
  ] = await Promise.all([
    getDownloadManifest(),
    getGeneratedManifest(),
    getSummary(),
    getAuditSummary(),
    getStudiesIndex(),
    getReplicationsIndex(),
    getEvolutionData(),
  ]);

  const corpusCount =
    generatedManifest?.counts.corpus_papers ?? summary?.corpus_count ?? 1000;
  const flaggedPapersCount =
    generatedManifest?.counts.flagged_papers ??
    auditSummary?.total_flagged ??
    583;
  const totalFlagsCount =
    generatedManifest?.counts.audit_flags_total ??
    auditSummary?.total_flags_emitted ??
    865;
  const replicationsCount =
    generatedManifest?.counts.replications ??
    summary?.replications_count ??
    replicationsIndex.length;
  const regimesCount =
    generatedManifest?.counts.evolution_regimes ??
    evolutionData?.regimes.length ??
    4;
  const shardsCount = generatedManifest?.counts.study_shards ?? 10;
  const rwRows = summary?.data_freshness.retraction_watch_rows ?? 75037;
  const downloadFiles: readonly DownloadFileEntry[] =
    downloadManifest?.files ?? [];

  const pipelineVersion = generatedManifest?.pipeline_version ?? "1.0.0";
  const fieldsCount = Object.keys(summary?.field_counts ?? {}).length || 12;
  const liveProvidersCount = LIVE_PROVIDER_SPECS.length;
  const directRetractionCount =
    auditSummary?.flag_code_counts?.DIRECT_RETRACTION ?? 0;
  const errataCount =
    auditSummary?.flag_code_counts?.FORMAL_CORRIGENDUM_ERRATUM ?? 0;
  const directReplicationsCount = replicationsIndex.filter(
    (r) => r.replication_scope === "Direct Macro/Financial Replication",
  ).length;
  const aggregateReplicationsCount = replicationsIndex.filter(
    (r) => r.replication_scope === "Aggregate Macro Structural Replication",
  ).length;
  const seriesRecordCount = replicationsIndex.reduce(
    (acc, rep) => acc + rep.series_ids.length,
    0,
  );
  const parallelBandsCount = evolutionData?.parallel_bands.length ?? 6;
  const smallMultiplesCount =
    evolutionData?.small_multiples.reduce(
      (sum, group) => sum + group.panels.length,
      0,
    ) ?? 18;

  const pipelineStages: DcoCardStripStage[] = [
    {
      id: "stage-corpus",
      number: "01",
      eyebrow: "Harvest",
      title: "Corpus Harvest",
      summary: `Ranks the top ${formatInteger(corpusCount)} most-cited economics and finance studies across ${formatInteger(fieldsCount)} disciplines using OpenAlex, Crossref, and IDEAS/RePEc.`,
      metric: { label: "Studies ranked", value: formatInteger(corpusCount) },
      tone: "stone",
    },
    {
      id: "stage-audit",
      number: "02",
      eyebrow: "Forensic Audit",
      title: "Six-Pillar Audit",
      summary:
        "Cross-checks Retraction Watch, DOI reference integrity, published critiques, and econometric risk across every paper in the corpus.",
      metric: {
        label: "Evidence-backed flags",
        value: `${formatInteger(totalFlagsCount)} (${formatInteger(flaggedPapersCount)} papers)`,
      },
      tone: "stone",
    },
    {
      id: "stage-replications",
      number: "03",
      eyebrow: "Live Data",
      title: `${formatInteger(replicationsCount)} Live Replications`,
      summary: `Re-estimates ${formatInteger(replicationsCount)} flagship empirical claims on original and modern windows using ${formatInteger(liveProvidersCount)} keyless open-access repositories.`,
      metric: {
        label: "Flagship replications",
        value: `${formatInteger(replicationsCount)} across ${formatInteger(liveProvidersCount)} feeds`,
      },
      tone: "stone",
    },
    {
      id: "stage-evolution",
      number: "04",
      eyebrow: "Macro Synthesis",
      title: "Four-Regime Monograph",
      summary: `Aligns ${formatInteger(parallelBandsCount)} parallel macro series and ${formatInteger(smallMultiplesCount)} locked-scale small multiples across ${formatInteger(regimesCount)} post-war structural regimes (1950–2026).`,
      metric: {
        label: "Regimes & panels",
        value: `${formatInteger(regimesCount)} regimes · ${formatInteger(smallMultiplesCount)} panels`,
      },
      tone: "stone",
    },
    {
      id: "stage-export",
      number: "05",
      eyebrow: "Reproducible Export",
      title: "Verification & Export",
      summary: `Validates every schema with strict Pydantic models, compiles ${formatInteger(shardsCount)} study shards, and hashes ${formatInteger(downloadFiles.length)} bulk CSV/JSON downloads.`,
      metric: {
        label: "Verified bundles",
        value: `${formatInteger(downloadFiles.length)} files · ${formatInteger(shardsCount)} shards`,
      },
      tone: "sage",
      focal: true,
    },
  ];

  // Build real Citation Influence × Empirical Robustness 2x2 Matrix from live data
  const studyBySlug = new Map<string, StudyIndexItem>(
    studiesIndex.map((s) => [s.slug, s]),
  );
  const repById = new Map<string, ReplicationSummary>(
    replicationsIndex.map((r) => [r.id, r]),
  );

  const matrixItems: DcoMatrixItem[] = [];
  const matrixSrRows: Array<readonly [string, string, string, string]> = [];
  for (const candidate of MATRIX_LANDMARK_CANDIDATES) {
    const rep = repById.get(candidate.repId);
    if (!rep || !rep.paper_slug) continue;
    const study = studyBySlug.get(rep.paper_slug);
    if (!study) continue;
    const xPercentile = Number(
      (((corpusCount + 1 - study.rank) / Math.max(corpusCount, 1)) * 100).toFixed(
        1,
      ),
    );
    const xClamped = Math.max(3, Math.min(97, xPercentile));
    const yRobustness = computeRobustnessScore(rep, study);
    matrixItems.push({
      id: rep.slug,
      label: candidate.shortLabel,
      x: xClamped,
      y: yRobustness,
      tone: verdictToTone(rep.verdict),
      focal: rep.id === "REP-19" || rep.id === "REP-03",
      size: Math.log10(Math.max(study.citations_openalex, 10)),
      labeled: true,
    });
    matrixSrRows.push([
      `${rep.paper_authors} (${rep.paper_year})`,
      xClamped.toFixed(1),
      rep.verdict,
      yRobustness.toFixed(1),
    ]);
  }

  const matrixSrTable: DcoSrTable = {
    caption: `Citation influence rank percentile versus empirical robustness score across ${formatInteger(matrixItems.length)} landmark studies`,
    headers: ["Study", "Rank percentile", "Verdict", "Robustness score"],
    rows: matrixSrRows,
  };

  const pillarRows: PillarRubricRow[] = buildPillarMetadata({
    rwRows,
    replicationsCount,
    corpusCount,
  }).map((meta) => ({
    pillar: meta.pillar,
    flagsEmitted: auditSummary?.pillar_counts?.[meta.pillar] ?? 0,
    flagCodes: meta.flagCodes,
    scopeNote: meta.scopeNote,
  }));

  const epistemicTiers = buildEpistemicTiers({
    directRetractionCount,
    errataCount,
    corpusCount,
    replicationsCount,
    liveProvidersCount,
  });

  const pillarColumns: readonly DcoEditorialColumn<PillarRubricRow>[] = [
    { key: "pillar", header: "Audit pillar", accessor: "pillar", rowHeader: true },
    {
      key: "flagsEmitted",
      header: "Flags emitted",
      numeric: true,
      format: "integer",
      accessor: "flagsEmitted",
    },
    {
      key: "flagCodes",
      header: "Active flag codes",
      mono: true,
      accessor: "flagCodes",
    },
    {
      key: "scopeNote",
      header: "Verification scope",
      marginalia: true,
      accessor: "scopeNote",
    },
  ];

  const epistemicColumns: readonly DcoEditorialColumn<EpistemicTierRow>[] = [
    { key: "tier", header: "Epistemic provenance tier", accessor: "tier", rowHeader: true },
    {
      key: "severityRange",
      header: "Severity span",
      mono: true,
      nowrap: true,
      accessor: "severityRange",
    },
    {
      key: "sourceBasis",
      header: "Primary evidence source",
      accessor: "sourceBasis",
    },
    {
      key: "boundaryNote",
      header: "Interpretation boundary",
      marginalia: true,
      accessor: "boundaryNote",
    },
  ];

  const verdictThresholdRows: VerdictThresholdRow[] = [
    {
      priority: "01",
      verdict: "Data Revised / Method Contested",
      count: summary?.verdict_counts["Data Revised / Method Contested"] ?? 0,
      rule: "Empirical recomputation of the original sample window on revised or corrected public series flips or materially alters the headline claim (e.g. REP-19 JST 1946–2009 mean +2.57% versus published −0.1%).",
    },
    {
      priority: "02",
      verdict: "Refuted / Reversed",
      count: summary?.verdict_counts["Refuted / Reversed"] ?? 0,
      rule: "Modern-window estimate reverses sign with p < 0.05, OR collapses inside |modern| < 0.20 × |original| with p > 0.20.",
    },
    {
      priority: "03",
      verdict: "Regime Shifted / Evolved",
      count: summary?.verdict_counts["Regime Shifted / Evolved"] ?? 0,
      rule: "Formal structural break test rejects stability (break p < 0.05) alongside either a sign flip or magnitude ratio outside [0.65×, 1.35×].",
    },
    {
      priority: "04",
      verdict: "Confirmed",
      count: summary?.verdict_counts["Confirmed"] ?? 0,
      rule: "Preserves original sign, lies within the [0.65×, 1.35×] stability band without partial-subset caveats, and satisfies p < 0.05 or theoretical band consistency.",
    },
    {
      priority: "05",
      verdict: "Partially Confirmed / Attenuated",
      count: summary?.verdict_counts["Partially Confirmed / Attenuated"] ?? 0,
      rule: "Retains original sign but attenuates or amplifies outside [0.65×, 1.35×], lacks modern statistical precision, or covers a partial subset of the original specification.",
    },
  ];

  const verdictColumns: readonly DcoEditorialColumn<VerdictThresholdRow>[] = [
    {
      key: "priority",
      header: "Order",
      mono: true,
      nowrap: true,
      accessor: "priority",
    },
    {
      key: "verdict",
      header: "Verdict classification",
      rowHeader: true,
      render: (row) => (
        <div className="flex flex-wrap items-center gap-2">
          {renderVerdictBadge(row.verdict)}
          <span className="text-sm font-medium text-dco-ink-primary">
            {row.verdict}
          </span>
        </div>
      ),
    },
    {
      key: "count",
      header: "Studies",
      numeric: true,
      format: "integer",
      accessor: "count",
    },
    {
      key: "share",
      header: "Share",
      numeric: true,
      render: (row) =>
        formatPercent(replicationsCount > 0 ? row.count / replicationsCount : 0, {
          isRatio: true,
          decimals: 1,
        }),
    },
    {
      key: "rule",
      header: "Deterministic statistical threshold (stats.py)",
      marginalia: true,
      accessor: "rule",
    },
  ];

  const sourceUrls = generatedManifest?.source_urls ?? {};
  const liveProviderRows: ProviderLedgerRow[] = LIVE_PROVIDER_SPECS.map(
    (spec) => ({
      provider: spec.provider,
      studiesUsing: summary?.provider_counts?.[spec.provider] ?? 0,
      latestObservation:
        summary?.data_freshness.providers?.[spec.provider] ?? EM_DASH,
      endpointKey: spec.endpointKey,
      url: isSafeHttpUrl(sourceUrls[spec.endpointKey])
        ? sourceUrls[spec.endpointKey].trim()
        : spec.fallbackUrl,
      coverageNote: spec.coverageNote,
    }),
  );

  const liveProviderColumns: readonly DcoEditorialColumn<ProviderLedgerRow>[] =
    [
      {
        key: "provider",
        header: "Data provider",
        accessor: "provider",
        rowHeader: true,
      },
      {
        key: "studiesUsing",
        header: "Replications",
        numeric: true,
        format: "integer",
        accessor: "studiesUsing",
      },
      {
        key: "latestObservation",
        header: "Latest obs.",
        mono: true,
        nowrap: true,
        accessor: "latestObservation",
      },
      {
        key: "url",
        header: "Official keyless endpoint",
        mono: true,
        render: (row) =>
          isSafeHttpUrl(row.url) ? (
            <a
              href={row.url.trim()}
              target="_blank"
              rel="noopener noreferrer"
              className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            >
              {row.url.trim().replace(/^https?:\/\//, "")} ↗
            </a>
          ) : (
            <span className="dco-mono-stat text-dco-ink-quiet">
              {row.url || EM_DASH}
            </span>
          ),
      },
      {
        key: "coverageNote",
        header: "Empirical coverage",
        marginalia: true,
        accessor: "coverageNote",
      },
    ];

  const scholarlyFeeds: ScholarlyFeedRow[] = [
    {
      name: "OpenAlex",
      role: "Primary citation index, yearly citation curves, open-access status",
      url: isSafeHttpUrl(sourceUrls.openalex)
        ? sourceUrls.openalex.trim()
        : "https://api.openalex.org/works",
      note: `Keyless polite pool; anchors top-${formatInteger(corpusCount)} ranking across ${formatInteger(fieldsCount)} economics & finance fields`,
    },
    {
      name: "Crossref",
      role: "DOI verification, reference DOI lists, publisher errata & update-to notices",
      url: isSafeHttpUrl(sourceUrls.crossref)
        ? sourceUrls.crossref.trim()
        : "https://api.crossref.org/works",
      note: "Supplies raw bibliographic reference lists and authoritative publisher correction metadata",
    },
    {
      name: "IDEAS / RePEc",
      role: "Economics working-paper handles, citation rankings & journal impact factors",
      url: isSafeHttpUrl(sourceUrls.ideas_repec)
        ? sourceUrls.ideas_repec.trim()
        : "https://ideas.repec.org/top/top.item.nbcites.html",
      note: "Cross-validates economics canon prominence alongside OpenAlex",
    },
    {
      name: "Retraction Watch (Crossref)",
      role: "Direct retraction and retracted-reference DOI matching",
      url: isSafeHttpUrl(sourceUrls.retraction_watch)
        ? sourceUrls.retraction_watch.trim()
        : "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv",
      note: `${formatInteger(rwRows)} official retraction records screened against all ${formatInteger(corpusCount)} papers and their references`,
    },
    {
      name: "OpenCitations",
      role: "Open citation graph cross-verification",
      url: isSafeHttpUrl(sourceUrls.opencitations)
        ? sourceUrls.opencitations.trim()
        : "https://opencitations.net/index/api/v2",
      note: "Public citation metadata verification feed",
    },
    {
      name: "Semantic Scholar",
      role: "Supplementary bibliographic cross-reference API",
      url: isSafeHttpUrl(sourceUrls.semantic_scholar)
        ? sourceUrls.semantic_scholar.trim()
        : "https://api.semanticscholar.org/graph/v1",
      note: "Keyless supplementary graph metadata endpoint",
    },
  ];

  const scholarlyColumns: readonly DcoEditorialColumn<ScholarlyFeedRow>[] = [
    { key: "name", header: "Scholarly feed", accessor: "name", rowHeader: true },
    { key: "role", header: "Audit & corpus role", accessor: "role" },
    {
      key: "url",
      header: "Public endpoint",
      mono: true,
      render: (row) =>
        isSafeHttpUrl(row.url) ? (
          <a
            href={row.url.trim()}
            target="_blank"
            rel="noopener noreferrer"
            className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            {row.url.trim().replace(/^https?:\/\//, "")} ↗
          </a>
        ) : (
          <span className="dco-mono-stat text-dco-ink-quiet">
            {row.url || EM_DASH}
          </span>
        ),
    },
    { key: "note", header: "Coverage note", marginalia: true, accessor: "note" },
  ];

  const generatedAtIso = formatDateUtc(
    generatedManifest?.generated_at ?? summary?.generated_at ?? "2026-12-31",
    { style: "iso" },
  );
  const pillarHeadline = `How ${formatInteger(totalFlagsCount)} evidence-backed flags distribute across six pillars`;
  const methodologyNavLinkClass =
    "inline-flex min-h-[44px] min-w-[44px] items-center text-dco-ink-quiet underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2 lg:min-h-[36px]";

  return (
    <article className="space-y-12">
      <QuickJumpHydratorClient />

      {/* Editorial Header */}
      <header className="border-b border-dco-gridline pb-8">
        <p className="dco-kicker">
          Methodology, audit rubric &amp; open data downloads
        </p>
        <h1 className="dco-headline mt-2">
          How the canon was audited and replicated
        </h1>
        <p className="dco-subtitle mt-3 max-w-3xl">
          Every figure, flag, and live replication on this site compiles
          deterministically from open, keyless public APIs and published
          academic registries — zero proprietary paywalls, zero fabricated
          abstracts, and verifiable SHA-256 bulk downloads.
        </p>

        {/* Single Primary CTA per viewport + Section Jump Links */}
        <div className="mt-6 flex flex-wrap items-center gap-4">
          <a href="#downloads" className="dco-btn-primary">
            Jump to bulk downloads
          </a>
          <nav
            aria-label="Methodology sections"
            className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm"
          >
            <a href="#pipeline" className={methodologyNavLinkClass}>
              Pipeline
            </a>
            <a href="#matrix" className={methodologyNavLinkClass}>
              Quadrant map
            </a>
            <a href="#audit-rubric" className={methodologyNavLinkClass}>
              Audit rubric
            </a>
            <a href="#verdict-rubric" className={methodologyNavLinkClass}>
              Verdict thresholds
            </a>
            <a href="#limitations" className={methodologyNavLinkClass}>
              Limitations
            </a>
            <a href="#provenance" className={methodologyNavLinkClass}>
              Data providers
            </a>
          </nav>
        </div>
      </header>

      {/* 5-Stage Reproducible Pipeline Card Strip */}
      <section id="pipeline" aria-label="Five-stage reproducible data pipeline">
        <DcoCardStrip
          stages={pipelineStages}
          kicker={`Reproducible architecture · Pipeline v${pipelineVersion}`}
          headline="Five deterministic stages from raw APIs to static broadsheet"
          subtitle="All four Python stages run offline from cached snapshots once fetched and export schema-verified JSON and CSV artefacts"
          provenance={`Framework: DCo Economic Canon reproducible build manifest (${generatedAtIso}).`}
          headingAs="h2"
        />
      </section>

      {/* Citation Influence × Empirical Robustness Quadrant Map */}
      <section id="matrix" aria-label="Citation influence versus empirical robustness map">
        <DcoMatrix2x2
          items={matrixItems}
          xAxisLabel="Corpus citation rank percentile (0–100)"
          yAxisLabel="Empirical robustness score (0–100)"
          xLowLabel="Specialised canon"
          xHighLabel="Most-cited canon"
          yLowLabel="Revised / reversed"
          yHighLabel="Confirmed today"
          quadrants={MATRIX_QUADRANTS}
          focalQuadrant="top-right"
          focalTone="sage"
          xDomain={[0, 100]}
          yDomain={[0, 100]}
          xSplit={50}
          ySplit={50}
          kicker={`Empirical cartography · ${formatInteger(matrixItems.length)} landmark studies`}
          headline="High citation prominence does not guarantee modern stability"
          subtitle={`Horizontal position reflects exact OpenAlex citation rank percentile inside the ${formatInteger(corpusCount)}-study canon; vertical position combines live replication verdict, audit status, and magnitude drift (colour locked to verdict)`}
          provenance={`Data: OpenAlex corpus ranking and ${formatInteger(replicationsCount)}-study live replication suite, compiled ${generatedAtIso}.`}
          note="Note – Bubble area scales with log10 citations; sage marks Confirmed, peach marks Partially Confirmed / Regime Shifted / Data Revised, and rose marks Refuted / Reversed."
          srTable={matrixSrTable}
          headingAs="h2"
        />
      </section>

      {/* Explicit 6-Pillar Audit Rubric & 5 Epistemic Provenance Tiers */}
      <section id="audit-rubric" aria-labelledby="audit-rubric-heading" className="space-y-8 border-t border-dco-gridline pt-10">
        <div>
          <p className="dco-kicker">Six-pillar audit rubric &amp; epistemic discipline</p>
          <h2
            id="audit-rubric-heading"
            className="mt-1 font-serif text-[clamp(1.5rem,1.25rem+1vw,2.15rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
          >
            Every audit flag carries an explicit epistemic tier
          </h2>
        </div>

        {/* Non-Accusation Pledge Well */}
        <aside
          aria-label="Epistemic non-accusation standard"
          className="border-y border-dco-gridline border-l-2 border-l-dco-sage-ink bg-dco-paper px-5 py-4"
        >
          <p className="dco-kicker text-dco-sage-ink">
            Non-accusation standard · Evidence before inference
          </p>
          <p className="dco-prose mt-1.5">
            An automated reference warning, published replication debate,
            methodological caveat, or post-publication regime break is{" "}
            <strong>never</strong> an allegation of scientific fraud or data
            fabrication. Only verified publisher notices and peer-reviewed
            coding-error disclosures receive critical status, and every single
            flag links directly to its primary source record.
          </p>
        </aside>

        <DcoEditorialTable
          rows={pillarRows}
          columns={pillarColumns}
          rowKey="pillar"
          virtualizeRows={false}
          kicker="Six audit pillars"
          headline={pillarHeadline}
          subtitle={`Audited across all ${formatInteger(corpusCount)} studies (${formatInteger(flaggedPapersCount)} studies carry at least one flag; informational era tags never escalate status)`}
          provenance={`Data: DCo Economic Canon 6-pillar audit ledger (${generatedAtIso}).`}
          headingAs="h3"
          ariaTitle={pillarHeadline}
        />

        <DcoEditorialTable
          rows={epistemicTiers}
          columns={epistemicColumns}
          rowKey="tier"
          virtualizeRows={false}
          kicker="Five epistemic provenance tiers"
          headline="Strict separation between publisher notices and econometric risk"
          subtitle={`Every flag in the ${formatInteger(corpusCount)}-study dossier displays its exact provenance tier alongside primary URLs`}
          provenance={`Framework: DCo Economic Canon audit taxonomy (${generatedAtIso}).`}
          headingAs="h3"
          ariaTitle="Strict separation between publisher notices and econometric risk"
        />

        {/* Composite AuditStatus Precedence Strip */}
        <div className="border-t border-dco-gridline pt-6">
          <p className="dco-kicker">
            Composite study status precedence (highest tier wins)
          </p>
          <dl className="mt-4 grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
            {AUDIT_STATUSES.map((status, idx) => {
              const count = summary?.audit_status_counts?.[status] ?? 0;
              return (
                <div
                  key={status}
                  className="space-y-2 border-t border-dco-gridline pt-3"
                >
                  <dt className="flex flex-col items-start gap-2">
                    <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
                      Tier 0{idx + 1}
                    </span>
                    <StatusBadge auditStatus={status} />
                    <span className="text-sm font-medium text-dco-ink-primary">
                      {status}
                    </span>
                  </dt>
                  <dd className="dco-mono-stat text-2xl font-semibold text-dco-ink-primary">
                    {formatInteger(count)}{" "}
                    <span className="text-xs font-normal text-dco-ink-quiet">
                      studies
                    </span>
                  </dd>
                </div>
              );
            })}
          </dl>
        </div>
      </section>

      {/* 5-Tier Replication Verdict Thresholds */}
      <section id="verdict-rubric" aria-label="Replication verdict decision thresholds" className="border-t border-dco-gridline pt-10">
        <DcoEditorialTable
          rows={verdictThresholdRows}
          columns={verdictColumns}
          rowKey="verdict"
          virtualizeRows={false}
          kicker="Deterministic replication rubric"
          headline="Five verdict tiers evaluated in strict statistical priority order"
          subtitle={`Applied uniformly across all ${formatInteger(replicationsCount)} flagship replications in pipeline/replications/src/replications/stats.py`}
          provenance={`Data: DCo Economic Canon ${formatInteger(replicationsCount)}-study live replication suite (${generatedAtIso}).`}
          headingAs="h2"
          ariaTitle="Five verdict tiers evaluated in strict statistical priority order"
        />
      </section>

      {/* Keyless Mode A Transparency & Epistemic Limitations */}
      <section
        id="limitations"
        aria-labelledby="limitations-heading"
        className="grid grid-cols-1 gap-8 border-t border-dco-gridline pt-10 lg:grid-cols-[minmax(0,60ch)_minmax(0,1fr)]"
      >
        <div className="space-y-4">
          <p className="dco-kicker">Keyless Mode A &amp; epistemic limitations</p>
          <h2
            id="limitations-heading"
            className="font-serif text-[clamp(1.5rem,1.25rem+1vw,2.15rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
          >
            Open reproducibility and honest disclosure of boundaries
          </h2>
          <div className="dco-prose space-y-4">
            <p>
              <strong>Keyless Mode A acquisition.</strong> Every corpus record,
              retraction check, and macroeconomic time series is fetched through
              public, unauthenticated endpoints (Mode A). Anyone cloning the
              repository can rerun the corpus harvest, audit engine, and all{" "}
              {formatInteger(replicationsCount)} replications without commercial
              data subscriptions or proprietary API credentials.
            </p>
            <p>
              <strong>Zero-fabrication pledge.</strong> Where upstream academic
              indexes lack a pre-digital abstract, journal impact factor, or
              OLS R² statistic, the pipeline preserves an explicit{" "}
              <code className="dco-mono-stat text-sm">null</code> rendered as an
              em-dash ({EM_DASH}). No synthetic summaries, interpolated series
              gaps, or guessed citation metrics are ever introduced. NBER
              working papers are resolved exclusively through Crossref and
              OpenAlex bibliographic APIs without scraping working-paper PDFs.
            </p>
            <p>
              <strong>Direct versus aggregate structural scope.</strong>{" "}
              {formatInteger(directReplicationsCount)} of the{" "}
              {formatInteger(replicationsCount)} flagship studies are direct
              macro-financial replications on matching public series.{" "}
              {formatInteger(aggregateReplicationsCount)} microdata-intensive
              studies (such as IRS individual tax returns or commuting-zone
              panels) are explicitly labelled{" "}
              <em>Aggregate Macro Structural Replication</em> and carry an
              inline scope caveat disclosing the aggregate benchmark used.
            </p>
          </div>
        </div>

        <aside className="space-y-4 border-t border-dco-gridline pt-5 lg:border-t-0 lg:border-l lg:pl-6 lg:pt-0">
          <p className="dco-kicker">Snapshot freshness ledger</p>
          <dl className="divide-y divide-dco-gridline text-sm">
            <div className="flex items-baseline justify-between gap-4 py-2">
              <dt className="text-dco-ink-quiet">Corpus snapshot</dt>
              <dd className="dco-mono-stat text-dco-ink-primary">
                {summary?.data_freshness.corpus_as_of ?? EM_DASH}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 py-2">
              <dt className="text-dco-ink-quiet">Audit execution</dt>
              <dd className="dco-mono-stat text-dco-ink-primary">
                {summary?.data_freshness.audit_as_of ?? EM_DASH}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 py-2">
              <dt className="text-dco-ink-quiet">Replications pull</dt>
              <dd className="dco-mono-stat text-dco-ink-primary">
                {summary?.data_freshness.replications_as_of ?? EM_DASH}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 py-2">
              <dt className="text-dco-ink-quiet">Latest macro observation</dt>
              <dd className="dco-mono-stat text-dco-ink-primary">
                {summary?.data_freshness.latest_observation_date ?? EM_DASH}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 py-2">
              <dt className="text-dco-ink-quiet">Retraction Watch rows</dt>
              <dd className="dco-mono-stat text-dco-ink-primary">
                {formatInteger(rwRows)}
              </dd>
            </div>
          </dl>
          <p className="dco-marginalia">
            All dates are normalised to UTC ISO-8601. Re-running the Python
            prefetch modules refreshes live series without altering schema
            contracts.
          </p>
        </aside>
      </section>

      {/* Data Provider Provenance Ledger (Live Data Providers + Scholarly Feeds) */}
      <section id="provenance" aria-labelledby="provenance-heading" className="space-y-8 border-t border-dco-gridline pt-10">
        <div>
          <p className="dco-kicker">
            Source provenance ·{" "}
            {formatInteger(liveProvidersCount + scholarlyFeeds.length)} open
            repositories
          </p>
          <h2
            id="provenance-heading"
            className="mt-1 font-serif text-[clamp(1.5rem,1.25rem+1vw,2.15rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
          >
            {formatInteger(liveProvidersCount)} live macroeconomic feeds and{" "}
            {formatInteger(scholarlyFeeds.length)} scholarly registries
          </h2>
        </div>

        <DcoEditorialTable
          rows={liveProviderRows}
          columns={liveProviderColumns}
          rowKey="provider"
          virtualizeRows={false}
          kicker="Live empirical replication providers"
          headline="Public macroeconomic and asset-pricing data repositories"
          subtitle={`All ${formatInteger(liveProvidersCount)} feeds operate in keyless Mode A across ${formatInteger(seriesRecordCount)} live series records`}
          provenance={`Data: DCo Economic Canon generated manifest (${generatedAtIso}).`}
          headingAs="h3"
          ariaTitle="Public macroeconomic and asset-pricing data repositories"
        />

        <DcoEditorialTable
          rows={scholarlyFeeds}
          columns={scholarlyColumns}
          rowKey="name"
          virtualizeRows={false}
          kicker="Bibliographic & integrity feeds"
          headline="Scholarly metadata and retraction verification registries"
          subtitle={`Used to rank the top ${formatInteger(corpusCount)} papers, resolve references, and check publisher notices`}
          provenance={`Data: DCo Economic Canon generated manifest (${generatedAtIso}).`}
          headingAs="h3"
          ariaTitle="Scholarly metadata and retraction verification registries"
        />
      </section>

      {/* Bulk Download Centre (#downloads) */}
      <section
        id="downloads"
        aria-labelledby="downloads-heading"
        className="space-y-6 border-t border-dco-gridline pt-10"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <div>
            <p className="dco-kicker">Bulk open datasets · SHA-256 verified</p>
            <h2
              id="downloads-heading"
              className="mt-1 font-serif text-[clamp(1.5rem,1.25rem+1vw,2.15rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
            >
              Download the complete audited corpus and replication bundles
            </h2>
            <p className="dco-subtitle mt-2 max-w-3xl">
              Static UTF-8 CSV and JSON distributions matching every record
              displayed across the observatory, accompanied by a machine-readable
              checksum manifest.
            </p>
          </div>
          <a
            href="/data/downloads/manifest.json"
            download="manifest.json"
            className="dco-btn-secondary"
          >
            Download manifest.json
          </a>
        </div>

        {downloadFiles.length === 0 ? (
          <div
            role="status"
            className="border-y border-dco-gridline bg-dco-paper px-5 py-6 text-sm text-dco-ink-quiet"
          >
            <p className="font-serif italic">
              The static bulk download manifest is temporarily unavailable.
              Inspect{" "}
              <a
                href="/data/downloads/manifest.json"
                download="manifest.json"
                className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
              >
                manifest.json
              </a>{" "}
              directly or export live slices from the study and replication
              views below.
            </p>
          </div>
        ) : (
          <ul className="divide-y divide-dco-gridline border-y border-dco-gridline">
            {downloadFiles.map((entry) => (
              <li
                key={entry.filename}
                className="dco-ledger-row flex flex-col gap-4 py-5 lg:flex-row lg:items-center lg:justify-between"
              >
                <div className="min-w-0 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="dco-mono-stat rounded-xs border border-dco-gridline bg-dco-paper px-2 py-0.5 text-xs font-medium uppercase text-dco-ink-contour">
                      {entry.format}
                    </span>
                    <h3 className="font-serif text-lg font-semibold text-dco-ink-primary">
                      {entry.label}
                    </h3>
                  </div>
                  <p className="text-sm leading-relaxed text-dco-ink-quiet">
                    {entry.description}
                  </p>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-0.5 text-xs text-dco-ink-subtitle">
                    <span className="dco-mono-stat">
                      {formatInteger(entry.record_count)} records
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className="dco-mono-stat">
                      {formatBytes(entry.size_bytes)}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className="dco-mono-stat">
                      Generated{" "}
                      {formatDateUtc(entry.generated_at, { style: "iso" })}
                    </span>
                  </div>
                  <p className="dco-mono-stat break-all text-xs text-dco-ink-quiet">
                    SHA-256: {entry.sha256}
                  </p>
                </div>

                <div className="shrink-0">
                  <a
                    href={entry.path}
                    download={entry.filename}
                    className="dco-btn-secondary"
                  >
                    Download {entry.filename}
                  </a>
                </div>
              </li>
            ))}
          </ul>
        )}

        <div className="flex flex-wrap items-center justify-between gap-4 pt-2 text-sm text-dco-ink-quiet">
          <p>
            Need a narrower subset? Filter and export live slices directly on{" "}
            <Link
              href="/studies"
              className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            >
              {formatInteger(corpusCount)} Studies
            </Link>{" "}
            or any individual{" "}
            <Link
              href="/replications"
              className="text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            >
              Replication plate
            </Link>
            .
          </p>
          <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
            Manifest v{downloadManifest?.version ?? "1.0.0"} ·{" "}
            {formatDateUtc(downloadManifest?.generated_at ?? generatedAtIso, {
              style: "iso",
            })}
          </span>
        </div>
      </section>
    </article>
  );
}
