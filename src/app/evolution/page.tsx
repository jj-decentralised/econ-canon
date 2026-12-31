import type { Metadata } from "next";
import Link from "next/link";
import { Fragment } from "react";
import {
  DcoBarChart,
  DcoCardStrip,
  DcoEditorialTable,
  DcoParallelBands,
  DcoSmallMultiples,
  evolutionGroupToSmallMultiplesProps,
  evolutionToParallelBandsProps,
  regimesToCardStripStages,
  type DcoCardStripStage,
  type DcoEditorialColumn,
  type DcoSrTable,
  type DcoStackedBarDatum,
} from "@/components/charts";
import { StatusBadge } from "@/components/layout";
import { QuickJumpHydratorClient } from "@/app/_components/QuickJumpHydratorClient";
import {
  getEvolutionData,
  getReplicationsIndex,
  getStudiesBySlugs,
} from "@/lib/data";
import {
  EM_DASH,
  formatDateUtc,
  formatInteger,
  formatNumber,
  formatPercent,
  formatSignedNumber,
} from "@/lib/format";
import type {
  EvolutionData,
  EvolutionRegime,
  EvolutionRegimeId,
  EvolutionThemeScorecardRow,
  ReplicationSummary,
  ReplicationVerdict,
  StudyDossier,
} from "@/lib/types";

export const metadata: Metadata = {
  title: "How the Economy Evolved",
  description:
    "A four-regime empirical monograph tracing macroeconomic evolution from 1950 to 2026 across 70 flagship replications, six parallel macro bands, eighteen locked-scale small multiples, and twenty landmark cited dossiers.",
};

interface RegimeEditorialGloss {
  readonly marginaliaHeading: string;
  readonly synthesisLead: string;
}

const REGIME_EDITORIAL_GLOSSES: Readonly<
  Record<EvolutionRegimeId, RegimeEditorialGloss>
> = {
  "pre-1980": {
    marginaliaHeading: "Marginalia · Expectations & supply shocks",
    synthesisLead:
      "Foundational growth accounting, inflation-unemployment dynamics, oil transmission, and distributional development were codified in this period through landmark contributions by",
  },
  "great-moderation": {
    marginaliaHeading: "Marginalia · Stability beneath rising leverage",
    synthesisLead:
      "Monetary policy rules, volatility moderation, rising top-end income concentration, equity valuation predictability, and global trade openness anchored empirical debate through work by",
  },
  "gfc-zlb": {
    marginaliaHeading: "Marginalia · Balance sheets at the zero bound",
    synthesisLead:
      "Post-crisis macroeconomics re-centred on public debt sustainability, low-rate fiscal space, banking credit booms, household leverage, and downside macro risk via studies by",
  },
  "post-covid": {
    marginaliaHeading: "Marginalia · Supply bottlenecks & negative r − g",
    synthesisLead:
      "The 2020s tested long-run productivity trends, declining labour shares, Beveridge-curve labour matching, manufacturing trade exposure, and climate-growth decoupling highlighted by",
  },
};

const THEME_SHORT_LABELS: Readonly<Record<string, string>> = {
  "Growth, Convergence & Institutions": "Growth & Institutions",
  "Inflation, Monetary Policy & Cycles": "Inflation & Monetary Policy",
  "Fiscal Policy & Sovereign Debt": "Fiscal & Sovereign Debt",
  "Inequality & Capital-Labour Share": "Inequality & Labour Share",
  "Banking Crises & Credit Cycles": "Banking & Credit Cycles",
  "Asset Pricing & Market Efficiency": "Asset Pricing & Efficiency",
  "Labour Markets & Demographics": "Labour & Demographics",
  "Trade, Exchange Rates & Globalisation": "Trade, FX & Globalisation",
  "Energy, Climate & Structural Change": "Energy & Structural Change",
};

const COUNT_WORDS = [
  "zero",
  "one",
  "two",
  "three",
  "four",
  "five",
  "six",
  "seven",
  "eight",
  "nine",
  "ten",
] as const;

function countWord(n: number, capitalise = false): string {
  const base = COUNT_WORDS[n] ?? String(n);
  return capitalise ? `${base[0].toUpperCase()}${base.slice(1)}` : base;
}

function findBandYearValue(
  evolution: EvolutionData,
  bandId: string,
  year: number,
): number | null {
  const band = evolution.parallel_bands.find((b) => b.id === bandId);
  const pt = band?.points.find((p) => p.year === year);
  return pt && typeof pt.value === "number" && Number.isFinite(pt.value)
    ? pt.value
    : null;
}

function formatRegimeStatValue(value: string, unit: string): string {
  const trimmedUnit = unit.trim();
  if (!trimmedUnit) {
    return value;
  }
  if (trimmedUnit.startsWith("%") || trimmedUnit.startsWith("×")) {
    return `${value}${trimmedUnit}`;
  }
  return `${value}\u00A0${trimmedUnit}`;
}

function buildRegimeMarginaliaNote(
  regime: EvolutionRegime,
  regimeReplications: readonly ReplicationSummary[],
  repBySlug: ReadonlyMap<string, ReplicationSummary>,
  regimeById: ReadonlyMap<EvolutionRegimeId, EvolutionRegime>,
  evolution: EvolutionData,
): string {
  const total = regimeReplications.length;
  const shiftedOrReversed = regimeReplications.filter(
    (r) =>
      r.verdict === "Regime Shifted / Evolved" ||
      r.verdict === "Refuted / Reversed",
  ).length;
  const confirmed = regimeReplications.filter(
    (r) => r.verdict === "Confirmed",
  ).length;

  switch (regime.id) {
    case "pre-1980": {
      const solow = repBySlug.get("rep-01-solow-tfp-growth");
      const hamilton = repBySlug.get("rep-17-hamilton-oil-shocks-macroeconomy");
      const solowRange =
        solow !== undefined
          ? `${formatPercent(solow.original_estimate, { decimals: 1 })} to ${formatPercent(solow.modern_estimate, { decimals: 1 })}`
          : "80.1% to 47.8%";
      const oilRange =
        hamilton !== undefined
          ? `${formatSignedNumber(hamilton.original_estimate, { decimals: 3 })} to ${formatSignedNumber(hamilton.modern_estimate, { decimals: 3 })}`
          : "−0.108 to +0.024";
      return `${countWord(shiftedOrReversed, true)} of the era’s ${countWord(total)} featured relationships shifted or reversed on live data: Solow’s TFP growth share fell from ${solowRange}, the static Phillips curve flattened after 1984 before re-steepening post-2020, the US shale revolution broke the post-war oil-shock recession link (${oilRange}), and Kuznets’s inequality decline reversed after 1980 — leaving only Friedman’s expectations pass-through confirmed (${confirmed} of ${total}).`;
    }
    case "great-moderation": {
      const preVol =
        regimeById
          .get("pre-1980")
          ?.key_stats.find((s) => s.label === "US GDP growth volatility")
          ?.value ?? "4.9";
      const gmVol =
        regime.key_stats.find((s) => s.label === "US GDP growth volatility")
          ?.value ?? "2.1";
      const capeStat = regime.key_stats.find(
        (s) => s.label === "Mean S&P 500 CAPE",
      );
      const capeLabel = capeStat
        ? formatRegimeStatValue(capeStat.value, capeStat.unit)
        : "23.4×";
      return `Headline output volatility more than halved from ${preVol} to ${gmVol} percentage points across ${regime.years}, yet calm consumer prices masked expanding valuation multiples (CAPE averaging ${capeLabel}) and rising top-1% pre-tax income concentration — with ${countWord(shiftedOrReversed)} of ${countWord(total)} featured relationships later shifting or reversing and only Frankel–Romer trade openness confirmed (${confirmed} of ${total}).`;
    }
    case "gfc-zlb": {
      const creditPeakVal = findBandYearValue(
        evolution,
        "us-private-credit",
        2008,
      );
      const creditPeak =
        creditPeakVal !== null
          ? formatPercent(creditPeakVal, { decimals: 1 })
          : "171.3%";
      const policyStat = regime.key_stats.find(
        (s) => s.label === "Mean federal funds rate",
      );
      const policyRate = policyStat
        ? formatRegimeStatValue(policyStat.value, policyStat.unit)
        : "0.7%";
      return `With US private credit peaking at ${creditPeak} of GDP in 2008 and policy rates averaging ${policyRate} across ${regime.years}, credit-cycle diagnostics and tail-risk frameworks gained primacy whilst contested sovereign-debt threshold claims (REP-19) required major empirical revision — leaving only lagged credit-boom crisis prediction confirmed (${confirmed} of ${total}).`;
    }
    case "post-covid": {
      const cpi2022Val = findBandYearValue(evolution, "us-cpi-inflation", 2022);
      const ff2024Val = findBandYearValue(evolution, "us-fed-funds", 2024);
      const cpi2022 =
        cpi2022Val !== null
          ? formatPercent(cpi2022Val, { decimals: 1 })
          : "8.0%";
      const ff2024 =
        ff2024Val !== null
          ? formatPercent(ff2024Val, { decimals: 1 })
          : "5.1%";
      const rgSpread =
        regime.key_stats.find((s) => s.label === "Mean US r − g spread")
          ?.value ?? "−2.9";
      return `Despite ${cpi2022} headline CPI inflation in 2022 and a ${ff2024} federal funds average in 2024, rapid nominal growth kept the ${regime.years} interest-growth differential at ${rgSpread} percentage points alongside structural shifts in labour matching, trade, and carbon intensity — while productivity slowdown and declining labour share remained confirmed (${confirmed} of ${total}).`;
    }
  }
}

function renderVerdictBadge(
  verdict: ReplicationVerdict,
  size: "sm" | "md" = "sm",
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

interface ScorecardTableRow extends EvolutionThemeScorecardRow {
  readonly isTotal?: boolean;
}

export default async function EvolutionPage() {
  const [evolution, replications] = await Promise.all([
    getEvolutionData(),
    getReplicationsIndex(),
  ]);

  if (!evolution) {
    return (
      <div className="border-y border-dco-gridline bg-dco-paper px-6 py-12 text-center">
        <QuickJumpHydratorClient />
        <p className="font-serif text-xl font-semibold text-dco-ink-primary">
          Evolution monograph dataset unavailable
        </p>
        <p className="mt-2 text-base text-dco-ink-quiet">
          The compiled four-regime synthesis file could not be loaded from disk.
        </p>
      </div>
    );
  }

  const allFeaturedPaperSlugs: string[] = [];
  const seenPaperSlugs = new Set<string>();
  for (const regime of evolution.regimes) {
    for (const slug of regime.featured_paper_slugs) {
      if (!seenPaperSlugs.has(slug)) {
        seenPaperSlugs.add(slug);
        allFeaturedPaperSlugs.push(slug);
      }
    }
  }

  const featuredStudies = await getStudiesBySlugs(allFeaturedPaperSlugs);
  const studyBySlug = new Map<string, StudyDossier>(
    featuredStudies.map((study) => [study.slug, study]),
  );
  const repBySlug = new Map<string, ReplicationSummary>(
    replications.map((rep) => [rep.slug, rep]),
  );

  // Assign deterministic 1..N citation numbers in reading order across all 4 regimes
  const citationNumberBySlug = new Map<string, number>();
  let nextCitationNumber = 1;
  for (const regime of evolution.regimes) {
    for (const slug of regime.featured_paper_slugs) {
      if (!citationNumberBySlug.has(slug)) {
        citationNumberBySlug.set(slug, nextCitationNumber);
        nextCitationNumber += 1;
      }
    }
  }

  // Enrich regimesToCardStripStages with tightly formatted units & in-page jump links
  const baseCardStages = regimesToCardStripStages(
    evolution.regimes,
    "post-covid",
  );
  const regimeById = new Map<EvolutionRegimeId, EvolutionRegime>(
    evolution.regimes.map((r) => [r.id, r]),
  );
  const cardStages: DcoCardStripStage[] = baseCardStages.map((stage) => {
    const regime = regimeById.get(stage.id as EvolutionRegimeId);
    const tightenedDetails = regime
      ? regime.key_stats.map((s) => ({
          label: s.label,
          value: formatRegimeStatValue(s.value, s.unit),
        }))
      : stage.details;
    return {
      ...stage,
      details: tightenedDetails,
      footer: (
        <a
          href={`#${stage.id}`}
          className="inline-flex min-h-[44px] min-w-[44px] lg:min-h-[36px] items-center text-sm font-medium text-dco-sage-ink underline underline-offset-4 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
        >
          Read regime essay →
        </a>
      ),
    };
  });

  const parallelBandsProps = evolutionToParallelBandsProps(evolution, {
    focalBandId: "us-cpi-inflation",
  });

  const parallelBandsSrTable: DcoSrTable = {
    caption:
      "Six synchronised macroeconomic series across four post-war regimes (1950–2026)",
    headers: ["Indicator", "Unit", "Primary source", "Latest non-null value"],
    rows: evolution.parallel_bands.map((band) => {
      let latestText: string = EM_DASH;
      for (let i = band.points.length - 1; i >= 0; i -= 1) {
        const pt = band.points[i];
        if (pt.value !== null && Number.isFinite(pt.value)) {
          latestText = `${formatRegimeStatValue(formatNumber(pt.value), band.unit)} (${pt.year})`;
          break;
        }
      }
      return [band.title, band.unit, band.provider_attribution, latestText];
    }),
  };

  // 9-theme scorecard stacked bar data strictly locked to 3 DCO verdict tones + exact 5-verdict ledger
  const stackedThemeData: DcoStackedBarDatum[] = evolution.theme_scorecard.map(
    (row) => ({
      id: row.theme.toLowerCase().replace(/[^a-z0-9]+/g, "-"),
      label: THEME_SHORT_LABELS[row.theme] ?? row.theme,
      segments: [
        {
          key: "confirmed",
          label: "Confirmed",
          value: row.confirmed,
          tone: "sage",
        },
        {
          key: "shifted-partial-revised",
          label: "Evolved / Partial / Data revised",
          value: row.partial + row.regime_shifted + row.data_revised,
          tone: "peach",
        },
        {
          key: "refuted",
          label: "Refuted / Reversed",
          value: row.refuted,
          tone: "rose",
        },
      ],
    }),
  );

  const scorecardTotals: ScorecardTableRow = evolution.theme_scorecard.reduce<ScorecardTableRow>(
    (acc, row) => ({
      theme: "All nine macroeconomic themes",
      total: acc.total + row.total,
      confirmed: acc.confirmed + row.confirmed,
      partial: acc.partial + row.partial,
      regime_shifted: acc.regime_shifted + row.regime_shifted,
      refuted: acc.refuted + row.refuted,
      data_revised: acc.data_revised + row.data_revised,
      isTotal: true,
    }),
    {
      theme: "All nine macroeconomic themes",
      total: 0,
      confirmed: 0,
      partial: 0,
      regime_shifted: 0,
      refuted: 0,
      data_revised: 0,
      isTotal: true,
    },
  );

  const scorecardRows: ScorecardTableRow[] = [
    ...evolution.theme_scorecard,
    scorecardTotals,
  ];

  const scorecardSrTable: DcoSrTable = {
    caption: `Replication verdict composition across nine macroeconomic themes (${formatInteger(scorecardTotals.total)} flagship studies)`,
    headers: [
      "Macroeconomic theme",
      "Confirmed",
      "Partially confirmed",
      "Regime shifted",
      "Refuted / reversed",
      "Data revised",
      "Total",
    ],
    rows: [
      ...evolution.theme_scorecard.map((row) => [
        row.theme,
        row.confirmed,
        row.partial,
        row.regime_shifted,
        row.refuted,
        row.data_revised,
        row.total,
      ]),
      [
        scorecardTotals.theme,
        scorecardTotals.confirmed,
        scorecardTotals.partial,
        scorecardTotals.regime_shifted,
        scorecardTotals.refuted,
        scorecardTotals.data_revised,
        scorecardTotals.total,
      ],
    ],
  };

  const totalSmallMultiplePanels = evolution.small_multiples.reduce(
    (sum, group) => sum + group.panels.length,
    0,
  );

  const scorecardColumns: readonly DcoEditorialColumn<ScorecardTableRow>[] = [
    {
      key: "theme",
      header: "Macroeconomic theme",
      accessor: "theme",
      rowHeader: true,
    },
    {
      key: "confirmed",
      header: "Confirmed",
      numeric: true,
      format: "integer",
      accessor: "confirmed",
    },
    {
      key: "partial",
      header: "Partial",
      numeric: true,
      format: "integer",
      accessor: "partial",
    },
    {
      key: "regime_shifted",
      header: "Regime shifted",
      numeric: true,
      format: "integer",
      accessor: "regime_shifted",
    },
    {
      key: "refuted",
      header: "Refuted",
      numeric: true,
      format: "integer",
      accessor: "refuted",
    },
    {
      key: "data_revised",
      header: "Data revised",
      numeric: true,
      format: "integer",
      accessor: "data_revised",
    },
    {
      key: "total",
      header: "Total",
      numeric: true,
      format: "integer",
      accessor: "total",
    },
    {
      key: "hold_rate",
      header: "Confirmed share",
      numeric: true,
      render: (row) =>
        formatPercent(row.total > 0 ? row.confirmed / row.total : 0, {
          isRatio: true,
          decimals: 0,
        }),
    },
  ];

  const generatedIso = formatDateUtc(evolution.generated_at, { style: "iso" });

  return (
    <article className="space-y-12">
      <QuickJumpHydratorClient />

      {/* Editorial Monograph Masthead */}
      <header className="border-b border-dco-gridline pb-8">
        <p className="dco-kicker">Four macroeconomic regimes · 1950–2026</p>
        <h1 className="dco-headline mt-2">
          How the economy evolved across four regimes
        </h1>
        <p className="dco-subtitle mt-3 max-w-3xl">
          An empirical broadsheet tracing seventy-six years of inflation,
          interest rates, public and private leverage, asset premia, and labour
          markets — linking twenty canonical dossiers and seventy live
          replications to the structural breaks that reshaped them.
        </p>

        {/* Jump Navigation Bar */}
        <nav
          aria-label="Monograph sections"
          className="mt-6 flex flex-wrap items-center gap-x-5 gap-y-1 border-t border-dco-gridline pt-4 text-sm lg:gap-y-2"
        >
          {evolution.regimes.map((regime, idx) => (
            <a
              key={regime.id}
              href={`#${regime.id}`}
              className="inline-flex min-h-[44px] min-w-[44px] lg:min-h-[36px] items-center gap-1.5 text-dco-ink-contour underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-sage-ink hover:decoration-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
            >
              <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
                0{idx + 1}
              </span>
              <span>{regime.label}</span>
            </a>
          ))}
          <a
            href="#small-multiples"
            className="inline-flex min-h-[44px] min-w-[44px] lg:min-h-[36px] items-center text-dco-ink-quiet underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            {formatInteger(totalSmallMultiplePanels)} small multiples
          </a>
          <a
            href="#theme-scorecard"
            className="inline-flex min-h-[44px] min-w-[44px] lg:min-h-[36px] items-center text-dco-ink-quiet underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
          >
            Theme scorecard
          </a>
        </nav>
      </header>

      {/* Numbered 4-Regime Overview Strip */}
      <DcoCardStrip
        stages={cardStages}
        kicker="Four empirical eras"
        headline="Post-war economic history divides into four distinct regimes"
        subtitle="Mean annual macroeconomic benchmarks across 1950–2026; Post-COVID 2020s highlighted as active regime"
        provenance={`Data: FRED, IMF Global Debt, BIS, OWID and Shiller, compiled ${generatedIso}.`}
        headingAs="h2"
      />

      {/* Full-Width 6-Band Parallel Synthesis */}
      <section aria-label="Parallel-band macroeconomic synthesis">
        <DcoParallelBands
          {...parallelBandsProps}
          kicker="Parallel-band space-time narrative"
          headline="Six macro indicators trace seventy-six years of structural change"
          subtitle="Synchronised annual trajectories (1950–2026) aligned to canonical regime breaks; US CPI inflation highlighted in sage"
          provenance={`Data: FRED (CPIAUCSL, FEDFUNDS), IMF (GG_DEBT_GDP), BIS (WS_TC), OWID / WID and Shiller PE10, compiled ${generatedIso}.`}
          note="Note – Missing historical intervals appear as explicit gaps rather than interpolated curves; 2026 reflects latest released observations."
          srTable={parallelBandsSrTable}
          headingAs="h2"
        />

        {/* Hairline 6-series clickable replication index strip */}
        <div className="mt-3 border-b border-dco-gridline pb-5">
          <p className="dco-kicker mb-2 text-[0.75rem]">
            Inspect each band’s full live replication plate
          </p>
          <ul className="grid grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2 lg:grid-cols-3">
            {evolution.parallel_bands.map((band) => (
              <li key={band.id} className="min-w-0">
                <Link
                  href={`/replications/${band.linked_replication_slug}`}
                  className="group flex min-h-[44px] lg:min-h-[34px] items-center justify-between gap-2 text-sm text-dco-ink-primary transition-colors hover:text-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                >
                  <span className="font-medium underline decoration-dco-gridline underline-offset-4 group-hover:decoration-dco-sage-ink">
                    {band.title}
                  </span>
                  <span className="dco-mono-stat shrink-0 text-xs text-dco-ink-subtitle">
                    {band.provider_attribution} →
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* The 4 Anchored Regime Editorial Essay Sections */}
      <div className="space-y-12">
        {evolution.regimes.map((regime, regimeIdx) => {
          const gloss = REGIME_EDITORIAL_GLOSSES[regime.id];
          const regimeStudies = regime.featured_paper_slugs
            .map((slug) => studyBySlug.get(slug))
            .filter((s): s is StudyDossier => Boolean(s));
          const regimeReplications = regime.featured_replication_slugs
            .map((slug) => repBySlug.get(slug))
            .filter((r): r is ReplicationSummary => Boolean(r));
          const marginaliaNote = buildRegimeMarginaliaNote(
            regime,
            regimeReplications,
            repBySlug,
            regimeById,
            evolution,
          );

          return (
            <section
              key={regime.id}
              id={regime.id}
              aria-labelledby={`regime-heading-${regime.id}`}
              className="border-t border-dco-gridline pt-10"
            >
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <div>
                  <p className="dco-kicker">
                    Regime 0{regimeIdx + 1} · {regime.years}
                  </p>
                  <h2
                    id={`regime-heading-${regime.id}`}
                    className="mt-1 font-serif text-[clamp(1.5rem,1.25rem+1vw,2.15rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
                  >
                    {regime.label}
                  </h2>
                </div>
                <span className="dco-mono-stat text-sm text-dco-ink-quiet">
                  {regime.start_year}–{regime.end_year}
                </span>
              </div>

              {/* Regime Key Statistics Hairline Row */}
              <dl className="my-6 grid grid-cols-2 gap-x-6 gap-y-4 border-y border-dco-gridline py-4 sm:grid-cols-4">
                {regime.key_stats.map((stat) => (
                  <div key={stat.label} className="min-w-0">
                    <dt className="text-xs uppercase tracking-[0.08em] text-dco-ink-subtitle">
                      {stat.label}
                    </dt>
                    <dd className="dco-mono-stat mt-1 text-lg font-semibold text-dco-ink-primary sm:text-xl">
                      {formatRegimeStatValue(stat.value, stat.unit)}
                    </dd>
                  </div>
                ))}
              </dl>

              {/* Broadsheet 60ch Reading Column + Roland Allen Marginalia Rail */}
              <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,60ch)_minmax(0,1fr)]">
                <div className="space-y-6">
                  <div className="dco-prose space-y-4">
                    <p>{regime.editorial_thesis}</p>
                    {regimeStudies.length > 0 ? (
                      <p>
                        {gloss.synthesisLead}{" "}
                        {regimeStudies.map((study, idx) => {
                          const citeNum =
                            citationNumberBySlug.get(study.slug) ?? idx + 1;
                          const isLast = idx === regimeStudies.length - 1;
                          const isSecondLast =
                            idx === regimeStudies.length - 2;
                          return (
                            <Fragment key={study.slug}>
                              <span>
                                {study.authors_short} ({study.year})
                              </span>
                              <sup>
                                <Link
                                  href={`/studies/${study.slug}`}
                                  aria-label={`Citation ${citeNum}: ${study.authors_short} (${study.year}), ${study.title}`}
                                  className="dco-mono-stat ml-0.5 text-xs font-medium text-dco-sage-ink underline underline-offset-2 transition-colors hover:text-dco-ink-primary focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                                >
                                  [{citeNum}]
                                </Link>
                              </sup>
                              {isLast
                                ? "."
                                : isSecondLast
                                  ? ", and "
                                  : ", "}
                            </Fragment>
                          );
                        })}
                      </p>
                    ) : null}
                  </div>

                  {/* Regime Cited Dossiers Footnotes */}
                  {regimeStudies.length > 0 ? (
                    <div className="border-t border-dco-gridline pt-4">
                      <p className="dco-kicker mb-2 text-[0.75rem]">
                        Cited canonical study dossiers
                      </p>
                      <ol className="space-y-2.5 text-sm text-dco-ink-quiet sm:space-y-1.5">
                        {regimeStudies.map((study, idx) => {
                          const citeNum =
                            citationNumberBySlug.get(study.slug) ?? idx + 1;
                          return (
                            <li
                              key={study.slug}
                              className="flex items-baseline gap-2.5"
                            >
                              <span className="dco-mono-stat shrink-0 text-xs font-medium text-dco-sage-ink">
                                [{citeNum}]
                              </span>
                              <span className="min-w-0">
                                <Link
                                  href={`/studies/${study.slug}`}
                                  className="text-dco-ink-primary underline decoration-dco-gridline underline-offset-4 transition-colors hover:text-dco-sage-ink hover:decoration-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                                >
                                  {study.authors_short} ({study.year}), “
                                  {study.title}”
                                </Link>{" "}
                                <span className="dco-mono-stat text-xs text-dco-ink-subtitle">
                                  (Canon #{formatInteger(study.rank)})
                                </span>
                              </span>
                            </li>
                          );
                        })}
                      </ol>
                    </div>
                  ) : null}
                </div>

                {/* Right Marginalia & Featured Live Replications Rail */}
                <aside className="space-y-6 border-t border-dco-gridline pt-5 lg:border-t-0 lg:border-l lg:pl-6 lg:pt-0">
                  <div>
                    <p className="dco-kicker text-[0.75rem]">
                      {gloss.marginaliaHeading}
                    </p>
                    <p className="dco-marginalia mt-2">{marginaliaNote}</p>
                  </div>

                  {regimeReplications.length > 0 ? (
                    <div className="border-t border-dco-gridline pt-4">
                      <p className="dco-kicker mb-2.5 text-[0.75rem]">
                        Featured live replications from this era
                      </p>
                      <ul className="divide-y divide-dco-gridline">
                        {regimeReplications.map((rep) => (
                          <li key={rep.slug} className="py-2.5 first:pt-0">
                            <Link
                              href={`/replications/${rep.slug}`}
                              className="group block min-h-[44px] py-1 space-y-1 focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="dco-mono-stat text-xs text-dco-ink-quiet">
                                  {rep.id} · {rep.paper_authors} (
                                  {rep.paper_year})
                                </span>
                                {renderVerdictBadge(rep.verdict, "sm")}
                              </div>
                              <p className="text-sm font-medium text-dco-ink-primary underline decoration-dco-gridline underline-offset-4 transition-colors group-hover:text-dco-sage-ink group-hover:decoration-dco-sage-ink">
                                {rep.headline_takeaway}
                              </p>
                            </Link>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                </aside>
              </div>
            </section>
          );
        })}
      </div>

      {/* All 3 Locked-Scale 2×3 Small Multiples Grids (18 Panels Total) */}
      <section
        id="small-multiples"
        aria-labelledby="small-multiples-heading"
        className="space-y-10 border-t border-dco-gridline pt-10"
      >
        <div>
          <p className="dco-kicker">
            Constant-scale small multiples ·{" "}
            {formatInteger(evolution.small_multiples.length)} grids ·{" "}
            {formatInteger(totalSmallMultiplePanels)} panels
          </p>
          <h2
            id="small-multiples-heading"
            className="mt-1 font-serif text-[clamp(1.5rem,1.25rem+1vw,2.15rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
          >
            Eighteen macro series on locked vertical scales
          </h2>
          <p className="dco-subtitle mt-2 max-w-3xl">
            Every two-by-three grid enforces one shared vertical scale across
            all six panels (1950–2026) with dotted regime lines at 1984, 2008,
            and 2020 so magnitudes compare honestly across series.
          </p>
        </div>

        <div className="space-y-10">
          {evolution.small_multiples.map((group, idx) => {
            const adapted = evolutionGroupToSmallMultiplesProps(group);
            return (
              <div key={group.id} className="space-y-3">
                <DcoSmallMultiples
                  {...adapted}
                  columns={3}
                  regimeYears={[1984, 2008, 2020]}
                  kicker={`Locked-scale grid ${idx + 1} of ${evolution.small_multiples.length} · Shared scale ${formatNumber(group.shared_domain[0], { decimals: 0 })} to ${formatRegimeStatValue(formatNumber(group.shared_domain[1], { decimals: 0 }), group.y_unit)}`}
                  provenance={`Data: FRED, World Bank, IMF, BIS, OWID, Ken French, Shiller and JST Macrohistory (1950–2026), compiled ${generatedIso}.`}
                  headingAs="h3"
                  seed={41 + idx * 17}
                />

                {/* Accessible clickable 2×3 index strip linking all 6 panels to /replications/[slug] */}
                <ul
                  aria-label={`Inspect linked replications for ${group.title}`}
                  className="grid grid-cols-1 gap-x-6 gap-y-2 border-b border-dco-gridline pb-5 sm:grid-cols-2 lg:grid-cols-3"
                >
                  {group.panels.map((panel) => (
                    <li key={panel.linked_replication_slug} className="min-w-0">
                      <Link
                        href={`/replications/${panel.linked_replication_slug}`}
                        className="group flex min-h-[44px] lg:min-h-[34px] items-center justify-between gap-2 text-sm text-dco-ink-primary transition-colors hover:text-dco-sage-ink focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-dco-sage-ink focus-visible:outline-offset-2"
                      >
                        <span className="truncate font-medium underline decoration-dco-gridline underline-offset-4 group-hover:decoration-dco-sage-ink">
                          {panel.label} →
                        </span>
                        {renderVerdictBadge(panel.verdict, "sm")}
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      </section>

      {/* 9-Theme Verdict Scorecard (Stacked Bar + Exact 5-Verdict Ledger) */}
      <section
        id="theme-scorecard"
        aria-labelledby="theme-scorecard-heading"
        className="space-y-8 border-t border-dco-gridline pt-10"
      >
        <div>
          <p className="dco-kicker">Nine-theme empirical scorecard</p>
          <h2
            id="theme-scorecard-heading"
            className="mt-1 font-serif text-[clamp(1.5rem,1.25rem+1vw,2.15rem)] font-semibold leading-[1.15] tracking-[-0.02em] text-dco-ink-primary"
          >
            Labour findings endure whilst monetary relationships shift
          </h2>
        </div>

        <DcoBarChart
          variant="stacked_bar"
          stackOrientation="horizontal"
          stackMode="value"
          stackedData={stackedThemeData}
          kicker="Replication outcome composition"
          headline="Durability varies sharply across nine economic themes"
          subtitle={`Counts across ${formatInteger(scorecardTotals.total)} flagship replications grouped by locked verdict tone: Confirmed (sage), Evolved / Partial / Data revised (peach), and Refuted / Reversed (rose); exact five-verdict counts follow below`}
          provenance={`Data: DCo Economic Canon ${formatInteger(scorecardTotals.total)}-study live replication suite, compiled ${generatedIso}.`}
          srTable={scorecardSrTable}
          headingAs="h3"
        />

        <DcoEditorialTable
          rows={scorecardRows}
          columns={scorecardColumns}
          rowKey="theme"
          highlightRowKey="All nine macroeconomic themes"
          highlightTone="sage"
          virtualizeRows={false}
          kicker="Exact five-verdict theme breakdown"
          headline="Complete verdict tally by macroeconomic domain"
          subtitle="Unaggregated counts preserving Data Revised / Method Contested (REP-19 under Fiscal Policy & Sovereign Debt) separately from Regime Shifted / Evolved"
          provenance={`Data: DCo Economic Canon ${formatInteger(scorecardTotals.total)}-study live replication suite, compiled ${generatedIso}.`}
          headingAs="h3"
          ariaTitle="Complete verdict tally by macroeconomic domain"
        />

        <div className="flex flex-wrap items-center gap-4 pt-2">
          <Link href="/replications" className="dco-btn-primary">
            Explore all {formatInteger(scorecardTotals.total)} replications
          </Link>
          <Link href="/methodology#downloads" className="dco-btn-secondary">
            Inspect rubric &amp; download raw data
          </Link>
        </div>
      </section>
    </article>
  );
}
