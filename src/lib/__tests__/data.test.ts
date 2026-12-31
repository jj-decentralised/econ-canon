// @vitest-environment node
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  getAuditSummary,
  getDownloadManifest,
  getEvolutionData,
  getGeneratedManifest,
  getReplicationBySlug,
  getReplicationsIndex,
  getStudiesBySlugs,
  getStudiesIndex,
  getStudyBySlug,
  getSummary,
  isValidReplicationSlug,
  isValidShardId,
  isValidStudySlug,
} from "../data";
import {
  buildStudySearchIndex,
  filterAndSortStudies,
  searchQuickJump,
} from "../search";
import type {
  AuditSummaryData,
  DownloadManifest,
  EvolutionData,
  GeneratedManifest,
  ReplicationDetail,
  ReplicationSummary,
  StudyDossier,
  StudyIndexItem,
  SummaryData,
} from "../types";

function makeStudyIndexItem(
  overrides: Partial<StudyIndexItem> & {
    rank: number;
    shard: number;
    slug: string;
  },
): StudyIndexItem {
  return {
    doi: `10.1257/aer.${overrides.rank}`,
    title: `Study ${overrides.rank}`,
    authors_short: "Author et al.",
    year: 2010,
    decade: "2010s",
    journal: "American Economic Review",
    field: "Macroeconomics",
    citations_openalex: 5000 - overrides.rank,
    citation_velocity: 300,
    study_type: "Empirical",
    core_claim_short: "Core empirical finding summary.",
    audit_status: "Verified / Low Risk",
    flag_count: 0,
    highest_severity: null,
    flag_codes: [],
    has_retraction: false,
    cites_retracted_count: 0,
    critique_count: 0,
    replication_slug: null,
    replication_verdict: null,
    ...overrides,
  };
}

function makeStudyDossier(item: StudyIndexItem): StudyDossier {
  return {
    ...item,
    paper_id: `W${1000000 + item.rank}`,
    nber_wp_id: null,
    repec_handle: null,
    issn: "0002-8282",
    repec_journal_if: 8.5,
    primary_topic: "Macroeconomic Policy",
    authors: [{ name: "Test Author", orcid: null, institution: "LSE" }],
    citations: {
      openalex: item.citations_openalex,
      crossref: item.citations_openalex - 100,
      repec: null,
      fwci: 12.4,
      percentile: 0.99,
      counts_by_year: [{ year: 2025, count: 250 }],
    },
    open_access: { is_oa: true, status: "green", url: "https://example.org" },
    abstract: "Abstract text.",
    breakdown: {
      study_type: item.study_type,
      identification_strategy: "Panel OLS",
      data_era: "1946–2009",
      core_claim: item.core_claim_short,
      key_variables: ["GDP growth", "Public debt"],
    },
    reference_audit: {
      crossref_reference_count: 42,
      openalex_reference_count: 40,
      refs_with_doi: 38,
      resolved_ratio: 0.95,
      malformed_dois: [],
      retracted_references: [],
      age_adjusted_exempt: false,
    },
    published_critiques: [],
    flags: [],
    bibtex: `@article{${item.slug}}`,
    audited_at: "2026-12-30T18:00:00Z",
  };
}

function makeReplicationSummary(
  overrides: Partial<ReplicationSummary> = {},
): ReplicationSummary {
  return {
    id: "REP-19",
    slug: "rep-19-reinhart-rogoff",
    title: "Public debt thresholds and real GDP growth",
    paper_title: "Growth in a Time of Debt",
    paper_authors: "Reinhart & Rogoff",
    paper_year: 2010,
    paper_doi: "10.1257/aer.100.2.573",
    paper_slug: "reinhart-2010-growth-debt",
    theme: "Fiscal & Sovereign Debt",
    replication_scope: "Direct Macro/Financial Replication",
    providers: ["IMF", "FRED"],
    series_ids: ["IMF:GGXWDG_NGDP", "FRED:GDPC1"],
    original_window: "1946–2009",
    modern_window: "2010–2026",
    metric_name: "Mean real GDP growth (>90% debt/GDP)",
    metric_unit: "%",
    original_estimate: -0.1,
    modern_estimate: 2.1,
    delta_abs: 2.2,
    delta_pct: null,
    p_value_modern: 0.004,
    verdict: "Data Revised / Method Contested",
    verdict_rationale:
      "Published coding correction and post-2010 public series reverse the negative growth cliff.",
    headline_takeaway: "High debt shows slower growth without a cliff",
    sparkline: [
      { x: "2010", y: 2.5 },
      { x: "2025", y: 1.9 },
    ],
    data_as_of: "2026-12-30",
    ...overrides,
  };
}

function makeReplicationDetail(summary: ReplicationSummary): ReplicationDetail {
  return {
    ...summary,
    original_claim: "Debt above 90% of GDP coincides with negative mean growth.",
    methodology_summary: "Cross-country panel grouping by public debt/GDP buckets.",
    scope_caveat: null,
    statistics: {
      original: {
        window: "1946–2009",
        n_obs: 370,
        estimate: -0.1,
        std_error: 0.4,
        p_value: 0.8,
        r_squared: null,
      },
      modern: {
        window: "2010–2026",
        n_obs: 290,
        estimate: 2.1,
        std_error: 0.3,
        p_value: 0.004,
        r_squared: null,
      },
      structural_break_test: {
        test_name: "Split-Sample Welch Test",
        statistic: 4.4,
        p_value: 0.0001,
        break_year: 2010,
      },
    },
    chart_spec: {
      archetype: "line",
      x_label: "Year",
      y_label: "Real GDP growth",
      y_unit: "%",
      zero_baseline: true,
      original_window_band: ["1946", "2009"],
      regime_markers: [{ x: "2008", label: "GFC" }],
      callouts: [],
      series: [
        {
          id: "focal",
          label: "Modern IMF panel",
          role: "focal",
          points: [
            { x: "2010", y: 2.5 },
            { x: "2020", y: null },
            { x: "2025", y: 1.9 },
          ],
        },
      ],
    },
    evolution_narrative: "Two concise paragraphs of British English commentary.",
    data_sources: [
      {
        provider: "IMF",
        series_id: "IMF:GGXWDG_NGDP",
        label: "General government gross debt (% of GDP)",
        url: "https://www.imf.org/external/datamapper/api/v1/GGXWDG_NGDP",
        fetched_at: "2026-12-30T18:00:00Z",
        start_date: "1980",
        end_date: "2026",
        observation_count: 47,
        transformation: "Annual panel average",
      },
    ],
  };
}

describe("slug and shard validators", () => {
  it("validates study slugs strictly", () => {
    expect(isValidStudySlug("reinhart-2010-growth-debt")).toBe(true);
    expect(isValidStudySlug("a")).toBe(true);
    expect(isValidStudySlug("")).toBe(false);
    expect(isValidStudySlug("../summary")).toBe(false);
    expect(isValidStudySlug("a/b")).toBe(false);
    expect(isValidStudySlug("UPPER")).toBe(false);
    expect(isValidStudySlug("double--hyphen")).toBe(false);
    expect(isValidStudySlug("-leading")).toBe(false);
    expect(isValidStudySlug("trailing-")).toBe(false);
    expect(isValidStudySlug("a".repeat(73))).toBe(false);
    expect(isValidStudySlug("slug\x00null")).toBe(false);
  });

  it("validates replication slugs strictly including double/trailing hyphen rejection", () => {
    expect(isValidReplicationSlug("rep-01-solow-tfp-growth")).toBe(true);
    expect(isValidReplicationSlug("rep-70-carbon-pricing")).toBe(true);
    expect(isValidReplicationSlug("rep-1-short")).toBe(false);
    expect(isValidReplicationSlug("rep-01-double--hyphen")).toBe(false);
    expect(isValidReplicationSlug("rep-01-trailing-")).toBe(false);
    expect(isValidReplicationSlug("../etc/passwd")).toBe(false);
    expect(isValidReplicationSlug("rep-01-" + "a".repeat(95))).toBe(false);
  });

  it("validates shard IDs strictly to integers 0..9", () => {
    expect(isValidShardId(0)).toBe(true);
    expect(isValidShardId(9)).toBe(true);
    expect(isValidShardId(-1)).toBe(false);
    expect(isValidShardId(10)).toBe(false);
    expect(isValidShardId(1.5)).toBe(false);
    expect(isValidShardId(Number.NaN)).toBe(false);
  });
});

describe("data loaders with isolated temp fixtures", () => {
  let tmpDataDir: string;
  let tmpPublicDir: string;

  const s0a = makeStudyIndexItem({
    rank: 1,
    shard: 0,
    slug: "reinhart-2010-growth-debt",
  });
  const s0b = makeStudyIndexItem({
    rank: 2,
    shard: 0,
    slug: "solow-1956-growth-theory",
  });
  const s9a = makeStudyIndexItem({
    rank: 901,
    shard: 9,
    slug: "fama-1993-common-risk",
  });
  const s9b = makeStudyIndexItem({
    rank: 902,
    shard: 9,
    slug: "taylor-1993-policy-rules",
  });
  const orphanStudy = makeStudyIndexItem({
    rank: 50,
    shard: 0,
    slug: "orphan-2020-unlisted",
  });

  beforeEach(async () => {
    tmpDataDir = await fs.mkdtemp(path.join(os.tmpdir(), "econ-canon-data-"));
    tmpPublicDir = await fs.mkdtemp(
      path.join(os.tmpdir(), "econ-canon-public-"),
    );

    await fs.mkdir(path.join(tmpDataDir, "studies-shards"), { recursive: true });
    await fs.mkdir(path.join(tmpDataDir, "replications"), { recursive: true });
    await fs.mkdir(path.join(tmpPublicDir, "data", "downloads"), {
      recursive: true,
    });

    const summary: SummaryData = {
      generated_at: "2026-12-30T18:00:00Z",
      corpus_count: 1000,
      flagged_changes_needed_count: 120,
      critical_count: 8,
      replications_count: 70,
      verdict_counts: {
        Confirmed: 20,
        "Partially Confirmed / Attenuated": 15,
        "Regime Shifted / Evolved": 18,
        "Refuted / Reversed": 10,
        "Data Revised / Method Contested": 7,
      },
      audit_status_counts: {
        "Retracted / Major Data Error": 8,
        "Changes Needed / Contested": 112,
        "Regime Shifted / Method Flags": 210,
        "Verified / Low Risk": 670,
      },
      decade_counts: { "2010s": 250 },
      field_counts: { Macroeconomics: 200 },
      provider_counts: {
        FRED: 35,
        "World Bank": 20,
        IMF: 18,
        BIS: 12,
        OWID: 15,
        "Ken French": 6,
        Shiller: 4,
        "JST Macrohistory": 5,
      },
      spotlight_audit_slugs: [s0a.slug],
      spotlight_replication_slugs: ["rep-19-reinhart-rogoff"],
      data_freshness: {
        corpus_as_of: "2026-12-30",
        audit_as_of: "2026-12-30",
        replications_as_of: "2026-12-30",
      },
    };

    const auditSummary: AuditSummaryData = {
      generated_at: "2026-12-30T18:00:00Z",
      flag_code_counts: { DATA_CODING_ERROR: 5 },
      pillar_counts: {
        "Retraction & Correction": 8,
        "Reference Integrity": 40,
        "Published Critiques & Replications": 55,
        "Statistical & Econometric Risk": 80,
        "Causal Inference & Logical Fallacy Risk": 45,
        "Live Replication Outcome": 30,
      },
      severity_counts: {
        CRITICAL: 8,
        HIGH: 50,
        MEDIUM: 120,
        LOW: 60,
        INFO: 20,
      },
      field_flag_rates: [],
      decade_flag_rates: [],
      blast_radius_flows: [],
      top_flagged_slugs: [s0a.slug],
    };

    const evolution: EvolutionData = {
      generated_at: "2026-12-30T18:00:00Z",
      regimes: [
        {
          id: "great-moderation",
          label: "Great Moderation",
          years: "1984–2007",
          start_year: 1984,
          end_year: 2007,
          editorial_thesis: "Volatility fell while financial leverage rose.",
          key_stats: [{ label: "US CPI", value: "2.9", unit: "%" }],
          featured_replication_slugs: ["rep-19-reinhart-rogoff"],
          featured_paper_slugs: [s0a.slug],
        },
      ],
      parallel_bands: [],
      small_multiples: [],
      theme_scorecard: [],
    };

    const downloadManifest: DownloadManifest = {
      generated_at: "2026-12-30T18:00:00Z",
      version: "1.0.0",
      files: [
        {
          filename: "corpus-1000.csv",
          path: "/data/downloads/corpus-1000.csv",
          label: "Top 1,000 Corpus (CSV)",
          description: "Complete 1,000-study ledger",
          format: "csv",
          size_bytes: 512000,
          record_count: 1000,
          sha256: "abc123",
          generated_at: "2026-12-30T18:00:00Z",
        },
      ],
    };

    const generatedManifest: GeneratedManifest = {
      generated_at: "2026-12-30T18:00:00Z",
      pipeline_version: "1.0.0",
      counts: {
        corpus_papers: 1000,
        study_shards: 10,
        flagged_papers: 330,
        audit_flags_total: 420,
        replications: 70,
        evolution_regimes: 4,
      },
      source_urls: { fred: "https://fred.stlouisfed.org" },
      artifacts: [],
    };

    const rep19 = makeReplicationSummary();
    const orphanRep = makeReplicationSummary({
      id: "REP-99",
      slug: "rep-99-unlisted",
    });

    await Promise.all([
      fs.writeFile(
        path.join(tmpDataDir, "summary.json"),
        JSON.stringify(summary),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "studies-index.json"),
        JSON.stringify([s0a, s0b, s9a, s9b]),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "studies-shards", "shard-0.json"),
        JSON.stringify({
          [s0a.slug]: makeStudyDossier(s0a),
          [s0b.slug]: makeStudyDossier(s0b),
          [orphanStudy.slug]: makeStudyDossier(orphanStudy),
        }),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "studies-shards", "shard-9.json"),
        JSON.stringify({
          [s9a.slug]: makeStudyDossier(s9a),
          [s9b.slug]: makeStudyDossier(s9b),
        }),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "audit-summary.json"),
        JSON.stringify(auditSummary),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "replications-index.json"),
        JSON.stringify([rep19]),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "replications", `${rep19.slug}.json`),
        JSON.stringify(makeReplicationDetail(rep19)),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "replications", `${orphanRep.slug}.json`),
        JSON.stringify(makeReplicationDetail(orphanRep)),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "evolution.json"),
        JSON.stringify(evolution),
      ),
      fs.writeFile(
        path.join(tmpDataDir, "manifest.json"),
        JSON.stringify(generatedManifest),
      ),
      fs.writeFile(
        path.join(tmpPublicDir, "data", "downloads", "manifest.json"),
        JSON.stringify(downloadManifest),
      ),
    ]);
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    await fs.rm(tmpDataDir, { recursive: true, force: true });
    await fs.rm(tmpPublicDir, { recursive: true, force: true });
  });

  it("loads all 10 data surfaces cleanly from isolated temp fixtures", async () => {
    const [
      summary,
      studiesIndex,
      study0,
      study9,
      auditSummary,
      repsIndex,
      repDetail,
      evolution,
      dlManifest,
      genManifest,
    ] = await Promise.all([
      getSummary(tmpDataDir),
      getStudiesIndex(tmpDataDir),
      getStudyBySlug(s0a.slug, tmpDataDir),
      getStudyBySlug(s9a.slug, tmpDataDir),
      getAuditSummary(tmpDataDir),
      getReplicationsIndex(tmpDataDir),
      getReplicationBySlug("rep-19-reinhart-rogoff", tmpDataDir),
      getEvolutionData(tmpDataDir),
      getDownloadManifest(tmpPublicDir),
      getGeneratedManifest(tmpDataDir),
    ]);

    expect(summary?.corpus_count).toBe(1000);
    expect(studiesIndex).toHaveLength(4);
    expect(study0?.slug).toBe(s0a.slug);
    expect(study9?.slug).toBe(s9a.slug);
    expect(auditSummary?.severity_counts.CRITICAL).toBe(8);
    expect(repsIndex).toHaveLength(1);
    expect(repDetail?.id).toBe("REP-19");
    expect(evolution?.regimes[0]?.id).toBe("great-moderation");
    expect(dlManifest?.files[0]?.filename).toBe("corpus-1000.csv");
    expect(genManifest?.counts.replications).toBe(70);
  });

  it("enforces strict slug validation and index allowlists", async () => {
    const badStudySlugs = [
      "../summary",
      "../../etc/passwd",
      "a/b",
      "UPPER",
      "",
      "a".repeat(100),
      "slug\x00",
      orphanStudy.slug, // exists in shard-0.json but NOT allowlisted in studies-index.json
    ];
    for (const bad of badStudySlugs) {
      await expect(getStudyBySlug(bad, tmpDataDir)).resolves.toBeNull();
    }

    const badRepSlugs = [
      "../summary",
      "rep-1-short",
      "rep-01-bad--slug",
      "rep-01-trailing-",
      "rep-99-unlisted", // exists on disk but NOT allowlisted in replications-index.json
    ];
    for (const bad of badRepSlugs) {
      await expect(getReplicationBySlug(bad, tmpDataDir)).resolves.toBeNull();
    }
  });

  it("deduplicates shard reads and preserves caller order in getStudiesBySlugs", async () => {
    const readSpy = vi.spyOn(fs, "readFile");

    const results = await getStudiesBySlugs(
      [
        s9a.slug,
        s0a.slug,
        s9b.slug,
        s9a.slug, // duplicate
        "../bad/slug", // invalid
        "missing-2026-paper", // unlisted
        s0b.slug,
      ],
      tmpDataDir,
    );

    expect(results.map((r) => r.slug)).toEqual([
      s9a.slug,
      s0a.slug,
      s9b.slug,
      s0b.slug,
    ]);

    const readPaths = readSpy.mock.calls.map((call) => String(call[0]));
    const shard9Reads = readPaths.filter((p) => p.endsWith("shard-9.json"));
    const shard0Reads = readPaths.filter((p) => p.endsWith("shard-0.json"));
    expect(shard9Reads).toHaveLength(1);
    expect(shard0Reads).toHaveLength(1);
  });

  it("returns null or [] cleanly on missing files, malformed JSON, and non-object JSON payloads", async () => {
    const emptyDir = await fs.mkdtemp(
      path.join(os.tmpdir(), "econ-canon-empty-"),
    );
    try {
      const [
        missingSummary,
        missingStudies,
        missingStudy,
        missingStudyBatch,
        missingAudit,
        missingReps,
        missingRep,
        missingEvolution,
        missingDlManifest,
        missingGenManifest,
      ] = await Promise.all([
        getSummary(emptyDir),
        getStudiesIndex(emptyDir),
        getStudyBySlug(s0a.slug, emptyDir),
        getStudiesBySlugs([s0a.slug], emptyDir),
        getAuditSummary(emptyDir),
        getReplicationsIndex(emptyDir),
        getReplicationBySlug("rep-19-reinhart-rogoff", emptyDir),
        getEvolutionData(emptyDir),
        getDownloadManifest(emptyDir),
        getGeneratedManifest(emptyDir),
      ]);

      expect(missingSummary).toBeNull();
      expect(missingStudies).toEqual([]);
      expect(missingStudy).toBeNull();
      expect(missingStudyBatch).toEqual([]);
      expect(missingAudit).toBeNull();
      expect(missingReps).toEqual([]);
      expect(missingRep).toBeNull();
      expect(missingEvolution).toBeNull();
      expect(missingDlManifest).toBeNull();
      expect(missingGenManifest).toBeNull();

      // Write non-object JSON payloads (array, primitive, null) and corrupt JSON
      await fs.mkdir(path.join(emptyDir, "data", "downloads"), {
        recursive: true,
      });
      await Promise.all([
        fs.writeFile(path.join(emptyDir, "summary.json"), "[1, 2, 3]"),
        fs.writeFile(path.join(emptyDir, "audit-summary.json"), '"string"'),
        fs.writeFile(path.join(emptyDir, "evolution.json"), "42"),
        fs.writeFile(path.join(emptyDir, "manifest.json"), "{corrupt"),
        fs.writeFile(
          path.join(emptyDir, "data", "downloads", "manifest.json"),
          "null",
        ),
        fs.writeFile(
          path.join(emptyDir, "studies-index.json"),
          JSON.stringify([null, 123, { noSlug: true }, s0a]),
        ),
        fs.writeFile(
          path.join(emptyDir, "replications-index.json"),
          JSON.stringify([null, "bad", { slug: "rep-19-reinhart-rogoff" }]),
        ),
      ]);

      const [
        badSummary,
        badAudit,
        badEvolution,
        badGenManifest,
        badDlManifest,
        filteredStudies,
        filteredReps,
      ] = await Promise.all([
        getSummary(emptyDir),
        getAuditSummary(emptyDir),
        getEvolutionData(emptyDir),
        getGeneratedManifest(emptyDir),
        getDownloadManifest(emptyDir),
        getStudiesIndex(emptyDir),
        getReplicationsIndex(emptyDir),
      ]);

      expect(badSummary).toBeNull();
      expect(badAudit).toBeNull();
      expect(badEvolution).toBeNull();
      expect(badGenManifest).toBeNull();
      expect(badDlManifest).toBeNull();
      // Malformed entries in index arrays must be filtered out and never crash downstream consumers
      expect(filteredStudies).toEqual([s0a]);
      expect(buildStudySearchIndex(filteredStudies).entries).toHaveLength(1);
      expect(filteredReps).toEqual([]);
      expect(
        searchQuickJump("reinhart", { replications: filteredReps }),
      ).toBeInstanceOf(Array);

      // Purely corrupt arrays return [] cleanly
      await Promise.all([
        fs.writeFile(
          path.join(emptyDir, "studies-index.json"),
          JSON.stringify([
            null,
            123,
            { no_slug: true },
            { ...s0a, rank: "not-a-number" },
            { ...s0a, shard: 99 },
            { ...s0a, flag_codes: [null] },
          ]),
        ),
        fs.writeFile(
          path.join(emptyDir, "replications-index.json"),
          JSON.stringify([
            null,
            123,
            { no_slug: true },
            { ...makeReplicationSummary(), providers: [123] },
            { ...makeReplicationSummary(), series_ids: [null] },
          ]),
        ),
      ]);
      const [corruptStudies, corruptReps, corruptStudyBySlug, corruptRepBySlug] =
        await Promise.all([
          getStudiesIndex(emptyDir),
          getReplicationsIndex(emptyDir),
          getStudyBySlug(s0a.slug, emptyDir),
          getReplicationBySlug("rep-19-reinhart-rogoff", emptyDir),
        ]);
      expect(corruptStudies).toEqual([]);
      expect(corruptReps).toEqual([]);
      expect(buildStudySearchIndex(corruptStudies).entries).toEqual([]);
      expect(
        searchQuickJump("test", {
          studies: corruptStudies,
          replications: corruptReps,
        }),
      ).toBeInstanceOf(Array);
      expect(corruptStudyBySlug).toBeNull();
      expect(corruptRepBySlug).toBeNull();
    } finally {
      await fs.rm(emptyDir, { recursive: true, force: true });
    }
  });

  it("blocks allowlisted symlink escapes outside replications/ and studies-shards/", async () => {
    const outsideDir = await fs.mkdtemp(
      path.join(os.tmpdir(), "econ-canon-outside-"),
    );
    try {
      const outsideRepFile = path.join(outsideDir, "secret-rep.json");
      const outsideShardFile = path.join(outsideDir, "secret-shard.json");
      const outsideSummaryFile = path.join(outsideDir, "secret-summary.json");

      const symRep = makeReplicationSummary({
        id: "REP-70",
        slug: "rep-70-sym-escape",
      });
      const symStudy = makeStudyIndexItem({
        rank: 105,
        shard: 1,
        slug: "symlink-2026-escape",
      });

      await Promise.all([
        fs.writeFile(
          outsideRepFile,
          JSON.stringify(makeReplicationDetail(symRep)),
        ),
        fs.writeFile(
          outsideShardFile,
          JSON.stringify({
            [symStudy.slug]: makeStudyDossier(symStudy),
          }),
        ),
        fs.writeFile(
          outsideSummaryFile,
          JSON.stringify({ leaked: true, corpus_count: 9999 }),
        ),
        // Add symlink targets to the index allowlists so only realpath containment stops them
        fs.writeFile(
          path.join(tmpDataDir, "replications-index.json"),
          JSON.stringify([makeReplicationSummary(), symRep]),
        ),
        fs.writeFile(
          path.join(tmpDataDir, "studies-index.json"),
          JSON.stringify([s0a, s0b, s9a, s9b, symStudy]),
        ),
        fs.rm(path.join(tmpDataDir, "summary.json")),
      ]);

      // Create escaping symlinks inside replications/, studies-shards/, and dataDir root
      await Promise.all([
        fs.symlink(
          outsideRepFile,
          path.join(tmpDataDir, "replications", `${symRep.slug}.json`),
        ),
        fs.symlink(
          outsideShardFile,
          path.join(tmpDataDir, "studies-shards", "shard-1.json"),
        ),
        fs.symlink(
          outsideSummaryFile,
          path.join(tmpDataDir, "summary.json"),
        ),
      ]);

      const [
        escapedRep,
        escapedStudy,
        mixedBatch,
        escapedSummary,
        legitRep,
        legitStudy,
      ] = await Promise.all([
        getReplicationBySlug(symRep.slug, tmpDataDir),
        getStudyBySlug(symStudy.slug, tmpDataDir),
        getStudiesBySlugs([symStudy.slug, s0a.slug], tmpDataDir),
        getSummary(tmpDataDir),
        getReplicationBySlug("rep-19-reinhart-rogoff", tmpDataDir),
        getStudyBySlug(s0a.slug, tmpDataDir),
      ]);

      expect(escapedRep).toBeNull();
      expect(escapedStudy).toBeNull();
      expect(mixedBatch).toHaveLength(1);
      expect(escapedSummary).toBeNull();
      // Non-escaping legitimate entries remain unaffected
      expect(legitRep?.id).toBe("REP-19");
      expect(legitStudy?.slug).toBe(s0a.slug);
    } finally {
      await fs.rm(outsideDir, { recursive: true, force: true });
    }
  });

  it("filters partial StudyIndexItem records and object-polluted fields without crashing search consumers", async () => {
    const poisonObj = { toString: 123 };
    const partialStudyMissingFields = {
      slug: "partial-2020-study",
      title: "Partial Study Missing Fields",
      doi: "10.1257/partial",
      authors_short: "Smith",
      journal: "AER",
      field: "Macro",
      decade: "2020s",
      audit_status: "Verified / Low Risk",
      rank: 1,
      shard: 0,
      flag_codes: [],
    };

    const allStudyKeys = Object.keys(s0a) as (keyof StudyIndexItem)[];
    expect(allStudyKeys).toHaveLength(23);

    const perFieldCorruptStudies = allStudyKeys.flatMap((key) => [
      { ...s0a, [key]: poisonObj },
      { ...s0a, [key]: undefined },
    ]);

    const corruptStudyVariants = [
      partialStudyMissingFields,
      ...perFieldCorruptStudies,
      { ...s0a, slug: "bad-2020-retraction-type", has_retraction: "false" },
      {
        ...s0a,
        slug: "bad-2020-cites-retracted",
        cites_retracted_count: null,
      },
      { ...s0a, slug: "bad-2020-critique-count", critique_count: "2" },
      { ...s0a, slug: "bad-2020-citations", citations_openalex: "500" },
      { ...s0a, slug: "bad-2020-velocity", citation_velocity: null },
      { ...s0a, slug: "bad-2020-flag-count", flag_count: "1" },
    ];

    const validStudyWithNullablePopulated = makeStudyIndexItem({
      rank: 3,
      shard: 0,
      slug: "valid-2020-populated",
      highest_severity: "HIGH",
      replication_slug: "rep-19-reinhart-rogoff",
      replication_verdict: "Confirmed",
    });

    const validRep = makeReplicationSummary();
    const validRepWithNulls = makeReplicationSummary({
      id: "REP-20",
      slug: "rep-20-nullable-fields",
      paper_slug: null,
      delta_pct: null,
      p_value_modern: null,
      sparkline: [],
    });

    const allRepKeys = Object.keys(validRep) as (keyof ReplicationSummary)[];
    expect(allRepKeys).toHaveLength(26);

    const perFieldCorruptReps = allRepKeys.flatMap((key) => [
      { ...validRep, [key]: poisonObj },
      { ...validRep, [key]: undefined },
    ]);

    const corruptRepVariants = [
      ...perFieldCorruptReps,
      {
        ...validRep,
        slug: "rep-21-bad-sparkline-null",
        sparkline: [null],
      },
      {
        ...validRep,
        slug: "rep-22-bad-sparkline-x",
        sparkline: [{ x: 2020, y: 1.5 }],
      },
      {
        ...validRep,
        slug: "rep-23-bad-sparkline-y",
        sparkline: [{ x: "2020", y: "1.5" }],
      },
      {
        ...validRep,
        slug: "rep-24-bad-sparkline-y-null",
        sparkline: [{ x: "2020", y: null }],
      },
      {
        ...validRep,
        slug: "rep-25-bad-sparkline-type",
        sparkline: "not-an-array",
      },
      {
        ...validRep,
        slug: "rep-26-bad-delta-pct",
        delta_pct: "50%",
      },
      {
        ...validRep,
        slug: "rep-27-bad-paper-slug",
        paper_slug: 123,
      },
    ];

    const probeDir = await fs.mkdtemp(
      path.join(os.tmpdir(), "econ-canon-shape-"),
    );
    try {
      await Promise.all([
        fs.writeFile(
          path.join(probeDir, "studies-index.json"),
          JSON.stringify([
            ...corruptStudyVariants,
            s0b,
            validStudyWithNullablePopulated,
          ]),
        ),
        fs.writeFile(
          path.join(probeDir, "replications-index.json"),
          JSON.stringify([...corruptRepVariants, validRep, validRepWithNulls]),
        ),
      ]);

      const [studies, reps] = await Promise.all([
        getStudiesIndex(probeDir),
        getReplicationsIndex(probeDir),
      ]);

      expect(studies).toEqual([s0b, validStudyWithNullablePopulated]);
      expect(reps).toEqual([validRep, validRepWithNulls]);

      const idx = buildStudySearchIndex(studies);
      expect(idx.entries).toHaveLength(2);
      expect(idx.replicationVerdicts).toEqual(["Confirmed"]);

      const filtered = filterAndSortStudies(idx, { rep: "replicated" });
      expect(filtered.total).toBe(1);
      expect(filtered.items[0]?.slug).toBe(
        validStudyWithNullablePopulated.slug,
      );
      expect(filtered.facets.has_replication).toEqual({
        replicated: 1,
        unreplicated: 1,
      });
      expect(filtered.facets.replication_verdict).toEqual({ Confirmed: 1 });

      const qj = searchQuickJump("", { studies: idx, replications: reps });
      expect(qj.some((item) => item.id === `study:${s0b.slug}`)).toBe(true);
      expect(qj.some((item) => item.id === `replication:${validRep.slug}`)).toBe(
        true,
      );
    } finally {
      await fs.rm(probeDir, { recursive: true, force: true });
    }
  });

  it("rejects prototype-key slugs cleanly even if a synthetic index allowlists 'constructor' (G-SEC-10)", async () => {
    const protoSlugs = [
      "__proto__",
      "constructor",
      "toString",
      "valueOf",
      "hasOwnProperty",
      "prototype",
    ];
    for (const slug of protoSlugs) {
      await expect(getStudyBySlug(slug, tmpDataDir)).resolves.toBeNull();
      await expect(getReplicationBySlug(slug, tmpDataDir)).resolves.toBeNull();
    }

    const protoDir = await fs.mkdtemp(
      path.join(os.tmpdir(), "econ-canon-proto-"),
    );
    try {
      await fs.mkdir(path.join(protoDir, "studies-shards"), {
        recursive: true,
      });
      await fs.writeFile(
        path.join(protoDir, "studies-index.json"),
        JSON.stringify([{ ...s0a, slug: "constructor", shard: 0 }]),
      );
      await fs.writeFile(
        path.join(protoDir, "studies-shards", "shard-0.json"),
        JSON.stringify({ [s0a.slug]: s0a }),
      );
      await expect(getStudyBySlug("constructor", protoDir)).resolves.toBeNull();
    } finally {
      await fs.rm(protoDir, { recursive: true, force: true });
    }
  });
});
