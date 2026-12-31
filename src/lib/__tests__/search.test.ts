// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  CANONICAL_ROUTES,
  DEFAULT_STUDY_QUERY,
  boundSearchInput,
  buildStudySearchIndex,
  filterAndSortStudies,
  normalizeSearchText,
  parseStudyQueryParams,
  searchQuickJump,
  serializeStudyQueryParams,
} from "../search";
import type { ReplicationSummary, StudyIndexItem } from "../types";

function makeStudy(
  overrides: Partial<StudyIndexItem> & { rank: number; slug: string },
): StudyIndexItem {
  return {
    shard: Math.floor((overrides.rank - 1) / 100),
    doi: `10.1257/test.${overrides.rank}`,
    title: `Study Title ${overrides.rank}`,
    authors_short: "Smith & Jones",
    year: 2005,
    decade: "2000s",
    journal: "American Economic Review",
    field: "Macroeconomics",
    citations_openalex: 10000 - overrides.rank * 10,
    citation_velocity: 200,
    study_type: "Empirical",
    core_claim_short: "Empirical macroeconomic relationship.",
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

function makeReplication(
  overrides: Partial<ReplicationSummary> & { id: string; slug: string },
): ReplicationSummary {
  return {
    title: `Replication ${overrides.id}`,
    paper_title: `Paper ${overrides.id}`,
    paper_authors: "Author et al.",
    paper_year: 1995,
    paper_doi: `10.1257/rep.${overrides.id.toLowerCase()}`,
    paper_slug: "sample-slug",
    theme: "Inflation & Monetary Policy",
    replication_scope: "Direct Macro/Financial Replication",
    providers: ["FRED"],
    series_ids: ["FRED:UNRATE"],
    original_window: "1960–1995",
    modern_window: "1996–2026",
    metric_name: "Slope",
    metric_unit: "pp",
    original_estimate: -0.5,
    modern_estimate: -0.1,
    delta_abs: 0.4,
    delta_pct: -80,
    p_value_modern: 0.04,
    verdict: "Regime Shifted / Evolved",
    verdict_rationale: "Relationship flattened in modern sample.",
    headline_takeaway: "Phillips curve flattened after 1995",
    sparkline: [{ x: "2020", y: -0.1 }],
    data_as_of: "2026-12-30",
    ...overrides,
  };
}

const SAMPLE_STUDIES: readonly StudyIndexItem[] = Object.freeze([
  makeStudy({
    rank: 1,
    slug: "reinhart-2010-growth-debt",
    doi: "10.1257/AER.100.2.573",
    title: "Growth in a Time of Debt",
    authors_short: "Reinhart & Rogoff",
    year: 2010,
    decade: "2010s",
    journal: "American Economic Review",
    field: "Fiscal & Sovereign Debt",
    citations_openalex: 9200,
    citation_velocity: 575,
    audit_status: "Retracted / Major Data Error",
    flag_count: 3,
    highest_severity: "CRITICAL",
    flag_codes: ["DATA_CODING_ERROR", "PUBLISHED_CRITIQUE"],
    critique_count: 2,
    replication_slug: "rep-19-reinhart-rogoff",
    replication_verdict: "Data Revised / Method Contested",
  }),
  makeStudy({
    rank: 2,
    slug: "jorda-2015-leveraged-bubbles",
    doi: "10.1016/j.jmoneco.2015.08.005",
    title: "Leveraged Bubbles and Credit Crises",
    authors_short: "Jordà, Schularick & Taylor",
    year: 2015,
    decade: "2010s",
    journal: "Journal of Monetary Economics",
    field: "Banking & Credit",
    citations_openalex: 4500,
    citation_velocity: 409,
    audit_status: "Verified / Low Risk",
    flag_count: 0,
    highest_severity: null,
    replication_slug: "rep-33-jorda-credit-crises",
    replication_verdict: "Confirmed",
  }),
  makeStudy({
    rank: 3,
    slug: "gali-1999-inflation-dynamics",
    doi: "10.1016/s0304-3932(99)00023-9",
    title: "Inflation Dynamics: A Structural Econometric Analysis",
    authors_short: "Galí & Gertler",
    year: 1999,
    decade: "1990s",
    journal: "Journal of Monetary Economics",
    field: "Inflation & Monetary Policy",
    citations_openalex: 12000,
    citation_velocity: 444,
    audit_status: "Regime Shifted / Method Flags",
    flag_count: 1,
    highest_severity: "MEDIUM",
    flag_codes: ["REGIME_EXTRAPOLATION_FALLACY"],
    replication_slug: "rep-12-gali-nkpc",
    replication_verdict: "Regime Shifted / Evolved",
  }),
  makeStudy({
    rank: 4,
    slug: "gilchrist-2012-credit-spreads",
    doi: "10.1257/aer.102.4.1692",
    title: "Credit Spreads and Business Cycle Fluctuations",
    authors_short: "Gilchrist & Zakrajšek",
    year: 2012,
    decade: "2010s",
    journal: "American Economic Review",
    field: "Banking & Credit",
    citations_openalex: 5100,
    citation_velocity: 364,
    audit_status: "Verified / Low Risk",
  }),
  makeStudy({
    rank: 5,
    slug: "dhaultfoeuille-2020-twfe",
    doi: "10.1257/aer.20181161",
    title: "Two-Way Fixed Effects Estimators with Heterogeneous Treatment Effects",
    authors_short: "de Chaisemartin & D'Haultfœuille",
    year: 2020,
    decade: "2020s",
    journal: "American Economic Review",
    field: "Econometrics",
    citations_openalex: 6100,
    citation_velocity: 1016,
    audit_status: "Changes Needed / Contested",
    flag_count: 2,
    highest_severity: "HIGH",
    flag_codes: ["IDENTIFICATION_SENSITIVITY"],
  }),
  makeStudy({
    rank: 6,
    slug: "solow-1956-growth-model",
    doi: "10.2307/1884513",
    title: "A Contribution to the Theory of Economic Growth",
    authors_short: "Solow",
    year: 1956,
    decade: "1950s",
    journal: "Quarterly Journal of Economics",
    field: "Growth & Productivity",
    citations_openalex: 38000,
    citation_velocity: 542,
    audit_status: "Verified / Low Risk",
    replication_slug: "rep-01-solow-tfp-growth",
    replication_verdict: "Confirmed",
  }),
]);

describe("normalizeSearchText", () => {
  it("folds diacritics, European ligatures, uppercase Eszett, and DCO curly quotes", () => {
    expect(normalizeSearchText("Jordà")).toBe("jorda");
    expect(normalizeSearchText("Galí")).toBe("gali");
    expect(normalizeSearchText("Zakrajšek")).toBe("zakrajsek");
    expect(normalizeSearchText("D'Haultfœuille")).toBe("d'haultfoeuille");
    expect(normalizeSearchText("D\u2019Haultf\u0153uille")).toBe(
      "d'haultfoeuille",
    );
    expect(normalizeSearchText("Okun\u2019s Law")).toBe("okun's law");
    expect(normalizeSearchText("\u201cQuoted\u201d \u2018Text\u2019")).toBe(
      '"quoted" \'text\'',
    );
    expect(normalizeSearchText("Sørensen & Straße")).toBe("sorensen & strasse");
    expect(normalizeSearchText("STRA\u1e9eE")).toBe("strasse");
  });
});

describe("parseStudyQueryParams & serializeStudyQueryParams", () => {
  it("parses URLSearchParams, strings, records, and nullish safely", () => {
    const parsedFromString = parseStudyQueryParams(
      "?q=reinhart&field=Banking+%26+Credit&decade=2010s&audit=changes+needed+%2F+contested&rep=confirmed&flag=data_coding_error&sort=CITATIONS&page=3",
    );
    expect(parsedFromString).toEqual({
      q: "reinhart",
      field: "Banking & Credit",
      decade: "2010s",
      journal: null,
      audit: "Changes Needed / Contested",
      rep: "Confirmed",
      flagCode: "DATA_CODING_ERROR",
      sort: "citations",
      page: 3,
    });

    const parsedFromRecord = parseStudyQueryParams({
      q: ["  solow  ", "ignored"],
      page: "0",
      sort: "invalid_sort",
      audit: "unknown",
      rep: "invalid_rep",
      flag: "bad-flag!",
    });
    expect(parsedFromRecord).toEqual({
      ...DEFAULT_STUDY_QUERY,
      q: "solow",
    });

    expect(parseStudyQueryParams(null)).toEqual(DEFAULT_STUDY_QUERY);
    expect(parseStudyQueryParams(undefined)).toEqual(DEFAULT_STUDY_QUERY);
    expect(parseStudyQueryParams("page=-3&page=1.5")).toEqual(
      DEFAULT_STUDY_QUERY,
    );
    expect(parseStudyQueryParams("page=2abc")).toEqual(DEFAULT_STUDY_QUERY);
  });

  it("omits defaults in deterministic order and satisfies exact round-trip invariant", () => {
    expect(serializeStudyQueryParams(DEFAULT_STUDY_QUERY)).toBe("");

    const serialized = serializeStudyQueryParams({
      page: 2,
      sort: "severity",
      q: "debt",
      field: "Fiscal & Sovereign Debt",
      rep: "replicated",
      flagCode: "data_coding_error",
    });
    expect(serialized).toBe(
      "q=debt&field=Fiscal+%26+Sovereign+Debt&rep=replicated&flag=DATA_CODING_ERROR&sort=severity&page=2",
    );

    expect(parseStudyQueryParams(serialized)).toEqual(
      parseStudyQueryParams({
        page: "2",
        sort: "severity",
        q: "debt",
        field: "Fiscal & Sovereign Debt",
        rep: "replicated",
        flag: "data_coding_error",
      }),
    );
  });

  it("maintains strict URL round-trip idempotence on >200-char q with boundary whitespace", () => {
    const cases = ["word ".repeat(1000), `${"a".repeat(199)}   b`];
    for (const raw of cases) {
      const parsed = parseStudyQueryParams({ q: raw });
      expect(parsed.q.length).toBeLessThanOrEqual(200);
      expect(parsed.q).toBe(parsed.q.trim());
      expect(parsed.q.isWellFormed()).toBe(true);
      const serialized = serializeStudyQueryParams(parsed);
      const reparsed = parseStudyQueryParams(serialized);
      expect(reparsed).toEqual(parsed);
    }
  });

  it("never splits UTF-16 surrogate pairs at index 199-200 and normalizes lone surrogates for exact URL round-trips", () => {
    const astralCases: readonly [string, string][] = [
      [`${"a".repeat(199)}\u{1D6FD}`, "a".repeat(199)], // mathematical italic beta straddling 199-200
      [`${"a".repeat(199)}\u{1F600}`, "a".repeat(199)], // emoji straddling 199-200
      [`${"a".repeat(198)} \u{1D6FD}`, "a".repeat(198)], // space exposed after dropping split surrogate
      [`${"a".repeat(198)}\u{1D6FD}`, `${"a".repeat(198)}\u{1D6FD}`], // fits cleanly inside 200 units
      ["test\uD83D", "test\uFFFD"], // lone high surrogate in JS string
      ["\uDC00lead", "\uFFFDlead"], // lone low surrogate in JS string
      [`${"a".repeat(199)}\uD83D`, `${"a".repeat(199)}\uFFFD`], // lone surrogate at index 199
    ];

    for (const [raw, expected] of astralCases) {
      const parsedFromRecord = parseStudyQueryParams({ q: raw });
      expect(parsedFromRecord.q).toBe(expected);
      expect(parsedFromRecord.q.isWellFormed()).toBe(true);
      expect(parsedFromRecord.q.length).toBeLessThanOrEqual(200);
      expect(
        parseStudyQueryParams(serializeStudyQueryParams(parsedFromRecord)),
      ).toEqual(parsedFromRecord);

      const urlStr = new URLSearchParams({ q: raw }).toString();
      const parsedFromUrl = parseStudyQueryParams(urlStr);
      expect(parsedFromUrl.q.isWellFormed()).toBe(true);
      expect(
        parseStudyQueryParams(serializeStudyQueryParams(parsedFromUrl)),
      ).toEqual(parsedFromUrl);
    }

    const parsedNullableSurrogates = parseStudyQueryParams({
      field: "Macro\uD83D",
      decade: "\uDC002010s",
      journal: "AER \uD835 ",
    });
    expect(parsedNullableSurrogates.field).toBe("Macro\uFFFD");
    expect(parsedNullableSurrogates.decade).toBe("\uFFFD2010s");
    expect(parsedNullableSurrogates.journal).toBe("AER \uFFFD");
    expect(parsedNullableSurrogates.field?.isWellFormed()).toBe(true);
    expect(parsedNullableSurrogates.decade?.isWellFormed()).toBe(true);
    expect(parsedNullableSurrogates.journal?.isWellFormed()).toBe(true);
    expect(
      parseStudyQueryParams(serializeStudyQueryParams(parsedNullableSurrogates)),
    ).toEqual(parsedNullableSurrogates);
  });
});

describe("buildStudySearchIndex", () => {
  it("builds O(1) maps, chronological decades, and canonical status ordering", () => {
    const idx = buildStudySearchIndex(SAMPLE_STUDIES);
    expect(idx.bySlug.get("reinhart-2010-growth-debt")?.rank).toBe(1);
    expect(idx.byDoi.get("10.1257/aer.100.2.573")?.rank).toBe(1);
    expect(idx.decades).toEqual(["1950s", "1990s", "2010s", "2020s"]);
    expect(idx.auditStatuses).toEqual([
      "Retracted / Major Data Error",
      "Changes Needed / Contested",
      "Regime Shifted / Method Flags",
      "Verified / Low Risk",
    ]);
    expect(idx.replicationVerdicts).toEqual([
      "Confirmed",
      "Regime Shifted / Evolved",
      "Data Revised / Method Contested",
    ]);
    expect(idx.flagCodes).toContain("DATA_CODING_ERROR");
  });
});

describe("filterAndSortStudies", () => {
  it("returns identical results for raw arrays and prebuilt indices without mutating frozen inputs", () => {
    const idx = buildStudySearchIndex(SAMPLE_STUDIES);
    const fromRaw = filterAndSortStudies(SAMPLE_STUDIES, {
      sort: "citations",
    });
    const fromIdx = filterAndSortStudies(idx, { sort: "citations" });
    expect(fromRaw).toEqual(fromIdx);
    expect(SAMPLE_STUDIES[0]?.rank).toBe(1);
  });

  it("matches multi-token AND queries with diacritic and ligature folding", () => {
    const idx = buildStudySearchIndex(SAMPLE_STUDIES);
    expect(filterAndSortStudies(idx, { q: "jorda bubbles" }).items).toHaveLength(
      1,
    );
    expect(filterAndSortStudies(idx, { q: "gali inflation" }).items).toHaveLength(
      1,
    );
    expect(filterAndSortStudies(idx, { q: "zakrajsek" }).items).toHaveLength(1);
    expect(
      filterAndSortStudies(idx, { q: "d'haultfoeuille twfe" }).items,
    ).toHaveLength(1);
    expect(filterAndSortStudies(idx, { q: "jorda solow" }).items).toHaveLength(
      0,
    );

    const typographicStudy = makeStudy({
      rank: 10,
      slug: "okun-1962-curly-law",
      title: "Okun\u2019s Law and D\u2019Haultf\u0153uille Estimators",
      authors_short: "STRA\u1e9eE & Okun",
    });
    expect(
      filterAndSortStudies([typographicStudy], { q: "Okun's" }).total,
    ).toBe(1);
    expect(
      filterAndSortStudies([typographicStudy], { q: "D'Haultfoeuille" }).total,
    ).toBe(1);
    expect(
      filterAndSortStudies([typographicStudy], { q: "strasse" }).total,
    ).toBe(1);
  });

  it("handles Object.prototype keys safely when tallying facet counts", () => {
    const protoStudies = [
      makeStudy({
        rank: 1,
        slug: "proto-study-1",
        field: "toString",
        decade: "valueOf",
        journal: "constructor",
      }),
      makeStudy({
        rank: 2,
        slug: "proto-study-2",
        field: "toString",
        decade: "__proto__",
        journal: "hasOwnProperty",
      }),
      makeStudy({
        rank: 3,
        slug: "proto-study-3",
        field: "__proto__",
        decade: "__proto__",
        journal: "constructor",
      }),
    ];

    const res = filterAndSortStudies(protoStudies);
    expect(res.facets.field["toString"]).toBe(2);
    expect(res.facets.field["__proto__"]).toBe(1);
    expect(res.facets.decade["valueOf"]).toBe(1);
    expect(res.facets.decade["__proto__"]).toBe(2);
    expect(res.facets.journal["constructor"]).toBe(2);
    expect(res.facets.journal["hasOwnProperty"]).toBe(1);
    expect(Object.getPrototypeOf(res.facets.field)).toBe(Object.prototype);
    expect(Object.getPrototypeOf(res.facets.decade)).toBe(Object.prototype);
  });

  it("computes single-pass disjunctive facet tallies accurately", () => {
    const idx = buildStudySearchIndex(SAMPLE_STUDIES);
    const res = filterAndSortStudies(idx, { field: "Banking & Credit" });

    expect(res.total).toBe(2);
    // Sibling field counts stay populated for disjunctive switching
    expect(res.facets.field["Banking & Credit"]).toBe(2);
    expect(res.facets.field["Fiscal & Sovereign Debt"]).toBe(1);
    expect(res.facets.field["Growth & Productivity"]).toBe(1);
    // Cross-facets narrow to the active Banking & Credit slice
    expect(res.facets.decade).toEqual({ "2010s": 2 });
    expect(res.facets.has_replication).toEqual({
      replicated: 1,
      unreplicated: 1,
    });
  });

  it("supports all 7 sort keys with deterministic tie-breaking", () => {
    const idx = buildStudySearchIndex(SAMPLE_STUDIES);

    expect(
      filterAndSortStudies(idx, { sort: "rank" }).items.map((s) => s.rank),
    ).toEqual([1, 2, 3, 4, 5, 6]);
    expect(
      filterAndSortStudies(idx, { sort: "citations" }).items[0]?.slug,
    ).toBe("solow-1956-growth-model");
    expect(
      filterAndSortStudies(idx, { sort: "year_desc" }).items[0]?.year,
    ).toBe(2020);
    expect(
      filterAndSortStudies(idx, { sort: "year_asc" }).items[0]?.year,
    ).toBe(1956);
    expect(
      filterAndSortStudies(idx, { sort: "velocity" }).items[0]?.slug,
    ).toBe("dhaultfoeuille-2020-twfe");
    expect(
      filterAndSortStudies(idx, { sort: "severity" }).items
        .slice(0, 3)
        .map((s) => s.highest_severity),
    ).toEqual(["CRITICAL", "HIGH", "MEDIUM"]);
    expect(
      filterAndSortStudies(idx, { sort: "flags" }).items
        .slice(0, 3)
        .map((s) => s.flag_count),
    ).toEqual([3, 2, 1]);
  });

  it("paginates 125 items into 50/50/25 pages, clamps out-of-bounds pages, and handles zero matches", () => {
    const many = Array.from({ length: 125 }, (_, i) =>
      makeStudy({ rank: i + 1, slug: `paper-${i + 1}` }),
    );
    const idx = buildStudySearchIndex(many);

    const p1 = filterAndSortStudies(idx, { page: 1 });
    expect(p1.total).toBe(125);
    expect(p1.totalPages).toBe(3);
    expect(p1.items).toHaveLength(50);

    const p3 = filterAndSortStudies(idx, { page: 99 });
    expect(p3.page).toBe(3);
    expect(p3.appliedQuery.page).toBe(3);
    expect(p3.items).toHaveLength(25);
    expect(p3.items[0]?.rank).toBe(101);

    const empty = filterAndSortStudies(idx, { q: "no-such-match-xyz", page: 4 });
    expect(empty.total).toBe(0);
    expect(empty.totalPages).toBe(1);
    expect(empty.page).toBe(1);
    expect(empty.items).toEqual([]);
  });

  it("treats undefined replication fields safely as unreplicated in direct callers", () => {
    const partial = {
      ...makeStudy({ rank: 1, slug: "direct-partial-2020" }),
      replication_slug: undefined,
      replication_verdict: undefined,
      highest_severity: undefined,
    } as unknown as StudyIndexItem;

    const idx = buildStudySearchIndex([partial]);
    expect(idx.replicationVerdicts).toEqual([]);
    expect(idx.entries[0]?.severityRank).toBe(0);

    const repOnly = filterAndSortStudies(idx, { rep: "replicated" });
    expect(repOnly.total).toBe(0);
    expect(repOnly.facets.has_replication).toEqual({
      replicated: 0,
      unreplicated: 1,
    });
    expect(repOnly.facets.replication_verdict).toEqual({});

    const unrepOnly = filterAndSortStudies(idx, { rep: "unreplicated" });
    expect(unrepOnly.total).toBe(1);
  });
});

describe("searchQuickJump", () => {
  const replications: readonly ReplicationSummary[] = [
    makeReplication({
      id: "REP-12",
      slug: "rep-12-gali-nkpc",
      title: "New Keynesian Phillips curve slope",
      series_ids: ["FRED:UNRATE", "FRED:CPIAUCSL"],
    }),
    makeReplication({
      id: "REP-14",
      slug: "rep-14-okun-law",
      title: "Okun's law unemployment elasticity",
      series_ids: ["fred:unrate", "FRED:GDPC1"],
    }),
    makeReplication({
      id: "REP-19",
      slug: "rep-19-reinhart-rogoff",
      title: "Public debt thresholds and growth",
      providers: ["IMF"],
      series_ids: ["IMF:GGXWDG_NGDP"],
    }),
  ];

  it("returns all 6 canonical routes and spotlights on empty query", () => {
    const items = searchQuickJump("", {
      studies: SAMPLE_STUDIES,
      replications,
    });
    const routeItems = items.filter((i) => i.kind === "route");
    expect(routeItems).toHaveLength(CANONICAL_ROUTES.length);
    expect(items.some((i) => i.kind === "study")).toBe(true);
    expect(items.some((i) => i.kind === "replication")).toBe(true);
  });

  it("deduplicates series case-insensitively and routes single vs multi-replication series", () => {
    const shared = searchQuickJump("UNRATE", { replications });
    const unrateSeries = shared.filter(
      (i) => i.kind === "series" && i.title.toUpperCase() === "FRED:UNRATE",
    );
    expect(unrateSeries).toHaveLength(1);
    expect(unrateSeries[0]?.href).toBe("/replications?q=FRED%3AUNRATE");
    expect(unrateSeries[0]?.subtitle).toContain("Used in 2 replications");

    const single = searchQuickJump("GGXWDG_NGDP", { replications });
    const imfSeries = single.find((i) => i.kind === "series");
    expect(imfSeries?.href).toBe("/replications/rep-19-reinhart-rogoff");
    expect(imfSeries?.subtitle).toContain("REP-19");
  });

  it("enforces perKindLimit fairness and produces unique deterministic IDs", () => {
    const results = searchQuickJump(
      "growth",
      { studies: SAMPLE_STUDIES, replications },
      { perKindLimit: { study: 1, replication: 1, route: 1, series: 1 } },
    );
    const ids = results.map((r) => r.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(results.filter((r) => r.kind === "study").length).toBeLessThanOrEqual(
      1,
    );
    expect(
      results.filter((r) => r.kind === "replication").length,
    ).toBeLessThanOrEqual(1);
  });

  it("deduplicates duplicate inputs on empty queries and before applying perKindLimit", () => {
    const s1 = SAMPLE_STUDIES[0];
    const s2 = SAMPLE_STUDIES[5];
    const r1 = replications[0];
    const r2 = replications[2];

    const empty = searchQuickJump("   ", {
      routes: [CANONICAL_ROUTES[0], CANONICAL_ROUTES[0], CANONICAL_ROUTES[1]],
      studies: [s1, s1, s2],
      replications: [r1, r1, r2],
    });
    const emptyIds = empty.map((item) => item.id);
    expect(new Set(emptyIds).size).toBe(emptyIds.length);
    expect(empty.filter((i) => i.kind === "route")).toHaveLength(2);
    expect(empty.filter((i) => i.kind === "study")).toHaveLength(2);
    expect(empty.filter((i) => i.kind === "replication")).toHaveLength(2);

    const nonEmpty = searchQuickJump(
      "growth",
      {
        studies: [s1, s1, s2],
        replications: [r2, r2],
      },
      { perKindLimit: { study: 2, replication: 2, route: 0, series: 0 } },
    );
    const studyIds = nonEmpty
      .filter((i) => i.kind === "study")
      .map((i) => i.id);
    expect(studyIds).toEqual([`study:${s1.slug}`, `study:${s2.slug}`]);
    expect(nonEmpty.filter((i) => i.kind === "replication")).toHaveLength(1);
  });

  it("bounds raw search input without splitting UTF-16 surrogate pairs or stripping trailing spaces (G-SEC-04)", () => {
    const straddling = `${"a".repeat(199)}\u{1F600}`;
    const bounded = boundSearchInput(straddling);
    expect(bounded).toBe("a".repeat(199));
    expect(bounded.length).toBe(199);
    expect(bounded.isWellFormed()).toBe(true);

    expect(boundSearchInput("debt ")).toBe("debt ");
    expect(boundSearchInput("test\uD83D")).toBe("test\uFFFD");
    expect(boundSearchInput("W".repeat(1000))).toBe("W".repeat(200));
    expect(boundSearchInput(null as unknown as string)).toBe("");
    expect(boundSearchInput("abcdef", 0)).toBe("");
  });

  it("bounds searchQuickJump queries, deduplicates repeated tokens for fast execution, and tolerates nullish runtime inputs (G-SEC-05)", () => {
    const studies = Array.from({ length: 250 }, (_, idx) =>
      makeStudy({
        rank: idx + 1,
        slug: `study-${idx + 1}`,
        title: `Empirical growth study ${idx + 1}`,
      }),
    );
    const replications: ReplicationSummary[] = [
      makeReplication({
        id: "REP-01",
        slug: "rep-01-solow-growth",
        title: "Solow empirical growth",
        series_ids: ["FRED:GDPC1"],
      }),
    ];

    const startedAt = performance.now();
    const results = searchQuickJump("e ".repeat(10_000), {
      studies,
      replications,
    });
    const elapsedMs = performance.now() - startedAt;
    expect(results.length).toBeGreaterThan(0);
    expect(elapsedMs).toBeLessThan(100);

    const undefRes = searchQuickJump(undefined as unknown as string, {
      studies,
      replications,
    });
    const nullRes = searchQuickJump(null as unknown as string, {
      studies,
      replications,
    });
    expect(undefRes.some((item) => item.kind === "route")).toBe(true);
    expect(nullRes.some((item) => item.kind === "route")).toBe(true);

    const surrogateRes = searchQuickJump(`${"a".repeat(199)}\u{1F600}extra`, {
      studies,
      replications,
    });
    expect(Array.isArray(surrogateRes)).toBe(true);
  });
});
