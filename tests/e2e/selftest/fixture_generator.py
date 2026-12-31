"""Deterministic synthetic PROJECT.md-compliant fixture generator strictly inside a temporary directory."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

THEMES: list[tuple[str, int]] = [
    ("Growth, Convergence & Institutions", 9),
    ("Inflation, Phillips Curve & Monetary Policy", 9),
    ("Fiscal Policy & Sovereign Debt", 7),
    ("Inequality, Capital-Labor Share & Wealth", 8),
    ("Banking Crises & Credit Cycles", 8),
    ("Asset Pricing & Market Efficiency", 8),
    ("Labor Markets & Demographics", 8),
    ("Trade, Globalization & Exchange Rates", 7),
    ("Energy, Carbon Intensity & Climate", 6),
]

JOURNALS: list[str] = [
    "American Economic Review",
    "Econometrica",
    "Journal of Political Economy",
    "Quarterly Journal of Economics",
    "Review of Economic Studies",
    "Journal of Finance",
    "Journal of Financial Economics",
    "Review of Financial Studies",
    "Journal of Monetary Economics",
    "Journal of International Economics",
    "Journal of Public Economics",
    "Journal of Labor Economics",
    "Journal of Econometrics",
    "Review of Economics and Statistics",
    "Economic Journal",
    "Journal of Economic Perspectives",
    "Journal of Economic Literature",
    "American Economic Journal: Macroeconomics",
    "American Economic Journal: Applied Economics",
    "Journal of Development Economics",
    "Journal of Urban Economics",
    "Journal of Environmental Economics and Management",
    "European Economic Review",
    "Brookings Papers on Economic Activity",
]

EXTRA_FIELDS: list[str] = [
    "Econometrics",
    "Microeconomic Theory",
    "Development Economics",
]

PROVIDER_URLS: dict[str, tuple[str, str]] = {
    "FRED": ("FRED:UNRATE", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"),
    "World Bank": (
        "WB:NY.GDP.PCAP.KD",
        "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.KD?format=json&per_page=20000&date=1960:2026",
    ),
    "IMF": (
        "IMF:GGXWDG_NGDP",
        "https://www.imf.org/external/datamapper/api/v1/GGXWDG_NGDP",
    ),
    "BIS": (
        "BIS:WS_LONG_CPI",
        "https://data.bis.org/static/bulk/WS_LONG_CPI_csv_col.zip",
    ),
    "OWID": (
        "OWID:co2-per-capita",
        "https://ourworldindata.org/grapher/co2-per-capita.csv?v=1&csvType=full&useColumnShortNames=true",
    ),
    "Ken French": (
        "KF:FF5_FACTORS",
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip",
    ),
    "Shiller": (
        "SHILLER:SP500_CAPE",
        "https://econ.yale.edu/~shiller/data/ie_data.xls",
    ),
    "JST Macrohistory": (
        "JST:R6_MACRO",
        "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx",
    ),
}

VERDICT_CYCLE: list[str] = [
    "Confirmed",
    "Partially Confirmed / Attenuated",
    "Regime Shifted / Evolved",
    "Refuted / Reversed",
    "Data Revised / Method Contested",
]

# Explicit landmark specs for REP-01..REP-70 overrides used by Tier 1–4 tests
LANDMARK_SPECS: dict[int, dict[str, Any]] = {
    1: {
        "slug": "rep-01-solow-tfp-growth",
        "paper_slug": "solow-1956-contribution-theory-economic-growth",
        "paper_doi": "10.2307/1884513",
        "paper_title": "A Contribution to the Theory of Economic Growth",
        "paper_authors": "Solow",
        "paper_year": 1956,
        "journal": "Quarterly Journal of Economics",
        "title": "Solow total factor productivity growth accounting",
        "providers": ["FRED", "World Bank"],
        "verdict": "Confirmed",
        "orig_est": 0.87,
        "mod_est": 0.78,
    },
    2: {
        "slug": "rep-02-mankiw-romer-weil-convergence",
        "paper_slug": "mankiw-1992-contribution-empirics-economic-growth",
        "paper_doi": "10.2307/2118477",
        "paper_title": "A Contribution to the Empirics of Economic Growth",
        "paper_authors": "Mankiw, Romer & Weil",
        "paper_year": 1992,
        "journal": "Quarterly Journal of Economics",
        "title": "Augmented Solow conditional convergence",
        "providers": ["World Bank", "OWID"],
        "verdict": "Partially Confirmed / Attenuated",
        "orig_est": 0.78,
        "mod_est": 0.56,
        "include_null_gap": True,
    },
    4: {
        "slug": "rep-04-zero-baseline-beta-convergence",
        "paper_slug": "barro-1991-economic-growth-cross-section",
        "paper_doi": "10.2307/2937943",
        "paper_title": "Economic Growth in a Cross Section of Countries",
        "paper_authors": "Barro",
        "paper_year": 1991,
        "journal": "Quarterly Journal of Economics",
        "title": "Unconditional global income convergence slope",
        "providers": ["World Bank", "IMF"],
        "verdict": "Regime Shifted / Evolved",
        "orig_est": 0.0,
        "mod_est": 0.42,
    },
    10: {
        "slug": "rep-10-phillips-curve-inflation-unemployment",
        "paper_slug": "phillips-1958-unemployment-money-wages",
        "paper_doi": "10.2307/2550759",
        "paper_title": "The Relation between Unemployment and the Rate of Change of Money Wage Rates",
        "paper_authors": "Phillips",
        "paper_year": 1958,
        "journal": "Economica",
        "title": "Phillips curve inflation-unemployment slope",
        "providers": ["FRED", "BIS"],
        "series_ids": ["FRED:UNRATE", "FRED:CPIAUCSL", "BIS:WS_LONG_CPI"],
        "verdict": "Regime Shifted / Evolved",
        "orig_est": -0.62,
        "mod_est": -0.18,
    },
    12: {
        "slug": "rep-12-taylor-rule-monetary-policy",
        "paper_slug": "taylor-1993-discretion-policy-rules",
        "paper_doi": "10.1016/0167-2231(93)90009-l",
        "paper_title": "Discretion versus Policy Rules in Practice",
        "paper_authors": "Taylor",
        "paper_year": 1993,
        "journal": "Journal of Monetary Economics",
        "title": "Taylor rule inflation response coefficient",
        "providers": ["FRED", "BIS"],
        "series_ids": ["FRED:FEDFUNDS", "FRED:PCEPILFE", "BIS:WS_CBPOL"],
        "verdict": "Regime Shifted / Evolved",
        "orig_est": 1.50,
        "mod_est": 1.12,
    },
    15: {
        "slug": "rep-15-estrella-mishkin-yield-curve",
        "paper_slug": "estrella-1998-predicting-us-recessions",
        "paper_doi": "10.1162/003465398557320",
        "paper_title": "Predicting U.S. Recessions: Financial Variables as Leading Indicators",
        "paper_authors": "Estrella & Mishkin",
        "paper_year": 1998,
        "journal": "Review of Economics and Statistics",
        "title": "Treasury term spread recession predictability",
        "providers": ["FRED"],
        "series_ids": ["FRED:T10Y3M", "FRED:USREC"],
        "verdict": "Partially Confirmed / Attenuated",
        "orig_est": 0.89,
        "mod_est": 0.76,
    },
    19: {
        "slug": "rep-19-reinhart-rogoff-debt-growth",
        "paper_slug": "reinhart-2010-growth-time-debt",
        "paper_doi": "10.1257/aer.100.2.573",
        "paper_title": "Growth in a Time of Debt",
        "paper_authors": "Reinhart & Rogoff",
        "paper_year": 2010,
        "journal": "American Economic Review",
        "title": "Sovereign debt above 90% GDP growth cliff",
        "providers": ["IMF", "JST Macrohistory", "FRED"],
        "series_ids": ["IMF:DEBT1", "IMF:GGXWDG_NGDP", "FRED:GFDEGDQ188S"],
        "verdict": "Data Revised / Method Contested",
        "orig_est": -0.10,
        "mod_est": 2.24,
    },
    26: {
        "slug": "rep-26-kuznets-curve-inequality",
        "paper_slug": "kuznets-1955-economic-growth-income-inequality",
        "paper_doi": "10.2307/1811581",
        "paper_title": "Economic Growth and Income Inequality",
        "paper_authors": "Kuznets",
        "paper_year": 1955,
        "journal": "American Economic Review",
        "title": "Kuznets inverted-U inequality trajectory",
        "providers": ["OWID", "World Bank"],
        "verdict": "Refuted / Reversed",
        "orig_est": -0.45,
        "mod_est": 0.31,
    },
    27: {
        "slug": "rep-27-piketty-saez-top-income-share",
        "paper_slug": "piketty-2003-income-inequality-united-states",
        "paper_doi": "10.1162/00335530360535135",
        "paper_title": "Income Inequality in the United States, 1913-1998",
        "paper_authors": "Piketty & Saez",
        "paper_year": 2003,
        "journal": "Quarterly Journal of Economics",
        "title": "Top 1% income share secular ascent",
        "providers": ["OWID", "FRED", "JST Macrohistory"],
        "verdict": "Confirmed",
        "orig_est": 14.8,
        "mod_est": 19.2,
    },
    28: {
        "slug": "rep-28-karabarbounis-neiman-labor-share",
        "paper_slug": "karabarbounis-2014-global-decline-labor-share",
        "paper_doi": "10.1093/qje/qjt032",
        "paper_title": "The Global Decline of the Labor Share",
        "paper_authors": "Karabarbounis & Neiman",
        "paper_year": 2014,
        "journal": "Quarterly Journal of Economics",
        "title": "Global corporate labour share secular decline",
        "providers": ["FRED", "OWID"],
        "series_ids": ["FRED:LABSHPUSA156NRUG", "OWID:labor-share-gdp"],
        "verdict": "Confirmed",
        "orig_est": -5.1,
        "mod_est": -4.6,
    },
    33: {
        "slug": "rep-33-saez-zucman-wealth-inequality",
        "paper_slug": "saez-2016-wealth-inequality-united-states",
        "paper_doi": "10.1093/qje/qjw004",
        "paper_title": "Wealth Inequality in the United States since 1913",
        "paper_authors": "Saez & Zucman",
        "paper_year": 2016,
        "journal": "Quarterly Journal of Economics",
        "title": "US top 1% household wealth concentration",
        "providers": ["FRED", "World Bank"],
        "series_ids": ["FRED:WFRBST01134", "FRED:WFRBSB50215"],
        "verdict": "Partially Confirmed / Attenuated",
        "orig_est": 41.8,
        "mod_est": 35.4,
    },
    42: {
        "slug": "rep-42-mehra-prescott-equity-premium",
        "paper_slug": "mehra-1985-equity-premium-puzzle",
        "paper_doi": "10.1016/0304-3932(85)90061-3",
        "paper_title": "The Equity Premium: A Puzzle",
        "paper_authors": "Mehra & Prescott",
        "paper_year": 1985,
        "journal": "Journal of Monetary Economics",
        "title": "Long-run US equity risk premium persistence",
        "providers": ["Shiller", "Ken French", "FRED"],
        "verdict": "Partially Confirmed / Attenuated",
        "orig_est": 6.18,
        "mod_est": 5.42,
    },
    45: {
        "slug": "rep-45-fama-french-three-factor",
        "paper_slug": "fama-1993-common-risk-factors-stocks-bonds",
        "paper_doi": "10.1016/0304-405x(93)90023-5",
        "paper_title": "Common Risk Factors in the Returns on Stocks and Bonds",
        "paper_authors": "Fama & French",
        "paper_year": 1993,
        "journal": "Journal of Financial Economics",
        "title": "Fama-French size and value factor decay",
        "providers": ["Ken French"],
        "series_ids": ["KF:FF3_SMB", "KF:FF3_HML"],
        "verdict": "Partially Confirmed / Attenuated",
        "orig_est": 4.92,
        "mod_est": 1.48,
    },
    46: {
        "slug": "rep-46-jegadeesh-titman-momentum",
        "paper_slug": "jegadeesh-1993-returns-buying-winners",
        "paper_doi": "10.1111/j.1540-6261.1993.tb04702.x",
        "paper_title": "Returns to Buying Winners and Selling Losers",
        "paper_authors": "Jegadeesh & Titman",
        "paper_year": 1993,
        "journal": "Journal of Finance",
        "title": "Cross-sectional equity momentum crash regime",
        "providers": ["Ken French"],
        "series_ids": ["KF:MOM_UMD"],
        "verdict": "Regime Shifted / Evolved",
        "orig_est": 11.4,
        "mod_est": 4.3,
    },
    47: {
        "slug": "rep-47-fama-french-five-factor",
        "paper_slug": "fama-2015-five-factor-asset-pricing",
        "paper_doi": "10.1016/j.jfineco.2014.10.010",
        "paper_title": "A Five-Factor Asset Pricing Model",
        "paper_authors": "Fama & French",
        "paper_year": 2015,
        "journal": "Journal of Financial Economics",
        "title": "Fama-French profitability and investment premia",
        "providers": ["Ken French"],
        "series_ids": ["KF:FF5_RMW", "KF:FF5_CMA"],
        "verdict": "Partially Confirmed / Attenuated",
        "orig_est": 3.45,
        "mod_est": 2.61,
    },
    61: {
        "slug": "rep-61-autor-dorn-hanson-china-syndrome",
        "paper_slug": "autor-2013-china-syndrome-local-labor",
        "paper_doi": "10.1257/aer.103.6.2121",
        "paper_title": "The China Syndrome: Local Labor Market Effects of Import Competition",
        "paper_authors": "Autor, Dorn & Hanson",
        "paper_year": 2013,
        "journal": "American Economic Review",
        "title": "Manufacturing employment import exposure trajectory",
        "providers": ["World Bank", "FRED"],
        "verdict": "Partially Confirmed / Attenuated",
        "scope": "Aggregate Macro Structural Replication",
        "scope_caveat": (
            "Original study identifies commuting-zone micro shocks; this live replication tracks "
            "aggregate national manufacturing employment and bilateral import penetration."
        ),
        "orig_est": -0.74,
        "mod_est": -0.39,
    },
}


@dataclass(frozen=True)
class SyntheticWorkspace:
    root: Path
    data_dir: Path
    downloads_dir: Path
    src_dir: Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _compute_audit_status(flags: list[dict[str, Any]], verdict: str | None) -> str:
    codes = {f["code"] for f in flags}
    if codes & {"DIRECT_RETRACTION", "DOCUMENTED_DATA_CODING_ERROR"}:
        return "Retracted / Major Data Error"
    if (
        codes
        & {
            "EXPRESSION_OF_CONCERN",
            "FORMAL_CORRIGENDUM_ERRATUM",
            "CITES_RETRACTED_WORK",
            "CONTESTED_REPLICATION_RECORD",
        }
        or verdict in {"Refuted / Reversed", "Data Revised / Method Contested"}
    ):
        return "Changes Needed / Contested"
    non_info_method = [
        f
        for f in flags
        if f["severity"] != "INFO"
        and (
            f["pillar"]
            in {
                "Statistical & Econometric Risk",
                "Causal Inference & Logical Fallacy Risk",
            }
            or f["code"] == "PUBLISHED_COMMENT_REPLY_DEBATE"
        )
    ]
    if verdict == "Regime Shifted / Evolved" or len(non_info_method) >= 2:
        return "Regime Shifted / Method Flags"
    return "Verified / Low Risk"


def generate_synthetic_workspace(root: Path) -> SyntheticWorkspace:
    """Create a complete 100% PROJECT.md-valid synthetic universe under root (TemporaryDirectory)."""
    data_dir = root / "data" / "generated"
    downloads_dir = root / "public" / "data" / "downloads"
    src_dir = root / "src"
    (data_dir / "studies-shards").mkdir(parents=True, exist_ok=True)
    (data_dir / "replications").mkdir(parents=True, exist_ok=True)
    downloads_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "app").mkdir(parents=True, exist_ok=True)
    (src_dir / "components" / "charts").mkdir(parents=True, exist_ok=True)

    now_iso = "2026-12-30T18:00:00Z"
    as_of_date = "2026-12-30"

    # Expand 70 themes matching exact 9-theme distribution
    theme_per_rep: list[str] = []
    for tname, tcount in THEMES:
        theme_per_rep.extend([tname] * tcount)
    assert len(theme_per_rep) == 70

    # 1. Build 70 Flagship Replications (REP-01..REP-70)
    replications_index: list[dict[str, Any]] = []
    replication_details: dict[str, dict[str, Any]] = {}
    rep_by_rank: dict[int, dict[str, Any]] = {}

    provider_rotation = [
        ["FRED", "World Bank"],
        ["World Bank", "OWID"],
        ["IMF", "FRED"],
        ["BIS", "FRED"],
        ["OWID", "World Bank"],
        ["FRED", "BIS"],
        ["IMF", "OWID"],
        ["Ken French", "FRED"],
        ["Shiller", "FRED"],
        ["JST Macrohistory", "IMF"],
    ]

    for i in range(1, 71):
        rid = f"REP-{i:02d}"
        theme = theme_per_rep[i - 1]
        spec = LANDMARK_SPECS.get(i, {})
        slug = spec.get("slug", f"rep-{i:02d}-canonical-macro-study-{i:02d}")
        paper_slug = spec.get("paper_slug", f"author{i:02d}-{1965 + (i % 55)}-empirical-macro-study-{i:02d}")
        paper_doi = spec.get("paper_doi", f"10.1257/aer.flagship.{i:04d}")
        paper_title = spec.get(
            "paper_title",
            f"Empirical Macroeconomic Dynamics and Structural Evidence Study {i:02d}",
        )
        paper_authors = spec.get("paper_authors", f"Author{i:02d} & Coauthor")
        paper_year = int(spec.get("paper_year", 1965 + (i % 55)))
        title = spec.get("title", f"Structural macroeconomic relation replication {i:02d}")
        providers = list(spec.get("providers", provider_rotation[(i - 1) % len(provider_rotation)]))
        verdict = spec.get("verdict", VERDICT_CYCLE[(i - 1) % len(VERDICT_CYCLE)])
        scope = spec.get(
            "scope",
            "Aggregate Macro Structural Replication" if i % 10 == 0 else "Direct Macro/Financial Replication",
        )
        scope_caveat = spec.get(
            "scope_caveat",
            (
                "Original micro-panel identification is mapped to comparable national aggregate series "
                "from public statistical agencies to evaluate structural persistence."
                if scope == "Aggregate Macro Structural Replication"
                else None
            ),
        )
        orig_est = float(spec.get("orig_est", round(1.25 + (i % 9) * 0.35, 2)))
        mod_est = float(spec.get("mod_est", round(orig_est + (0.45 if i % 2 == 0 else -0.35), 2)))
        delta_abs = round(mod_est - orig_est, 4)
        delta_pct = None if orig_est == 0.0 else round((delta_abs / abs(orig_est)) * 100.0, 2)

        series_ids = list(spec.get("series_ids", [PROVIDER_URLS[p][0] for p in providers]))
        data_sources = []
        for p in providers:
            default_sid, default_url = PROVIDER_URLS[p]
            sid = next((s for s in series_ids if s.upper().startswith(p.split()[0].upper()[:2])), default_sid)
            url = default_url
            if p == "BIS" and "WS_CBPOL" in sid:
                url = "https://data.bis.org/static/bulk/WS_CBPOL_csv_col.zip"
            data_sources.append(
                {
                    "provider": p,
                    "series_id": sid,
                    "label": f"{p} live series ({sid})",
                    "url": url,
                    "fetched_at": now_iso,
                    "start_date": "1960-01-01",
                    "end_date": "2026-10-01",
                    "observation_count": 120 + (i % 40),
                    "transformation": "Annualised real growth / rolling 10-year OLS slope",
                }
            )

        sparkline = [
            {"x": str(1970 + k * 5), "y": round(orig_est + (mod_est - orig_est) * (k / 11.0), 3)}
            for k in range(12)
        ]
        focal_points: list[dict[str, Any]] = [
            {"x": str(1965 + k * 3), "y": round(orig_est + (mod_est - orig_est) * (k / 20.0), 3)}
            for k in range(21)
        ]
        if spec.get("include_null_gap"):
            focal_points.insert(18, {"x": "2020", "y": None})

        summary_obj: dict[str, Any] = {
            "id": rid,
            "slug": slug,
            "title": title,
            "paper_title": paper_title,
            "paper_authors": paper_authors,
            "paper_year": paper_year,
            "paper_doi": paper_doi,
            "paper_slug": paper_slug,
            "theme": theme,
            "replication_scope": scope,
            "providers": providers,
            "series_ids": series_ids,
            "original_window": f"{max(1950, paper_year - 25)}–{paper_year}",
            "modern_window": "2010–2026",
            "metric_name": "Headline structural elasticity",
            "metric_unit": "pp",
            "original_estimate": orig_est,
            "modern_estimate": mod_est,
            "delta_abs": delta_abs,
            "delta_pct": delta_pct,
            "p_value_modern": round(0.01 + (i % 15) * 0.02, 4),
            "verdict": verdict,
            "verdict_rationale": (
                f"Live recomputation across 2010–2026 shifts the headline estimate from {orig_est:.2f} to {mod_est:.2f} "
                f"under the canonical {verdict} decision threshold."
            ),
            "headline_takeaway": f"Live {providers[0]} data shifts {title.split()[0].lower()} elasticity",
            "sparkline": sparkline,
            "data_as_of": as_of_date,
        }
        detail_obj: dict[str, Any] = {
            **summary_obj,
            "original_claim": (
                f"{paper_authors} ({paper_year}) document a systematic macroeconomic relationship "
                f"averaging {orig_est:.2f} pp over {summary_obj['original_window']}."
            ),
            "methodology_summary": (
                f"Re-estimated using live public series from {', '.join(providers)} harmonised to constant units "
                f"with split-sample Chow structural-break testing."
            ),
            "scope_caveat": scope_caveat,
            "statistics": {
                "original": {
                    "window": summary_obj["original_window"],
                    "n_obs": 84,
                    "estimate": orig_est,
                    "std_error": 0.14,
                    "p_value": 0.004,
                    "r_squared": 0.48,
                },
                "modern": {
                    "window": summary_obj["modern_window"],
                    "n_obs": 68,
                    "estimate": mod_est,
                    "std_error": 0.18,
                    "p_value": summary_obj["p_value_modern"],
                    "r_squared": 0.34,
                },
                "structural_break_test": {
                    "test_name": "Chow / Split-Sample Welch Test",
                    "statistic": 3.42,
                    "p_value": 0.012,
                    "break_year": 2008,
                },
            },
            "chart_spec": {
                "archetype": "line",
                "x_label": "Year",
                "y_label": "Structural estimate",
                "y_unit": "pp",
                "zero_baseline": True,
                "original_window_band": [str(max(1950, paper_year - 25)), str(paper_year)],
                "regime_markers": [
                    {"x": "1984", "label": "Great Moderation"},
                    {"x": "2008", "label": "GFC"},
                    {"x": "2020", "label": "Post-COVID"},
                ],
                "callouts": [
                    {
                        "x": "2024",
                        "y": mod_est,
                        "title": "Modern window",
                        "subtitle": f"{mod_est:.2f} pp (2010–2026)",
                    }
                ],
                "series": [
                    {
                        "id": "focal-series",
                        "label": f"Live {providers[0]} estimate",
                        "role": "focal",
                        "points": focal_points,
                    },
                    {
                        "id": "original-baseline",
                        "label": "Original published baseline",
                        "role": "baseline",
                        "points": [
                            {"x": "1965", "y": orig_est},
                            {"x": "2025", "y": orig_est},
                        ],
                    },
                ],
            },
            "evolution_narrative": (
                f"Evaluating {paper_title} against live {', '.join(providers)} releases through 2026 demonstrates "
                f"how post-2008 institutional shifts altered macroeconomic transmission. While the pre-crisis window "
                f"clustered around {orig_est:.2f} pp, post-COVID supply shocks and altered balance sheets moved the "
                f"rolling estimate to {mod_est:.2f} pp.\n\n"
                f"Cross-checking primary statistical releases confirms that this pattern reflects genuine structural "
                f"evolution rather than measurement artefact. Analysts applying the original parameter without regime "
                f"conditioning risk material specification drift in contemporary policy settings."
            ),
            "data_sources": data_sources,
        }

        replications_index.append(summary_obj)
        replication_details[slug] = detail_obj
        rep_by_rank[i] = detail_obj

    # 2. Build Exact 1,000 Papers across 10 Shards
    studies_index: list[dict[str, Any]] = []
    shards: dict[int, dict[str, dict[str, Any]]] = {idx: {} for idx in range(10)}
    all_fields = [t[0] for t in THEMES] + EXTRA_FIELDS

    for rank in range(1, 1001):
        shard = (rank - 1) // 100
        # Monotonically non-increasing power-law citations: 85,000 -> ~450
        citations_oa = int(round(85000 / (rank ** 0.76)))
        if rank > 1:
            prev_c = studies_index[-1]["citations_openalex"]
            citations_oa = min(citations_oa, prev_c)

        if rank in rep_by_rank:
            rep = rep_by_rank[rank]
            spec = LANDMARK_SPECS.get(rank, {})
            slug = rep["paper_slug"]
            doi = rep["paper_doi"]
            title = rep["paper_title"]
            authors_short = rep["paper_authors"]
            year = rep["paper_year"]
            journal = spec.get("journal", JOURNALS[(rank - 1) % len(JOURNALS)])
            field = rep["theme"]
            rep_slug: str | None = rep["slug"]
            rep_verdict: str | None = rep["verdict"]
        else:
            year = 1955 + ((rank * 7) % 71)  # spans 1955..2025 (>=120 pre-1990, >=160 pre-1995)
            slug = f"economist{rank:04d}-{year}-empirical-analysis-{rank:04d}"
            doi = f"10.1257/econ.canon.{rank:04d}"
            title = f"Empirical Evidence on Macroeconomic Institutions and Market Structure {rank:04d}"
            authors_short = f"Economist{rank:04d} & Colleague"
            journal = JOURNALS[(rank - 1) % len(JOURNALS)]
            field = all_fields[(rank - 1) % len(all_fields)]
            rep_slug = None
            rep_verdict = None

        decade = f"{(year // 10) * 10}s"
        velocity = round(citations_oa / max(1, 2026 - year), 2)

        # Reference audit with realistic pre-1995 & zero-ref edges
        if rank in (998, 999, 1000):
            cr_refs = 0
            oa_refs = 0
            refs_doi = 0
            resolved_ratio: float | None = None
        else:
            cr_refs = 25 + (rank % 35)
            oa_refs = 30 + (rank % 40)
            if year >= 1995 and rank in (85, 86, 87, 88, 89):
                refs_doi = 5
            else:
                refs_doi = int(cr_refs * 0.84)
            resolved_ratio = round(refs_doi / cr_refs, 4)

        age_exempt = (year < 1995) or (cr_refs < 10)
        retracted_refs: list[dict[str, Any]] = []
        published_critiques: list[dict[str, Any]] = []
        flags: list[dict[str, Any]] = []

        # Populate realistic, strictly evidence-grounded flags across all 6 pillars
        if rank == 19:
            published_critiques.append(
                {
                    "doi": "10.1093/cje/bet075",
                    "title": "Does high public debt consistently stifle economic growth? A critique of Reinhart and Rogoff",
                    "year": 2014,
                    "journal": "Cambridge Journal of Economics",
                    "citations": 1240,
                    "category": "data_coding_error",
                    "source": "Semantic Scholar / Crossref",
                }
            )
            flags.append(
                {
                    "code": "DOCUMENTED_DATA_CODING_ERROR",
                    "pillar": "Published Critiques & Replications",
                    "severity": "CRITICAL",
                    "epistemic_tier": "Published Peer-Reviewed Critique / Coding Error",
                    "title": "Documented Excel formula omission and weighting error",
                    "summary": (
                        "Herndon, Ash & Pollin (2014) demonstrated spreadsheet coding omissions "
                        "and country-weighting artefacts that reversed the >90% debt growth cliff."
                    ),
                    "recommended_change": (
                        "Replace original >90% debt threshold table with corrected multi-country "
                        "GDP growth series from IMF Historical Debt and JST Macrohistory."
                    ),
                    "evidence": {
                        "critique_doi": "10.1093/cje/bet075",
                        "critique_title": "Does high public debt consistently stifle economic growth? A critique of Reinhart and Rogoff",
                        "critique_year": 2014,
                        "critique_citations": 1240,
                    },
                    "source_urls": [
                        "https://doi.org/10.1093/cje/bet075",
                        "https://doi.org/10.1257/aer.100.2.573",
                    ],
                }
            )
        elif rank in (71, 72):
            flags.append(
                {
                    "code": "DIRECT_RETRACTION",
                    "pillar": "Retraction & Correction",
                    "severity": "CRITICAL",
                    "epistemic_tier": "Official Retraction / Publisher Notice",
                    "title": "Official publisher retraction notice recorded",
                    "summary": (
                        "Retraction Watch and Crossref publisher metadata record a formal retraction "
                        "due to irreproducible empirical dataset entries."
                    ),
                    "recommended_change": (
                        "Do not cite empirical point estimates; reference the publisher retraction notice."
                    ),
                    "evidence": {
                        "rw_record_id": f"RW-2023-{rank:05d}",
                        "retraction_doi": f"10.1257/retraction.{rank:04d}",
                        "retraction_date": "2023-06-15",
                        "reason": "Irreproducible underlying dataset per official editorial notice",
                    },
                    "source_urls": [
                        f"https://doi.org/10.1257/retraction.{rank:04d}",
                        "https://retractionwatch.com/",
                    ],
                }
            )
        elif 73 <= rank <= 82:
            retracted_refs.append(
                {
                    "doi": "10.1257/econ.canon.0071",
                    "title": "Empirical Evidence on Macroeconomic Institutions and Market Structure 0071",
                    "rw_record_id": "RW-2023-00071",
                    "retraction_date": "2023-06-15",
                    "reason": "Irreproducible underlying dataset",
                }
            )
            flags.append(
                {
                    "code": "CITES_RETRACTED_WORK",
                    "pillar": "Reference Integrity",
                    "severity": "HIGH",
                    "epistemic_tier": "Automated Bibliographic / Reference Check",
                    "title": "Reference list cites an officially retracted study",
                    "summary": (
                        "Crossref reference matching against the Retraction Watch registry shows "
                        "1 cited work that was subsequently retracted by its publisher."
                    ),
                    "recommended_change": (
                        "Audit whether empirical claims rely on the retracted citation and remove or replace the reference."
                    ),
                    "evidence": {
                        "retracted_ref_doi": "10.1257/econ.canon.0071",
                        "rw_record_id": "RW-2023-00071",
                        "retracted_ref_count": 1,
                    },
                    "source_urls": [
                        "https://doi.org/10.1257/econ.canon.0071",
                        "https://api.crossref.org/works/10.1257/econ.canon.0071",
                    ],
                }
            )
        elif 83 <= rank <= 84:
            flags.append(
                {
                    "code": "FORMAL_CORRIGENDUM_ERRATUM",
                    "pillar": "Retraction & Correction",
                    "severity": "MEDIUM",
                    "epistemic_tier": "Official Retraction / Publisher Notice",
                    "title": "Formal publisher corrigendum issued",
                    "summary": (
                        "Crossref updated-by metadata records an official publisher erratum modifying "
                        "reported standard errors in Table 3."
                    ),
                    "recommended_change": "Cite updated standard errors from the official publisher corrigendum.",
                    "evidence": {
                        "erratum_doi": f"10.1257/erratum.{rank:04d}",
                        "update_type": "correction",
                    },
                    "source_urls": [f"https://doi.org/10.1257/erratum.{rank:04d}"],
                }
            )

        # Published critiques across >=25 papers
        if 85 <= rank <= 108:
            cat = "replication_critique" if rank % 3 == 0 else "comment_reply"
            published_critiques.append(
                {
                    "doi": f"10.1093/critique.{rank:04d}",
                    "title": f"Comment and Re-examination of Macroeconomic Estimate {rank:04d}",
                    "year": min(2024, year + 4),
                    "journal": "American Economic Review",
                    "citations": 85 + rank,
                    "category": cat,
                    "source": "OpenCitations / Crossref",
                }
            )
            if cat == "replication_critique":
                flags.append(
                    {
                        "code": "CONTESTED_REPLICATION_RECORD",
                        "pillar": "Published Critiques & Replications",
                        "severity": "HIGH",
                        "epistemic_tier": "Published Peer-Reviewed Critique / Coding Error",
                        "title": "Published peer-reviewed replication challenges baseline magnitude",
                        "summary": (
                            "A subsequent peer-reviewed re-examination reports sensitivity to sample "
                            "definition and clustering assumptions."
                        ),
                        "recommended_change": "Report sensitivity specifications alongside original headline estimates.",
                        "evidence": {
                            "critique_doi": f"10.1093/critique.{rank:04d}",
                            "critique_citations": 85 + rank,
                        },
                        "source_urls": [f"https://doi.org/10.1093/critique.{rank:04d}"],
                    }
                )
            else:
                flags.append(
                    {
                        "code": "PUBLISHED_COMMENT_REPLY_DEBATE",
                        "pillar": "Published Critiques & Replications",
                        "severity": "MEDIUM",
                        "epistemic_tier": "Published Peer-Reviewed Critique / Coding Error",
                        "title": "Published comment and reply exchange in journal record",
                        "summary": (
                            "Journal published a formal Comment and Reply clarifying identification "
                            "boundaries and instrument relevance."
                        ),
                        "recommended_change": "Consult the published Comment and Reply before extending estimates.",
                        "evidence": {
                            "comment_doi": f"10.1093/critique.{rank:04d}",
                            "comment_year": min(2024, year + 4),
                        },
                        "source_urls": [f"https://doi.org/10.1093/critique.{rank:04d}"],
                    }
                )

        # Post-1995 low reference resolution ONLY when NOT age-exempt
        if (not age_exempt) and resolved_ratio is not None and resolved_ratio < 0.40:
            flags.append(
                {
                    "code": "LOW_REFERENCE_RESOLUTION",
                    "pillar": "Reference Integrity",
                    "severity": "LOW",
                    "epistemic_tier": "Automated Bibliographic / Reference Check",
                    "title": "Low Crossref DOI resolution rate on post-1995 bibliography",
                    "summary": (
                        f"Only {refs_doi} of {cr_refs} Crossref references resolve to structured DOIs "
                        f"({resolved_ratio:.0%}) for a post-1995 publication."
                    ),
                    "recommended_change": "Verify non-DOI working-paper and dataset citations manually.",
                    "evidence": {
                        "total_refs": cr_refs,
                        "refs_with_doi": refs_doi,
                        "resolved_ratio": resolved_ratio,
                        "pub_year": year,
                    },
                    "source_urls": [f"https://api.crossref.org/works/{doi}"],
                }
            )

        # Methodological / causal risk flags on selected papers
        if 110 <= rank <= 135:
            flags.append(
                {
                    "code": "TWFE_HETEROGENEOUS_TREATMENT_RISK",
                    "pillar": "Statistical & Econometric Risk",
                    "severity": "MEDIUM",
                    "epistemic_tier": "Evidence-Grounded Methodological Risk",
                    "title": "Staggered two-way fixed effects weighting risk",
                    "summary": (
                        "Abstract and identification design employ staggered panel two-way fixed effects "
                        "without heterogeneity-robust estimators."
                    ),
                    "recommended_change": "Verify treatment effects with Callaway-Sant'Anna or Sun-Abraham estimators.",
                    "evidence": {
                        "matched_method": "staggered two-way fixed effects",
                        "pub_year": year,
                    },
                    "source_urls": [f"https://doi.org/{doi}"],
                }
            )
            if rank % 2 == 0:
                flags.append(
                    {
                        "code": "CORRELATION_CAUSATION_GAP",
                        "pillar": "Causal Inference & Logical Fallacy Risk",
                        "severity": "MEDIUM",
                        "epistemic_tier": "Evidence-Grounded Methodological Risk",
                        "title": "Cross-country correlation interpreted causally without exogenous instrument",
                        "summary": (
                            "Cross-sectional OLS association lacks a documented exogenous identification strategy."
                        ),
                        "recommended_change": "Frame headline association as descriptive conditional correlation.",
                        "evidence": {
                            "identification_strategy": "Cross-country OLS panel",
                            "pub_year": year,
                        },
                        "source_urls": [f"https://doi.org/{doi}"],
                    }
                )

        # Bidirectional REGIME_EXTRAPOLATION_FALLACY on Regime Shifted / Refuted replications
        if rep_verdict in {"Regime Shifted / Evolved", "Refuted / Reversed"}:
            rep = rep_by_rank[rank]
            flags.append(
                {
                    "code": "REGIME_EXTRAPOLATION_FALLACY",
                    "pillar": "Causal Inference & Logical Fallacy Risk",
                    "severity": "MEDIUM",
                    "epistemic_tier": "Live Empirical Replication Divergence",
                    "title": "Historical sample parameter diverges in live modern macro regime",
                    "summary": (
                        f"Live replication {rep['id']} shows estimate shifting from {rep['original_estimate']:.2f} "
                        f"to {rep['modern_estimate']:.2f} ({rep_verdict})."
                    ),
                    "recommended_change": "Condition policy inference on post-2008 and post-COVID structural regimes.",
                    "evidence": {
                        "replication_id": rep["id"],
                        "original_estimate": rep["original_estimate"],
                        "modern_estimate": rep["modern_estimate"],
                        "verdict": rep_verdict,
                    },
                    "source_urls": [rep["data_sources"][0]["url"]],
                }
            )

        flag_codes = [f["code"] for f in flags]
        sev_order = {"CRITICAL": 5, "HIGH": 4, "MEDIUM": 3, "LOW": 2, "INFO": 1}
        highest_sev = max((f["severity"] for f in flags), key=lambda s: sev_order[s]) if flags else None
        audit_status = _compute_audit_status(flags, rep_verdict)

        study_type = "Empirical Macro / Econometric Study"
        core_claim_short = f"Estimates structural {field.lower()} dynamics across multi-decade public datasets."[:175]
        abstract_text: str | None = (
            None
            if (year < 1970 and rank % 4 == 0)
            else (
                f"This study examines {title.lower()} using longitudinal economic and financial records "
                f"across advanced and emerging economies, documenting structural elasticities, institutional "
                f"mechanisms, and macroeconomic policy implications over the {decade} sample."
            )
        )

        index_item: dict[str, Any] = {
            "rank": rank,
            "shard": shard,
            "slug": slug,
            "doi": doi,
            "title": title,
            "authors_short": authors_short,
            "year": year,
            "decade": decade,
            "journal": journal,
            "field": field,
            "citations_openalex": citations_oa,
            "citation_velocity": velocity,
            "study_type": study_type,
            "core_claim_short": core_claim_short,
            "audit_status": audit_status,
            "flag_count": len(flags),
            "highest_severity": highest_sev,
            "flag_codes": flag_codes,
            "has_retraction": "DIRECT_RETRACTION" in flag_codes,
            "cites_retracted_count": len(retracted_refs),
            "critique_count": len(published_critiques),
            "replication_slug": rep_slug,
            "replication_verdict": rep_verdict,
        }

        dossier: dict[str, Any] = {
            **index_item,
            "paper_id": f"W200000{rank:04d}",
            "nber_wp_id": f"w{10000 + rank}" if rank % 12 == 0 or rank == 19 else None,
            "repec_handle": f"RePEc:aea:aecrev:v:100:y:{year}:p:{rank}-{rank + 18}" if rank % 5 == 0 else None,
            "issn": "0002-8282",
            "repec_journal_if": round(18.5 - (rank % 10) * 0.7, 2),
            "primary_topic": field,
            "authors": [
                {
                    "name": authors_short.split("&")[0].strip(),
                    "orcid": None,
                    "institution": "Research University",
                }
            ],
            "citations": {
                "openalex": citations_oa,
                "crossref": int(citations_oa * 0.85),
                "repec": int(citations_oa * 0.35),
                "fwci": round(4.5 + (1000 - rank) / 200.0, 2),
                "percentile": 99.1,
                "counts_by_year": [
                    {"year": y, "count": max(1, citations_oa // 25)}
                    for y in range(2020, 2027)
                ],
            },
            "open_access": {
                "is_oa": rank % 2 == 0,
                "status": "green" if rank % 2 == 0 else "closed",
                "url": f"https://doi.org/{doi}" if rank % 2 == 0 else None,
            },
            "abstract": abstract_text,
            "breakdown": {
                "study_type": study_type,
                "identification_strategy": "Panel time-series / structural econometrics",
                "data_era": f"{max(1945, year - 30)}–{year}",
                "core_claim": core_claim_short,
                "key_variables": ["GDP growth", "Inflation", "Interest rate", "Debt ratio"],
            },
            "reference_audit": {
                "crossref_reference_count": cr_refs,
                "openalex_reference_count": oa_refs,
                "refs_with_doi": refs_doi,
                "resolved_ratio": resolved_ratio,
                "malformed_dois": [],
                "retracted_references": retracted_refs,
                "age_adjusted_exempt": age_exempt,
            },
            "published_critiques": published_critiques,
            "flags": flags,
            "bibtex": (
                f"@article{{{slug.replace('-', '_')},\n"
                f"  author = {{{authors_short}}},\n"
                f"  title = {{{title}}},\n"
                f"  journal = {{{journal}}},\n"
                f"  year = {{{year}}},\n"
                f"  doi = {{{doi}}}\n"
                f"}}"
            ),
            "audited_at": now_iso,
        }

        studies_index.append(index_item)
        shards[shard][slug] = dossier

    # 3. Write studies-index, 10 shards, replications-index, 70 replication details
    _write_json(data_dir / "studies-index.json", studies_index)
    for idx in range(10):
        _write_json(data_dir / "studies-shards" / f"shard-{idx}.json", shards[idx])
    _write_json(data_dir / "replications-index.json", replications_index)
    for rslug, det in replication_details.items():
        _write_json(data_dir / "replications" / f"{rslug}.json", det)

    # 4. Build evolution.json
    verdict_field_map = {
        "Confirmed": "confirmed",
        "Partially Confirmed / Attenuated": "partial",
        "Regime Shifted / Evolved": "regime_shifted",
        "Refuted / Reversed": "refuted",
        "Data Revised / Method Contested": "data_revised",
    }
    theme_scorecard = []
    for tname, _ in THEMES:
        subset = [r for r in replications_index if r["theme"] == tname]
        counts = Counter(verdict_field_map[r["verdict"]] for r in subset)
        theme_scorecard.append(
            {
                "theme": tname,
                "total": len(subset),
                "confirmed": counts["confirmed"],
                "partial": counts["partial"],
                "regime_shifted": counts["regime_shifted"],
                "refuted": counts["refuted"],
                "data_revised": counts["data_revised"],
            }
        )

    rep10_slug = rep_by_rank[10]["slug"]
    rep12_slug = rep_by_rank[12]["slug"]
    rep19_slug = rep_by_rank[19]["slug"]
    rep27_slug = rep_by_rank[27]["slug"]
    rep45_slug = rep_by_rank[45]["slug"]

    evolution = {
        "generated_at": now_iso,
        "regimes": [
            {
                "id": "pre-1980",
                "label": "Pre-1980 Bretton Woods & Stagflation",
                "years": "1950–1983",
                "start_year": 1950,
                "end_year": 1983,
                "editorial_thesis": (
                    "Fixed exchange rates, steep wage-price Phillips trade-offs, and post-war productivity "
                    "catch-up anchored classical empirical macroeconomics before the Volcker disinflation."
                ),
                "key_stats": [
                    {"label": "US CPI inflation peak", "value": "13.5", "unit": "%"},
                    {"label": "Phillips slope", "value": "-0.62", "unit": "pp"},
                ],
                "featured_replication_slugs": [rep_by_rank[1]["slug"], rep10_slug],
                "featured_paper_slugs": [rep_by_rank[1]["paper_slug"], rep_by_rank[10]["paper_slug"]],
            },
            {
                "id": "great-moderation",
                "label": "Great Moderation",
                "years": "1984–2007",
                "start_year": 1984,
                "end_year": 2007,
                "editorial_thesis": (
                    "Independent central banking, rules-based monetary policy, and financial deepening "
                    "compressed output volatility while equity factor premia attracted institutional arbitrage."
                ),
                "key_stats": [
                    {"label": "Taylor inflation weight", "value": "1.50", "unit": "β"},
                    {"label": "Real GDP volatility", "value": "1.4", "unit": "%"},
                ],
                "featured_replication_slugs": [rep12_slug, rep45_slug],
                "featured_paper_slugs": [rep_by_rank[12]["paper_slug"], rep_by_rank[45]["paper_slug"]],
            },
            {
                "id": "gfc-zlb",
                "label": "GFC & Zero Lower Bound (ZLB)",
                "years": "2008–2019",
                "start_year": 2008,
                "end_year": 2019,
                "editorial_thesis": (
                    "Post-2008 deleveraging flattened inflation dynamics, drove sovereign debt ratios above "
                    "historical thresholds without triggering growth cliffs, and tested zero-bound monetary rules."
                ),
                "key_stats": [
                    {"label": "Policy rate floor", "value": "0.10", "unit": "%"},
                    {"label": "US debt-to-GDP", "value": "106", "unit": "%"},
                ],
                "featured_replication_slugs": [rep19_slug, rep27_slug],
                "featured_paper_slugs": [rep_by_rank[19]["paper_slug"], rep_by_rank[27]["paper_slug"]],
            },
            {
                "id": "post-covid",
                "label": "Post-COVID Supply & Fiscal Era",
                "years": "2020–2026",
                "start_year": 2020,
                "end_year": 2026,
                "editorial_thesis": (
                    "Pandemic supply bottlenecks, rapid fiscal expansion, and steep policy tightening re-steepened "
                    "non-linear inflation risks while highlighting the fragility of single-regime econometric forecasts."
                ),
                "key_stats": [
                    {"label": "US CPI surge (2022)", "value": "8.0", "unit": "%"},
                    {"label": "Global debt ratio", "value": "121", "unit": "%"},
                ],
                "featured_replication_slugs": [rep10_slug, rep19_slug],
                "featured_paper_slugs": [rep_by_rank[10]["paper_slug"], rep_by_rank[19]["paper_slug"]],
            },
        ],
        "parallel_bands": [
            {
                "id": "band-inflation",
                "title": "Consumer price inflation",
                "unit": "%",
                "provider_attribution": "FRED / BIS",
                "linked_replication_slug": rep10_slug,
                "points": [
                    {"year": y, "value": round(2.5 + ((y - 1960) % 9) * 0.45, 2)}
                    for y in range(1960, 2027, 2)
                ],
                "callouts": [{"year": 2022, "value": 8.0, "label": "Post-COVID surge"}],
            },
            {
                "id": "band-policy-rate",
                "title": "Central bank policy rate",
                "unit": "%",
                "provider_attribution": "FRED / BIS",
                "linked_replication_slug": rep12_slug,
                "points": [
                    {"year": y, "value": round(4.0 + ((y - 1960) % 7) * 0.5, 2)}
                    for y in range(1960, 2027, 2)
                ],
                "callouts": [{"year": 2008, "value": 0.25, "label": "ZLB onset"}],
            },
            {
                "id": "band-public-debt",
                "title": "Sovereign debt to GDP",
                "unit": "%",
                "provider_attribution": "IMF / JST",
                "linked_replication_slug": rep19_slug,
                "points": [
                    {"year": y, "value": round(45.0 + (y - 1960) * 1.15, 2)}
                    for y in range(1960, 2027, 2)
                ],
                "callouts": [{"year": 2020, "value": 120.5, "label": "Pandemic fiscal shift"}],
            },
            {
                "id": "band-top-share",
                "title": "Top 1% income share",
                "unit": "%",
                "provider_attribution": "OWID / FRED",
                "linked_replication_slug": rep27_slug,
                "points": [
                    {"year": y, "value": round(9.5 + (y - 1960) * 0.16, 2)}
                    for y in range(1960, 2027, 2)
                ],
                "callouts": [{"year": 2024, "value": 19.2, "label": "Modern concentration"}],
            },
        ],
        "small_multiples": [
            {
                "id": "sm-monetary-macro",
                "title": "Flagship macro relationships across four regimes",
                "subtitle": "Normalised structural estimates on a shared vertical scale",
                "y_unit": "pp",
                "shared_domain": [-2.0, 4.0],
                "panels": [
                    {
                        "label": "Phillips Curve (REP-10)",
                        "verdict": rep_by_rank[10]["verdict"],
                        "linked_replication_slug": rep10_slug,
                        "points": [
                            {"year": 1970, "value": -0.62},
                            {"year": 1995, "value": -0.35},
                            {"year": 2015, "value": -0.14},
                            {"year": 2025, "value": -0.18},
                        ],
                    },
                    {
                        "label": "Taylor Rule (REP-12)",
                        "verdict": rep_by_rank[12]["verdict"],
                        "linked_replication_slug": rep12_slug,
                        "points": [
                            {"year": 1970, "value": 0.95},
                            {"year": 1995, "value": 1.50},
                            {"year": 2015, "value": 0.85},
                            {"year": 2025, "value": 1.12},
                        ],
                    },
                    {
                        "label": "Debt & Growth (REP-19)",
                        "verdict": rep_by_rank[19]["verdict"],
                        "linked_replication_slug": rep19_slug,
                        "points": [
                            {"year": 1970, "value": 2.90},
                            {"year": 1995, "value": 2.40},
                            {"year": 2015, "value": 2.10},
                            {"year": 2025, "value": 2.24},
                        ],
                    },
                ],
            }
        ],
        "theme_scorecard": theme_scorecard,
    }
    _write_json(data_dir / "evolution.json", evolution)

    # 5. Build summary.json & audit-summary.json directly from generated artifacts
    all_dossiers = [d for s in shards.values() for d in s.values()]
    status_counts = Counter(s["audit_status"] for s in studies_index)
    verdict_counts = Counter(r["verdict"] for r in replications_index)
    decade_counts = Counter(s["decade"] for s in studies_index)
    field_counts = Counter(s["field"] for s in studies_index)
    provider_counts = Counter(p for r in replications_index for p in r["providers"])

    flagged_sorted = sorted(
        [s for s in studies_index if s["flag_count"] > 0],
        key=lambda x: (
            {"CRITICAL": 5, "HIGH": 4, "MEDIUM": 3, "LOW": 2, "INFO": 1}.get(x["highest_severity"] or "", 0),
            x["citations_openalex"],
        ),
        reverse=True,
    )
    spotlight_audit_slugs = [rep_by_rank[19]["paper_slug"]] + [
        s["slug"] for s in flagged_sorted if s["slug"] != rep_by_rank[19]["paper_slug"]
    ][:5]
    spotlight_rep_slugs = [
        rep_by_rank[1]["slug"],
        rep19_slug,
        rep10_slug,
        rep27_slug,
        rep45_slug,
        rep_by_rank[26]["slug"],
    ]

    summary = {
        "generated_at": now_iso,
        "corpus_count": 1000,
        "flagged_changes_needed_count": (
            status_counts["Retracted / Major Data Error"]
            + status_counts["Changes Needed / Contested"]
        ),
        "critical_count": status_counts["Retracted / Major Data Error"],
        "replications_count": 70,
        "verdict_counts": dict(verdict_counts),
        "audit_status_counts": dict(status_counts),
        "decade_counts": dict(decade_counts),
        "field_counts": dict(field_counts),
        "provider_counts": dict(provider_counts),
        "spotlight_audit_slugs": spotlight_audit_slugs,
        "spotlight_replication_slugs": spotlight_rep_slugs,
        "data_freshness": as_of_date,
    }
    _write_json(data_dir / "summary.json", summary)

    flag_code_counts = Counter(f["code"] for d in all_dossiers for f in d["flags"])
    pillar_counts = Counter(f["pillar"] for d in all_dossiers for f in d["flags"])
    severity_counts = Counter(f["severity"] for d in all_dossiers for f in d["flags"])

    field_flag_rates: dict[str, float] = {}
    for fld, tot in field_counts.items():
        fl_cnt = sum(1 for d in all_dossiers if d["field"] == fld and d["flag_count"] > 0)
        field_flag_rates[fld] = round(fl_cnt / tot, 4)

    decade_flag_rates: dict[str, float] = {}
    for dec, tot in decade_counts.items():
        fl_cnt = sum(1 for d in all_dossiers if d["decade"] == dec and d["flag_count"] > 0)
        decade_flag_rates[dec] = round(fl_cnt / tot, 4)

    audit_summary = {
        "generated_at": now_iso,
        "flag_code_counts": dict(flag_code_counts),
        "pillar_counts": dict(pillar_counts),
        "severity_counts": dict(severity_counts),
        "field_flag_rates": field_flag_rates,
        "decade_flag_rates": decade_flag_rates,
        "blast_radius_flows": [
            {
                "source": "Official Retraction",
                "target": "Cites Retracted Work",
                "paper_slug": studies_index[72]["slug"],
                "value": 10,
            },
            {
                "source": "Documented Data Coding Error",
                "target": "Fiscal Policy & Sovereign Debt",
                "paper_slug": rep_by_rank[19]["paper_slug"],
                "value": 1,
            },
            {
                "source": "Live Replication Divergence",
                "target": "Regime Extrapolation Fallacy",
                "paper_slug": rep_by_rank[10]["paper_slug"],
                "value": flag_code_counts["REGIME_EXTRAPOLATION_FALLACY"],
            },
        ],
        "top_flagged_slugs": [s["slug"] for s in flagged_sorted[:25]],
    }
    _write_json(data_dir / "audit-summary.json", audit_summary)

    # 6. Build data/generated/manifest.json with genuine SHA-256 digests
    gen_manifest_files: dict[str, dict[str, Any]] = {}
    for rel in [
        "summary.json",
        "studies-index.json",
        "audit-summary.json",
        "replications-index.json",
        "evolution.json",
    ] + [f"studies-shards/shard-{i}.json" for i in range(10)]:
        p = data_dir / rel
        gen_manifest_files[rel] = {
            "sha256": _sha256(p),
            "bytes": p.stat().st_size,
        }
    _write_json(
        data_dir / "manifest.json",
        {
            "generated_at": now_iso,
            "counts": {
                "corpus_count": 1000,
                "replications_count": 70,
                "total_flags": sum(flag_code_counts.values()),
            },
            "source_urls": [v[1] for v in PROVIDER_URLS.values()],
            "files": gen_manifest_files,
        },
    )

    # 7. Build public/data/downloads/* (all 7 files + genuine SHA-256 manifest)
    _write_json(downloads_dir / "corpus-1000.json", studies_index)

    corpus_csv_cols = [
        "rank",
        "slug",
        "doi",
        "title",
        "authors_short",
        "year",
        "decade",
        "journal",
        "field",
        "citations_openalex",
        "citation_velocity",
        "audit_status",
        "flag_count",
        "highest_severity",
        "replication_slug",
        "replication_verdict",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=corpus_csv_cols)
    w.writeheader()
    for item in studies_index:
        w.writerow({k: ("" if item.get(k) is None else item.get(k)) for k in corpus_csv_cols})
    (downloads_dir / "corpus-1000.csv").write_text(buf.getvalue(), encoding="utf-8")

    # Flag-level audit-flags.{json,csv}
    audit_flag_rows: list[dict[str, Any]] = []
    for d in all_dossiers:
        for fl in d["flags"]:
            audit_flag_rows.append(
                {
                    "paper_slug": d["slug"],
                    "paper_doi": d["doi"],
                    "paper_title": d["title"],
                    "year": d["year"],
                    "audit_status": d["audit_status"],
                    "code": fl["code"],
                    "pillar": fl["pillar"],
                    "severity": fl["severity"],
                    "epistemic_tier": fl["epistemic_tier"],
                    "title": fl["title"],
                    "summary": fl["summary"],
                    "recommended_change": fl["recommended_change"],
                    "evidence": fl["evidence"],
                    "source_urls": fl["source_urls"],
                }
            )
    _write_json(downloads_dir / "audit-flags.json", audit_flag_rows)

    af_cols = [
        "paper_slug",
        "paper_doi",
        "year",
        "audit_status",
        "code",
        "pillar",
        "severity",
        "epistemic_tier",
        "title",
        "summary",
        "source_urls",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=af_cols)
    w.writeheader()
    for row in audit_flag_rows:
        w.writerow(
            {
                k: ("; ".join(row[k]) if isinstance(row[k], list) else row[k])
                for k in af_cols
            }
        )
    (downloads_dir / "audit-flags.csv").write_text(buf.getvalue(), encoding="utf-8")

    _write_json(downloads_dir / "replications-70.json", replications_index)
    rep_csv_cols = [
        "id",
        "slug",
        "title",
        "paper_slug",
        "paper_doi",
        "paper_year",
        "theme",
        "replication_scope",
        "providers",
        "original_window",
        "modern_window",
        "original_estimate",
        "modern_estimate",
        "delta_abs",
        "delta_pct",
        "verdict",
        "data_as_of",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rep_csv_cols)
    w.writeheader()
    for r in replications_index:
        w.writerow(
            {
                k: (
                    "|".join(r[k])
                    if isinstance(r[k], list)
                    else ("" if r.get(k) is None else r.get(k))
                )
                for k in rep_csv_cols
            }
        )
    (downloads_dir / "replications-70.csv").write_text(buf.getvalue(), encoding="utf-8")

    dl_manifest_files: dict[str, dict[str, Any]] = {}
    for fname in (
        "corpus-1000.json",
        "corpus-1000.csv",
        "audit-flags.json",
        "audit-flags.csv",
        "replications-70.json",
        "replications-70.csv",
    ):
        p = downloads_dir / fname
        dl_manifest_files[fname] = {
            "sha256": _sha256(p),
            "bytes": p.stat().st_size,
        }
    _write_json(
        downloads_dir / "manifest.json",
        {
            "generated_at": now_iso,
            "counts": {
                "corpus_count": 1000,
                "replications_count": 70,
                "audit_flags_count": len(audit_flag_rows),
            },
            "files": dl_manifest_files,
        },
    )

    # 8. Build clean DCO synthetic Next.js src/ tree
    (src_dir / "app" / "globals.css").write_text(
        """:root {
  --dco-plate: #FFFFFF;
  --dco-paper: #FAF8F4;
  --dco-stone: #D4D1C8;
  --dco-ink: #16130E;
  --dco-ink-contour: #2B2926;
  --dco-sage: #A5C8AE;
  --dco-sage-ink: #2B5439;
  --dco-rose: #CF9AA3;
  --dco-rose-ink: #8A3A47;
  --dco-peach: #EDB18E;
  --dco-peach-ink: #8C4E2B;
  --dco-slate: #9FB3C2;
  --dco-slate-ink: #2F4858;
}
body {
  background: var(--dco-plate);
  color: var(--dco-ink);
  font-family: "EB Garamond", Georgia, serif;
}
a:focus-visible, button:focus-visible {
  outline: 2px solid #2B5439;
  outline-offset: 2px;
}
@media (prefers-reduced-motion: reduce) {
  * { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }
}
""",
        encoding="utf-8",
    )
    (src_dir / "app" / "layout.tsx").write_text(
        """export const dynamic = "force-static";
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return <html lang="en-GB"><body>{children}</body></html>;
}
""",
        encoding="utf-8",
    )
    (src_dir / "components" / "charts" / "DcoPlate.tsx").write_text(
        """import { useId } from "react";
export function DcoPlate({ title }: { title: string }) {
  const uid = useId();
  return <figure data-filter-id={uid}><figcaption>{title}</figcaption></figure>;
}
""",
        encoding="utf-8",
    )

    return SyntheticWorkspace(
        root=root,
        data_dir=data_dir,
        downloads_dir=downloads_dir,
        src_dir=src_dir,
    )
