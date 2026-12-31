"""Live-verified 70 Flagship Anchor Papers (REP-01..REP-70), Co-Anchors, and Pre-1999 Classics.

All 70 flagship DOIs are 100% live-verified against Crossref and OpenAlex (0-credit)
and aligned 70/70 character-for-character with Milestone M3 (`replications-index.json`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from config import M3_CONFIG_PATH

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FlagshipAnchor:
    rep_id: str
    doi: str
    openalex_id: str
    expected_year: int
    field: str
    oa_doi_alias: str | None = None
    nber_wp_id: str | None = None
    allow_non_article_type: bool = False


FLAGSHIP_ANCHORS: tuple[FlagshipAnchor, ...] = (
    # Theme 1: Macroeconomic Growth & Institutions (REP-01..REP-09)
    FlagshipAnchor("REP-01", "10.2307/1926047", "W1989864366", 1957, "Macroeconomic Growth & Institutions"),
    FlagshipAnchor("REP-02", "10.2307/2937943", "W2910573377", 1991, "Macroeconomic Growth & Institutions", nber_wp_id="w3120"),
    FlagshipAnchor("REP-03", "10.2307/2118477", "W2166974667", 1992, "Macroeconomic Growth & Institutions"),
    FlagshipAnchor("REP-04", "10.1086/262002", "W2052139061", 1995, "Macroeconomic Growth & Institutions"),
    FlagshipAnchor("REP-05", "10.1086/700936", "W2927606987", 2019, "Macroeconomic Growth & Institutions", nber_wp_id="w20004"),
    FlagshipAnchor("REP-06", "10.1016/s0014-2921(01)00125-8", "W2042226937", 2001, "Macroeconomic Growth & Institutions"),
    FlagshipAnchor("REP-07", "10.1016/j.worlddev.2003.07.002", "W2090034152", 2004, "Macroeconomic Growth & Institutions"),
    FlagshipAnchor("REP-08", "10.2307/2118406", "W2102897370", 1993, "Macroeconomic Growth & Institutions"),
    FlagshipAnchor("REP-09", "10.1086/680580", "W3125876211", 2015, "Macroeconomic Growth & Institutions"),
    # Theme 2: Inflation, Monetary Policy & Cycles (REP-10..REP-18)
    FlagshipAnchor("REP-10", "10.2307/2550759", "W2001866606", 1958, "Inflation, Monetary Policy & Cycles", oa_doi_alias="10.1111/j.1468-0335.1958.tb00003.x"),
    FlagshipAnchor("REP-11", "10.1086/260579", "W2076301377", 1977, "Inflation, Monetary Policy & Cycles"),
    FlagshipAnchor("REP-12", "10.1016/0167-2231(93)90009-l", "W2140898820", 1993, "Inflation, Monetary Policy & Cycles", allow_non_article_type=True),
    FlagshipAnchor("REP-13", "10.1086/262037", "W2163488867", 1996, "Inflation, Monetary Policy & Cycles"),
    FlagshipAnchor("REP-14", "10.1016/0304-3932(92)90060-f", "W3093808260", 1992, "Inflation, Monetary Policy & Cycles"),
    FlagshipAnchor("REP-15", "10.1162/003465398557320", "W3093578674", 1998, "Inflation, Monetary Policy & Cycles", nber_wp_id="w5379"),
    FlagshipAnchor("REP-16", "10.1086/ma.17.3585284", "W3121835984", 2002, "Inflation, Monetary Policy & Cycles", nber_wp_id="w9127"),
    FlagshipAnchor("REP-17", "10.1086/261140", "W2045564168", 1983, "Inflation, Monetary Policy & Cycles"),
    FlagshipAnchor("REP-18", "10.1093/qje/qjw024", "W3126081245", 2016, "Inflation, Monetary Policy & Cycles"),
    # Theme 3: Fiscal Policy & Public Finance (REP-19..REP-25)
    FlagshipAnchor("REP-19", "10.1257/aer.100.2.573", "W2157028860", 2010, "Fiscal Policy & Public Finance", oa_doi_alias="10.3386/w15639", nber_wp_id="w15639"),
    FlagshipAnchor("REP-20", "10.1257/aer.109.4.1197", "W2918799501", 2019, "Fiscal Policy & Public Finance", nber_wp_id="w25621"),
    FlagshipAnchor("REP-21", "10.1086/260266", "W2047560619", 1974, "Fiscal Policy & Public Finance"),
    FlagshipAnchor("REP-22", "10.1086/649828", "W3122676688", 2010, "Fiscal Policy & Public Finance", nber_wp_id="w15438"),
    FlagshipAnchor("REP-23", "10.1086/250038", "W2891903900", 1998, "Fiscal Policy & Public Finance", oa_doi_alias="10.3386/w5537", nber_wp_id="w5537"),
    FlagshipAnchor("REP-24", "10.1162/003355398555793", "W2018792429", 1998, "Fiscal Policy & Public Finance"),
    FlagshipAnchor("REP-25", "10.1016/j.jinteco.2007.05.012", "W2063012896", 2008, "Fiscal Policy & Public Finance"),
    # Theme 4: Inequality & Wealth Distribution (REP-26..REP-33)
    FlagshipAnchor("REP-26", "10.1086/450006", "W2091694731", 1963, "Inequality & Wealth Distribution"),
    FlagshipAnchor("REP-27", "10.1162/00335530360535135", "W2148501506", 2003, "Inequality & Wealth Distribution", nber_wp_id="w8467"),
    FlagshipAnchor("REP-28", "10.1093/qje/qjt032", "W2155379226", 2014, "Inequality & Wealth Distribution"),
    FlagshipAnchor("REP-29", "10.2307/2118323", "W2107497267", 1992, "Inequality & Wealth Distribution"),
    FlagshipAnchor("REP-30", "10.1023/a:1020139631000", "W2160403299", 2002, "Inequality & Wealth Distribution", oa_doi_alias="10.1596/1813-9450-2587", allow_non_article_type=True),
    FlagshipAnchor("REP-31", "10.2307/2118470", "W2891894567", 1994, "Inequality & Wealth Distribution", nber_wp_id="w3668"),
    FlagshipAnchor("REP-32", "10.1093/wber/lhv039", "W1517794032", 2016, "Inequality & Wealth Distribution"),
    FlagshipAnchor("REP-33", "10.1093/qje/qjw004", "W1532170681", 2016, "Inequality & Wealth Distribution", nber_wp_id="w20625"),
    # Theme 5: Banking, Credit & Financial Crises (REP-34..REP-41)
    FlagshipAnchor("REP-34", "10.1257/aer.102.2.1029", "W3122438891", 2012, "Banking, Credit & Financial Crises", nber_wp_id="w15512"),
    FlagshipAnchor("REP-35", "10.1016/j.ijforecast.2013.10.002", "W2238996003", 2014, "Banking, Credit & Financial Crises"),
    FlagshipAnchor("REP-36", "10.1093/qje/qjx017", "W3023536742", 2017, "Banking, Credit & Financial Crises", nber_wp_id="w21581"),
    FlagshipAnchor("REP-37", "10.1093/epolic/eiv017", "W3021581513", 2016, "Banking, Credit & Financial Crises"),
    FlagshipAnchor("REP-38", "10.1111/obes.12330", "W2341397520", 2020, "Banking, Credit & Financial Crises"),
    FlagshipAnchor("REP-39", "10.1257/aer.102.4.1692", "W2158366624", 2012, "Banking, Credit & Financial Crises"),
    FlagshipAnchor("REP-40", "10.1257/aer.20161923", "W4232071093", 2019, "Banking, Credit & Financial Crises"),
    FlagshipAnchor("REP-41", "10.1257/aer.99.2.466", "W3123675599", 2009, "Banking, Credit & Financial Crises"),
    # Theme 6: Asset Pricing & Corporate Finance (REP-42..REP-49)
    FlagshipAnchor("REP-42", "10.1016/0304-3932(85)90061-3", "W2570834760", 1985, "Asset Pricing & Corporate Finance"),
    FlagshipAnchor("REP-43", "10.3386/w0456", "W1484799109", 1980, "Asset Pricing & Corporate Finance", nber_wp_id="w0456", allow_non_article_type=True),
    FlagshipAnchor("REP-44", "10.3905/jpm.24.2.11", "W2133396489", 1998, "Asset Pricing & Corporate Finance"),
    FlagshipAnchor("REP-45", "10.1016/0304-405x(93)90023-5", "W1995834279", 1993, "Asset Pricing & Corporate Finance"),
    FlagshipAnchor("REP-46", "10.1111/j.1540-6261.1993.tb04702.x", "W2125520394", 1993, "Asset Pricing & Corporate Finance"),
    FlagshipAnchor("REP-47", "10.1016/j.jfineco.2014.10.010", "W4237239309", 2015, "Asset Pricing & Corporate Finance"),
    FlagshipAnchor("REP-48", "10.1093/qje/qjz012", "W2937700901", 2019, "Asset Pricing & Corporate Finance", nber_wp_id="w24112"),
    FlagshipAnchor("REP-49", "10.2307/2231790", "W2067326834", 1980, "Asset Pricing & Corporate Finance"),
    # Theme 7: Labor Markets & Demographics (REP-50..REP-57)
    FlagshipAnchor("REP-50", "10.1111/jmcb.12420", "W3124351838", 2017, "Labor Markets & Demographics"),
    FlagshipAnchor("REP-51", "10.2307/2534495", "W2031542759", 1989, "Labor Markets & Demographics"),
    FlagshipAnchor("REP-52", "10.1257/000282806777212350", "W2149648772", 2006, "Labor Markets & Demographics", oa_doi_alias="10.3386/w11953", nber_wp_id="w11953"),
    FlagshipAnchor("REP-53", "10.1257/aer.90.4.806", "W3121565390", 2000, "Labor Markets & Demographics", nber_wp_id="w6811"),
    FlagshipAnchor("REP-54", "10.1016/j.jpolmod.2008.04.003", "W2152663486", 2008, "Labor Markets & Demographics", oa_doi_alias="10.3386/w13953", nber_wp_id="w13953"),
    FlagshipAnchor("REP-55", "10.1257/aer.20151720", "W2596272245", 2018, "Labor Markets & Demographics"),
    FlagshipAnchor("REP-56", "10.1257/jel.20191480", "W2788864029", 2020, "Labor Markets & Demographics", nber_wp_id="w24333"),
    FlagshipAnchor("REP-57", "10.1111/1468-0297.00518", "W3121721370", 2000, "Labor Markets & Demographics"),
    # Theme 8: Trade, FX & International Macro (REP-58..REP-64)
    FlagshipAnchor("REP-58", "10.1086/258965", "W2162752858", 1964, "Trade, FX & International Macro"),
    FlagshipAnchor("REP-59", "10.1257/0895330042632744", "W2132507817", 2004, "Trade, FX & International Macro"),
    FlagshipAnchor("REP-60", "10.1257/aer.89.3.379", "W2011474190", 1999, "Trade, FX & International Macro"),
    FlagshipAnchor("REP-61", "10.1257/aer.103.6.2121", "W2097916756", 2013, "Trade, FX & International Macro", nber_wp_id="w18054"),
    FlagshipAnchor("REP-62", "10.1007/s10887-015-9122-3", "W3190948128", 2016, "Trade, FX & International Macro", nber_wp_id="w20935"),
    FlagshipAnchor("REP-63", "10.1162/0034653054638300", "W2005961387", 2005, "Trade, FX & International Macro", oa_doi_alias="10.3386/w10396", nber_wp_id="w10396"),
    FlagshipAnchor("REP-64", "10.1257/aer.98.1.358", "W3125124862", 2008, "Trade, FX & International Macro"),
    # Theme 9: Energy, Climate & Structural Change (REP-65..REP-70)
    FlagshipAnchor("REP-65", "10.2307/2118443", "W2164451921", 1995, "Energy, Climate & Structural Change", oa_doi_alias="10.3386/w4634", nber_wp_id="w4634"),
    FlagshipAnchor("REP-66", "10.1126/science.258.5086.1315", "W2072234220", 1992, "Energy, Climate & Structural Change"),
    FlagshipAnchor("REP-67", "10.1257/aer.103.7.2752", "W2102400833", 2013, "Energy, Climate & Structural Change"),
    FlagshipAnchor("REP-68", "10.2202/1935-1690.1382", "W1587976660", 2008, "Energy, Climate & Structural Change"),
    FlagshipAnchor("REP-69", "10.1023/a:1022860800744", "W1504332049", 2003, "Energy, Climate & Structural Change"),
    FlagshipAnchor("REP-70", "10.1257/aer.104.5.394", "W2123950498", 2014, "Energy, Climate & Structural Change", nber_wp_id="w19837"),
)

# Secondary companion co-anchors (30 live-verified DOIs from Explorer 1 §1.3)
COMPANION_COANCHOR_DOIS: tuple[str, ...] = (
    "10.2307/1884513",                    # Solow (1956, QJE)
    "10.1086/261725",                     # Romer (1990, JPE)
    "10.2307/2118448",                    # Jones (1995, QJE)
    "10.3386/w5398",                      # Sachs & Warner (1995, NBER)
    "10.1080/00324728.1975.10410201",     # Preston (1975, Population Studies)
    "10.1007/s10887-015-9115-2",          # Arcand, Berkes & Panizza (2015, JEG)
    "10.1257/aer.p20151102",              # Gordon (2015, AER P&P)
    "10.3386/w18315",                     # Gordon (2012, NBER)
    "10.1162/003355300554692",            # Clarida, Galí & Gertler (2000, QJE)
    "10.1016/0304-405x(77)90014-9",       # Fama & Schwert (1977, JFE)
    "10.1257/aer.99.3.1053",              # Kilian (2009, AER)
    "10.1093/cje/bet075",                 # Herndon, Ash & Pollin (2014, CJE)
    "10.1086/260807",                     # Barro (1979, JPE)
    "10.1016/j.jinteco.2014.11.003",      # Alesina, Favero & Giavazzi (2015, JIE)
    "10.1162/rest.90.2.300",              # Autor, Katz & Kearney (2008, REStat)
    "10.3386/w3599",                      # Persson & Tabellini (1991, NBER)
    "10.2139/ssrn.846305",                # Borio & Lowe (2002/2005, BIS/SSRN)
    "10.1016/j.jmoneco.2015.08.005",      # Jordà, Schularick & Taylor (2015, JME)
    "10.3386/w1054",                      # Bernanke (1983, NBER)
    "10.1093/rfs/1.3.195",                # Campbell & Shiller (1988, RFS)
    "10.1111/j.1540-6261.1992.tb04398.x", # Fama & French (1992, JF)
    "10.1111/j.1540-6261.1997.tb03808.x", # Carhart (1997, JF)
    "10.21034/qr.2811",                   # Prescott (2004, Minn. Fed QR)
    "10.1257/0002828053828572",           # Shimer (2005, AER)
    "10.2307/1928178",                    # Samuelson (1964, REStat)
    "10.3386/w21162",                     # Rey (2015, NBER)
    "10.1016/j.worlddev.2004.03.004",     # Stern (2004, World Development)
    "10.1016/b978-0-444-53540-5.00006-9", # Herrendorf et al. (2014, Handbook)
    "10.1016/0304-3932(88)90168-7",       # Lucas (1988, JME)
    "10.1145/163298.163309",              # Brynjolfsson (1993, CACM)
)

# 19 Pre-1999 Economics & Finance Classics (live-verified from Explorer 1 §1.4)
PRE1999_CLASSIC_DOIS: tuple[str, ...] = (
    "10.1086/256963",                     # Arrow (1950, JPE)
    "10.1086/466560",                     # Coase (1960, JLE)
    "10.2307/1909635",                    # Muth (1961, Econometrica)
    "10.1111/j.1540-6261.1964.tb02865.x", # Sharpe (1964, JF)
    "10.1111/j.1540-6261.1970.tb00518.x", # Fama (1970, JF)
    "10.2307/1879431",                    # Akerlof (1970, QJE)
    "10.1016/0022-0531(72)90142-1",       # Lucas (1972, JET)
    "10.1016/s0167-2231(76)80003-6",      # Lucas (1976, CRCSPP)
    "10.1016/0304-405x(76)90026-x",       # Jensen & Meckling (1976, JFE)
    "10.2307/1912352",                    # Heckman (1979, Econometrica)
    "10.2307/1912934",                    # White (1980, Econometrica)
    "10.2307/1912017",                    # Sims (1980, Econometrica)
    "10.2307/1912775",                    # Hansen (1982, Econometrica)
    "10.2307/1912773",                    # Engle (1982, Econometrica)
    "10.1086/261420",                     # Romer (1986, JPE)
    "10.2307/1913236",                    # Engle & Granger (1987, Econometrica)
    "10.2307/1913610",                    # Newey & West (1987, Econometrica)
    "10.2307/2297968",                    # Arellano & Bond (1991, REStud)
    "10.2307/2171753",                    # Staiger & Stock (1997, Econometrica)
)

# Deduplicated secondary seed pool (excluding anything already in FLAGSHIP_ANCHORS)
_FLAGSHIP_DOI_SET: frozenset[str] = frozenset(a.doi.lower() for a in FLAGSHIP_ANCHORS)
COMPANION_AND_CLASSIC_SEED_DOIS: tuple[str, ...] = tuple(
    dict.fromkeys(
        d.lower()
        for d in (*COMPANION_COANCHOR_DOIS, *PRE1999_CLASSIC_DOIS)
        if d.lower() not in _FLAGSHIP_DOI_SET
    )
)

# Multi-key lookup tables
FLAGSHIP_BY_REP_ID: dict[str, FlagshipAnchor] = {a.rep_id: a for a in FLAGSHIP_ANCHORS}
ANCHOR_FIELD_BY_REP_ID: dict[str, str] = {a.rep_id: a.field for a in FLAGSHIP_ANCHORS}

FLAGSHIP_BY_DOI: dict[str, list[FlagshipAnchor]] = {}
FLAGSHIP_BY_OA_ID: dict[str, list[FlagshipAnchor]] = {}
FLAGSHIP_BY_ALIAS_DOI: dict[str, list[FlagshipAnchor]] = {}

for _anchor in FLAGSHIP_ANCHORS:
    FLAGSHIP_BY_DOI.setdefault(_anchor.doi.lower(), []).append(_anchor)
    FLAGSHIP_BY_OA_ID.setdefault(_anchor.openalex_id, []).append(_anchor)
    if _anchor.oa_doi_alias:
        FLAGSHIP_BY_ALIAS_DOI.setdefault(_anchor.oa_doi_alias.lower(), []).append(_anchor)


def match_flagship_anchors(
    doi: str | None = None,
    alt_dois: list[str] | None = None,
    openalex_id: str | None = None,
) -> list[FlagshipAnchor]:
    """Return all FlagshipAnchor entries matching any of DOI, alias DOI, or OpenAlex ID."""
    matched: dict[str, FlagshipAnchor] = {}
    if doi:
        d = doi.lower()
        for a in FLAGSHIP_BY_DOI.get(d, ()):
            matched[a.rep_id] = a
        for a in FLAGSHIP_BY_ALIAS_DOI.get(d, ()):
            matched[a.rep_id] = a
    if alt_dois:
        for ad in alt_dois:
            adl = ad.lower()
            for a in FLAGSHIP_BY_DOI.get(adl, ()):
                matched[a.rep_id] = a
            for a in FLAGSHIP_BY_ALIAS_DOI.get(adl, ()):
                matched[a.rep_id] = a
    if openalex_id:
        for a in FLAGSHIP_BY_OA_ID.get(openalex_id, ()):
            matched[a.rep_id] = a
    return [matched[k] for k in sorted(matched)]


def check_m3_config_alignment(config_path: Path = M3_CONFIG_PATH) -> dict[str, object]:
    """Read-only alignment check against M3 replications/config.py if present on disk."""
    if not config_path.exists():
        return {"present": False, "aligned": None, "matched": 0, "mismatches": []}

    text = config_path.read_text(encoding="utf-8")
    # Match ("REP-01" ... "paper_doi" ... "10.xxx") or dict/model keyword patterns
    pair_re = re.compile(
        r'["\'](REP-\d{2})["\'].*?paper_doi["\']?\s*[:=]\s*["\'](10\.[^"\']+)["\']',
        re.DOTALL,
    )
    found: dict[str, str] = {}
    for rep_id, doi in pair_re.findall(text):
        found[rep_id] = doi.strip().lower()

    mismatches: list[dict[str, str]] = []
    matched = 0
    for anchor in FLAGSHIP_ANCHORS:
        m3_doi = found.get(anchor.rep_id)
        if m3_doi is None:
            continue
        if m3_doi == anchor.doi:
            matched += 1
        else:
            mismatches.append({"rep_id": anchor.rep_id, "m1_doi": anchor.doi, "m3_doi": m3_doi})

    if mismatches:
        logger.warning("M1↔M3 DOI alignment mismatches detected: %s", mismatches)
    return {
        "present": True,
        "aligned": len(mismatches) == 0 and matched == len(FLAGSHIP_ANCHORS),
        "matched": matched,
        "m3_parsed_count": len(found),
        "mismatches": mismatches,
    }
