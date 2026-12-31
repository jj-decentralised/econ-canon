"""Canonical configuration, journal ISSN registries, taxonomy & rate-limit settings for M1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------------------
# Filesystem paths (strictly inside econ-canon owned paths)
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
DATA_RAW_DIR = REPO_ROOT / "data" / "raw" / "corpus"
DATA_INTERMEDIATE_DIR = REPO_ROOT / "data" / "intermediate"

HTTP_CACHE_PATH = DATA_RAW_DIR / "http_cache.sqlite"
CORPUS_OUTPUT_PATH = DATA_INTERMEDIATE_DIR / "corpus_1000.json"
MANIFEST_OUTPUT_PATH = DATA_INTERMEDIATE_DIR / "corpus_manifest.json"
M3_CONFIG_PATH = REPO_ROOT / "pipeline" / "replications" / "src" / "replications" / "config.py"

# ---------------------------------------------------------------------------
# Pipeline & Polite API Metadata
# ---------------------------------------------------------------------------
PIPELINE_VERSION = "1.0.0"
SCHEMA_VERSION = "raw_corpus_paper_v1"
DEFAULT_REFERENCE_YEAR = 2026
MAILTO = "research@decentralised.co"
USER_AGENT = f"EconCanonCorpusPipeline/{PIPELINE_VERSION} (mailto:{MAILTO})"

CROSSREF_BASE_URL = "https://api.crossref.org"
OPENALEX_BASE_URL = "https://api.openalex.org"
REPEC_TOP_ITEMS_URL = "https://ideas.repec.org/top/top.item.nbcites.html"
REPEC_TOP_JOURNALS_URL = "https://ideas.repec.org/top/top.journals.simple.html"

# Rate limits & concurrency (conservative polite settings verified live)
CROSSREF_JOURNAL_RATE = 2.5       # req/s for /journals/{issn}/works
CROSSREF_JOURNAL_CONCURRENCY = 2
CROSSREF_BIB_RATE = 2.2           # req/s for /works?query.bibliographic=... & /works/{doi} (avoids polite-array 429 storms)
CROSSREF_BIB_CONCURRENCY = 2
OPENALEX_RATE = 6.0               # req/s for 0-credit single-entity /works/https://doi.org/{doi} (ceiling 10 req/s)
OPENALEX_CONCURRENCY = 6
REPEC_RATE = 1.0                  # req/s for IDEAS HTML pages
HTTP_TIMEOUT_SECONDS = 30.0

CROSSREF_SELECT_FIELDS = (
    "DOI,title,subtitle,author,issued,published-print,published-online,"
    "container-title,ISSN,type,is-referenced-by-count,references-count,"
    "abstract,link,relation,page,volume,issue,subject"
)

# ---------------------------------------------------------------------------
# 12-Bucket Canonical Field Taxonomy (9 M3 Themes + 3 Foundational Econ Fields)
# ---------------------------------------------------------------------------
FieldBucket = Literal[
    "Macroeconomic Growth & Institutions",
    "Inflation, Monetary Policy & Cycles",
    "Fiscal Policy & Public Finance",
    "Inequality & Wealth Distribution",
    "Banking, Credit & Financial Crises",
    "Asset Pricing & Corporate Finance",
    "Labor Markets & Demographics",
    "Trade, FX & International Macro",
    "Energy, Climate & Structural Change",
    "Econometrics & Methods",
    "Microeconomic Theory & Game Theory",
    "Industrial Organization & Behavioral",
]

FIELD_TAXONOMY: tuple[str, ...] = (
    "Macroeconomic Growth & Institutions",
    "Inflation, Monetary Policy & Cycles",
    "Fiscal Policy & Public Finance",
    "Inequality & Wealth Distribution",
    "Banking, Credit & Financial Crises",
    "Asset Pricing & Corporate Finance",
    "Labor Markets & Demographics",
    "Trade, FX & International Macro",
    "Energy, Climate & Structural Change",
    "Econometrics & Methods",
    "Microeconomic Theory & Game Theory",
    "Industrial Organization & Behavioral",
)

# ---------------------------------------------------------------------------
# 44 Verified Economics & Finance Journals (43 Core + 1 Multidisciplinary)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JournalSpec:
    abbr: str
    print_issn: str
    canonical_name: str
    alias_issns: tuple[str, ...]
    repec_series: tuple[str, ...]
    multidisciplinary: bool = False
    default_field: str | None = None


JOURNAL_SPECS: tuple[JournalSpec, ...] = (
    JournalSpec("AER", "0002-8282", "American Economic Review", ("1944-7981",), ("repec:aea:aecrev",)),
    JournalSpec("Econometrica", "0012-9682", "Econometrica", ("1468-0262",), ("repec:wly:emetrp", "repec:ecm:emetrp")),
    JournalSpec("JPE", "0022-3808", "Journal of Political Economy", ("1537-534X",), ("repec:ucp:jpolec",)),
    JournalSpec("QJE", "0033-5533", "Quarterly Journal of Economics", ("1531-4650",), ("repec:oup:qjecon",)),
    JournalSpec("REStud", "0034-6527", "Review of Economic Studies", ("1467-937X",), ("repec:oup:restud",)),
    JournalSpec("JF", "0022-1082", "Journal of Finance", ("1540-6261",), ("repec:bla:jfinan",), default_field="Asset Pricing & Corporate Finance"),
    JournalSpec("JFE", "0304-405X", "Journal of Financial Economics", ("1879-2774",), ("repec:eee:jfinec",), default_field="Asset Pricing & Corporate Finance"),
    JournalSpec("RFS", "0893-9454", "Review of Financial Studies", ("1465-7368",), ("repec:oup:rfinst",), default_field="Asset Pricing & Corporate Finance"),
    JournalSpec("JME", "0304-3932", "Journal of Monetary Economics", ("1873-1295",), ("repec:eee:moneco",), default_field="Inflation, Monetary Policy & Cycles"),
    JournalSpec("JPubE", "0047-2727", "Journal of Public Economics", ("1879-2316",), ("repec:eee:pubeco",), default_field="Fiscal Policy & Public Finance"),
    JournalSpec("REStat", "0034-6535", "Review of Economics and Statistics", ("1530-9142",), ("repec:tpr:restat",)),
    JournalSpec("JEL", "0022-0515", "Journal of Economic Literature", ("2328-8175",), ("repec:aea:jeclit",)),
    JournalSpec("JEP", "0895-3309", "Journal of Economic Perspectives", ("1944-7965",), ("repec:aea:jecper",)),
    JournalSpec("BPEA", "0007-2303", "Brookings Papers on Economic Activity", ("1533-4465",), ("repec:bin:bpeajo",)),
    JournalSpec("JoE", "0304-4076", "Journal of Econometrics", ("1872-6895",), ("repec:eee:econom",), default_field="Econometrics & Methods"),
    JournalSpec("EJ", "0013-0133", "Economic Journal", ("1468-0297",), ("repec:oup:econjl", "repec:ecj:econjl", "repec:wly:econjl")),
    JournalSpec("JIE", "0022-1996", "Journal of International Economics", ("1873-0353",), ("repec:eee:inecon",), default_field="Trade, FX & International Macro"),
    JournalSpec("JDE", "0304-3878", "Journal of Development Economics", ("1872-6089",), ("repec:eee:deveco",), default_field="Macroeconomic Growth & Institutions"),
    JournalSpec("JoLE", "0734-306X", "Journal of Labor Economics", ("1537-5307",), ("repec:ucp:jlabec",), default_field="Labor Markets & Demographics"),
    JournalSpec("JFQA", "0022-1090", "Journal of Financial and Quantitative Analysis", ("1756-6916",), ("repec:cup:jfinqa",), default_field="Asset Pricing & Corporate Finance"),
    JournalSpec("AEJ:Macro", "1945-7707", "American Economic Journal: Macroeconomics", ("1945-7715",), ("repec:aea:aejmac",), default_field="Inflation, Monetary Policy & Cycles"),
    JournalSpec("AEJ:Applied", "1945-7782", "American Economic Journal: Applied Economics", ("1945-7790",), ("repec:aea:aejapp",)),
    JournalSpec("AEJ:Policy", "1945-7731", "American Economic Journal: Economic Policy", ("1945-774X",), ("repec:aea:aejpol",), default_field="Fiscal Policy & Public Finance"),
    JournalSpec("AEJ:Micro", "1945-7669", "American Economic Journal: Microeconomics", ("1945-7685",), ("repec:aea:aejmic",), default_field="Microeconomic Theory & Game Theory"),
    JournalSpec("JMCB", "0022-2879", "Journal of Money, Credit and Banking", ("1538-4616",), ("repec:wly:jmoncb", "repec:mcb:jmoncb"), default_field="Inflation, Monetary Policy & Cycles"),
    JournalSpec("JBF", "0378-4266", "Journal of Banking & Finance", ("1872-6372",), ("repec:eee:jbfina",), default_field="Banking, Credit & Financial Crises"),
    JournalSpec("EER", "0014-2921", "European Economic Review", ("1873-572X",), ("repec:eee:eecrev",)),
    JournalSpec("JEEA", "1542-4766", "Journal of the European Economic Association", ("1542-4774",), ("repec:oup:jeurec", "repec:bla:jeurec", "repec:tpr:jeurec")),
    JournalSpec("JET", "0022-0531", "Journal of Economic Theory", ("1095-7235",), ("repec:eee:jetheo",), default_field="Microeconomic Theory & Game Theory"),
    JournalSpec("RAND", "0741-6261", "RAND Journal of Economics", ("1756-2171",), ("repec:bla:randje", "repec:rje:randje", "repec:rje:bellje"), default_field="Industrial Organization & Behavioral"),
    JournalSpec("JEG", "1381-4338", "Journal of Economic Growth", ("1573-7020",), ("repec:kap:jecgro",), default_field="Macroeconomic Growth & Institutions"),
    JournalSpec("RED", "1094-2025", "Review of Economic Dynamics", ("1096-6099",), ("repec:red:issued",), default_field="Inflation, Monetary Policy & Cycles"),
    JournalSpec("MgmtSci", "0025-1909", "Management Science", ("1526-5501",), ("repec:inm:ormnsc",), multidisciplinary=True),
    JournalSpec("IMFER", "2041-4161", "IMF Economic Review", ("2041-417X",), ("repec:pal:imfecr", "repec:pal:imfstp"), default_field="Trade, FX & International Macro"),
    JournalSpec("WBER", "0258-6770", "World Bank Economic Review", ("1564-698X",), ("repec:oup:wbecrv",), default_field="Macroeconomic Growth & Institutions"),
    JournalSpec("JAE", "0165-4101", "Journal of Accounting and Economics", ("1879-1980",), ("repec:eee:jaecon",), default_field="Asset Pricing & Corporate Finance"),
    JournalSpec("JAR", "0021-8456", "Journal of Accounting Research", ("1475-679X",), ("repec:bla:joares",), default_field="Asset Pricing & Corporate Finance"),
    JournalSpec("JEEM", "0095-0696", "Journal of Environmental Economics and Management", ("1096-0449",), ("repec:eee:jeeman",), default_field="Energy, Climate & Structural Change"),
    JournalSpec("JHE", "0167-6296", "Journal of Health Economics", ("1879-1646",), ("repec:eee:jhecon",), default_field="Industrial Organization & Behavioral"),
    JournalSpec("JUE", "0094-1190", "Journal of Urban Economics", ("1095-9068",), ("repec:eee:juecon",), default_field="Energy, Climate & Structural Change"),
    JournalSpec("JEBO", "0167-2681", "Journal of Economic Behavior & Organization", ("1879-1751",), ("repec:eee:jeborg",), default_field="Industrial Organization & Behavioral"),
    JournalSpec("Economica", "0013-0427", "Economica", ("1468-0335",), ("repec:bla:econom",)),
    JournalSpec("JLE", "0022-2186", "Journal of Law and Economics", ("1537-5366",), ("repec:ucp:jlawec",), default_field="Microeconomic Theory & Game Theory"),
    JournalSpec("CRCSPP", "0167-2231", "Carnegie-Rochester Conference Series on Public Policy", (), ("repec:eee:crcspp",), default_field="Inflation, Monetary Policy & Cycles"),
)

TOP_44_ISSNS_ORDERED: tuple[str, ...] = tuple(j.print_issn for j in JOURNAL_SPECS)
CORE_43_ISSNS: frozenset[str] = frozenset(j.print_issn for j in JOURNAL_SPECS if not j.multidisciplinary)
MULTIDISCIPLINARY_ISSNS: frozenset[str] = frozenset(j.print_issn for j in JOURNAL_SPECS if j.multidisciplinary)
TOP_44_ISSNS: frozenset[str] = CORE_43_ISSNS | MULTIDISCIPLINARY_ISSNS

CANONICAL_JOURNALS_BY_ISSN: dict[str, str] = {j.print_issn: j.canonical_name for j in JOURNAL_SPECS}
JOURNAL_DEFAULT_FIELD_BY_ISSN: dict[str, str] = {
    j.print_issn: j.default_field for j in JOURNAL_SPECS if j.default_field is not None
}

ISSN_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _spec in JOURNAL_SPECS:
    ISSN_ALIAS_TO_CANONICAL[_spec.print_issn.upper()] = _spec.print_issn
    for _alias in _spec.alias_issns:
        ISSN_ALIAS_TO_CANONICAL[_alias.upper()] = _spec.print_issn

# Historical predecessor ISSNs whose RePEc IF maps to successor journal without rewriting name
PREDECESSOR_ISSN_TO_IF_ISSN: dict[str, str] = {
    "0005-8556": "0741-6261",  # Bell Journal of Economics and Management Science -> RAND
    "0361-915X": "0741-6261",  # Bell Journal of Economics -> RAND
    "0020-8027": "2041-4161",  # IMF Staff Papers -> IMF Economic Review
    "1020-7635": "2041-4161",  # IMF Staff Papers -> IMF Economic Review
}

REPEC_SERIES_TO_CANONICAL_ISSN: dict[str, str] = {}
for _spec in JOURNAL_SPECS:
    for _series in _spec.repec_series:
        REPEC_SERIES_TO_CANONICAL_ISSN[_series.lower()] = _spec.print_issn

TOP_44_REPEC_SERIES: frozenset[str] = frozenset(REPEC_SERIES_TO_CANONICAL_ISSN.keys())

# Reprint / translation / archive series deprioritized when unwrapping IDEAS clusters
REPRINT_SERIES: frozenset[str] = frozenset({
    "repec:ris:apltrx",  # Russian translation series (Applied Econometrics / Quantile)
    "repec:fgv:eaerae",  # Brazilian RAE reprint
    "repec:cla:levarc",  # Levine's Working Paper Archive
    "repec:wsi:wschap",  # World Scientific Chapters
    "repec:pal:palchp",  # Palgrave Chapters
    "repec:elg:eechap",  # Elgar Chapters
})

# Software/code journals hard-excluded from non-Core-43 spillover
SOFTWARE_REPEC_SERIES: frozenset[str] = frozenset({
    "repec:tsj:stataj",  # The Stata Journal
    "repec:jss:jstsof",  # Journal of Statistical Software
    "repec:boc:bocode",  # Statistical Software Components
})

SOFTWARE_JOURNAL_ISSNS: frozenset[str] = frozenset({
    "1536-867X",  # The Stata Journal (print)
    "1536-8734",  # The Stata Journal (electronic)
    "1548-7660",  # Journal of Statistical Software
})

# Working-paper / preprint / translation DOI prefixes deprioritized vs peer-reviewed journal DOIs
WORKING_PAPER_DOI_PREFIXES: tuple[str, ...] = (
    "10.3386/",       # NBER Working Papers
    "10.2139/ssrn.",  # SSRN
    "10.1596/",       # World Bank Policy Research Working Papers
    "10.32609/",      # Russian Voprosy Ekonomiki translations
    "10.48550/",      # arXiv
    "10.5089/",       # IMF Working Papers
    "10.21034/sr.",   # Minneapolis Fed Staff Reports
)

# Validated OpenAlex Economics & Finance field URI
OPENALEX_ECON_FIELD_ID = "https://openalex.org/fields/20"
ALLOWED_SOURCES_MATCHED: frozenset[str] = frozenset({
    "anchor",
    "crossref",
    "nber",
    "openalex",
    "repec",
})
