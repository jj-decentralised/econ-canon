"""Deterministic study breakdown engine: abstract hygiene, study_type, identification, data_era, claims & variables."""

from __future__ import annotations

import re

from models import IdentificationStrategy, RawCorpusPaper, StudyBreakdown, StudyType

PURE_ECONOMETRICS_JOURNALS: frozenset[str] = frozenset(
    {
        "Journal of Econometrics",
        "Journal of Applied Econometrics",
        "Econometric Theory",
        "Econometric Reviews",
        "Journal of Business & Economic Statistics",
        "The Econometrics Journal",
        "Journal of Time Series Analysis",
        "Journal of Financial Econometrics",
    }
)
PURE_SURVEY_JOURNALS: frozenset[str] = frozenset(
    {
        "Journal of Economic Literature",
        "Journal of Economic Surveys",
        "Annual Review of Economics",
        "Annual Review of Financial Economics",
    }
)
PURE_THEORY_JOURNALS: frozenset[str] = frozenset(
    {
        "Journal of Economic Theory",
        "Games and Economic Behavior",
        "Journal of Mathematical Economics",
        "Theoretical Economics",
    }
)
PURE_THEORY_TOPICS: frozenset[str] = frozenset(
    {
        "Game Theory and Applications",
        "Auction Theory and Applications",
        "Game Theory and Voting Systems",
        "Evolutionary Game Theory and Cooperation",
        "Stochastic processes and financial applications",
    }
)
_KNOWN_LEADING_ACRONYMS: frozenset[str] = frozenset(
    {
        "US",
        "UK",
        "EU",
        "GDP",
        "GNP",
        "OECD",
        "IMF",
        "BIS",
        "FED",
        "CAPM",
        "VAR",
        "GMM",
        "OLS",
        "IV",
        "RDD",
        "RCT",
        "CEO",
        "IPO",
        "IT",
        "AI",
        "R&D",
        "S&P",
        "NYSE",
        "CRSP",
        "NASDAQ",
        "NBER",
        "CPI",
        "PPI",
        "TFP",
        "FX",
        "PPP",
        "UI",
        "DI",
        "ECB",
        "WTO",
        "FDI",
        "ICT",
        "ARCH",
        "GARCH",
        "DSGE",
        "SVAR",
        "TWFE",
        "CFO",
        "LDC",
        "ERC",
        "COVID",
        "ESG",
        "CSR",
        "SEC",
        "SOX",
        "FDA",
        "EPA",
        "PSID",
        "CPS",
        "NLSY",
        "UN",
        "WHO",
        "ILO",
    }
)

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_TOC_PATTERN_RE = re.compile(r"(?:,\s*\d{2,4}\.?\s*\u2014|[?]\s*\d{2,4}\.?\s*\u2014)")
_CHAPTER_TOC_RE = re.compile(r"^This\s+chapter\s+contains\s+section(?:s)?\s+titled\s*:", re.I)
_LEADING_OCR_GLYPH_RE = re.compile(r"^[^\x00-\x7F]{1,2}\.\s+")
_SELF_CITE_HEADER_RE = re.compile(
    r"^[A-Z][^()]{5,140}\(\d{4}\)\s+[^.]+\.\s*[A-Za-z &]+?\s+\d{1,3},\s*\d{1,4}[–-]\d{1,4}\.\s*"
)
_SELF_CITE_HEADER_ALT_RE = re.compile(
    r"^[A-Z][^()]{5,120}\(\d{4}\)\s+[^.]+\d{2,4}[–-]\d{2,4}\.\s*"
)
_LEADING_LOWERCASE_FRAG_RE = re.compile(r"^[a-z]{2,}\s+[^.!?]*[.!?]\s+(?=[A-Z])")
_SPACED_OCR_GARBAGE_RE = re.compile(r"(?:\b[A-Za-z]\s+){4,}[A-Za-z]\b")
_BILINGUAL_TAIL_RE = re.compile(
    r"\s+(?:En\s+los\s+Pa[ií]ses|Dans\s+cet\s+article|In\s+diesem\s+Beitrag|"
    r"Resumen\s*:|R[eé]sum[eé]\s*:|Zusammenfassung\s*:)"
)
_JEL_TAIL_RE = re.compile(
    r"\s*(?:\(?\s*JEL(?:\s+Classification)?[^)]*\)?\.?\s*|\(\s*From\s+Ebsco\s*\)\.?)\s*$",
    re.I,
)
_PREPRINT_DATE_HEADER_RE = re.compile(
    r"^(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?:\d{1,2},?\s+)?(?:19|20)\d{2}\s+"
    r"(?:Forthcoming,?\s+"
    r"(?:[A-Z][a-zA-Z&-]+,?\s+(?:(?:of|and|the|in|on|for)\s+)*){1,7}"
    r"(?=[A-Z][a-zA-Z-]*\s+(?!(?:of|and|the|in|on|for)\s+[A-Z])[a-z]))?"
)
_ALL_CAPS_OPEN_RE = re.compile(
    r"^([A-Z]{1,15}(?:(?:,\s+|\s+)[A-Z]{1,15}){1,8},?)(?=\s+(?:[A-Za-z][a-z]|[A-Z]\.|\d))"
)
_SINGLE_ALL_CAPS_LEAD_RE = re.compile(r"^([A-Z]{2,})(?=\s+[a-zA-Z0-9])")
_TERMINAL_PUNCT_RE = re.compile(r"(?:[.!?]|\u2026|[.!?][\"'\u201d\u2019)\]])$")
_OCR_CORRUPTED_SENT_RE = re.compile(r"~|[A-Za-z]{2}\?\s+[a-z]")
_TRAILING_LIST_ENUM_RE = re.compile(r"\s*\((?:\d+|[a-z]|[ivx]+)\)\s*$", re.I)

_SURVEY_TITLE_RE = re.compile(
    r"(?:^anomalies\s*:|"
    r"\bnobel\s+lecture\b|"
    r"\b(?:a\s+)?(?:critical\s+|literature\s+|brief\s+|selective\s+)?(?:survey|review|overview|retrospective|reappraisal)\s+(?:of|on)\b|"
    r"\b(?:a\s+)?(?:critical\s+|literature\s+)?(?:survey|review|overview|retrospective|reappraisal)\s*$|"
    r"\bstate\s+of\s+the\s+art\b|"
    r"\bwhat\s+have\s+we\s+learned\b|"
    r"\b(?:twenty|thirty|forty|fifty)\s+years\s+(?:of|later|after)\b|"
    r"\buser'?s?\s+guide\b)",
    re.I,
)
_SURVEY_ABSTRACT_OPEN_RE = re.compile(
    r"^(?:this\s+(?:paper|article|essay)\s+(?:surveys|reviews|summarizes|synthesizes)|"
    r"we\s+(?:survey|review)\s+the\s+literature|"
    r"[^.!?]{0,120}\bnobel\s+(?:committee|lecture|prize)\b)",
    re.I,
)

_ECONOMETRIC_METHOD_RE = re.compile(
    r"\b(?:cointegrat\w*|garch\b|arch\b|gmm\b|method\s+of\s+moments|"
    r"unit[\s-]root|heteroskedastic\w*|heteroscedastic\w*|bounds\s+testing|"
    r"impulse\s+response|nonparametric\s+(?:tests?|method|estimat\w*)|"
    r"panel\s+data\s+models?|twfe\b|staggered\s+treatment|"
    r"asymptotic\s+(?:distribution|properties|theory|equivalence)|"
    r"monte\s+carlo\s+(?:study|simulations?)|estimators?|"
    r"instrumental\s+variables?\s+(?:estimation|regression|inference|with\s+weak)|"
    r"weak\s+instruments?|bootstrap|autocorrelation\s+consistent|"
    r"covariance\s+matrix|parameter\s+instability|structural\s+breaks?|lag\s+selection|"
    r"long[\s-]memory|fractional\s+differencing|fractionally\s+differenced|"
    r"quantile\s+regressions?|specification\s+tests?|cross-spectral|"
    r"band-?pass|stochastic\s+frontier|variance\s+decompositions?|"
    r"econometric\s+(?:analysis|models?|methods?|theory|inference|evaluation|policy)|"
    r"maximum\s+likelihood\s+estimation)\b",
    re.I,
)
_ECONOMETRIC_TITLE_RE = re.compile(
    r"\b(?:cointegrat\w*|garch\b|arch\b|gmm\b|method\s+of\s+moments|"
    r"unit[\s-]root|heteroskedastic\w*|heteroscedastic\w*|bounds\s+testing|"
    r"impulse\s+response|nonparametric\s+(?:tests?|method|estimat\w*)|"
    r"panel\s+data\s+models?|twfe\b|asymptotic|"
    r"estimators?|instrumental\s+variables?\s+(?:estimation|regression|inference|with\s+weak)|"
    r"weak\s+instruments?|bootstrap|autocorrelation\s+consistent|"
    r"covariance\s+matrix|parameter\s+instability|lag\s+selection|"
    r"long[\s-]memory|fractional\s+differencing|quantile\s+regressions?|"
    r"specification\s+tests?|cross-spectral|band-?pass|"
    r"stochastic\s+frontier|variance\s+decompositions?|"
    r"econometric\s+(?:models?|methods?|theory|inference|evaluation|policy)|"
    r"maximum\s+likelihood\s+estimation)\b",
    re.I,
)
_ECONOMETRIC_ABSTRACT_OPEN_RE = re.compile(
    r"^[^.!?]{0,120}\beconometric\s+(?:analysis|methods?|theory|inference|models?)\b",
    re.I,
)
_EMPIRICAL_PANEL_MICRO_RE = re.compile(
    r"\b(?:evidence\s+from|matched\s+panel\s+data|student\s+(?:achievement|performance)|"
    r"commuting\s+zones?|local\s+labor\s+markets?|"
    r"firm-level|bank-level|household\s+survey|microdata|million\s+observations|"
    r"nuts\s*3)\b",
    re.I,
)

_EXPERIMENTAL_EMPIRICAL_RE = re.compile(
    r"\b(?:laboratory\s+(?:experiments?|payoffs?)|field\s+experiments?|randomized\s+controlled\s+trials?|"
    r"randomized\s+experiments?|ultimatum\s+(?:game|bargaining)|dictator\s+game|trust\s+game|"
    r"public\s+goods\s+(?:games?|experiments?)|prospect\s+theory|"
    r"experimental\s+(?:tests?|analysis|evidence|investigation|study|economics)|"
    r"behavioral\s+(?:experiments?|economics)|lottery\s+choices?|"
    r"conditionally\s+cooperative|random\s+assignment\s+of)\b",
    re.I,
)

_THEORY_TITLE_RE = re.compile(
    r"\b(?:(?:pure\s+|general\s+|economic\s+|positive\s+|unified\s+)?theory\s+(?:of|on)\b|"
    r"(?:consumer|pricing|agency|game|auction|contract|growth|utility|regret|anticipated)\s+theory\b|"
    r"theoretical\s+(?:framework|model|analysis|notes?|foundations?)|"
    r"(?:a|the)\s+(?:simple|dynamic|general|equilibrium|economic|behavioral|stylized|intertemporal|strategic|parsimonious)\s+model\b|"
    r"(?:a|the)\s+model\s+of\b|"
    r"equilibrium\s+(?:characterization|model|pricing|analysis|approach|points?)|"
    r"general\s+equilibrium|"
    r"optimal\s+(?:taxation|monetary|contracts?|growth|control|portfolio|capital\s+structure|financing|commitment)|"
    r"optimum\s+(?:consumption|labor|taxation|quantity)|"
    r"option\s+pricing|pricing\s+of\s+options|risk\s+structure|"
    r"valuation\s+of\s+options|contingent\s+claims|portfolio\s+selection|continuous-time|"
    r"martingales?\s+and\s+arbitrage|folk\s+theorem|nash\s+equilibrium|bargaining\s+problem|"
    r"social\s+choice|mechanism\s+design|moral\s+hazard|adverse\s+selection|principal-agent|"
    r"asymmetric\s+information|informational\s+asymmetr\w*|incomplete\s+contracts|"
    r"delegated\s+monitoring|strategic\s+information|signall?ing|agency\s+costs?|"
    r"monopolistic\s+competition|bank\s+runs?|rational\s+expectations|"
    r"staggered\s+(?:prices?|contracts?)|dynamic\s+inconsistency|endogenous\s+growth|"
    r"increasing\s+returns|utility\s+(?:maximization|analysis)|expected\s+utility|"
    r"bounded\s+rationality|reference-dependent|impure\s+altruism|axiomatic|axioms?|axiomes?|"
    r"measurement\s+of\s+(?:risk|inequality)|limits\s+of\s+arbitrage|exhaustible\s+resources|"
    r"safety\s+first|collective\s+action)\b",
    re.I,
)
_THEORY_ABSTRACT_OPEN_RE = re.compile(
    r"^(?:(?:this|the)\s+(?:paper|article)\s+(?:develops|presents|builds|formulates|proposes|analyzes|constructs|introduces)\s+"
    r"(?:a\s+)?(?:unifying\s+|simple\s+|parsimonious\s+|stylized\s+)?"
    r"(?:theory\b|theoretical\s+|dynamic\s+|general\s+equilibrium\s+|game-theoretic\s+|equilibrium\s+|simple\s+|intertemporal\s+|continuous-time\s+|sequential\s+|symmetric\s+information\s+)(?:\w+\s+)?(?:model|framework|theory|of\b)|"
    r"(?:we|i)\s+(?:develop|present|build|construct|formulate|analyze|consider)\s+"
    r"(?:a\s+)?(?:unifying\s+|simple\s+|parsimonious\s+|stylized\s+)?"
    r"(?:theory\b|theoretical\s+|dynamic\s+|general\s+equilibrium\s+|game-theoretic\s+|equilibrium\s+|simple\s+|intertemporal\s+|continuous-time\s+|sequential\s+|symmetric\s+information\s+)(?:\w+\s+)?(?:model|framework|theory|of\b)|"
    r"(?:an?\s+)?(?:intertemporal|dynamic|continuous-time|equilibrium|general\s+equilibrium|game-theoretic)\s+model\b|"
    r"growth\s+in\s+this\s+model\b|"
    r"this\s+paper\s+concerns\s+utility\s+functions\b)",
    re.I,
)
_THEORY_ABSTRACT_CONCEPT_RE = re.compile(
    r"\b(?:overlapping[\s-]generations\s+model|bayesian\s+nash\s+equilibri(?:um|a)|"
    r"perfect\s+foresight\s+path|equivalent\s+martingale\s+measure|"
    r"profit[\s-]maximizing\s+agents?|increasing\s+returns-to-scale)\b",
    re.I,
)
_THEORY_ABSTRACT_PURE_MODEL_RE = re.compile(
    r"\b(?:this\s+(?:paper|article|study)|we|i)\s+"
    r"(?:develop|build|present|propose|construct|formulate|study|examine)s?\s+"
    r"(?:a|an)\s+(?:[a-z-]+\s+){0,4}model\b",
    re.I,
)
_ABSTRACT_EMPIRICAL_GUARD_RE = re.compile(
    r"\b(?:data|dataset|empirical\w*|estimat\w*|regress\w*|econometric\w*|"
    r"sample\s+of|panel\s+of|observations?|"
    r"observed\s+(?:data|returns?|prices?|wages?|fluctuations?|inertia|persistence|volatility|dynamics)|"
    r"calibrat\w*|simulat\w*\s+against|survey|experiment\w*|"
    r"test(?:s|ed|ing)?\s+(?:the\s+)?(?:model|hypothesis|predictions?)|"
    r"u\.s\.\s+economy|postwar|historical\s+data|time[\s-]series|"
    r"cross-section(?:al)?\s+(?:data|evidence)|evidence\s+from|actual\s+\w+\s+data)\b",
    re.I,
)

_EMPIRICAL_TITLE_SIGNAL_RE = re.compile(
    r"(?:^estimating\b|"
    r"\bempirical\s+(?:evidence|tests?|analysis|investigation|study|performance|findings|models?)\b|"
    r"\bevidence\s+from\b|\bsome\s+evidence\b|\bnew\s+evidence\b|"
    r"\b(?:an\s+)?estimated\s+(?:[a-z-]+\s+){0,5}model\b|"
    r"\btheory\s+and\s+evidence\b|\btheory\s+and\s+empirical\b)",
    re.I,
)
_EMPIRICAL_DATA_SIGNAL_RE = re.compile(
    r"\b(?:we\s+(?:estimate|document\s+using|find\s+using|test\s+using|use\s+(?:data|a\s+panel|microdata|a\s+sample|firm-level|household|census|matched\s+panel))|"
    r"this\s+(?:paper|article|study)\s+(?:estimates?|examines?\s+empirical|provides?\s+empirical\s+evidence)|"
    r"we\s+(?:present|provide|report)\s+(?:new\s+)?empirical\s+evidence|"
    r"(?:is|are)\s+(?:estimated|fitted)\s+(?:for|using|on|from|to)\b|"
    r"using\s+(?:data\s+from|a\s+panel\s+of|u\.s\.\s+data|us\s+data|firm-level|bank-level|plant-level|household\s+survey|census|matched\s+panel|administrative\s+data|microdata|aggregate\s+\w+\s+data)|"
    r"variation\s+in\s+(?:bill|bond|stock|asset|equity)\s+(?:yields?|returns?)|"
    r"panel\s+of\s+\d+|sample\s+of\s+\d+|\d+\s+countries|time[\s-]series\s+data|cross-sectional\s+data|matched\s+panel\s+data|"
    r"nyse|amex|crsp|compustat|penn\s+world\s+table|cps\b|psid\b|nlsy\b|imf\s+data)\b",
    re.I,
)

_CORP_FIN_RE = re.compile(
    r"\b(?:corporate\s+(?:governance|financ\w*|investment|debt|disclosure|borrowing|control|cash|social)|"
    r"corporations?|capital\s+structure|dividend\s+(?:policy|payout|payments?)|payout\s+policy|cash\s+flow|"
    r"ceo\b|executive\s+compensation|mergers?\s+and\s+acquisitions?|initial\s+public\s+offerings?|ipo\b|"
    r"earnings\s+management|bankruptcy\s+prediction|corporate\s+bankruptcy|investor\s+protection|"
    r"ownership\s+(?:structure|and\s+control)|shareholders?\s+and\s+creditors?|board\s+of\s+directors|"
    r"venture\s+capital|private\s+equity|trade\s+credit|debt\s+covenants?|financing\s+constraints)\b",
    re.I,
)
_ASSET_PRICING_TITLE_RE = re.compile(
    r"\b(?:stock\s+returns?|expected\s+returns?|asset\s+pricing|risk\s+factors?|"
    r"momentum|equity\s+premium|term\s+structure|volatility|mutual\s+fund|hedge\s+fund|"
    r"bond\s+returns?|option\s+pricing|market\s+efficiency|idiosyncratic\s+volatility|"
    r"contrarian|stock\s+prices?|discount\s+factors?)\b",
    re.I,
)

_MICRO_UNIT_RE = re.compile(
    r"\b(?:commuting\s+zones?|local\s+labor\s+markets?|firm-level|plant-level|bank-level|"
    r"data\s+on\s+(?:u\.s\.\s+|us\s+)?banks|million\s+observations|nuts\s*3|microdata|workers?\b|households?\b|patents?\b|"
    r"schools?\b|teachers?\b|students?\b|hospitals?\b|counties\b|municipalit\w*|"
    r"establishments?\b|individuals?\b|consumers?\b|audit\s+study|resumes?\b|"
    r"villages?\b|districts?\b|cities\b|zip\s+codes?|census\s+tracts?|deworming)\b",
    re.I,
)
_CROSS_COUNTRY_RE = re.compile(
    r"\b(?:cross-country|\d+\s+(?:countries|economies|nations)|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:-[a-z]+)?\s+(?:countries|economies|nations)|"
    r"oecd\s+(?:countries|economies|nations)|penn\s+world\s+table|maddison|"
    r"worldwide|advanced\s+economies|developing\s+countries|"
    r"international\s+(?:evidence|comparison|panel|variation)|global\s+sample)\b",
    re.I,
)
_TIME_SERIES_MACRO_RE = re.compile(
    r"\b(?:phillips\s+curve|taylor\s+rule|okun|beveridge\s+curve|business\s+cycles?|"
    r"monetary\s+policy|inflation\s+dynamics|public\s+debt|top\s+income|labor\s+share|"
    r"aggregate\s+production|yield\s+curve|recession\s+probabilit|"
    r"great\s+moderation|policy\s+uncertainty|credit\s+booms?|"
    r"secular\s+stagnation|productivity\s+slowdown|exchange\s+rate\s+puzzles?)\b",
    re.I,
)

# Identification strategy regexes (strict priority order)
_ID_RCT_RE = re.compile(
    r"\b(?:randomized\s+(?:controlled\s+)?(?:trial|experiment|evaluation)|"
    r"random\s+assignment|randomly\s+assigned|field\s+experiment|laboratory\s+experiment|"
    r"experimental\s+evidence)\b",
    re.I,
)
_ID_RDD_RE = re.compile(
    r"\b(?:regression\s+discontinuity|sharp\s+discontinuity|fuzzy\s+discontinuity|"
    r"cutoff\s+threshold|running\s+variable)\b",
    re.I,
)
_ID_IV_RE = re.compile(
    r"\b(?:instrumental\s+variables?|two-stage\s+least\s+squares|2sls\b|iv\s+estimat\w*|"
    r"exogenous\s+instrument|shift-share|bartik|settler\s+mortality|geographic\s+component\s+of\s+trade|"
    r"quasi-experiment\w*|natural\s+experiment)\b",
    re.I,
)
_ID_DID_RE = re.compile(
    r"\b(?:difference[s]?-in-difference[s]?|diff-in-diff|two-way\s+fixed\s+effects|"
    r"fixed\s+effects\s+(?:panel|model|regression|specification)|panel\s+fixed\s+effects|"
    r"event\s+study|synthetic\s+control|country\s+fixed\s+effects|state\s+fixed\s+effects|"
    r"firm\s+fixed\s+effects)\b",
    re.I,
)
_ID_STRUCTURAL_RE = re.compile(
    r"\b(?:dsge\b|dynamic\s+stochastic\s+general\s+equilibrium|structural\s+(?:model|estimation)|"
    r"calibrat\w*\s+(?:model|general\s+equilibrium|economy)|quantitative\s+general\s+equilibrium|"
    r"simulated\s+method\s+of\s+moments|discrete\s+choice\s+model)\b",
    re.I,
)
_ID_VAR_TS_RE = re.compile(
    r"\b(?:vector\s+autoregress\w*|\bs?var\b|local\s+projections?|granger\s+causal\w*|"
    r"time[- ]series\s+(?:analysis|regression|evidence|data|model)|cointegrat\w*|"
    r"impulse\s+response|error\s+correction\s+model|kalman\s+filter|spectral\s+analysis)\b",
    re.I,
)
_ID_CROSS_FACTOR_RE = re.compile(
    r"\b(?:cross-section(?:al)?\s+(?:regression|evidence|analysis|study|returns?)|"
    r"factor\s+(?:model|regression|pricing)|fama-macbeth|portfolio\s+sort|"
    r"book-to-market|expected\s+stock\s+returns?|"
    r"three-factor|five-factor|time-series\s+regressions?\s+of\s+returns|"
    r"cross-country\s+(?:regression|growth|evidence))\b",
    re.I,
)

# Data era extraction regexes
_YEAR_RANGE_RE = re.compile(
    r"(?<!\d)((?:17|18|19|20)\d{2})\s*(?:[\u2013\u2014\-]|to|through)\s*((?:17|18|19|20)\d{2})(?!\d)",
    re.I,
)
_BIO_LIFESPAN_PREFIX_RE = re.compile(r"[A-Z][a-z]{1,24}\s+\($")
_PAGE_VOL_PREFIX_RE = re.compile(r"(?:pp\.|pages?|vol\.|volume|issue|no\.|isbn|issn)\s*$", re.I)

# Abbreviation-safe sentence splitter
_ABBREV_TOKEN_RE = re.compile(
    r"\b(?:U\.S|U\.K|E\.U|e\.g|i\.e|vs|et\s+al|Fig|Figs|Eq|Eqs|No|Nos|Dr|Mr|Mrs|Ms|Prof|Jr|Sr|"
    r"Vol|Rev|Ch|Sec|App|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|[A-Z])\."
)
_BOILERPLATE_SENT_RE = re.compile(
    r"\b(?:copyright|all\s+rights\s+reserved|keywords?\s*:|we\s+thank|acknowledgements?|"
    r"nobel\s+committee|published\s+by|oxford\s+university\s+press|elsevier|wiley|"
    r"american\s+economic\s+association\s+\d{4})\b",
    re.I,
)
_FINDING_PHRASE_RE = re.compile(
    r"\b(?:main\s+findings?|we\s+find|we\s+show|we\s+demonstrate|we\s+document|"
    r"results?\s+(?:show|indicate|suggest|demonstrate|reveal)|evidence\s+(?:shows|indicates|suggests)|"
    r"i\s+(?:find|show|demonstrate))\b",
    re.I,
)
_CONTRIBUTION_PHRASE_RE = re.compile(
    r"\b(?:this\s+(?:paper|article|study)\s+(?:shows|develops|presents|examines|estimates|"
    r"investigates|analyzes|proposes|introduces|tests|provides|studies)|"
    r"our\s+(?:estimates?|model|results?|analysis|framework))\b",
    re.I,
)
_DANGLING_TAIL_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "according",
        "across",
        "after",
        "against",
        "allowing",
        "also",
        "among",
        "an",
        "and",
        "another",
        "any",
        "are",
        "around",
        "as",
        "associated",
        "at",
        "based",
        "be",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "close",
        "conditional",
        "could",
        "did",
        "do",
        "does",
        "due",
        "during",
        "each",
        "either",
        "even",
        "every",
        "excluding",
        "few",
        "following",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "hence",
        "her",
        "him",
        "how",
        "if",
        "in",
        "including",
        "into",
        "is",
        "it",
        "its",
        "just",
        "less",
        "many",
        "may",
        "might",
        "more",
        "most",
        "much",
        "must",
        "my",
        "neither",
        "not",
        "of",
        "on",
        "only",
        "or",
        "other",
        "our",
        "over",
        "relative",
        "several",
        "shall",
        "she",
        "should",
        "some",
        "still",
        "subject",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "this",
        "those",
        "through",
        "throughout",
        "thus",
        "to",
        "toward",
        "towards",
        "under",
        "us",
        "using",
        "various",
        "very",
        "via",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "your",
    }
)

# 35 curated economics & finance concept patterns for key_variables
_KEY_VARIABLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Real GDP Growth", re.compile(r"\b(?:gdp\s+growth|economic\s+growth|real\s+output\s+growth|output\s+per\s+capita)\b", re.I)),
    ("Total Factor Productivity", re.compile(r"\b(?:total\s+factor\s+productivity|\btfp\b|technical\s+change|technological\s+change|productivity\s+growth)\b", re.I)),
    ("Inflation", re.compile(r"\b(?:inflation|price\s+level|consumer\s+prices?|cpi\b|price\s+stability)\b", re.I)),
    ("Unemployment Rate", re.compile(r"\b(?:unemployment|joblessness|phillips\s+curve|natural\s+rate)\b", re.I)),
    ("Interest Rates", re.compile(r"\b(?:interest\s+rates?|federal\s+funds|policy\s+rate|term\s+structure|yield\s+curve|nominal\s+rates?)\b", re.I)),
    ("Monetary Policy", re.compile(r"\b(?:monetary\s+policy|central\s+bank|money\s+supply|taylor\s+rule|quantitative\s+easing)\b", re.I)),
    ("Public Debt & Fiscal Policy", re.compile(r"\b(?:public\s+debt|government\s+debt|sovereign\s+debt|fiscal\s+policy|budget\s+deficit|government\s+spending|taxation)\b", re.I)),
    ("Expected Stock Returns", re.compile(r"\b(?:stock\s+returns?|expected\s+returns?|equity\s+premium|excess\s+returns?)\b", re.I)),
    ("Asset Pricing Factors", re.compile(r"\b(?:book-to-market|size\s+effect|momentum|value\s+premium|risk\s+factors?|capm\b|beta\b)\b", re.I)),
    ("Market Volatility & Risk", re.compile(r"\b(?:volatility|systemic\s+risk|tail\s+risk|option\s+pricing|asset\s+price\s+bubbles?|risk\s+aversion)\b", re.I)),
    ("Corporate Governance & Agency", re.compile(r"\b(?:corporate\s+governance|agency\s+costs?|investor\s+protection|ownership\s+structure|board\s+of\s+directors|ceo\b)\b", re.I)),
    ("Capital Structure & Financing", re.compile(r"\b(?:capital\s+structure|corporate\s+debt|dividend\s+policy|financing\s+constraints?|credit\s+rationing|corporate\s+investment)\b", re.I)),
    ("Banking & Credit Cycles", re.compile(r"\b(?:bank\s+runs?|banking\s+cris[ei]s|credit\s+booms?|credit\s+cycles?|financial\s+intermediation|bank\s+lending|private\s+credit)\b", re.I)),
    ("Liquidity & Market Microstructure", re.compile(r"\b(?:market\s+liquidity|bid-ask|order\s+flow|market\s+microstructure|illiquidity|funding\s+liquidity)\b", re.I)),
    ("Wages & Labor Markets", re.compile(r"\b(?:wages?|earnings|labor\s+market|employment|minimum\s+wage|labor\s+supply|labor\s+share)\b", re.I)),
    ("Human Capital & Education", re.compile(r"\b(?:human\s+capital|schooling|education|teachers?|cognitive\s+skills?|returns\s+to\s+education)\b", re.I)),
    ("Income & Wealth Inequality", re.compile(r"\b(?:inequality|top\s+income|gini|wealth\s+distribution|poverty|social\s+mobility)\b", re.I)),
    ("International Trade & Tariffs", re.compile(r"\b(?:international\s+trade|trade\s+openness|imports?|exports?|tariffs?|comparative\s+advantage|globalization)\b", re.I)),
    ("Exchange Rates & Capital Flows", re.compile(r"\b(?:exchange\s+rates?|purchasing\s+power\s+parity|capital\s+flows?|foreign\s+direct\s+investment|current\s+account|balance\s+of\s+payments)\b", re.I)),
    ("Institutions & Property Rights", re.compile(r"\b(?:institutions?|property\s+rights|rule\s+of\s+law|corruption|democracy|political\s+economy|colonial\s+origins)\b", re.I)),
    ("Innovation & R&D", re.compile(r"\b(?:innovation|patents?|r&d\b|research\s+and\s+development|knowledge\s+spillovers?|endogenous\s+growth)\b", re.I)),
    ("Business Cycles & Shocks", re.compile(r"\b(?:business\s+cycles?|recessions?|macroeconomic\s+fluctuations?|aggregate\s+shocks?|oil\s+prices?|policy\s+uncertainty)\b", re.I)),
    ("Consumption & Saving", re.compile(r"\b(?:consumption|household\s+saving|permanent\s+income|life-cycle|precautionary\s+saving|marginal\s+propensity)\b", re.I)),
    ("Investment & Capital Accumulation", re.compile(r"\b(?:capital\s+accumulation|fixed\s+investment|tobin'?s\s+q|capital\s+stock|savings\s+rate)\b", re.I)),
    ("Housing & Real Estate", re.compile(r"\b(?:housing\s+prices?|house\s+prices?|mortgages?|real\s+estate|homeownership|urban\s+agglomeration)\b", re.I)),
    ("Climate, Energy & Resources", re.compile(r"\b(?:climate\s+change|temperature|carbon|emissions?|energy\s+use|natural\s+resources?|resource\s+curse|environmental)\b", re.I)),
    ("Health & Demographics", re.compile(r"\b(?:health|life\s+expectancy|mortality|fertility|population\s+growth|aging|deworming)\b", re.I)),
    ("Contract Theory & Incentives", re.compile(r"\b(?:contracts?|moral\s+hazard|adverse\s+selection|incentives?|asymmetric\s+information|signaling|screening)\b", re.I)),
    ("Game Theory & Strategic Behavior", re.compile(r"\b(?:nash\s+equilibrium|bargaining|game\s+theory|strategic|auctions?|mechanism\s+design|repeated\s+games?)\b", re.I)),
    ("Behavioral Decision Making", re.compile(r"\b(?:prospect\s+theory|bounded\s+rationality|loss\s+aversion|heuristics?|cognitive\s+bias|time\s+preferences?|fairness|reciprocity)\b", re.I)),
    ("Industrial Organization & Competition", re.compile(r"\b(?:market\s+power|monopol\w*|oligopol\w*|markups?|antitrust|entry\s+barriers?|firm\s+size|industrial\s+organization)\b", re.I)),
    ("Time-Series Econometrics", re.compile(r"\b(?:cointegration|unit\s+roots?|var\b|vector\s+autoregress\w*|garch|volatility\s+modeling|structural\s+breaks?)\b", re.I)),
    ("Causal Identification Methods", re.compile(r"\b(?:instrumental\s+variables?|difference-in-differences|regression\s+discontinuity|treatment\s+effects?|selection\s+bias|panel\s+data)\b", re.I)),
    ("Asymptotic & Estimation Theory", re.compile(r"\b(?:gmm\b|maximum\s+likelihood|heteroskedastic\w*|covariance\s+matrix|asymptotic|bootstrap|weak\s+instruments?)\b", re.I)),
    ("Development & Foreign Aid", re.compile(r"\b(?:economic\s+development|foreign\s+aid|microfinance|developing\s+countries|structural\s+transformation|industrialization)\b", re.I)),
]

_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "against",
        "among",
        "analysis",
        "approach",
        "based",
        "between",
        "beyond",
        "case",
        "changes",
        "contribution",
        "data",
        "does",
        "during",
        "economic",
        "economics",
        "economy",
        "effect",
        "effects",
        "empirical",
        "empirics",
        "essay",
        "evidence",
        "from",
        "general",
        "implications",
        "into",
        "long",
        "market",
        "markets",
        "model",
        "models",
        "modern",
        "note",
        "notes",
        "over",
        "paper",
        "perspective",
        "problem",
        "problems",
        "reconsideration",
        "role",
        "short",
        "simple",
        "some",
        "studies",
        "study",
        "test",
        "tests",
        "than",
        "that",
        "their",
        "theory",
        "these",
        "this",
        "time",
        "toward",
        "towards",
        "under",
        "united",
        "states",
        "using",
        "what",
        "when",
        "where",
        "which",
        "with",
        "within",
        "without",
    }
)


def clean_abstract_for_nlp(abstract: str | None) -> tuple[str | None, str]:
    """Return a clean read-only NLP copy of an abstract plus its hygiene classification tag.

    Tags: 'clean', 'null', 'non_english', 'toc_only'. Never mutates raw corpus abstracts.
    """
    if not abstract or not abstract.strip():
        return None, "null"

    text = re.sub(r"\s+", " ", abstract).strip()
    if not text:
        return None, "null"

    cyrillic_ratio = len(_CYRILLIC_RE.findall(text)) / max(1, len(text))
    if cyrillic_ratio > 0.15:
        return None, "non_english"

    if len(_TOC_PATTERN_RE.findall(text)) >= 2 or _CHAPTER_TOC_RE.match(text):
        return None, "toc_only"

    # Strip leading non-ASCII OCR glyph (e.g. "Ž. ")
    text = _LEADING_OCR_GLYPH_RE.sub("", text).strip()

    # Strip prepended journal self-citation headers & preprint date / forthcoming banners
    text = _SELF_CITE_HEADER_RE.sub("", text).strip()
    text = _SELF_CITE_HEADER_ALT_RE.sub("", text).strip()
    text = _PREPRINT_DATE_HEADER_RE.sub("", text).strip()

    # Strip leading truncated lowercase sentence fragments (e.g. "which the relationships... The ...")
    frag_m = _LEADING_LOWERCASE_FRAG_RE.match(text)
    if frag_m is not None:
        remainder = text[frag_m.end() :].strip()
        if len(remainder) >= 60:
            text = remainder

    # Separate missing-space sentence merges (e.g. "resources.A unique", "introduce4s.This")
    # while leaving abbreviations (U.S., Ph.D., e.g.) and decimals untouched
    text = re.sub(r"([a-z0-9]{2,})\.([A-Z](?:[a-z]|\s+[a-z]))", r"\1. \2", text)

    # Normalize spaced ASCII triple-hyphen em-dashes
    text = re.sub(r"\s+---\s+", " \u2014 ", text)

    # Truncate before spaced-letter OCR table garbage back to last clean abbreviation-safe sentence
    ocr_m = _SPACED_OCR_GARBAGE_RE.search(text)
    if ocr_m is not None and ocr_m.start() > 60:
        prefix = text[: ocr_m.start()].strip()
        sents = _split_sentences(prefix)
        complete = [s for s in sents if _TERMINAL_PUNCT_RE.search(s)]
        if complete:
            text = " ".join(complete).strip()
        else:
            text = prefix.rstrip(" ,;:-")

    # Truncate bilingual duplicate abstract tails after index 150
    biling_m = _BILINGUAL_TAIL_RE.search(text, pos=150) if len(text) > 150 else None
    if biling_m is not None:
        text = text[: biling_m.start()].strip()

    # Strip trailing (JEL ...) and (From Ebsco) tags
    text = _JEL_TAIL_RE.sub("", text).strip()

    # Normalize ALL-CAPS opening clauses (allowing commas and 1-letter leading words like "A")
    # or single leading ALL-CAPS non-acronym words
    caps_normalized = False
    caps_m = _ALL_CAPS_OPEN_RE.match(text)
    if caps_m is not None:
        span_text = caps_m.group(1)
        tokens = span_text.split()
        has_non_acronym = any(
            len(tok.rstrip(",")) >= 2 and tok.rstrip(",") not in _KNOWN_LEADING_ACRONYMS
            for tok in tokens
        )
        if len(tokens) >= 2 and has_non_acronym:
            rebuilt: list[str] = []
            for idx, tok in enumerate(tokens):
                bare = tok.rstrip(",")
                punct = tok[len(bare) :]
                if bare in _KNOWN_LEADING_ACRONYMS:
                    rebuilt.append(tok)
                elif idx == 0:
                    rebuilt.append(bare.capitalize() + punct)
                else:
                    rebuilt.append(bare.lower() + punct)
            text = " ".join(rebuilt) + text[caps_m.end() :]
            caps_normalized = True
    if not caps_normalized:
        single_m = _SINGLE_ALL_CAPS_LEAD_RE.match(text)
        if single_m is not None and single_m.group(1) not in _KNOWN_LEADING_ACRONYMS:
            text = single_m.group(1).capitalize() + text[single_m.end() :]

    # Collapse stray OCR double periods (preserving ellipses '...')
    text = re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 25:
        return None, "null"
    return text, "clean"


def classify_study_type(paper: RawCorpusPaper, clean_abstract: str | None) -> StudyType:
    """Deterministically classify a paper into 1 of the 9 canonical StudyType buckets."""
    title = paper.title.strip()
    abs_text = clean_abstract or ""
    combined = f"{title}. {abs_text}" if abs_text else title

    has_emp_abs = bool(abs_text and _EMPIRICAL_DATA_SIGNAL_RE.search(abs_text))
    has_strong_emp = bool(_EMPIRICAL_TITLE_SIGNAL_RE.search(title) or has_emp_abs)

    # 1. Review / Survey & Synthesis
    if paper.journal in PURE_SURVEY_JOURNALS:
        return "Review / Survey & Synthesis"
    if _SURVEY_TITLE_RE.search(title) or (
        abs_text and _SURVEY_ABSTRACT_OPEN_RE.search(abs_text) and not has_emp_abs
    ):
        return "Review / Survey & Synthesis"

    # 2. Econometric Theory & Methods
    has_econ_method = bool(_ECONOMETRIC_METHOD_RE.search(combined))
    has_emp_panel = bool(_EMPIRICAL_PANEL_MICRO_RE.search(combined))
    in_pure_econ_journal = paper.journal in PURE_ECONOMETRICS_JOURNALS

    if paper.field == "Econometrics & Methods":
        if not (not has_econ_method and has_emp_panel and not in_pure_econ_journal):
            return "Econometric Theory & Methods"
    if in_pure_econ_journal and (
        paper.field == "Econometrics & Methods" or has_econ_method or not abs_text
    ):
        return "Econometric Theory & Methods"
    if _ECONOMETRIC_TITLE_RE.search(title) and not _EMPIRICAL_TITLE_SIGNAL_RE.search(title):
        return "Econometric Theory & Methods"
    if abs_text and _ECONOMETRIC_ABSTRACT_OPEN_RE.search(abs_text) and not has_strong_emp:
        return "Econometric Theory & Methods"

    # 3. Experimental / Behavioral (strictly empirical/experimental — separate pure behavioral theory)
    if _EXPERIMENTAL_EMPIRICAL_RE.search(combined) and not _THEORY_TITLE_RE.search(title):
        if not _THEORY_ABSTRACT_OPEN_RE.search(abs_text):
            return "Experimental / Behavioral"

    # 4. Theoretical Model
    if paper.journal in PURE_THEORY_JOURNALS and not has_strong_emp:
        return "Theoretical Model"
    if paper.field == "Microeconomic Theory & Game Theory" and not has_strong_emp:
        return "Theoretical Model"
    if paper.primary_topic in PURE_THEORY_TOPICS and not has_strong_emp:
        return "Theoretical Model"
    if _THEORY_TITLE_RE.search(title) and not has_strong_emp:
        return "Theoretical Model"
    if (
        abs_text
        and (_THEORY_ABSTRACT_OPEN_RE.search(abs_text) or _THEORY_ABSTRACT_CONCEPT_RE.search(abs_text))
        and not has_strong_emp
    ):
        return "Theoretical Model"
    if (
        abs_text
        and _THEORY_ABSTRACT_PURE_MODEL_RE.search(abs_text)
        and not has_strong_emp
        and not _ABSTRACT_EMPIRICAL_GUARD_RE.search(abs_text)
    ):
        return "Theoretical Model"

    # 5. Asset Pricing vs Corporate Finance
    if paper.field == "Asset Pricing & Corporate Finance":
        if (_CORP_FIN_RE.search(combined) or re.search(r"\bdividends?\b", title, re.I)) and not _ASSET_PRICING_TITLE_RE.search(title):
            return "Empirical Corporate Finance"
        return "Empirical Finance / Asset Pricing"

    # 6. Empirical Cross-Country Macro vs Micro / Causal vs Time-Series Macro
    if _CROSS_COUNTRY_RE.search(title) or re.search(r"\bcountries\b", title, re.I):
        return "Empirical Cross-Country Macro"

    if _MICRO_UNIT_RE.search(combined) and paper.field not in {
        "Inflation, Monetary Policy & Cycles",
        "Fiscal Policy & Public Finance",
        "Macroeconomic Growth & Institutions",
    }:
        return "Empirical Micro / Causal"

    if _CROSS_COUNTRY_RE.search(combined):
        return "Empirical Cross-Country Macro"

    if _TIME_SERIES_MACRO_RE.search(combined):
        return "Empirical Time-Series Macro"

    if _MICRO_UNIT_RE.search(combined):
        return "Empirical Micro / Causal"

    if paper.field in {"Inflation, Monetary Policy & Cycles", "Fiscal Policy & Public Finance"}:
        return "Empirical Time-Series Macro"
    if paper.field in {
        "Macroeconomic Growth & Institutions",
        "Trade, FX & International Macro",
        "Banking, Credit & Financial Crises",
    }:
        if re.search(r"\b(?:u\.s\.|united\s+states|american|britain|uk)\b", combined, re.I):
            return "Empirical Time-Series Macro"
        return "Empirical Cross-Country Macro"

    return "Empirical Micro / Causal"


def classify_identification(
    paper: RawCorpusPaper,
    clean_abstract: str | None,
    abs_tag: str,
    study_type: StudyType,
) -> IdentificationStrategy:
    """Deterministically assign 1 of 12 grounded IdentificationStrategy labels."""
    if study_type == "Econometric Theory & Methods":
        return "Econometric Estimator / Asymptotic Theory"
    if study_type == "Theoretical Model":
        return "Theoretical / Axiomatic Proof"
    if study_type == "Review / Survey & Synthesis":
        return "Literature Synthesis / Meta-Review"

    combined = f"{paper.title}. {clean_abstract}" if clean_abstract else paper.title

    if _ID_RCT_RE.search(combined):
        return "Randomized Controlled Trial / Experiment"
    if _ID_RDD_RE.search(combined):
        return "Regression Discontinuity (RDD)"
    if _ID_IV_RE.search(combined):
        return "Instrumental Variables (IV)"
    if _ID_DID_RE.search(combined):
        return "Difference-in-Differences / Panel FE"
    if _ID_STRUCTURAL_RE.search(combined):
        return "Structural / DSGE / Calibration"
    if _ID_VAR_TS_RE.search(combined):
        return "VAR / Time-Series Econometrics"
    if _ID_CROSS_FACTOR_RE.search(combined):
        return "Cross-Sectional / Factor Regression"
    if abs_tag != "clean":
        return "Metadata Only (No Abstract Digitized)"
    return "Descriptive / Historical Panel"


def extract_data_era_spans(
    paper: RawCorpusPaper,
    clean_abstract: str | None,
) -> list[tuple[int, int]]:
    """Extract validated (start_year, end_year) sample spans, blocking lifespans and page ranges."""
    texts = [t for t in (clean_abstract, paper.title) if t]
    raw_spans: list[tuple[int, int]] = []

    for text in texts:
        for m in _YEAR_RANGE_RE.finditer(text):
            y1 = int(m.group(1))
            y2 = int(m.group(2))
            if not (1700 <= y1 < y2 <= paper.year + 2) or (y2 - y1) < 2:
                continue
            prefix = text[max(0, m.start() - 35) : m.start()]
            if _BIO_LIFESPAN_PREFIX_RE.search(prefix):
                continue
            if _PAGE_VOL_PREFIX_RE.search(prefix):
                continue
            raw_spans.append((y1, y2))

    if not raw_spans:
        return []

    raw_spans.sort()
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for y1, y2 in raw_spans[1:]:
        prev_y1, prev_y2 = merged[-1]
        if y1 <= prev_y2 + 5:
            merged[-1] = (prev_y1, max(prev_y2, y2))
        else:
            merged.append((y1, y2))
    return merged


def extract_data_era(
    paper: RawCorpusPaper,
    clean_abstract: str | None,
    study_type: StudyType,
) -> tuple[str, bool]:
    """Return (data_era_label, has_explicit_span) without ever fabricating sample years."""
    if study_type in {
        "Theoretical Model",
        "Econometric Theory & Methods",
        "Review / Survey & Synthesis",
    }:
        return f"Published {paper.year} (Theoretical / Methodological)", False

    spans = extract_data_era_spans(paper, clean_abstract)
    if spans:
        widest = max(spans, key=lambda pair: (pair[1] - pair[0], -pair[0]))
        return f"{widest[0]}\u2013{widest[1]}", True

    return f"Pre-{paper.year} Empirical Sample (Abstract Unspecified)", False


def _split_sentences(text: str) -> list[str]:
    """Abbreviation-safe sentence splitter protecting U.S., e.g., et al., initials, etc."""
    protected = _ABBREV_TOKEN_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), text)
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\u201c])", protected)
    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("<DOT>", ".").strip()
        if restored:
            sentences.append(restored)
    return sentences


def _strip_dangling_tail(text: str) -> str:
    cur = text.strip()
    for _ in range(12):
        prev = cur
        cur = re.sub(r"(?:\s*--+|\s*[\u2013\u2014])\s*$", "", cur)
        cur = cur.rstrip(" ,;:-/\"([\u201c\u2018")
        cur = _TRAILING_LIST_ENUM_RE.sub("", cur).strip()
        words = cur.split()
        if len(words) > 4:
            last_raw = words[-1]
            if last_raw.endswith(("'", "\u2019")):
                words.pop()
                cur = " ".join(words)
            elif last_raw.lower().strip(".,;:-()\"'\u201c\u201d\u2018\u2019") in _DANGLING_TAIL_WORDS:
                words.pop()
                cur = " ".join(words)
        cur = cur.rstrip(" ,;:-/\"([\u201c\u2018")
        if cur == prev:
            break
    return cur


def _truncate_clean(text: str, max_len: int) -> str:
    """Truncate text cleanly at clause or word boundary <= max_len without dangling words."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned

    # Try clean clause boundary first
    for sep in ("; ", " \u2014 ", " \u2013 ", ": "):
        idx = cleaned.rfind(sep, 90, max_len - 1)
        if idx != -1:
            candidate = _strip_dangling_tail(cleaned[:idx])
            if len(candidate) >= 24:
                return candidate + "\u2026"

    # Fallback: last word boundary <= max_len - 1
    cut = cleaned[: max_len - 1]
    last_space = cut.rfind(" ")
    if last_space > 20:
        cut = cut[:last_space]
    result = _strip_dangling_tail(cut)
    return (result + "\u2026")[:max_len]


def _ensure_terminal_punct(text: str, max_len: int) -> str:
    """Guarantee terminal sentence punctuation (or ellipsis) within max_len."""
    cleaned = text.strip()
    if _TERMINAL_PUNCT_RE.search(cleaned):
        return cleaned
    if len(cleaned) < max_len:
        return cleaned + "."
    return _truncate_clean(cleaned, max_len)


def build_core_claims(
    paper: RawCorpusPaper,
    clean_abstract: str | None,
    abs_tag: str,
    study_type: StudyType,
) -> tuple[str, str]:
    """Build grounded (core_claim, core_claim_short <= 180 chars) from clean abstract or metadata."""
    if clean_abstract:
        sentences = _split_sentences(clean_abstract)
        if sentences:
            # Build full core_claim from first 2 (or 3 if opening sentences are brief) clean complete sentences
            usable = [s for s in sentences if not _BOILERPLATE_SENT_RE.search(s)] or sentences
            clean_usable = [s for s in usable if not _OCR_CORRUPTED_SENT_RE.search(s)] or usable
            complete_usable = [s for s in clean_usable if _TERMINAL_PUNCT_RE.search(s)] or clean_usable
            full_parts: list[str] = []
            for sent in complete_usable[:3]:
                candidate = " ".join([*full_parts, sent])
                if (
                    not full_parts
                    or (len(full_parts) < 2 and len(candidate) <= 520)
                    or (len(" ".join(full_parts)) < 120 and len(candidate) <= 520)
                ):
                    full_parts.append(sent)
                else:
                    break
            core_claim = _ensure_terminal_punct(_truncate_clean(" ".join(full_parts), 520), 520)

            # Score sentences for core_claim_short (strongly penalizing truncated fragments & OCR noise)
            best_sent = complete_usable[0]
            best_score = -10**6
            for idx, sent in enumerate(usable):
                score = 0
                if _FINDING_PHRASE_RE.search(sent):
                    score += 5
                if _CONTRIBUTION_PHRASE_RE.search(sent):
                    score += 3
                if 55 <= len(sent) <= 178:
                    score += 3
                if idx == 0:
                    score += 2
                if not _TERMINAL_PUNCT_RE.search(sent):
                    score -= 8
                if _BOILERPLATE_SENT_RE.search(sent):
                    score -= 10
                if "~" in sent:
                    score -= 12
                if _OCR_CORRUPTED_SENT_RE.search(sent):
                    score -= 8
                if len(sent) < 28:
                    score -= 4
                if score > best_score:
                    best_score = score
                    best_sent = sent

            short_claim = _ensure_terminal_punct(_truncate_clean(best_sent, 180), 180)
            if len(short_claim) < 20:
                short_claim = _ensure_terminal_punct(_truncate_clean(core_claim, 180), 180)
            if len(core_claim) < 24:
                core_claim = (
                    f"{paper.authors_short} ({paper.year}) examine {paper.title} in {paper.journal}."
                )
            return core_claim, short_claim

    # Honest bibliographic synthesis for null / TOC-only / non-English abstracts
    plural = ("&" in paper.authors_short) or ("et al." in paper.authors_short)
    if study_type == "Theoretical Model":
        verb = "develop" if plural else "develops"
        action = f"{verb} a theoretical framework on"
    elif study_type == "Econometric Theory & Methods":
        verb = "introduce" if plural else "introduces"
        action = f"{verb} econometric methodology for"
    elif study_type == "Review / Survey & Synthesis":
        verb = "synthesise" if plural else "synthesises"
        action = f"{verb} the literature on"
    else:
        verb = "examine" if plural else "examines"
        action = f"{verb} empirical evidence on"

    if abs_tag == "toc_only":
        transp = "(upstream index records section headings only)"
    elif abs_tag == "non_english":
        transp = "(upstream index contains non-English summary only)"
    else:
        transp = "(abstract not digitised in upstream scholarly indices)"

    title_clean = re.sub(r"\s+", " ", paper.title).strip()
    if title_clean.endswith(".") and not re.search(r"\b(?:U\.S|U\.K|E\.U)\.$", title_clean):
        title_clean = title_clean[:-1]
    core_claim = (
        f"{paper.authors_short} ({paper.year}, {paper.journal}) {action} "
        f'"{title_clean}" within {paper.primary_topic} {transp}.'
    )
    core_claim = _ensure_terminal_punct(_truncate_clean(core_claim, 580), 580)
    short_suffix = "" if _TERMINAL_PUNCT_RE.search(title_clean) else "."
    short_raw = f"{paper.authors_short} ({paper.year}) {action} {title_clean}{short_suffix}"
    core_claim_short = _ensure_terminal_punct(_truncate_clean(short_raw, 180), 180)
    return core_claim, core_claim_short


def extract_key_variables(paper: RawCorpusPaper, clean_abstract: str | None) -> list[str]:
    """Extract 2-6 clean, deduplicated economics/finance concept labels per paper."""
    combined = f"{paper.title}. {clean_abstract}" if clean_abstract else paper.title
    found: list[str] = []
    seen_lower: set[str] = set()

    def _add(label: str) -> None:
        clean = re.sub(r"\s+", " ", label).strip(" ,;:-")
        if len(clean) < 2:
            return
        key = clean.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            found.append(clean)

    for label, pattern in _KEY_VARIABLE_PATTERNS:
        if pattern.search(combined):
            _add(label)
            if len(found) >= 5:
                break

    if len(found) < 2 and paper.primary_topic:
        for chunk in re.split(r",\s+and\s+|\s+and\s+|,\s*", paper.primary_topic):
            _add(chunk)
            if len(found) >= 3:
                break

    if len(found) < 2:
        for token in re.findall(r"[A-Za-z][A-Za-z-]{3,}", paper.title):
            if token.lower() not in _TITLE_STOPWORDS:
                _add(token.title())
                if len(found) >= 3:
                    break

    if len(found) < 2 and paper.field:
        for chunk in re.split(r"\s*&\s*|,\s*", paper.field):
            _add(chunk)
            if len(found) >= 2:
                break

    return found[:6]


def build_study_breakdown(
    paper: RawCorpusPaper,
) -> tuple[StudyBreakdown, str, str | None, str, bool]:
    """Produce (StudyBreakdown, core_claim_short, clean_abstract, abs_tag, has_explicit_era)."""
    clean_abs, abs_tag = clean_abstract_for_nlp(paper.abstract)
    study_type = classify_study_type(paper, clean_abs)
    identification = classify_identification(paper, clean_abs, abs_tag, study_type)
    data_era, has_explicit_era = extract_data_era(paper, clean_abs, study_type)
    core_claim, core_claim_short = build_core_claims(paper, clean_abs, abs_tag, study_type)
    key_variables = extract_key_variables(paper, clean_abs)

    breakdown = StudyBreakdown(
        study_type=study_type,
        identification_strategy=identification,
        data_era=data_era,
        core_claim=core_claim,
        key_variables=key_variables,
    )
    return breakdown, core_claim_short, clean_abs, abs_tag, has_explicit_era
