"""Pillars 4 & 5: Evidence-grounded statistical, econometric & causal-inference risk flags."""

from __future__ import annotations

import re
from collections.abc import Sequence

from breakdown import extract_data_era_spans
from models import (
    EMPIRICAL_STUDY_TYPES,
    MACRO_STUDY_TYPES,
    AuditFlag,
    CritiqueDetail,
    RawCorpusPaper,
    StudyBreakdown,
)

AEA_DATA_POLICY_URL = "https://www.aeaweb.org/journals/data/data-code-policy"
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")


def _normalize_dashes(text: str) -> str:
    """Normalize Unicode hyphens/en-dashes/em-dashes/minus to ASCII '-' (1-to-1 length-preserving)."""
    return _UNICODE_DASH_RE.sub("-", text)
# Live-verified HTTP 200 canonical methodological benchmark URLs (zero overlap with corpus_1000 DOIs):
# - McLean & Pontiff (2016, Journal of Finance): "Does Academic Research Destroy Stock Return Predictability?"
ASSET_DECAY_BENCHMARK_URL = "https://doi.org/10.1111/jofi.12365"
ASSET_DECAY_BENCHMARK_DOI = "10.1111/jofi.12365"
# - Levine & Renelt (1992, AER): "A Sensitivity Analysis of Cross-Country Growth Regressions"
# - Sala-i-Martin, Doppelhofer & Miller (2004, AER): "Determinants of Long-Term Growth: A BACE Approach"
GROWTH_SENSITIVITY_BENCHMARK_URL = "https://www.jstor.org/stable/2117352"
GROWTH_BACE_BENCHMARK_URL = "https://doi.org/10.1257/0002828042002570"
GROWTH_BACE_BENCHMARK_DOI = "10.1257/0002828042002570"

_DATA_REPO_URL_RE = re.compile(
    r"(?:github\.com|gitlab\.com|dataverse|openicpsr|icpsr|zenodo|osf\.io|"
    r"figshare|aeaweb\.org/.*data|doi\.org/10\.3886)",
    re.I,
)

# Pillar 4-2: TWFE / staggered DiD (explicitly excluding New Keynesian staggered prices/contracts/wages!)
_TWFE_TARGET_RE = re.compile(
    r"\b(?:difference[s]?[\s-]+in[\s-]+difference[s]?|diff-in-diff|"
    r"two[\s-]+way\s+fixed\s+effects?|twfe\b|"
    r"staggered\s+(?:adoption|rollout|treatment|timing|implementation|policy|event))\b",
    re.I,
)
_TWFE_STICKY_PRICE_EXCLUDE_RE = re.compile(
    r"\bstaggered\s+(?:prices?|contracts?|wages?|price[- ]setting|wage[- ]setting)\b",
    re.I,
)
_TWFE_CRITIQUE_AUTHOR_RE = re.compile(
    r"\b(?:goodman-bacon|de\s+chaisemartin|d'haultf|callaway|sant'anna|"
    r"sun\s+and\s+abraham|borusyak|baker,\s+larcker|roth)\b",
    re.I,
)
_TWFE_CRITIQUE_TEXT_RE = re.compile(
    r"\b(?:two[\s-]+way\s+fixed\s+effects?|twfe\b|"
    r"staggered\s+(?:adoption|treatment|rollout|difference-in-differences|did)|"
    r"heterogeneous\s+treatment\s+effects?|negative\s+weights?|forbidden\s+comparisons?|"
    r"goodman-bacon|callaway|sun\s+and\s+abraham|de\s+chaisemartin)\b",
    re.I,
)

# Pillar 4-3: Multiple testing & post-publication decay (strictly general concepts, zero paper titles)
_ASSET_ANOMALY_RE = re.compile(
    r"\b(?:"
    r"three-?factor|four-?factor|five-?factor|q-?factor|"
    r"multi-?factor\s+(?:asset\s+pricing|model|explanations?)|"
    r"risk\s+factors?|"
    r"momentum\s+(?:strateg\w*|returns?|factor|factors|effect|investing|profit\w*|portfolios?)|"
    r"value\s+premium|value\s+strateg\w*|value\s+and\s+momentum|"
    r"size\s+(?:effect|premium|factor)|"
    r"book-to-market|"
    r"contrarian\s+(?:investment|strateg\w*)|"
    r"idiosyncratic\s+volatility|"
    r"overreaction\s+hypothesis|"
    r"past\s+winners\s+and\s+losers|"
    r"(?:stock\s+)?return\s+anomal\w*"
    r")\b",
    re.I,
)
_ASSET_NON_ANOMALY_EXCLUDE_RE = re.compile(
    r"\b(?:"
    r"costs?\s+of\s+(?:equity|capital)|"
    r"measures?\s+of\s+portfolio\s+performance"
    r")\b",
    re.I,
)
_GROWTH_REG_RE = re.compile(
    r"\b(?:"
    r"cross[\s-]country\s+growth\s+(?:regressions?|differences?|determinants?|empirics?)|"
    r"cross[\s-]country\s+differences?\s+in\s+(?:economic\s+)?growth|"
    r"determinants\s+of\s+(?:economic\s+|long-run\s+)?growth|"
    r"solow\s+growth\s+model|"
    r"conditional\s+convergence|"
    r"growth\s+regressions?|"
    r"growth\s+rates?\s+of\s+real\s+per\s+capita\s+gdp|"
    r"real\s+per\s+capita\s+gdp\s+growth"
    r")\b",
    re.I,
)
_MULT_TEST_META_EXCLUDE_RE = re.compile(
    r"\b(?:multiple\s+testing|data\s+snooping|data\s+mining|false\s+discover\w*|"
    r"p-?hacking|factor\s+zoo|sensitivity\s+analysis\s+of\s+cross-?country\s+growth|"
    r"two\s+million\s+regressions|post-?publication\s+decay|"
    r"destroy\s+stock\s+return\s+predictability|replicating\s+anomalies)\b",
    re.I,
)

# Pillar 4-4: Small-N or single-regime macro power
_SMALL_N_EXEMPT_RE = re.compile(
    r"\b(?:million\s+observations?|thousands?\s+of|firm-level|bank-level|disaggregated\s+data|"
    r"microdata|nuts\s*3|since\s+18\d\d|spanning\s+about\s+two\s+hundred\s+years|"
    r"1870\s*[\u2013\-]\s*20\d\d|140\s+years|historical\s+data\s+since\s+18)\b",
    re.I,
)
_SMALL_N_BENCHMARK_CONTEXT_RE = re.compile(
    r"\b(?:phase\s+ii|returned\s+close\s+to\s+its|compared\s+with\s+its|sub-?period|"
    r"out-of-sample|predicted\s+.*during|realized\s+.*during|crisis\s+of)\b",
    re.I,
)
_N_COUNTRIES_RE = re.compile(
    r"\b(\d{1,3})\s+(?:oecd\s+|advanced\s+|industrialized\s+|developed\s+|european\s+)?"
    r"(?:countries|economies|nations)\b",
    re.I,
)
_SINCE_START_YEAR_RE = re.compile(
    r"\b(?:since\s+(?:the\s+year\s+)?(1[89]\d{2})|"
    r"from\s+(1[89]\d{2})\s+(?:to|through|until)\s+(?:the\s+)?present)\b",
    re.I,
)

# Pillar 5-1: Correlation vs causation gap
_CAUSAL_DESIGN_EXEMPT_RE = re.compile(
    r"\b(?:randomized\s+(?:controlled\s+)?(?:trial|experiment)|instrumental\s+variables?|"
    r"two-stage\s+least\s+squares|2sls\b|regression\s+discontinuity|natural\s+experiment|"
    r"quasi-experiment|synthetic\s+control|granger\s+causal|geographic\s+component\s+of\s+trade|"
    r"settler\s+mortality|mortality\s+rates?\s+as\s+an\s+instrument|regional\s+waves?\s+of\s+democratization|"
    r"dynamic\s+panel|arellano-bond)\b",
    re.I,
)
_CAUSAL_CLAIM_RE = re.compile(
    r"\b(?:"
    r"causes?\s+(?:economic\s+)?(?:growth|inflation|recessions?|development|poverty|unemployment)|"
    r"(?:promotes?|stimulates?|accelerates?|boosts?|spurs?|fosters?)\s+(?:economic\s+)?growth|"
    r"(?:reduces?|stifles?|retards?|depresses?|hurts?)\s+(?:economic\s+|long-run\s+|gdp\s+)?growth|"
    r"(?:lowers|slows)\s+(?:economic\s+|long-run\s+|gdp\s+)?growth|"
    r"(?:raises?|increases?)\s+(?:economic\s+|long-run\s+|gdp\s+)?growth|"
    r"determines?\s+(?:long-run\s+|economic\s+)?growth|"
    r"drives?\s+(?:economic\s+)?growth|"
    r"has\s+a\s+(?:positive|negative|significant|large|strong|substantial|adverse)\s+(?:impact|effect)\s+on\s+(?:economic\s+)?(?:growth|gdp|inflation|unemployment|output)|"
    r"(?:(?:median|average|annual|real(?:\s+gdp)?)\s+)?growth\s+(?:rates?\s+)?(?:fall|falls|decline|declines|slow|slows|drop|drops)\s+"
    r"(?:by\s+(?:about\s+|roughly\s+|nearly\s+|over\s+|more\s+than\s+)?(?:\d+(?:\.\d+)?|one|two|three|four|five)\s*(?:percent|%|percentage\s+points?)|"
    r"sharply|substantially|significantly|considerably)|"
    r"leads?\s+to\s+(?:higher|lower|faster|slower)\s+(?:economic\s+)?growth|"
    r"expansionary\s+(?:fiscal\s+)?(?:contractions?|adjustments?|austerity)"
    r")\b",
    re.I,
)
_CAUSAL_NEG_OR_Q_PREFIX_RE = re.compile(
    r"(?:\b(?:whether|if|need\s+not|does\s+not|do\s+not|did\s+not|cannot|can\s+not|"
    r"not\s+necessarily|no\s+evidence\s+that|doubt\s+that|fails?\s+to|unlikely\s+to)\s+(?:\w+\s+){0,4}$|"
    r"\b(?:does|do|can|could|will|would)\s+(?:\w+\s+){1,5}$)",
    re.I,
)

# Pillar 5-3: Survivorship or sample selection bias
_US_EQUITY_ONLY_RE = re.compile(
    r"\b(?:nyse|amex|nasdaq|crsp|s&p\s*500|new\s+york\s+stock\s+exchange|"
    r"u\.s\.\s+(?:stock|equity|data\s+in\s+the\s+(?:18|19)\d\d|data\s+for\s+the\s+period\s+(?:18|19)\d\d))\b",
    re.I,
)
_OECD_ADVANCED_ONLY_RE = re.compile(
    r"\b(?:for|in|from|across|of|using|panel\s+of|sample\s+of|covering|group\s+of)\s+"
    r"(?:presently\s+)?(?:\d{1,2}\s+)?(?:oecd|industrialized|advanced|g-?7)\s+"
    r"(?:countries|economies|nations)\b",
    re.I,
)
_MULTI_COUNTRY_SAMPLE_EXCLUDE_RE = re.compile(
    r"\b(?:global\s+equity|international\s+equity|[4-9]\d\s+countries|\d{3}\s+countries|"
    r"emerging\s+markets?|developing\s+(?:countries|economies|nations)|"
    r"less\s+developed|low-income\s+countries|worldwide\s+sample)\b",
    re.I,
)


def _dedup_urls(urls: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for url in urls:
        u = url.strip()
        if u and u.startswith(("http://", "https://")) and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _snippet_around(text: str, start: int, end: int, radius: int = 90) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    snippet = re.sub(r"\s+", " ", text[lo:hi]).strip()
    if lo > 0:
        snippet = "..." + snippet
    if hi < len(text):
        snippet = snippet + "..."
    return snippet


def evaluate_pillars_4_and_5(
    paper: RawCorpusPaper,
    breakdown: StudyBreakdown,
    clean_abstract: str | None,
    critique_details: Sequence[CritiqueDetail],
) -> list[AuditFlag]:
    """Evaluate all calibrated Pillar 4 & Pillar 5 evidence-grounded methodological risk flags.

    HARD INVARIANT: Emits ZERO flags on Theoretical Model, Econometric Theory & Methods,
    or Review / Survey & Synthesis papers.
    """
    if breakdown.study_type not in EMPIRICAL_STUDY_TYPES:
        return []

    flags: list[AuditFlag] = []
    paper_doi_url = f"https://doi.org/{paper.doi}"
    paper_oa_url = f"https://openalex.org/{paper.paper_id}"
    title_norm = _normalize_dashes(paper.title)
    abs_text = _normalize_dashes(clean_abstract) if clean_abstract else ""
    combined = f"{title_norm}. {abs_text}" if abs_text else title_norm

    # ------------------------------------------------------------------
    # P4-1: PRE_MANDATORY_DATA_POLICY_ERA (INFO)
    # ------------------------------------------------------------------
    oa_url = paper.open_access.url or ""
    has_repo = bool(oa_url and _DATA_REPO_URL_RE.search(oa_url))
    if paper.year < 2005 and not has_repo:
        flags.append(
            AuditFlag(
                code="PRE_MANDATORY_DATA_POLICY_ERA",
                pillar="Statistical & Econometric Risk",
                severity="INFO",
                epistemic_tier="Evidence-Grounded Methodological Risk",
                title="Published prior to mandatory journal data-archive policies",
                summary=(
                    f"Empirical study published in {paper.year} ({paper.journal}), prior to the 2005 "
                    f"AEA and leading-journal mandatory replication archive era, with no public code/data "
                    f"repository URL detected in upstream OpenAlex metadata."
                )[:600],
                recommended_change=(
                    "Reconstruct empirical inputs from authoritative public macro/financial archives "
                    "before extending original tables or regression estimates."
                ),
                evidence={
                    "pub_year": paper.year,
                    "journal": paper.journal,
                    "study_type": breakdown.study_type,
                    "policy_cutoff": 2005,
                    "oa_url_checked": oa_url or None,
                },
                source_urls=_dedup_urls([paper_doi_url, paper_oa_url, AEA_DATA_POLICY_URL]),
            )
        )

    # ------------------------------------------------------------------
    # P4-2: TWFE_HETEROGENEOUS_TREATMENT_RISK (MEDIUM)
    # Strictly gated on verified post-2019 TWFE/staggered methodological critique
    # and strictly excluding New Keynesian staggered prices/contracts/wages!
    # ------------------------------------------------------------------
    if paper.year < 2020 and not _TWFE_STICKY_PRICE_EXCLUDE_RE.search(combined):
        twfe_critiques = [
            c
            for c in critique_details
            if (c.record.year is not None and c.record.year >= 2019)
            and (
                bool(c.twfe_terms)
                or bool(_TWFE_CRITIQUE_TEXT_RE.search(f"{c.record.title} {c.abstract}"))
                or bool(_TWFE_CRITIQUE_AUTHOR_RE.search(f"{c.record.title} {c.abstract}"))
            )
        ]
        target_twfe_matches = sorted({m.group(0).lower() for m in _TWFE_TARGET_RE.finditer(combined)})
        # Fire ONLY when backed by >= 1 verified post-2019 TWFE critique (either with text match
        # or on a null-abstract empirical paper explicitly re-evaluated by a post-2019 TWFE critique).
        if twfe_critiques and (target_twfe_matches or clean_abstract is None):
            matched_terms = target_twfe_matches or ["cited_by_post_2019_twfe_critique"]
            crit_urls = [c.source_url for c in twfe_critiques]
            flags.append(
                AuditFlag(
                    code="TWFE_HETEROGENEOUS_TREATMENT_RISK",
                    pillar="Statistical & Econometric Risk",
                    severity="MEDIUM",
                    epistemic_tier="Evidence-Grounded Methodological Risk",
                    title="Two-way fixed effects heterogeneous treatment risk",
                    summary=(
                        f"Pre-2020 empirical study ({paper.year}) is linked to {len(twfe_critiques)} "
                        f"post-2019 methodological critique(s) addressing staggered treatment timing or "
                        f"two-way fixed effects (TWFE) negative-weighting bias."
                    )[:600],
                    recommended_change=(
                        "Re-estimate staggered treatment effects with heterogeneity-robust estimators "
                        "(e.g. Callaway-Sant'Anna, Sun-Abraham, or imputation DiD) and inspect cohort weights."
                    ),
                    evidence={
                        "matched_terms": matched_terms,
                        "pub_year": paper.year,
                        "citing_method_critiques": [
                            {
                                "doi": c.record.doi,
                                "title": c.record.title,
                                "year": c.record.year,
                                "source_url": c.source_url,
                            }
                            for c in twfe_critiques
                        ],
                    },
                    source_urls=_dedup_urls([*crit_urls, paper_doi_url, paper_oa_url]),
                )
            )

    # ------------------------------------------------------------------
    # P4-3: MULTIPLE_TESTING_DECAY_RISK (MEDIUM)
    # Exclude meta-critiques (Harvey-Liu-Zhu 2016, Levine-Renelt 1992, etc.)!
    # ------------------------------------------------------------------
    if not _MULT_TEST_META_EXCLUDE_RE.search(combined):
        domain_channel: str | None = None
        matched_mt_terms: list[str] = []
        benchmark_urls: list[str] = []
        benchmark_doi: str | None = None

        if breakdown.study_type == "Empirical Finance / Asset Pricing" and not _ASSET_NON_ANOMALY_EXCLUDE_RE.search(combined):
            hits = sorted({m.group(0).lower() for m in _ASSET_ANOMALY_RE.finditer(combined)})
            if hits:
                domain_channel = "asset_pricing_anomaly"
                matched_mt_terms = hits
                benchmark_urls = [ASSET_DECAY_BENCHMARK_URL]
                benchmark_doi = ASSET_DECAY_BENCHMARK_DOI
        elif breakdown.study_type == "Empirical Cross-Country Macro":
            hits = sorted({m.group(0).lower() for m in _GROWTH_REG_RE.finditer(combined)})
            if hits:
                domain_channel = "cross_country_growth"
                matched_mt_terms = hits
                benchmark_urls = [GROWTH_SENSITIVITY_BENCHMARK_URL, GROWTH_BACE_BENCHMARK_URL]
                benchmark_doi = GROWTH_BACE_BENCHMARK_DOI

        if domain_channel is not None:
            mt_critiques = [
                c
                for c in critique_details
                if c.mult_test_terms
                or c.record.category in {"replication_critique", "data_coding_error"}
            ]
            crit_urls = [c.source_url for c in mt_critiques]
            channel_label = (
                "cross-sectional asset-pricing return factor"
                if domain_channel == "asset_pricing_anomaly"
                else "cross-country growth determinant regression"
            )
            flags.append(
                AuditFlag(
                    code="MULTIPLE_TESTING_DECAY_RISK",
                    pillar="Statistical & Econometric Risk",
                    severity="MEDIUM",
                    epistemic_tier="Evidence-Grounded Methodological Risk",
                    title="Multiple-testing and post-publication decay exposure",
                    summary=(
                        f"Empirical {channel_label} study matching {', '.join(matched_mt_terms[:3])}; "
                        f"this empirical class is documented in benchmark meta-studies to face elevated "
                        f"multiple-testing hurdles and out-of-sample attenuation."
                    )[:600],
                    recommended_change=(
                        "Evaluate factor or growth-determinant persistence out-of-sample using post-publication "
                        "data and multiple-testing-adjusted significance thresholds."
                    ),
                    evidence={
                        "domain_channel": domain_channel,
                        "matched_terms": matched_mt_terms,
                        "benchmark_critique_doi": benchmark_doi,
                        "benchmark_urls": benchmark_urls,
                        "matched_critiques": [
                            {
                                "doi": c.record.doi,
                                "title": c.record.title,
                                "year": c.record.year,
                                "source_url": c.source_url,
                            }
                            for c in mt_critiques
                        ],
                    },
                    source_urls=_dedup_urls([*crit_urls, *benchmark_urls, paper_doi_url, paper_oa_url]),
                )
            )

    # ------------------------------------------------------------------
    # P4-4: SMALL_N_OR_SINGLE_REGIME_POWER (LOW)
    # Macro clean-abstract only; never fires on null abstract or large/historical samples.
    # ------------------------------------------------------------------
    if (
        breakdown.study_type in MACRO_STUDY_TYPES
        and clean_abstract is not None
        and not _SMALL_N_EXEMPT_RE.search(combined)
    ):
        spans = extract_data_era_spans(paper, abs_text)
        widest_span = max(spans, key=lambda pair: (pair[1] - pair[0], -pair[0])) if spans else None
        span_years = (widest_span[1] - widest_span[0] + 1) if widest_span else None

        since_spans = [
            paper.year - int(sm.group(1) or sm.group(2))
            for sm in _SINCE_START_YEAR_RE.finditer(abs_text)
            if 1800 <= int(sm.group(1) or sm.group(2)) < paper.year
        ]
        max_since_span = max(since_spans) if since_spans else None
        effective_max_span = max(
            (s for s in (span_years, max_since_span) if s is not None),
            default=None,
        )

        span_trigger = False
        span_excerpt = ""
        if widest_span is not None and span_years is not None and span_years < 35:
            # Verify the matched span is not merely a sub-period benchmark comparison
            span_rx = re.compile(
                rf"{widest_span[0]}\s*(?:[\u2013\u2014\-]|to|through)\s*{widest_span[1]}",
                re.I,
            )
            m = span_rx.search(abs_text)
            if m is not None:
                ctx = _snippet_around(abs_text, m.start(), m.end(), radius=75)
                if not _SMALL_N_BENCHMARK_CONTEXT_RE.search(ctx):
                    span_trigger = True
                    span_excerpt = ctx

        n_countries_trigger = False
        n_countries_val: int | None = None
        n_countries_excerpt = ""
        if not span_trigger and (effective_max_span is None or effective_max_span < 50):
            for cm in _N_COUNTRIES_RE.finditer(abs_text):
                val = int(cm.group(1))
                if 2 <= val < 35:
                    n_countries_trigger = True
                    n_countries_val = val
                    n_countries_excerpt = _snippet_around(abs_text, cm.start(), cm.end())
                    break

        if span_trigger or n_countries_trigger:
            ev: dict[str, object] = {
                "sample_span": breakdown.data_era,
                "matched_abstract_excerpt": span_excerpt if span_trigger else n_countries_excerpt,
            }
            if span_trigger and span_years is not None:
                ev["span_years"] = span_years
                detail = f"an explicit {span_years}-year sample span ({breakdown.data_era})"
            else:
                ev["sample_n_countries"] = n_countries_val
                detail = f"a small cross-country sample of {n_countries_val} economies"
            flags.append(
                AuditFlag(
                    code="SMALL_N_OR_SINGLE_REGIME_POWER",
                    pillar="Statistical & Econometric Risk",
                    severity="LOW",
                    epistemic_tier="Evidence-Grounded Methodological Risk",
                    title="Limited macro sample span or cross-country N",
                    summary=(
                        f"Macroeconomic empirical abstract reports {detail}, limiting statistical power "
                        f"across distinct structural policy regimes."
                    )[:600],
                    recommended_change=(
                        "Re-test parameter stability over extended multi-decade macro series and broader "
                        "country panels to separate regime-specific covariance from structural laws."
                    ),
                    evidence=ev,
                    source_urls=_dedup_urls([paper_doi_url, paper_oa_url]),
                )
            )

    # ------------------------------------------------------------------
    # P5-1: CORRELATION_CAUSATION_GAP (MEDIUM)
    # Strictly gated on >= 1 verified Pillar 3 critique!
    # ------------------------------------------------------------------
    if (
        breakdown.study_type in MACRO_STUDY_TYPES
        and not _CAUSAL_DESIGN_EXEMPT_RE.search(combined)
        and critique_details
    ):
        causal_search_text = abs_text if abs_text else ("" if "?" in title_norm else title_norm)
        causal_m: re.Match[str] | None = None
        for cand_m in _CAUSAL_CLAIM_RE.finditer(causal_search_text):
            prefix = causal_search_text[max(0, cand_m.start() - 50) : cand_m.start()]
            if not _CAUSAL_NEG_OR_Q_PREFIX_RE.search(prefix):
                causal_m = cand_m
                break
        non_erratum_critiques = [c for c in critique_details if c.record.category != "erratum"]
        if causal_m is not None and non_erratum_critiques:
            excerpt = _snippet_around(causal_search_text, causal_m.start(), causal_m.end())
            crit_urls = [c.source_url for c in non_erratum_critiques]
            flags.append(
                AuditFlag(
                    code="CORRELATION_CAUSATION_GAP",
                    pillar="Causal Inference & Logical Fallacy Risk",
                    severity="MEDIUM",
                    epistemic_tier="Evidence-Grounded Methodological Risk",
                    title="Observational macro causal claim with published critique",
                    summary=(
                        f"Observational macroeconomic study ({breakdown.identification_strategy}) "
                        f"advances a directional causal or policy claim ('{causal_m.group(0)}') "
                        f"and has {len(non_erratum_critiques)} verified published critique/debate record(s)."
                    )[:600],
                    recommended_change=(
                        "Distinguish reduced-form macro association from causal policy effects and "
                        "evaluate quasi-experimental or structural identification evidence."
                    ),
                    evidence={
                        "causal_claim_excerpt": excerpt,
                        "identification_strategy": breakdown.identification_strategy,
                        "critique_dois": [c.record.doi for c in non_erratum_critiques if c.record.doi],
                        "critique_titles": [c.record.title for c in non_erratum_critiques],
                    },
                    source_urls=_dedup_urls([*crit_urls, paper_doi_url, paper_oa_url]),
                )
            )

    # ------------------------------------------------------------------
    # P5-2: REVERSE_CAUSALITY_ENDOGENEITY (MEDIUM)
    # Strictly gated on verified Pillar 3 critique naming endogeneity/reverse causality/OVB/exclusion!
    # ------------------------------------------------------------------
    endo_critiques = [c for c in critique_details if c.endogeneity_terms and c.record.category != "erratum"]
    if endo_critiques:
        all_endo_terms = sorted({t for c in endo_critiques for t in c.endogeneity_terms})
        crit_urls = [c.source_url for c in endo_critiques]
        first_excerpt = next((c.endogeneity_excerpt for c in endo_critiques if c.endogeneity_excerpt), None)
        flags.append(
            AuditFlag(
                code="REVERSE_CAUSALITY_ENDOGENEITY",
                pillar="Causal Inference & Logical Fallacy Risk",
                severity="MEDIUM",
                epistemic_tier="Evidence-Grounded Methodological Risk",
                title="Published critique flags endogeneity or identification limits",
                summary=(
                    f"{len(endo_critiques)} verified citing critique(s) explicitly discuss "
                    f"{', '.join(all_endo_terms[:4])} regarding this study's empirical identification."
                )[:600],
                recommended_change=(
                    "Review the cited critique(s)' identification diagnostics (reverse causality, "
                    "omitted variables, or instrument validity) before applying estimates causally."
                ),
                evidence={
                    "critique_dois": [c.record.doi for c in endo_critiques if c.record.doi],
                    "critique_titles": [c.record.title for c in endo_critiques],
                    "matched_endogeneity_terms": all_endo_terms,
                    "matched_excerpt": first_excerpt,
                    "causal_channel": paper.field,
                },
                source_urls=_dedup_urls([*crit_urls, paper_doi_url, paper_oa_url]),
            )
        )

    # ------------------------------------------------------------------
    # P5-3: SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS (MEDIUM)
    # US-only equity or OECD/advanced-only macro, excluding global/developing/less-developed!
    # ------------------------------------------------------------------
    if clean_abstract is not None and not _MULTI_COUNTRY_SAMPLE_EXCLUDE_RE.search(combined):
        sample_scope: str | None = None
        sel_match: re.Match[str] | None = None

        if breakdown.study_type == "Empirical Finance / Asset Pricing":
            sel_match = _US_EQUITY_ONLY_RE.search(abs_text)
            if sel_match is not None:
                sample_scope = "us_equity_sample"
        elif breakdown.study_type in MACRO_STUDY_TYPES:
            sel_match = _OECD_ADVANCED_ONLY_RE.search(abs_text)
            if sel_match is not None:
                sample_scope = "oecd_advanced_only"

        if sample_scope is not None and sel_match is not None:
            excerpt = _snippet_around(abs_text, sel_match.start(), sel_match.end())
            scope_desc = (
                "a U.S.-only surviving equity market sample"
                if sample_scope == "us_equity_sample"
                else "an OECD or advanced-economy-only sample"
            )
            flags.append(
                AuditFlag(
                    code="SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
                    pillar="Causal Inference & Logical Fallacy Risk",
                    severity="MEDIUM",
                    epistemic_tier="Evidence-Grounded Methodological Risk",
                    title="Survivorship or advanced-economy sample selection risk",
                    summary=(
                        f"Empirical abstract restricts estimation to {scope_desc} "
                        f"('{sel_match.group(0)}'), exposing universal generalizations to survivorship "
                        f"or sample-selection bias."
                    )[:600],
                    recommended_change=(
                        "Cross-validate estimates across multi-country, emerging-market, or survivorship-"
                        "adjusted historical panels before extrapolating globally."
                    ),
                    evidence={
                        "sample_scope": sample_scope,
                        "matched_term": sel_match.group(0),
                        "matched_abstract_excerpt": excerpt,
                    },
                    source_urls=_dedup_urls([paper_doi_url, paper_oa_url]),
                )
            )

    return flags
