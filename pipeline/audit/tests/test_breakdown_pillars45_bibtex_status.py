"""Unit & regression tests for study breakdown hygiene, Pillars 4-5 calibration, BibTeX, and audit_status."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from audit_1000 import load_corpus
from bibtex import escape_latex, generate_bibtex, protect_title_acronyms, validate_bibtex
from breakdown import (
    _DANGLING_TAIL_WORDS,
    _KNOWN_LEADING_ACRONYMS,
    _TERMINAL_PUNCT_RE,
    PURE_SURVEY_JOURNALS,
    PURE_THEORY_JOURNALS,
    build_study_breakdown,
    clean_abstract_for_nlp,
)
from critiques import P5_ENDOGENEITY_RX
from models import (
    EMPIRICAL_STUDY_TYPES,
    AuditFlag,
    AuditRecord,
    CritiqueDetail,
    PublishedCritiqueRecord,
    RawYearCount,
    ReferenceAudit,
)
from pillars_45 import evaluate_pillars_4_and_5
from status import compute_audit_status, compute_highest_severity

CORPUS_PATH = Path(__file__).resolve().parents[3] / "data" / "intermediate" / "corpus_1000.json"


@pytest.fixture(scope="module")
def corpus_by_rank():
    papers, _ = load_corpus(CORPUS_PATH)
    return {p.rank: p for p in papers}


def test_abstract_hygiene_edge_cases(corpus_by_rank) -> None:
    # #7 Solow 1956: QJE TOC-only abstract
    clean_7, tag_7 = clean_abstract_for_nlp(corpus_by_rank[7].abstract)
    assert clean_7 is None and tag_7 == "toc_only"

    # #47 Solow 1957 & #105 Samuelson 1954: Russian Cyrillic (>15%)
    assert clean_abstract_for_nlp(corpus_by_rank[47].abstract) == (None, "non_english")
    assert clean_abstract_for_nlp(corpus_by_rank[105].abstract) == (None, "non_english")

    # #123 Nash 1950: English with minor OCR Cyrillic lookalike glyphs (<15%) -> preserved clean!
    clean_123, tag_123 = clean_abstract_for_nlp(corpus_by_rank[123].abstract)
    assert clean_123 is not None and tag_123 == "clean"

    # #213 Kahneman 2003: Amos Tversky (1937-1996) lifespan MUST NOT become data_era!
    bd_213, _, _, _, _ = build_study_breakdown(corpus_by_rank[213])
    assert "1937" not in bd_213.data_era
    assert bd_213.study_type == "Review / Survey & Synthesis"

    # #318 Lucas 1978: ALL-CAPS opening normalized
    clean_318, tag_318 = clean_abstract_for_nlp(corpus_by_rank[318].abstract)
    assert tag_318 == "clean" and clean_318 is not None
    assert not clean_318.startswith("THIS PAPER IS A")

    # #672 Hahn, Todd & Van der Klaauw 2001: leading "Ž. " stripped
    clean_672, tag_672 = clean_abstract_for_nlp(corpus_by_rank[672].abstract)
    assert tag_672 == "clean" and clean_672 is not None
    assert not clean_672.startswith("\u017d")

    # #682 Brynjolfsson 1993: OCR spaced-letter garbage truncated cleanly (abbreviation-safe!)
    clean_682, tag_682 = clean_abstract_for_nlp(corpus_by_rank[682].abstract)
    assert tag_682 == "clean" and clean_682 is not None
    assert "B u s i n e s s" not in clean_682
    assert clean_682.endswith("little understood.")

    # Synthetic 2-sentence OCR prefix preserves both complete sentences without cutting on U.S.
    synth_ocr, synth_tag = clean_abstract_for_nlp(
        "Technology investment in the U.S. economy rose rapidly. Productivity measurement remained "
        "difficult across services. B u s i n e s s T a b l e 1"
    )
    assert synth_tag == "clean" and synth_ocr is not None
    assert "in the U.S. economy rose rapidly." in synth_ocr
    assert "Productivity measurement remained difficult across services." in synth_ocr

    # #737 Frenken et al. 2007: self-citation header and Spanish bilingual tail stripped
    clean_737, tag_737 = clean_abstract_for_nlp(corpus_by_rank[737].abstract)
    assert tag_737 == "clean" and clean_737 is not None
    assert not clean_737.startswith("Frenken K.")
    assert "En los Pa" not in clean_737

    # #973 Stock & Watson 2002: contiguous subperiods 1960-1983 + 1984-2001 merged to 1960-2001
    bd_973, _, clean_973, _, has_era_973 = build_study_breakdown(corpus_by_rank[973])
    assert has_era_973 is True
    assert bd_973.data_era == "1960\u20132001"
    p45_973 = evaluate_pillars_4_and_5(corpus_by_rank[973], bd_973, clean_973, [])
    assert "SMALL_N_OR_SINGLE_REGIME_POWER" not in {f.code for f in p45_973}


def test_zero_false_positives_on_theory_econometrics_surveys_and_controls(corpus_by_rank) -> None:
    # Iconic theory, econometrics, survey, and Calvo staggered-prices + Harvey-Liu-Zhu 2016
    zero_fp_ranks = [
        1,    # Jensen & Meckling 1976 (Theoretical Model)
        7,    # Solow 1956 (Theoretical Model)
        8,    # Black & Scholes 1973 (Theoretical Model)
        12,   # Fama 1970 (Review / Survey)
        18,   # White 1980 (Econometric Theory)
        29,   # Newey & West 1987 (Econometric Theory)
        69,   # Bertrand, Duflo & Mullainathan 2004 (Econometric Theory)
        108,  # Calvo 1983 "Staggered prices" (Theoretical Model)
        856,  # Harvey, Liu & Zhu 2016 (meta-critique of multiple testing)
    ]
    for r in zero_fp_ranks:
        paper = corpus_by_rank[r]
        bd, _, clean_abs, _, _ = build_study_breakdown(paper)
        flags = evaluate_pillars_4_and_5(paper, bd, clean_abs, [])
        assert flags == [], f"Unexpected Pillar 4-5 flags on rank #{r} ({paper.title}): {flags}"

    # Verify across ALL 1,000 papers: zero non-empirical papers EVER get Pillar 4-5 flags!
    for paper in corpus_by_rank.values():
        bd, _, clean_abs, _, _ = build_study_breakdown(paper)
        if bd.study_type not in EMPIRICAL_STUDY_TYPES:
            assert evaluate_pillars_4_and_5(paper, bd, clean_abs, []) == []


def test_pillars_45_critique_gated_rules(corpus_by_rank) -> None:
    # Reinhart & Rogoff 2010 (#442): CORRELATION_CAUSATION_GAP + REVERSE_CAUSALITY_ENDOGENEITY
    rr = corpus_by_rank[442]
    bd_rr, _, clean_rr, _, _ = build_study_breakdown(rr)

    # Without critiques -> neither critique-gated Pillar 5 flag may fire!
    no_crit_codes = {f.code for f in evaluate_pillars_4_and_5(rr, bd_rr, clean_rr, [])}
    assert "CORRELATION_CAUSATION_GAP" not in no_crit_codes
    assert "REVERSE_CAUSALITY_ENDOGENEITY" not in no_crit_codes

    # With verified critique naming endogeneity/reverse causality -> both fire with genuine prose!
    crit = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1093/cje/bet075",
            title="Does high public debt consistently stifle economic growth? A critique",
            year=2014,
            journal="Cambridge Journal of Economics",
            citations=1494,
            category="data_coding_error",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1093/cje/bet075",
        verified_via="B2a:author_pair",
        endogeneity_terms=["reverse causality"],
        endogeneity_excerpt="...concerns about reverse causality from slow growth to higher debt...",
    )
    with_crit_flags = evaluate_pillars_4_and_5(rr, bd_rr, clean_rr, [crit])
    with_crit_codes = {f.code for f in with_crit_flags}
    assert "CORRELATION_CAUSATION_GAP" in with_crit_codes
    assert "REVERSE_CAUSALITY_ENDOGENEITY" in with_crit_codes
    ccg_442 = next(f for f in with_crit_flags if f.code == "CORRELATION_CAUSATION_GAP")
    assert "median growth rates fall by one percent" in ccg_442.evidence["causal_claim_excerpt"].lower()
    assert "Growth in a Time of Debt" not in ccg_442.evidence["causal_claim_excerpt"]

    # #369 Burnside & Dollar (2000): genuine directional abstract claim with critique
    bd_369_paper = corpus_by_rank[369]
    bd_369, _, clean_369, _, _ = build_study_breakdown(bd_369_paper)
    crit_369 = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1257/0002828041464560",
            title="Aid, Policies, and Growth: Comment",
            year=2004,
            journal="American Economic Review",
            citations=1144,
            category="comment_reply",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1257/0002828041464560",
        verified_via="B1a:title_exact",
        fragility_excerpt="...the BD finding is not robust to the use of this additional data.",
    )
    flags_369 = evaluate_pillars_4_and_5(bd_369_paper, bd_369, clean_369, [crit_369])
    ccg_369 = next(f for f in flags_369 if f.code == "CORRELATION_CAUSATION_GAP")
    assert "has a positive impact on growth" in ccg_369.evidence["causal_claim_excerpt"].lower()


def test_bibtex_all_1000_valid_and_unique(corpus_by_rank) -> None:
    keys: set[str] = set()
    articles = 0
    techreports = 0
    for paper in corpus_by_rank.values():
        bib = generate_bibtex(paper)
        validate_bibtex(bib)
        header_key = bib.splitlines()[0].split("{", 1)[1].rstrip(",")
        keys.add(header_key)
        if bib.startswith("@techreport{"):
            techreports += 1
        elif bib.startswith("@article{"):
            articles += 1
        else:
            pytest.fail(f"Unexpected BibTeX entry type: {bib[:30]}")

    assert len(keys) == 1000
    assert articles == 988
    assert techreports == 12

    # Negative validation check
    with pytest.raises(ValueError, match="Unescaped"):
        validate_bibtex(
            "@article{bad-key,\n  author = {A & B},\n  title = {Test},\n  year = {2020},\n}"
        )


def test_audit_status_excludes_info_flags_from_method_threshold() -> None:
    def _mk_flag(code: str, severity: str, pillar: str = "Statistical & Econometric Risk") -> AuditFlag:
        return AuditFlag(
            code=code,
            pillar=pillar,  # type: ignore[arg-type]
            severity=severity,  # type: ignore[arg-type]
            epistemic_tier="Evidence-Grounded Methodological Risk",
            title="Test Flag Title",
            summary="Detailed evidence-grounded summary of test flag condition.",
            recommended_change="Verify methodological assumption before extrapolating.",
            evidence={"key": "value"},
            source_urls=["https://doi.org/10.1257/test.1"],
        )

    # 2 INFO flags MUST stay "Verified / Low Risk"!
    info_flags = [
        _mk_flag("PRE_MANDATORY_DATA_POLICY_ERA", "INFO"),
        _mk_flag("CITATION_METADATA_DISCREPANCY", "INFO", "Reference Integrity"),
    ]
    assert compute_audit_status(info_flags) == "Verified / Low Risk"
    assert compute_highest_severity(info_flags) == "INFO"

    # 1 MEDIUM method flag + 2 INFO flags MUST STILL stay "Verified / Low Risk"!
    one_med = [*info_flags, _mk_flag("MULTIPLE_TESTING_DECAY_RISK", "MEDIUM")]
    assert compute_audit_status(one_med) == "Verified / Low Risk"

    # 2 non-INFO method/comment flags -> "Regime Shifted / Method Flags"
    two_med = [
        *one_med,
        _mk_flag("SMALL_N_OR_SINGLE_REGIME_POWER", "LOW"),
    ]
    assert compute_audit_status(two_med) == "Regime Shifted / Method Flags"

    # Changes Needed / Contested beats Regime Shifted
    contested = [
        *two_med,
        _mk_flag("CONTESTED_REPLICATION_RECORD", "HIGH", "Published Critiques & Replications"),
    ]
    assert compute_audit_status(contested) == "Changes Needed / Contested"

    # Retracted / Major Data Error beats all
    critical = [
        *contested,
        _mk_flag("DOCUMENTED_DATA_CODING_ERROR", "CRITICAL", "Published Critiques & Replications"),
    ]
    assert compute_audit_status(critical) == "Retracted / Major Data Error"
    assert compute_highest_severity(critical) == "CRITICAL"


def test_pillars_45_iteration2_regressions(corpus_by_rank) -> None:
    # 1. #30 & #173 Fama-French match organically on 'book-to-market' via Unicode hyphen normalization
    for rank in (30, 173):
        p = corpus_by_rank[rank]
        bd, _, clean_abs, _, _ = build_study_breakdown(p)
        flags = evaluate_pillars_4_and_5(p, bd, clean_abs, [])
        mt = next(f for f in flags if f.code == "MULTIPLE_TESTING_DECAY_RISK")
        assert "book-to-market" in mt.evidence["matched_terms"]

    # 2. #274 Fama-French (1997) Industry costs of equity & #775 Daniel et al. (1997) excluded
    for rank in (274, 775, 856, 863):
        p = corpus_by_rank[rank]
        bd, _, clean_abs, _, _ = build_study_breakdown(p)
        codes = {f.code for f in evaluate_pillars_4_and_5(p, bd, clean_abs, [])}
        assert "MULTIPLE_TESTING_DECAY_RISK" not in codes, f"Unexpected MT flag on #{rank}"

    # 3. #994 Ball, Leigh & Loungani (2017) "since 1948" (69 yrs >= 50) exempt from SMALL_N
    p994 = corpus_by_rank[994]
    bd994, _, clean994, _, _ = build_study_breakdown(p994)
    codes994 = {f.code for f in evaluate_pillars_4_and_5(p994, bd994, clean994, [])}
    assert "SMALL_N_OR_SINGLE_REGIME_POWER" not in codes994

    # 4. Narrowed P5_ENDOGENEITY_RX rejects Brown & Warner (#489) "confounding the mean and median"
    assert P5_ENDOGENEITY_RX.findall("stems from confounding the mean and median of a distribution") == []
    assert P5_ENDOGENEITY_RX.findall("estimates suffer from confounding factors and omitted variable bias")

    # 5. TWFE_HETEROGENEOUS_TREATMENT_RISK fires on empirical DiD with post-2019 TWFE critique
    #    but NEVER fires on #108 Calvo (1983) staggered prices!
    twfe_crit = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1016/j.jeconom.2021.03.014",
            title="Difference-in-differences with variation in treatment timing",
            year=2021,
            journal="Journal of Econometrics",
            citations=2500,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1016/j.jeconom.2021.03.014",
        verified_via="B3:title_tokens_high",
        abstract="Two-way fixed effects estimators suffer from negative weights under staggered adoption.",
        twfe_terms=["two-way fixed effects", "negative weights"],
    )
    calvo = corpus_by_rank[108]
    bd_calvo, _, clean_calvo, _, _ = build_study_breakdown(calvo)
    assert evaluate_pillars_4_and_5(calvo, bd_calvo, clean_calvo, [twfe_crit]) == []

    # Synthetic empirical staggered-adoption DiD paper (<2020) DOES trigger TWFE flag
    p_emp = corpus_by_rank[281].model_copy(
        update={
            "year": 2012,
            "field": "Labor, Education & Demographics",
            "journal": "American Economic Review",
            "title": "Staggered Adoption of State School Reforms: Evidence from Panel Data",
            "abstract": "We estimate difference-in-differences models with two-way fixed effects using state panel data.",
        }
    )
    bd_emp, _, clean_emp, _, _ = build_study_breakdown(p_emp)
    assert bd_emp.study_type == "Empirical Micro / Causal"
    emp_codes = {f.code for f in evaluate_pillars_4_and_5(p_emp, bd_emp, clean_emp, [twfe_crit])}
    assert "TWFE_HETEROGENEOUS_TREATMENT_RISK" in emp_codes


def test_journal_and_classics_study_type_classification(corpus_by_rank) -> None:
    # 100% of JET & GEB (14/14) -> Theoretical Model
    theory_journal_papers = [p for p in corpus_by_rank.values() if p.journal in PURE_THEORY_JOURNALS]
    assert len(theory_journal_papers) == 14
    for p in theory_journal_papers:
        bd, _, _, _, _ = build_study_breakdown(p)
        assert bd.study_type == "Theoretical Model", f"#{p.rank} {p.journal}: got {bd.study_type}"

    # 100% of JEL & JES (36/36) -> Review / Survey & Synthesis
    survey_journal_papers = [p for p in corpus_by_rank.values() if p.journal in PURE_SURVEY_JOURNALS]
    assert len(survey_journal_papers) == 36
    for p in survey_journal_papers:
        bd, _, _, _, _ = build_study_breakdown(p)
        assert bd.study_type == "Review / Survey & Synthesis", f"#{p.rank} {p.journal}: got {bd.study_type}"

    # All 23 Iteration 1 flagged classics + key empirical anchors
    expected_types = {
        366: "Econometric Theory & Methods",
        543: "Econometric Theory & Methods",
        370: "Theoretical Model",
        411: "Theoretical Model",
        792: "Theoretical Model",
        505: "Theoretical Model",
        730: "Theoretical Model",
        159: "Theoretical Model",
        163: "Theoretical Model",
        191: "Theoretical Model",
        192: "Theoretical Model",
        220: "Theoretical Model",
        101: "Theoretical Model",
        129: "Theoretical Model",
        51: "Theoretical Model",
        703: "Theoretical Model",
        749: "Theoretical Model",
        800: "Theoretical Model",
        68: "Theoretical Model",
        201: "Theoretical Model",
        632: "Theoretical Model",
        496: "Theoretical Model",
        281: "Empirical Micro / Causal",
        56: "Empirical Cross-Country Macro",
        104: "Empirical Finance / Asset Pricing",
        228: "Experimental / Behavioral",
        308: "Empirical Finance / Asset Pricing",
        433: "Empirical Finance / Asset Pricing",
        482: "Empirical Finance / Asset Pricing",
        664: "Empirical Corporate Finance",
    }
    for rank, expected in expected_types.items():
        bd, _, _, _, _ = build_study_breakdown(corpus_by_rank[rank])
        assert bd.study_type == expected, (
            f"Rank #{rank} ({corpus_by_rank[rank].title}): expected {expected}, got {bd.study_type}"
        )


def test_iteration3_pure_model_classics_and_empirical_guards(corpus_by_rank) -> None:
    # All 8 pure-model classics must classify as Theoretical Model with zero Pillar 4-5 flags
    pure_model_ranks = (166, 197, 450, 470, 546, 849, 855, 920)
    for rank in pure_model_ranks:
        p = corpus_by_rank[rank]
        bd, _, clean_abs, _, _ = build_study_breakdown(p)
        assert bd.study_type == "Theoretical Model", (
            f"Rank #{rank} ({p.title}): expected Theoretical Model, got {bd.study_type}"
        )
        assert evaluate_pillars_4_and_5(p, bd, clean_abs, []) == []

    # Calibrated / estimated / empirical papers with "model" in abstract MUST stay empirical
    empirical_guard_ranks = (14, 35, 179, 286, 369, 442, 630, 656, 665, 902)
    for rank in empirical_guard_ranks:
        p = corpus_by_rank[rank]
        bd, _, _, _, _ = build_study_breakdown(p)
        assert bd.study_type in EMPIRICAL_STUDY_TYPES, (
            f"Rank #{rank} ({p.title}) wrongly flipped to {bd.study_type}"
        )


def test_full_1000_paper_breakdown_hygiene_zero_defects(corpus_by_rank) -> None:
    # Targeted spot checks (Iter 2 + Iter 3 Class C)
    clean_38, tag_38 = clean_abstract_for_nlp(corpus_by_rank[38].abstract)
    assert clean_38 is None and tag_38 == "toc_only"

    bd_503, short_503, clean_503, _, _ = build_study_breakdown(corpus_by_rank[503])
    assert clean_503 is not None and clean_503.startswith("The asymptotic")
    assert bd_503.core_claim.startswith("The asymptotic")

    bd_191, short_191, _, _, _ = build_study_breakdown(corpus_by_rank[191])
    assert _TERMINAL_PUNCT_RE.search(short_191)
    assert _TERMINAL_PUNCT_RE.search(bd_191.core_claim)

    bd_792, short_792, clean_792, _, _ = build_study_breakdown(corpus_by_rank[792])
    assert clean_792 is not None and clean_792.startswith("From its very")
    assert ".." not in bd_792.core_claim

    bd_296, _, clean_296, _, _ = build_study_breakdown(corpus_by_rank[296])
    assert clean_296 is not None and clean_296.startswith("Ost ")

    bd_988, short_988, _, _, _ = build_study_breakdown(corpus_by_rank[988])
    assert "in the U.S." in bd_988.core_claim and "in the U.S." in short_988

    # Iter 3 Class C: ALL-CAPS openers (#92, #880, #606, #918)
    bd_92, short_92, _, _, _ = build_study_breakdown(corpus_by_rank[92])
    assert bd_92.core_claim.startswith("Culture, tradition, and overt discrimination ")
    assert short_92.startswith("Culture, tradition, and overt discrimination ")

    bd_880, short_880, _, _, _ = build_study_breakdown(corpus_by_rank[880])
    assert bd_880.core_claim.startswith("A recent paper Black and Scholes")
    assert short_880.startswith("A recent paper Black and Scholes")

    bd_606, short_606, _, _, _ = build_study_breakdown(corpus_by_rank[606])
    assert bd_606.core_claim.startswith("In Booms and Depressions")
    assert short_606.startswith("In Booms and Depressions")

    bd_918, short_918, _, _, _ = build_study_breakdown(corpus_by_rank[918])
    assert bd_918.core_claim.startswith("In 1987, the unemployment rate")
    assert short_918.startswith("In 1987, the unemployment rate")

    bd_907, short_907, _, _, _ = build_study_breakdown(corpus_by_rank[907])
    assert bd_907.core_claim.startswith("In his survey on rational expectations, R. Shiller")
    assert "HIS SURVEY" not in bd_907.core_claim and "HIS SURVEY" not in short_907

    # Iter 3 Class C: Preprint date / forthcoming headers (#102, #405) + synthetic
    bd_102, short_102, _, _, _ = build_study_breakdown(corpus_by_rank[102])
    assert bd_102.core_claim.startswith("Output per worker varies enormously across countries.")
    assert "---" not in short_102 and not short_102.endswith("we\u2026")

    bd_405, short_405, _, _, _ = build_study_breakdown(corpus_by_rank[405])
    assert bd_405.core_claim.startswith("New data show that countries")
    assert short_405.startswith("New data show that countries")

    synth_banner, synth_b_tag = clean_abstract_for_nlp(
        "January 2004 Forthcoming, Journal of Political Economy The results show strong persistence in wages."
    )
    assert synth_b_tag == "clean" and synth_banner == "The results show strong persistence in wages."

    # Iter 3 Class C: Missing-space sentence merges (#358, #69) & OCR corruption (#482, #128)
    bd_358, short_358, _, _, _ = build_study_breakdown(corpus_by_rank[358])
    assert "resources. A unique" in bd_358.core_claim
    assert short_358.endswith("limited resources.")

    bd_69, _, clean_69, _, _ = build_study_breakdown(corpus_by_rank[69])
    assert clean_69 is not None and "introduce4s. This is" in clean_69

    bd_482, short_482, _, _, _ = build_study_breakdown(corpus_by_rank[482])
    assert "~" not in bd_482.core_claim and "~" not in short_482
    assert short_482.startswith("An efficient markets model")

    _, short_128, _, _, _ = build_study_breakdown(corpus_by_rank[128])
    assert "GD?" not in short_128

    # Iter 3 Class C: Dangling ellipsis tails (#640, #97, #37)
    _, short_640, _, _, _ = build_study_breakdown(corpus_by_rank[640])
    assert short_640.endswith("time variation\u2026")
    _, short_97, _, _, _ = build_study_breakdown(corpus_by_rank[97])
    assert "(1)" not in short_97
    _, short_37, _, _, _ = build_study_breakdown(corpus_by_rank[37])
    assert not short_37.endswith("'\u2026")

    # Exhaustive 1,000-paper hygiene invariant scan
    cyrillic_re = re.compile(r"[\u0400-\u04FF]")
    spaced_ocr_re = re.compile(r"(?:\b[A-Za-z]\s+){4,}[A-Za-z]\b")
    multi_caps_re = re.compile(r"\b([A-Z]{2,}(?:(?:,\s+|\s+)[A-Z]{2,}){1,8})\b")
    single_caps_re = re.compile(r"^([A-Z]{2,})(?=\s+[a-zA-Z0-9])")
    month_banner_re = re.compile(
        r"^(?:January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+(?:\d{1,2},?\s+)?(?:19|20)\d{2}\b"
    )
    period_merge_re = re.compile(r"[a-z0-9]{2,}\.[A-Z](?:[a-z]|\s+[a-z])")
    list_enum_ellipsis_re = re.compile(r"\((?:\d+|[a-z]|[ivx]+)\)\u2026$", re.I)
    bad_punct_ellipsis_re = re.compile(r"[,;:\-\u2013\u2014'\"\u2019(\[]\u2026$")
    legit_lowercase_ranks = {107, 371}  # z-Tree, van Rooij et al.

    for rank, paper in corpus_by_rank.items():
        bd, short, _, _, _ = build_study_breakdown(paper)
        for label, text in (("core_claim", bd.core_claim), ("core_claim_short", short)):
            assert "This chapter contains section" not in text, f"#{rank} {label} chapter TOC leak"
            assert not cyrillic_re.search(text), f"#{rank} {label} Cyrillic leak: {text[:80]}"
            assert "  " not in text, f"#{rank} {label} double space"
            assert not re.search(r"(?<!\.)\.\.(?!\.)", text), f"#{rank} {label} double period: {text}"
            assert not spaced_ocr_re.search(text), f"#{rank} {label} spaced OCR: {text}"
            assert not month_banner_re.match(text), f"#{rank} {label} preprint header: {text[:60]}"
            assert not period_merge_re.search(text), f"#{rank} {label} period merge: {text}"
            assert "~" not in text, f"#{rank} {label} OCR tilde leak: {text}"
            assert "---" not in text, f"#{rank} {label} raw triple hyphen: {text}"
            assert _TERMINAL_PUNCT_RE.search(text), f"#{rank} {label} missing terminal punct: {text}"
            if rank not in legit_lowercase_ranks:
                assert not text[0].islower(), f"#{rank} {label} lowercase start: {text[:60]}"
            for mc in multi_caps_re.finditer(text[:80]):
                toks = [t.rstrip(",") for t in mc.group(1).split()]
                assert not all(t not in _KNOWN_LEADING_ACRONYMS for t in toks), (
                    f"#{rank} {label} multi-word ALL-CAPS span '{mc.group(1)}': {text[:80]}"
                )
            lead_caps = single_caps_re.match(text)
            if lead_caps is not None:
                assert lead_caps.group(1) in _KNOWN_LEADING_ACRONYMS, (
                    f"#{rank} {label} unnormalized ALL-CAPS lead: {text[:40]}"
                )
            if text.endswith("\u2026"):
                assert not list_enum_ellipsis_re.search(text), f"#{rank} {label} list enum tail: {text}"
                assert not bad_punct_ellipsis_re.search(text), f"#{rank} {label} bad punct tail: {text}"
                last_word = text[:-1].split()[-1].lower().strip(".,;:-()\"'\u201c\u201d\u2018\u2019")
                assert last_word not in _DANGLING_TAIL_WORDS, (
                    f"#{rank} {label} dangling tail word '{last_word}': {text}"
                )
        assert len(short) <= 180


def test_bibtex_ma_acronym_and_pydantic_strict_int() -> None:
    assert protect_title_acronyms(escape_latex("M&A Waves")) == "{M\\&A} Waves"

    with pytest.raises(ValidationError):
        RawYearCount(year=True, count=10)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ReferenceAudit(
            crossref_reference_count=True,  # type: ignore[arg-type]
            openalex_reference_count=10,
            refs_with_doi=5,
            age_adjusted_exempt=False,
        )
    with pytest.raises(ValidationError):
        PublishedCritiqueRecord(
            title="Test Critique",
            citations=True,  # type: ignore[arg-type]
            category="replication_critique",
            source="crossref_openalex",
        )
    with pytest.raises(ValidationError):
        AuditRecord(
            rank=True,  # type: ignore[arg-type]
            slug="doe-2020-test",
            doi="10.1257/test.1",
            paper_id="W123456",
            study_type="Theoretical Model",
            core_claim_short="A concise grounded claim about theoretical equilibria.",
            breakdown={  # type: ignore[arg-type]
                "study_type": "Theoretical Model",
                "identification_strategy": "Theoretical / Axiomatic Proof",
                "data_era": "Published 2020 (Theoretical / Methodological)",
                "core_claim": "A concise grounded claim about theoretical equilibria in economics.",
                "key_variables": ["Equilibrium", "Incentives"],
            },
            reference_audit=ReferenceAudit(
                crossref_reference_count=0,
                openalex_reference_count=0,
                refs_with_doi=0,
                age_adjusted_exempt=True,
            ),
            audit_status="Verified / Low Risk",
            flag_count=0,
            has_retraction=False,
            cites_retracted_count=0,
            critique_count=0,
            bibtex="@article{doe-2020-test,\n  author = {Doe},\n  title = {Test},\n  journal = {AER},\n  year = {2020},\n}",
            audited_at="2026-12-30T00:00:00Z",
        )
