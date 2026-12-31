"""Unit & anti-cheating tests for Pillar 3 critique discovery, binding, 1-hop reply, EJW/I4R & dedup."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
from pytest_httpx import HTTPXMock

from critiques import (
    COMMENT_REPLY_TITLE_RX,
    CRITIQUE_OR_REPLY_OR_ERRATUM_RX,
    P5_ENDOGENEITY_RX,
    BulkRegistryItem,
    _has_wrong_parenthetical_year,
    _verify_candidates_for_paper,
    build_pillar3_flags,
    check_direct_target_binding,
    classify_critique_category,
    deduplicate_critiques,
    distinct_paper_surnames,
    match_bulk_registries,
    parse_ejw_abstract_html,
    parse_ejw_index_html,
    parse_i4r_papers_html,
)
from http_cache import AuditCache, PoliteHttpClient
from models import (
    CritiqueDetail,
    PublishedCritiqueRecord,
    RawAuthor,
    RawCitations,
    RawCorpusPaper,
    RawOpenAccess,
    RawYearCount,
)


def _paper(
    title: str,
    authors: list[str],
    year: int,
    doi: str = "10.1257/aer.test.1",
    paper_id: str = "W9000000001",
    journal: str = "American Economic Review",
) -> RawCorpusPaper:
    return RawCorpusPaper(
        rank=100,
        slug="test-paper-slug",
        paper_id=paper_id,
        doi=doi,
        nber_wp_id=None,
        repec_handle=None,
        title=title,
        authors=[RawAuthor(name=a) for a in authors],
        authors_short=authors[0],
        year=year,
        decade=f"{(year // 10) * 10}s",
        journal=journal,
        issn="0002-8282",
        repec_journal_if=86.0,
        field="Macroeconomic Growth & Institutions",
        primary_topic="Economic Growth",
        citations=RawCitations(
            openalex=5000,
            crossref=3000,
            repec=1000,
            fwci=50.0,
            percentile=1.0,
            citation_velocity=200.0,
            counts_by_year=[RawYearCount(year=2025, count=100)],
        ),
        abstract=None,
        open_access=RawOpenAccess(is_oa=False, status="closed", url=None),
        referenced_works_count_oa=10,
        referenced_works_oa=[],
        is_retracted_oa=False,
        is_pulled_oa=False,
        pull_notice_works_oa=[],
        flagship_replication_ids=[],
        sources_matched=["crossref", "openalex"],
    )


def test_zero_hardcoded_corpus_dois_in_production_code() -> None:
    """Anti-cheating invariant: ZERO DOIs from corpus_1000.json may appear in pipeline/audit/*.py."""
    audit_dir = Path(__file__).resolve().parents[1]
    corpus_path = audit_dir.parents[1] / "data" / "intermediate" / "corpus_1000.json"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    corpus_dois = {p["doi"].lower() for p in corpus}
    doi_rx = re.compile(r"10\.\d{4,9}/[^\s\"'\\]+", re.I)

    offenders: list[tuple[str, str]] = []
    for py_file in sorted(audit_dir.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        for m in doi_rx.finditer(source):
            found = m.group(0).rstrip(".,);:]}").lower()
            if found in corpus_dois:
                offenders.append((py_file.name, found))

    assert offenders == [], f"Found hardcoded corpus DOIs in production code: {offenders}"


def test_distinct_surnames_deduplicates_identical_names() -> None:
    p = _paper("Purchasing Power Parity Debate", ["Alan M. Taylor", "Mark P. Taylor"], 2004)
    assert distinct_paper_surnames(p) == ["taylor"]


def test_binding_rules_and_negative_controls() -> None:
    # B1a exact title + Comment
    p_ajr = _paper(
        "The Colonial Origins of Comparative Development: An Empirical Investigation",
        ["Daron Acemoglu", "Simon Johnson", "James A. Robinson"],
        2001,
    )
    assert (
        check_direct_target_binding(
            p_ajr,
            distinct_paper_surnames(p_ajr),
            "The Colonial Origins of Comparative Development: An Empirical Investigation: Comment",
            "We examine mortality data issues in settler mortality rates.",
            ["albouy"],
        )
        == "B1a:title_exact"
    )

    # B2a author pair with abstract topic overlap
    p_rr = _paper("Growth in a Time of Debt", ["Carmen M. Reinhart", "Kenneth S. Rogoff"], 2010)
    assert (
        check_direct_target_binding(
            p_rr,
            distinct_paper_surnames(p_rr),
            "Does high public debt consistently stifle economic growth? A critique of Reinhart and Rogoff",
            "We replicate Reinhart and Rogoff (2010) and find coding errors in public debt growth.",
            ["herndon", "ash", "pollin"],
        )
        == "B2a:author_pair"
    )

    # B3 high content-token overlap with stem-safe "replicating"
    p_kt = _paper(
        "Prospect Theory: An Analysis of Decision under Risk",
        ["Daniel Kahneman", "Amos Tversky"],
        1979,
    )
    assert (
        check_direct_target_binding(
            p_kt,
            distinct_paper_surnames(p_kt),
            "Replicating patterns of prospect theory for decision under risk",
            "",
            ["ruggeri"],
        )
        == "B3:title_tokens_high"
    )

    # Negative controls: MUST NOT bind!
    # 1. "emergency response" must NOT match bare response
    assert (
        check_direct_target_binding(
            p_kt,
            distinct_paper_surnames(p_kt),
            "Prospect theory in emergency response planning under risk",
            "Emergency management decision making.",
            ["smith"],
        )
        is None
    )

    # 2. Short 1-word title "Institutions" (North 1991) without explicit framing
    p_north = _paper("Institutions", ["Douglass C. North"], 1991)
    assert (
        check_direct_target_binding(
            p_north,
            distinct_paper_surnames(p_north),
            "Political Institutions and Economic Development in North Africa",
            "We study governance across North African states.",
            ["jones"],
        )
        is None
    )

    # 3. Grossman & Hart (1986) generic IO paper without critique framing
    p_gh = _paper(
        "The Costs and Benefits of Ownership: A Theory of Vertical and Lateral Integration",
        ["Sanford J. Grossman", "Oliver D. Hart"],
        1986,
    )
    assert (
        check_direct_target_binding(
            p_gh,
            distinct_paper_surnames(p_gh),
            "Vertical integration and supply chain ownership in manufacturing",
            "Firm integration choices.",
            ["lee"],
        )
        is None
    )

    # 4. Exact-identical reprint title MUST be rejected even if title contains "critique" (Lucas 1976)
    p_lucas = _paper("Econometric policy evaluation: A critique", ["Robert E. Lucas"], 1976)
    assert (
        check_direct_target_binding(
            p_lucas,
            distinct_paper_surnames(p_lucas),
            "Econometric policy evaluation: A critique",
            "",
            ["lucas"],
        )
        is None
    )

    # 5. Generic "Evidence from <Country>" empirical extensions MUST NOT bind under B1a
    p_cap = _paper("Market Timing and Capital Structure", ["Malcolm Baker", "Jeffrey Wurgler"], 2002)
    assert (
        check_direct_target_binding(
            p_cap,
            distinct_paper_surnames(p_cap),
            "Market Timing and Capital Structure: Evidence for Dutch Firms",
            "We examine Dutch firms.",
            ["dejong"],
        )
        is None
    )

    # 6. Pure method-application / software-package titles MUST NOT bind under B2a
    p_eg = _paper(
        "Co-Integration and Error Correction: Representation, Estimation, and Testing",
        ["Robert F. Engle", "Clive W. J. Granger"],
        1987,
    )
    assert (
        check_direct_target_binding(
            p_eg,
            distinct_paper_surnames(p_eg),
            "A Reexamination of Japan's Import Demand: An Application of Engle-Granger",
            "We apply Engle and Granger (1987) to Japanese import demand.",
            ["tanaka"],
        )
        is None
    )
    p_sw = _paper(
        "Estimation and inference in two-stage, semi-parametric models of production processes",
        ["Léopold Simar", "Paul W. Wilson"],
        2007,
    )
    assert (
        check_direct_target_binding(
            p_sw,
            distinct_paper_surnames(p_sw),
            "Simar and Wilson two-stage efficiency analysis for Stata",
            "Stata package implementing Simar and Wilson (2007).",
            ["badunenko"],
        )
        is None
    )

    # 7. Authors' own standalone later "Revisited" paper MUST NOT bind under B1c
    p_mp = _paper(
        "Job Creation and Job Destruction in the Theory of Unemployment",
        ["Dale T. Mortensen", "Christopher A. Pissarides"],
        1994,
    )
    assert (
        check_direct_target_binding(
            p_mp,
            distinct_paper_surnames(p_mp),
            "Unemployment and Hours of Work: The North Atlantic Divide Revisited",
            "We examine hours of work across Europe and the US.",
            ["pissarides"],
        )
        is None
    )


def test_author_reply_with_later_critique_parenthetical_year(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    """Target-author Reply/Commentary citing a critique's later year (2015) MUST pass Stage 3."""
    target = _paper(
        title="Worms: Identifying Impacts on Education and Health in the Presence of Treatment Externalities",
        authors=["Edward Miguel", "Michael Kremer"],
        year=2004,
        doi="10.1111/test.worms.yr",
        paper_id="W7000000099",
    )
    httpx_mock.add_response(
        url="https://api.openalex.org/works/https://doi.org/10.1093/ije/testyr?mailto=research@decentralised.co",
        json={
            "id": "https://openalex.org/W7000000100",
            "doi": "https://doi.org/10.1093/ije/testyr",
            "title": "Commentary: Deworming externalities and schooling impacts: a comment on Aiken et al. (2015)",
            "publication_year": 2015,
            "cited_by_count": 60,
            "primary_location": {"source": {"display_name": "International Journal of Epidemiology"}},
            "authorships": [
                {"author": {"display_name": "Michael Kremer"}},
                {"author": {"display_name": "Edward Miguel"}},
            ],
            "referenced_works": ["https://openalex.org/W7000000099"],
            "abstract_inverted_index": {"We": [0], "respond": [1], "to": [2], "Aiken.": [3]},
        },
    )
    cache = AuditCache(tmp_path / "cache.sqlite")
    client = PoliteHttpClient(cache=cache, httpx_client=httpx.Client(), disable_rate_limit=True)
    verified = _verify_candidates_for_paper(
        paper=target,
        candidates=[
            (
                "10.1093/ije/testyr",
                "Commentary: Deworming externalities and schooling impacts: a comment on Aiken et al. (2015)",
            )
        ],
        target_wids={"W7000000099"},
        client=client,
    )
    client.close()
    cache.close()
    assert len(verified) == 1
    assert verified[0].record.doi == "10.1093/ije/testyr"


def test_five_condition_documented_data_coding_error() -> None:
    # Genuine coding error (>=20 cites, primary replication, citation verified)
    cat, exc, _ = classify_critique_category(
        title="Does high public debt consistently stifle economic growth? A critique of Reinhart and Rogoff",
        abstract=(
            "We replicate Reinhart and Rogoff (2010) and find that coding errors, selective exclusion "
            "of available data, and unconventional weighting lead to serious miscalculations."
        ),
        citations=1494,
        is_citation_verified=True,
        is_author_reply=False,
    )
    assert cat == "data_coding_error"
    assert exc is not None and "coding errors" in exc.lower()

    # Blocked when citations < 20
    cat_low, exc_low, _ = classify_critique_category(
        title="A critique of paper X",
        abstract="We replicate paper X and identify coding errors in their dataset.",
        citations=12,
        is_citation_verified=True,
        is_author_reply=False,
    )
    assert cat_low == "replication_critique"
    assert exc_low is None

    # Blocked when preceded by comparative disclaimer ("unlike ...")
    cat_disc, exc_disc, _ = classify_critique_category(
        title="A critique of paper Y",
        abstract="We replicate paper Y; unlike coding errors in earlier work, results are robust.",
        citations=100,
        is_citation_verified=True,
        is_author_reply=False,
    )
    assert cat_disc != "data_coding_error"
    assert exc_disc is None

    # Blocked on "error correction" econometrics phrase
    cat_ecm, exc_ecm, _ = classify_critique_category(
        title="Error correction revisited",
        abstract="We re-examine error correction models and standard errors in panel series.",
        citations=200,
        is_citation_verified=True,
        is_author_reply=False,
    )
    assert cat_ecm != "data_coding_error"
    assert exc_ecm is None


def test_one_hop_author_reply_follow_through_and_wp_dedup(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    target = _paper(
        title="Worms: Identifying Impacts on Education and Health in the Presence of Treatment Externalities",
        authors=["Edward Miguel", "Michael Kremer"],
        year=2004,
        doi="10.1111/test.worms.2004",
        paper_id="W7000000001",
    )

    # Candidate 1: Author commentary citing target AND citing re-analysis W7000000003
    httpx_mock.add_response(
        url="https://api.openalex.org/works/https://doi.org/10.1093/ije/testreply?mailto=research@decentralised.co",
        json={
            "id": "https://openalex.org/W7000000002",
            "doi": "https://doi.org/10.1093/ije/testreply",
            "title": "Commentary: Replicating deworming",
            "publication_year": 2015,
            "cited_by_count": 60,
            "primary_location": {"source": {"display_name": "International Journal of Epidemiology"}},
            "authorships": [
                {"author": {"display_name": "Joan Hamory Hicks"}},
                {"author": {"display_name": "Michael Kremer"}},
                {"author": {"display_name": "Edward Miguel"}},
            ],
            "referenced_works": [
                "https://openalex.org/W7000000001",
                "https://openalex.org/W7000000003",
            ],
            "abstract_inverted_index": {"We": [0], "reply": [1], "to": [2], "the": [3], "re-analysis.": [4]},
        },
    )

    # 1-hop referenced work W7000000003: Pure replication documenting coding errors!
    httpx_mock.add_response(
        url="https://api.openalex.org/works/W7000000003?mailto=research@decentralised.co",
        json={
            "id": "https://openalex.org/W7000000003",
            "doi": "https://doi.org/10.1093/ije/testreanalysis",
            "title": "Re-analysis of health and educational impacts of a school-based deworming programme: a pure replication",
            "publication_year": 2015,
            "cited_by_count": 148,
            "primary_location": {"source": {"display_name": "International Journal of Epidemiology"}},
            "authorships": [{"author": {"display_name": "Alexander M. Aiken"}}],
            "referenced_works": ["https://openalex.org/W7000000001"],
            "abstract_inverted_index": {
                "In": [0],
                "this": [1],
                "pure": [2],
                "replication": [3],
                "after": [4],
                "correction": [5],
                "of": [6],
                "coding": [7],
                "errors": [8],
                "effects": [9],
                "changed.": [10],
            },
        },
    )

    cache = AuditCache(tmp_path / "cache.sqlite")
    client = PoliteHttpClient(cache=cache, httpx_client=httpx.Client(), disable_rate_limit=True)
    verified = _verify_candidates_for_paper(
        paper=target,
        candidates=[("10.1093/ije/testreply", "Commentary: Replicating deworming")],
        target_wids={"W7000000001"},
        client=client,
    )
    client.close()
    cache.close()

    dois = {d.record.doi for d in verified}
    assert "10.1093/ije/testreply" in dois
    assert "10.1093/ije/testreanalysis" in dois
    hop = next(d for d in verified if d.record.doi == "10.1093/ije/testreanalysis")
    assert hop.verified_via == "reply_1hop"
    assert hop.record.category == "data_coding_error"

    flags, errata = build_pillar3_flags(target, verified)
    assert errata == []
    codes = {f.code for f in flags}
    assert "DOCUMENTED_DATA_CODING_ERROR" in codes
    assert "CONTESTED_REPLICATION_RECORD" in codes
    assert "PUBLISHED_COMMENT_REPLY_DEBATE" in codes


def test_wp_vs_journal_critique_deduplication() -> None:
    wp = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.3386/w8365",
            title="Is Growth Exogenous? Taking Mankiw, Romer, and Weil Seriously",
            year=2001,
            journal="NBER Working Paper",
            citations=120,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.3386/w8365",
        verified_via="B2a:author_pair",
        first_author_surname="bernanke",
    )
    journal = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1086/654431",
            title="Is Growth Exogenous? Taking Mankiw, Romer, and Weil Seriously",
            year=2001,
            journal="NBER Macroeconomics Annual",
            citations=468,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1086/654431",
        verified_via="B2a:author_pair",
        first_author_surname="bernanke",
    )
    deduped = deduplicate_critiques([wp, journal])
    assert len(deduped) == 1
    assert deduped[0].record.doi == "10.1086/654431"
    assert deduped[0].record.citations == 468


def test_ejw_and_i4r_parsers() -> None:
    ejw_html = (
        '<A HREF="journl2.html">2</A>'
        '<LI class="list-group-item downfree"><B>27â€“45 '
        '<A HREF="/a/ejw/journl/v23y2026i1p27-45.html">'
        "Globalization and the China Shock: A Reassessment of Autor, Dorn, and Hanson"
        "</A></B><BR><I>by</I> Jane Critic\n"
    )
    items, pages = parse_ejw_index_html(ejw_html)
    assert pages == ["journl2.html"]
    assert len(items) == 1
    assert items[0].year == 2026
    assert items[0].url == "https://ideas.repec.org/a/ejw/journl/v23y2026i1p27-45.html"

    item_html = '<div id="abstract-body">In a seminal article entitled â€œThe China Syndromeâ€...</div>'
    abs_text = parse_ejw_abstract_html(item_html)
    assert "\u201cThe China Syndrome\u201d" in abs_text

    i4r_html = (
        'self.__next_f.push([1,"{\\"papers\\":[{\\"authors\\":\\"Doe, Jane\\",'
        '\\"number\\":395,\\"repecUrl\\":\\"https://ideas.repec.org/p/zbw/i4rdps/395.html\\",'
        '\\"title\\":\\"A comment on Empirical Paper\\"}]}"])'
    )
    i4r_items = parse_i4r_papers_html(i4r_html)
    assert len(i4r_items) == 1
    assert i4r_items[0].url == "https://ideas.repec.org/p/zbw/i4rdps/395.html"


def test_scholarly_response_guard_rejects_natural_language_traps() -> None:
    rejected = [
        "Emergency Response to Natural Disasters",
        "Fiscal Policy Shocks: A Response Function Approach",
        "Asset Returns and Inflation in Response to Supply, Monetary, and Fiscal Disturbances",
        "Impulse Response to Monetary Policy Shocks",
    ]
    for title in rejected:
        assert COMMENT_REPLY_TITLE_RX.search(title) is None, f"Should reject: {title}"
        assert CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(title) is None, f"Should reject: {title}"

    accepted = [
        "Growth in a Time of Debt: A Response",
        "Response to Comment on Aid, Policies, and Growth",
        "A Response to Herndon, Ash, and Pollin",
    ]
    for title in accepted:
        assert COMMENT_REPLY_TITLE_RX.search(title) is not None, f"Should match: {title}"
        assert CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(title) is not None, f"Should match: {title}"


def test_deduplicate_critiques_unconditional_merge_and_distinct_author_protection() -> None:
    # Higher-cited journal winner (empty abstract) MUST unconditionally inherit loser's richer metadata!
    journal_winner = CritiqueDetail(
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
        abstract="",
        first_author_surname="easterly",
        author_surnames=["easterly", "levine", "roodman"],
        is_citation_verified=False,
    )
    wp_loser = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.3386/w9846",
            title="New Data, New Doubts: A Comment on Burnside and Dollar's Aid, Policies, and Growth",
            year=2003,
            journal="NBER Working Paper",
            citations=537,
            category="comment_reply",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.3386/w9846",
        verified_via="B2a:author_pair",
        abstract="We find that the BD finding is not robust to the use of this additional data.",
        first_author_surname="easterly",
        author_surnames=["easterly", "levine", "roodman"],
        is_citation_verified=True,
        fragility_excerpt="...the BD finding is not robust to the use of this additional data.",
        twfe_terms=["negative weights"],
        mult_test_terms=["data mining"],
        endogeneity_terms=["omitted variable"],
        endogeneity_excerpt="...omitted variable bias...",
    )
    merged = deduplicate_critiques([journal_winner, wp_loser])
    assert len(merged) == 1
    m = merged[0]
    assert m.record.doi == "10.1257/0002828041464560"
    assert m.record.citations == 1144
    assert m.is_citation_verified is True
    assert m.fragility_excerpt is not None and "not robust" in m.fragility_excerpt
    assert m.abstract != ""
    assert m.twfe_terms == ["negative weights"]
    assert m.mult_test_terms == ["data mining"]
    assert m.endogeneity_terms == ["omitted variable"]
    assert m.endogeneity_excerpt == "...omitted variable bias..."

    # Coding error gained from loser upgrades category to data_coding_error!
    ce_loser = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.3386/w99999",
            title="Aid, Policies, and Growth: Comment",
            year=2003,
            journal="NBER Working Paper",
            citations=100,
            category="data_coding_error",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.3386/w99999",
        verified_via="B1a:title_exact",
        first_author_surname="easterly",
        coding_error_excerpt="...coding errors in regression table...",
    )
    merged_ce = deduplicate_critiques([journal_winner, ce_loser])
    assert len(merged_ce) == 1
    assert merged_ce[0].record.category == "data_coding_error"
    assert merged_ce[0].coding_error_excerpt == "...coding errors in regression table..."

    # Distinct authors with identical "<Target>: Comment" MUST NOT be collapsed!
    c1 = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.2307/1884326",
            title="Risk, Ambiguity, and the Savage Axioms: Comment",
            year=1961,
            journal="Quarterly Journal of Economics",
            citations=312,
            category="comment_reply",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.2307/1884326",
        verified_via="B1a:title_exact",
        first_author_surname="raiffa",
        author_surnames=["raiffa"],
    )
    c2 = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.2307/1884408",
            title="Risk, Ambiguity, and the Savage Axioms: Comment",
            year=1963,
            journal="Quarterly Journal of Economics",
            citations=72,
            category="comment_reply",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.2307/1884408",
        verified_via="B1a:title_exact",
        first_author_surname="roberts",
        author_surnames=["roberts"],
    )
    kept_distinct = deduplicate_critiques([c1, c2])
    assert len(kept_distinct) == 2
    assert {d.first_author_surname for d in kept_distinct} == {"raiffa", "roberts"}


def test_erratum_guard_and_iteration2_binding_precision() -> None:
    # #580 Weitzman (1974) vs Laffont (1978) erratum to Laffont's commentary -> REJECTED!
    p_weitz = _paper("Prices vs. Quantities", ["Martin L. Weitzman"], 1974)
    assert (
        check_direct_target_binding(
            p_weitz,
            distinct_paper_surnames(p_weitz),
            "More on Prices vs. Quantities: Erratum",
            "",
            ["laffont"],
        )
        is None
    )

    # #370 Crawford & Sobel (1982) third-party Corrigendum naming Crawford and Sobel (1982) -> ACCEPTED!
    p_cs = _paper("Strategic Information Transmission", ["Vincent P. Crawford", "Joel Sobel"], 1982)
    assert (
        check_direct_target_binding(
            p_cs,
            distinct_paper_surnames(p_cs),
            'Corrigendum to Crawford and Sobel (1982) \u201cStrategic Information Transmission\u201d',
            "",
            ["kono", "kandori"],
        )
        is not None
    )

    # #281, #934, #977 genuine errata -> ACCEPTED!
    p_281 = _paper("Teachers, Schools, and Academic Achievement", ["Steven G. Rivkin", "Eric A. Hanushek", "John F. Kain"], 2005)
    assert (
        check_direct_target_binding(
            p_281,
            distinct_paper_surnames(p_281),
            'Corrigendum to "Teachers, Schools, and Academic Achievement"',
            "",
            ["rivkin", "hanushek", "kain"],
        )
        == "B1a:title_exact"
    )

    # #171 Lucas (1976): critique meta-word stripped from B3 overlap -> REJECTED!
    p_lucas = _paper("Econometric policy evaluation: A critique", ["Robert E. Lucas"], 1976)
    assert (
        check_direct_target_binding(
            p_lucas,
            distinct_paper_surnames(p_lucas),
            "Natural Experiment Policy Evaluation: A Critique",
            "",
            ["smith"],
        )
        is None
    )

    # #902 BGG (1998): missing lead author Bernanke + conflicting abstract year (1994) -> REJECTED!
    p_bgg = _paper(
        "The Financial Accelerator in a Quantitative Business Cycle Framework",
        ["Ben S. Bernanke", "Mark Gertler", "Simon Gilchrist"],
        1998,
    )
    assert (
        check_direct_target_binding(
            p_bgg,
            distinct_paper_surnames(p_bgg),
            "Revisiting Gertler-Gilchrist Evidence on the Behavior of Small and Large Firms",
            "Gertler and Gilchrist (1994) provide seminal evidence for credit constraints.",
            ["sanchez", "kudlyak"],
        )
        is None
    )

    # #268 Phillips & Hansen (1990): "A comparison of ..." excluded -> REJECTED!
    p_ph = _paper(
        "Statistical Inference in Instrumental Variables Regression with I(1) Processes",
        ["Peter C. B. Phillips", "Bruce E. Hansen"],
        1990,
    )
    assert (
        check_direct_target_binding(
            p_ph,
            distinct_paper_surnames(p_ph),
            "A comparison of Johansen and Phillips-Hansen cointegration tests of forward market efficiency",
            "",
            ["smith"],
        )
        is None
    )

    # #202 Kydland & Prescott (1982): conflicting quoted title -> REJECTED!
    p_kp = _paper("Time to Build and Aggregate Fluctuations", ["Finn E. Kydland", "Edward C. Prescott"], 1982)
    assert (
        check_direct_target_binding(
            p_kp,
            distinct_paper_surnames(p_kp),
            'Comment on F. E. Kydland and E. C. Prescott, "The Econometrics of the General Equilibrium Approach to Business Cycles"',
            "Real business cycle theory.",
            ["smith"],
        )
        is None
    )

    # #677 Harrison & List (2004): B1b non-boundary + conflicting year (2013) -> REJECTED!
    p_hl = _paper("Field Experiments", ["Glenn W. Harrison", "John A. List"], 2004)
    assert (
        check_direct_target_binding(
            p_hl,
            distinct_paper_surnames(p_hl),
            "Methodological ignorance: A comment on field experiments and methodological intolerance",
            "Glenn Harrison [Journal of Economic Methodology, 2013, 20, 103-117] discusses intolerance.",
            ["boumans"],
        )
        is None
    )

    # #249 Frederick (2005): Frontiers Commentary on another article (both empty & long abs) -> REJECTED!
    p_fred = _paper("Cognitive Reflection and Decision Making", ["Shane Frederick"], 2005)
    for abs_txt in (
        "",
        "A commentary on Cognitive Reflection Versus Calculation in Decision Making by Sinayev and Peters (2015). Frederick (2005) introduced the CRT.",
    ):
        assert (
            check_direct_target_binding(
                p_fred,
                distinct_paper_surnames(p_fred),
                "Commentary: Cognitive reflection vs. calculation in decision making",
                abs_txt,
                ["pennycook", "ross"],
            )
            is None
        )

    # #920 Galor & Weil (2000): gender-gap submodel rejected; generic Galor-Weil model accepted!
    p_gw = _paper(
        "Population, Technology, and Growth: From Malthusian Stagnation to the Demographic Transition and Beyond",
        ["Oded Galor", "David N. Weil"],
        2000,
    )
    assert (
        check_direct_target_binding(
            p_gw,
            distinct_paper_surnames(p_gw),
            "The Galor\u2013Weil gender-gap model revisited: from home to market",
            "",
            ["kimura", "yasui"],
        )
        is None
    )
    assert (
        check_direct_target_binding(
            p_gw,
            distinct_paper_surnames(p_gw),
            "The Galor\u2013Weil model revisited: A quantitative exercise",
            "",
            ["lagerlof"],
        )
        == "B2a:author_pair"
    )

    # #392 Baker & Wurgler (2007) rejects (2006) while #207 (2006) accepts (2006)
    p_bw07 = _paper("Investor Sentiment in the Stock Market", ["Malcolm Baker", "Jeffrey Wurgler"], 2007)
    p_bw06 = _paper("Investor Sentiment and the Cross-Section of Stock Returns", ["Malcolm Baker", "Jeffrey Wurgler"], 2006)
    bw_cand = "Re\u2010examining investor sentiment and stock returns: A replication and extension of Baker and Wurgler (2006)"
    assert _has_wrong_parenthetical_year(bw_cand, p_bw07, ["baker", "wurgler"]) is True
    assert _has_wrong_parenthetical_year(bw_cand, p_bw06, ["baker", "wurgler"]) is False

    # #555 Rajan & Zingales (2003) & #601 Froot et al. (1993): conflicting abstract year (1998) -> REJECTED!
    p_rz = _paper("The great reversals: the politics of financial development", ["Raghuram G. Rajan", "Luigi Zingales"], 2003)
    assert (
        check_direct_target_binding(
            p_rz,
            distinct_paper_surnames(p_rz),
            "Measuring financial constraints of Brazilian industries: Rajan and Zingales index revisited",
            "We use the methodology of Rajan and Zingales (1998, RZ) on financial dependence.",
            ["bouattour"],
        )
        is None
    )
    p_fss = _paper(
        "Risk Management: Coordinating Corporate Investment and Financing Policies",
        ["Kenneth A. Froot", "David S. Scharfstein", "Jeremy C. Stein"],
        1993,
    )
    assert (
        check_direct_target_binding(
            p_fss,
            distinct_paper_surnames(p_fss),
            "The Froot-Stein Model Revisited",
            "We investigate the model of Froot & Stein (1998) for risk management.",
            ["hogh", "linton"],
        )
        is None
    )

    # #953 Miguel & Kremer (2004): dyw350 targets Baird et al. (2016) -> REJECTED; dyv129 -> ACCEPTED!
    p_mk = _paper("Worms: Identifying Impacts on Education and Health", ["Edward Miguel", "Michael Kremer"], 2004)
    assert (
        check_direct_target_binding(
            p_mk,
            distinct_paper_surnames(p_mk),
            "Commentary: Assessing long-run deworming impacts on education and economic outcomes: a comment on Jullien (2016)",
            "This commentary focuses on their discussion of Baird, Hicks, Kremer and Miguel (2016) on long-run outcomes.",
            ["baird", "hicks", "kremer", "miguel"],
        )
        is None
    )
    assert (
        check_direct_target_binding(
            p_mk,
            distinct_paper_surnames(p_mk),
            "Commentary: Deworming externalities and schooling impacts in Kenya: a comment on Aiken et al.(2015)",
            "Epidemiology, Public Health, Kenya.",
            ["hicks", "kremer", "miguel"],
        )
        == "B1c:author_reply_or_erratum"
    )

    # #792 Samuelson Addendum & #674 Horioka self-authored Revisited -> REJECTED!
    p_sam = _paper("A Note on the Pure Theory of Consumer's Behaviour", ["Paul A. Samuelson"], 1938)
    assert (
        check_direct_target_binding(
            p_sam,
            distinct_paper_surnames(p_sam),
            "A Note on the Pure Theory of Consumer's Behaviour: An Addendum",
            "",
            ["samuelson"],
        )
        is None
    )
    p_fh = _paper("Domestic Saving and International Capital Flows", ["Martin Feldstein", "Charles Horioka"], 1980)
    assert (
        check_direct_target_binding(
            p_fh,
            distinct_paper_surnames(p_fh),
            "Explaining Foreign Holdings of Asia's Debt Securities: The Feldstein\u2013Horioka Paradox Revisited",
            "We examine home bias in Asia.",
            ["horioka", "terada"],
        )
        is None
    )

    # #974 Taylor & Taylor (2004): duplicate surnames passed directly + bare redux -> REJECTED!
    p_tt = _paper("The Purchasing Power Parity Debate", ["Alan M. Taylor", "Mark P. Taylor"], 2004)
    assert (
        check_direct_target_binding(
            p_tt,
            ["taylor", "taylor"],
            "Long-run purchasing power parity redux",
            "",
            ["papell", "prodan"],
        )
        is None
    )

    # Narrowed P5_ENDOGENEITY_RX blocks Brown & Warner (#489) statistical distribution wording
    assert P5_ENDOGENEITY_RX.findall("stems from confounding the mean and median of a distribution") == []


def test_confirmatory_and_non_empirical_contested_replication_guard() -> None:
    # 1. #2 Kahneman & Tversky: neutral "Replicating patterns..." (empty abs) -> NO CONTESTED_REPLICATION_RECORD
    p_kt = _paper("Prospect Theory: An Analysis of Decision under Risk", ["Daniel Kahneman", "Amos Tversky"], 1979)
    ruggeri = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1038/s41562-020-0886-x",
            title="Replicating patterns of prospect theory for decision under risk",
            year=2020,
            journal="Nature Human Behaviour",
            citations=413,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1038/s41562-020-0886-x",
        verified_via="B3:title_tokens_high",
        abstract="",
        author_surnames=["ruggeri"],
    )
    flags_kt, _ = build_pillar3_flags(p_kt, [ruggeri], study_type="Experimental / Behavioral")
    assert "CONTESTED_REPLICATION_RECORD" not in {f.code for f in flags_kt}

    # 2. #806 Firpo et al.: confirmatory abstract ("we confirm their results") -> NO CONTESTED_REPLICATION_RECORD
    p_ffl = _paper("Unconditional Quantile Regressions", ["Sergio Firpo", "Nicole Fortin", "Thomas Lemieux"], 2009)
    baltagi = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1002/jae.2477",
            title="Replication of unconditional Quantile Regressions by Firpo, Fortin and Lemieux (2009)",
            year=2015,
            journal="Journal of Applied Econometrics",
            citations=22,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1002/jae.2477",
        verified_via="B1a:title_exact",
        abstract="This paper is a narrow replication. Using their empirical example, we confirm their results.",
        author_surnames=["baltagi", "ghosh"],
    )
    flags_ffl, _ = build_pillar3_flags(p_ffl, [baltagi], study_type="Econometric Theory & Methods")
    assert "CONTESTED_REPLICATION_RECORD" not in {f.code for f in flags_ffl}

    # 3. #5 Markowitz (Theoretical Model): neutral "Portfolio selection revisited" -> NO CONTESTED_REPLICATION_RECORD
    p_mkz = _paper("Portfolio Selection", ["Harry Markowitz"], 1952)
    shkolnik = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1007/s10479-024-06340-7",
            title="Portfolio selection revisited",
            year=2024,
            journal="Annals of Operations Research",
            citations=21,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1007/s10479-024-06340-7",
        verified_via="B1b:short_title_exact",
        abstract="In 1952, Harry Markowitz formulated portfolio selection as a mean-variance trade-off.",
        author_surnames=["shkolnik"],
    )
    flags_mkz, _ = build_pillar3_flags(p_mkz, [shkolnik], study_type="Theoretical Model")
    assert "CONTESTED_REPLICATION_RECORD" not in {f.code for f in flags_mkz}

    # 4. #535 Niederle & Vesterlund: explicit "(Failed) Replication" -> DOES emit CONTESTED_REPLICATION_RECORD
    p_nv = _paper("Do Women Shy Away From Competition?", ["Muriel Niederle", "Lise Vesterlund"], 2007)
    price = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.2139/ssrn.1310364",
            title="Gender Differences in Competitive Performance: A (Failed) Replication",
            year=2008,
            journal="SSRN",
            citations=28,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.2139/ssrn.1310364",
        verified_via="B3:title_tokens_high",
        author_surnames=["price"],
    )
    flags_nv, _ = build_pillar3_flags(p_nv, [price], study_type="Experimental / Behavioral")
    assert "CONTESTED_REPLICATION_RECORD" in {f.code for f in flags_nv}

    # 5. #46 Tiebout (Theoretical Model): explicit "A Critique of..." -> DOES emit CONTESTED_REPLICATION_RECORD
    p_tieb = _paper("A Pure Theory of Local Expenditures", ["Charles M. Tiebout"], 1956)
    bewley = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.2307/1911519",
            title="A Critique of Tiebout's Theory of Local Public Expenditures",
            year=1981,
            journal="Econometrica",
            citations=482,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.2307/1911519",
        verified_via="B2b:single_author_target",
        author_surnames=["bewley"],
    )
    flags_tieb, _ = build_pillar3_flags(p_tieb, [bewley], study_type="Theoretical Model")
    assert "CONTESTED_REPLICATION_RECORD" in {f.code for f in flags_tieb}


def test_ejw_zero_hardcoding_prolific_pair_disambiguation(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    """EJW prolific-pair rule organically binds canonical FF papers (#14, #30) and drops fan-out."""
    p14 = _paper("Common risk factors in the returns on stocks and bonds", ["Eugene F. Fama", "Kenneth R. French"], 1993, doi="10.1016/ff1993")
    p14 = p14.model_copy(update={"rank": 14, "citations": p14.citations.model_copy(update={"openalex": 32184})})
    p30 = _paper("The Cross-Section of Expected Stock Returns", ["Eugene F. Fama", "Kenneth R. French"], 1992, doi="10.1111/ff1992")
    p30 = p30.model_copy(
        update={
            "rank": 30,
            "citations": p30.citations.model_copy(update={"openalex": 22300}),
            "abstract": "Two easily measured variables, size and book\u2010to\u2010market equity, capture cross-sectional variation in average stock returns.",
        }
    )
    p104 = _paper("A five-factor asset pricing model", ["Eugene F. Fama", "Kenneth R. French"], 2015, doi="10.1016/ff2015")
    p104 = p104.model_copy(update={"rank": 104, "citations": p104.citations.model_copy(update={"openalex": 10469})})
    p173 = _paper("Multifactor Explanations of Asset Pricing Anomalies", ["Eugene F. Fama", "Kenneth R. French"], 1996, doi="10.1111/ff1996")
    p173 = p173.model_copy(update={"rank": 173, "citations": p173.citations.model_copy(update={"openalex": 7931})})
    p483 = _paper("Size and Book-to-Market Factors in Earnings and Returns", ["Eugene F. Fama", "Kenneth R. French"], 1995, doi="10.1111/ff1995")
    p483 = p483.model_copy(update={"rank": 483, "citations": p483.citations.model_copy(update={"openalex": 4384})})

    ejw_url = "https://ideas.repec.org/a/ejw/journl/v23y2026i2p311-342.html"
    httpx_mock.add_response(
        url=ejw_url,
        text=(
            '<div id="abstract-body">'
            "I chart portfolio cumulative returns versus time, revealing momentum's demise circa year-end 2002, "
            "as well as that of two other stock market factors based on market capitalization and book-to-market ratio."
            "</div>"
        ),
    )
    ejw_item = BulkRegistryItem(
        source="ejw_repec",
        url=ejw_url,
        title="The Ongoing Fall from Grace of the Fama-French and Momentum Factors",
        authors="John O'Connor",
        year=2026,
        journal="Econ Journal Watch",
    )
    cache = AuditCache(tmp_path / "ejw_cache.sqlite")
    client = PoliteHttpClient(cache=cache, httpx_client=httpx.Client(), disable_rate_limit=True)
    matched = match_bulk_registries([p14, p30, p104, p173, p483], [ejw_item], [], client)
    client.close()
    cache.close()

    assert len(matched[p14.doi]) == 1
    assert len(matched[p30.doi]) == 1
    assert matched[p104.doi] == []
    assert matched[p173.doi] == []
    assert matched[p483.doi] == []


def test_iteration3_comment_reply_precision_and_hardening() -> None:
    # 1. #145 Fama (1991): "A statistical definition and comments" -> REJECTED; genuine comments preserved
    p_fama91 = _paper("Efficient Capital Markets: II", ["Eugene F. Fama"], 1991)
    milionis_title = "Efficient capital markets: A statistical definition and comments"
    assert COMMENT_REPLY_TITLE_RX.search(milionis_title) is None
    assert CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(milionis_title) is None
    assert (
        check_direct_target_binding(
            p_fama91,
            distinct_paper_surnames(p_fama91),
            milionis_title,
            "",
            ["milionis"],
        )
        is None
    )
    for genuine_comment in (
        "Measuring Security Price Performance: Comments and Analysis",
        "Comments on Fama (1991)",
        "Further Comments on Efficient Capital Markets",
    ):
        assert COMMENT_REPLY_TITLE_RX.search(genuine_comment) is not None

    # 2. #608 Friedman & Savage (1948): unrelated narrative prefix + trailing ": A Comment" -> REJECTED
    p_fs = _paper(
        "The Utility Analysis of Choices Involving Risk",
        ["Milton Friedman", "L. J. Savage"],
        1948,
    )
    assert (
        check_direct_target_binding(
            p_fs,
            distinct_paper_surnames(p_fs),
            "More Weight to the Friedman-Savage Hypothesis: A Comment",
            "",
            ["moses"],
        )
        is None
    )
    # Direct author-pair prefix, "Comment on ...", or title-overlapping prefix STILL accepted
    for valid_title in (
        "The Friedman-Savage Hypothesis: A Comment",
        "Comment on Friedman and Savage",
        "Utility Analysis of the Friedman-Savage Hypothesis: A Comment",
    ):
        assert (
            check_direct_target_binding(
                p_fs,
                distinct_paper_surnames(p_fs),
                valid_title,
                "",
                ["markowitz"],
            )
            == "B2a:author_pair"
        )

    # 3. #920 Galor & Weil (2000) as Theoretical Model: Lagerlof (2006) stays neutral, NOT CONTESTED
    p_gw = _paper(
        "Population, Technology, and Growth: From Malthusian Stagnation to the Demographic Transition and Beyond",
        ["Oded Galor", "David N. Weil"],
        2000,
    )
    lagerlof = CritiqueDetail(
        record=PublishedCritiqueRecord(
            doi="10.1016/j.red.2005.07.002",
            title="The Galor\u2013Weil model revisited: A quantitative exercise",
            year=2006,
            journal="Review of Economic Dynamics",
            citations=112,
            category="replication_critique",
            source="crossref_openalex",
        ),
        source_url="https://doi.org/10.1016/j.red.2005.07.002",
        verified_via="B2a:author_pair",
        abstract="",
        author_surnames=["lagerlof"],
    )
    flags_gw, _ = build_pillar3_flags(p_gw, [lagerlof], study_type="Theoretical Model")
    assert "CONTESTED_REPLICATION_RECORD" not in {f.code for f in flags_gw}

    # 4. Bonus Chal2 hardening: article-interposed economic response & trailing-commentary erratum
    for econ_resp in (
        "Monetary Policy: Response to a Shock",
        "Fiscal Policy: Response to the Crisis",
        "Firm Pricing: Response to an External Disturbance",
    ):
        assert COMMENT_REPLY_TITLE_RX.search(econ_resp) is None
        assert CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(econ_resp) is None

    p_weitz = _paper("Prices vs. Quantities", ["Martin L. Weitzman"], 1974)
    assert (
        check_direct_target_binding(
            p_weitz,
            distinct_paper_surnames(p_weitz),
            'Erratum to "Prices vs. Quantities: A Comment"',
            "",
            ["laffont"],
        )
        is None
    )

