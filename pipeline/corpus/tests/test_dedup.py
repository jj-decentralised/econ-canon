"""Offline unit tests for 3-pass deduplication, exclusion gates, and deterministic ranking."""

from __future__ import annotations

import random

from anchor_papers import FLAGSHIP_ANCHORS
from dedup import (
    deduplicate_candidates,
    filter_eligible_candidates,
    resolve_repec_journal_if,
    select_and_build_corpus,
)
from models import AuthorInfo, CandidatePaper


def _cand(
    doi: str,
    title: str,
    author: str = "Jane Economist",
    year: int = 2010,
    oa_cites: int = 1000,
    **kwargs: object,
) -> CandidatePaper:
    defaults: dict[str, object] = {
        "doi": doi.lower(),
        "title": title,
        "raw_title": title,
        "crossref_title": title,
        "authors": [AuthorInfo(name=author)],
        "crossref_authors": [AuthorInfo(name=author)],
        "year_published_print": year,
        "issns_crossref": ["0002-8282"],
        "journal_crossref": "American Economic Review",
        "crossref_type": "journal-article",
        "oa_type": "article",
        "oa_primary_field_id": "https://openalex.org/fields/20",
        "citations_openalex": oa_cites,
        "citations_crossref": oa_cites // 2,
        "sources_matched": ["crossref", "openalex"],
    }
    defaults.update(kwargs)
    return CandidatePaper.model_validate(defaults)


class TestThreePassDeduplication:
    def test_pass1_doi_and_oa_alt_doi_merge(self) -> None:
        # Reinhart-Rogoff AER + NBER w15639 where OA points AER to w15639
        rr_aer = _cand(
            "10.1257/aer.100.2.573",
            "Growth in a Time of Debt",
            author="Carmen M. Reinhart",
            year=2010,
            oa_cites=4590,
            openalex_id="W2157028860",
            oa_primary_doi="10.3386/w15639",
            alt_dois=["10.3386/w15639"],
            sources_matched=["crossref", "openalex"],
        )
        rr_nber = _cand(
            "10.3386/w15639",
            "Growth in a Time of Debt",
            author="Carmen M. Reinhart",
            year=2010,
            oa_cites=4590,
            openalex_id="W2157028860",
            issns_crossref=[],
            journal_crossref=None,
            crossref_type="report",
            oa_type="report",
            nber_wp_id="w15639",
            sources_matched=["crossref", "nber", "openalex"],
        )
        merged, stats = deduplicate_candidates([rr_nber, rr_aer])
        assert len(merged) == 1
        assert stats.pass1_doi_merges == 1
        assert merged[0].doi == "10.1257/aer.100.2.573"
        assert merged[0].nber_wp_id == "w15639"
        assert "REP-19" in merged[0].flagship_replication_ids
        assert "nber" in merged[0].sources_matched

        # Phillips 1958 JSTOR + Wiley dual DOI -> preserves M3 canonical JSTOR DOI
        ph_jstor = _cand(
            "10.2307/2550759",
            "The Relation between Unemployment and the Rate of Change of Money Wage Rates in the United Kingdom, 1861-1957",
            author="A. W. Phillips",
            year=1958,
            oa_cites=4736,
            openalex_id="W2001866606",
            oa_primary_doi="10.1111/j.1468-0335.1958.tb00003.x",
            issns_crossref=["0013-0427"],
        )
        ph_wiley = _cand(
            "10.1111/j.1468-0335.1958.tb00003.x",
            "The Relation between Unemployment and the Rate of Change of Money Wage Rates in the United Kingdom, 1861-1957 1",
            author="A. W. Phillips",
            year=1958,
            oa_cites=4736,
            openalex_id="W2001866606",
            issns_crossref=["0013-0427"],
        )
        merged_ph, _ = deduplicate_candidates([ph_wiley, ph_jstor])
        assert len(merged_ph) == 1
        assert merged_ph[0].doi == "10.2307/2550759"
        assert "REP-10" in merged_ph[0].flagship_replication_ids

    def test_pass2_openalex_wid_merge(self) -> None:
        a = _cand(
            "10.1111/j.1540-6261.1992.tb04398.x",
            "The Cross-Section of Expected Stock Returns",
            author="Eugene F. Fama",
            year=1992,
            oa_cites=22300,
            citations_crossref=15000,
            openalex_id="W2166215547",
            issns_crossref=["0022-1082"],
            sources_matched=["crossref", "openalex"],
        )
        b = _cand(
            "10.2307/2329112",
            "The Cross-Section of Expected Stock Returns",
            author="Eugene F. Fama",
            year=1992,
            oa_cites=22100,
            citations_crossref=18000,
            citations_repec=5200,
            openalex_id="W2166215547",
            issns_crossref=["0022-1082"],
            sources_matched=["crossref", "repec"],
        )
        merged, stats = deduplicate_candidates([a, b])
        assert len(merged) == 1
        assert stats.pass2_openalex_wid_merges == 1
        assert merged[0].citations_openalex == 22300
        assert merged[0].citations_crossref == 18000
        assert merged[0].citations_repec == 5200
        assert set(merged[0].sources_matched) == {"crossref", "openalex", "repec"}

    def test_pass3_fuzzy_wp_journal_merge_with_parenthetical(self) -> None:
        # Piketty-Saez 2003 QJE vs NBER w8467 (different OpenAlex W IDs + parenthetical suffix!)
        ps_qje = _cand(
            "10.1162/00335530360535135",
            "Income Inequality in the United States, 1913-1998",
            author="Thomas Piketty",
            year=2003,
            oa_cites=4568,
            openalex_id="W2148501506",
            issns_crossref=["0033-5533"],
        )
        ps_nber = _cand(
            "10.3386/w8467",
            "Income Inequality in the United States, 1913-1998 (series updated to 2000 available)",
            author="Thomas Piketty",
            year=2001,
            oa_cites=208,
            openalex_id="W1819109510",
            issns_crossref=[],
            journal_crossref=None,
            crossref_type="report",
            oa_type="report",
            nber_wp_id="w8467",
            sources_matched=["crossref", "nber", "openalex"],
        )
        # AJR 2001 AER vs NBER w7771 (different OpenAlex W IDs)
        ajr_aer = _cand(
            "10.1257/aer.91.5.1369",
            "The Colonial Origins of Comparative Development: An Empirical Investigation",
            author="Daron Acemoglu",
            year=2001,
            oa_cites=14966,
            openalex_id="W3124166904",
        )
        ajr_nber = _cand(
            "10.3386/w7771",
            "The Colonial Origins of Comparative Development: An Empirical Investigation",
            author="Daron Acemoglu",
            year=2000,
            oa_cites=569,
            openalex_id="W4300848461",
            issns_crossref=[],
            journal_crossref=None,
            crossref_type="report",
            oa_type="report",
            nber_wp_id="w7771",
            sources_matched=["crossref", "nber", "openalex"],
        )
        # KN 2014 QJE vs NBER w19136
        kn_qje = _cand(
            "10.1093/qje/qjt032",
            "The Global Decline of the Labor Share",
            author="Loukas Karabarbounis",
            year=2014,
            oa_cites=2955,
            openalex_id="W2155379226",
            issns_crossref=["0033-5533"],
        )
        kn_nber = _cand(
            "10.3386/w19136",
            "The Global Decline of the Labor Share",
            author="Loukas Karabarbounis",
            year=2013,
            oa_cites=246,
            openalex_id="W2891831473",
            issns_crossref=[],
            journal_crossref=None,
            crossref_type="report",
            oa_type="report",
            nber_wp_id="w19136",
            sources_matched=["crossref", "nber", "openalex"],
        )

        merged, stats = deduplicate_candidates([ps_qje, ps_nber, ajr_aer, ajr_nber, kn_qje, kn_nber])
        assert len(merged) == 3
        assert stats.pass3_fuzzy_merges == 3
        by_doi = {m.doi: m for m in merged}
        assert by_doi["10.1162/00335530360535135"].nber_wp_id == "w8467"
        assert by_doi["10.1257/aer.91.5.1369"].nber_wp_id == "w7771"
        assert by_doi["10.1093/qje/qjt032"].nber_wp_id == "w19136"

    def test_pass3_negative_merge_guardrails(self) -> None:
        # 1. Original vs Comment (different author) & Original vs Reply (SAME first author!)
        ajr_orig = _cand(
            "10.1257/aer.91.5.1369",
            "The Colonial Origins of Comparative Development: An Empirical Investigation",
            author="Daron Acemoglu",
            year=2001,
            openalex_id="W3124166904",
        )
        albouy_comment = _cand(
            "10.1257/aer.102.6.3059",
            "The Colonial Origins of Comparative Development: An Empirical Investigation: Comment",
            author="David Y. Albouy",
            year=2012,
            openalex_id="W1969918011",
        )
        ajr_reply = _cand(
            "10.1257/aer.102.6.3077",
            "The Colonial Origins of Comparative Development: An Empirical Investigation: Reply",
            author="Daron Acemoglu",
            year=2012,
            openalex_id="W2099999999",
        )
        # 2. Part I vs Part II by same author
        part1 = _cand(
            "10.1086/100001",
            "Dynamic Optimal Taxation and Public Debt, Part I",
            author="Robert Barro",
            year=1990,
            openalex_id="W1000001",
        )
        part2 = _cand(
            "10.1086/100002",
            "Dynamic Optimal Taxation and Public Debt, Part II",
            author="Robert Barro",
            year=1990,
            openalex_id="W1000002",
        )
        # 3. Two distinct published journal articles >2 years apart
        jnl_early = _cand(
            "10.1086/200001",
            "Monetary Policy Rules and Macroeconomic Stability",
            author="John Taylor",
            year=1993,
            openalex_id="W2000001",
        )
        jnl_late = _cand(
            "10.1162/200002",
            "Monetary Policy Rules and Macroeconomic Stability",
            author="John Taylor",
            year=2000,
            openalex_id="W2000002",
        )

        merged, stats = deduplicate_candidates(
            [ajr_orig, albouy_comment, ajr_reply, part1, part2, jnl_early, jnl_late]
        )
        assert stats.pass3_fuzzy_merges == 0
        assert len(merged) == 7

    def test_reprint_never_fuzzy_merges_or_taints_original(self) -> None:
        # 44-yr JSTOR classic + 2023 Reprint of: ... (retracted)
        kt_orig = _cand(
            "10.2307/1914185",
            "Prospect Theory: An Analysis of Decision under Risk and Uncertainty in Economics",
            author="Daniel Kahneman",
            year=1979,
            oa_cites=74175,
            issns_crossref=["0012-9682"],
            openalex_id="W3011865677",
        )
        kt_reprint = _cand(
            "10.1016/j.jeconom.2023.02.999",
            "Reprint of: Prospect Theory: An Analysis of Decision under Risk and Uncertainty in Economics",
            author="Daniel Kahneman",
            year=2023,
            oa_cites=5,
            issns_crossref=["0304-4076"],
            openalex_id="W9990001",
            is_retracted_oa=True,
        )
        # Within-2-year reprint
        boll_orig = _cand(
            "10.1016/0304-4076(86)90063-1",
            "Generalized autoregressive conditional heteroskedasticity",
            author="Tim Bollerslev",
            year=1986,
            oa_cites=20000,
            issns_crossref=["0304-4076"],
            openalex_id="W2000001",
        )
        boll_reprint = _cand(
            "10.1016/j.jeconom.1987.02.001",
            "Reprint of: Generalized autoregressive conditional heteroskedasticity",
            author="Tim Bollerslev",
            year=1987,
            oa_cites=10,
            issns_crossref=["0304-4076"],
            openalex_id="W2000002",
            is_retracted_oa=True,
        )
        merged, stats = deduplicate_candidates([kt_orig, kt_reprint, boll_orig, boll_reprint])
        assert len(merged) == 4
        assert stats.pass3_fuzzy_merges == 0
        by_doi = {m.doi: m for m in merged}
        assert by_doi[kt_orig.doi].is_retracted_oa is False
        assert by_doi[boll_orig.doi].is_retracted_oa is False

        # Filter stage drops reprints cleanly while preserving originals
        eligible, _ = filter_eligible_candidates(merged)
        assert {e.doi for e in eligible} == {kt_orig.doi, boll_orig.doi}

    def test_comment_vs_reply_and_published_comments_never_merge(self) -> None:
        base_title = (
            "The Colonial Origins of Comparative Institutional Development Historical Settler "
            "Mortality Political Economy Institutions Empirical Investigation"
        )
        c_comment = _cand(
            "10.1257/aer.102.6.3059",
            f"{base_title}: Comment",
            author="Daron Acemoglu",
            year=2012,
            openalex_id="W101",
        )
        c_reply = _cand(
            "10.1257/aer.102.6.3077",
            f"{base_title}: A Reply",
            author="Daron Acemoglu",
            year=2012,
            openalex_id="W102",
        )
        c_comment_2 = _cand(
            "10.1257/aer.102.6.3099",
            f"{base_title}: Comment",
            author="Daron Acemoglu",
            year=2012,
            openalex_id="W103",
        )
        merged, stats = deduplicate_candidates([c_comment, c_reply, c_comment_2])
        assert len(merged) == 3
        assert stats.pass3_fuzzy_merges == 0

    def test_same_doi_merge_tie_breaking_is_order_independent(self) -> None:
        d1 = _cand(
            "10.1086/261725",
            "Endogenous Technological Change",
            author="Paul M. Romer",
            year=1990,
            oa_cites=1000,
            openalex_id="W1",
            abstract_oa="AAAAAAAAAA equal length abstract one for determinism check.",
            pull_notice_works_oa=["W9001"],
            oa_all_topics=["Economic Growth and Productivity", "Innovation"],
            alt_dois=["10.3386/w3210"],
        )
        d2 = _cand(
            "10.1086/261725",
            "Endogenous Technological Change",
            author="Paul M. Romer",
            year=1990,
            oa_cites=1000,
            openalex_id="W1",
            abstract_oa="BBBBBBBBBB equal length abstract two for determinism check.",
            pull_notice_works_oa=["W9002"],
            oa_all_topics=["Endogenous Growth"],
            alt_dois=["10.2307/2937632"],
        )
        dumps = []
        for seed in (1, 42, 1337, 2026, 99999):
            pool = [d1, d2]
            random.Random(seed).shuffle(pool)
            merged, _ = deduplicate_candidates(pool)
            assert len(merged) == 1
            dumps.append(merged[0].model_dump())
        assert all(d == dumps[0] for d in dumps)
        assert dumps[0]["pull_notice_works_oa"] == ["W9001", "W9002"]
        assert dumps[0]["oa_all_topics"] == [
            "Economic Growth and Productivity",
            "Endogenous Growth",
            "Innovation",
        ]

    def test_author_attribution_jstor_discussant_and_non_latin_defense(self) -> None:
        # 1. Fama 1970: JSTOR canonical DOI merged with Wiley dual DOI whose CR & OA prepend Malkiel
        fama_jstor = _cand(
            "10.2307/2325486",
            "Efficient Capital Markets: A Review of Theory and Empirical Work",
            author="Eugene F. Fama",
            year=1970,
            oa_cites=34389,
            issns_crossref=["0022-1082"],
            journal_crossref="The Journal of Finance",
            openalex_id="W2131773668",
            oa_primary_doi="10.1111/j.1540-6261.1970.tb00518.x",
            crossref_authors=[AuthorInfo(name="Eugene F. Fama")],
            openalex_authors=[
                AuthorInfo(name="Burton Gordon Malkiel", orcid="0000-0001-0000-0001", institution="Princeton"),
                AuthorInfo(name="Eugene F. Fama", orcid="0000-0002-0000-0002", institution="University of Chicago"),
            ],
            flagship_replication_ids=["REP-41"],
            anchor_canonical_doi="10.2307/2325486",
        )
        fama_wiley = _cand(
            "10.1111/j.1540-6261.1970.tb00518.x",
            "Efficient Capital Markets: A Review of Theory and Empirical Work",
            author="Burton G. Malkiel",
            year=1970,
            oa_cites=34389,
            issns_crossref=["0022-1082"],
            journal_crossref="The Journal of Finance",
            openalex_id="W2131773668",
            crossref_authors=[
                AuthorInfo(name="Burton G. Malkiel"),
                AuthorInfo(name="Eugene F. Fama"),
            ],
            openalex_authors=[
                AuthorInfo(name="Burton Gordon Malkiel", orcid="0000-0001-0000-0001", institution="Princeton"),
                AuthorInfo(name="Eugene F. Fama", orcid="0000-0002-0000-0002", institution="University of Chicago"),
            ],
        )
        # 2. Leland & Pyle 1977: JSTOR canonical DOI with OA prepending Brealey
        lp_jstor = _cand(
            "10.2307/2326770",
            "Informational Asymmetries, Financial Structure, and Financial Intermediation",
            author="Hayne E. Leland",
            year=1977,
            oa_cites=7126,
            issns_crossref=["0022-1082"],
            openalex_id="W2154127363",
            crossref_authors=[
                AuthorInfo(name="Hayne E. Leland"),
                AuthorInfo(name="David H. Pyle"),
            ],
            openalex_authors=[
                AuthorInfo(name="Richard A. Brealey"),
                AuthorInfo(name="Hayne E. Leland", orcid="0000-0003-0000-0003", institution="UC Berkeley"),
                AuthorInfo(name="David H. Pyle", institution="UC Berkeley"),
            ],
        )
        # 3. Borusyak et al. 2024: defense-in-depth non-Latin OA fallback to Latin Crossref
        borusyak = _cand(
            "10.1093/restud/rdae007",
            "Revisiting Event-Study Designs: Robust and Efficient Estimation",
            author="Kirill Borusyak",
            year=2024,
            oa_cites=3022,
            issns_crossref=["0034-6527"],
            openalex_id="W3196836501",
            crossref_authors=[
                AuthorInfo(name="Kirill Borusyak"),
                AuthorInfo(name="Xavier Jaravel"),
                AuthorInfo(name="Jann Spiess"),
            ],
            openalex_authors=[
                AuthorInfo(name="Борусяк Кирилл Константинович", orcid="0000-0002-2613-0634", institution="UC Berkeley"),
                AuthorInfo(name="Xavier Jaravel", orcid="0000-0001-9228-2137", institution="LSE"),
                AuthorInfo(name="Jann Spiess", orcid="0000-0002-4120-8241", institution="Stanford"),
            ],
        )
        # 4. Opler et al. 1999: truncated Crossref must NOT drop valid OA co-authors
        opler = _cand(
            "10.1016/s0304-405x(99)00003-3",
            "The determinants and implications of corporate cash holdings",
            author="Tim C. Opler",
            year=1999,
            oa_cites=5500,
            issns_crossref=["0304-405X"],
            openalex_id="W2122222222",
            crossref_authors=[AuthorInfo(name="T Opler")],
            openalex_authors=[
                AuthorInfo(name="Tim C. Opler"),
                AuthorInfo(name="Lee Foster Pinkowitz"),
                AuthorInfo(name="René M. Stulz"),
                AuthorInfo(name="Rohan G. Williamson"),
            ],
        )

        merged, _ = deduplicate_candidates([fama_wiley, fama_jstor, lp_jstor, borusyak, opler])
        corpus = select_and_build_corpus(merged, target_size=4, reference_year=2026)
        by_doi = {p.doi: p for p in corpus}

        fama_rec = by_doi["10.2307/2325486"]
        assert [a.name for a in fama_rec.authors] == ["Eugene F. Fama"]
        assert fama_rec.authors[0].orcid == "0000-0002-0000-0002"
        assert fama_rec.authors[0].institution == "University of Chicago"
        assert fama_rec.authors_short == "Fama"
        assert fama_rec.slug.startswith("fama-1970-")

        lp_rec = by_doi["10.2307/2326770"]
        assert [a.name for a in lp_rec.authors] == ["Hayne E. Leland", "David H. Pyle"]
        assert lp_rec.authors[0].orcid == "0000-0003-0000-0003"
        assert lp_rec.authors_short == "Leland & Pyle"
        assert lp_rec.slug.startswith("leland-1977-")

        bor_rec = by_doi["10.1093/restud/rdae007"]
        assert bor_rec.authors[0].name == "Kirill Borusyak"
        assert bor_rec.authors[0].orcid == "0000-0002-2613-0634"
        assert bor_rec.authors_short == "Borusyak et al."
        assert bor_rec.slug.startswith("borusyak-2024-")

        opler_rec = by_doi["10.1016/s0304-405x(99)00003-3"]
        assert len(opler_rec.authors) == 4
        assert opler_rec.authors_short == "Opler et al."


class TestExclusionFilterAndRanking:
    def test_exclusion_filter_keeps_landmarks_and_drops_noise(self) -> None:
        # Must DROP
        paratext = _cand("10.1257/paratext", "Volume 100 Contents", is_paratext_oa=True)
        retraction_notice = _cand(
            "10.1016/j.econmod.2014.12.018",
            "Retraction notice to Economic Modeling paper",
            oa_type="retraction",
            issns_crossref=["0264-9993"],
        )
        book_review = _cand(
            "10.1257/jel.br1",
            "Book Reviews",
            oa_type="book-review",
            issns_crossref=["0022-0515"],
        )
        jstor_single_page_br = _cand(
            "10.2307/2550441",
            "Models of Man.",
            issns_crossref=["0013-0427"],
            page_crossref="382",
        )
        reprint = _cand(
            "10.1016/j.jeconom.2023.02.001",
            "Reprint of: Generalized autoregressive conditional heteroskedasticity",
            issns_crossref=["0304-4076"],
        )
        mgmt_non_econ = _cand(
            "10.1287/mnsc.35.8.982",
            "User Acceptance of Computer Technology",
            issns_crossref=["0025-1909"],
            oa_primary_field_id="https://openalex.org/fields/18",
        )
        stata_sw = _cand(
            "10.1177/1536867x0900900106",
            "How to Do xtabond2",
            issns_crossref=["1536-867X"],
            repec_series="repec:cgd:wpaper",
        )

        # Must KEEP
        fama_1970 = _cand(
            "10.1111/j.1540-6261.1970.tb00518.x",
            "Efficient Capital Markets: A Review of Theory and Empirical Work",
            author="Eugene F. Fama",
            year=1970,
            issns_crossref=["0022-1082"],
        )
        nber_wp = _cand(
            "10.3386/w5398",
            "Natural Resource Abundance and Economic Growth",
            author="Jeffrey D. Sachs",
            year=1995,
            issns_crossref=[],
            journal_crossref=None,
            crossref_type="report",
            oa_type="report",
            nber_wp_id="w5398",
        )
        retracted_article = _cand(
            "10.1016/j.jfineco.2019.01.001",
            "A Retracted Empirical Finance Study",
            issns_crossref=["0304-405X"],
            oa_type="article",
            is_retracted_oa=True,
        )
        coase_1960 = _cand(
            "10.1086/466560",
            "The Problem of Social Cost",
            author="R. H. Coase",
            year=1960,
            issns_crossref=["0022-2186"],
            crossref_type="journal-article",
            oa_type="book-chapter",
        )
        kt_1979 = _cand(
            "10.2307/1914185",
            "Prospect Theory: An Analysis of Decision under Risk",
            author="Daniel Kahneman",
            year=1979,
            issns_crossref=["0012-9682"],
            oa_primary_field_id="https://openalex.org/fields/18",
        )
        # Whitelisted anchor in Science with low cites
        nordhaus_anchor = _cand(
            "10.1126/science.258.5086.1315",
            "An Optimal Transition Path for Controlling Greenhouse Gases",
            author="William D. Nordhaus",
            year=1992,
            oa_cites=1282,
            issns_crossref=["0036-8075"],
            oa_primary_field_id="https://openalex.org/fields/23",
            flagship_replication_ids=["REP-66"],
        )

        eligible, stats = filter_eligible_candidates(
            [
                paratext,
                retraction_notice,
                book_review,
                jstor_single_page_br,
                reprint,
                mgmt_non_econ,
                stata_sw,
                fama_1970,
                nber_wp,
                retracted_article,
                coase_1960,
                kt_1979,
                nordhaus_anchor,
            ]
        )
        kept_dois = {c.doi for c in eligible}
        assert stats.excluded_total == 7
        assert kept_dois == {
            fama_1970.doi,
            nber_wp.doi,
            retracted_article.doi,
            coase_1960.doi,
            kt_1979.doi,
            nordhaus_anchor.doi,
        }

    def test_deterministic_ranking_guarantees_all_anchors_and_monotonicity(self) -> None:
        # Build 70 low-citation flagship anchors + 50 higher-citation non-anchors, select Top 100
        anchors = [
            _cand(
                a.doi,
                f"Flagship Study {a.rep_id}",
                author=f"Author{idx} Anchor",
                year=a.expected_year,
                oa_cites=100 + idx,
                openalex_id=a.openalex_id,
                flagship_replication_ids=[a.rep_id],
                anchor_canonical_doi=a.doi,
                sources_matched=["anchor", "crossref", "openalex"],
            )
            for idx, a in enumerate(FLAGSHIP_ANCHORS)
        ]
        non_anchors = [
            _cand(
                f"10.1257/aer.test.{i:03d}",
                f"High Impact Economics Paper {i}",
                author=f"TopAuthor{i} Smith",
                year=2000 + (i % 20),
                oa_cites=5000 - i * 50,
                openalex_id=f"W900000{i:03d}",
            )
            for i in range(50)
        ]

        corpus = select_and_build_corpus([*anchors, *non_anchors], target_size=100, reference_year=2026)
        assert len(corpus) == 100
        assert [p.rank for p in corpus] == list(range(1, 101))
        assert all(
            corpus[i].citations.openalex >= corpus[i + 1].citations.openalex
            for i in range(99)
        )
        covered = {rid for p in corpus for rid in p.flagship_replication_ids}
        assert covered == {f"REP-{i:02d}" for i in range(1, 71)}
        assert len({p.slug for p in corpus}) == 100
        assert len({p.doi for p in corpus}) == 100
        assert len({p.paper_id for p in corpus}) == 100

    def test_software_journal_issn_defense_in_depth_and_normalized_journal_if(self) -> None:
        # Software journal electronic ISSN present only in issns_openalex (not canon_issn)
        sw_secondary = _cand(
            "10.1177/1536867x1901900101",
            "Advanced Econometric Package in Stata",
            issns_crossref=["9999-9999"],
            issns_openalex=["1536-8734"],
            journal_crossref="Some Other Label",
        )
        eligible, stats = filter_eligible_candidates([sw_secondary])
        assert eligible == []
        assert stats.excluded_by_reason.get("software_or_book_repec") == 1

        # Normalized name_to_if lookup handles raw keys, leading "The ", "&" vs "and"
        raw_name_map = {
            "The Oxford Bulletin of Economics & Statistics": 27.677,
            "International Journal of Forecasting": 15.144,
            "World Development": 18.796,
        }
        assert (
            resolve_repec_journal_if(
                canonical_issn="0305-9049",
                repec_series="repec:bis:biswps",
                journal_name="Oxford Bulletin of Economics and Statistics",
                name_to_if=raw_name_map,
            )
            == 27.677
        )
        assert (
            resolve_repec_journal_if(
                canonical_issn="0169-2070",
                repec_series="repec:bis:biswps",
                journal_name="International Journal of Forecasting",
                name_to_if=raw_name_map,
            )
            == 15.144
        )
        assert (
            resolve_repec_journal_if(
                canonical_issn="0305-750X",
                repec_series=None,
                journal_name="World Development",
                name_to_if=raw_name_map,
            )
            == 18.796
        )
