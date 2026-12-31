"""Offline unit tests for normalize.py covering all empirically discovered edge cases."""

from __future__ import annotations

import re

import pytest

from config import FIELD_TAXONOMY
from models import AuthorInfo
from normalize import (
    canonicalize_issn,
    canonicalize_journal_and_issn,
    classify_field,
    clean_crossref_abstract,
    clean_title,
    compute_citation_velocity,
    compute_decade,
    extract_ascii_surname,
    extract_display_surname,
    extract_nber_wp_id,
    extract_pull_notice_works,
    extract_referenced_works,
    extract_repec_handle,
    fold_ascii,
    format_authors_short,
    generate_slug,
    normalize_author_name,
    normalize_counts_by_year,
    normalize_doi,
    normalize_orcid,
    reconstruct_abstract_from_aii,
    resolve_canonical_year,
    select_best_abstract,
    strip_oa_id,
)


class TestDoiAndIdentifiers:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("10.1257/AER.100.2.573", "10.1257/aer.100.2.573"),
            ("https://doi.org/10.1016/0304-405X(93)90023-5", "10.1016/0304-405x(93)90023-5"),
            ("http://dx.doi.org/10.2307/1926047.", "10.2307/1926047"),
            ("doi: 10.1086/262002,", "10.1086/262002"),
            ("  HTTPS://DOI.ORG/10.1023/A:1020139631000 ", "10.1023/a:1020139631000"),
            ("not-a-doi", None),
            ("", None),
            (None, None),
        ],
    )
    def test_normalize_doi(self, raw: str | None, expected: str | None) -> None:
        assert normalize_doi(raw) == expected

    def test_strip_oa_id_and_orcid(self) -> None:
        assert strip_oa_id("https://openalex.org/W2157028860") == "W2157028860"
        assert strip_oa_id("W1989864366") == "W1989864366"
        assert strip_oa_id("invalid") is None
        assert normalize_orcid("https://orcid.org/0000-0003-4355-1411") == "0000-0003-4355-1411"
        assert normalize_orcid("0000-0002-1825-009x") == "0000-0002-1825-009X"
        assert normalize_orcid("bad-orcid") is None

    def test_issn_alias_canonicalization(self) -> None:
        assert canonicalize_issn("1531-4650") == "0033-5533"  # QJE e-ISSN -> print ISSN
        assert canonicalize_issn("1944-7981") == "0002-8282"  # AER e-ISSN -> print ISSN
        assert canonicalize_issn("1945-774X") == "1945-7731"  # AEJ:Policy alias
        assert canonicalize_issn("1537-5366") == "0022-2186"  # JLE e-ISSN -> print ISSN


class TestTransliterationAndAuthors:
    def test_all_16_pre_nfkd_european_chars(self) -> None:
        # œ, Œ, æ, Æ, ø, Ø, ł, Ł, ß, đ, Đ, ð, Ð, þ, Þ, ı
        sample = "œŒæÆøØłŁßđĐðÐþÞı"
        assert fold_ascii(sample) == "oeOeaeAeoOlLssdDdDthThi"
        assert extract_ascii_surname("Xavier D’Haultfœuille") == "dhaultfoeuille"
        assert extract_ascii_surname("Òscar Jordà") == "jorda"
        assert extract_ascii_surname("Daron Acemoğlu") == "acemoglu"
        assert extract_ascii_surname("Peter Birch Sørensen") == "sorensen"
        assert extract_ascii_surname("Andrew Weiß") == "weiss"
        assert extract_ascii_surname("Jan Błaszczak") == "blaszczak"

    def test_compound_particle_surnames_and_suffixes(self) -> None:
        assert extract_display_surname("Clément de Chaisemartin") == "de Chaisemartin"
        assert extract_ascii_surname("Clément de Chaisemartin") == "de-chaisemartin"
        assert extract_display_surname("Rafael La Porta") == "La Porta"
        assert extract_ascii_surname("Rafael La Porta") == "la-porta"
        assert extract_display_surname("Nicola Fuchs-Schündeln") == "Fuchs-Schündeln"
        assert extract_ascii_surname("Nicola Fuchs-Schündeln") == "fuchs-schundeln"
        assert extract_display_surname("John Smith Jr.") == "Smith"
        assert extract_display_surname("Robert E. Lucas, Jr.") == "Lucas"
        assert extract_display_surname("Daniel McFadden") == "McFadden"
        # Bare lowercase nobiliary particle surnames (e.g. Crossref family-only)
        assert extract_display_surname("van der Waals") == "van der Waals"
        assert extract_display_surname("de la Fuente") == "de la Fuente"
        assert extract_display_surname("de Chaisemartin") == "de Chaisemartin"
        # Must NOT consume first names Ben / Al / St
        assert extract_display_surname("Ben Bernanke") == "Bernanke"
        assert extract_display_surname("Al Roth") == "Roth"
        assert extract_display_surname("ben bernanke") == "bernanke"
        assert extract_display_surname("St. Clair") == "Clair"

    def test_all_caps_author_normalization(self) -> None:
        assert normalize_author_name("EUGENE F. FAMA") == "Eugene F. Fama"
        assert normalize_author_name("LAWRENCE R. GLOSTEN") == "Lawrence R. Glosten"
        assert normalize_author_name("DANIEL MCFADDEN") == "Daniel McFadden"
        assert normalize_author_name("Stephanie Schmitt\u2010Grohé") == "Stephanie Schmitt-Grohé"

    def test_format_authors_short(self) -> None:
        a1 = AuthorInfo(name="Robert M. Solow")
        a2 = AuthorInfo(name="Carmen M. Reinhart")
        a3 = AuthorInfo(name="Kenneth S. Rogoff")
        a4 = AuthorInfo(name="Clément de Chaisemartin")
        a5 = AuthorInfo(name="Xavier D’Haultfœuille")
        assert format_authors_short([a1]) == "Solow"
        assert format_authors_short([a2, a3]) == "Reinhart & Rogoff"
        assert format_authors_short([a4, a5]) == "de Chaisemartin & D’Haultfœuille"
        assert format_authors_short([a1, a2, a3]) == "Solow et al."


class TestSlugAndTitleHygiene:
    def test_slug_generation_and_collisions(self) -> None:
        used: set[str] = set()
        s1 = generate_slug("Carmen M. Reinhart", 2010, "Growth in a Time of Debt", used)
        assert s1 == "reinhart-2010-growth-time-debt"
        s2 = generate_slug("Carmen M. Reinhart", 2010, "Growth in a Time of Debt", used)
        assert s2 == "reinhart-2010-growth-time-debt-2"
        s3 = generate_slug("Carmen M. Reinhart", 2010, "Growth in a Time of Debt", used)
        assert s3 == "reinhart-2010-growth-time-debt-3"

        # Test strict 72-char cap even with ultra-long surname + title + collision suffix
        long_title = (
            "International Macroeconomic Policy Coordination Under Extraordinary "
            "Sovereign Debt Overhang Regimes and Structural Transformation"
        )
        long_author = "Maximilian von Schwartzenberg-Hohenzollern"
        l1 = generate_slug(long_author, 2024, long_title, used)
        l2 = generate_slug(long_author, 2024, long_title, used)
        for sl in (s1, s2, s3, l1, l2):
            assert len(sl) <= 72
            assert re.fullmatch(r"^[a-z0-9]+(?:-[a-z0-9]+)*$", sl)
        assert l2.endswith("-2")

    def test_clean_title_edge_cases(self) -> None:
        # Elsevier embedded footnote acknowledgement
        bsv = "A model of investor sentiment1We are grateful to the NSF for financial support."
        assert clean_title(bsv) == "A model of investor sentiment"
        # JFE trailing star & QJE trailing asterisk
        assert clean_title("Corporate governance and firm performance☆") == "Corporate governance and firm performance"
        assert clean_title("The Rate of Return on Everything, 1870–2015*") == "The Rate of Return on Everything, 1870–2015"
        # Phillips 1958 trailing footnote digit & Wiley <sup>
        assert (
            clean_title("The Relation between Unemployment and Wage Rates, 1861–1957 1")
            == "The Relation between Unemployment and Wage Rates, 1861–1957"
        )
        assert clean_title("Phillips Curve<sup>1</sup>") == "Phillips Curve"
        # HTML entity & Unicode hyphen U+2010
        assert clean_title("R &amp; D\u2010Based Models of Economic Growth") == "R & D-Based Models of Economic Growth"
        # ALL-CAPS Wiley title
        assert (
            clean_title("FINANCIAL RATIOS, DISCRIMINANT ANALYSIS AND THE PREDICTION OF CORPORATE BANKRUPTCY")
            == "Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy"
        )
        # C1 control char \x9d + trailing star (Coles et al. 2008) & newline preservation
        assert clean_title("Boards: Does one size fit all\x9d☆") == "Boards: Does one size fit all"
        assert clean_title("Line One\nLine Two\u200b") == "Line One Line Two"
        # Expanded Elsevier embedded footnote acknowledgement (Fama 1998)
        fama98 = (
            "Market efficiency, long-term returns, and behavioral finance1"
            "The comments of Brad Barber, David Hirshleifer, and a referee have been helpful. "
            "Kenneth French and Jay Ritter get special thanks.1"
        )
        assert clean_title(fama98) == "Market efficiency, long-term returns, and behavioral finance"
        assert clean_title("Asset Pricing2For helpful comments we thank the editor.") == "Asset Pricing"
        assert clean_title("Market Risk1Special thanks to referees.") == "Market Risk"
        # Glued trailing Elsevier footnote digit (Basu 1997) without breaking genuine numbers
        assert (
            clean_title("The conservatism principle and the asymmetric timeliness of earnings1")
            == "The conservatism principle and the asymmetric timeliness of earnings"
        )
        for preserved in (
            "How to Do xtabond2",
            "Measuring R2 in Asset Pricing",
            "Global CO2 Emissions and Growth",
            "Health Outcomes on SF-36 Scales",
            "Forecasting the S&P 500 Index",
            "Macroeconomic Policy, 1945–1964",
            "Monetary Theory, Part 1",
            "Economic History, Vol 2",
            "Evaluating Mark 5 Models",
        ):
            assert clean_title(preserved) == preserved


class TestYearAbstractsAndLocations:
    def test_year_precedence(self) -> None:
        # KN 2014: CR print 2014 beats OA online-first 2013
        assert resolve_canonical_year(
            is_working_paper=False, year_published_print=2014, year_issued=2013, year_openalex=2013
        ) == 2014
        # ANRR 2019: CR print 2019 beats OA online-first 2018
        assert resolve_canonical_year(
            is_working_paper=False, year_published_print=2019, year_openalex=2018
        ) == 2019
        # FF 1992: CR print 1992 beats 2012 retroactive online digitization
        assert resolve_canonical_year(
            is_working_paper=False, year_published_print=1992, year_published_online=2012, year_openalex=1992
        ) == 1992
        # Retroactive digitization guard when published-print is missing
        assert resolve_canonical_year(
            is_working_paper=False, year_published_print=None, year_issued=2012, year_openalex=1992
        ) == 1992
        # Online-only 2021 article
        assert resolve_canonical_year(
            is_working_paper=False, year_published_online=2021, year_openalex=2021
        ) == 2021
        # Standalone NBER WP
        assert resolve_canonical_year(
            is_working_paper=True, year_issued=2010, year_published_online=2010, year_openalex=2010
        ) == 2010

    def test_decade_and_velocity(self) -> None:
        assert compute_decade(1957) == "1950s"
        assert compute_decade(2020) == "2020s"
        assert compute_citation_velocity(1000, 2016, reference_year=2026) == 100.0
        # Min denominator 1 when year == reference_year
        assert compute_citation_velocity(50, 2026, reference_year=2026) == 50.0

    def test_abstract_reconstruction_and_jats_cleaning(self) -> None:
        aii = {"Abstract:": [0], "We": [1], "study": [2], "growth": [3], "and": [4], "public": [5], "debt.": [6]}
        assert reconstruct_abstract_from_aii(aii) == "We study growth and public debt."
        assert reconstruct_abstract_from_aii({"Too": [0], "short": [1]}) is None

        jats = "<jats:title>ABSTRACT</jats:title><jats:p>This paper examines &amp; tests capital asset pricing models.</jats:p>"
        assert clean_crossref_abstract(jats) == "This paper examines & tests capital asset pricing models."
        assert select_best_abstract(None, clean_crossref_abstract(jats)) == (
            "This paper examines & tests capital asset pricing models."
        )

    def test_abstract_hygiene_strips_disclaimers_copyright_and_rejects_garbage(self) -> None:
        # Strips RePEc borrowed-abstract disclaimer AND trailing publisher copyright
        borrowed_cr = (
            "Social welfare functions are analyzed in general equilibrium. "
            "Copyright 1989 by The Econometric Society."
            "(This abstract was borrowed from another version of this item.)"
        )
        assert clean_crossref_abstract(borrowed_cr) == (
            "Social welfare functions are analyzed in general equilibrium."
        )
        wiley_cr = (
            "We examine panel unit root tests across 17 OECD countries. "
            "Copyright © 2001 John Wiley & Sons, Ltd."
        )
        assert clean_crossref_abstract(wiley_cr) == (
            "We examine panel unit root tests across 17 OECD countries."
        )
        es_year_end = (
            "Neighborhood poverty rates and household outcomes are approximately linear. "
            "Copyright The Econometric Society 2007."
        )
        assert clean_crossref_abstract(es_year_end) == (
            "Neighborhood poverty rates and household outcomes are approximately linear."
        )
        all_rights = "We estimate fiscal multipliers from military news shocks. © 2020 Elsevier B.V. All rights reserved."
        assert clean_crossref_abstract(all_rights) == (
            "We estimate fiscal multipliers from military news shocks."
        )

        # Rejects JSTOR Terms of Service boilerplate (Grossman & Hart 1983)
        jstor_tos = (
            "you have obtained prior permission, you may not download an entire issue of a journal "
            "or multiple copies of articles, and you may use content in the JSTOR archive only for "
            "your personal, non-commercial use."
        )
        assert clean_crossref_abstract(jstor_tos) is None

        # Rejects RATS/Stata software script descriptions (Swamy 1970)
        rats_src = (
            "Computes a GLS matrix weighted estimator for a panel data set. "
            "meangroup.src does a similar estimator. "
            "(This abstract was borrowed from another version of this item.)"
        )
        assert clean_crossref_abstract(rats_src) is None
        assert clean_crossref_abstract("This RATS procedure estimates a structural VAR model.") is None

        # Rejects library catalog dates, conference notices, raw file notices
        assert clean_crossref_abstract('"September 1981"--p. [1] "Latest revision December 1983."--p. [1]') is None
        assert clean_crossref_abstract("Presented at the American Finance Association Meeting, New York, December 1973.") is None
        assert clean_crossref_abstract("Data on natural resource abundance and economic growth, available as xls and dta files.") is None

        # Rejects pure comma-separated keyword lists
        assert clean_crossref_abstract("Financial ratios, Solvability, Predictability") is None
        assert (
            clean_crossref_abstract(
                "macroeconomics, Beveridge Curve, Phillips curve, labor market dynamics, shocks, employment"
            )
            is None
        )

        # Rejects severely truncated mid-sentence fragments (Blanchflower & Oswald 2004)
        assert (
            clean_crossref_abstract(
                "contains interesting ideas about the post-war period and possible reasons for a lack of rising"
            )
            is None
        )

    def test_pull_notice_works_and_locations(self) -> None:
        raw_pulls = [
            {
                "id": "https://openalex.org/W7134121752",
                "display_name": "Retraction Note",
                "link_type": "retraction",
            },
            "https://openalex.org/W1990817427",
            {"id": "https://openalex.org/W7134121752", "link_type": "retraction"},
        ]
        assert extract_pull_notice_works(raw_pulls) == ["W7134121752", "W1990817427"]
        assert extract_referenced_works(["https://openalex.org/W1", "https://openalex.org/W2", "https://openalex.org/W1"]) == ["W1", "W2"]

        assert (
            extract_nber_wp_id(location_ids=["pmh:oai:RePEc:nbr:nberwo:24112"])
            == "w24112"
        )
        assert (
            extract_nber_wp_id(urls=["https://www.nber.org/papers/w15512.pdf"])
            == "w15512"
        )
        assert (
            extract_repec_handle(
                location_ids=[
                    "pmh:oai:RePEc:nbr:nberwo:15639",
                    "pmh:oai:RePEc:bla:jfinan:v:47:y:1992:i:2:p:427-65",
                ]
            )
            == "RePEc:bla:jfinan:v:47:y:1992:i:2:p:427-65"
        )

    def test_counts_by_year_ascending_and_bool_guard(self) -> None:
        raw = [
            {"year": 2026, "cited_by_count": 120},
            {"year": 2024, "cited_by_count": 180},
            {"year": 2025, "cited_by_count": 150},
            {"year": 2023, "cited_by_count": True},  # bool is subclass of int -> MUST be ignored!
            {"year": True, "cited_by_count": 99},
        ]
        norm = normalize_counts_by_year(raw)
        assert [(x.year, x.count) for x in norm] == [(2024, 180), (2025, 150), (2026, 120)]
        # Bool positions inside abstract_inverted_index MUST be ignored
        assert reconstruct_abstract_from_aii({"We": [True], "study": [False]}) is None

    def test_canonicalize_journal_defeats_ebook_hijack(self) -> None:
        # Coase 1960: OA primary_location.source is eBook, Crossref has JLE
        j, issn = canonicalize_journal_and_issn(
            doi="10.1086/466560",
            issns_crossref=["0022-2186"],
            journal_crossref="The Journal of Law and Economics",
            journal_openalex="Princeton University Press eBooks",
            journal_openalex_type="ebook platform",
        )
        assert j == "Journal of Law and Economics"
        assert issn == "0022-2186"


class TestTwelveBucketClassifier:
    def test_all_12_buckets_reachable_and_edge_cases(self) -> None:
        seen: set[str] = set()
        cases = [
            # Flagship anchor lock
            dict(title="Growth in a Time of Debt", flagship_replication_ids=["REP-19"]),
            # Engle-Granger override despite OA Monetary Policy topic
            dict(title="Co-Integration and Error Correction: Representation, Estimation, and Testing", primary_topic="Monetary Policy and Economic Impact"),
            # Kahneman-Tversky 1979 -> IO & Behavioral
            dict(title="Prospect Theory: An Analysis of Decision under Risk", primary_topic="Decision-Making and Behavioral Economics"),
            # Coase 1960 -> Micro Theory
            dict(title="The Problem of Social Cost", issn="0022-2186", primary_topic="Law, Economics, and Judicial Systems"),
            # Growth
            dict(title="A Contribution to the Theory of Economic Growth", primary_topic="Economic Growth and Productivity"),
            # Monetary
            dict(title="Discretion versus policy rules in practice", primary_topic="Monetary Policy and Economic Impact"),
            # Inequality
            dict(title="Income Inequality in the United States, 1913-1998", primary_topic="Income, Poverty, and Inequality"),
            # Banking
            dict(title="Credit Booms Gone Bust: Monetary Policy, Leverage Cycles, and Financial Crises", primary_topic="Banking stability, regulation, efficiency"),
            # Asset Pricing
            dict(title="Common risk factors in the returns on stocks and bonds", primary_topic="Financial Markets and Investment Strategies"),
            # Labor
            dict(title="The Quiet Revolution That Transformed Women's Employment", primary_topic="Gender, Labor, and Family Dynamics"),
            # Trade
            dict(title="The China Syndrome: Local Labor Market Effects of Import Competition", primary_topic="Global trade and economics"),
            # Energy/Climate
            dict(title="Economic Growth and the Environment", primary_topic="Energy, Environment, Economic Growth"),
        ]
        expected = [
            "Fiscal Policy & Public Finance",
            "Econometrics & Methods",
            "Industrial Organization & Behavioral",
            "Microeconomic Theory & Game Theory",
            "Macroeconomic Growth & Institutions",
            "Inflation, Monetary Policy & Cycles",
            "Inequality & Wealth Distribution",
            "Banking, Credit & Financial Crises",
            "Asset Pricing & Corporate Finance",
            "Labor Markets & Demographics",
            "Trade, FX & International Macro",
            "Energy, Climate & Structural Change",
        ]
        for kw, exp in zip(cases, expected, strict=True):
            out = classify_field(**kw)
            assert out == exp
            seen.add(out)
        assert seen == set(FIELD_TAXONOMY)
