"""Offline mocked HTTP tests for SQLite cache, 429 retry, DOI quoting, OpenAlex & IDEAS parsers."""

from __future__ import annotations

from pathlib import Path

import httpx
from pytest_httpx import HTTPXMock

from enrich_openalex import apply_openalex_work, fetch_openalex_work_by_doi
from fetch_crossref import resolve_repec_item_doi
from fetch_repec import parse_repec_items_html, parse_repec_journals_html
from http_cache import PoliteHttpClient, SQLiteHttpCache
from models import CandidatePaper
from normalize import format_authors_short, generate_slug

SAMPLE_REPEC_JOURNALS_HTML = """
<html><body>
<table class="table table-condensed"><tr><td>Nav</td></tr></table>
<table class="toplist">
  <tr><th>Rank</th><th>Journal</th><th>Factor</th><th>Adj</th><th>Items</th><th>All</th></tr>
  <tr><td>1</td><td><a name="repec:oup:qjecon"></a><a href="/s/oup/qjecon.html">Quarterly Journal of Economics</a></td><td>184.238</td><td>100</td><td>2000</td><td>50000</td></tr>
  <tr><td>2</td><td><a name="repec:wly:emetrp"></a><a name="repec:ecm:emetrp"></a><a href="/s/wly/emetrp.html">Econometrica</a></td><td>137.419</td><td>90</td><td>3000</td><td>40000</td></tr>
  <tr><td></td><td><a name="repec:now:fnteco"></a><a href="/s/now/fnteco.html">Foundations and Trends in Econometrics</a></td><td>50.589</td><td>10</td><td>20</td><td>1000</td></tr>
  <tr><td></td><td>all others</td><td>0</td><td>0</td><td>0</td><td>&gt;0</td></tr>
</table>
</body></html>
"""

SAMPLE_REPEC_ITEMS_HTML = """
<html><body>
<table class="table table-condensed"><tr><td>Nav</td></tr></table>
<table class="toplist">
  <tr><th>Rank</th><th>Item</th><th>Citations</th></tr>
  <tr>
    <td>1</td>
    <td>
      <A NAME="repec:boc:bocode:rtz00169"></A>
      <LI class="list-group-item">Tom Doan, 2025. "<B><A HREF="https://ideas.repec.org/c/boc/bocode/rtz00169.html">RATS program</A></B>," <A HREF="https://ideas.repec.org/s/boc/bocode.html">SSC</A></LI>
      <div id="otherversion"><UL>
        <A NAME="repec:oup:restud:v:58:y:1991:i:2:p:277-297."></A>
        <LI>Manuel Arellano &amp; Stephen Bond, 1991. "<B><A HREF="https://ideas.repec.org/a/oup/restud/v58y1991i2p277-297..html">Some Tests of Specification for Panel Data</A></B>," <A HREF="https://ideas.repec.org/s/oup/restud.html">Review of Economic Studies</A></LI>
      </UL></div>
    </td>
    <td>15620</td>
  </tr>
  <tr>
    <td>2</td>
    <td>
      <A NAME="repec:ris:apltrx:001"></A>
      <LI>James Heckman, 2013. "<B><A HREF="https://ideas.repec.org/a/ris/apltrx/001.html">Sample Selection Bias Russian Translation</A></B>," <A HREF="https://ideas.repec.org/s/ris/apltrx.html">Applied Econometrics</A></LI>
      <div id="otherversion"><UL>
        <A NAME="repec:ecm:emetrp:v:47:y:1979:i:1:p:153-61"></A>
        <LI>James J. Heckman, 1979. "<B><A HREF="https://ideas.repec.org/a/ecm/emetrp/v47y1979i1p153-61.html">Sample Selection Bias as a Specification Error</A></B>," <A HREF="https://ideas.repec.org/s/ecm/emetrp.html">Econometrica</A></LI>
        <A NAME="repec:nbr:nberwo:0172"></A>
        <LI>James J. Heckman, 1977. "<B><A HREF="https://ideas.repec.org/p/nbr/nberwo/0172.html">Sample Selection Bias</A></B>," <A HREF="https://ideas.repec.org/s/nbr/nberwo.html">NBER Working Papers</A></LI>
      </UL></div>
    </td>
    <td>11000</td>
  </tr>
  <tr>
    <td>3</td>
    <td>
      <A NAME="repec:mtp:titles:0262232588"></A>
      <LI>Jeffrey Wooldridge, 2010. "<B><A HREF="https://ideas.repec.org/b/mtp/titles/0262232588.html">Econometric Analysis of Cross Section and Panel Data</A></B>," <A HREF="https://ideas.repec.org/s/mtp/titles.html">MIT Press Books</A></LI>
    </td>
    <td>9500</td>
  </tr>
</table>
</body></html>
"""


def test_sqlite_cache_hit_miss_and_429_retry(tmp_path: Path, httpx_mock: HTTPXMock) -> None:
    url = "https://api.crossref.org/works/10.2307/1926047?mailto=research@decentralised.co"
    # First attempt returns 429 (with empty headers, matching real Crossref!), second returns 200
    httpx_mock.add_response(url=url, status_code=429, content=b"Too Many Requests")
    httpx_mock.add_response(
        url=url,
        status_code=200,
        json={"message": {"DOI": "10.2307/1926047", "title": ["Technical Change"]}},
    )

    cache = SQLiteHttpCache(tmp_path / "cache.sqlite")
    with httpx.Client() as raw_client:
        client = PoliteHttpClient(
            cache=cache,
            httpx_client=raw_client,
            sleep_fn=lambda _: None,
            disable_rate_limit=True,
        )
        r1 = client.get(url, source_tag="crossref_work")
        assert r1.status_code == 200
        assert not r1.from_cache

        # Second call MUST hit SQLite cache with zero network requests (even with reordered params)
        r2 = client.get(url, source_tag="crossref_work")
        assert r2.status_code == 200
        assert r2.from_cache
        stats = client.get_provider_stats()["crossref"]
        assert stats.http_429_retries == 1
        assert stats.cache_misses == 1
        assert stats.cache_hits == 1
        assert stats.requests_live == 2

    # Confirm 429 was NOT cached; only 200 is persisted
    assert cache.count_by_source() == {"crossref_work": {200: 1}}
    cache.close()


def test_openalex_doi_url_quoting_404_and_pull_notice_parsing(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    doi_parens = "10.1016/0304-405x(93)90023-5"
    expected_url = (
        "https://api.openalex.org/works/https://doi.org/"
        "10.1016/0304-405x%2893%2990023-5?mailto=research@decentralised.co"
    )
    httpx_mock.add_response(
        url=expected_url,
        status_code=200,
        headers={"x-ratelimit-credits-used": "0"},
        json={
            "id": "https://openalex.org/W1995834279",
            "doi": "https://doi.org/10.3386/w99999",  # Simulated OA alias must NOT overwrite DOI!
            "title": "Common risk factors in the returns on stocks and bonds",
            "publication_year": 1993,
            "type": "article",
            "cited_by_count": 32184,
            "fwci": 44.65,
            "citation_normalized_percentile": {"value": 0.99938},
            "counts_by_year": [
                {"year": 2026, "cited_by_count": 900},
                {"year": 2025, "cited_by_count": 1100},
            ],
            "open_access": {"is_oa": True, "oa_status": "green", "oa_url": "https://example.org/ff93.pdf"},
            "authorships": [
                {
                    "author": {"display_name": "Eugene F. Fama", "orcid": "https://orcid.org/0000-0001-2345-6789"},
                    "institutions": [{"display_name": "University of Chicago"}],
                }
            ],
            "locations": [
                {"id": "pmh:oai:RePEc:eee:jfinec:v:33:y:1993:i:1:p:3-56", "doi": "10.1016/0304-405x(93)90023-5"},
                {"id": "pmh:oai:RePEc:nbr:nberwo:99999", "landing_page_url": "https://www.nber.org/papers/w99999.pdf"},
            ],
            "referenced_works_count": 1,
            "referenced_works": ["https://openalex.org/W10001"],
            "is_retracted": False,
            "is_pulled": True,
            "pull_notice_works": [
                {"id": "https://openalex.org/W7134121752", "display_name": "Note", "link_type": "retraction"}
            ],
            "primary_topic": {
                "display_name": "Financial Markets and Investment Strategies",
                "field": {"id": "https://openalex.org/fields/20"},
                "subfield": {"display_name": "Finance"},
            },
        },
    )
    url_404 = "https://api.openalex.org/works/https://doi.org/10.2307/1831652?mailto=research@decentralised.co"
    httpx_mock.add_response(url=url_404, status_code=404, json={"error": "Not Found"})

    cache = SQLiteHttpCache(tmp_path / "oa.sqlite")
    with httpx.Client() as raw_client:
        client = PoliteHttpClient(
            cache=cache, httpx_client=raw_client, sleep_fn=lambda _: None, disable_rate_limit=True
        )
        oa_json = fetch_openalex_work_by_doi(client, doi_parens)
        assert oa_json is not None
        assert fetch_openalex_work_by_doi(client, "10.2307/1831652") is None

        base = CandidatePaper(doi=doi_parens, title="Common risk factors in the returns on stocks and bonds")
        enriched = apply_openalex_work(base, oa_json)
        assert enriched.doi == doi_parens  # Canonical DOI preserved!
        assert enriched.openalex_id == "W1995834279"
        assert enriched.nber_wp_id == "w99999"
        assert enriched.repec_handle == "RePEc:eee:jfinec:v:33:y:1993:i:1:p:3-56"
        assert enriched.pull_notice_works_oa == ["W7134121752"]
        assert enriched.open_access.status == "green"
        assert enriched.open_access.url == "https://example.org/ff93.pdf"
        assert [(x.year, x.count) for x in enriched.counts_by_year] == [(2025, 1100), (2026, 900)]
        assert client.get_provider_stats()["openalex"].credits_used == 0
        assert client.get_provider_stats()["openalex"].http_404 == 1
    cache.close()


def test_repec_parsers_unwrap_otherversion_and_filter_books_software() -> None:
    if_maps = parse_repec_journals_html(SAMPLE_REPEC_JOURNALS_HTML)
    assert if_maps.rows_parsed == 3  # Skipped 'all others' and nav table
    assert if_maps.issn_to_if["0033-5533"] == 184.238
    assert if_maps.issn_to_if["0012-9682"] == 137.419
    assert if_maps.series_to_if["repec:ecm:emetrp"] == 137.419
    assert if_maps.series_to_if["repec:now:fnteco"] == 50.589

    items, raw_rows, after_filter = parse_repec_items_html(SAMPLE_REPEC_ITEMS_HTML, max_rank=100)
    assert raw_rows == 3
    assert after_filter == 2  # Book #3 dropped; #1 rescued from /c/ RATS; #2 rescued from Russian reprint!
    assert items[0].repec_handle == "RePEc:oup:restud:v:58:y:1991:i:2:p:277-297."
    assert items[0].year == 1991
    assert items[1].repec_handle == "RePEc:ecm:emetrp:v:47:y:1979:i:1:p:153-61"
    assert items[1].nber_wp_id == "w0172"
    assert items[1].year == 1979


def test_crossref_bib_resolver_rejects_book_chapters_and_low_jaccard(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        status_code=200,
        json={
            "message": {
                "items": [
                    {
                        "DOI": "10.1007/book-chapter",
                        "type": "book-chapter",
                        "title": ["The Role of Monetary Policy"],
                        "author": [{"given": "Milton", "family": "Friedman"}],
                        "issued": {"date-parts": [[1968]]},
                        "is-referenced-by-count": 500,
                    },
                    {
                        "DOI": "10.3386/w3278",
                        "type": "report",
                        "title": ["Unrelated Working Paper on Trade"],
                        "author": [{"given": "Milton", "family": "Friedman"}],
                        "issued": {"date-parts": [[1990]]},
                        "is-referenced-by-count": 50,
                    },
                ]
            }
        },
    )
    cache = SQLiteHttpCache(tmp_path / "bib.sqlite")
    with httpx.Client() as raw_client:
        client = PoliteHttpClient(
            cache=cache, httpx_client=raw_client, sleep_fn=lambda _: None, disable_rate_limit=True
        )
        res = resolve_repec_item_doi(
            client,
            title="The Role of Monetary Policy",
            authors_raw="Milton Friedman",
            series_name="American Economic Review",
            series_key="repec:aea:aecrev",
            prefix="a",
            year=1968,
            repec_handle="RePEc:aea:aecrev:v:58:y:1968:i:1:p:1-17",
            repec_citations=3000,
        )
        assert res is None  # Zero false positives!
    cache.close()


def test_openalex_non_latin_display_name_prefers_latin_raw_author_name() -> None:
    base = CandidatePaper(
        doi="10.1093/restud/rdae007",
        title="Revisiting Event-Study Designs: Robust and Efficient Estimation",
    )
    oa_payload = {
        "id": "https://openalex.org/W3196836501",
        "doi": "https://doi.org/10.1093/restud/rdae007",
        "title": "Revisiting Event-Study Designs: Robust and Efficient Estimation",
        "publication_year": 2024,
        "type": "article",
        "cited_by_count": 3022,
        "authorships": [
            {
                "raw_author_name": "Kirill Borusyak",
                "author": {
                    "display_name": "Борусяк Кирилл Константинович",
                    "orcid": "https://orcid.org/0000-0002-2613-0634",
                },
                "institutions": [{"display_name": "University of California, Berkeley"}],
            },
            {
                "raw_author_name": "Xavier Jaravel",
                "author": {
                    "display_name": "Xavier Jaravel",
                    "orcid": "https://orcid.org/0000-0001-9228-2137",
                },
                "institutions": [{"display_name": "London School of Economics"}],
            },
            {
                "raw_author_name": "Jann Spiess",
                "author": {
                    "display_name": "Jann Spiess",
                    "orcid": "https://orcid.org/0000-0002-4120-8241",
                },
                "institutions": [{"display_name": "Stanford University"}],
            },
        ],
    }
    enriched = apply_openalex_work(base, oa_payload)
    assert enriched.openalex_authors[0].name == "Kirill Borusyak"
    assert enriched.openalex_authors[0].orcid == "0000-0002-2613-0634"
    assert enriched.openalex_authors[0].institution == "University of California, Berkeley"
    assert format_authors_short(enriched.openalex_authors) == "Borusyak et al."
    slug = generate_slug(
        enriched.openalex_authors[0].name,
        2024,
        enriched.title,
        set(),
    )
    assert slug.startswith("borusyak-2024-")


def test_crossref_bib_resolver_rejects_suffix_comment_and_short_surname_substring(
    tmp_path: Path,
) -> None:
    cache = SQLiteHttpCache(tmp_path / "bib_edge.sqlite")

    # 1. Suffix ": Comment" MUST be rejected when query is original paper
    def _comment_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1257/aer.102.6.3077",
                            "type": "journal-article",
                            "title": [
                                "The Colonial Origins of Comparative Institutional Development Empirical Investigation: Comment"
                            ],
                            "author": [{"given": "Daron", "family": "Acemoglu"}],
                            "issued": {"date-parts": [[2002]]},
                            "ISSN": ["0002-8282"],
                            "is-referenced-by-count": 200,
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_comment_handler)) as raw:
        cl = PoliteHttpClient(cache=cache, httpx_client=raw, sleep_fn=lambda _: None, disable_rate_limit=True)
        assert (
            resolve_repec_item_doi(
                cl,
                title="The Colonial Origins of Comparative Institutional Development Empirical Investigation",
                authors_raw="Daron Acemoglu",
                series_name="American Economic Review",
                series_key="repec:aea:aecrev",
                prefix="a",
                year=2001,
                repec_handle="RePEc:aea:aecrev:v:91:y:2001:i:5:p:1369-1401",
                repec_citations=5000,
            )
            is None
        )

    # 2. 2-letter surname "Wei Li" MUST NOT match "A. W. Phillips" ("li" in "phillips")
    def _short_surname_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1257/aer.fake.li",
                            "type": "journal-article",
                            "title": [
                                "The Relation between Unemployment and Money Wage Rates in the United Kingdom"
                            ],
                            "author": [{"given": "Wei", "family": "Li"}],
                            "issued": {"date-parts": [[1958]]},
                            "ISSN": ["0002-8282"],
                            "is-referenced-by-count": 100,
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_short_surname_handler)) as raw:
        cl = PoliteHttpClient(cache=cache, httpx_client=raw, sleep_fn=lambda _: None, disable_rate_limit=True)
        assert (
            resolve_repec_item_doi(
                cl,
                title="The Relation between Unemployment and Money Wage Rates in the United Kingdom",
                authors_raw="A. W. Phillips",
                series_name="Economica",
                series_key="repec:bla:econom",
                prefix="a",
                year=1958,
                repec_handle="RePEc:bla:econom:v:25:y:1958:p:283-299",
                repec_citations=2000,
            )
            is None
        )

    # 3. Compound/married name >= 4 chars ("Roback" in "Roback Morse") MUST still match
    def _compound_surname_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1086/261120",
                            "type": "journal-article",
                            "title": ["Wages, Rents, and the Quality of Life"],
                            "author": [{"given": "Jennifer", "family": "Roback Morse"}],
                            "issued": {"date-parts": [[1982]]},
                            "ISSN": ["0022-3808"],
                            "is-referenced-by-count": 1500,
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_compound_surname_handler)) as raw:
        cl = PoliteHttpClient(cache=cache, httpx_client=raw, sleep_fn=lambda _: None, disable_rate_limit=True)
        hit = resolve_repec_item_doi(
            cl,
            title="Wages, Rents, and the Quality of Life",
            authors_raw="Jennifer Roback",
            series_name="Journal of Political Economy",
            series_key="repec:ucp:jpolec",
            prefix="a",
            year=1982,
            repec_handle="RePEc:ucp:jpolec:v:90:y:1982:i:6:p:1257-78",
            repec_citations=1200,
        )
        assert hit is not None
        assert hit.doi == "10.1086/261120"

    cache.close()


def test_repec_journals_strips_publisher_suffix_and_openalex_credits_use_max(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    html_with_publishers = """
    <html><body><table class="toplist">
      <tr><th>Rank</th><th>Journal</th><th>Factor</th><th>Adj</th><th>Items</th><th>All</th></tr>
      <tr><td>20</td><td><a name="repec:bla:obuest"></a><a href="/s/bla/obuest.html">Oxford Bulletin of Economics and Statistics, Department of Economics, University of Oxford</a></td><td>27.677</td><td>10</td><td>500</td><td>5000</td></tr>
      <tr><td>35</td><td><a name="repec:eee:wdevel"></a><a href="/s/eee/wdevel.html">World Development, Elsevier</a></td><td>18.796</td><td>10</td><td>500</td><td>5000</td></tr>
      <tr><td>45</td><td><a name="repec:eee:intfor"></a><a href="/s/eee/intfor.html">International Journal of Forecasting, Elsevier</a></td><td>15.144</td><td>10</td><td>500</td><td>5000</td></tr>
    </table></body></html>
    """
    maps = parse_repec_journals_html(html_with_publishers)
    assert maps.name_to_if["oxford bulletin of economics and statistics"] == 27.677
    assert maps.name_to_if["world development"] == 18.796
    assert maps.name_to_if["international journal of forecasting"] == 15.144

    # Cumulative OpenAlex x-ratelimit-credits-used header tracked via max(), not additive +=
    u1 = "https://api.openalex.org/works/W1?mailto=research@decentralised.co"
    u2 = "https://api.openalex.org/works/W2?mailto=research@decentralised.co"
    httpx_mock.add_response(url=u1, status_code=200, headers={"x-ratelimit-credits-used": "10"}, json={"id": "W1"})
    httpx_mock.add_response(url=u2, status_code=200, headers={"x-ratelimit-credits-used": "20"}, json={"id": "W2"})
    cache = SQLiteHttpCache(tmp_path / "credits.sqlite")
    with httpx.Client() as raw_client:
        client = PoliteHttpClient(
            cache=cache, httpx_client=raw_client, sleep_fn=lambda _: None, disable_rate_limit=True
        )
        client.get(u1, source_tag="openalex_work")
        client.get(u2, source_tag="openalex_work")
        assert client.get_provider_stats()["openalex"].credits_used == 20
    cache.close()
