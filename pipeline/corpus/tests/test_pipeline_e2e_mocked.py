"""Mini end-to-end deterministic offline pipeline test verifying atomic JSON & SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import httpx

from anchor_papers import FlagshipAnchor
from fetch_corpus import run_pipeline
from models import CorpusManifest, RawCorpusPaper


def _make_mock_transport() -> httpx.MockTransport:
    """Build deterministic in-memory HTTP transport simulating Crossref, IDEAS/RePEc, and OpenAlex."""
    # 12 journal works (including 1 anchor + 1 duplicate NBER pair + 1 paratext noise item)
    cr_journal_items = [
        {
            "DOI": "10.1257/aer.100.2.573",
            "title": ["Growth in a Time of Debt"],
            "author": [{"given": "Carmen M.", "family": "Reinhart"}, {"given": "Kenneth S.", "family": "Rogoff"}],
            "published-print": {"date-parts": [[2010, 5, 1]]},
            "container-title": ["American Economic Review"],
            "ISSN": ["0002-8282"],
            "type": "journal-article",
            "is-referenced-by-count": 1863,
        },
        {
            "DOI": "10.1257/aer.frontmatter",
            "title": ["Front Matter"],
            "author": [],
            "published-print": {"date-parts": [[2010, 1, 1]]},
            "container-title": ["American Economic Review"],
            "ISSN": ["0002-8282"],
            "type": "journal-article",
            "is-referenced-by-count": 99999,
        },
    ]
    for i in range(1, 13):
        cr_journal_items.append(
            {
                "DOI": f"10.1257/aer.mock.{i:03d}",
                "title": [f"Empirical Macroeconomic Dynamics Study Number {i}"],
                "author": [{"given": "Alex", "family": f"Researcher{i}"}],
                "published-print": {"date-parts": [[2005 + (i % 15), 3, 1]]},
                "container-title": ["American Economic Review"],
                "ISSN": ["0002-8282"],
                "type": "journal-article",
                "is-referenced-by-count": 2000 - i * 80,
                "abstract": f"<jats:title>ABSTRACT</jats:title><jats:p>We evaluate macroeconomic model {i} using panel data.</jats:p>",
            }
        )

    cr_nber_items = [
        {
            "DOI": "10.3386/w15639",
            "title": ["Growth in a Time of Debt"],
            "author": [{"given": "Carmen M.", "family": "Reinhart"}],
            "issued": {"date-parts": [[2010, 1]]},
            "type": "report",
            "is-referenced-by-count": 900,
        }
    ]

    repec_journals_html = """
    <html><body><table class="toplist">
      <tr><th>Rank</th><th>Journal</th><th>Factor</th><th>Adj</th><th>Items</th><th>All</th></tr>
      <tr><td>8</td><td><a name="repec:aea:aecrev"></a><a href="/s/aea/aecrev.html">American Economic Review</a></td><td>86.051</td><td>100</td><td>2000</td><td>50000</td></tr>
    </table></body></html>
    """
    repec_items_html = """
    <html><body><table class="toplist">
      <tr><th>Rank</th><th>Item</th><th>Citations</th></tr>
      <tr>
        <td>1</td>
        <td>
          <A NAME="repec:aea:aecrev:v:100:y:2010:i:2:p:573-78"></A>
          <LI>Carmen M. Reinhart &amp; Kenneth S. Rogoff, 2010. "<B><A HREF="https://ideas.repec.org/a/aea/aecrev/v100y2010i2p573-78.html">Growth in a Time of Debt</A></B>," <A HREF="https://ideas.repec.org/s/aea/aecrev.html">American Economic Review</A></LI>
          <div id="otherversion"><UL>
            <A NAME="repec:nbr:nberwo:15639"></A>
            <LI>Carmen M. Reinhart, 2010. "<B><A HREF="https://ideas.repec.org/p/nbr/nberwo/15639.html">Growth in a Time of Debt</A></B>," <A HREF="https://ideas.repec.org/s/nbr/nberwo.html">NBER</A></LI>
          </UL></div>
        </td>
        <td>1120</td>
      </tr>
    </table></body></html>
    """

    anchor_works_cr = {
        "10.2307/1926047": {
            "DOI": "10.2307/1926047",
            "title": ["Technical Change and the Aggregate Production Function"],
            "author": [{"given": "Robert M.", "family": "Solow"}],
            "published-print": {"date-parts": [[1957, 8]]},
            "container-title": ["The Review of Economics and Statistics"],
            "ISSN": ["0034-6535"],
            "type": "journal-article",
            "is-referenced-by-count": 7356,
        },
        "10.1086/680580": {
            "DOI": "10.1086/680580",
            "title": ["Productivity and Potential Output before, during, and after the Great Recession"],
            "author": [{"given": "John G.", "family": "Fernald"}],
            "published-print": {"date-parts": [[2015]]},
            "container-title": ["NBER Macroeconomics Annual"],
            "ISSN": ["0889-3365"],
            "type": "journal-article",
            "is-referenced-by-count": 199,
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "ideas.repec.org/top/top.journals.simple.html" in url:
            return httpx.Response(200, text=repec_journals_html)
        if "ideas.repec.org/top/top.item.nbcites.html" in url:
            return httpx.Response(200, text=repec_items_html)
        if "api.crossref.org/journals/" in url:
            return httpx.Response(200, json={"message": {"items": cr_journal_items}})
        if "api.crossref.org/prefixes/10.3386/works" in url:
            return httpx.Response(200, json={"message": {"items": cr_nber_items, "next-cursor": None}})
        if "api.crossref.org/works/" in url:
            for doi, item in anchor_works_cr.items():
                if doi in url:
                    return httpx.Response(200, json={"message": item})
            return httpx.Response(404, json={"error": "not found"})
        if "api.openalex.org/works/https://doi.org/" in url:
            doi_part = url.split("https://doi.org/", 1)[1].split("?", 1)[0].lower()
            if doi_part in {"10.1257/aer.100.2.573", "10.3386/w15639"}:
                return httpx.Response(
                    200,
                    headers={"x-ratelimit-credits-used": "0"},
                    json={
                        "id": "https://openalex.org/W2157028860",
                        "doi": "https://doi.org/10.3386/w15639",
                        "title": "Growth in a Time of Debt",
                        "publication_year": 2010,
                        "type": "article",
                        "cited_by_count": 4590,
                        "fwci": 297.45,
                        "citation_normalized_percentile": {"value": 0.9999},
                        "counts_by_year": [{"year": 2026, "cited_by_count": 300}, {"year": 2025, "cited_by_count": 400}],
                        "open_access": {"is_oa": True, "oa_status": "green", "oa_url": "https://www.nber.org/papers/w15639.pdf"},
                        "authorships": [
                            {"author": {"display_name": "Carmen M. Reinhart"}, "institutions": [{"display_name": "Harvard University"}]},
                            {"author": {"display_name": "Kenneth S. Rogoff"}, "institutions": [{"display_name": "Harvard University"}]},
                        ],
                        "locations": [{"id": "pmh:oai:RePEc:nbr:nberwo:15639", "doi": "10.1257/aer.100.2.573"}],
                        "referenced_works_count": 1,
                        "referenced_works": ["https://openalex.org/W100"],
                        "is_retracted": False,
                        "is_pulled": False,
                        "pull_notice_works": [],
                        "primary_topic": {"display_name": "Fiscal Policies and Political Economy", "field": {"id": "https://openalex.org/fields/20"}},
                    },
                )
            if doi_part == "10.2307/1926047":
                return httpx.Response(
                    200,
                    headers={"x-ratelimit-credits-used": "0"},
                    json={
                        "id": "https://openalex.org/W1989864366",
                        "doi": "https://doi.org/10.2307/1926047",
                        "title": "Technical Change and the Aggregate Production Function",
                        "publication_year": 1957,
                        "type": "article",
                        "cited_by_count": 17172,
                        "counts_by_year": [{"year": 2026, "cited_by_count": 500}],
                        "open_access": {"is_oa": False, "oa_status": "closed", "oa_url": None},
                        "authorships": [{"author": {"display_name": "Robert M. Solow"}, "institutions": [{"display_name": "MIT"}]}],
                        "referenced_works_count": 0,
                        "referenced_works": [],
                        "primary_topic": {"display_name": "Economic Growth and Productivity", "field": {"id": "https://openalex.org/fields/20"}},
                    },
                )
            if doi_part == "10.1086/680580":
                return httpx.Response(
                    200,
                    headers={"x-ratelimit-credits-used": "0"},
                    json={
                        "id": "https://openalex.org/W3125876211",
                        "doi": "https://doi.org/10.1086/680580",
                        "title": "Productivity and Potential Output before, during, and after the Great Recession",
                        "publication_year": 2015,
                        "type": "article",
                        "cited_by_count": 335,
                        "counts_by_year": [{"year": 2026, "cited_by_count": 40}],
                        "open_access": {"is_oa": True, "oa_status": "green", "oa_url": None},
                        "authorships": [{"author": {"display_name": "John G. Fernald"}, "institutions": [{"display_name": "INSEAD"}]}],
                        "referenced_works_count": 0,
                        "referenced_works": [],
                        "primary_topic": {"display_name": "Economic Growth and Productivity", "field": {"id": "https://openalex.org/fields/20"}},
                    },
                )
            m = re.search(r"mock\.(\d+)$", doi_part)
            if m:
                idx = int(m.group(1))
                return httpx.Response(
                    200,
                    headers={"x-ratelimit-credits-used": "0"},
                    json={
                        "id": f"https://openalex.org/W80000{idx:03d}",
                        "doi": f"https://doi.org/{doi_part}",
                        "title": f"Empirical Macroeconomic Dynamics Study Number {idx}",
                        "publication_year": 2005 + (idx % 15),
                        "type": "article",
                        "cited_by_count": 4000 - idx * 150,
                        "counts_by_year": [{"year": 2025, "cited_by_count": 100}, {"year": 2026, "cited_by_count": 110}],
                        "open_access": {"is_oa": False, "oa_status": "closed", "oa_url": None},
                        "authorships": [{"author": {"display_name": f"Alex Researcher{idx}"}, "institutions": [{"display_name": "LSE"}]}],
                        "referenced_works_count": 0,
                        "referenced_works": [],
                        "primary_topic": {"display_name": "Monetary Policy and Economic Impact", "field": {"id": "https://openalex.org/fields/20"}},
                    },
                )
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(404, json={"error": f"unhandled {url}"})

    return httpx.MockTransport(handler)


def test_mini_pipeline_e2e_deterministic_and_sha256_verified(tmp_path: Path) -> None:
    mock_anchors = (
        FlagshipAnchor("REP-01", "10.2307/1926047", "W1989864366", 1957, "Macroeconomic Growth & Institutions"),
        FlagshipAnchor("REP-09", "10.1086/680580", "W3125876211", 2015, "Macroeconomic Growth & Institutions"),
        FlagshipAnchor("REP-19", "10.1257/aer.100.2.573", "W2157028860", 2010, "Fiscal Policy & Public Finance", oa_doi_alias="10.3386/w15639", nber_wp_id="w15639"),
    )
    out_corpus = tmp_path / "corpus_1000.json"
    out_manifest = tmp_path / "corpus_manifest.json"
    out_cache = tmp_path / "http_cache.sqlite"

    # Run 1 (cold cache)
    with httpx.Client(transport=_make_mock_transport()) as mock_client:
        corpus1, manifest1 = run_pipeline(
            output_path=out_corpus,
            manifest_path=out_manifest,
            cache_path=out_cache,
            target_size=10,
            issns=("0002-8282",),
            journal_rows=20,
            nber_pages=1,
            nber_rows=10,
            max_repec_rank=10,
            max_repec_bib_calls=10,
            max_openalex=30,
            anchors=mock_anchors,
            companion_seed_dois=(),
            httpx_client=mock_client,
            sleep_fn=lambda _: None,
            disable_rate_limit=True,
        )

    assert len(corpus1) == 10
    assert out_corpus.exists() and out_manifest.exists()
    raw_bytes = out_corpus.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == manifest1.output_sha256
    assert len(raw_bytes) == manifest1.output_bytes
    assert manifest1.output_file == str(out_corpus)

    # Validate written JSON strictly through RawCorpusPaper and CorpusManifest
    parsed_records = [RawCorpusPaper.model_validate(item) for item in json.loads(raw_bytes.decode("utf-8"))]
    parsed_manifest = CorpusManifest.model_validate(json.loads(out_manifest.read_text(encoding="utf-8")))
    assert len(parsed_records) == 10
    assert parsed_manifest.flagship_anchors.covered == 3
    assert parsed_manifest.flagship_anchors.missing_ids == []
    # Verify RR AER merged with NBER w15639 keeping AER DOI & attaching w15639 + RePEc handle
    rr = next(r for r in parsed_records if "REP-19" in r.flagship_replication_ids)
    assert rr.doi == "10.1257/aer.100.2.573"
    assert rr.nber_wp_id == "w15639"
    assert rr.repec_handle == "RePEc:aea:aecrev:v:100:y:2010:i:2:p:573-78"
    assert rr.repec_journal_if == 86.051
    # Verify low-cite anchor REP-09 (335 cites) included via whitelist & sorted monotonically
    assert parsed_records[-1].doi == "10.1086/680580"
    assert all(
        parsed_records[i].citations.openalex >= parsed_records[i + 1].citations.openalex
        for i in range(9)
    )

    # Run 2 (warm cache): zero live requests, byte-for-byte identical SHA-256!
    with httpx.Client(transport=_make_mock_transport()) as mock_client:
        _, manifest2 = run_pipeline(
            output_path=out_corpus,
            manifest_path=out_manifest,
            cache_path=out_cache,
            target_size=10,
            issns=("0002-8282",),
            journal_rows=20,
            nber_pages=1,
            nber_rows=10,
            max_repec_rank=10,
            max_repec_bib_calls=10,
            max_openalex=30,
            anchors=mock_anchors,
            companion_seed_dois=(),
            httpx_client=mock_client,
            sleep_fn=lambda _: None,
            disable_rate_limit=True,
        )
    assert manifest2.output_sha256 == manifest1.output_sha256
    assert all(p.requests_live == 0 for p in manifest2.providers.values())
