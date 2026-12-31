"""End-to-end mocked pipeline integration test verifying cold run + deterministic --offline replay."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pytest_httpx import HTTPXMock

from audit_1000 import load_corpus, run_audit_pipeline
from bibtex import generate_bibtex
from breakdown import build_study_breakdown
from critiques import build_pillar3_flags, run_pillar3_discovery
from crossref_audit import (
    audit_pillars_1_and_2,
    fetch_all_crossref_works,
    merge_citing_errata_into_pillar1,
)
from http_cache import AuditCache, PoliteHttpClient
from models import AuditRecord
from pillars_45 import evaluate_pillars_4_and_5
from retraction_watch import download_or_load_retraction_watch
from status import compute_audit_status, compute_highest_severity, sort_flags

CORPUS_PATH = Path(__file__).resolve().parents[3] / "data" / "intermediate" / "corpus_1000.json"


def test_end_to_end_mocked_cold_and_offline_bit_identical_replay(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    """Run all 5 pillars end-to-end against mocked HTTP endpoints, then replay strictly --offline."""
    all_papers, _ = load_corpus(CORPUS_PATH)
    # Use a 2-paper subset (Rank #442 empirical + Rank #18 econometrics control)
    subset = [p for p in all_papers if p.rank in {18, 442}]
    assert len(subset) == 2

    rw_csv_bytes = (
        b"Record ID,Title,Subject,Institution,Journal,Publisher,Country,Author,URLS,ArticleType,"
        b"RetractionDate,RetractionDOI,RetractionPubMedID,OriginalPaperDate,OriginalPaperDOI,"
        b"OriginalPaperPubMedID,RetractionNature,Reason,Paywalled,Notes,\n"
        b'9001,"Bad Cited Paper","(SOC) Economics",U,J,P,US,A,,Research Article,1/1/2012 0:00,'
        b'10.1111/bad.ret,0,1/1/2008 0:00,10.1111/retracted.ref.1,0,Retraction,Falsification,No,,\n'
    )

    # Mock RW download
    httpx_mock.add_response(
        url="https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv",
        content=rw_csv_bytes,
        headers={"ETag": '"mock-rw-etag"'},
    )

    # Mock Crossref single-DOI responses for both papers
    httpx_mock.add_response(
        url=re.compile(r"https://api\.crossref\.org/works/10\.2307%2F.*"),
        json={
            "message": {
                "DOI": subset[0].doi,
                "issued": {"date-parts": [[subset[0].year]]},
                "reference-count": 5,
                "reference": [{"key": "r1", "DOI": "10.1257/clean.ref"}],
            }
        },
    )
    httpx_mock.add_response(
        url=re.compile(r"https://api\.crossref\.org/works/10\.1257%2F.*"),
        json={
            "message": {
                "DOI": subset[1].doi,
                "issued": {"date-parts": [[subset[1].year, 5]]},
                "reference-count": 2,
                "reference": [
                    {"key": "r1", "DOI": "10.1111/retracted.ref.1"},
                    {"key": "r2", "DOI": "10.1257/clean.ref"},
                ],
            }
        },
    )

    # Mock NBER WP OA lookup, EJW, I4R, Crossref searches, and OA verification
    httpx_mock.add_response(
        url=re.compile(r"https://api\.openalex\.org/works/https://doi\.org/10\.3386/.*"),
        json={"id": "https://openalex.org/W9999999999"},
    )
    httpx_mock.add_response(
        url="https://ideas.repec.org/s/ejw/journl.html",
        text="<html><body></body></html>",
    )
    httpx_mock.add_response(
        url="https://www.i4replication.org/papers",
        text="<html><body></body></html>",
    )
    httpx_mock.add_response(
        url=re.compile(r"https://api\.crossref\.org/works\?.*"),
        json={
            "message": {
                "items": [
                    {
                        "DOI": "10.1093/cje/mockcritique",
                        "title": ["A critique of Reinhart and Rogoff on public debt"],
                        "issued": {"date-parts": [[2014]]},
                        "author": [{"family": "Herndon"}],
                    }
                ]
            }
        },
        is_reusable=True,
    )
    httpx_mock.add_response(
        url=re.compile(r"https://api\.openalex\.org/works/https://doi\.org/10\.1093/cje/mockcritique.*"),
        json={
            "id": "https://openalex.org/W8888888888",
            "doi": "https://doi.org/10.1093/cje/mockcritique",
            "title": "A critique of Reinhart and Rogoff on public debt",
            "publication_year": 2014,
            "cited_by_count": 1500,
            "primary_location": {"source": {"display_name": "Cambridge Journal of Economics"}},
            "authorships": [{"author": {"display_name": "Thomas Herndon"}}],
            "referenced_works": [f"https://openalex.org/{subset[1].paper_id}"],
            "abstract_inverted_index": {
                "We": [0],
                "replicate": [1],
                "debt": [2],
                "growth": [3],
                "and": [4, 8],
                "find": [5],
                "coding": [6],
                "errors": [7],
                "reverse": [9],
                "causality.": [10],
            },
        },
        is_reusable=True,
    )

    cache_path = tmp_path / "audit_cache.sqlite"
    rw_path = tmp_path / "retraction_watch.csv"

    def _run_once(offline: bool) -> tuple[bytes, dict[str, int]]:
        cache = AuditCache(cache_path)
        client = PoliteHttpClient(cache=cache, offline=offline, disable_rate_limit=True)
        try:
            rw_idx, _ = download_or_load_retraction_watch(rw_path, cache, offline=offline)
            cr_works = fetch_all_crossref_works(subset, client, max_workers=2)
            critiques_map = run_pillar3_discovery(
                subset, client, crossref_workers=2, openalex_workers=2
            )
            audited_at = cache.get_latest_timestamp() or "2026-12-30T00:00:00Z"
            out_records: list[AuditRecord] = []
            for p in subset:
                bd, short, clean_abs, _, _ = build_study_breakdown(p)
                ref_audit, p12 = audit_pillars_1_and_2(p, cr_works[p.doi], rw_idx)
                cdets = critiques_map[p.doi]
                p3, errata = build_pillar3_flags(p, cdets, study_type=bd.study_type)
                p12m = merge_citing_errata_into_pillar1(p12, errata, p)
                p45 = evaluate_pillars_4_and_5(p, bd, clean_abs, cdets)
                flags = sort_flags([*p12m, *p3, *p45])
                out_records.append(
                    AuditRecord(
                        rank=p.rank,
                        slug=p.slug,
                        doi=p.doi,
                        paper_id=p.paper_id,
                        study_type=bd.study_type,
                        core_claim_short=short,
                        breakdown=bd,
                        reference_audit=ref_audit,
                        published_critiques=[d.record for d in cdets],
                        flags=flags,
                        audit_status=compute_audit_status(flags),
                        flag_count=len(flags),
                        highest_severity=compute_highest_severity(flags),
                        flag_codes=[f.code for f in flags],
                        has_retraction=any(f.code == "DIRECT_RETRACTION" for f in flags),
                        cites_retracted_count=len(ref_audit.retracted_references),
                        critique_count=len(cdets),
                        bibtex=generate_bibtex(p),
                        audited_at=audited_at,
                    )
                )
            stats = {k: v.requests_live for k, v in client.get_provider_stats().items()}
            raw = json.dumps([r.model_dump(mode="json") for r in out_records], indent=2).encode("utf-8")
            return raw, stats
        finally:
            client.close()
            cache.close()

    # Cold pass
    cold_bytes, cold_live = _run_once(offline=False)
    assert sum(cold_live.values()) > 0
    cold_data = json.loads(cold_bytes.decode("utf-8"))
    # Control paper (#18 White 1980): 0 critiques, Verified / Low Risk
    assert cold_data[0]["critique_count"] == 0
    assert cold_data[0]["audit_status"] == "Verified / Low Risk"
    # Empirical paper (#442): CITES_RETRACTED_WORK + DOCUMENTED_DATA_CODING_ERROR + REVERSE_CAUSALITY_ENDOGENEITY
    codes_442 = set(cold_data[1]["flag_codes"])
    assert "CITES_RETRACTED_WORK" in codes_442
    assert "DOCUMENTED_DATA_CODING_ERROR" in codes_442
    assert "REVERSE_CAUSALITY_ENDOGENEITY" in codes_442
    assert cold_data[1]["audit_status"] == "Retracted / Major Data Error"

    # Strict offline replay -> 0 live requests and 100% bit-for-bit identical bytes!
    warm_bytes, warm_live = _run_once(offline=True)
    assert sum(warm_live.values()) == 0
    assert warm_bytes == cold_bytes

    # Guard: run_audit_pipeline validates exact 1,000-paper corpus requirement
    mini_corpus = tmp_path / "mini.json"
    mini_corpus.write_text(json.dumps([p.model_dump(mode="json") for p in subset]), encoding="utf-8")
    try:
        run_audit_pipeline(corpus_path=mini_corpus, rw_csv_path=rw_path, cache_path=cache_path)
    except ValueError as exc:
        assert "Expected exactly 1,000" in str(exc)
    else:
        raise AssertionError("Expected ValueError on non-1000 corpus")
