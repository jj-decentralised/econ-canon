"""Unit tests for Retraction Watch CSV lifecycle indexing, DOI validation, and SQLite WAL cache."""

from __future__ import annotations

import sqlite3
import threading
from datetime import date
from pathlib import Path

import httpx
import pytest
from pytest_httpx import HTTPXMock

from http_cache import (
    AuditCache,
    OfflineCacheMissError,
    PoliteHttpClient,
    TokenBucket,
    canonicalize_url,
)
from retraction_watch import (
    download_or_load_retraction_watch,
    is_malformed_reference_doi,
    normalize_doi,
    parse_retraction_watch_csv,
    parse_rw_date,
)

SAMPLE_RW_CSV = (
    "Record ID,Title,Subject,Institution,Journal,Publisher,Country,Author,URLS,ArticleType,"
    "RetractionDate,RetractionDOI,RetractionPubMedID,OriginalPaperDate,OriginalPaperDOI,"
    "OriginalPaperPubMedID,RetractionNature,Reason,Paywalled,Notes,\n"
    # 1. Active retraction with uppercase DOI + trailing empty column
    '1001,"Retracted Finance Study","(BLS) Business - Economics",Univ A,J Finance,Wiley,USA,'
    'Doe J,https://retractionwatch.com/1001,Research Article,3/15/2021 0:00,10.1111/ret.1001,0,'
    '1/10/2019 0:00,10.1111/FIN.2019.001,0,Retraction,Concerns/Issues about Data;Falsification,No,,\n'
    # 2. Percent-encoded SICI DOI (%3C / %3E) -> must unquote & match Crossref unencoded <>
    '1002,"SICI Retracted Paper","(SOC) Economics",Univ B,J Appl Econom,Wiley,UK,Smith A,,'
    'Research Article,6/1/2020 0:00,10.1002/ret.1002,0,1/1/2000 0:00,'
    '10.1002/1096-9098(200007)74:3%3C201::AID-JSO8%3E3.0.CO;2-5,0,Retraction,Plagiarism of Article,No,,\n'
    # 3. Retraction then later Reinstatement -> MUST be classified reinstated (excluded!)
    '1003,"Reinstated Paper","(BLS) Business - Finance",Univ C,Rev Econ,OUP,USA,Lee K,,'
    'Research Article,8/1/2020 0:00,10.1159/ret.1003,0,5/1/2018 0:00,10.1159/000443123,0,'
    'Retraction,Error in Analyses,No,,\n'
    '1004,"Reinstated Paper","(BLS) Business - Finance",Univ C,Rev Econ,OUP,USA,Lee K,,'
    'Research Article,9/1/2020 0:00,10.1159/reinst.1004,0,5/1/2018 0:00,10.1159/000443123,0,'
    'Reinstatement,Error by Journal/Publisher,No,,\n'
    # 4. Multi-stage EoC -> Retraction -> active_retraction using earliest Retraction date
    '1005,"Escalated Paper","(SOC) Economics",Univ D,Econ J,Wiley,USA,Ray M,,'
    'Research Article,2/1/2020 0:00,10.1111/eoc.1005,0,1/1/2017 0:00,10.1111/esc.2017,0,'
    'Expression of concern,Investigation by Journal/Publisher,No,,\n'
    '1006,"Escalated Paper","(SOC) Economics",Univ D,Econ J,Wiley,USA,Ray M,,'
    'Research Article,11/10/2021 0:00,10.1111/ret.1006,0,1/1/2017 0:00,10.1111/esc.2017,0,'
    'Retraction,Concerns/Issues about Results,No,,\n'
    # 5. Active EoC only
    '1007,"EoC Paper","(PHY) Physics",Univ E,Phys Rev,APS,USA,Chen X,,'
    'Research Article,4/12/2022 0:00,10.1103/eoc.1007,0,1/1/2020 0:00,10.1103/phys.2020,0,'
    'Expression of concern,Concerns/Issues about Image,No,,\n'
    # 6. Correction only (must NOT trigger CITES_RETRACTED_WORK)
    '1008,"Corrected Paper","(BLS) Economics",Univ F,AER,AEA,USA,Kim S,,'
    'Research Article,5/1/2022 0:00,10.1257/corr.1008,0,1/1/2021 0:00,10.1257/aer.2021.001,0,'
    'Correction,Error in Text,No,,\n'
    # 7. Umbrella conference supplement DOI with 2 Retraction rows -> deduplicated to 1 entry
    '1009,"Abstract 1","(MED) Medicine",Univ G,Conf Proc,T&F,USA,A B,,'
    'Conference Abstract,1/5/2023 0:00,10.1080/ret.1,0,1/1/2022 0:00,10.1080/umbrella.1,0,'
    'Retraction,Duplication of Text,No,,\n'
    '1010,"Abstract 2","(MED) Medicine",Univ G,Conf Proc,T&F,USA,C D,,'
    'Conference Abstract,2/8/2023 0:00,10.1080/ret.2,0,1/1/2022 0:00,10.1080/umbrella.1,0,'
    'Retraction,Paper Mill,No,,\n'
    # 8. Sentinel unavailable & empty DOI -> skipped safely
    '1011,"No DOI Paper","(SOC) Economics",Univ H,Local J,Pub,USA,Z Y,,'
    'Research Article,1/1/2020 0:00,,0,1/1/2018 0:00,unavailable,0,Retraction,Plagiarism,No,,\n'
    '1012,"Blank DOI Paper","(SOC) Economics",Univ H,Local J,Pub,USA,Z Y,,'
    'Research Article,1/1/2020 0:00,,0,1/1/2018 0:00,,0,Retraction,Plagiarism,No,,\n'
)


def test_normalize_and_validate_doi() -> None:
    assert normalize_doi("https://doi.org/10.1111/FIN.2019.001") == "10.1111/fin.2019.001"
    assert normalize_doi("doi: 10.1002/74:3%3C201%3E3.0.CO;2-5") == "10.1002/74:3<201>3.0.co;2-5"

    # Valid ISO 26324 / Crossref DOIs (including Wiley SICI <>, Elsevier (), Kluwer :, BioOne [])
    assert not is_malformed_reference_doi(
        "10.1002/(SICI)1099-1255(199803/04)13:2<163::AID-JAE460>3.0.CO;2-Y"
    )
    assert not is_malformed_reference_doi("10.1016/0304-405X(93)90023-5")
    assert not is_malformed_reference_doi("10.1023/A:1009876543210")
    assert not is_malformed_reference_doi("10.1641/0006-3568(2000)050[0053:EAECON]2.3.CO;2")

    # Genuinely malformed DOIs
    assert is_malformed_reference_doi("https://doi.org/10.1257/aer.100.2.573")
    assert is_malformed_reference_doi("doi:10.1257/aer.100.2.573")
    assert is_malformed_reference_doi("10.1257/aer 100")
    assert is_malformed_reference_doi("not-a-doi")
    assert is_malformed_reference_doi("10.1257/")


def test_parse_retraction_watch_lifecycle(tmp_path: Path) -> None:
    csv_file = tmp_path / "rw.csv"
    csv_file.write_text(SAMPLE_RW_CSV, encoding="utf-8")

    idx = parse_retraction_watch_csv(csv_file)
    assert idx.total_rows == 12
    assert idx.unique_original_dois == 7
    assert idx.econ_finance_rows == 9

    # Uppercase DOI matched cleanly
    assert "10.1111/fin.2019.001" in idx.active_retraction
    assert idx.active_retraction["10.1111/fin.2019.001"].retraction_date == date(2021, 3, 15)

    # Percent-encoded SICI DOI matched unencoded
    sici_doi = "10.1002/1096-9098(200007)74:3<201::aid-jso8>3.0.co;2-5"
    assert sici_doi in idx.active_retraction

    # Reinstated DOI strictly excluded from active_retraction and lookup_direct!
    assert "10.1159/000443123" in idx.reinstated
    assert "10.1159/000443123" not in idx.active_retraction
    assert idx.lookup_direct("10.1159/000443123") is None

    # Multi-stage EoC -> Retraction uses earliest Retraction date (2021-11-10)
    esc = idx.active_retraction["10.1111/esc.2017"]
    assert esc.retraction_date_iso == "2021-11-10"
    assert esc.row_count == 2

    # Active EoC and correction_only strictly disjoint from active_retraction
    assert "10.1103/phys.2020" in idx.active_eoc
    assert "10.1103/phys.2020" not in idx.active_retraction
    assert "10.1257/aer.2021.001" in idx.correction_only
    assert "10.1257/aer.2021.001" not in idx.active_retraction

    # Umbrella DOI deduplicated into 1 entry with combined reasons and earliest date
    umb = idx.active_retraction["10.1080/umbrella.1"]
    assert umb.row_count == 2
    assert umb.retraction_date_iso == "2023-01-05"
    assert "Duplication of Text" in umb.reason and "Paper Mill" in umb.reason


def test_parse_rw_date_formats() -> None:
    assert parse_rw_date("3/15/2021 0:00") == date(2021, 3, 15)
    assert parse_rw_date("2021-03-15") == date(2021, 3, 15)
    assert parse_rw_date("") is None


def test_canonicalize_url_preserves_percent_encoded_path() -> None:
    raw = (
        "HTTPS://API.CrossRef.org/works/"
        "10.1002%2F1099-1255%28200009%2F10%2915%3A5%3C447%3E3.0.co%3B2-1"
        "?rows=10&mailto=research@decentralised.co"
    )
    canon = canonicalize_url(raw)
    assert canon.startswith(
        "https://api.crossref.org/works/10.1002%2F1099-1255%28200009%2F10%2915%3A5%3C447%3E3.0.co%3B2-1?"
    )
    assert canon.endswith("mailto=research%40decentralised.co&rows=10")


def test_cache_wal_retry_and_offline_mode(tmp_path: Path, httpx_mock: HTTPXMock) -> None:
    db_path = tmp_path / "audit_cache.sqlite"
    cache = AuditCache(db_path)

    # Confirm WAL mode active
    conn = sqlite3.connect(str(db_path))
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"

    # Mock 429 retry honoring Retry-After then 200 OK
    url = "https://api.crossref.org/works/10.1257%2Ftest?mailto=research@decentralised.co"
    httpx_mock.add_response(url=url, status_code=429, headers={"Retry-After": "1"})
    httpx_mock.add_response(url=url, status_code=200, json={"message": {"DOI": "10.1257/test"}})

    sleeps: list[float] = []
    client = PoliteHttpClient(
        cache=cache,
        httpx_client=httpx.Client(),
        disable_rate_limit=True,
        sleep_fn=lambda s: sleeps.append(s),
    )
    resp1 = client.get(url, provider="crossref_work")
    assert resp1.status_code == 200
    assert not resp1.from_cache
    assert len(sleeps) == 1 and sleeps[0] >= 1.0

    # Second call hits cache with 0 additional HTTP requests
    resp2 = client.get(url, provider="crossref_work")
    assert resp2.from_cache
    assert resp2.json()["message"]["DOI"] == "10.1257/test"
    stats = client.get_provider_stats()["crossref_work"]
    assert stats.cache_hits == 1
    assert stats.http_429_retries == 1

    # 429 must NOT be cached in SQLite
    counts = cache.count_by_provider()
    assert counts["crossref_work"] == {200: 1}
    assert cache.get_latest_timestamp() is not None

    # Offline mode succeeds on cached URL and fails fast on uncached URL
    offline_client = PoliteHttpClient(cache=cache, offline=True)
    assert offline_client.get(url, provider="crossref_work").from_cache
    with pytest.raises(OfflineCacheMissError):
        offline_client.get("https://api.crossref.org/works/uncached", provider="crossref_work")

    client.close()
    offline_client.close()
    cache.close()


def test_download_or_load_retraction_watch_snapshot_replay(
    tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    rw_url = "https://example.org/retraction_watch.csv"
    httpx_mock.add_response(
        url=rw_url,
        status_code=200,
        content=SAMPLE_RW_CSV.encode("utf-8"),
        headers={"ETag": '"test-etag-123"'},
    )
    cache = AuditCache(tmp_path / "cache.sqlite")
    csv_path = tmp_path / "rw.csv"

    idx1, prov1 = download_or_load_retraction_watch(
        csv_path=csv_path,
        cache=cache,
        httpx_client=httpx.Client(),
        source_url=rw_url,
    )
    assert idx1.total_rows == 12
    assert prov1.size_bytes == len(SAMPLE_RW_CSV.encode("utf-8"))

    # Offline replay reuses exact disk snapshot and fetched_at timestamp
    idx2, prov2 = download_or_load_retraction_watch(
        csv_path=csv_path,
        cache=cache,
        offline=True,
        source_url=rw_url,
    )
    assert idx2.total_rows == 12
    assert prov2.sha256 == prov1.sha256
    assert prov2.fetched_at == prov1.fetched_at
    cache.close()


def test_post_reinstatement_correction_and_re_retraction_lifecycle(tmp_path: Path) -> None:
    """Retraction -> Reinstatement -> Correction MUST resolve to correction_only (NOT active_retraction)."""
    header = (
        "Record ID,Title,Subject,Institution,Journal,Publisher,Country,Author,URLS,ArticleType,"
        "RetractionDate,RetractionDOI,RetractionPubMedID,OriginalPaperDate,OriginalPaperDOI,"
        "OriginalPaperPubMedID,RetractionNature,Reason,Paywalled,Notes,\n"
    )
    rows = (
        # Case A: Retraction -> Reinstatement -> Correction => correction_only
        '2001,"Paper A","(SOC) Economics",U,J,P,US,A,,Research Article,1/1/2018 0:00,10.1000/ret.a,0,'
        '1/1/2016 0:00,10.1000/paper.a,0,Retraction,Falsification,No,,\n'
        '2002,"Paper A","(SOC) Economics",U,J,P,US,A,,Research Article,6/1/2018 0:00,10.1000/reinst.a,0,'
        '1/1/2016 0:00,10.1000/paper.a,0,Reinstatement,Error by Journal/Publisher,No,,\n'
        '2003,"Paper A","(SOC) Economics",U,J,P,US,A,,Research Article,1/1/2019 0:00,10.1000/corr.a,0,'
        '1/1/2016 0:00,10.1000/paper.a,0,Correction,Error in Text,No,,\n'
        # Case B: Retraction -> Reinstatement -> Retraction => active_retraction with post-reinstatement date
        '2004,"Paper B","(SOC) Economics",U,J,P,US,B,,Research Article,1/1/2017 0:00,10.1000/ret.b1,0,'
        '1/1/2015 0:00,10.1000/paper.b,0,Retraction,Error in Data,No,,\n'
        '2005,"Paper B","(SOC) Economics",U,J,P,US,B,,Research Article,2/1/2018 0:00,10.1000/reinst.b,0,'
        '1/1/2015 0:00,10.1000/paper.b,0,Reinstatement,Error by Journal/Publisher,No,,\n'
        '2006,"Paper B","(SOC) Economics",U,J,P,US,B,,Research Article,9/15/2020 0:00,10.1000/ret.b2,0,'
        '1/1/2015 0:00,10.1000/paper.b,0,Retraction,Plagiarism of Article,No,,\n'
    )
    csv_file = tmp_path / "rw_reinst.csv"
    csv_file.write_text(header + rows, encoding="utf-8")

    idx = parse_retraction_watch_csv(csv_file)
    assert "10.1000/paper.a" in idx.correction_only
    assert "10.1000/paper.a" not in idx.active_retraction
    assert "Falsification" not in idx.correction_only["10.1000/paper.a"].reason
    assert idx.correction_only["10.1000/paper.a"].retraction_date == date(2019, 1, 1)

    assert "10.1000/paper.b" in idx.active_retraction
    assert idx.active_retraction["10.1000/paper.b"].retraction_date == date(2020, 9, 15)
    assert "Plagiarism of Article" in idx.active_retraction["10.1000/paper.b"].reason


def test_token_bucket_cooldown_and_thread_safety() -> None:
    clock = [100.0]
    sleeps: list[float] = []
    lock = threading.Lock()

    def _time() -> float:
        with lock:
            return clock[0]

    def _sleep(s: float) -> None:
        with lock:
            sleeps.append(s)
            clock[0] += s

    bucket = TokenBucket(rate_per_sec=10.0, sleep_fn=_sleep, time_fn=_time)
    bucket.acquire()  # immediate at t=100.0, next_allowed=100.1
    bucket.acquire()  # sleeps 0.1s -> t=100.1, next_allowed=100.2
    assert len(sleeps) == 1 and abs(sleeps[0] - 0.1) < 1e-6

    # Trigger half-rate cooldown (5.0 req/s -> 0.2s interval)
    bucket.notify_rate_limited(cooldown_seconds=5.0)
    bucket.acquire()  # sleeps 0.1s to reach 100.2, sets next_allowed = 100.2 + 0.2 = 100.4
    bucket.acquire()  # sleeps 0.2s!
    assert abs(sleeps[-1] - 0.2) < 1e-6

    # Concurrent threads acquire cleanly without deadlock or error
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            for _ in range(5):
                bucket.acquire()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []

