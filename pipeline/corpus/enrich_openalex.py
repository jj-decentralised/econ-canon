"""OpenAlex Stage A4 enrichment (Mode A: 0-credit single-entity lookups; optional Mode B keyed)."""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote, urlencode

from config import MAILTO, OPENALEX_BASE_URL, OPENALEX_CONCURRENCY
from http_cache import PoliteHttpClient
from models import AuthorInfo, CandidatePaper, OpenAccessInfo
from normalize import (
    clean_title,
    extract_nber_wp_id,
    extract_pull_notice_works,
    extract_referenced_works,
    extract_repec_handle,
    normalize_author_name,
    normalize_counts_by_year,
    normalize_doi,
    normalize_issn,
    normalize_orcid,
    reconstruct_abstract_from_aii,
    strip_oa_id,
)

logger = logging.getLogger(__name__)


_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def _has_latin_letter(text: str) -> bool:
    return bool(_LATIN_LETTER_RE.search(text))


def _has_non_latin_letter(text: str) -> bool:
    return any(
        ord(ch) > 127
        and unicodedata.category(ch).startswith("L")
        and "LATIN" not in unicodedata.name(ch, "")
        for ch in text
    )


def _parse_oa_authors(raw_authorships: Any) -> list[AuthorInfo]:
    if not isinstance(raw_authorships, list):
        return []
    out: list[AuthorInfo] = []
    for entry in raw_authorships[:25]:
        if not isinstance(entry, dict):
            continue
        author_obj = entry.get("author") or {}
        if not isinstance(author_obj, dict):
            continue
        display_name = str(author_obj.get("display_name") or "").strip()
        raw_author_name = str(entry.get("raw_author_name") or "").strip()
        if (
            display_name
            and (not _has_latin_letter(display_name) or _has_non_latin_letter(display_name))
            and _has_latin_letter(raw_author_name)
            and not _has_non_latin_letter(raw_author_name)
        ):
            raw_name = raw_author_name
        else:
            raw_name = display_name or raw_author_name
        name = normalize_author_name(raw_name)
        if not name:
            continue
        orcid = normalize_orcid(author_obj.get("orcid"))
        inst_name: str | None = None
        institutions = entry.get("institutions") or []
        if isinstance(institutions, list):
            for inst in institutions:
                if isinstance(inst, dict) and inst.get("display_name"):
                    inst_name = str(inst["display_name"]).strip()
                    if inst_name:
                        break
        out.append(AuthorInfo(name=name, orcid=orcid, institution=inst_name))
    return out


def _parse_oa_open_access(oa: dict[str, Any]) -> OpenAccessInfo:
    oa_block = oa.get("open_access") or {}
    if not isinstance(oa_block, dict):
        oa_block = {}
    is_oa = bool(oa_block.get("is_oa", False))
    status = str(oa_block.get("oa_status") or ("green" if is_oa else "closed")).strip().lower()
    url = oa_block.get("oa_url")
    if not url:
        best_loc = oa.get("best_oa_location") or {}
        if isinstance(best_loc, dict):
            url = best_loc.get("pdf_url") or best_loc.get("landing_page_url")
    url_str = str(url).strip() if isinstance(url, str) and url.strip() else None
    return OpenAccessInfo(is_oa=is_oa, status=status or "closed", url=url_str)


def apply_openalex_work(candidate: CandidatePaper, oa: dict[str, Any]) -> CandidatePaper:
    """Enrich CandidatePaper with OpenAlex single-work JSON without overwriting canonical DOI."""
    wid = strip_oa_id(oa.get("id"))
    oa_primary_doi = normalize_doi(oa.get("doi"))

    # Collect alternate DOIs, URLs, and structured location IDs (RePEc / NBER)
    loc_dois: list[str] = []
    loc_urls: list[str] = []
    loc_ids: list[str] = []

    if oa_primary_doi:
        loc_dois.append(oa_primary_doi)

    oa_block = oa.get("open_access") or {}
    if isinstance(oa_block, dict) and isinstance(oa_block.get("oa_url"), str):
        loc_urls.append(oa_block["oa_url"])

    locations = oa.get("locations") or []
    if isinstance(locations, list):
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            lid = loc.get("id")
            if isinstance(lid, str) and lid:
                loc_ids.append(lid)
                if lid.lower().startswith("doi:"):
                    nd = normalize_doi(lid[4:])
                    if nd:
                        loc_dois.append(nd)
            ldoi = normalize_doi(loc.get("doi"))
            if ldoi:
                loc_dois.append(ldoi)
            lp = loc.get("landing_page_url")
            if isinstance(lp, str) and lp:
                loc_urls.append(lp)
                if "doi.org/" in lp.lower():
                    nd = normalize_doi(lp)
                    if nd:
                        loc_dois.append(nd)
            pdf = loc.get("pdf_url")
            if isinstance(pdf, str) and pdf:
                loc_urls.append(pdf)

    alt_dois = list(
        dict.fromkeys(
            d
            for d in (*candidate.alt_dois, *loc_dois)
            if d and d != candidate.doi.lower()
        )
    )

    nber_wp_id = extract_nber_wp_id(
        dois=[candidate.doi, *alt_dois],
        urls=loc_urls,
        location_ids=loc_ids,
        existing=candidate.nber_wp_id,
    )
    repec_handle = extract_repec_handle(
        existing_handle=candidate.repec_handle,
        location_ids=loc_ids,
    )

    # Extract primary_location source info
    prim_loc = oa.get("primary_location") or {}
    prim_src = prim_loc.get("source") if isinstance(prim_loc, dict) else None
    journal_oa: str | None = None
    journal_oa_type: str | None = None
    issn_l_oa: str | None = None
    issns_oa: list[str] = list(candidate.issns_openalex)
    if isinstance(prim_src, dict):
        if prim_src.get("display_name"):
            journal_oa = str(prim_src["display_name"]).strip()
        if prim_src.get("type"):
            journal_oa_type = str(prim_src["type"]).strip().lower()
        issn_l_oa = normalize_issn(prim_src.get("issn_l"))
        raw_issns = prim_src.get("issn") or []
        if isinstance(raw_issns, list):
            for raw_i in raw_issns:
                ni = normalize_issn(str(raw_i))
                if ni and ni not in issns_oa:
                    issns_oa.append(ni)

    # Topics & field
    prim_topic_obj = oa.get("primary_topic") or {}
    oa_primary_topic: str | None = None
    oa_primary_field_id: str | None = None
    oa_primary_subfield: str | None = None
    if isinstance(prim_topic_obj, dict):
        if prim_topic_obj.get("display_name"):
            oa_primary_topic = str(prim_topic_obj["display_name"]).strip()
        field_obj = prim_topic_obj.get("field") or {}
        if isinstance(field_obj, dict) and field_obj.get("id"):
            oa_primary_field_id = str(field_obj["id"]).strip()
        subfield_obj = prim_topic_obj.get("subfield") or {}
        if isinstance(subfield_obj, dict) and subfield_obj.get("display_name"):
            oa_primary_subfield = str(subfield_obj["display_name"]).strip()

    oa_all_topics: list[str] = []
    raw_topics = oa.get("topics") or []
    if isinstance(raw_topics, list):
        for t in raw_topics:
            if isinstance(t, dict) and t.get("display_name"):
                tname = str(t["display_name"]).strip()
                if tname and tname not in oa_all_topics:
                    oa_all_topics.append(tname)

    # Citations, FWCI, percentile, counts_by_year
    cited_by = oa.get("cited_by_count")
    cites_oa = (
        int(cited_by)
        if isinstance(cited_by, int) and not isinstance(cited_by, bool) and cited_by >= 0
        else candidate.citations_openalex
    )

    fwci_raw = oa.get("fwci")
    fwci = (
        float(fwci_raw)
        if isinstance(fwci_raw, (int, float)) and not isinstance(fwci_raw, bool) and fwci_raw >= 0
        else candidate.fwci
    )

    cnp = oa.get("citation_normalized_percentile")
    percentile = candidate.percentile
    if (
        isinstance(cnp, dict)
        and isinstance(cnp.get("value"), (int, float))
        and not isinstance(cnp.get("value"), bool)
    ):
        val = float(cnp["value"])
        if 0.0 <= val <= 1.0:
            percentile = val

    counts_by_year = normalize_counts_by_year(oa.get("counts_by_year")) or candidate.counts_by_year

    # Authors, title, year, abstract, OA, references, retraction signals
    oa_authors = _parse_oa_authors(oa.get("authorships"))
    oa_title_raw = oa.get("title") or oa.get("display_name")
    oa_title_clean = clean_title(str(oa_title_raw)) if oa_title_raw else None

    pub_year_raw = oa.get("publication_year")
    year_oa = (
        int(pub_year_raw)
        if isinstance(pub_year_raw, int)
        and not isinstance(pub_year_raw, bool)
        and 1850 <= pub_year_raw <= 2027
        else candidate.year_openalex
    )

    abstract_oa = reconstruct_abstract_from_aii(oa.get("abstract_inverted_index")) or candidate.abstract_oa
    open_access = _parse_oa_open_access(oa)
    ref_works = extract_referenced_works(oa.get("referenced_works"))
    ref_count_raw = oa.get("referenced_works_count")
    ref_count = (
        int(ref_count_raw)
        if isinstance(ref_count_raw, int)
        and not isinstance(ref_count_raw, bool)
        and ref_count_raw >= 0
        else len(ref_works)
    )
    ref_count = max(ref_count, len(ref_works))

    pull_notices = extract_pull_notice_works(oa.get("pull_notice_works"))
    is_retracted = bool(oa.get("is_retracted", False))
    is_pulled = bool(oa.get("is_pulled", False))

    sources = set(candidate.sources_matched)
    sources.add("openalex")
    if nber_wp_id and any(d.startswith("10.3386/") for d in (candidate.doi, *alt_dois)):
        sources.add("nber")

    return candidate.model_copy(
        update={
            "alt_dois": alt_dois,
            "openalex_id": wid or candidate.openalex_id,
            "oa_primary_doi": oa_primary_doi or candidate.oa_primary_doi,
            "title": candidate.title or (oa_title_clean or ""),
            "openalex_title": oa_title_clean or candidate.openalex_title,
            "authors": oa_authors or candidate.authors,
            "openalex_authors": oa_authors or candidate.openalex_authors,
            "year_openalex": year_oa,
            "journal_openalex": journal_oa or candidate.journal_openalex,
            "journal_openalex_type": journal_oa_type or candidate.journal_openalex_type,
            "issns_openalex": issns_oa,
            "issn_l_openalex": issn_l_oa or candidate.issn_l_openalex,
            "oa_type": str(oa.get("type") or "").lower() or candidate.oa_type,
            "is_paratext_oa": bool(oa.get("is_paratext", False)),
            "nber_wp_id": nber_wp_id,
            "repec_handle": repec_handle,
            "citations_openalex": cites_oa,
            "fwci": fwci,
            "percentile": percentile,
            "counts_by_year": counts_by_year,
            "abstract_oa": abstract_oa,
            "open_access": open_access,
            "referenced_works_count_oa": ref_count,
            "referenced_works_oa": ref_works,
            "is_retracted_oa": is_retracted,
            "is_pulled_oa": is_pulled,
            "pull_notice_works_oa": pull_notices,
            "oa_primary_field_id": oa_primary_field_id or candidate.oa_primary_field_id,
            "oa_primary_subfield": oa_primary_subfield or candidate.oa_primary_subfield,
            "oa_primary_topic": oa_primary_topic or candidate.oa_primary_topic,
            "oa_all_topics": oa_all_topics or candidate.oa_all_topics,
            "sources_matched": sorted(sources),
        }
    )


def fetch_openalex_work_by_doi(
    client: PoliteHttpClient,
    doi: str,
    *,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    """0-credit OpenAlex single-entity lookup by DOI (URL-quoting path segment safe='/')."""
    norm = normalize_doi(doi)
    if not norm:
        return None
    encoded_doi = quote(norm, safe="/")
    params: dict[str, str] = {"mailto": MAILTO}
    if api_key:
        params["api_key"] = api_key
    url = f"{OPENALEX_BASE_URL}/works/https://doi.org/{encoded_doi}?{urlencode(params)}"
    resp = client.get(url, source_tag="openalex_work")
    if resp.status_code != 200:
        return None
    data = resp.json()
    return data if isinstance(data, dict) else None


def fetch_openalex_work_by_wid(
    client: PoliteHttpClient,
    wid: str,
    *,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    """0-credit OpenAlex single-entity lookup by W... ID."""
    clean_wid = strip_oa_id(wid)
    if not clean_wid:
        return None
    params: dict[str, str] = {"mailto": MAILTO}
    if api_key:
        params["api_key"] = api_key
    url = f"{OPENALEX_BASE_URL}/works/{clean_wid}?{urlencode(params)}"
    resp = client.get(url, source_tag="openalex_work")
    if resp.status_code != 200:
        return None
    data = resp.json()
    return data if isinstance(data, dict) else None


def enrich_candidates_openalex(
    client: PoliteHttpClient,
    candidates: list[CandidatePaper],
    *,
    max_workers: int = OPENALEX_CONCURRENCY,
    progress_callback: Callable[[int, int], None] | None = None,
    progress_every: int = 250,
    enable_mode_b: bool = False,
) -> list[CandidatePaper]:
    """Enrich candidate list concurrently via 0-credit OpenAlex single-entity lookups."""
    api_key = os.environ.get("OPENALEX_API_KEY") if enable_mode_b else None
    total = len(candidates)
    enriched: list[CandidatePaper | None] = [None] * total

    def _enrich_one(idx: int, cand: CandidatePaper) -> tuple[int, CandidatePaper]:
        oa = fetch_openalex_work_by_doi(client, cand.doi, api_key=api_key)
        if oa is None and cand.openalex_id:
            oa = fetch_openalex_work_by_wid(client, cand.openalex_id, api_key=api_key)
        if oa is None:
            return idx, cand
        return idx, apply_openalex_work(cand, oa)

    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_enrich_one, idx, cand) for idx, cand in enumerate(candidates)]
        for fut in as_completed(futures):
            idx, updated = fut.result()
            enriched[idx] = updated
            completed += 1
            if progress_callback and (completed % progress_every == 0 or completed == total):
                progress_callback(completed, total)

    return [c for c in enriched if c is not None]
