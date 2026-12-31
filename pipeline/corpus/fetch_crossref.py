"""Crossref Stage A1 (44 ISSNs), Stage A2 (NBER 10.3386), single-DOI lookup & Stage A3b bib resolver."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote, urlencode

from anchor_papers import match_flagship_anchors
from config import (
    CROSSREF_BASE_URL,
    CROSSREF_BIB_CONCURRENCY,
    CROSSREF_JOURNAL_CONCURRENCY,
    CROSSREF_SELECT_FIELDS,
    MAILTO,
    REPRINT_SERIES,
    TOP_44_ISSNS,
    TOP_44_ISSNS_ORDERED,
)
from dedup import NOISE_TITLE_RE, ROMAN_PAGINATION_RE, comment_marker_kinds
from http_cache import PoliteHttpClient
from models import AuthorInfo, CandidatePaper
from normalize import (
    canonicalize_issn,
    clean_crossref_abstract,
    clean_title,
    extract_ascii_surname,
    extract_nber_wp_id,
    fold_ascii,
    normalize_author_name,
    normalize_doi,
    normalize_issn,
    normalize_orcid,
)

logger = logging.getLogger(__name__)

_BIB_REJECT_PREFIXES = (
    "reprint of:",
    "erratum",
    "corrigendum",
    "comment on",
    "reply to",
)

_ALLOWED_BIB_TYPES = frozenset({"journal-article", "report", "posted-content"})
_DISALLOWED_PRE_OA_TYPES = frozenset(
    {
        "book",
        "book-chapter",
        "monograph",
        "edited-book",
        "reference-book",
        "editorial",
        "erratum",
        "paratext",
        "reference-entry",
        "component",
        "dataset",
        "peer-review",
        "journal-issue",
        "journal-volume",
        "other",
    }
)


def extract_date_parts_year(item: dict[str, Any], key: str) -> int | None:
    """Extract integer publication year from Crossref date-parts object."""
    block = item.get(key)
    if not isinstance(block, dict):
        return None
    parts = block.get("date-parts")
    if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
        first = parts[0][0]
        if isinstance(first, int) and not isinstance(first, bool) and 1850 <= first <= 2027:
            return first
    return None


def _clean_affiliation(raw_aff: Any) -> str | None:
    if not isinstance(raw_aff, list):
        return None
    for entry in raw_aff:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not isinstance(name, str):
            continue
        cleaned = re.sub(r"\(\s*e-?mail\s*:[^)]*\)", "", name, flags=re.IGNORECASE)
        cleaned = re.sub(r"\(\s*\)", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;")
        if len(cleaned) >= 2:
            return cleaned
    return None


def parse_crossref_authors(raw_authors: Any) -> list[AuthorInfo]:
    """Parse Crossref author[] array into normalized AuthorInfo list."""
    if not isinstance(raw_authors, list):
        return []
    out: list[AuthorInfo] = []
    for entry in raw_authors:
        if not isinstance(entry, dict):
            continue
        given = str(entry.get("given") or "").strip()
        family = str(entry.get("family") or "").strip()
        org_name = str(entry.get("name") or "").strip()
        if given and family:
            full = f"{given} {family}"
        elif family:
            full = family
        elif given:
            full = given
        elif org_name:
            full = org_name
        else:
            continue
        name = normalize_author_name(full)
        if not name:
            continue
        orcid = normalize_orcid(entry.get("ORCID"))
        institution = _clean_affiliation(entry.get("affiliation"))
        out.append(AuthorInfo(name=name, orcid=orcid, institution=institution))
    return out


def _extract_raw_crossref_title(item: dict[str, Any]) -> str:
    titles = item.get("title")
    base = str(titles[0]).strip() if isinstance(titles, list) and titles else ""
    subtitles = item.get("subtitle")
    sub = str(subtitles[0]).strip() if isinstance(subtitles, list) and subtitles else ""
    if base and sub and sub.lower() not in base.lower():
        if base.endswith((":", "?", "!")):
            return f"{base} {sub}"
        return f"{base}: {sub}"
    return base


def is_pre_oa_crossref_noise(item: dict[str, Any], *, is_nber: bool = False) -> bool:
    """Light pre-OpenAlex Crossref noise filter (never drops missing authors or flagship anchors)."""
    doi = normalize_doi(item.get("DOI"))
    if not doi:
        return True
    if match_flagship_anchors(doi=doi):
        return False

    cr_type = str(item.get("type") or "").lower()
    if cr_type in _DISALLOWED_PRE_OA_TYPES:
        return True
    if cr_type == "report" and not (is_nber or doi.startswith("10.3386/")):
        return True
    if cr_type not in {"journal-article", "report", "posted-content", "proceedings-article"}:
        return True

    raw_title = _extract_raw_crossref_title(item)
    cleaned = clean_title(raw_title)
    if len(cleaned) < 3 or NOISE_TITLE_RE.match(cleaned):
        return True

    page = item.get("page")
    if isinstance(page, str) and ROMAN_PAGINATION_RE.fullmatch(page.strip()):
        return True

    # JSTOR single-page book review filter
    if (
        doi.startswith("10.2307/")
        and raw_title.strip().endswith(".")
        and isinstance(page, str)
        and re.fullmatch(r"\d+", page.strip())
        and len(re.findall(r"[a-z0-9]+", cleaned.lower())) <= 6
    ):
        return True

    return False


def crossref_item_to_candidate(
    item: dict[str, Any],
    *,
    source_labels: list[str] | None = None,
    bypass_noise_filter: bool = False,
) -> CandidatePaper | None:
    """Convert raw Crossref work JSON into CandidatePaper."""
    doi = normalize_doi(item.get("DOI"))
    if not doi:
        return None
    is_nber = doi.startswith("10.3386/")
    if not bypass_noise_filter and is_pre_oa_crossref_noise(item, is_nber=is_nber):
        return None

    raw_title = _extract_raw_crossref_title(item)
    cleaned_title = clean_title(raw_title)

    containers = item.get("container-title")
    journal_cr = str(containers[0]).strip() if isinstance(containers, list) and containers else None

    raw_issns = item.get("ISSN")
    issns_cr: list[str] = []
    if isinstance(raw_issns, list):
        for raw_issn in raw_issns:
            norm = normalize_issn(str(raw_issn))
            if norm and norm not in issns_cr:
                issns_cr.append(norm)

    authors = parse_crossref_authors(item.get("author"))
    cites_raw = item.get("is-referenced-by-count")
    cites_cr = (
        int(cites_raw)
        if isinstance(cites_raw, int) and not isinstance(cites_raw, bool) and cites_raw >= 0
        else None
    )

    page = item.get("page")
    page_str = str(page).strip() if isinstance(page, str) and page.strip() else None
    abstract_cr = clean_crossref_abstract(item.get("abstract"))
    nber_wp_id = extract_nber_wp_id(dois=[doi])

    sources = set(source_labels or ["crossref"])
    if is_nber:
        sources.add("nber")

    return CandidatePaper(
        doi=doi,
        title=cleaned_title,
        raw_title=raw_title,
        crossref_title=cleaned_title or None,
        authors=authors,
        crossref_authors=authors,
        year_published_print=extract_date_parts_year(item, "published-print"),
        year_issued=extract_date_parts_year(item, "issued"),
        year_published_online=extract_date_parts_year(item, "published-online"),
        journal_crossref=journal_cr,
        issns_crossref=issns_cr,
        page_crossref=page_str,
        crossref_type=str(item.get("type") or "").lower() or None,
        nber_wp_id=nber_wp_id,
        citations_crossref=cites_cr,
        abstract_cr=abstract_cr,
        sources_matched=sorted(sources),
    )


def fetch_top_journals(
    client: PoliteHttpClient,
    issns: tuple[str, ...] = TOP_44_ISSNS_ORDERED,
    rows: int = 100,
    max_workers: int = CROSSREF_JOURNAL_CONCURRENCY,
) -> tuple[dict[str, list[CandidatePaper]], int]:
    """Stage A1: Fetch top-cited Crossref articles for all 44 verified Print ISSNs."""
    results_by_issn: dict[str, list[CandidatePaper]] = {issn: [] for issn in issns}
    raw_total = 0

    def _fetch_one(issn: str) -> tuple[str, list[CandidatePaper], int]:
        params = urlencode(
            {
                "sort": "is-referenced-by-count",
                "order": "desc",
                "rows": str(rows),
                "select": CROSSREF_SELECT_FIELDS,
                "mailto": MAILTO,
            }
        )
        url = f"{CROSSREF_BASE_URL}/journals/{issn}/works?{params}"
        resp = client.get(url, source_tag="crossref_journal")
        if resp.status_code != 200:
            logger.warning("Crossref journal %s returned HTTP %d", issn, resp.status_code)
            return issn, [], 0
        payload = resp.json()
        items = payload.get("message", {}).get("items", []) if isinstance(payload, dict) else []
        cands: list[CandidatePaper] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            cand = crossref_item_to_candidate(item, source_labels=["crossref"])
            if cand is not None:
                cands.append(cand)
        return issn, cands, len(items)

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_fetch_one, issn) for issn in issns]
        for fut in as_completed(futures):
            issn, cands, raw_cnt = fut.result()
            results_by_issn[issn] = cands
            raw_total += raw_cnt

    return results_by_issn, raw_total


def fetch_nber_working_papers(
    client: PoliteHttpClient,
    pages: int = 3,
    rows: int = 200,
) -> tuple[list[CandidatePaper], int]:
    """Stage A2: Cursor-paginate top-cited NBER working papers (prefix 10.3386)."""
    candidates: list[CandidatePaper] = []
    raw_total = 0
    cursor = "*"

    for page_idx in range(pages):
        encoded_cursor = quote(cursor, safe="")
        params = urlencode(
            {
                "sort": "is-referenced-by-count",
                "order": "desc",
                "rows": str(rows),
                "select": CROSSREF_SELECT_FIELDS,
                "mailto": MAILTO,
            }
        )
        url = f"{CROSSREF_BASE_URL}/prefixes/10.3386/works?{params}&cursor={encoded_cursor}"
        resp = client.get(url, source_tag="crossref_nber")
        if resp.status_code != 200:
            logger.warning("Crossref NBER page %d returned HTTP %d", page_idx + 1, resp.status_code)
            break
        payload = resp.json()
        msg = payload.get("message", {}) if isinstance(payload, dict) else {}
        items = msg.get("items", [])
        if not items:
            break
        raw_total += len(items)
        for item in items:
            if not isinstance(item, dict):
                continue
            cand = crossref_item_to_candidate(item, source_labels=["crossref", "nber"])
            if cand is not None:
                candidates.append(cand)
        next_cursor = msg.get("next-cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = str(next_cursor)

    return candidates, raw_total


def fetch_crossref_work(
    client: PoliteHttpClient,
    doi: str,
    *,
    source_labels: list[str] | None = None,
    bypass_noise_filter: bool = False,
) -> CandidatePaper | None:
    """Fetch full single-DOI Crossref metadata for anchors, classics, or backfill DOIs."""
    norm = normalize_doi(doi)
    if not norm:
        return None
    encoded = quote(norm, safe="/")
    url = f"{CROSSREF_BASE_URL}/works/{encoded}?mailto={quote(MAILTO, safe='@.')}"
    resp = client.get(url, source_tag="crossref_work")
    if resp.status_code != 200:
        return None
    payload = resp.json()
    msg = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(msg, dict):
        return None
    return crossref_item_to_candidate(
        msg,
        source_labels=source_labels or ["crossref"],
        bypass_noise_filter=bypass_noise_filter,
    )


def _bib_tokens(text: str) -> set[str]:
    folded = fold_ascii(clean_title(text)).lower().replace("'", "")
    return set(re.findall(r"[a-z0-9]+", folded))


def _first_author_surname_for_query(authors_raw: str) -> str:
    """Extract ASCII first-author surname from RePEc author string."""
    s = (authors_raw or "").strip()
    if not s:
        return ""
    first_seg = re.split(r"\s*&\s*|\s+and\s+|;\s*", s, maxsplit=1)[0].strip()
    if "," in first_seg:
        # Either "Last, First" or "First Last, First2 Last2"
        left, right = [p.strip() for p in first_seg.split(",", 1)]
        if " " not in left and left:
            return re.sub(r"[^a-z0-9]", "", fold_ascii(left).lower())
        first_seg = left
    return re.sub(r"[^a-z0-9]", "", extract_ascii_surname(first_seg))


def resolve_repec_item_doi(
    client: PoliteHttpClient,
    *,
    title: str,
    authors_raw: str,
    series_name: str,
    series_key: str,
    prefix: str,
    year: int | None,
    repec_handle: str,
    repec_citations: int,
    nber_wp_id: str | None = None,
) -> CandidatePaper | None:
    """Stage A3b: Zero-false-positive Crossref bibliographic DOI resolver (Explorer 2 §5.3)."""
    cleaned_q_title = clean_title(title)
    q_tokens = _bib_tokens(cleaned_q_title)
    if len(q_tokens) < 2:
        return None

    first_surname = _first_author_surname_for_query(authors_raw)
    if not first_surname:
        return None

    include_series = bool(series_name) and series_key.lower() not in REPRINT_SERIES and prefix == "a"
    q_bib = f"{cleaned_q_title} {first_surname}" + (f" {series_name}" if include_series else "")

    params = urlencode(
        {
            "query.bibliographic": q_bib,
            "query.author": first_surname,
            "rows": "5",
            "select": CROSSREF_SELECT_FIELDS,
            "mailto": MAILTO,
        }
    )
    url = f"{CROSSREF_BASE_URL}/works?{params}"
    resp = client.get(url, source_tag="crossref_bib")
    if resp.status_code != 200:
        return None

    payload = resp.json()
    items = payload.get("message", {}).get("items", []) if isinstance(payload, dict) else []
    q_title_low = cleaned_q_title.lower()
    q_markers = comment_marker_kinds(cleaned_q_title)

    passing: list[tuple[tuple[int, int, float, int, int], dict[str, Any]]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cr_type = str(item.get("type") or "").lower()
        if cr_type not in _ALLOWED_BIB_TYPES:
            continue

        cand_doi = normalize_doi(item.get("DOI"))
        if not cand_doi:
            continue

        cand_title_clean = clean_title(_extract_raw_crossref_title(item))
        cand_title_low = cand_title_clean.lower()
        if not cand_title_clean:
            continue

        # Reject reprints/errata/comments/replies unless query carries identical marker kinds
        if comment_marker_kinds(cand_title_clean) != q_markers:
            continue

        rejected_prefix = False
        for pref in _BIB_REJECT_PREFIXES:
            if cand_title_low.startswith(pref) and not q_title_low.startswith(pref):
                rejected_prefix = True
                break
        if rejected_prefix:
            continue

        c_tokens = _bib_tokens(cand_title_clean)
        if not c_tokens:
            continue
        inter = len(q_tokens & c_tokens)
        union = len(q_tokens | c_tokens)
        jacc = inter / union
        min_len = min(len(q_tokens), len(c_tokens))
        cont = inter / min_len

        if jacc < 0.80:
            if not (0.70 <= jacc < 0.80 and cont >= 0.90 and min_len >= 5):
                continue

        # Verify first-author surname against candidate authors (with 10.3982/ecta empty-author guard)
        raw_authors = item.get("author") or []
        author_ok = False
        if isinstance(raw_authors, list) and raw_authors:
            for auth in raw_authors:
                if not isinstance(auth, dict):
                    continue
                fam = str(auth.get("family") or auth.get("name") or "")
                fam_norm = re.sub(r"[^a-z0-9]", "", fold_ascii(fam).lower())
                if fam_norm and (
                    fam_norm == first_surname
                    or (
                        min(len(fam_norm), len(first_surname)) >= 4
                        and (first_surname in fam_norm or fam_norm in first_surname)
                    )
                ):
                    author_ok = True
                    break
        elif cand_doi.startswith("10.3982/ecta") and jacc >= 0.92:
            author_ok = True

        if not author_ok:
            continue

        cand_year = (
            extract_date_parts_year(item, "published-print")
            or extract_date_parts_year(item, "issued")
            or extract_date_parts_year(item, "published-online")
        )
        if (
            prefix == "a"
            and year is not None
            and series_key.lower() not in REPRINT_SERIES
            and cand_year is not None
            and abs(cand_year - year) > 5
        ):
            continue

        issns = item.get("ISSN") or []
        in_top44 = any(
            canonicalize_issn(str(i)) in TOP_44_ISSNS
            for i in issns
            if isinstance(i, str)
        )
        cites = int(item.get("is-referenced-by-count") or 0)
        score = (
            1 if cr_type == "journal-article" else 0,
            1 if in_top44 else 0,
            round(jacc, 2),
            cites,
            -(cand_year or 9999),
        )
        passing.append((score, item))

    if not passing:
        return None

    passing.sort(key=lambda pair: pair[0], reverse=True)
    best_item = passing[0][1]
    cand = crossref_item_to_candidate(best_item, source_labels=["crossref", "repec"])
    if cand is None:
        return None

    return cand.model_copy(
        update={
            "repec_handle": repec_handle,
            "repec_series": series_key.lower(),
            "repec_prefix": prefix,
            "repec_title": cleaned_q_title,
            "repec_authors_raw": authors_raw,
            "journal_repec": series_name or None,
            "year_repec": year,
            "citations_repec": repec_citations,
            "nber_wp_id": cand.nber_wp_id or nber_wp_id,
            "sources_matched": sorted({*cand.sources_matched, "repec"}),
        }
    )


def resolve_repec_batch(
    client: PoliteHttpClient,
    repec_items: list[dict[str, Any]],
    *,
    max_calls: int = 600,
    max_workers: int = CROSSREF_BIB_CONCURRENCY,
    progress_callback: Callable[[int, int], None] | None = None,
    progress_every: int = 100,
) -> list[CandidatePaper]:
    """Resolve a batch of unmatched IDEAS/RePEc items to Crossref DOIs concurrently."""
    targets = repec_items[:max_calls]
    total = len(targets)
    resolved: list[CandidatePaper] = []

    def _work(entry: dict[str, Any]) -> CandidatePaper | None:
        return resolve_repec_item_doi(
            client,
            title=entry["title"],
            authors_raw=entry["authors_raw"],
            series_name=entry["series_name"],
            series_key=entry["series_key"],
            prefix=entry["prefix"],
            year=entry["year"],
            repec_handle=entry["repec_handle"],
            repec_citations=entry["repec_citations"],
            nber_wp_id=entry.get("nber_wp_id"),
        )

    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_work, entry) for entry in targets]
        for fut in as_completed(futures):
            cand = fut.result()
            if cand is not None:
                resolved.append(cand)
            completed += 1
            if progress_callback and (completed % progress_every == 0 or completed == total):
                progress_callback(completed, total)
    return resolved
