"""IDEAS/RePEc Stage A3 HTML parsers (top.item.nbcites.html + top.journals.simple.html)."""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup
from lxml import etree
from lxml import html as lxml_html

from config import (
    REPEC_SERIES_TO_CANONICAL_ISSN,
    REPEC_TOP_ITEMS_URL,
    REPEC_TOP_JOURNALS_URL,
    REPRINT_SERIES,
    SOFTWARE_REPEC_SERIES,
    TOP_44_REPEC_SERIES,
)
from http_cache import PoliteHttpClient
from normalize import clean_title, fold_ascii

logger = logging.getLogger(__name__)

_ANCHOR_SPLIT_RE = re.compile(r'(?=<a\s+name="repec:[^"]+")', re.IGNORECASE)
_ANCHOR_NAME_RE = re.compile(r'<a\s+name="(repec:[^"]+)"', re.IGNORECASE)
_TITLE_LINK_RE = re.compile(
    r'<b[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>\s*</b>',
    re.IGNORECASE | re.DOTALL,
)
_FALLBACK_ITEM_LINK_RE = re.compile(
    r'<a[^>]+href="(https?://ideas\.repec\.org/[a-z]+/[^"]+\.html)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_ITEM_HREF_RE = re.compile(
    r"ideas\.repec\.org/([a-z]+)/([^/]+)/([^/]+)/(.+?)\.html$",
    re.IGNORECASE,
)
_SERIES_LINK_RE = re.compile(
    r'<a[^>]+href="https?://ideas\.repec\.org/s/[^"]+\.html"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_YEAR_SUFFIX_RE = re.compile(r",\s*(\d{4})\.?\s*$")
_NBER_HANDLE_RE = re.compile(r"^repec:nbr:nberwo:(\d+)", re.IGNORECASE)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class RepecVersion:
    repec_handle: str
    href: str
    prefix: str
    archive: str
    series: str
    series_key: str
    title: str
    authors_raw: str
    year: int | None
    series_name: str


@dataclass(frozen=True)
class RepecClusterItem:
    rank: int
    repec_citations: int
    repec_handle: str
    prefix: str
    series_key: str
    title: str
    authors_raw: str
    year: int | None
    series_name: str
    nber_wp_id: str | None
    version_count: int


@dataclass(frozen=True)
class RepecJournalIFMaps:
    series_to_if: dict[str, float]
    issn_to_if: dict[str, float]
    name_to_if: dict[str, float]
    rows_parsed: int


def _normalize_journal_name_key(name: str) -> str:
    s = fold_ascii(html.unescape(name)).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"^the\s+", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def parse_repec_journals_html(html_text: str) -> RepecJournalIFMaps:
    """Parse IDEAS top.journals.simple.html selecting table.toplist."""
    soup = BeautifulSoup(html_text, "lxml")
    table = soup.select_one("table.toplist")
    if table is None:
        return RepecJournalIFMaps(series_to_if={}, issn_to_if={}, name_to_if={}, rows_parsed=0)

    series_to_if: dict[str, float] = {}
    issn_to_if: dict[str, float] = {}
    name_to_if: dict[str, float] = {}
    parsed_names: list[tuple[str, float]] = []
    rows_parsed = 0

    for tr in table.select("tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) < 6:
            continue
        journal_cell = tds[1]
        journal_text = journal_cell.get_text(" ", strip=True)
        if not journal_text or "all others" in journal_text.lower():
            continue

        factor_str = tds[2].get_text(strip=True)
        try:
            factor = float(factor_str)
        except ValueError:
            continue

        rows_parsed += 1
        # Journal name (first link text if present, else cell text before publisher)
        first_link = journal_cell.find("a", href=True)
        journal_name = first_link.get_text(" ", strip=True) if first_link else journal_text
        parsed_names.append((journal_name, factor))
        norm_name = _normalize_journal_name_key(journal_name)
        if norm_name and norm_name not in name_to_if:
            name_to_if[norm_name] = factor

        anchors = [
            a.get("name", "").strip().lower()
            for a in journal_cell.find_all("a", attrs={"name": True})
            if a.get("name", "").strip().lower().startswith("repec:")
        ]
        for series_handle in anchors:
            series_to_if[series_handle] = factor
            canon_issn = REPEC_SERIES_TO_CANONICAL_ISSN.get(series_handle)
            if canon_issn:
                issn_to_if[canon_issn] = factor

    # Second pass: IDEAS link text appends ", Publisher" (e.g. "World Development, Elsevier").
    # Index comma-stripped journal name prefixes in descending-IF order without overriding exact hits.
    for journal_name, factor in parsed_names:
        if "," not in journal_name:
            continue
        parts = [p.strip() for p in journal_name.split(",") if p.strip()]
        for k in range(len(parts) - 1, 0, -1):
            pref_key = _normalize_journal_name_key(", ".join(parts[:k]))
            if len(pref_key) >= 4 and pref_key not in name_to_if:
                name_to_if[pref_key] = factor

    return RepecJournalIFMaps(
        series_to_if=series_to_if,
        issn_to_if=issn_to_if,
        name_to_if=name_to_if,
        rows_parsed=rows_parsed,
    )


def _parse_version_chunk(chunk_html: str) -> RepecVersion | None:
    anchor_m = _ANCHOR_NAME_RE.search(chunk_html)
    if not anchor_m:
        return None
    anchor_raw = anchor_m.group(1).strip()
    repec_handle = "RePEc:" + anchor_raw[6:]

    title_m = _TITLE_LINK_RE.search(chunk_html)
    if not title_m:
        title_m = _FALLBACK_ITEM_LINK_RE.search(chunk_html)
    if not title_m:
        return None

    href = html.unescape(title_m.group(1)).strip()
    href_m = _ITEM_HREF_RE.search(href)
    if not href_m:
        return None

    prefix = href_m.group(1).lower()
    archive = href_m.group(2).lower()
    series = href_m.group(3).lower()
    series_key = f"repec:{archive}:{series}"

    raw_title = _TAG_STRIP_RE.sub("", title_m.group(2))
    title = clean_title(raw_title)

    # Extract authors and year from text immediately preceding the bold title link
    before_title = chunk_html[: title_m.start()]
    before_text = html.unescape(_TAG_STRIP_RE.sub(" ", before_title))
    before_text = re.sub(r"\s+", " ", before_text).strip(' "\u201c\u201d\u2018\u2019')
    year: int | None = None
    authors_raw = before_text
    ym = _YEAR_SUFFIX_RE.search(before_text)
    if ym:
        y_val = int(ym.group(1))
        if 1850 <= y_val <= 2027:
            year = y_val
        authors_raw = before_text[: ym.start()].strip(" ,.;")

    series_name = ""
    sm = _SERIES_LINK_RE.search(chunk_html[title_m.end() :])
    if sm:
        series_name = re.sub(r"\s+", " ", html.unescape(_TAG_STRIP_RE.sub("", sm.group(1)))).strip()

    return RepecVersion(
        repec_handle=repec_handle,
        href=href,
        prefix=prefix,
        archive=archive,
        series=series,
        series_key=series_key,
        title=title,
        authors_raw=authors_raw,
        year=year,
        series_name=series_name,
    )


def _version_sort_key(v: RepecVersion) -> tuple[int, int, int, int]:
    """Lowest tuple wins canonical original journal representation."""
    return (
        0 if v.prefix == "a" else 1,
        0 if v.series_key in TOP_44_REPEC_SERIES else 1,
        1 if v.series_key in REPRINT_SERIES else 0,
        v.year if v.year is not None else 9999,
    )


def parse_repec_items_html(
    html_text: str,
    *,
    max_rank: int | None = 1500,
) -> tuple[list[RepecClusterItem], int, int]:
    """Parse IDEAS top.item.nbcites.html unwrapping ALL <div id='otherversion'> clusters.

    Uses lxml.html directly for fast C-speed parsing of the 5.1MB ranking page.
    Returns:
        (selected_items, total_raw_rows, total_after_handle_filter)
    """
    if not html_text or not html_text.strip():
        return [], 0, 0
    doc = lxml_html.fromstring(html_text)
    tables = doc.xpath('//table[contains(concat(" ", normalize-space(@class), " "), " toplist ")]')
    if not tables:
        return [], 0, 0
    table = tables[0]

    raw_rows = 0
    after_filter_total = 0
    selected: list[RepecClusterItem] = []

    for tr in table.xpath(".//tr")[1:]:
        tds = tr.xpath("./td")
        if len(tds) < 3:
            continue
        rank_str = "".join(tds[0].itertext()).strip()
        cites_str = "".join(tds[2].itertext()).strip()
        if not rank_str.isdigit() or not cites_str.isdigit():
            continue

        raw_rows += 1
        rank = int(rank_str)
        repec_cites = int(cites_str)

        cell_html = etree.tostring(tds[1], encoding="unicode", method="html")
        chunks = _ANCHOR_SPLIT_RE.split(cell_html)

        versions: list[RepecVersion] = []
        nber_wp_id: str | None = None
        for chunk in chunks:
            if not chunk or not _ANCHOR_NAME_RE.search(chunk):
                continue
            v = _parse_version_chunk(chunk)
            if v is None:
                continue
            versions.append(v)
            if nber_wp_id is None:
                nm = _NBER_HANDLE_RE.match(v.repec_handle)
                if nm:
                    nber_wp_id = f"w{nm.group(1)}"

        # Keep cluster if ANY version is /a/ (article) or /p/ (working paper) and not software journal
        eligible_versions = [
            v
            for v in versions
            if v.prefix in {"a", "p"} and v.series_key not in SOFTWARE_REPEC_SERIES
        ]
        if not eligible_versions:
            continue

        after_filter_total += 1
        if max_rank is not None and rank > max_rank:
            continue

        eligible_versions.sort(key=_version_sort_key)
        best = eligible_versions[0]
        if not best.title:
            continue

        selected.append(
            RepecClusterItem(
                rank=rank,
                repec_citations=repec_cites,
                repec_handle=best.repec_handle,
                prefix=best.prefix,
                series_key=best.series_key,
                title=best.title,
                authors_raw=best.authors_raw,
                year=best.year,
                series_name=best.series_name,
                nber_wp_id=nber_wp_id,
                version_count=len(versions),
            )
        )

    return selected, raw_rows, after_filter_total


def fetch_repec_journal_if(client: PoliteHttpClient) -> RepecJournalIFMaps:
    """Fetch & parse IDEAS/RePEc Simple Impact Factors."""
    resp = client.get(REPEC_TOP_JOURNALS_URL, source_tag="repec_journals")
    if resp.status_code != 200:
        logger.warning("IDEAS top.journals.simple.html returned HTTP %d", resp.status_code)
        return RepecJournalIFMaps(series_to_if={}, issn_to_if={}, name_to_if={}, rows_parsed=0)
    return parse_repec_journals_html(resp.text())


def fetch_repec_top_items(
    client: PoliteHttpClient,
    *,
    max_rank: int = 1500,
) -> tuple[list[RepecClusterItem], int, int]:
    """Fetch & parse IDEAS/RePEc top.item.nbcites.html with full cluster unwrapping."""
    resp = client.get(REPEC_TOP_ITEMS_URL, source_tag="repec_items")
    if resp.status_code != 200:
        logger.warning("IDEAS top.item.nbcites.html returned HTTP %d", resp.status_code)
        return [], 0, 0
    return parse_repec_items_html(resp.text(), max_rank=max_rank)
