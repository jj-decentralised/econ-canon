"""Retraction Watch CSV acquisition, DOI normalization/validation, and lifecycle indexing."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import urllib.parse
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import httpx

from http_cache import USER_AGENT, AuditCache, DatasetSnapshot, utc_now_iso
from models import RetractionWatchProvenance

RETRACTION_WATCH_URL = (
    "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv"
)
RW_DATASET_NAME = "retraction_watch_csv"

# ISO 26324 / Crossref broad DOI validator: accepts Wiley SICI (<>, ;, /), Elsevier (()),
# Kluwer (:), and BioOne ([]) while rejecting URLs, whitespace, control/non-ASCII chars,
# quotes, backslashes, or degenerate suffixes.
DOI_SYNTAX_RE = re.compile(r"^10\.\d{4,9}/[^\s\"'\\]+$")
DOI_BAD_PREFIX_RE = re.compile(r"^(?:https?://|doi:|dx\.doi\.org/)", re.I)

ECON_FINANCE_SUBJECT_RE = re.compile(
    r"\b(?:economics|finance|business|accounting|banking|management)\b", re.I
)

RW_DATE_FORMATS = (
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y",
    "%Y-%m-%d",
)


def normalize_doi(raw: str | None) -> str:
    """Normalize a raw DOI string to lowercase canonical form without URL/doi: prefixes.

    Applies urllib.parse.unquote() when '%' is present so percent-encoded SICI DOIs
    (e.g. %3C/%3E in Retraction Watch) align identically with Crossref's unencoded DOIs.
    """
    if not raw:
        return ""
    s = raw.strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I)
    s = re.sub(r"^doi:\s*", "", s, flags=re.I)
    if "%" in s:
        s = urllib.parse.unquote(s)
    return s.strip().lower()


def is_malformed_reference_doi(raw_doi: str) -> bool:
    """Return True ONLY for genuinely malformed Crossref reference[].DOI strings."""
    s = raw_doi.strip()
    if not s or DOI_BAD_PREFIX_RE.match(s):
        return True
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) > 126 for ch in s):
        return True
    if not DOI_SYNTAX_RE.match(s):
        return True
    _, _, suffix = s.partition("/")
    if not suffix or suffix in {".", "-", "_"}:
        return True
    return False


def parse_rw_date(raw: str | None) -> date | None:
    """Parse Retraction Watch date strings into a datetime.date (None if blank/unparseable)."""
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    for fmt in RW_DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _parse_record_id_int(raw_id: str) -> int:
    digits = re.sub(r"\D+", "", raw_id or "")
    return int(digits) if digits else 0


@dataclass(frozen=True)
class RetractionWatchRow:
    record_id: str
    title: str
    subject: str
    journal: str
    original_doi: str
    retraction_doi: str
    retraction_nature: str
    retraction_date: date | None
    retraction_date_iso: str
    original_paper_date: date | None
    reasons: tuple[str, ...]
    urls: str


@dataclass(frozen=True)
class ResolvedRWEntry:
    """Lifecycle-resolved Retraction Watch entry for a single unique original paper DOI."""

    doi: str
    status: str  # active_retraction | active_eoc | correction_only | reinstated
    title: str
    primary_record_id: str
    record_ids: tuple[str, ...]
    retraction_doi: str | None
    retraction_date: date | None
    retraction_date_iso: str
    reason: str
    row_count: int
    urls: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class RetractionWatchIndex:
    """O(1) lifecycle-resolved lookup tables built from Retraction Watch CSV."""

    total_rows: int
    unique_original_dois: int
    econ_finance_rows: int
    active_retraction: dict[str, ResolvedRWEntry]
    active_eoc: dict[str, ResolvedRWEntry]
    correction_only: dict[str, ResolvedRWEntry]
    reinstated: dict[str, ResolvedRWEntry]

    def lookup_direct(self, doi: str) -> ResolvedRWEntry | None:
        """Look up a normalized DOI across all non-reinstated lifecycle states."""
        norm = normalize_doi(doi)
        if not norm or norm in self.reinstated:
            return None
        if norm in self.active_retraction:
            return self.active_retraction[norm]
        if norm in self.active_eoc:
            return self.active_eoc[norm]
        if norm in self.correction_only:
            return self.correction_only[norm]
        return None


def _split_reasons(raw: str) -> tuple[str, ...]:
    parts: list[str] = []
    seen: set[str] = set()
    for token in (raw or "").split(";"):
        clean = token.strip().lstrip("+").strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            parts.append(clean)
    return tuple(parts)


def parse_retraction_watch_csv(csv_path: Path) -> RetractionWatchIndex:
    """Parse Retraction Watch CSV into 4 disjoint lifecycle-resolved O(1) DOI maps."""
    csv.field_size_limit(10 * 1024 * 1024)
    total_rows = 0
    econ_finance_rows = 0
    grouped: dict[str, list[RetractionWatchRow]] = {}

    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            total_rows += 1
            # Drop trailing empty column '' (present on every row of GitLab RW CSV) and overflow None.
            raw_row.pop("", None)
            raw_row.pop(None, None)

            subject = (raw_row.get("Subject") or "").strip()
            if ECON_FINANCE_SUBJECT_RE.search(subject):
                econ_finance_rows += 1

            raw_orig_doi = (raw_row.get("OriginalPaperDOI") or "").strip()
            norm_orig_doi = normalize_doi(raw_orig_doi)
            if (
                not norm_orig_doi
                or norm_orig_doi == "unavailable"
                or not DOI_SYNTAX_RE.match(norm_orig_doi)
            ):
                continue

            raw_ret_doi = normalize_doi(raw_row.get("RetractionDOI") or "")
            if raw_ret_doi == "unavailable" or not DOI_SYNTAX_RE.match(raw_ret_doi):
                raw_ret_doi = ""

            ret_date = parse_rw_date(raw_row.get("RetractionDate"))
            orig_date = parse_rw_date(raw_row.get("OriginalPaperDate"))
            row_obj = RetractionWatchRow(
                record_id=(raw_row.get("Record ID") or "").strip(),
                title=(raw_row.get("Title") or "").strip(),
                subject=subject,
                journal=(raw_row.get("Journal") or "").strip(),
                original_doi=norm_orig_doi,
                retraction_doi=raw_ret_doi,
                retraction_nature=(raw_row.get("RetractionNature") or "").strip(),
                retraction_date=ret_date,
                retraction_date_iso=ret_date.isoformat() if ret_date else "unknown",
                original_paper_date=orig_date,
                reasons=_split_reasons(raw_row.get("Reason") or ""),
                urls=(raw_row.get("URLS") or "").strip(),
            )
            grouped.setdefault(norm_orig_doi, []).append(row_obj)

    active_retraction: dict[str, ResolvedRWEntry] = {}
    active_eoc: dict[str, ResolvedRWEntry] = {}
    correction_only: dict[str, ResolvedRWEntry] = {}
    reinstated: dict[str, ResolvedRWEntry] = {}

    for doi, rows in grouped.items():
        rows.sort(
            key=lambda r: (
                r.retraction_date or date(1900, 1, 1),
                _parse_record_id_int(r.record_id),
            )
        )
        natures_lower = [r.retraction_nature.strip().lower() for r in rows]
        if "reinstatement" in natures_lower:
            last_reinst_idx = max(
                i for i, nature in enumerate(natures_lower) if nature == "reinstatement"
            )
            effective_rows = rows[last_reinst_idx + 1 :]
        else:
            effective_rows = rows

        if not effective_rows:
            status = "reinstated"
            primary_rows = [
                r for r in rows if r.retraction_nature.strip().lower() == "reinstatement"
            ]
            primary = primary_rows[-1]
        else:
            eff_natures = [r.retraction_nature.strip().lower() for r in effective_rows]
            if "retraction" in eff_natures:
                status = "active_retraction"
                primary_rows = [
                    r
                    for r in effective_rows
                    if r.retraction_nature.strip().lower() == "retraction"
                ]
                # Earliest post-reinstatement Retraction row defines the retraction date.
                primary = primary_rows[0]
            elif "expression of concern" in eff_natures:
                status = "active_eoc"
                primary_rows = [
                    r
                    for r in effective_rows
                    if r.retraction_nature.strip().lower() == "expression of concern"
                ]
                primary = primary_rows[0]
            elif "correction" in eff_natures:
                status = "correction_only"
                primary_rows = [
                    r
                    for r in effective_rows
                    if r.retraction_nature.strip().lower() == "correction"
                ]
                primary = primary_rows[0]
            else:
                continue

        all_reasons: list[str] = []
        seen_reasons: set[str] = set()
        for r in primary_rows:
            for reason in r.reasons:
                if reason.lower() not in seen_reasons:
                    seen_reasons.add(reason.lower())
                    all_reasons.append(reason)
        if not all_reasons:
            for r in effective_rows or rows:
                for reason in r.reasons:
                    if reason.lower() not in seen_reasons:
                        seen_reasons.add(reason.lower())
                        all_reasons.append(reason)

        record_ids = tuple(dict.fromkeys(r.record_id for r in rows if r.record_id))
        ret_doi = primary.retraction_doi or next(
            (r.retraction_doi for r in primary_rows if r.retraction_doi), None
        )
        urls_list: list[str] = []
        seen_urls: set[str] = set()
        for r in primary_rows:
            for candidate in r.urls.split(";"):
                c = candidate.strip()
                if c.startswith(("http://", "https://")) and c not in seen_urls:
                    seen_urls.add(c)
                    urls_list.append(c)

        title = primary.title or next((r.title for r in rows if r.title), doi)
        entry = ResolvedRWEntry(
            doi=doi,
            status=status,
            title=title,
            primary_record_id=primary.record_id or (record_ids[0] if record_ids else "unknown"),
            record_ids=record_ids,
            retraction_doi=ret_doi,
            retraction_date=primary.retraction_date,
            retraction_date_iso=primary.retraction_date_iso,
            reason="; ".join(all_reasons) if all_reasons else "Unspecified Retraction Watch reason",
            row_count=len(rows),
            urls=tuple(urls_list),
        )

        if status == "reinstated":
            reinstated[doi] = entry
        elif status == "active_retraction":
            active_retraction[doi] = entry
        elif status == "active_eoc":
            active_eoc[doi] = entry
        else:
            correction_only[doi] = entry

    return RetractionWatchIndex(
        total_rows=total_rows,
        unique_original_dois=len(grouped),
        econ_finance_rows=econ_finance_rows,
        active_retraction=active_retraction,
        active_eoc=active_eoc,
        correction_only=correction_only,
        reinstated=reinstated,
    )


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def download_or_load_retraction_watch(
    csv_path: Path,
    cache: AuditCache,
    offline: bool = False,
    refresh: bool = False,
    httpx_client: httpx.Client | None = None,
    source_url: str = RETRACTION_WATCH_URL,
) -> tuple[RetractionWatchIndex, RetractionWatchProvenance]:
    """Download Retraction Watch CSV once to disk (reusing snapshot unless --refresh-rw)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = cache.get_dataset_snapshot(RW_DATASET_NAME)
    need_download = refresh or not csv_path.exists()

    etag: str | None = snapshot.etag if snapshot else None
    fetched_at: str | None = snapshot.fetched_at if snapshot else None
    http_status = snapshot.http_status if snapshot else 200

    if need_download:
        if offline:
            raise FileNotFoundError(
                f"Retraction Watch CSV missing at {csv_path} while running with --offline"
            )
        owns_client = httpx_client is None
        client = httpx_client or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(connect=15.0, read=120.0, write=15.0, pool=15.0),
            follow_redirects=True,
        )
        tmp_path = csv_path.with_suffix(".csv.tmp")
        try:
            with client.stream("GET", source_url) as resp:
                resp.raise_for_status()
                http_status = resp.status_code
                etag = resp.headers.get("etag")
                with tmp_path.open("wb") as out_fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        out_fh.write(chunk)
            os.replace(tmp_path, csv_path)
            fetched_at = utc_now_iso()
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        finally:
            if owns_client:
                client.close()

    file_sha256, file_size = _sha256_file(csv_path)
    index = parse_retraction_watch_csv(csv_path)

    if fetched_at is None or (snapshot is not None and snapshot.body_sha256 != file_sha256):
        fetched_at = utc_now_iso()

    if (
        snapshot is None
        or snapshot.body_sha256 != file_sha256
        or snapshot.row_count != index.total_rows
        or need_download
    ):
        cache.put_dataset_snapshot(
            DatasetSnapshot(
                dataset_name=RW_DATASET_NAME,
                url=source_url,
                local_path=str(csv_path),
                http_status=http_status,
                etag=etag,
                byte_size=file_size,
                body_sha256=file_sha256,
                row_count=index.total_rows,
                fetched_at=fetched_at,
            )
        )

    provenance = RetractionWatchProvenance(
        source_url=source_url,
        local_file=str(csv_path),
        sha256=file_sha256,
        size_bytes=file_size,
        total_rows=index.total_rows,
        unique_original_dois=index.unique_original_dois,
        econ_finance_rows=index.econ_finance_rows,
        fetched_at=fetched_at,
    )
    return index, provenance
