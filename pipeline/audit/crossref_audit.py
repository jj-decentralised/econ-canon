"""Pillars 1 & 2: Crossref single-DOI metadata audit, retraction/correction notices & reference integrity."""

from __future__ import annotations

import logging
import urllib.parse
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from typing import Any

from http_cache import MAILTO_EMAIL, PoliteHttpClient
from models import (
    AuditFlag,
    CritiqueDetail,
    RawCorpusPaper,
    ReferenceAudit,
    RetractedReferenceRecord,
)
from retraction_watch import (
    DOI_SYNTAX_RE,
    ResolvedRWEntry,
    RetractionWatchIndex,
    is_malformed_reference_doi,
    normalize_doi,
)

logger = logging.getLogger(__name__)

RETRACTION_TYPES: frozenset[str] = frozenset(
    {"retraction", "withdrawal", "removal", "partial_retraction"}
)
EOC_TYPES: frozenset[str] = frozenset({"expression_of_concern"})
CORRECTION_TYPES: frozenset[str] = frozenset(
    {
        "correction",
        "erratum",
        "corrigendum",
        "addendum",
        "clarification",
        "err",
        "corrected",
        "corrected_article",
    }
)

_NOTICE_PRECEDENCE: dict[str, int] = {
    "retraction": 3,
    "expression_of_concern": 2,
    "correction": 1,
}


def build_crossref_work_url(doi: str) -> str:
    """Build single-segment URL-encoded Crossref /works/{doi} URL (strictly omitting select=)."""
    quoted = urllib.parse.quote(doi.strip(), safe="")
    return f"https://api.crossref.org/works/{quoted}?mailto={MAILTO_EMAIL}"


def _dedup_urls(urls: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for url in urls:
        u = url.strip()
        if u and u.startswith(("http://", "https://")) and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _extract_date_parts(obj: dict[str, Any] | None) -> list[int]:
    if not isinstance(obj, dict):
        return []
    dp = obj.get("date-parts")
    if isinstance(dp, list) and dp and isinstance(dp[0], list):
        parts: list[int] = []
        for item in dp[0]:
            if isinstance(item, int) and not isinstance(item, bool):
                parts.append(item)
        return parts
    return []


def _format_crossref_date(obj: dict[str, Any] | None) -> str | None:
    if not isinstance(obj, dict):
        return None
    parts = _extract_date_parts(obj)
    if len(parts) >= 3:
        return f"{parts[0]:04d}-{parts[1]:02d}-{parts[2]:02d}"
    if len(parts) == 2:
        return f"{parts[0]:04d}-{parts[1]:02d}"
    if len(parts) == 1:
        return f"{parts[0]:04d}"
    dt = obj.get("date-time")
    if isinstance(dt, str) and len(dt) >= 10:
        return dt[:10]
    return None


def _classify_crossref_update_type(raw_type: str | None) -> str | None:
    if not raw_type:
        return None
    norm = raw_type.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in RETRACTION_TYPES:
        return "retraction"
    if norm in EOC_TYPES:
        return "expression_of_concern"
    if norm in CORRECTION_TYPES:
        return "correction"
    return None


def compute_cited_timing(
    citing_date_parts: list[int],
    retraction_date: date | None,
) -> str:
    """Compare citing publication date against Retraction Watch retraction date."""
    if retraction_date is None or retraction_date.year < 1950 or not citing_date_parts:
        return "unknown_date"
    citing_year = citing_date_parts[0]
    if citing_year < retraction_date.year:
        return "before_retraction"
    if citing_year > retraction_date.year:
        return "after_retraction"
    if len(citing_date_parts) >= 2:
        citing_month = citing_date_parts[1]
        if citing_month < retraction_date.month:
            return "before_retraction"
        if citing_month > retraction_date.month:
            return "after_retraction"
        if len(citing_date_parts) >= 3:
            citing_day = citing_date_parts[2]
            if citing_day < retraction_date.day:
                return "before_retraction"
            return "after_retraction"
    return "same_year_uncertain"


def fetch_all_crossref_works(
    papers: Sequence[RawCorpusPaper],
    client: PoliteHttpClient,
    max_workers: int = 3,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch full Crossref /works/{doi} JSON payloads for all papers (polite-single pool)."""
    total = len(papers)
    results: dict[str, dict[str, Any]] = {}

    def _fetch_one(paper: RawCorpusPaper) -> tuple[str, dict[str, Any]]:
        url = build_crossref_work_url(paper.doi)
        resp = client.get(url, provider="crossref_work")
        if resp.status_code != 200:
            logger.warning(
                "Crossref single-DOI non-200 (%d) for rank=%d doi=%s",
                resp.status_code,
                paper.rank,
                paper.doi,
            )
            return paper.doi, {}
        payload = resp.json()
        msg = payload.get("message") if isinstance(payload, dict) else {}
        return paper.doi, msg if isinstance(msg, dict) else {}

    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, paper) for paper in papers]
        for fut in as_completed(futures):
            doi, msg = fut.result()
            results[doi] = msg
            completed += 1
            if progress_cb and (completed % 100 == 0 or completed == total):
                progress_cb(completed, total)

    return results


def audit_pillars_1_and_2(
    paper: RawCorpusPaper,
    crossref_msg: dict[str, Any],
    rw_index: RetractionWatchIndex,
) -> tuple[ReferenceAudit, list[AuditFlag]]:
    """Evaluate Pillar 1 (Retraction/EoC/Corrigendum) and Pillar 2 (Reference Integrity)."""
    flags: list[AuditFlag] = []
    paper_doi = normalize_doi(paper.doi)
    paper_doi_url = f"https://doi.org/{paper_doi}"
    crossref_public_url = f"https://api.crossref.org/works/{urllib.parse.quote(paper_doi, safe='')}"

    # ------------------------------------------------------------------
    # Pillar 1: Retraction, Expression of Concern & Formal Corrigendum
    # ------------------------------------------------------------------
    # Deduplicate all notices by normalized notice DOI with strict precedence:
    # retraction > expression_of_concern > correction.
    notices_by_key: dict[str, dict[str, Any]] = {}

    def _register_notice(
        category: str,
        notice_doi: str | None,
        source: str,
        notice_type: str,
        notice_label: str | None,
        notice_date: str | None,
        rw_record_id: str | None = None,
        reason: str | None = None,
        notice_title: str | None = None,
        extra_urls: Sequence[str] = (),
    ) -> None:
        norm_notice = normalize_doi(notice_doi) if notice_doi else ""
        key = norm_notice or f"{source}:{rw_record_id or category}:{notice_date or 'unknown'}"
        existing = notices_by_key.get(key)
        if existing is None:
            notices_by_key[key] = {
                "category": category,
                "notice_doi": norm_notice or None,
                "sources": [source],
                "notice_type": notice_type,
                "notice_label": notice_label,
                "notice_date": notice_date,
                "rw_record_id": rw_record_id,
                "reason": reason,
                "notice_title": notice_title,
                "extra_urls": list(extra_urls),
            }
            return

        if source not in existing["sources"]:
            existing["sources"].append(source)
        for u in extra_urls:
            if u not in existing["extra_urls"]:
                existing["extra_urls"].append(u)
        if rw_record_id and not existing["rw_record_id"]:
            existing["rw_record_id"] = rw_record_id
        if reason and not existing["reason"]:
            existing["reason"] = reason
        if notice_title and not existing["notice_title"]:
            existing["notice_title"] = notice_title
        if notice_date and (not existing["notice_date"] or notice_date < existing["notice_date"]):
            existing["notice_date"] = notice_date

        # Upgrade category strictly by precedence (e.g., Elsevier "erratum" + RW "retraction")
        if _NOTICE_PRECEDENCE[category] > _NOTICE_PRECEDENCE[existing["category"]]:
            existing["category"] = category
            existing["notice_type"] = notice_type
            if notice_label:
                existing["notice_label"] = notice_label

    # 1a. Retraction Watch direct check (journal DOI + cross-linked NBER WP DOI)
    rw_dois_to_check = [paper_doi]
    if paper.nber_wp_id:
        wp_doi = normalize_doi(f"10.3386/{paper.nber_wp_id}")
        if wp_doi and wp_doi not in rw_dois_to_check:
            rw_dois_to_check.append(wp_doi)

    for candidate_doi in rw_dois_to_check:
        rw_entry: ResolvedRWEntry | None = rw_index.lookup_direct(candidate_doi)
        if rw_entry is None:
            continue
        if rw_entry.status == "active_retraction":
            _register_notice(
                category="retraction",
                notice_doi=rw_entry.retraction_doi,
                source="retraction_watch",
                notice_type="retraction",
                notice_label="Retraction",
                notice_date=rw_entry.retraction_date_iso
                if rw_entry.retraction_date_iso != "unknown"
                else None,
                rw_record_id=rw_entry.primary_record_id,
                reason=rw_entry.reason,
                notice_title=rw_entry.title,
                extra_urls=rw_entry.urls,
            )
        elif rw_entry.status == "active_eoc":
            _register_notice(
                category="expression_of_concern",
                notice_doi=rw_entry.retraction_doi,
                source="retraction_watch",
                notice_type="expression_of_concern",
                notice_label="Expression of concern",
                notice_date=rw_entry.retraction_date_iso
                if rw_entry.retraction_date_iso != "unknown"
                else None,
                rw_record_id=rw_entry.primary_record_id,
                reason=rw_entry.reason,
                notice_title=rw_entry.title,
                extra_urls=rw_entry.urls,
            )
        elif rw_entry.status == "correction_only":
            _register_notice(
                category="correction",
                notice_doi=rw_entry.retraction_doi,
                source="retraction_watch",
                notice_type="correction",
                notice_label="Correction",
                notice_date=rw_entry.retraction_date_iso
                if rw_entry.retraction_date_iso != "unknown"
                else None,
                rw_record_id=rw_entry.primary_record_id,
                reason=rw_entry.reason,
                notice_title=rw_entry.title,
                extra_urls=rw_entry.urls,
            )

    # 1b. Crossref updated-by[] (unconditional) + self-referential update-to[]
    updated_by = crossref_msg.get("updated-by")
    if isinstance(updated_by, list):
        for entry in updated_by:
            if not isinstance(entry, dict):
                continue
            cat = _classify_crossref_update_type(entry.get("type"))
            if cat is None:
                continue
            src = str(entry.get("source") or "crossref_publisher").strip().lower()
            rec_id = str(entry["record-id"]).strip() if entry.get("record-id") is not None else None
            _register_notice(
                category=cat,
                notice_doi=entry.get("DOI"),
                source=f"crossref:{src}",
                notice_type=str(entry.get("type") or cat).strip().lower().replace("-", "_"),
                notice_label=str(entry.get("label")).strip() if entry.get("label") else None,
                notice_date=_format_crossref_date(entry.get("updated")),
                rw_record_id=rec_id,
            )

    update_to = crossref_msg.get("update-to")
    if isinstance(update_to, list):
        for entry in update_to:
            if not isinstance(entry, dict):
                continue
            target_doi = normalize_doi(entry.get("DOI"))
            if target_doi != paper_doi:
                continue
            cat = _classify_crossref_update_type(entry.get("type"))
            if cat is None:
                continue
            src = str(entry.get("source") or "crossref_self_update_to").strip().lower()
            _register_notice(
                category=cat,
                notice_doi=target_doi,
                source=f"crossref:{src}",
                notice_type=str(entry.get("type") or cat).strip().lower().replace("-", "_"),
                notice_label=str(entry.get("label")).strip() if entry.get("label") else None,
                notice_date=_format_crossref_date(entry.get("updated")),
            )

    retraction_notices = sorted(
        (n for n in notices_by_key.values() if n["category"] == "retraction"),
        key=lambda n: (n["notice_date"] or "9999", n["notice_doi"] or ""),
    )
    eoc_notices = sorted(
        (n for n in notices_by_key.values() if n["category"] == "expression_of_concern"),
        key=lambda n: (n["notice_date"] or "9999", n["notice_doi"] or ""),
    )
    correction_notices = sorted(
        (n for n in notices_by_key.values() if n["category"] == "correction"),
        key=lambda n: (n["notice_date"] or "9999", n["notice_doi"] or ""),
    )

    if retraction_notices or paper.is_retracted_oa or paper.is_pulled_oa:
        primary = retraction_notices[0] if retraction_notices else None
        sources = sorted(
            {
                *(s for n in retraction_notices for s in n["sources"]),
                *(["openalex"] if (paper.is_retracted_oa or paper.is_pulled_oa) else []),
            }
        )
        ret_doi = primary["notice_doi"] if primary else None
        ret_date = primary["notice_date"] if primary else None
        rw_rec_id = next((n["rw_record_id"] for n in retraction_notices if n["rw_record_id"]), None)
        reason = (
            next((n["reason"] for n in retraction_notices if n["reason"]), None)
            or "Formal publisher or OpenAlex retraction notice recorded"
        )
        urls = [paper_doi_url, crossref_public_url]
        if ret_doi and DOI_SYNTAX_RE.match(ret_doi):
            urls.insert(0, f"https://doi.org/{ret_doi}")
        for n in retraction_notices:
            urls.extend(n["extra_urls"])
        if paper.is_retracted_oa or paper.is_pulled_oa:
            urls.append(f"https://openalex.org/{paper.paper_id}")
        flags.append(
            AuditFlag(
                code="DIRECT_RETRACTION",
                pillar="Retraction & Correction",
                severity="CRITICAL",
                epistemic_tier="Official Retraction / Publisher Notice",
                title="Direct retraction notice recorded",
                summary=(
                    f"Official retraction record detected via {', '.join(sources)}"
                    + (f" on {ret_date}" if ret_date else "")
                    + f": {reason}."
                )[:600],
                recommended_change=(
                    "Do not rely on this study's findings without verifying the official retraction notice "
                    "and excluding retracted estimates from downstream synthesis."
                ),
                evidence={
                    "sources": sources,
                    "rw_record_id": rw_rec_id,
                    "retraction_doi": ret_doi,
                    "retraction_date": ret_date,
                    "reason": reason,
                    "oa_is_retracted": paper.is_retracted_oa,
                    "oa_is_pulled": paper.is_pulled_oa,
                    "pull_notice_works_oa": list(paper.pull_notice_works_oa),
                },
                source_urls=_dedup_urls(urls),
            )
        )

    if eoc_notices:
        primary_eoc = eoc_notices[0]
        sources = sorted({s for n in eoc_notices for s in n["sources"]})
        notice_doi = primary_eoc["notice_doi"]
        notice_date = primary_eoc["notice_date"]
        rw_rec_id = next((n["rw_record_id"] for n in eoc_notices if n["rw_record_id"]), None)
        reason = (
            next((n["reason"] for n in eoc_notices if n["reason"]), None)
            or "Publisher Expression of Concern recorded"
        )
        urls = [paper_doi_url, crossref_public_url]
        if notice_doi and DOI_SYNTAX_RE.match(notice_doi):
            urls.insert(0, f"https://doi.org/{notice_doi}")
        for n in eoc_notices:
            urls.extend(n["extra_urls"])
        flags.append(
            AuditFlag(
                code="EXPRESSION_OF_CONCERN",
                pillar="Retraction & Correction",
                severity="HIGH",
                epistemic_tier="Official Retraction / Publisher Notice",
                title="Expression of concern issued",
                summary=(
                    f"An official Expression of Concern was recorded via {', '.join(sources)}"
                    + (f" ({notice_date})" if notice_date else "")
                    + f": {reason}."
                )[:600],
                recommended_change=(
                    "Review the publisher's Expression of Concern notice and treat empirical conclusions "
                    "as provisional until the editorial investigation resolves."
                ),
                evidence={
                    "sources": sources,
                    "rw_record_id": rw_rec_id,
                    "notice_doi": notice_doi,
                    "notice_date": notice_date,
                    "reason": reason,
                },
                source_urls=_dedup_urls(urls),
            )
        )

    if correction_notices:
        notices_payload = [
            {
                "notice_doi": n["notice_doi"],
                "notice_type": n["notice_type"],
                "notice_label": n["notice_label"],
                "notice_date": n["notice_date"],
                "source": ",".join(sorted(n["sources"])),
                "notice_title": n["notice_title"],
            }
            for n in correction_notices
        ]
        urls = []
        for n in correction_notices:
            if n["notice_doi"] and DOI_SYNTAX_RE.match(n["notice_doi"]):
                urls.append(f"https://doi.org/{n['notice_doi']}")
            urls.extend(n["extra_urls"])
        urls.extend([paper_doi_url, crossref_public_url])
        n_count = len(notices_payload)
        noun = "notice" if n_count == 1 else "notices"
        flags.append(
            AuditFlag(
                code="FORMAL_CORRIGENDUM_ERRATUM",
                pillar="Retraction & Correction",
                severity="MEDIUM",
                epistemic_tier="Official Retraction / Publisher Notice",
                title="Formal publisher corrigendum or erratum",
                summary=(
                    f"Crossref or Retraction Watch records {n_count} formal correction/erratum {noun} "
                    f"for this publication."
                ),
                recommended_change=(
                    "Consult the published erratum or corrigendum alongside the original article before "
                    "citing affected tables, equations, or empirical estimates."
                ),
                evidence={"notices": notices_payload},
                source_urls=_dedup_urls(urls),
            )
        )

    # ------------------------------------------------------------------
    # Pillar 2: Reference Integrity Audit
    # ------------------------------------------------------------------
    refs_raw = crossref_msg.get("reference")
    refs: list[dict[str, Any]] = [r for r in refs_raw if isinstance(r, dict)] if isinstance(refs_raw, list) else []
    rc_raw = crossref_msg.get("reference-count")
    crossref_ref_count = (
        int(rc_raw)
        if isinstance(rc_raw, int) and not isinstance(rc_raw, bool) and rc_raw >= 0
        else len(refs)
    )
    openalex_ref_count = int(paper.referenced_works_count_oa)

    refs_with_doi = 0
    malformed_set: set[str] = set()
    valid_ref_dois: set[str] = set()
    valid_ref_doi_count = 0

    for ref in refs:
        raw_ref_doi = ref.get("DOI")
        if raw_ref_doi is None:
            continue
        raw_str = str(raw_ref_doi).strip()
        if not raw_str:
            continue
        refs_with_doi += 1
        if is_malformed_reference_doi(raw_str):
            malformed_set.add(raw_str)
        else:
            valid_ref_doi_count += 1
            norm_ref = normalize_doi(raw_str)
            if norm_ref:
                valid_ref_dois.add(norm_ref)

    malformed_dois = sorted(malformed_set)
    resolved_ratio: float | None = (
        round(min(1.0, valid_ref_doi_count / len(refs)), 4) if len(refs) > 0 else None
    )
    age_adjusted_exempt = (paper.year < 1995) or (crossref_ref_count < 10)

    # O(1) citing-retracted-works lookup strictly against active_retraction
    citing_date_parts = _extract_date_parts(crossref_msg.get("issued")) or [paper.year]
    retracted_records: list[RetractedReferenceRecord] = []
    cited_works_evidence: list[dict[str, Any]] = []

    for ref_doi in sorted(valid_ref_dois):
        rw_match = rw_index.active_retraction.get(ref_doi)
        if rw_match is None:
            continue
        timing = compute_cited_timing(citing_date_parts, rw_match.retraction_date)
        retracted_records.append(
            RetractedReferenceRecord(
                doi=ref_doi,
                title=rw_match.title,
                rw_record_id=rw_match.primary_record_id,
                retraction_date=rw_match.retraction_date_iso,
                reason=rw_match.reason,
            )
        )
        cited_works_evidence.append(
            {
                "retracted_ref_doi": ref_doi,
                "retracted_ref_title": rw_match.title,
                "rw_record_id": rw_match.primary_record_id,
                "rw_record_ids": list(rw_match.record_ids),
                "rw_reason": rw_match.reason,
                "retraction_date": rw_match.retraction_date_iso,
                "cited_before_or_after_retraction": timing,
                "rw_row_count": rw_match.row_count,
            }
        )

    reference_audit = ReferenceAudit(
        crossref_reference_count=crossref_ref_count,
        openalex_reference_count=openalex_ref_count,
        refs_with_doi=refs_with_doi,
        resolved_ratio=resolved_ratio,
        malformed_dois=malformed_dois,
        retracted_references=retracted_records,
        age_adjusted_exempt=age_adjusted_exempt,
    )

    if retracted_records:
        ret_urls = [f"https://doi.org/{r.doi}" for r in retracted_records]
        ret_urls.extend([paper_doi_url, crossref_public_url])
        count = len(retracted_records)
        noun = "work" if count == 1 else "works"
        flags.append(
            AuditFlag(
                code="CITES_RETRACTED_WORK",
                pillar="Reference Integrity",
                severity="HIGH",
                epistemic_tier="Automated Bibliographic / Reference Check",
                title="Bibliography cites retracted literature",
                summary=(
                    f"Crossref reference list cites {count} subsequently or previously retracted {noun} "
                    f"verified in Retraction Watch (record IDs: "
                    f"{', '.join(r.rw_record_id for r in retracted_records[:5])})."
                )[:600],
                recommended_change=(
                    "Inspect whether any core argument, dataset, or benchmark depends on the cited "
                    "retracted reference(s) and substitute non-retracted primary evidence."
                ),
                evidence={
                    "retracted_count": count,
                    "cited_works": cited_works_evidence,
                },
                source_urls=_dedup_urls(ret_urls),
            )
        )

    if not age_adjusted_exempt and (
        (resolved_ratio is not None and resolved_ratio < 0.40) or len(malformed_dois) > 0
    ):
        severity = (
            "MEDIUM"
            if (len(malformed_dois) > 0 or (resolved_ratio is not None and resolved_ratio < 0.15))
            else "LOW"
        )
        pct_str = f"{resolved_ratio * 100:.1f}%" if resolved_ratio is not None else "0.0%"
        malformed_note = (
            f" and {len(malformed_dois)} syntactically malformed DOI(s)"
            if malformed_dois
            else ""
        )
        flags.append(
            AuditFlag(
                code="LOW_REFERENCE_RESOLUTION",
                pillar="Reference Integrity",
                severity=severity,
                epistemic_tier="Automated Bibliographic / Reference Check",
                title="Low Crossref reference DOI resolution",
                summary=(
                    f"Post-1995 publication ({paper.year}) has {valid_ref_doi_count}/{crossref_ref_count} "
                    f"({pct_str}) Crossref references resolved to valid DOIs{malformed_note}."
                )[:600],
                recommended_change=(
                    "Cross-check unresolved citations (working papers, monographs, or publisher-unlinked "
                    "references) manually when auditing downstream bibliographic dependencies."
                ),
                evidence={
                    "total_refs": crossref_ref_count,
                    "refs_with_doi": refs_with_doi,
                    "resolved_ratio": resolved_ratio,
                    "malformed_dois": malformed_dois,
                    "pub_year": paper.year,
                },
                source_urls=_dedup_urls([crossref_public_url, paper_doi_url]),
            )
        )

    max_refs = max(crossref_ref_count, openalex_ref_count)
    if max_refs >= 15:
        divergence = abs(crossref_ref_count - openalex_ref_count) / max_refs
        if divergence > 0.50:
            wp_doi = f"10.3386/{paper.nber_wp_id}" if paper.nber_wp_id else None
            flags.append(
                AuditFlag(
                    code="CITATION_METADATA_DISCREPANCY",
                    pillar="Reference Integrity",
                    severity="INFO",
                    epistemic_tier="Automated Bibliographic / Reference Check",
                    title="Crossref vs OpenAlex reference count divergence",
                    summary=(
                        f"Indexed reference counts diverge by {divergence * 100:.0f}% between Crossref "
                        f"({crossref_ref_count}) and OpenAlex ({openalex_ref_count}), reflecting publisher "
                        f"deposit gaps or PDF-extracted bibliography coverage."
                    )[:600],
                    recommended_change=(
                        "Verify the full bibliography against the published PDF rather than relying on "
                        "a single bibliographic index's reference deposit."
                    ),
                    evidence={
                        "crossref_refs": crossref_ref_count,
                        "openalex_refs": openalex_ref_count,
                        "divergence_ratio": round(divergence, 4),
                        "journal_doi": paper_doi,
                        "wp_doi": wp_doi,
                    },
                    source_urls=_dedup_urls(
                        [crossref_public_url, f"https://openalex.org/{paper.paper_id}", paper_doi_url]
                    ),
                )
            )

    return reference_audit, flags


def merge_citing_errata_into_pillar1(
    flags: list[AuditFlag],
    erratum_details: Sequence[CritiqueDetail],
    paper: RawCorpusPaper,
) -> list[AuditFlag]:
    """Merge Pillar 3 citing errata/corrigenda into Pillar 1 without duplicating flag codes."""
    if not erratum_details:
        return flags

    paper_doi = normalize_doi(paper.doi)
    paper_doi_url = f"https://doi.org/{paper_doi}"
    crossref_public_url = f"https://api.crossref.org/works/{urllib.parse.quote(paper_doi, safe='')}"

    # Collect notice DOIs already recorded under higher-precedence Pillar 1 flags
    # (DIRECT_RETRACTION / EXPRESSION_OF_CONCERN) so a retraction notice is never also
    # emitted as FORMAL_CORRIGENDUM_ERRATUM.
    higher_pillar1_dois: set[str] = set()
    for flag in flags:
        if flag.code not in {"DIRECT_RETRACTION", "EXPRESSION_OF_CONCERN"}:
            continue
        for key in ("retraction_doi", "notice_doi", "eoc_doi"):
            raw_val = flag.evidence.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                norm_val = normalize_doi(raw_val)
                if norm_val:
                    higher_pillar1_dois.add(norm_val)
        raw_notices = flag.evidence.get("notices")
        if isinstance(raw_notices, list):
            for notice in raw_notices:
                if isinstance(notice, dict) and isinstance(notice.get("notice_doi"), str):
                    norm_n = normalize_doi(notice["notice_doi"])
                    if norm_n:
                        higher_pillar1_dois.add(norm_n)
        for url in flag.source_urls:
            if url.lower().startswith(("https://doi.org/", "http://doi.org/")):
                norm_u = normalize_doi(url)
                if norm_u and norm_u != paper_doi:
                    higher_pillar1_dois.add(norm_u)

    filtered_errata = [
        det
        for det in erratum_details
        if not (det.record.doi and normalize_doi(det.record.doi) in higher_pillar1_dois)
    ]
    if not filtered_errata:
        return flags

    existing_idx = next(
        (i for i, f in enumerate(flags) if f.code == "FORMAL_CORRIGENDUM_ERRATUM"),
        None,
    )

    if existing_idx is not None:
        existing = flags[existing_idx]
        notices: list[dict[str, Any]] = list(existing.evidence.get("notices") or [])
        seen_dois = {
            normalize_doi(n.get("notice_doi"))
            for n in notices
            if isinstance(n, dict) and n.get("notice_doi")
        }
        seen_titles = {
            str(n.get("notice_title") or "").strip().lower()
            for n in notices
            if isinstance(n, dict) and n.get("notice_title")
        }
        urls = list(existing.source_urls)
        for det in filtered_errata:
            norm_doi = normalize_doi(det.record.doi) if det.record.doi else ""
            title_key = det.record.title.strip().lower()
            if (norm_doi and norm_doi in seen_dois) or (not norm_doi and title_key in seen_titles):
                continue
            if norm_doi:
                seen_dois.add(norm_doi)
            seen_titles.add(title_key)
            notices.append(
                {
                    "notice_doi": norm_doi or None,
                    "notice_type": "erratum",
                    "notice_label": "Erratum / Corrigendum",
                    "notice_date": str(det.record.year) if det.record.year else None,
                    "source": det.record.source,
                    "notice_title": det.record.title,
                }
            )
            urls.append(det.source_url)

        notices.sort(key=lambda n: (str(n.get("notice_date") or "9999"), str(n.get("notice_doi") or "")))
        n_count = len(notices)
        noun = "notice" if n_count == 1 else "notices"
        updated_flag = existing.model_copy(
            update={
                "summary": (
                    f"Publisher metadata or citing literature records {n_count} formal "
                    f"correction/erratum {noun} for this publication."
                ),
                "evidence": {"notices": notices},
                "source_urls": _dedup_urls(urls),
            }
        )
        out = list(flags)
        out[existing_idx] = updated_flag
        return out

    # No existing Pillar 1 corrigendum flag -> create one cleanly
    notices = []
    seen_dois = set()
    seen_titles = set()
    urls = []
    for det in filtered_errata:
        norm_doi = normalize_doi(det.record.doi) if det.record.doi else ""
        title_key = det.record.title.strip().lower()
        if (norm_doi and norm_doi in seen_dois) or (not norm_doi and title_key in seen_titles):
            continue
        if norm_doi:
            seen_dois.add(norm_doi)
        seen_titles.add(title_key)
        notices.append(
            {
                "notice_doi": norm_doi or None,
                "notice_type": "erratum",
                "notice_label": "Erratum / Corrigendum",
                "notice_date": str(det.record.year) if det.record.year else None,
                "source": det.record.source,
                "notice_title": det.record.title,
            }
        )
        urls.append(det.source_url)
    notices.sort(key=lambda n: (str(n.get("notice_date") or "9999"), str(n.get("notice_doi") or "")))
    urls.extend([paper_doi_url, crossref_public_url])
    n_count = len(notices)
    noun = "notice" if n_count == 1 else "notices"
    new_flag = AuditFlag(
        code="FORMAL_CORRIGENDUM_ERRATUM",
        pillar="Retraction & Correction",
        severity="MEDIUM",
        epistemic_tier="Official Retraction / Publisher Notice",
        title="Formal publisher corrigendum or erratum",
        summary=(
            f"Verified citing literature records {n_count} formal erratum or corrigendum {noun} "
            f"linked to this publication."
        ),
        recommended_change=(
            "Consult the published erratum or corrigendum alongside the original article before "
            "citing affected tables, equations, or empirical estimates."
        ),
        evidence={"notices": notices},
        source_urls=_dedup_urls(urls),
    )
    return [*flags, new_flag]
