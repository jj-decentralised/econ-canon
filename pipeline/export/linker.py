"""Purely functional 3-way join (M1 + M2A + M3), Pillar 6 emission, and AuditStatus computation."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from models import (
    PILLAR_ORDER,
    SEVERITY_ORDER,
    SHORT_YEAR_RE,
    URL_RE,
    AuditFlag,
    AuditRecord,
    AuditStatus,
    FlagSeverity,
    RawCorpusPaper,
    ReplicationDetail,
    ReplicationSummary,
    ReplicationVerdict,
    StudyCitations,
    StudyDossier,
    StudyIndexItem,
)

RETRACTED_OR_ERROR_CODES: frozenset[str] = frozenset(
    {
        "DIRECT_RETRACTION",
        "DOCUMENTED_DATA_CODING_ERROR",
    }
)

CHANGES_NEEDED_CODES: frozenset[str] = frozenset(
    {
        "EXPRESSION_OF_CONCERN",
        "FORMAL_CORRIGENDUM_ERRATUM",
        "CITES_RETRACTED_WORK",
        "CONTESTED_REPLICATION_RECORD",
    }
)

CHANGES_NEEDED_VERDICTS: frozenset[ReplicationVerdict] = frozenset(
    {
        "Refuted / Reversed",
        "Data Revised / Method Contested",
    }
)

REGIME_EXTRAPOLATION_VERDICTS: frozenset[ReplicationVerdict] = frozenset(
    {
        "Regime Shifted / Evolved",
        "Refuted / Reversed",
    }
)

METHOD_RISK_PILLARS: frozenset[str] = frozenset(
    {
        "Statistical & Econometric Risk",
        "Causal Inference & Logical Fallacy Risk",
    }
)

PILLAR6_VERDICT_SPEC: dict[ReplicationVerdict, tuple[str, FlagSeverity, str, str]] = {
    "Confirmed": (
        "LIVE_REPLICATED_CONFIRMED",
        "INFO",
        "Live replication outcome: Confirmed",
        "No empirical revision required; continue monitoring modern public releases as new observations arrive.",
    ),
    "Partially Confirmed / Attenuated": (
        "LIVE_REPLICATED_PARTIAL",
        "INFO",
        "Live replication outcome: Partially Confirmed / Attenuated",
        "Report attenuated modern effect magnitudes alongside original estimates when applying this relationship today.",
    ),
    "Regime Shifted / Evolved": (
        "LIVE_REPLICATED_REGIME_SHIFTED",
        "MEDIUM",
        "Live replication outcome: Regime Shifted / Evolved",
        "Condition empirical parameters on macroeconomic regime and re-estimate on post-2008 / 2020s public data.",
    ),
    "Refuted / Reversed": (
        "LIVE_REPLICATED_REFUTED",
        "HIGH",
        "Live replication outcome: Refuted / Reversed",
        "Do not rely on the original universal law out of sample; modern public data reverses or nullifies the headline effect.",
    ),
    "Data Revised / Method Contested": (
        "LIVE_REPLICATED_DATA_REVISED",
        "HIGH",
        "Live replication outcome: Data Revised / Method Contested",
        "Replace superseded historical estimates with revised official series and corrected weighting methodology.",
    ),
}

REPLICATION_SUMMARY_FIELDS: tuple[str, ...] = tuple(ReplicationSummary.model_fields.keys())
STUDY_INDEX_FIELDS: tuple[str, ...] = tuple(StudyIndexItem.model_fields.keys())


def normalize_doi(doi: str) -> str:
    """Normalize a DOI string to trimmed lowercase."""
    return doi.strip().lower()


def sanitize_repec_handle(handle: str | None) -> str | None:
    """Suppress RePEc handles containing ':c:' or '/c/' software/issue-C tokens to None."""
    if handle is None or not handle.strip():
        return None
    lower = handle.lower()
    if ":c:" in lower or "/c/" in lower:
        return None
    return handle


def normalize_iso_year_string(date_str: str) -> str:
    """Zero-pad positive 1-3 digit integer year strings (e.g., Year 1 CE '1' -> '0001')."""
    stripped = date_str.strip()
    if SHORT_YEAR_RE.fullmatch(stripped) and int(stripped) > 0:
        return stripped.zfill(4)
    return stripped


def _clamp_sentence(text: str, max_len: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip(" ,;:-") + "..."


def _dedupe_source_urls(rep: ReplicationDetail, paper_doi: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for ds in rep.data_sources:
        url = ds.url.strip()
        if URL_RE.fullmatch(url) and url not in seen:
            seen.add(url)
            urls.append(url)
    if not urls:
        urls.append(f"https://doi.org/{paper_doi}")
    return urls


def normalize_replication_record(raw_rep: dict[str, Any], paper_slug: str) -> ReplicationDetail:
    """Project a frozen M3 replication dict with non-null paper_slug and 4-digit ISO years."""
    payload = deepcopy(raw_rep)
    payload["paper_slug"] = paper_slug
    for ds in payload.get("data_sources", []):
        if isinstance(ds.get("start_date"), str):
            ds["start_date"] = normalize_iso_year_string(ds["start_date"])
        if isinstance(ds.get("end_date"), str):
            ds["end_date"] = normalize_iso_year_string(ds["end_date"])
    return ReplicationDetail.model_validate(payload)


def project_replication_summary(detail: ReplicationDetail) -> ReplicationSummary:
    """Extract the exact 26-key ReplicationSummary from a validated ReplicationDetail."""
    dumped = detail.model_dump(mode="python")
    summary_data = {field: dumped[field] for field in REPLICATION_SUMMARY_FIELDS}
    return ReplicationSummary.model_validate(summary_data)


def build_pillar6_flag(rep: ReplicationDetail, paper_doi: str) -> AuditFlag:
    """Construct the canonical Pillar 6 LIVE_REPLICATED_* AuditFlag for a linked study."""
    code, severity, title, recommended_change = PILLAR6_VERDICT_SPEC[rep.verdict]
    summary = _clamp_sentence(
        f"{rep.id} ({rep.original_window} vs {rep.modern_window}): {rep.verdict_rationale}",
        600,
    )
    evidence: dict[str, Any] = {
        "replication_id": rep.id,
        "replication_slug": rep.slug,
        "verdict": rep.verdict,
        "metric_name": rep.metric_name,
        "metric_unit": rep.metric_unit,
        "original_window": rep.original_window,
        "modern_window": rep.modern_window,
        "original_estimate": rep.original_estimate,
        "modern_estimate": rep.modern_estimate,
        "delta_abs": rep.delta_abs,
        "delta_pct": rep.delta_pct,
        "p_value_modern": rep.p_value_modern,
        "providers": list(rep.providers),
        "series_ids": list(rep.series_ids),
        "data_as_of": rep.data_as_of,
    }
    return AuditFlag(
        code=code,
        pillar="Live Replication Outcome",
        severity=severity,
        epistemic_tier="Live Empirical Replication Divergence",
        title=title,
        summary=summary,
        recommended_change=recommended_change,
        evidence=evidence,
        source_urls=_dedupe_source_urls(rep, paper_doi),
    )


def build_regime_extrapolation_flag(rep: ReplicationDetail, paper_doi: str) -> AuditFlag:
    """Construct Pillar 5 REGIME_EXTRAPOLATION_FALLACY when modern data diverges or reverses."""
    sb = rep.statistics.structural_break_test
    summary = _clamp_sentence(
        (
            f"Out-of-sample replication {rep.id} ({rep.modern_window}) yields verdict "
            f"'{rep.verdict}' ({rep.metric_name}: {rep.original_estimate} vs "
            f"{rep.modern_estimate} {rep.metric_unit}), diverging from the original "
            f"{rep.original_window} macroeconomic regime."
        ),
        600,
    )
    evidence: dict[str, Any] = {
        "replication_id": rep.id,
        "replication_slug": rep.slug,
        "verdict": rep.verdict,
        "metric_name": rep.metric_name,
        "metric_unit": rep.metric_unit,
        "original_window": rep.original_window,
        "modern_window": rep.modern_window,
        "original_estimate": rep.original_estimate,
        "modern_estimate": rep.modern_estimate,
        "delta_abs": rep.delta_abs,
        "delta_pct": rep.delta_pct,
        "p_value_modern": rep.p_value_modern,
        "structural_break_test": sb.test_name,
        "structural_break_statistic": sb.statistic,
        "structural_break_p_value": sb.p_value,
        "break_year": sb.break_year,
        "providers": list(rep.providers),
        "series_ids": list(rep.series_ids),
        "data_as_of": rep.data_as_of,
    }
    return AuditFlag(
        code="REGIME_EXTRAPOLATION_FALLACY",
        pillar="Causal Inference & Logical Fallacy Risk",
        severity="MEDIUM",
        epistemic_tier="Live Empirical Replication Divergence",
        title="Regime extrapolation divergence in modern macroeconomic data",
        summary=summary,
        recommended_change=(
            "Qualify historical conclusions by macroeconomic regime and re-estimate "
            "structural parameters on modern post-2008 / 2020s public data."
        ),
        evidence=evidence,
        source_urls=_dedupe_source_urls(rep, paper_doi),
    )


def sort_flags(flags: Sequence[AuditFlag]) -> list[AuditFlag]:
    """Deterministically sort flags by descending severity, pillar order, and flag code."""
    seen_codes: set[str] = set()
    for flag in flags:
        if flag.code in seen_codes:
            raise ValueError(f"Duplicate flag code on single study: {flag.code!r}")
        seen_codes.add(flag.code)
    return sorted(
        flags,
        key=lambda f: (-SEVERITY_ORDER[f.severity], PILLAR_ORDER[f.pillar], f.code),
    )


def compute_highest_severity(flags: Sequence[AuditFlag]) -> FlagSeverity | None:
    """Return the highest severity among emitted flags, or None when no flags exist."""
    if not flags:
        return None
    return max((f.severity for f in flags), key=lambda s: SEVERITY_ORDER[s])


def compute_final_audit_status(
    flags: Sequence[AuditFlag],
    replication_verdict: ReplicationVerdict | None,
) -> AuditStatus:
    """Assign deterministic composite AuditStatus following exact PROJECT.md precedence."""
    codes = {f.code for f in flags}
    if codes & RETRACTED_OR_ERROR_CODES:
        return "Retracted / Major Data Error"
    if (codes & CHANGES_NEEDED_CODES) or (replication_verdict in CHANGES_NEEDED_VERDICTS):
        return "Changes Needed / Contested"
    non_info_method_or_debate = sum(
        1
        for f in flags
        if f.severity != "INFO"
        and (f.pillar in METHOD_RISK_PILLARS or f.code == "PUBLISHED_COMMENT_REPLY_DEBATE")
    )
    if replication_verdict == "Regime Shifted / Evolved" or non_info_method_or_debate >= 2:
        return "Regime Shifted / Method Flags"
    return "Verified / Low Risk"


def project_study_index_item(dossier: StudyDossier) -> StudyIndexItem:
    """Extract the exact 23-key StudyIndexItem from a validated StudyDossier."""
    dumped = dossier.model_dump(mode="python")
    index_data = {field: dumped[field] for field in STUDY_INDEX_FIELDS}
    return StudyIndexItem.model_validate(index_data)


def link_corpus_audit_replications(
    raw_corpus: Sequence[dict[str, Any]],
    raw_audit: Sequence[dict[str, Any]],
    raw_replications: Sequence[dict[str, Any]],
) -> tuple[
    list[StudyIndexItem],
    list[StudyDossier],
    list[ReplicationSummary],
    list[ReplicationDetail],
]:
    """Perform strict lossless 3-way join across M1 corpus, M2A audit, and M3 replications."""
    corpus_records = [RawCorpusPaper.model_validate(item) for item in raw_corpus]
    audit_records = [AuditRecord.model_validate(item) for item in raw_audit]

    if len(corpus_records) != len(audit_records):
        raise ValueError(
            f"Corpus/Audit cardinality mismatch: {len(corpus_records)} != {len(audit_records)}"
        )
    if len(corpus_records) == 0:
        raise ValueError("Corpus cannot be empty")

    # Enforce uniqueness of rank, slug, normalized DOI, and paper_id before canonical sorting
    seen_corpus_ranks: set[int] = set()
    seen_corpus_slugs: set[str] = set()
    seen_corpus_dois: set[str] = set()
    seen_corpus_pids: set[str] = set()
    for c_rec in corpus_records:
        if c_rec.rank in seen_corpus_ranks:
            raise ValueError(f"Duplicate corpus rank: {c_rec.rank}")
        seen_corpus_ranks.add(c_rec.rank)
        if c_rec.slug in seen_corpus_slugs:
            raise ValueError(f"Duplicate corpus slug: {c_rec.slug!r}")
        seen_corpus_slugs.add(c_rec.slug)
        norm_doi = normalize_doi(c_rec.doi)
        if norm_doi in seen_corpus_dois:
            raise ValueError(f"Duplicate corpus DOI: {norm_doi!r}")
        seen_corpus_dois.add(norm_doi)
        if c_rec.paper_id in seen_corpus_pids:
            raise ValueError(f"Duplicate corpus paper_id: {c_rec.paper_id!r}")
        seen_corpus_pids.add(c_rec.paper_id)

    seen_audit_ranks: set[int] = set()
    seen_audit_slugs: set[str] = set()
    seen_audit_dois: set[str] = set()
    seen_audit_pids: set[str] = set()
    for a_rec in audit_records:
        if a_rec.rank in seen_audit_ranks:
            raise ValueError(f"Duplicate audit rank: {a_rec.rank}")
        seen_audit_ranks.add(a_rec.rank)
        if a_rec.slug in seen_audit_slugs:
            raise ValueError(f"Duplicate audit slug: {a_rec.slug!r}")
        seen_audit_slugs.add(a_rec.slug)
        norm_doi = normalize_doi(a_rec.doi)
        if norm_doi in seen_audit_dois:
            raise ValueError(f"Duplicate audit DOI: {norm_doi!r}")
        seen_audit_dois.add(norm_doi)
        if a_rec.paper_id in seen_audit_pids:
            raise ValueError(f"Duplicate audit paper_id: {a_rec.paper_id!r}")
        seen_audit_pids.add(a_rec.paper_id)

    # Canonicalize ordering by rank for strict permutation invariance
    corpus_records.sort(key=lambda r: r.rank)
    audit_records.sort(key=lambda r: r.rank)

    # Verify contiguous 1..N ranks and strict 1:1 alignment on (rank, slug, doi, paper_id)
    corpus_by_doi: dict[str, RawCorpusPaper] = {}
    for idx, (c_rec, a_rec) in enumerate(zip(corpus_records, audit_records, strict=True), start=1):
        if c_rec.rank != idx or a_rec.rank != idx:
            raise ValueError(
                f"Non-contiguous rank at position {idx}: corpus={c_rec.rank}, audit={a_rec.rank}"
            )
        if (c_rec.slug, c_rec.doi, c_rec.paper_id) != (a_rec.slug, a_rec.doi, a_rec.paper_id):
            raise ValueError(
                f"Corpus/Audit key mismatch at rank {idx}: "
                f"({c_rec.slug}, {c_rec.doi}, {c_rec.paper_id}) != "
                f"({a_rec.slug}, {a_rec.doi}, {a_rec.paper_id})"
            )
        corpus_by_doi[normalize_doi(c_rec.doi)] = c_rec

    # Link all replications 1:1 onto corpus papers via normalized lowercase paper_doi
    rep_details: list[ReplicationDetail] = []
    rep_by_paper_slug: dict[str, ReplicationDetail] = {}
    seen_rep_ids: set[str] = set()
    seen_rep_slugs: set[str] = set()

    for raw_rep in raw_replications:
        raw_doi = raw_rep.get("paper_doi")
        if not isinstance(raw_doi, str) or not raw_doi.strip():
            raise ValueError(f"Replication missing paper_doi: {raw_rep.get('id')!r}")
        norm_doi = normalize_doi(raw_doi)
        matched_paper = corpus_by_doi.get(norm_doi)
        if matched_paper is None:
            raise ValueError(
                f"Replication {raw_rep.get('id')!r} paper_doi {norm_doi!r} not found in corpus"
            )
        if matched_paper.slug in rep_by_paper_slug:
            existing = rep_by_paper_slug[matched_paper.slug]
            raise ValueError(
                f"Multiple replications linked to corpus paper {matched_paper.slug!r}: "
                f"{existing.id} and {raw_rep.get('id')}"
            )
        detail = normalize_replication_record(raw_rep, paper_slug=matched_paper.slug)
        if detail.id in seen_rep_ids:
            raise ValueError(f"Duplicate replication id: {detail.id!r}")
        if detail.slug in seen_rep_slugs:
            raise ValueError(f"Duplicate replication slug: {detail.slug!r}")
        if (
            matched_paper.flagship_replication_ids
            and detail.id not in matched_paper.flagship_replication_ids
        ):
            raise ValueError(
                f"Corpus paper {matched_paper.slug!r} flagship_replication_ids "
                f"{matched_paper.flagship_replication_ids} disagrees with linked {detail.id}"
            )
        seen_rep_ids.add(detail.id)
        seen_rep_slugs.add(detail.slug)
        rep_by_paper_slug[matched_paper.slug] = detail
        rep_details.append(detail)

    # Canonicalize replication order by ID (REP-01..REP-70) for strict permutation invariance
    rep_details.sort(key=lambda r: r.id)
    rep_summaries: list[ReplicationSummary] = [
        project_replication_summary(detail) for detail in rep_details
    ]

    # Build final 39-key StudyDossier & 23-key StudyIndexItem for all 1,000 studies
    dossiers: list[StudyDossier] = []
    index_items: list[StudyIndexItem] = []

    for c_rec, a_rec in zip(corpus_records, audit_records, strict=True):
        linked_rep = rep_by_paper_slug.get(c_rec.slug)
        merged_flags = list(a_rec.flags)
        replication_slug: str | None = None
        replication_verdict: ReplicationVerdict | None = None

        if linked_rep is not None:
            replication_slug = linked_rep.slug
            replication_verdict = linked_rep.verdict
            merged_flags.append(build_pillar6_flag(linked_rep, c_rec.doi))
            if linked_rep.verdict in REGIME_EXTRAPOLATION_VERDICTS:
                merged_flags.append(build_regime_extrapolation_flag(linked_rep, c_rec.doi))

        sorted_flags = sort_flags(merged_flags)
        flag_codes = [f.code for f in sorted_flags]
        highest_severity = compute_highest_severity(sorted_flags)
        final_status = compute_final_audit_status(sorted_flags, replication_verdict)
        has_retraction = "DIRECT_RETRACTION" in flag_codes

        projected_citations = StudyCitations(
            openalex=c_rec.citations.openalex,
            crossref=c_rec.citations.crossref,
            repec=c_rec.citations.repec,
            fwci=c_rec.citations.fwci,
            percentile=c_rec.citations.percentile,
            counts_by_year=c_rec.citations.counts_by_year,
        )

        dossier = StudyDossier(
            rank=c_rec.rank,
            shard=(c_rec.rank - 1) // 100,
            slug=c_rec.slug,
            doi=c_rec.doi,
            title=c_rec.title,
            authors_short=c_rec.authors_short,
            year=c_rec.year,
            decade=c_rec.decade,
            journal=c_rec.journal,
            field=c_rec.field,
            citations_openalex=c_rec.citations.openalex,
            citation_velocity=c_rec.citations.citation_velocity,
            study_type=a_rec.study_type,
            core_claim_short=a_rec.core_claim_short,
            audit_status=final_status,
            flag_count=len(sorted_flags),
            highest_severity=highest_severity,
            flag_codes=flag_codes,
            has_retraction=has_retraction,
            cites_retracted_count=len(a_rec.reference_audit.retracted_references),
            critique_count=len(a_rec.published_critiques),
            replication_slug=replication_slug,
            replication_verdict=replication_verdict,
            paper_id=c_rec.paper_id,
            nber_wp_id=c_rec.nber_wp_id,
            repec_handle=sanitize_repec_handle(c_rec.repec_handle),
            issn=c_rec.issn,
            repec_journal_if=c_rec.repec_journal_if,
            primary_topic=c_rec.primary_topic,
            authors=c_rec.authors,
            citations=projected_citations,
            open_access=c_rec.open_access,
            abstract=c_rec.abstract,
            breakdown=a_rec.breakdown,
            reference_audit=a_rec.reference_audit,
            published_critiques=a_rec.published_critiques,
            flags=sorted_flags,
            bibtex=a_rec.bibtex,
            audited_at=a_rec.audited_at,
        )
        dossiers.append(dossier)
        index_items.append(project_study_index_item(dossier))

    return index_items, dossiers, rep_summaries, rep_details
