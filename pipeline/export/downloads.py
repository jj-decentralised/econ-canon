"""Bulk CSV & JSON download bundle writers and DownloadManifest generator."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from models import (
    PIPELINE_VERSION,
    AuditFlagFlatRow,
    DownloadFileEntry,
    DownloadFormat,
    DownloadManifest,
    ReplicationSummary,
    StudyDossier,
    StudyIndexItem,
)

CORPUS_CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "shard",
    "slug",
    "doi",
    "title",
    "authors_short",
    "year",
    "decade",
    "journal",
    "field",
    "citations_openalex",
    "citation_velocity",
    "study_type",
    "core_claim_short",
    "audit_status",
    "flag_count",
    "highest_severity",
    "flag_codes",
    "has_retraction",
    "cites_retracted_count",
    "critique_count",
    "replication_slug",
    "replication_verdict",
)

AUDIT_FLAGS_CSV_COLUMNS: tuple[str, ...] = (
    "paper_rank",
    "paper_slug",
    "paper_doi",
    "paper_title",
    "authors_short",
    "year",
    "field",
    "audit_status",
    "code",
    "pillar",
    "severity",
    "epistemic_tier",
    "title",
    "summary",
    "recommended_change",
    "evidence_json",
    "source_urls",
)

REPLICATIONS_CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "slug",
    "title",
    "paper_title",
    "paper_authors",
    "paper_year",
    "paper_doi",
    "paper_slug",
    "theme",
    "replication_scope",
    "providers",
    "series_ids",
    "original_window",
    "modern_window",
    "metric_name",
    "metric_unit",
    "original_estimate",
    "modern_estimate",
    "delta_abs",
    "delta_pct",
    "p_value_modern",
    "verdict",
    "verdict_rationale",
    "headline_takeaway",
    "data_as_of",
)


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize to canonical UTF-8 JSON rejecting NaN/Infinity with trailing newline."""
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return text.encode("utf-8")


def atomic_write_bytes(path: Path, data: bytes) -> tuple[int, str]:
    """Atomically write UTF-8 bytes with 0o644 permissions and return (size_bytes, sha256)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return len(data), hashlib.sha256(data).hexdigest()


def _csv_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _render_csv_bytes(columns: Sequence[str], rows: Sequence[dict[str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=list(columns),
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def build_audit_flag_flat_rows(dossiers: Sequence[StudyDossier]) -> list[AuditFlagFlatRow]:
    """Flatten all emitted AuditFlags across all 1,000 dossiers sorted by (paper_rank, flag_index)."""
    rows: list[AuditFlagFlatRow] = []
    for dossier in sorted(dossiers, key=lambda d: d.rank):
        for flag in dossier.flags:
            rows.append(
                AuditFlagFlatRow(
                    paper_rank=dossier.rank,
                    paper_slug=dossier.slug,
                    paper_doi=dossier.doi,
                    paper_title=dossier.title,
                    authors_short=dossier.authors_short,
                    year=dossier.year,
                    field=dossier.field,
                    audit_status=dossier.audit_status,
                    code=flag.code,
                    pillar=flag.pillar,
                    severity=flag.severity,
                    epistemic_tier=flag.epistemic_tier,
                    title=flag.title,
                    summary=flag.summary,
                    recommended_change=flag.recommended_change,
                    evidence=flag.evidence,
                    source_urls=list(flag.source_urls),
                )
            )
    return rows


def render_corpus_csv_bytes(studies: Sequence[StudyIndexItem]) -> bytes:
    """Render RFC-4180 UTF-8 CSV for corpus-1000.csv (all 23 StudyIndexItem columns)."""
    rows: list[dict[str, str]] = []
    for item in studies:
        rows.append(
            {
                "rank": _csv_scalar(item.rank),
                "shard": _csv_scalar(item.shard),
                "slug": item.slug,
                "doi": item.doi,
                "title": item.title,
                "authors_short": item.authors_short,
                "year": _csv_scalar(item.year),
                "decade": item.decade,
                "journal": item.journal,
                "field": item.field,
                "citations_openalex": _csv_scalar(item.citations_openalex),
                "citation_velocity": _csv_scalar(item.citation_velocity),
                "study_type": item.study_type,
                "core_claim_short": item.core_claim_short,
                "audit_status": item.audit_status,
                "flag_count": _csv_scalar(item.flag_count),
                "highest_severity": _csv_scalar(item.highest_severity),
                "flag_codes": ";".join(item.flag_codes),
                "has_retraction": _csv_scalar(item.has_retraction),
                "cites_retracted_count": _csv_scalar(item.cites_retracted_count),
                "critique_count": _csv_scalar(item.critique_count),
                "replication_slug": _csv_scalar(item.replication_slug),
                "replication_verdict": _csv_scalar(item.replication_verdict),
            }
        )
    return _render_csv_bytes(CORPUS_CSV_COLUMNS, rows)


def render_audit_flags_csv_bytes(flag_rows: Sequence[AuditFlagFlatRow]) -> bytes:
    """Render RFC-4180 UTF-8 CSV for audit-flags.csv (17 flag-grain columns)."""
    rows: list[dict[str, str]] = []
    for row in flag_rows:
        rows.append(
            {
                "paper_rank": _csv_scalar(row.paper_rank),
                "paper_slug": row.paper_slug,
                "paper_doi": row.paper_doi,
                "paper_title": row.paper_title,
                "authors_short": row.authors_short,
                "year": _csv_scalar(row.year),
                "field": row.field,
                "audit_status": row.audit_status,
                "code": row.code,
                "pillar": row.pillar,
                "severity": row.severity,
                "epistemic_tier": row.epistemic_tier,
                "title": row.title,
                "summary": row.summary,
                "recommended_change": row.recommended_change,
                "evidence_json": json.dumps(
                    row.evidence,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                ),
                "source_urls": "; ".join(row.source_urls),
            }
        )
    return _render_csv_bytes(AUDIT_FLAGS_CSV_COLUMNS, rows)


def render_replications_csv_bytes(replications: Sequence[ReplicationSummary]) -> bytes:
    """Render RFC-4180 UTF-8 CSV for replications-70.csv (25 summary columns)."""
    rows: list[dict[str, str]] = []
    for rep in replications:
        rows.append(
            {
                "id": rep.id,
                "slug": rep.slug,
                "title": rep.title,
                "paper_title": rep.paper_title,
                "paper_authors": rep.paper_authors,
                "paper_year": _csv_scalar(rep.paper_year),
                "paper_doi": rep.paper_doi,
                "paper_slug": _csv_scalar(rep.paper_slug),
                "theme": rep.theme,
                "replication_scope": rep.replication_scope,
                "providers": "|".join(rep.providers),
                "series_ids": "|".join(rep.series_ids),
                "original_window": rep.original_window,
                "modern_window": rep.modern_window,
                "metric_name": rep.metric_name,
                "metric_unit": rep.metric_unit,
                "original_estimate": _csv_scalar(rep.original_estimate),
                "modern_estimate": _csv_scalar(rep.modern_estimate),
                "delta_abs": _csv_scalar(rep.delta_abs),
                "delta_pct": _csv_scalar(rep.delta_pct),
                "p_value_modern": _csv_scalar(rep.p_value_modern),
                "verdict": rep.verdict,
                "verdict_rationale": rep.verdict_rationale,
                "headline_takeaway": rep.headline_takeaway,
                "data_as_of": rep.data_as_of,
            }
        )
    return _render_csv_bytes(REPLICATIONS_CSV_COLUMNS, rows)


def write_download_bundles(
    downloads_dir: Path,
    studies: Sequence[StudyIndexItem],
    dossiers: Sequence[StudyDossier],
    replications: Sequence[ReplicationSummary],
    generated_at: str,
) -> DownloadManifest:
    """Write all 6 bulk download CSV/JSON bundles and public/data/downloads/manifest.json."""
    downloads_dir.mkdir(parents=True, exist_ok=True)
    flag_rows = build_audit_flag_flat_rows(dossiers)

    bundle_specs: list[tuple[str, str, str, DownloadFormat, bytes, int]] = [
        (
            "corpus-1000.json",
            "Top 1,000 Economic Canon Corpus (JSON)",
            "Complete ranked index of 1,000 economic & finance studies with audit statuses and live replication links.",
            "json",
            canonical_json_bytes([s.model_dump(mode="python") for s in studies]),
            len(studies),
        ),
        (
            "corpus-1000.csv",
            "Top 1,000 Economic Canon Corpus (CSV)",
            "RFC-4180 UTF-8 tabular export of all 1,000 ranked studies across 23 schema columns.",
            "csv",
            render_corpus_csv_bytes(studies),
            len(studies),
        ),
        (
            "audit-flags.json",
            "6-Pillar Audit Flags & Evidence Ledger (JSON)",
            "Flag-grain provenance ledger containing every evidence-backed audit flag across all 1,000 papers.",
            "json",
            canonical_json_bytes([r.model_dump(mode="python") for r in flag_rows]),
            len(flag_rows),
        ),
        (
            "audit-flags.csv",
            "6-Pillar Audit Flags & Evidence Ledger (CSV)",
            "RFC-4180 UTF-8 flag-grain export with serialized JSON evidence payloads and source URLs.",
            "csv",
            render_audit_flags_csv_bytes(flag_rows),
            len(flag_rows),
        ),
        (
            "replications-70.json",
            "70 Flagship Live Empirical Replications (JSON)",
            "Structured summary of all 70 flagship empirical replications linked to corpus anchor papers.",
            "json",
            canonical_json_bytes([r.model_dump(mode="python") for r in replications]),
            len(replications),
        ),
        (
            "replications-70.csv",
            "70 Flagship Live Empirical Replications (CSV)",
            "RFC-4180 UTF-8 tabular export of original vs modern estimates, deltas, p-values, and verdicts across 70 replications.",
            "csv",
            render_replications_csv_bytes(replications),
            len(replications),
        ),
    ]

    entries: list[DownloadFileEntry] = []
    for filename, label, description, fmt, payload, record_count in bundle_specs:
        size_bytes, digest = atomic_write_bytes(downloads_dir / filename, payload)
        entries.append(
            DownloadFileEntry(
                filename=filename,
                path=f"/data/downloads/{filename}",
                label=label,
                description=description,
                format=fmt,
                size_bytes=size_bytes,
                record_count=record_count,
                sha256=digest,
                generated_at=generated_at,
            )
        )

    manifest = DownloadManifest(
        generated_at=generated_at,
        version=PIPELINE_VERSION,
        files=entries,
    )
    atomic_write_bytes(
        downloads_dir / "manifest.json",
        canonical_json_bytes(manifest.model_dump(mode="python")),
    )
    return manifest
