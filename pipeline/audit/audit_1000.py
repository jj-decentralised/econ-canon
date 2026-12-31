"""CLI entrypoint for Milestone M2A: All-1,000-Paper Integrity, Reference, Retraction & Critique Audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

from pydantic import TypeAdapter

from bibtex import generate_bibtex
from breakdown import build_study_breakdown
from critiques import build_pillar3_flags, run_pillar3_discovery
from crossref_audit import (
    audit_pillars_1_and_2,
    fetch_all_crossref_works,
    merge_citing_errata_into_pillar1,
)
from http_cache import AuditCache, PoliteHttpClient, utc_now_iso
from models import AuditManifest, AuditRecord, RawCorpusPaper
from pillars_45 import evaluate_pillars_4_and_5
from retraction_watch import download_or_load_retraction_watch
from status import compute_audit_status, compute_highest_severity, sort_flags

PIPELINE_VERSION = "1.0.0"

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = DEFAULT_REPO_ROOT / "data" / "intermediate" / "corpus_1000.json"
DEFAULT_RW_CSV_PATH = DEFAULT_REPO_ROOT / "data" / "raw" / "audit" / "retraction_watch.csv"
DEFAULT_CACHE_PATH = DEFAULT_REPO_ROOT / "data" / "raw" / "audit" / "audit_cache.sqlite"
DEFAULT_OUTPUT_PATH = DEFAULT_REPO_ROOT / "data" / "intermediate" / "audit_1000.json"
DEFAULT_MANIFEST_PATH = DEFAULT_REPO_ROOT / "data" / "intermediate" / "audit_manifest.json"

logger = logging.getLogger("econ_audit")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_corpus(corpus_path: Path) -> tuple[list[RawCorpusPaper], str]:
    """Load and strictly validate corpus_1000.json without mutating it."""
    raw_bytes = corpus_path.read_bytes()
    corpus_sha256 = _sha256_bytes(raw_bytes)
    adapter = TypeAdapter(list[RawCorpusPaper])
    papers = adapter.validate_json(raw_bytes)
    papers.sort(key=lambda p: p.rank)
    return papers, corpus_sha256


def run_audit_pipeline(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    rw_csv_path: Path = DEFAULT_RW_CSV_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    offline: bool = False,
    refresh_rw: bool = False,
    audited_at_override: str | None = None,
    disable_rate_limit: bool = False,
    progress_log_path: Path | None = None,
) -> tuple[list[AuditRecord], AuditManifest]:
    """Execute the full M2A Pillars 1-5 audit pipeline and write audit_1000.json & audit_manifest.json."""
    t0 = time.monotonic()
    run_started_at = utc_now_iso()

    def _log_progress(msg: str) -> None:
        logger.info(msg)
        if progress_log_path is not None:
            ts = utc_now_iso()
            with progress_log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"- `{ts}`: {msg}\n")

    papers, corpus_sha256 = load_corpus(corpus_path)
    if len(papers) != 1000:
        raise ValueError(f"Expected exactly 1,000 corpus papers, got {len(papers)}")
    _log_progress(
        f"Loaded {len(papers)} corpus papers (SHA-256 `{corpus_sha256}`, offline={offline})."
    )

    cache = AuditCache(cache_path)
    client = PoliteHttpClient(
        cache=cache,
        offline=offline,
        disable_rate_limit=disable_rate_limit,
    )

    try:
        # Step 1: Retraction Watch CSV index
        rw_index, rw_prov = download_or_load_retraction_watch(
            csv_path=rw_csv_path,
            cache=cache,
            offline=offline,
            refresh=refresh_rw,
        )
        _log_progress(
            f"Retraction Watch ready: {rw_prov.total_rows:,} rows, "
            f"{rw_prov.unique_original_dois:,} unique DOIs "
            f"(active_retraction={len(rw_index.active_retraction):,}, "
            f"active_eoc={len(rw_index.active_eoc):,}, "
            f"correction_only={len(rw_index.correction_only):,}, "
            f"reinstated={len(rw_index.reinstated):,})."
        )

        # Step 2: Crossref single-DOI fetch (polite-single, max_workers=2, 5.5 req/s)
        # MUST finish BEFORE Pillar 3 Crossref search (polite-array) starts!
        _log_progress("Starting Pillar 1-2 Crossref /works/{doi} fetch for 1,000 papers...")
        crossref_works = fetch_all_crossref_works(
            papers=papers,
            client=client,
            max_workers=2,
            progress_cb=lambda done, tot: _log_progress(
                f"Crossref /works/{{doi}} progress: {done}/{tot} papers"
            ),
        )

        # Step 3: Pillar 3 critique discovery (Stage 0 -> Stage 1 -> pipelined Stage 2 + Stage 3)
        _log_progress("Starting Pillar 3 4-stage critique discovery across 1,000 papers...")
        critiques_by_doi = run_pillar3_discovery(
            papers=papers,
            client=client,
            crossref_workers=1,
            openalex_workers=5,
            progress_cb=lambda done, tot: _log_progress(
                f"Pillar 3 Crossref search progress: {done}/{tot} papers"
            ),
        )

        # Deterministic audited_at derived from SQLite cache timestamps for bit-identical replay
        audited_at = audited_at_override or cache.get_latest_timestamp() or utc_now_iso()

        # Step 4: Deterministic assembly across all 1,000 papers in ascending rank order
        records: list[AuditRecord] = []
        explicit_data_era_count = 0
        bibtex_article_count = 0
        bibtex_techreport_count = 0

        for paper in papers:
            breakdown, core_claim_short, clean_abs, _, has_explicit_era = build_study_breakdown(
                paper
            )
            if has_explicit_era:
                explicit_data_era_count += 1

            cr_msg = crossref_works.get(paper.doi, {})
            reference_audit, p12_flags = audit_pillars_1_and_2(paper, cr_msg, rw_index)

            critique_details = critiques_by_doi.get(paper.doi, [])
            p3_flags, erratum_details = build_pillar3_flags(
                paper, critique_details, study_type=breakdown.study_type
            )
            p12_merged = merge_citing_errata_into_pillar1(p12_flags, erratum_details, paper)

            p45_flags = evaluate_pillars_4_and_5(paper, breakdown, clean_abs, critique_details)

            all_flags = sort_flags([*p12_merged, *p3_flags, *p45_flags])
            audit_status = compute_audit_status(all_flags)
            highest_severity = compute_highest_severity(all_flags)
            flag_codes = [f.code for f in all_flags]
            has_retraction = any(f.code == "DIRECT_RETRACTION" for f in all_flags)

            bibtex = generate_bibtex(paper)
            if bibtex.startswith("@techreport{"):
                bibtex_techreport_count += 1
            else:
                bibtex_article_count += 1

            record = AuditRecord(
                rank=paper.rank,
                slug=paper.slug,
                doi=paper.doi,
                paper_id=paper.paper_id,
                study_type=breakdown.study_type,
                core_claim_short=core_claim_short,
                breakdown=breakdown,
                reference_audit=reference_audit,
                published_critiques=[d.record for d in critique_details],
                flags=all_flags,
                audit_status=audit_status,
                flag_count=len(all_flags),
                highest_severity=highest_severity,
                flag_codes=flag_codes,
                has_retraction=has_retraction,
                cites_retracted_count=len(reference_audit.retracted_references),
                critique_count=len(critique_details),
                bibtex=bibtex,
                audited_at=audited_at,
            )
            records.append(record)

        # Serialize audit_1000.json deterministically
        serialized = (
            json.dumps(
                [r.model_dump(mode="json") for r in records],
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
        _atomic_write_bytes(output_path, serialized)
        output_sha256 = _sha256_bytes(serialized)
        output_bytes = len(serialized)

        # Build strict AuditManifest
        status_counts: Counter[str] = Counter(r.audit_status for r in records)
        flag_code_counts: Counter[str] = Counter(f.code for r in records for f in r.flags)
        pillar_counts: Counter[str] = Counter(f.pillar for r in records for f in r.flags)
        severity_counts: Counter[str] = Counter(f.severity for r in records for f in r.flags)
        study_type_counts: Counter[str] = Counter(r.study_type for r in records)
        id_strategy_counts: Counter[str] = Counter(
            r.breakdown.identification_strategy for r in records
        )

        run_completed_at = utc_now_iso()
        duration_seconds = round(time.monotonic() - t0, 2)

        manifest = AuditManifest(
            pipeline_version=PIPELINE_VERSION,
            schema_version="audit_record_v1",
            run_started_at=run_started_at,
            run_completed_at=run_completed_at,
            duration_seconds=duration_seconds,
            input_corpus_file=str(corpus_path),
            input_corpus_sha256=corpus_sha256,
            input_corpus_count=1000,
            retraction_watch=rw_prov,
            providers=client.get_provider_stats(),
            output_file=str(output_path),
            output_sha256=output_sha256,
            output_bytes=output_bytes,
            audited_count=1000,
            audit_status_counts=dict(sorted(status_counts.items())),  # type: ignore[arg-type]
            flag_code_counts=dict(sorted(flag_code_counts.items())),
            pillar_counts=dict(sorted(pillar_counts.items())),
            severity_counts=dict(sorted(severity_counts.items())),  # type: ignore[arg-type]
            study_type_counts=dict(sorted(study_type_counts.items())),  # type: ignore[arg-type]
            identification_strategy_counts=dict(sorted(id_strategy_counts.items())),  # type: ignore[arg-type]
            total_flags_emitted=sum(r.flag_count for r in records),
            papers_with_any_flag=sum(1 for r in records if r.flag_count > 0),
            papers_with_non_info_flag=sum(
                1 for r in records if any(f.severity != "INFO" for f in r.flags)
            ),
            papers_with_retracted_refs=sum(1 for r in records if r.cites_retracted_count > 0),
            papers_with_critiques=sum(1 for r in records if r.critique_count > 0),
            explicit_data_era_count=explicit_data_era_count,
            bibtex_article_count=bibtex_article_count,
            bibtex_techreport_count=bibtex_techreport_count,
        )

        manifest_bytes = (
            json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        _atomic_write_bytes(manifest_path, manifest_bytes)

        _log_progress(
            f"Completed audit of 1,000 papers in {duration_seconds:.1f}s "
            f"(output SHA-256 `{output_sha256}`, total flags={manifest.total_flags_emitted}, "
            f"papers_with_critiques={manifest.papers_with_critiques}, "
            f"papers_with_retracted_refs={manifest.papers_with_retracted_refs})."
        )
        return records, manifest
    finally:
        client.close()
        cache.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="econ-audit",
        description="Milestone M2A: All-1,000-Paper Integrity, Reference, Retraction & Critique Audit Engine",
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--rw-csv", type=Path, default=DEFAULT_RW_CSV_PATH)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Strict offline replay mode: fail immediately if any URL or RW CSV is missing from cache.",
    )
    parser.add_argument(
        "--refresh-rw",
        action="store_true",
        help="Force re-download of Retraction Watch CSV even if local snapshot exists.",
    )
    parser.add_argument(
        "--audited-at",
        type=str,
        default=None,
        help="Optional explicit ISO-8601 UTC audited_at timestamp (YYYY-MM-DDTHH:MM:SSZ).",
    )
    parser.add_argument(
        "--progress-log",
        type=Path,
        default=None,
        help="Optional markdown file to append timestamped progress milestones.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
    run_audit_pipeline(
        corpus_path=args.corpus,
        rw_csv_path=args.rw_csv,
        cache_path=args.cache,
        output_path=args.output,
        manifest_path=args.manifest,
        offline=args.offline,
        refresh_rw=args.refresh_rw,
        audited_at_override=args.audited_at,
        progress_log_path=args.progress_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
