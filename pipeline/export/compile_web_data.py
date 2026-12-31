"""Milestone M2B CLI compiler: cross-links M1+M2A+M3 and compiles web JSON + bulk downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from aggregates import build_audit_summary, build_summary, derive_generated_at
from downloads import atomic_write_bytes, canonical_json_bytes, write_download_bundles
from linker import link_corpus_audit_replications
from models import (
    PIPELINE_VERSION,
    EvolutionData,
    GeneratedArtifactEntry,
    GeneratedCounts,
    GeneratedManifest,
)
from validate_schemas import (
    CANONICAL_DOWNLOAD_FILES,
    CANONICAL_GENERATED_TOP_FILES,
    load_strict_json,
    validate_all_outputs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SOURCE_URLS: dict[str, str] = {
    "bis_bulk": "https://data.bis.org/static/bulk",
    "crossref": "https://api.crossref.org/works",
    "fred": "https://fred.stlouisfed.org/graph/fredgraph.csv",
    "ideas_repec": "https://ideas.repec.org/top/top.item.nbcites.html",
    "imf_datamapper": "https://www.imf.org/external/datamapper/api/v1",
    "jst_macrohistory": "https://www.macrohistory.net/database/",
    "ken_french": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
    "openalex": "https://api.openalex.org/works",
    "opencitations": "https://opencitations.net/index/api/v2",
    "owid": "https://ourworldindata.org/grapher",
    "retraction_watch": "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv",
    "semantic_scholar": "https://api.semanticscholar.org/graph/v1",
    "shiller": "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv",
    "world_bank": "https://api.worldbank.org/v2",
}


def _resolve_evolution_path(generated_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    local_candidate = generated_dir / "evolution.json"
    if local_candidate.is_file():
        return local_candidate
    return REPO_ROOT / "data" / "generated" / "evolution.json"


def _build_source_urls(audit_manifest: dict[str, Any]) -> dict[str, str]:
    urls = dict(DEFAULT_SOURCE_URLS)
    rw_url = (audit_manifest.get("retraction_watch") or {}).get("source_url")
    if isinstance(rw_url, str) and rw_url.startswith("https://"):
        urls["retraction_watch"] = rw_url
    return dict(sorted(urls.items()))


def _prune_stale_files(
    directory: Path,
    allowed_names: frozenset[str],
    *,
    only_json_or_tmp: bool = False,
) -> None:
    """Safely remove stale/partial files from an output directory (NEVER touches evolution.json)."""
    if not directory.is_dir():
        return
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        if name == "evolution.json" or name in allowed_names:
            continue
        if only_json_or_tmp and not (name.endswith(".json") or name.endswith(".tmp")):
            continue
        entry.unlink()


def compile_all(
    intermediate_dir: Path,
    generated_dir: Path,
    downloads_dir: Path,
    evolution_path: Path | None = None,
    generated_at_override: str | None = None,
) -> dict[str, Any]:
    """Read frozen M1+M2A+M3 inputs, emit all M2B web/download artifacts, and validate."""
    evo_file = _resolve_evolution_path(generated_dir, evolution_path)
    if not evo_file.is_file():
        raise FileNotFoundError(f"Read-only evolution.json not found at {evo_file}")

    # 1. Read frozen upstream inputs (strictly read-only!)
    raw_corpus = load_strict_json(intermediate_dir / "corpus_1000.json")
    corpus_manifest = load_strict_json(intermediate_dir / "corpus_manifest.json")
    raw_audit = load_strict_json(intermediate_dir / "audit_1000.json")
    audit_manifest = load_strict_json(intermediate_dir / "audit_manifest.json")
    raw_replications = load_strict_json(intermediate_dir / "replications_70.json")
    replications_manifest = load_strict_json(intermediate_dir / "replications_manifest.json")

    evo_raw_bytes = evo_file.read_bytes()
    evo_parsed = load_strict_json(evo_file)
    evolution = EvolutionData.model_validate(evo_parsed)

    # 2. Purely functional 3-way join + Pillar 6 + REGIME_EXTRAPOLATION_FALLACY + AuditStatus
    studies_index, dossiers, rep_summaries, rep_details = link_corpus_audit_replications(
        raw_corpus=raw_corpus,
        raw_audit=raw_audit,
        raw_replications=raw_replications,
    )

    # 3. Deterministic timestamp & algorithmic aggregates
    generated_at = derive_generated_at(
        corpus_manifest=corpus_manifest,
        audit_manifest=audit_manifest,
        replications_manifest=replications_manifest,
        evolution_data=evo_parsed,
        override=generated_at_override,
    )
    summary = build_summary(
        studies=studies_index,
        replications=rep_summaries,
        replication_details=rep_details,
        corpus_manifest=corpus_manifest,
        audit_manifest=audit_manifest,
        replications_manifest=replications_manifest,
        generated_at=generated_at,
    )
    audit_summary = build_audit_summary(
        dossiers=dossiers,
        generated_at=generated_at,
    )

    # 4. Write all generated JSON outputs atomically & record exact SHA-256 + byte sizes
    generated_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = generated_dir / "studies-shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    reps_dir = generated_dir / "replications"
    reps_dir.mkdir(parents=True, exist_ok=True)

    artifact_entries: list[GeneratedArtifactEntry] = []

    def _emit_generated(rel_path: str, payload: Any, record_count: int) -> None:
        size_bytes, digest = atomic_write_bytes(
            generated_dir / rel_path,
            canonical_json_bytes(payload),
        )
        artifact_entries.append(
            GeneratedArtifactEntry(
                path=rel_path,
                size_bytes=size_bytes,
                sha256=digest,
                record_count=record_count,
            )
        )

    # Record read-only evolution.json without EVER writing or touching it
    artifact_entries.append(
        GeneratedArtifactEntry(
            path="evolution.json",
            size_bytes=len(evo_raw_bytes),
            sha256=hashlib.sha256(evo_raw_bytes).hexdigest(),
            record_count=len(evolution.regimes),
        )
    )

    _emit_generated("summary.json", summary.model_dump(mode="python"), 1)
    _emit_generated(
        "studies-index.json",
        [s.model_dump(mode="python") for s in studies_index],
        len(studies_index),
    )
    _emit_generated(
        "audit-summary.json",
        audit_summary.model_dump(mode="python"),
        audit_summary.total_flags_emitted,
    )
    _emit_generated(
        "replications-index.json",
        [r.model_dump(mode="python") for r in rep_summaries],
        len(rep_summaries),
    )

    # Partition 1,000 dossiers into 10 shards of 100 keyed by slug
    shard_maps: list[dict[str, dict[str, Any]]] = [{} for _ in range(10)]
    for dossier in dossiers:
        shard_maps[dossier.shard][dossier.slug] = dossier.model_dump(mode="python")
    for shard_id, shard_map in enumerate(shard_maps):
        _emit_generated(f"studies-shards/shard-{shard_id}.json", shard_map, len(shard_map))

    # Emit all 70 linked & ISO-year-normalized replication detail files
    for detail in rep_details:
        _emit_generated(
            f"replications/{detail.slug}.json",
            detail.model_dump(mode="python"),
            1,
        )

    artifact_entries.sort(key=lambda e: e.path)

    gen_manifest = GeneratedManifest(
        generated_at=generated_at,
        pipeline_version=PIPELINE_VERSION,
        counts=GeneratedCounts(
            corpus_papers=len(studies_index),
            study_shards=len(shard_maps),
            flagged_papers=audit_summary.total_flagged,
            audit_flags_total=audit_summary.total_flags_emitted,
            replications=len(rep_summaries),
            evolution_regimes=len(evolution.regimes),
        ),
        source_urls=_build_source_urls(audit_manifest),
        artifacts=artifact_entries,
    )
    atomic_write_bytes(
        generated_dir / "manifest.json",
        canonical_json_bytes(gen_manifest.model_dump(mode="python")),
    )

    # 5. Write all 6 bulk downloads + public/data/downloads/manifest.json
    write_download_bundles(
        downloads_dir=downloads_dir,
        studies=studies_index,
        dossiers=dossiers,
        replications=rep_summaries,
        generated_at=generated_at,
    )

    # 6. Prune stale/partial files safely (NEVER touches evolution.json)
    _prune_stale_files(
        shards_dir,
        frozenset(f"shard-{i}.json" for i in range(len(shard_maps))),
    )
    _prune_stale_files(
        reps_dir,
        frozenset(f"{detail.slug}.json" for detail in rep_details),
    )
    _prune_stale_files(
        generated_dir,
        CANONICAL_GENERATED_TOP_FILES,
        only_json_or_tmp=True,
    )
    _prune_stale_files(
        downloads_dir,
        CANONICAL_DOWNLOAD_FILES,
    )

    # 7. Post-write full validation gate
    stats = validate_all_outputs(
        generated_dir=generated_dir,
        downloads_dir=downloads_dir,
        evolution_path=evo_file,
    )
    return {
        "status": "ok",
        "generated_at": generated_at,
        **stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Milestone M2B offline cross-link, Pillar 6 & web/download bundle compiler."
    )
    parser.add_argument(
        "--intermediate-dir",
        type=Path,
        default=REPO_ROOT / "data" / "intermediate",
        help="Path to frozen data/intermediate directory.",
    )
    parser.add_argument(
        "--generated-dir",
        type=Path,
        default=REPO_ROOT / "data" / "generated",
        help="Path to output data/generated directory.",
    )
    parser.add_argument(
        "--downloads-dir",
        type=Path,
        default=REPO_ROOT / "public" / "data" / "downloads",
        help="Path to output public/data/downloads directory.",
    )
    parser.add_argument(
        "--evolution-path",
        type=Path,
        default=None,
        help="Optional explicit read-only path to evolution.json.",
    )
    parser.add_argument(
        "--generated-at",
        type=str,
        default=None,
        help="Optional ISO-8601 UTC override for generated_at (defaults to deterministic max of upstream manifests).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing generated & download artifacts without writing files.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        evo_file = _resolve_evolution_path(args.generated_dir, args.evolution_path)
        stats = validate_all_outputs(
            generated_dir=args.generated_dir,
            downloads_dir=args.downloads_dir,
            evolution_path=evo_file,
        )
        print(json.dumps({"status": "verified", **stats}, indent=2))
        return 0

    result = compile_all(
        intermediate_dir=args.intermediate_dir,
        generated_dir=args.generated_dir,
        downloads_dir=args.downloads_dir,
        evolution_path=args.evolution_path,
        generated_at_override=args.generated_at,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
