"""Master integration runner, manifest builder, and offline verifier for Milestone M3.

Orchestrates all 70 flagship empirical replications (`REP-01`..`REP-70`), builds the
slim 26-field `replications-index.json`, the 33-field `replications_70.json` intermediate
bundle, the 4-regime macroeconomic `evolution.json` synthesis, and `replications_manifest.json`
with live SHA-256 checksums across all 73 output artifacts.

Usage:
    PYTHONDONTWRITEBYTECODE=1 ECON_CANON_OFFLINE=1 .venv/bin/python -W error -m replications.run_replications
    PYTHONDONTWRITEBYTECODE=1 ECON_CANON_OFFLINE=1 .venv/bin/python -W error -m replications.run_replications --verify-only
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from replications import __version__, build_evolution, config, prefetch, schemas, studies
from replications.providers.cache import (
    RegistryStore,
    atomic_write_text,
    is_offline_mode,
    sha256_bytes,
    utc_now_iso,
)
from replications.schemas import EvolutionData, ReplicationDetail, ReplicationSummary

DEFAULT_GENERATED_DIR: Path = config.REPO_ROOT / "data" / "generated"
DEFAULT_INTERMEDIATE_DIR: Path = config.REPO_ROOT / "data" / "intermediate"
DEFAULT_CORPUS_PATH: Path = DEFAULT_INTERMEDIATE_DIR / "corpus_1000.json"

SCHEMA_VERSION = "replications_manifest_v1"

CANONICAL_VERDICTS: tuple[str, ...] = (
    "Confirmed",
    "Partially Confirmed / Attenuated",
    "Regime Shifted / Evolved",
    "Refuted / Reversed",
    "Data Revised / Method Contested",
)

CANONICAL_PROVIDERS: tuple[str, ...] = (
    "FRED",
    "World Bank",
    "IMF",
    "BIS",
    "OWID",
    "Ken French",
    "Shiller",
    "JST Macrohistory",
)

REQUIRED_PUBLIC_PROVIDERS: frozenset[str] = frozenset(
    {"FRED", "World Bank", "IMF", "BIS", "OWID"}
)

_JSON_NEG_ZERO_RE = re.compile(r":\s*-0(?:\.0+)?(?=[,\s\]}])")


# ---------------------------------------------------------------------------
# Strict JSON Hygiene & Validation Helpers
# ---------------------------------------------------------------------------


def _fail_on_nan_inf(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant forbidden: {token!r}")


def _assert_no_neg_zero(obj: Any, path: str) -> None:
    if isinstance(obj, float):
        if obj == 0.0 and math.copysign(1.0, obj) < 0.0:
            raise ValueError(f"Signed -0.0 float forbidden at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_neg_zero(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_neg_zero(v, f"{path}[{idx}]")


def _check_strict_json_text(raw_text: str, label: str) -> Any:
    if not raw_text.endswith("\n"):
        raise ValueError(f"{label}: expected trailing newline in JSON artifact")
    if _JSON_NEG_ZERO_RE.search(raw_text) is not None:
        raise ValueError(f"{label}: literal -0.0 token detected in JSON text")
    parsed = json.loads(raw_text, parse_constant=_fail_on_nan_inf)
    _assert_no_neg_zero(parsed, label)
    return parsed


def _write_strict_json(target: Path, obj: Any, label: str) -> tuple[str, int]:
    """Serialize `obj` with strict RFC-8259 hygiene, write atomically, return `(sha256, byte_size)`."""
    payload = schemas.dump_strict_json(obj, indent=2) + "\n"
    _check_strict_json_text(payload, label)
    atomic_write_text(target, payload)
    raw_bytes = target.read_bytes()
    return sha256_bytes(raw_bytes), len(raw_bytes)


def _canonical_rep_ids() -> list[str]:
    return sorted(config.STUDY_REGISTRY.keys(), key=lambda rid: int(rid.split("-")[1]))


def _load_details_from_disk(generated_dir: Path) -> list[ReplicationDetail]:
    rep_dir = generated_dir / "replications"
    if not rep_dir.is_dir():
        raise FileNotFoundError(f"Replications directory missing: {rep_dir}")
    details: list[ReplicationDetail] = []
    for rep_id in _canonical_rep_ids():
        slug = config.STUDY_REGISTRY[rep_id].slug
        path = rep_dir / f"{slug}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing replication file for {rep_id}: {path}")
        raw_text = path.read_text(encoding="utf-8")
        _check_strict_json_text(raw_text, path.name)
        details.append(ReplicationDetail.model_validate_json(raw_text))
    return details


def _check_no_stray_tmp_files(*dirs: Path) -> None:
    strays: list[Path] = []
    for directory in dirs:
        if not directory.is_dir():
            continue
        strays.extend(directory.glob("*.tmp"))
        strays.extend(directory.glob(".*.tmp"))
    if strays:
        raise RuntimeError(f"Stray temporary files detected: {[str(p) for p in strays]}")


def _validate_70_studies(
    details: Sequence[ReplicationDetail],
    registry_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate 70-study registry parity, window alignment, provider coverage & cache provenance."""
    expected_ids = _canonical_rep_ids()
    if len(details) != len(expected_ids):
        raise ValueError(f"Expected {len(expected_ids)} replications, got {len(details)}")

    actual_ids = [d.id for d in details]
    if actual_ids != expected_ids:
        raise ValueError(
            f"Replication ordering/completeness mismatch: expected {expected_ids[:3]}..{expected_ids[-1]}, "
            f"got {actual_ids[:3]}..{actual_ids[-1]}"
        )

    by_pair: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {
        (entry["provider"], entry["series_id"]): (key, entry)
        for key, entry in registry_data.items()
    }

    seen_slugs: set[str] = set()
    seen_dois: set[str] = set()
    unique_raw_keys: set[str] = set()
    total_source_records = 0

    theme_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()
    provider_study_counts: Counter[str] = Counter()
    provider_source_record_counts: Counter[str] = Counter()
    direct_scope = 0
    aggregate_scope = 0

    for d in details:
        meta = config.STUDY_REGISTRY[d.id]
        # 11 invariant registry metadata fields
        for field_name in (
            "id",
            "slug",
            "title",
            "paper_title",
            "paper_authors",
            "paper_year",
            "paper_doi",
            "theme",
            "replication_scope",
            "original_claim",
            "scope_caveat",
        ):
            if getattr(d, field_name) != getattr(meta, field_name):
                raise ValueError(
                    f"{d.id}.{field_name} mismatch: detail={getattr(d, field_name)!r} "
                    f"!= registry={getattr(meta, field_name)!r}"
                )

        if d.paper_slug is not None:
            raise ValueError(
                f"{d.id}: paper_slug must remain None in M3 (populated by M2B), got {d.paper_slug!r}"
            )
        if d.original_window != d.statistics.original.window:
            raise ValueError(
                f"{d.id}: original_window {d.original_window!r} != statistics.original.window "
                f"{d.statistics.original.window!r}"
            )
        if d.modern_window != d.statistics.modern.window:
            raise ValueError(
                f"{d.id}: modern_window {d.modern_window!r} != statistics.modern.window "
                f"{d.statistics.modern.window!r}"
            )

        if d.slug in seen_slugs:
            raise ValueError(f"Duplicate replication slug: {d.slug!r}")
        seen_slugs.add(d.slug)
        if d.paper_doi in seen_dois:
            raise ValueError(f"Duplicate paper_doi across replications: {d.paper_doi!r}")
        seen_dois.add(d.paper_doi)

        theme_counts[d.theme] += 1
        verdict_counts[d.verdict] += 1
        if d.replication_scope == "Direct Macro/Financial Replication":
            direct_scope += 1
        else:
            aggregate_scope += 1

        for prov in d.providers:
            provider_study_counts[prov] += 1

        for ds in d.data_sources:
            pair = (ds.provider, ds.series_id)
            if pair not in by_pair:
                raise ValueError(
                    f"{d.id}: DataSourceRecord {pair!r} missing from fetch_registry.json"
                )
            raw_key, reg_entry = by_pair[pair]
            for attr in ("url", "fetched_at", "start_date", "end_date", "observation_count"):
                if getattr(ds, attr) != reg_entry[attr]:
                    raise ValueError(
                        f"{d.id}: provenance drift on {raw_key}.{attr}: "
                        f"{getattr(ds, attr)!r} != {reg_entry[attr]!r}"
                    )
            unique_raw_keys.add(raw_key)
            provider_source_record_counts[ds.provider] += 1
            total_source_records += 1

    missing_public = REQUIRED_PUBLIC_PROVIDERS - set(provider_study_counts.keys())
    if missing_public:
        raise ValueError(f"Missing required public providers: {sorted(missing_public)}")
    missing_all = set(CANONICAL_PROVIDERS) - set(provider_study_counts.keys())
    if missing_all:
        raise ValueError(f"Missing canonical providers across 70 studies: {sorted(missing_all)}")

    return {
        "unique_raw_keys_used": len(unique_raw_keys),
        "total_data_source_records": total_source_records,
        "direct_scope": direct_scope,
        "aggregate_scope": aggregate_scope,
        "theme_counts": {theme: int(theme_counts[theme]) for theme in config.CANONICAL_THEMES},
        "verdict_counts": {v: int(verdict_counts[v]) for v in CANONICAL_VERDICTS},
        "provider_study_counts": {p: int(provider_study_counts[p]) for p in CANONICAL_PROVIDERS},
        "provider_source_record_counts": {
            p: int(provider_source_record_counts[p]) for p in CANONICAL_PROVIDERS
        },
        "data_as_of": max(d.data_as_of for d in details),
    }


def _check_corpus_alignment(
    details: Sequence[ReplicationDetail],
    corpus_path: Path | None,
    evolution: EvolutionData | None,
) -> dict[str, Any]:
    """Read-only M1 corpus alignment summary without mutating corpus_1000.json."""
    rel_corpus = "data/intermediate/corpus_1000.json"
    if corpus_path is None or not Path(corpus_path).is_file():
        return {
            "corpus_path": rel_corpus,
            "corpus_present": False,
            "corpus_sha256": None,
            "exact_doi_matches": 0,
            "featured_paper_slugs_populated": False,
        }

    cpath = Path(corpus_path)
    cbytes = cpath.read_bytes()
    csha = sha256_bytes(cbytes)
    corpus_items = json.loads(cbytes.decode("utf-8"))
    corpus_dois = {
        str(item.get("doi") or "").strip().lower()
        for item in corpus_items
        if isinstance(item, dict) and item.get("doi")
    }
    exact_matches = sum(1 for d in details if d.paper_doi.lower() in corpus_dois)
    featured_populated = bool(
        evolution is not None
        and all(len(reg.featured_paper_slugs) >= 1 for reg in evolution.regimes)
    )
    return {
        "corpus_path": rel_corpus,
        "corpus_present": True,
        "corpus_sha256": csha,
        "exact_doi_matches": exact_matches,
        "featured_paper_slugs_populated": featured_populated,
    }


def _resolve_manifest_artifact_path(
    rel_posix_path: str,
    generated_dir: Path,
    intermediate_dir: Path,
) -> Path:
    if rel_posix_path.startswith("data/generated/"):
        return generated_dir / rel_posix_path[len("data/generated/") :]
    if rel_posix_path.startswith("data/intermediate/"):
        return intermediate_dir / rel_posix_path[len("data/intermediate/") :]
    raise ValueError(f"Unsupported manifest artifact path prefix: {rel_posix_path!r}")


def _verify_evolution_against_details(
    evolution: EvolutionData,
    details: Sequence[ReplicationDetail],
    corpus_path: Path | None,
) -> None:
    rep_by_slug = {d.slug: d for d in details}
    corpus_slugs: set[str] | None = None
    if corpus_path is not None and Path(corpus_path).is_file():
        corpus_items = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        corpus_slugs = {
            str(item["slug"])
            for item in corpus_items
            if isinstance(item, dict) and item.get("slug")
        }

    for reg in evolution.regimes:
        if len(reg.label) > 22:
            raise ValueError(f"Regime {reg.id!r} label > 22 chars: {reg.label!r}")
        for rslug in reg.featured_replication_slugs:
            if rslug not in rep_by_slug:
                raise ValueError(f"Orphaned featured_replication_slug in {reg.id!r}: {rslug!r}")
        if corpus_slugs is not None:
            if not reg.featured_paper_slugs:
                raise ValueError(f"Regime {reg.id!r} has empty featured_paper_slugs")
            for pslug in reg.featured_paper_slugs:
                if pslug not in corpus_slugs:
                    raise ValueError(f"Orphaned featured_paper_slug in {reg.id!r}: {pslug!r}")

    for band in evolution.parallel_bands:
        if band.linked_replication_slug not in rep_by_slug:
            raise ValueError(
                f"ParallelBand {band.id!r} orphaned slug: {band.linked_replication_slug!r}"
            )
        pt_map = {pt.year: pt.value for pt in band.points}
        for c in band.callouts:
            if pt_map.get(c.year) is None or abs(pt_map[c.year] - c.value) > 1e-6:  # type: ignore[operator]
                raise ValueError(
                    f"ParallelBand {band.id!r} callout ({c.year}, {c.value}) not pinned to plotted point"
                )

    for grp in evolution.small_multiples:
        lo, hi = grp.shared_domain
        seen_panel_slugs: set[str] = set()
        for pan in grp.panels:
            if pan.linked_replication_slug not in rep_by_slug:
                raise ValueError(
                    f"SmallMultiplePanel {pan.label!r} orphaned slug: {pan.linked_replication_slug!r}"
                )
            if pan.linked_replication_slug in seen_panel_slugs:
                raise ValueError(
                    f"Duplicate linked_replication_slug {pan.linked_replication_slug!r} in {grp.id!r}"
                )
            seen_panel_slugs.add(pan.linked_replication_slug)
            live_verdict = rep_by_slug[pan.linked_replication_slug].verdict
            if pan.verdict != live_verdict:
                raise ValueError(
                    f"Panel {pan.label!r} verdict {pan.verdict!r} != live verdict {live_verdict!r}"
                )
            finite_vals = [pt.value for pt in pan.points if pt.value is not None]
            if not finite_vals or min(finite_vals) < lo or max(finite_vals) > hi:
                raise ValueError(
                    f"Panel {pan.label!r} breaches shared_domain [{lo}, {hi}] in {grp.id!r}"
                )

    expected_scorecard = build_evolution._build_theme_scorecard(details)
    if [r.model_dump() for r in evolution.theme_scorecard] != [
        r.model_dump() for r in expected_scorecard
    ]:
        raise ValueError("evolution.json theme_scorecard does not reconcile with 70 replications")


def _verify_existing_outputs(
    *,
    generated_dir: Path,
    intermediate_dir: Path,
    corpus_path: Path | None,
    skip_evolution: bool,
    cache_check: dict[str, Any],
    pre_registry_sha: str,
    registry_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Read-only end-to-end verification of all generated artifacts and manifest SHA-256 digests."""
    _check_no_stray_tmp_files(generated_dir, generated_dir / "replications", intermediate_dir)

    details = _load_details_from_disk(generated_dir)
    summary_stats = _validate_70_studies(details, registry_data)

    # Verify replications-index.json (26-field exact parity)
    index_path = generated_dir / "replications-index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing replications-index.json: {index_path}")
    index_raw = index_path.read_text(encoding="utf-8")
    index_parsed = _check_strict_json_text(index_raw, index_path.name)
    if not isinstance(index_parsed, list) or len(index_parsed) != 70:
        raise ValueError("replications-index.json must be a JSON array of length 70")
    summaries = [ReplicationSummary.model_validate(item) for item in index_parsed]
    expected_summaries = [d.to_summary() for d in details]
    if [s.model_dump() for s in summaries] != [s.model_dump() for s in expected_summaries]:
        raise ValueError("replications-index.json drifted from detail.to_summary() parity")

    # Verify replications_70.json (33-field exact parity)
    bundle_path = intermediate_dir / "replications_70.json"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing replications_70.json: {bundle_path}")
    bundle_raw = bundle_path.read_text(encoding="utf-8")
    bundle_parsed = _check_strict_json_text(bundle_raw, bundle_path.name)
    if not isinstance(bundle_parsed, list) or len(bundle_parsed) != 70:
        raise ValueError("replications_70.json must be a JSON array of length 70")
    bundle_details = [ReplicationDetail.model_validate(item) for item in bundle_parsed]
    if [d.model_dump() for d in bundle_details] != [d.model_dump() for d in details]:
        raise ValueError("replications_70.json drifted from per-slug detail JSON files")

    # Verify evolution.json
    evolution: EvolutionData | None = None
    if not skip_evolution:
        evo_path = generated_dir / "evolution.json"
        if not evo_path.is_file():
            raise FileNotFoundError(f"Missing evolution.json: {evo_path}")
        evo_raw = evo_path.read_text(encoding="utf-8")
        _check_strict_json_text(evo_raw, evo_path.name)
        evolution = EvolutionData.model_validate_json(evo_raw)
        _verify_evolution_against_details(evolution, details, corpus_path)

    # Verify replications_manifest.json & all 73 SHA-256 digests
    manifest_path = intermediate_dir / "replications_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing replications_manifest.json: {manifest_path}")
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    manifest = _check_strict_json_text(manifest_raw, manifest_path.name)
    if not isinstance(manifest, dict):
        raise ValueError("replications_manifest.json must be a JSON object")

    raw_cache = manifest.get("raw_cache") or {}
    if raw_cache.get("fetch_registry_sha256") != pre_registry_sha:
        raise ValueError(
            f"Manifest fetch_registry_sha256 {raw_cache.get('fetch_registry_sha256')!r} "
            f"!= disk {pre_registry_sha!r}"
        )

    expected_artifact_count = 72 if skip_evolution else 73
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != expected_artifact_count:
        raise ValueError(
            f"Manifest expected {expected_artifact_count} artifacts, "
            f"got {len(artifacts) if isinstance(artifacts, list) else type(artifacts)}"
        )

    seen_paths: set[str] = set()
    for entry in artifacts:
        rel_path = str(entry["path"])
        if rel_path in seen_paths:
            raise ValueError(f"Duplicate artifact path in manifest: {rel_path!r}")
        seen_paths.add(rel_path)
        disk_path = _resolve_manifest_artifact_path(rel_path, generated_dir, intermediate_dir)
        if not disk_path.is_file():
            raise FileNotFoundError(f"Manifest artifact missing on disk: {disk_path}")
        raw_bytes = disk_path.read_bytes()
        actual_sha = sha256_bytes(raw_bytes)
        if actual_sha != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: disk={actual_sha} != manifest={entry['sha256']}"
            )
        if len(raw_bytes) != entry["byte_size"]:
            raise ValueError(
                f"byte_size mismatch for {rel_path}: disk={len(raw_bytes)} != manifest={entry['byte_size']}"
            )

    if manifest.get("theme_counts") != summary_stats["theme_counts"]:
        raise ValueError("Manifest theme_counts mismatch")
    if manifest.get("verdict_counts") != summary_stats["verdict_counts"]:
        raise ValueError("Manifest verdict_counts mismatch")
    if manifest.get("provider_study_counts") != summary_stats["provider_study_counts"]:
        raise ValueError("Manifest provider_study_counts mismatch")
    if (
        manifest.get("provider_source_record_counts")
        != summary_stats["provider_source_record_counts"]
    ):
        raise ValueError("Manifest provider_source_record_counts mismatch")

    return {
        "ok": True,
        "mode": "verify_only",
        "verified_artifacts": len(artifacts),
        "raw_cache_verified": cache_check["verified_count"],
        "fetch_registry_sha256": pre_registry_sha,
        "manifest_path": str(manifest_path),
    }


# ---------------------------------------------------------------------------
# Canonical Pipeline Orchestrator
# ---------------------------------------------------------------------------


def run_pipeline(
    *,
    generated_dir: Path | None = None,
    intermediate_dir: Path | None = None,
    corpus_path: Path | None = DEFAULT_CORPUS_PATH,
    skip_evolution: bool = False,
    from_disk: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute (or verify) the canonical end-to-end M3 empirical replications pipeline."""
    gen_dir = Path(generated_dir) if generated_dir is not None else DEFAULT_GENERATED_DIR
    inter_dir = Path(intermediate_dir) if intermediate_dir is not None else DEFAULT_INTERMEDIATE_DIR

    # 1. Verify frozen raw macro cache integrity (read-only) before touching any outputs
    cache_check = prefetch.verify_cache()
    if not cache_check["ok"]:
        raise RuntimeError(
            f"Raw macro cache integrity failed: verified="
            f"{cache_check['verified_count']}/{cache_check['expected_count']}, "
            f"missing={cache_check['missing'][:5]}, errors={cache_check['errors'][:5]}"
        )

    store = RegistryStore()
    reg_path = store.registry_path
    pre_registry_sha = sha256_bytes(reg_path.read_bytes())
    pre_registry_mtime_ns = reg_path.stat().st_mtime_ns
    registry_data = store.load_all()

    if verify_only:
        report = _verify_existing_outputs(
            generated_dir=gen_dir,
            intermediate_dir=inter_dir,
            corpus_path=corpus_path,
            skip_evolution=skip_evolution,
            cache_check=cache_check,
            pre_registry_sha=pre_registry_sha,
            registry_data=registry_data,
        )
        post_registry_sha = sha256_bytes(reg_path.read_bytes())
        post_registry_mtime_ns = reg_path.stat().st_mtime_ns
        if post_registry_sha != pre_registry_sha or post_registry_mtime_ns != pre_registry_mtime_ns:
            raise RuntimeError("verify_only unexpectedly mutated fetch_registry.json")
        return report

    run_started_at = utc_now_iso()
    t0 = time.monotonic()

    # 2. Execute all 70 studies (or load existing 70 JSONs when --from-disk is passed)
    details = (
        _load_details_from_disk(gen_dir) if from_disk else studies.run_all_studies()
    )
    summary_stats = _validate_70_studies(details, registry_data)
    summaries = [d.to_summary() for d in details]

    # 3. Atomically write all 70 per-slug detail JSON files, index, intermediate bundle, & evolution
    rep_dir = gen_dir / "replications"
    rep_dir.mkdir(parents=True, exist_ok=True)
    inter_dir.mkdir(parents=True, exist_ok=True)

    artifacts: list[dict[str, Any]] = []

    evolution: EvolutionData | None = None
    if not skip_evolution:
        evo_path = gen_dir / "evolution.json"
        evolution, _ = build_evolution.write_evolution(
            details,
            out_path=evo_path,
            corpus_path=corpus_path,
        )
        evo_raw_text = evo_path.read_text(encoding="utf-8")
        _check_strict_json_text(evo_raw_text, evo_path.name)
        _verify_evolution_against_details(evolution, details, corpus_path)
        evo_bytes = evo_path.read_bytes()
        artifacts.append(
            {
                "path": "data/generated/evolution.json",
                "role": "evolution_synthesis",
                "sha256": sha256_bytes(evo_bytes),
                "byte_size": len(evo_bytes),
                "record_count": len(evolution.regimes),
            }
        )

    index_path = gen_dir / "replications-index.json"
    idx_sha, idx_size = _write_strict_json(index_path, summaries, index_path.name)
    artifacts.append(
        {
            "path": "data/generated/replications-index.json",
            "role": "replications_index",
            "sha256": idx_sha,
            "byte_size": idx_size,
            "record_count": len(summaries),
        }
    )

    for d in details:
        detail_path = rep_dir / f"{d.slug}.json"
        d_sha, d_size = _write_strict_json(detail_path, d, detail_path.name)
        artifacts.append(
            {
                "path": f"data/generated/replications/{d.slug}.json",
                "role": "replication_detail",
                "id": d.id,
                "slug": d.slug,
                "sha256": d_sha,
                "byte_size": d_size,
                "record_count": 1,
            }
        )

    bundle_path = inter_dir / "replications_70.json"
    bundle_sha, bundle_size = _write_strict_json(bundle_path, details, bundle_path.name)
    artifacts.append(
        {
            "path": "data/intermediate/replications_70.json",
            "role": "intermediate_bundle",
            "sha256": bundle_sha,
            "byte_size": bundle_size,
            "record_count": len(details),
        }
    )

    # 4. Confirm raw macro cache remained 100% untouched (SHA-256 + mtime_ns)
    post_registry_sha = sha256_bytes(reg_path.read_bytes())
    post_registry_mtime_ns = reg_path.stat().st_mtime_ns
    if post_registry_sha != pre_registry_sha or post_registry_mtime_ns != pre_registry_mtime_ns:
        raise RuntimeError(
            "Pipeline execution unexpectedly mutated data/raw/macro/fetch_registry.json!"
        )

    # 5. Build & atomically write replications_manifest.json
    corpus_alignment = _check_corpus_alignment(details, corpus_path, evolution)
    run_completed_at = utc_now_iso()
    duration_seconds = round(time.monotonic() - t0, 2)
    if duration_seconds == 0.0:
        duration_seconds = 0.0

    manifest: dict[str, Any] = {
        "pipeline_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "offline_mode": is_offline_mode(),
        "run_started_at": run_started_at,
        "run_completed_at": run_completed_at,
        "duration_seconds": duration_seconds,
        "data_as_of": summary_stats["data_as_of"],
        "raw_cache": {
            "fetch_registry_path": "data/raw/macro/fetch_registry.json",
            "fetch_registry_sha256": post_registry_sha,
            "verified_artifacts": int(cache_check["verified_count"]),
            "expected_artifacts": int(cache_check["expected_count"]),
            "registry_total": int(cache_check["registry_total"]),
            "unique_raw_keys_used": int(summary_stats["unique_raw_keys_used"]),
            "total_data_source_records": int(summary_stats["total_data_source_records"]),
        },
        "counts": {
            "replications": len(details),
            "themes": len(config.CANONICAL_THEMES),
            "direct_scope": int(summary_stats["direct_scope"]),
            "aggregate_scope": int(summary_stats["aggregate_scope"]),
            "evolution_regimes": len(evolution.regimes) if evolution is not None else 0,
            "evolution_parallel_bands": (
                len(evolution.parallel_bands) if evolution is not None else 0
            ),
            "evolution_small_multiple_groups": (
                len(evolution.small_multiples) if evolution is not None else 0
            ),
            "evolution_small_multiple_panels": (
                sum(len(g.panels) for g in evolution.small_multiples)
                if evolution is not None
                else 0
            ),
            "artifacts_total": len(artifacts),
        },
        "theme_counts": summary_stats["theme_counts"],
        "verdict_counts": summary_stats["verdict_counts"],
        "provider_study_counts": summary_stats["provider_study_counts"],
        "provider_source_record_counts": summary_stats["provider_source_record_counts"],
        "corpus_alignment": corpus_alignment,
        "artifacts": artifacts,
    }

    manifest_path = inter_dir / "replications_manifest.json"
    _write_strict_json(manifest_path, manifest, manifest_path.name)
    _check_no_stray_tmp_files(gen_dir, rep_dir, inter_dir)

    return {
        "ok": True,
        "mode": "from_disk" if from_disk else "full_run",
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or verify the canonical 70-study live empirical replications pipeline (M3)."
    )
    parser.add_argument(
        "--generated-dir",
        type=Path,
        default=DEFAULT_GENERATED_DIR,
        help="Target directory for generated JSON artifacts (default: data/generated)",
    )
    parser.add_argument(
        "--intermediate-dir",
        type=Path,
        default=DEFAULT_INTERMEDIATE_DIR,
        help="Target directory for intermediate bundle & manifest (default: data/intermediate)",
    )
    parser.add_argument(
        "--corpus-path",
        type=str,
        default=str(DEFAULT_CORPUS_PATH),
        help="Read-only path to corpus_1000.json for featured_paper_slugs, or 'none'",
    )
    parser.add_argument(
        "--skip-evolution",
        action="store_true",
        help="Skip building/verifying evolution.json",
    )
    parser.add_argument(
        "--from-disk",
        action="store_true",
        help="Load existing 70 replications/<slug>.json from disk instead of recomputing",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Read-only integrity & SHA-256 verification of all generated artifacts and manifest",
    )
    args = parser.parse_args(argv)

    corpus_path: Path | None = (
        None if str(args.corpus_path).strip().lower() == "none" else Path(args.corpus_path)
    )

    try:
        result = run_pipeline(
            generated_dir=args.generated_dir,
            intermediate_dir=args.intermediate_dir,
            corpus_path=corpus_path,
            skip_evolution=args.skip_evolution,
            from_disk=args.from_disk,
            verify_only=args.verify_only,
        )
    except Exception as exc:
        print(f"RUN REPLICATIONS FAILED: {exc}", file=sys.stderr)
        return 1

    if args.verify_only:
        print(
            f"VERIFY OK: {result['verified_artifacts']} artifacts matched SHA-256 "
            f"(raw_cache={result['raw_cache_verified']}/215, "
            f"registry={result['fetch_registry_sha256'][:12]}...)"
        )
    else:
        m = result["manifest"]
        print(
            f"PIPELINE OK ({result['mode']}) in {m['duration_seconds']}s — "
            f"replications={m['counts']['replications']}, "
            f"artifacts={m['counts']['artifacts_total']}, "
            f"verdicts={m['verdict_counts']}, "
            f"manifest={result['manifest_path']}"
        )
    return 0


__all__ = [
    "CANONICAL_PROVIDERS",
    "CANONICAL_VERDICTS",
    "DEFAULT_CORPUS_PATH",
    "DEFAULT_GENERATED_DIR",
    "DEFAULT_INTERMEDIATE_DIR",
    "REQUIRED_PUBLIC_PROVIDERS",
    "SCHEMA_VERSION",
    "main",
    "run_pipeline",
]

if __name__ == "__main__":
    raise SystemExit(main())
