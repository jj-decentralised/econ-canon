"""Strict Pydantic v2, cross-artifact parity, SHA-256, and audit-oracle verifier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from downloads import (
    AUDIT_FLAGS_CSV_COLUMNS,
    CORPUS_CSV_COLUMNS,
    REPLICATIONS_CSV_COLUMNS,
)
from linker import (
    PILLAR6_VERDICT_SPEC,
    REGIME_EXTRAPOLATION_VERDICTS,
    REPLICATION_SUMMARY_FIELDS,
    STUDY_INDEX_FIELDS,
    compute_final_audit_status,
    compute_highest_severity,
)
from models import (
    ALL_AUDIT_STATUSES,
    ALL_PILLARS,
    ALL_PROVIDERS,
    ALL_SEVERITIES,
    ALL_VERDICTS,
    NONFINITE_BAD_STRINGS,
    AuditFlagFlatRow,
    AuditSummaryData,
    DecadeFlagRate,
    DownloadManifest,
    EvolutionData,
    FieldFlagRate,
    GeneratedCounts,
    GeneratedManifest,
    ReplicationDetail,
    ReplicationSummary,
    StudyDossier,
    StudyIndexItem,
    SummaryData,
    find_nonfinite_or_bad_strings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

CANONICAL_GENERATED_TOP_FILES: frozenset[str] = frozenset(
    {
        "summary.json",
        "studies-index.json",
        "audit-summary.json",
        "replications-index.json",
        "manifest.json",
        "evolution.json",
    }
)
CANONICAL_DOWNLOAD_FILES: frozenset[str] = frozenset(
    {
        "corpus-1000.json",
        "corpus-1000.csv",
        "audit-flags.json",
        "audit-flags.csv",
        "replications-70.json",
        "replications-70.csv",
        "manifest.json",
    }
)


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def load_strict_json(path: Path) -> Any:
    """Load UTF-8 JSON rejecting bare NaN/Infinity constants and mojibake."""
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8")
    if "\ufffd" in text:
        raise ValueError(f"{path}: contains UTF-8 replacement character mojibake")
    parsed = json.loads(text, parse_constant=_reject_nonfinite_constant)
    bad = find_nonfinite_or_bad_strings(parsed, path.name)
    if bad:
        raise ValueError(f"{path}: {bad[0]}")
    return parsed


def _load_strict_csv(path: Path, expected_columns: tuple[str, ...]) -> list[dict[str, str]]:
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8")
    if "\ufffd" in text:
        raise ValueError(f"{path}: contains UTF-8 replacement character mojibake")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError(f"{path}: missing CSV header row")
    if tuple(reader.fieldnames) != expected_columns:
        raise ValueError(
            f"{path}: CSV columns mismatch: got {reader.fieldnames!r}, expected {list(expected_columns)!r}"
        )
    rows: list[dict[str, str]] = []
    for idx, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"{path}: row {idx} has mismatched column count")
        for col, val in row.items():
            if val.strip().lower() in NONFINITE_BAD_STRINGS:
                raise ValueError(f"{path}: row {idx} col {col!r} has forbidden sentinel {val!r}")
        rows.append(row)
    return rows


def _sha256_and_size(path: Path) -> tuple[int, str]:
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def validate_all_outputs(
    generated_dir: Path,
    downloads_dir: Path,
    evolution_path: Path | None = None,
) -> dict[str, int]:
    """Validate every M2B generated JSON, bulk download bundle, SHA-256 hash, and cross-link."""
    evo_file = evolution_path if evolution_path is not None else generated_dir / "evolution.json"
    if not evo_file.is_file():
        raise ValueError(f"Missing evolution.json at {evo_file}")

    # 0. Verify no unexpected stale or partial (.tmp) files exist in output directories
    unexpected_gen_files = sorted(
        p.name
        for p in generated_dir.iterdir()
        if p.is_file() and p.name not in CANONICAL_GENERATED_TOP_FILES
    )
    if unexpected_gen_files:
        raise ValueError(
            f"Unexpected stale/partial files in {generated_dir}: {unexpected_gen_files}"
        )
    unexpected_dl_files = sorted(
        p.name
        for p in downloads_dir.iterdir()
        if p.is_file() and p.name not in CANONICAL_DOWNLOAD_FILES
    )
    if unexpected_dl_files:
        raise ValueError(
            f"Unexpected stale/partial files in {downloads_dir}: {unexpected_dl_files}"
        )

    # 1. Core data/generated/ files
    summary = SummaryData.model_validate(load_strict_json(generated_dir / "summary.json"))
    audit_summary = AuditSummaryData.model_validate(
        load_strict_json(generated_dir / "audit-summary.json")
    )
    evolution = EvolutionData.model_validate(load_strict_json(evo_file))
    gen_manifest = GeneratedManifest.model_validate(
        load_strict_json(generated_dir / "manifest.json")
    )

    raw_studies_idx = load_strict_json(generated_dir / "studies-index.json")
    if not isinstance(raw_studies_idx, list) or len(raw_studies_idx) != 1000:
        raise ValueError(f"studies-index.json must contain 1000 items, got {type(raw_studies_idx)}")
    studies_index = [StudyIndexItem.model_validate(item) for item in raw_studies_idx]

    # Verify strict ascending rank 1..1000 and uniqueness
    ranks = [s.rank for s in studies_index]
    if ranks != list(range(1, 1001)):
        raise ValueError("studies-index.json ranks are not strictly 1..1000")
    studies_by_slug = {s.slug: s for s in studies_index}
    if len(studies_by_slug) != 1000:
        raise ValueError("Duplicate slugs in studies-index.json")

    # 2. All 10 study shards (exact 100 each) + exact 23-field parity + AuditStatus oracle
    shards_dir = generated_dir / "studies-shards"
    shard_files = sorted(p.name for p in shards_dir.iterdir() if p.is_file())
    expected_shards = [f"shard-{i}.json" for i in range(10)]
    if shard_files != expected_shards:
        raise ValueError(f"Expected shards {expected_shards}, found {shard_files}")

    dossiers_by_slug: dict[str, StudyDossier] = {}
    shard_record_counts: dict[str, int] = {}
    for shard_id in range(10):
        raw_shard = load_strict_json(shards_dir / f"shard-{shard_id}.json")
        if not isinstance(raw_shard, dict) or len(raw_shard) != 100:
            raise ValueError(f"shard-{shard_id}.json must contain exactly 100 dossier entries")
        shard_record_counts[f"studies-shards/shard-{shard_id}.json"] = len(raw_shard)
        for key_slug, raw_dossier in raw_shard.items():
            dossier = StudyDossier.model_validate(raw_dossier)
            if dossier.slug != key_slug:
                raise ValueError(f"shard-{shard_id}.json key {key_slug!r} != dossier.slug {dossier.slug!r}")
            if dossier.shard != shard_id:
                raise ValueError(f"shard-{shard_id}.json contains wrong shard id {dossier.shard}")
            if key_slug in dossiers_by_slug:
                raise ValueError(f"Duplicate slug across shards: {key_slug!r}")
            dossiers_by_slug[key_slug] = dossier

    if set(dossiers_by_slug.keys()) != set(studies_by_slug.keys()):
        raise ValueError("Shard dossier slug set does not match studies-index.json")

    for item in studies_index:
        dossier = dossiers_by_slug[item.slug]
        item_dump = item.model_dump(mode="python")
        dossier_dump = dossier.model_dump(mode="python")
        for field_name in STUDY_INDEX_FIELDS:
            if item_dump[field_name] != dossier_dump[field_name]:
                raise ValueError(
                    f"{item.slug}.{field_name}: studies-index={item_dump[field_name]!r} "
                    f"!= shard={dossier_dump[field_name]!r}"
                )
        expected_status = compute_final_audit_status(dossier.flags, dossier.replication_verdict)
        if dossier.audit_status != expected_status:
            raise ValueError(
                f"{dossier.slug}: audit_status={dossier.audit_status!r} != expected {expected_status!r}"
            )
        expected_sev = compute_highest_severity(dossier.flags)
        if dossier.highest_severity != expected_sev:
            raise ValueError(
                f"{dossier.slug}: highest_severity={dossier.highest_severity!r} != expected {expected_sev!r}"
            )
        for flag in dossier.flags:
            if flag.severity == "CRITICAL" and flag.code not in {
                "DIRECT_RETRACTION",
                "DOCUMENTED_DATA_CODING_ERROR",
            }:
                raise ValueError(f"{dossier.slug}: illegal CRITICAL severity on {flag.code}")

    # 3. Replications index + 70 detail files + 26-field parity + 70/70 bidirectional cross-link
    raw_reps_idx = load_strict_json(generated_dir / "replications-index.json")
    if not isinstance(raw_reps_idx, list) or len(raw_reps_idx) != 70:
        raise ValueError("replications-index.json must contain exactly 70 entries")
    reps_index = [ReplicationSummary.model_validate(item) for item in raw_reps_idx]
    expected_rep_ids = [f"REP-{i:02d}" for i in range(1, 71)]
    if [r.id for r in reps_index] != expected_rep_ids:
        raise ValueError("replications-index.json IDs are not in canonical ascending 1..70 order")
    reps_by_slug = {r.slug: r for r in reps_index}
    if len(reps_by_slug) != 70:
        raise ValueError("Duplicate slugs in replications-index.json")

    reps_dir = generated_dir / "replications"
    rep_dir_files = {p.name for p in reps_dir.iterdir() if p.is_file()}
    expected_rep_files = {f"{slug}.json" for slug in reps_by_slug}
    if rep_dir_files != expected_rep_files:
        raise ValueError(
            "data/generated/replications/ files do not match replications-index.json"
        )

    rep_details: dict[str, ReplicationDetail] = {}
    for rep_summary in reps_index:
        detail = ReplicationDetail.model_validate(
            load_strict_json(reps_dir / f"{rep_summary.slug}.json")
        )
        rep_details[rep_summary.slug] = detail
        sum_dump = rep_summary.model_dump(mode="python")
        det_dump = detail.model_dump(mode="python")
        for field_name in REPLICATION_SUMMARY_FIELDS:
            if sum_dump[field_name] != det_dump[field_name]:
                raise ValueError(
                    f"{rep_summary.slug}.{field_name}: index={sum_dump[field_name]!r} "
                    f"!= detail={det_dump[field_name]!r}"
                )
        if not rep_summary.paper_slug or rep_summary.paper_slug not in studies_by_slug:
            raise ValueError(f"{rep_summary.id}: missing or unknown paper_slug {rep_summary.paper_slug!r}")

        linked_dossier = dossiers_by_slug[rep_summary.paper_slug]
        if linked_dossier.replication_slug != rep_summary.slug:
            raise ValueError(
                f"{rep_summary.paper_slug}: replication_slug={linked_dossier.replication_slug!r} "
                f"!= {rep_summary.slug!r}"
            )
        if linked_dossier.replication_verdict != rep_summary.verdict:
            raise ValueError(
                f"{rep_summary.paper_slug}: replication_verdict={linked_dossier.replication_verdict!r} "
                f"!= {rep_summary.verdict!r}"
            )

    # Bidirectional Pillar 6 (exact code/severity/pillar) & REGIME_EXTRAPOLATION_FALLACY parity
    all_pillar6_codes = {spec[0] for spec in PILLAR6_VERDICT_SPEC.values()}
    linked_study_count = 0
    for dossier in dossiers_by_slug.values():
        has_ref = "REGIME_EXTRAPOLATION_FALLACY" in dossier.flag_codes
        p6_flags = [
            f
            for f in dossier.flags
            if f.pillar == "Live Replication Outcome"
            or f.code.startswith("LIVE_REPLICATED_")
            or f.code in all_pillar6_codes
        ]
        if dossier.replication_slug is not None:
            linked_study_count += 1
            if dossier.replication_slug not in reps_by_slug:
                raise ValueError(f"{dossier.slug}: unknown replication_slug {dossier.replication_slug!r}")
            rep = reps_by_slug[dossier.replication_slug]
            if rep.paper_slug != dossier.slug:
                raise ValueError(f"{dossier.slug}: asymmetric replication link via {rep.slug}")

            expected_p6_code, expected_p6_sev, _, _ = PILLAR6_VERDICT_SPEC[rep.verdict]
            if len(p6_flags) != 1:
                raise ValueError(
                    f"{dossier.slug}: expected exactly 1 Pillar 6 flag ({expected_p6_code}), "
                    f"found {[f.code for f in p6_flags]}"
                )
            p6 = p6_flags[0]
            if (
                p6.code != expected_p6_code
                or p6.severity != expected_p6_sev
                or p6.pillar != "Live Replication Outcome"
                or p6.epistemic_tier != "Live Empirical Replication Divergence"
            ):
                raise ValueError(
                    f"{dossier.slug}: Pillar 6 mismatch: got ({p6.code!r}, {p6.severity!r}, "
                    f"{p6.pillar!r}, {p6.epistemic_tier!r}), expected ({expected_p6_code!r}, "
                    f"{expected_p6_sev!r}, 'Live Replication Outcome', "
                    f"'Live Empirical Replication Divergence')"
                )
            if p6.evidence.get("replication_id") != rep.id or p6.evidence.get("verdict") != rep.verdict:
                raise ValueError(
                    f"{dossier.slug}: Pillar 6 evidence mismatch against linked {rep.id}"
                )

            expected_ref = rep.verdict in REGIME_EXTRAPOLATION_VERDICTS
            if has_ref != expected_ref:
                raise ValueError(
                    f"{dossier.slug}: REGIME_EXTRAPOLATION_FALLACY={has_ref}, expected={expected_ref} "
                    f"for verdict={rep.verdict!r}"
                )
            if has_ref:
                ref_flag = next(f for f in dossier.flags if f.code == "REGIME_EXTRAPOLATION_FALLACY")
                if (
                    ref_flag.severity != "MEDIUM"
                    or ref_flag.pillar != "Causal Inference & Logical Fallacy Risk"
                    or ref_flag.evidence.get("replication_id") != rep.id
                ):
                    raise ValueError(
                        f"{dossier.slug}: invalid REGIME_EXTRAPOLATION_FALLACY metadata/evidence"
                    )
        else:
            if p6_flags:
                raise ValueError(
                    f"{dossier.slug}: unreplicated paper must not carry Pillar 6 flags: "
                    f"{[f.code for f in p6_flags]}"
                )
            if has_ref:
                raise ValueError(
                    f"{dossier.slug}: unreplicated paper must not carry REGIME_EXTRAPOLATION_FALLACY"
                )
    if linked_study_count != 70:
        raise ValueError(f"Expected exactly 70 replicated studies, got {linked_study_count}")

    # 4. Evolution read-only cross-link verification
    for regime in evolution.regimes:
        for slug in regime.featured_paper_slugs:
            if slug not in studies_by_slug:
                raise ValueError(f"evolution.json orphan featured_paper_slug: {slug!r}")
        for rslug in regime.featured_replication_slugs:
            if rslug not in reps_by_slug:
                raise ValueError(f"evolution.json orphan featured_replication_slug: {rslug!r}")
    for band in evolution.parallel_bands:
        if band.linked_replication_slug not in reps_by_slug:
            raise ValueError(f"evolution.json orphan parallel_band slug: {band.linked_replication_slug!r}")
    for group in evolution.small_multiples:
        for panel in group.panels:
            if panel.linked_replication_slug not in reps_by_slug:
                raise ValueError(f"evolution.json orphan panel slug: {panel.linked_replication_slug!r}")
            if panel.verdict != reps_by_slug[panel.linked_replication_slug].verdict:
                raise ValueError(f"evolution.json panel verdict mismatch on {panel.linked_replication_slug!r}")

    # 5. Summary & AuditSummary exact Counter and per-bucket recomputation parity
    expected_status_counter = Counter(s.audit_status for s in studies_index)
    expected_status_counts = {
        status: expected_status_counter.get(status, 0) for status in ALL_AUDIT_STATUSES
    }
    expected_verdict_counter = Counter(r.verdict for r in reps_index)
    expected_verdict_counts = {
        verdict: expected_verdict_counter.get(verdict, 0) for verdict in ALL_VERDICTS
    }
    expected_decade_counts = dict(Counter(s.decade for s in studies_index))
    expected_field_counts = dict(Counter(s.field for s in studies_index))
    expected_provider_counter = Counter(p for r in reps_index for p in r.providers)
    expected_provider_counts = {
        provider: expected_provider_counter.get(provider, 0) for provider in ALL_PROVIDERS
    }
    expected_critical_count = expected_status_counts["Retracted / Major Data Error"]
    expected_changes_needed_count = (
        expected_critical_count + expected_status_counts["Changes Needed / Contested"]
    )

    if summary.corpus_count != len(studies_index) or summary.replications_count != len(reps_index):
        raise ValueError("summary.json corpus_count/replications_count mismatch")
    if summary.audit_status_counts != expected_status_counts:
        raise ValueError(
            f"summary.json audit_status_counts mismatch: "
            f"{summary.audit_status_counts} != {expected_status_counts}"
        )
    if summary.verdict_counts != expected_verdict_counts:
        raise ValueError(
            f"summary.json verdict_counts mismatch: "
            f"{summary.verdict_counts} != {expected_verdict_counts}"
        )
    if summary.decade_counts != expected_decade_counts:
        raise ValueError("summary.json decade_counts mismatch against studies-index.json")
    if summary.field_counts != expected_field_counts:
        raise ValueError("summary.json field_counts mismatch against studies-index.json")
    if summary.provider_counts != expected_provider_counts:
        raise ValueError("summary.json provider_counts mismatch against replications-index.json")
    if summary.critical_count != expected_critical_count:
        raise ValueError(
            f"summary.json critical_count={summary.critical_count} != {expected_critical_count}"
        )
    if summary.flagged_changes_needed_count != expected_changes_needed_count:
        raise ValueError(
            f"summary.json flagged_changes_needed_count={summary.flagged_changes_needed_count} "
            f"!= {expected_changes_needed_count}"
        )
    for slug in summary.spotlight_audit_slugs:
        if slug not in studies_by_slug:
            raise ValueError(f"summary.json orphan spotlight_audit_slug: {slug!r}")
    for rslug in summary.spotlight_replication_slugs:
        if rslug not in reps_by_slug:
            raise ValueError(f"summary.json orphan spotlight_replication_slug: {rslug!r}")

    all_dossiers = list(dossiers_by_slug.values())
    expected_total_audited = len(all_dossiers)
    expected_total_flagged = sum(1 for d in all_dossiers if d.flag_count > 0)
    total_flags = sum(d.flag_count for d in all_dossiers)

    expected_flag_code_counter: Counter[str] = Counter()
    expected_pillar_counter: Counter[str] = Counter()
    expected_severity_counter: Counter[str] = Counter()
    dossiers_by_field: dict[str, list[StudyDossier]] = defaultdict(list)
    dossiers_by_decade: dict[str, list[StudyDossier]] = defaultdict(list)
    for dossier in all_dossiers:
        dossiers_by_field[dossier.field].append(dossier)
        dossiers_by_decade[dossier.decade].append(dossier)
        for flag in dossier.flags:
            expected_flag_code_counter[flag.code] += 1
            expected_pillar_counter[flag.pillar] += 1
            expected_severity_counter[flag.severity] += 1

    expected_flag_code_counts = dict(expected_flag_code_counter)
    expected_pillar_counts = {p: expected_pillar_counter.get(p, 0) for p in ALL_PILLARS}
    expected_severity_counts = {s: expected_severity_counter.get(s, 0) for s in ALL_SEVERITIES}

    if audit_summary.total_audited != expected_total_audited:
        raise ValueError(
            f"audit-summary.json total_audited={audit_summary.total_audited} != {expected_total_audited}"
        )
    if audit_summary.total_flagged != expected_total_flagged:
        raise ValueError(
            f"audit-summary.json total_flagged={audit_summary.total_flagged} != {expected_total_flagged}"
        )
    if audit_summary.total_flags_emitted != total_flags:
        raise ValueError("audit-summary.json total_flags_emitted mismatch")
    if audit_summary.flag_code_counts != expected_flag_code_counts:
        raise ValueError("audit-summary.json flag_code_counts mismatch against dossiers")
    if audit_summary.pillar_counts != expected_pillar_counts:
        raise ValueError("audit-summary.json pillar_counts mismatch against dossiers")
    if audit_summary.severity_counts != expected_severity_counts:
        raise ValueError("audit-summary.json severity_counts mismatch against dossiers")

    expected_field_rates: dict[str, FieldFlagRate] = {}
    for field_name, items in dossiers_by_field.items():
        tot = len(items)
        flg = sum(1 for d in items if d.flag_count > 0)
        expected_field_rates[field_name] = FieldFlagRate(
            field=field_name,
            total=tot,
            flagged=flg,
            critical=sum(1 for d in items if d.audit_status == "Retracted / Major Data Error"),
            changes_needed=sum(1 for d in items if d.audit_status == "Changes Needed / Contested"),
            regime_shifted=sum(
                1 for d in items if d.audit_status == "Regime Shifted / Method Flags"
            ),
            verified=sum(1 for d in items if d.audit_status == "Verified / Low Risk"),
            flag_rate=round(flg / tot, 4),
        )
    actual_field_rates = {r.field: r for r in audit_summary.field_flag_rates}
    if (
        len(actual_field_rates) != len(audit_summary.field_flag_rates)
        or actual_field_rates != expected_field_rates
    ):
        raise ValueError("audit-summary.json field_flag_rates mismatch against dossiers")

    expected_decade_rates: dict[str, DecadeFlagRate] = {}
    for decade_name, items in dossiers_by_decade.items():
        tot = len(items)
        flg = sum(1 for d in items if d.flag_count > 0)
        expected_decade_rates[decade_name] = DecadeFlagRate(
            decade=decade_name,
            total=tot,
            flagged=flg,
            critical=sum(1 for d in items if d.audit_status == "Retracted / Major Data Error"),
            changes_needed=sum(1 for d in items if d.audit_status == "Changes Needed / Contested"),
            regime_shifted=sum(
                1 for d in items if d.audit_status == "Regime Shifted / Method Flags"
            ),
            verified=sum(1 for d in items if d.audit_status == "Verified / Low Risk"),
            flag_rate=round(flg / tot, 4),
        )
    actual_decade_rates = {r.decade: r for r in audit_summary.decade_flag_rates}
    if (
        len(actual_decade_rates) != len(audit_summary.decade_flag_rates)
        or actual_decade_rates != expected_decade_rates
    ):
        raise ValueError("audit-summary.json decade_flag_rates mismatch against dossiers")

    for slug in audit_summary.top_flagged_slugs:
        if slug not in dossiers_by_slug or dossiers_by_slug[slug].flag_count <= 0:
            raise ValueError(f"audit-summary.json invalid top_flagged_slug: {slug!r}")
    for flow in audit_summary.blast_radius_flows:
        for slug in flow.sample_slugs:
            if slug not in studies_by_slug:
                raise ValueError(f"audit-summary.json orphan blast_radius sample_slug: {slug!r}")

    # 6. data/generated/manifest.json counts, record_count, SHA-256 & byte-size integrity (85 artifacts)
    expected_gen_counts = GeneratedCounts(
        corpus_papers=len(studies_index),
        study_shards=10,
        flagged_papers=expected_total_flagged,
        audit_flags_total=total_flags,
        replications=len(reps_index),
        evolution_regimes=len(evolution.regimes),
    )
    if gen_manifest.counts != expected_gen_counts:
        raise ValueError(
            f"data/generated/manifest.json counts mismatch: "
            f"{gen_manifest.counts.model_dump()} != {expected_gen_counts.model_dump()}"
        )

    expected_artifact_record_counts: dict[str, int] = {
        "evolution.json": len(evolution.regimes),
        "summary.json": 1,
        "studies-index.json": len(studies_index),
        "audit-summary.json": total_flags,
        "replications-index.json": len(reps_index),
        **shard_record_counts,
        **{f"replications/{slug}.json": 1 for slug in reps_by_slug},
    }
    if len(gen_manifest.artifacts) != len(expected_artifact_record_counts):
        raise ValueError(
            f"Expected {len(expected_artifact_record_counts)} artifacts in "
            f"data/generated/manifest.json, got {len(gen_manifest.artifacts)}"
        )
    seen_paths: set[str] = set()
    for entry in gen_manifest.artifacts:
        if entry.path in seen_paths:
            raise ValueError(f"Duplicate artifact path in generated manifest: {entry.path!r}")
        if entry.path not in expected_artifact_record_counts:
            raise ValueError(f"Unexpected artifact path in generated manifest: {entry.path!r}")
        seen_paths.add(entry.path)
        expected_rc = expected_artifact_record_counts[entry.path]
        if entry.record_count is not None and entry.record_count != expected_rc:
            raise ValueError(
                f"Generated manifest record_count mismatch for {entry.path}: "
                f"{entry.record_count} != {expected_rc}"
            )
        disk_path = evo_file if entry.path == "evolution.json" else generated_dir / entry.path
        if not disk_path.is_file():
            raise ValueError(f"Missing artifact listed in generated manifest: {disk_path}")
        actual_size, actual_sha = _sha256_and_size(disk_path)
        if actual_size != entry.size_bytes or actual_sha != entry.sha256:
            raise ValueError(
                f"Generated manifest mismatch for {entry.path}: "
                f"disk=({actual_size}, {actual_sha}) != manifest=({entry.size_bytes}, {entry.sha256})"
            )
    if seen_paths != set(expected_artifact_record_counts.keys()):
        raise ValueError("data/generated/manifest.json artifact set mismatch")

    # 7. public/data/downloads/* schema, CSV hygiene, record_count, parity & SHA-256 integrity
    dl_manifest = DownloadManifest.model_validate(load_strict_json(downloads_dir / "manifest.json"))
    expected_download_record_counts: dict[str, int] = {
        "corpus-1000.json": len(studies_index),
        "corpus-1000.csv": len(studies_index),
        "audit-flags.json": total_flags,
        "audit-flags.csv": total_flags,
        "replications-70.json": len(reps_index),
        "replications-70.csv": len(reps_index),
    }
    seen_dl_names: set[str] = set()
    for dl_entry in dl_manifest.files:
        if dl_entry.filename in seen_dl_names:
            raise ValueError(f"Duplicate filename in downloads manifest: {dl_entry.filename!r}")
        if dl_entry.filename not in expected_download_record_counts:
            raise ValueError(f"Unexpected filename in downloads manifest: {dl_entry.filename!r}")
        seen_dl_names.add(dl_entry.filename)
        if dl_entry.path != f"/data/downloads/{dl_entry.filename}":
            raise ValueError(
                f"Downloads manifest path mismatch for {dl_entry.filename}: {dl_entry.path!r}"
            )
        expected_dl_rc = expected_download_record_counts[dl_entry.filename]
        if dl_entry.record_count != expected_dl_rc:
            raise ValueError(
                f"Downloads manifest record_count mismatch for {dl_entry.filename}: "
                f"{dl_entry.record_count} != {expected_dl_rc}"
            )
        disk_path = downloads_dir / dl_entry.filename
        if not disk_path.is_file():
            raise ValueError(f"Missing download file: {disk_path}")
        actual_size, actual_sha = _sha256_and_size(disk_path)
        if actual_size != dl_entry.size_bytes or actual_sha != dl_entry.sha256:
            raise ValueError(f"Downloads manifest checksum/size mismatch for {dl_entry.filename}")
    if seen_dl_names != set(expected_download_record_counts.keys()):
        raise ValueError("public/data/downloads/manifest.json file set mismatch")

    dl_corpus_json = [
        StudyIndexItem.model_validate(x)
        for x in load_strict_json(downloads_dir / "corpus-1000.json")
    ]
    dl_corpus_csv = _load_strict_csv(downloads_dir / "corpus-1000.csv", CORPUS_CSV_COLUMNS)
    if len(dl_corpus_json) != 1000 or len(dl_corpus_csv) != 1000:
        raise ValueError("corpus-1000 download row count mismatch")
    for idx_item, json_item, csv_row in zip(studies_index, dl_corpus_json, dl_corpus_csv, strict=True):
        if idx_item != json_item:
            raise ValueError(f"corpus-1000.json mismatch on {idx_item.slug}")
        if (
            csv_row["slug"] != idx_item.slug
            or csv_row["doi"] != idx_item.doi
            or csv_row["audit_status"] != idx_item.audit_status
            or int(csv_row["flag_count"]) != idx_item.flag_count
        ):
            raise ValueError(f"corpus-1000.csv parity mismatch on {idx_item.slug}")

    dl_flags_json = [
        AuditFlagFlatRow.model_validate(x)
        for x in load_strict_json(downloads_dir / "audit-flags.json")
    ]
    dl_flags_csv = _load_strict_csv(downloads_dir / "audit-flags.csv", AUDIT_FLAGS_CSV_COLUMNS)
    if len(dl_flags_json) != total_flags or len(dl_flags_csv) != total_flags:
        raise ValueError(
            f"audit-flags download count mismatch: json={len(dl_flags_json)}, csv={len(dl_flags_csv)}, expected={total_flags}"
        )
    expected_flag_multiset = Counter(
        (d.slug, f.code) for d in dossiers_by_slug.values() for f in d.flags
    )
    actual_flag_multiset = Counter((r.paper_slug, r.code) for r in dl_flags_json)
    actual_csv_multiset = Counter((r["paper_slug"], r["code"]) for r in dl_flags_csv)
    if actual_flag_multiset != expected_flag_multiset or actual_csv_multiset != expected_flag_multiset:
        raise ValueError("audit-flags JSON/CSV multiset mismatch against shards")

    dl_reps_json = [
        ReplicationSummary.model_validate(x)
        for x in load_strict_json(downloads_dir / "replications-70.json")
    ]
    dl_reps_csv = _load_strict_csv(downloads_dir / "replications-70.csv", REPLICATIONS_CSV_COLUMNS)
    if len(dl_reps_json) != 70 or len(dl_reps_csv) != 70:
        raise ValueError("replications-70 download row count mismatch")
    for rep_idx, rep_json, rep_csv in zip(reps_index, dl_reps_json, dl_reps_csv, strict=True):
        if rep_idx != rep_json:
            raise ValueError(f"replications-70.json mismatch on {rep_idx.slug}")
        if (
            rep_csv["id"] != rep_idx.id
            or rep_csv["slug"] != rep_idx.slug
            or rep_csv["verdict"] != rep_idx.verdict
            or rep_csv["paper_slug"] != rep_idx.paper_slug
        ):
            raise ValueError(f"replications-70.csv parity mismatch on {rep_idx.slug}")

    return {
        "studies": len(studies_index),
        "replications": len(reps_index),
        "flagged_papers": audit_summary.total_flagged,
        "total_flags": total_flags,
        "generated_artifacts": len(gen_manifest.artifacts),
        "download_files": len(dl_manifest.files),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate M2B generated & download artifacts.")
    parser.add_argument(
        "--generated-dir",
        type=Path,
        default=REPO_ROOT / "data" / "generated",
        help="Path to data/generated directory.",
    )
    parser.add_argument(
        "--downloads-dir",
        type=Path,
        default=REPO_ROOT / "public" / "data" / "downloads",
        help="Path to public/data/downloads directory.",
    )
    parser.add_argument(
        "--evolution-path",
        type=Path,
        default=None,
        help="Optional explicit read-only path to evolution.json.",
    )
    args = parser.parse_args(argv)
    stats = validate_all_outputs(
        generated_dir=args.generated_dir,
        downloads_dir=args.downloads_dir,
        evolution_path=args.evolution_path,
    )
    print(json.dumps({"status": "ok", **stats}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
