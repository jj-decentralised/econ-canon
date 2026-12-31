"""End-to-end offline compilation, bit-for-bit deterministic replay, and live data invariant tests."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from compile_web_data import compile_all
from validate_schemas import validate_all_outputs

REPO_ROOT = Path(__file__).resolve().parents[3]
INTERMEDIATE_DIR = REPO_ROOT / "data" / "intermediate"
EVOLUTION_PATH = REPO_ROOT / "data" / "generated" / "evolution.json"


def _tree_hashes(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file():
            rel = file_path.relative_to(root).as_posix()
            result[rel] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return result


def test_deterministic_bit_for_bit_replay_and_invariants(tmp_path: Path) -> None:
    """Two independent compilations against frozen inputs MUST produce identical bytes."""
    evo_before_sha = hashlib.sha256(EVOLUTION_PATH.read_bytes()).hexdigest()

    gen1 = tmp_path / "run1" / "generated"
    dl1 = tmp_path / "run1" / "downloads"
    res1 = compile_all(
        intermediate_dir=INTERMEDIATE_DIR,
        generated_dir=gen1,
        downloads_dir=dl1,
        evolution_path=EVOLUTION_PATH,
    )

    gen2 = tmp_path / "run2" / "generated"
    dl2 = tmp_path / "run2" / "downloads"
    res2 = compile_all(
        intermediate_dir=INTERMEDIATE_DIR,
        generated_dir=gen2,
        downloads_dir=dl2,
        evolution_path=EVOLUTION_PATH,
    )

    assert res1 == res2
    assert res1["studies"] == 1000
    assert res1["replications"] == 70
    assert res1["generated_artifacts"] == 85
    assert res1["download_files"] == 6
    assert res1["flagged_papers"] == 583
    assert res1["total_flags"] == 865

    # Read-only evolution.json must remain bit-for-bit untouched
    assert hashlib.sha256(EVOLUTION_PATH.read_bytes()).hexdigest() == evo_before_sha

    # Bit-for-bit identical generated/ and downloads/ trees
    assert _tree_hashes(gen1) == _tree_hashes(gen2)
    assert _tree_hashes(dl1) == _tree_hashes(dl2)

    # Standalone validator passes cleanly
    verified = validate_all_outputs(gen1, dl1, evolution_path=EVOLUTION_PATH)
    assert verified["studies"] == 1000
    assert verified["total_flags"] == 865

    # Verify key reconciled M2B invariants on live output
    summary = json.loads((gen1 / "summary.json").read_text(encoding="utf-8"))
    assert summary["generated_at"] == "2026-12-31T00:11:57Z"
    assert summary["critical_count"] == 2
    assert summary["flagged_changes_needed_count"] == 49
    assert summary["audit_status_counts"] == {
        "Retracted / Major Data Error": 2,
        "Changes Needed / Contested": 47,
        "Regime Shifted / Method Flags": 23,
        "Verified / Low Risk": 928,
    }
    assert summary["data_freshness"]["latest_observation_date"] == "2026-12-29"

    audit_summary = json.loads((gen1 / "audit-summary.json").read_text(encoding="utf-8"))
    assert audit_summary["flag_code_counts"]["LIVE_REPLICATED_PARTIAL"] == 8
    assert audit_summary["flag_code_counts"]["REGIME_EXTRAPOLATION_FALLACY"] == 32
    assert len(audit_summary["field_flag_rates"]) == 12
    assert len(audit_summary["decade_flag_rates"]) == 11
    assert len(audit_summary["top_flagged_slugs"]) == 25
    assert all(len(f["source"]) <= 26 and len(f["intermediary"]) <= 22 for f in audit_summary["blast_radius_flows"])


def test_validator_rejects_corrupted_outputs(tmp_path: Path) -> None:
    """Negative tests: validate_all_outputs MUST reject SHA-256, schema, RePEc, and date mutations."""
    gen = tmp_path / "generated"
    dl = tmp_path / "downloads"
    compile_all(
        intermediate_dir=INTERMEDIATE_DIR,
        generated_dir=gen,
        downloads_dir=dl,
        evolution_path=EVOLUTION_PATH,
    )

    # 1. Corrupt download SHA-256 in downloads/manifest.json
    dl_manifest_path = dl / "manifest.json"
    orig_dl_manifest = dl_manifest_path.read_bytes()
    dl_data = json.loads(orig_dl_manifest.decode("utf-8"))
    dl_data["files"][0]["sha256"] = "0" * 64
    dl_manifest_path.write_text(json.dumps(dl_data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum/size mismatch"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    dl_manifest_path.write_bytes(orig_dl_manifest)

    # 2. Inject forbidden citation_velocity into nested StudyDossier.citations
    shard0_path = gen / "studies-shards" / "shard-0.json"
    orig_shard0 = shard0_path.read_bytes()
    shard0 = json.loads(orig_shard0.decode("utf-8"))
    first_slug = next(iter(shard0))
    shard0[first_slug]["citations"]["citation_velocity"] = 99.0
    shard0_path.write_text(json.dumps(shard0, indent=2), encoding="utf-8")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)

    # 3. Inject forbidden :c: token into StudyDossier.repec_handle
    shard0 = json.loads(orig_shard0.decode("utf-8"))
    shard0[first_slug]["repec_handle"] = "RePEc:eee:sample:v:1:y:2020:i:c:p:1-10"
    shard0_path.write_text(json.dumps(shard0, indent=2), encoding="utf-8")
    with pytest.raises(ValidationError, match="Forbidden software/issue-c RePEc token"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    shard0_path.write_bytes(orig_shard0)

    # 4. Inject unpadded Year-1 start_date into a replication detail file
    first_rep = sorted((gen / "replications").glob("*.json"))[0]
    orig_rep = first_rep.read_bytes()
    rep_data = json.loads(orig_rep.decode("utf-8"))
    rep_data["data_sources"][0]["start_date"] = "1"
    first_rep.write_text(json.dumps(rep_data, indent=2), encoding="utf-8")
    with pytest.raises(ValidationError, match="4-digit ISO year"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    first_rep.write_bytes(orig_rep)

    # Restored state validates cleanly
    assert validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)["studies"] == 1000


def test_input_order_permutation_invariance(tmp_path: Path) -> None:
    """Shuffling corpus, audit, replications, and per-paper flags MUST yield 92/92 identical bytes."""
    base_gen = tmp_path / "base" / "generated"
    base_dl = tmp_path / "base" / "downloads"
    compile_all(
        intermediate_dir=INTERMEDIATE_DIR,
        generated_dir=base_gen,
        downloads_dir=base_dl,
        evolution_path=EVOLUTION_PATH,
    )
    base_gen_hashes = _tree_hashes(base_gen)
    base_dl_hashes = _tree_hashes(base_dl)
    assert len(base_gen_hashes) == 85
    assert len(base_dl_hashes) == 7

    raw_corpus = json.loads((INTERMEDIATE_DIR / "corpus_1000.json").read_text(encoding="utf-8"))
    raw_audit = json.loads((INTERMEDIATE_DIR / "audit_1000.json").read_text(encoding="utf-8"))
    raw_reps = json.loads((INTERMEDIATE_DIR / "replications_70.json").read_text(encoding="utf-8"))

    for seed in (42, 1337, 9999):
        rng = random.Random(seed)
        inter_dir = tmp_path / f"seed_{seed}" / "intermediate"
        inter_dir.mkdir(parents=True, exist_ok=True)
        for manifest_name in (
            "corpus_manifest.json",
            "audit_manifest.json",
            "replications_manifest.json",
        ):
            shutil.copy2(INTERMEDIATE_DIR / manifest_name, inter_dir / manifest_name)

        shuffled_corpus = list(raw_corpus)
        rng.shuffle(shuffled_corpus)

        shuffled_audit = [dict(rec, flags=list(rec["flags"])) for rec in raw_audit]
        for rec in shuffled_audit:
            rng.shuffle(rec["flags"])
        rng.shuffle(shuffled_audit)

        shuffled_reps = list(raw_reps)
        rng.shuffle(shuffled_reps)

        (inter_dir / "corpus_1000.json").write_text(
            json.dumps(shuffled_corpus, ensure_ascii=False), encoding="utf-8"
        )
        (inter_dir / "audit_1000.json").write_text(
            json.dumps(shuffled_audit, ensure_ascii=False), encoding="utf-8"
        )
        (inter_dir / "replications_70.json").write_text(
            json.dumps(shuffled_reps, ensure_ascii=False), encoding="utf-8"
        )

        perm_gen = tmp_path / f"seed_{seed}" / "generated"
        perm_dl = tmp_path / f"seed_{seed}" / "downloads"
        compile_all(
            intermediate_dir=inter_dir,
            generated_dir=perm_gen,
            downloads_dir=perm_dl,
            evolution_path=EVOLUTION_PATH,
        )
        assert _tree_hashes(perm_gen) == base_gen_hashes, f"Generated drift on seed {seed}"
        assert _tree_hashes(perm_dl) == base_dl_hashes, f"Downloads drift on seed {seed}"


def _resign_generated_manifest(gen: Path, rel_paths: list[str]) -> None:
    manifest_path = gen / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_path = {entry["path"]: entry for entry in manifest["artifacts"]}
    for rel_path in rel_paths:
        raw = (gen / rel_path).read_bytes()
        by_path[rel_path]["size_bytes"] = len(raw)
        by_path[rel_path]["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_validator_rejects_semantic_and_manifest_mutations(tmp_path: Path) -> None:
    """Negative tests: --verify-only MUST catch bucket swaps, manifest counts, Pillar 6 severity, and stale files."""
    gen = tmp_path / "generated"
    dl = tmp_path / "downloads"
    compile_all(
        intermediate_dir=INTERMEDIATE_DIR,
        generated_dir=gen,
        downloads_dir=dl,
        evolution_path=EVOLUTION_PATH,
    )

    orig_gen_manifest = (gen / "manifest.json").read_bytes()
    orig_dl_manifest = (dl / "manifest.json").read_bytes()

    # 1. Bucket-swapped summary.json audit_status_counts (sum still == 1000, manifest re-signed)
    summary_path = gen / "summary.json"
    orig_summary = summary_path.read_bytes()
    summary_data = json.loads(orig_summary.decode("utf-8"))
    summary_data["audit_status_counts"]["Verified / Low Risk"] -= 10
    summary_data["audit_status_counts"]["Retracted / Major Data Error"] += 10
    summary_path.write_text(json.dumps(summary_data, indent=2) + "\n", encoding="utf-8")
    _resign_generated_manifest(gen, ["summary.json"])
    with pytest.raises(ValueError, match="audit_status_counts mismatch"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    summary_path.write_bytes(orig_summary)
    (gen / "manifest.json").write_bytes(orig_gen_manifest)

    # 2. Bucket-swapped audit-summary.json flag_code_counts (sum still == 865, manifest re-signed)
    audit_sum_path = gen / "audit-summary.json"
    orig_audit_sum = audit_sum_path.read_bytes()
    audit_sum_data = json.loads(orig_audit_sum.decode("utf-8"))
    codes = list(audit_sum_data["flag_code_counts"].keys())
    audit_sum_data["flag_code_counts"][codes[0]] -= 5
    audit_sum_data["flag_code_counts"][codes[1]] += 5
    audit_sum_path.write_text(json.dumps(audit_sum_data, indent=2) + "\n", encoding="utf-8")
    _resign_generated_manifest(gen, ["audit-summary.json"])
    with pytest.raises(ValueError, match="flag_code_counts mismatch"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    audit_sum_path.write_bytes(orig_audit_sum)
    (gen / "manifest.json").write_bytes(orig_gen_manifest)

    # 3. Falsified data/generated/manifest.json counts & record_count
    gm = json.loads(orig_gen_manifest.decode("utf-8"))
    gm["counts"]["corpus_papers"] = 999
    (gen / "manifest.json").write_text(json.dumps(gm, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="counts mismatch"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)

    gm = json.loads(orig_gen_manifest.decode("utf-8"))
    gm["artifacts"][0]["record_count"] = 999999
    (gen / "manifest.json").write_text(json.dumps(gm, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="record_count mismatch"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    (gen / "manifest.json").write_bytes(orig_gen_manifest)

    # 4. Falsified public/data/downloads/manifest.json record_count
    dm = json.loads(orig_dl_manifest.decode("utf-8"))
    dm["files"][0]["record_count"] = 123
    (dl / "manifest.json").write_text(json.dumps(dm, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="record_count mismatch"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    (dl / "manifest.json").write_bytes(orig_dl_manifest)

    # 5. Mutated Pillar 6 severity (LIVE_REPLICATED_CONFIRMED: INFO -> HIGH) with index synced & manifest re-signed
    idx_path = gen / "studies-index.json"
    orig_idx = idx_path.read_bytes()
    idx_list = json.loads(orig_idx.decode("utf-8"))
    target_item = next(
        item
        for item in idx_list
        if "LIVE_REPLICATED_CONFIRMED" in item["flag_codes"]
        and item["highest_severity"] in {"INFO", "LOW", "MEDIUM"}
    )
    shard_rel = f"studies-shards/shard-{target_item['shard']}.json"
    shard_path = gen / shard_rel
    orig_shard = shard_path.read_bytes()
    shard_map = json.loads(orig_shard.decode("utf-8"))
    dossier = shard_map[target_item["slug"]]
    for flag in dossier["flags"]:
        if flag["code"] == "LIVE_REPLICATED_CONFIRMED":
            flag["severity"] = "HIGH"
    dossier["highest_severity"] = "HIGH"
    target_item["highest_severity"] = "HIGH"
    shard_path.write_text(json.dumps(shard_map, indent=2) + "\n", encoding="utf-8")
    idx_path.write_text(json.dumps(idx_list, indent=2) + "\n", encoding="utf-8")
    _resign_generated_manifest(gen, [shard_rel, "studies-index.json"])
    with pytest.raises(ValueError, match="Pillar 6 mismatch"):
        validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
    shard_path.write_bytes(orig_shard)
    idx_path.write_bytes(orig_idx)
    (gen / "manifest.json").write_bytes(orig_gen_manifest)

    # 6. Unexpected stale/partial files rejected by validator
    for stale_path in (gen / ".summary.json.abc.tmp", gen / "stale.json", dl / "stale.csv"):
        stale_path.write_text("stale", encoding="utf-8")
        with pytest.raises(ValueError, match="Unexpected stale/partial files"):
            validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)
        stale_path.unlink()

    assert validate_all_outputs(gen, dl, evolution_path=EVOLUTION_PATH)["studies"] == 1000


def test_stale_and_partial_file_cleanup_preserves_evolution_json(tmp_path: Path) -> None:
    """compile_all MUST prune stale/partial files while NEVER touching evolution.json inode/mtime."""
    gen = tmp_path / "generated"
    dl = tmp_path / "downloads"
    (gen / "studies-shards").mkdir(parents=True, exist_ok=True)
    (gen / "replications").mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)

    evo_local = gen / "evolution.json"
    shutil.copy2(EVOLUTION_PATH, evo_local)
    os.utime(evo_local, (1700000000, 1700000000))
    evo_stat_before = evo_local.stat()
    evo_sha_before = hashlib.sha256(evo_local.read_bytes()).hexdigest()

    stale_paths = [
        gen / "studies-shards" / "shard-99.json",
        gen / "replications" / "rep-99-stale.json",
        gen / "stale.json",
        gen / ".summary.json.abc.tmp",
        dl / "stale.csv",
        dl / ".manifest.json.abc.tmp",
    ]
    for path in stale_paths:
        path.write_text('{"stale": true}\n', encoding="utf-8")

    res = compile_all(
        intermediate_dir=INTERMEDIATE_DIR,
        generated_dir=gen,
        downloads_dir=dl,
    )
    assert res["status"] == "ok"
    assert res["studies"] == 1000

    for path in stale_paths:
        assert not path.exists(), f"Stale file was not pruned: {path}"

    evo_stat_after = evo_local.stat()
    assert evo_stat_after.st_ino == evo_stat_before.st_ino
    assert evo_stat_after.st_mtime_ns == evo_stat_before.st_mtime_ns
    assert hashlib.sha256(evo_local.read_bytes()).hexdigest() == evo_sha_before
    assert validate_all_outputs(gen, dl)["studies"] == 1000
