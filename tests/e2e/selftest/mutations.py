"""Negative mutation specifications (M01–M25) proving every tier & CLI anti-skip gate catches real violations."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from selftest.fixture_generator import SyntheticWorkspace


@dataclass(frozen=True)
class MutationSpec:
    mutation_id: str
    description: str
    tier: str
    mode: str
    expected_exit: int | None  # None means any non-zero (typically 1); exact int enforces equality
    k_filter: str | None = None
    mutate_workspace: Callable[[SyntheticWorkspace], None] | None = None
    server_faults: dict[str, bool] = field(default_factory=dict)
    omit_base_url: bool = False
    require_live_vercel: bool = False


def copy_workspace(src: SyntheticWorkspace, dst_root: Path) -> SyntheticWorkspace:
    shutil.copytree(src.root, dst_root)
    return SyntheticWorkspace(
        root=dst_root,
        data_dir=dst_root / "data" / "generated",
        downloads_dir=dst_root / "public" / "data" / "downloads",
        src_dir=dst_root / "src",
    )


def _m01_corpus_999(ws: SyntheticWorkspace) -> None:
    p = ws.data_dir / "studies-index.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data.pop()
    p.write_text(json.dumps(data), encoding="utf-8")


def _m02_missing_evidence(ws: SyntheticWorkspace) -> None:
    p = ws.data_dir / "studies-shards" / "shard-0.json"
    shard = json.loads(p.read_text(encoding="utf-8"))
    for dossier in shard.values():
        if dossier["flags"]:
            dossier["flags"][0]["evidence"] = {}
            break
    p.write_text(json.dumps(shard), encoding="utf-8")


def _m03_critical_non_retraction(ws: SyntheticWorkspace) -> None:
    p = ws.data_dir / "studies-shards" / "shard-1.json"
    shard = json.loads(p.read_text(encoding="utf-8"))
    for dossier in shard.values():
        for fl in dossier["flags"]:
            if fl["code"] == "CORRELATION_CAUSATION_GAP":
                fl["severity"] = "CRITICAL"
                p.write_text(json.dumps(shard), encoding="utf-8")
                return


def _m04_missing_owid(ws: SyntheticWorkspace) -> None:
    for p in [ws.data_dir / "replications-index.json", ws.downloads_dir / "replications-70.json"]:
        arr = json.loads(p.read_text(encoding="utf-8"))
        for r in arr:
            r["providers"] = ["FRED" if pr == "OWID" else pr for pr in r["providers"]]
        p.write_text(json.dumps(arr), encoding="utf-8")
    for det_p in (ws.data_dir / "replications").glob("*.json"):
        det = json.loads(det_p.read_text(encoding="utf-8"))
        det["providers"] = ["FRED" if pr == "OWID" else pr for pr in det["providers"]]
        for src in det["data_sources"]:
            if src["provider"] == "OWID":
                src["provider"] = "FRED"
                src["url"] = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"
        det_p.write_text(json.dumps(det), encoding="utf-8")


def _m05_nan_in_rep(ws: SyntheticWorkspace) -> None:
    p = ws.data_dir / "replications" / "rep-01-solow-tfp-growth.json"
    raw = p.read_text(encoding="utf-8")
    raw = raw.replace('"modern_estimate": 0.78', '"modern_estimate": NaN', 1)
    p.write_text(raw, encoding="utf-8")


def _m06_pre1995_low_ref(ws: SyntheticWorkspace) -> None:
    p = ws.data_dir / "studies-shards" / "shard-0.json"
    shard = json.loads(p.read_text(encoding="utf-8"))
    solow = shard["solow-1956-contribution-theory-economic-growth"]
    solow["flags"].append(
        {
            "code": "LOW_REFERENCE_RESOLUTION",
            "pillar": "Reference Integrity",
            "severity": "LOW",
            "epistemic_tier": "Automated Bibliographic / Reference Check",
            "title": "Injected illegal pre-1995 reference penalty",
            "summary": "Illegally penalised a 1956 classic paper for low DOI resolution.",
            "recommended_change": "Should never appear on pre-1995 paper.",
            "evidence": {"pub_year": 1956, "resolved_ratio": 0.1},
            "source_urls": ["https://api.crossref.org/works/10.2307/1884513"],
        }
    )
    solow["flag_codes"].append("LOW_REFERENCE_RESOLUTION")
    solow["flag_count"] = len(solow["flags"])
    p.write_text(json.dumps(shard), encoding="utf-8")


def _m07_truncate_csv(ws: SyntheticWorkspace) -> None:
    p = ws.downloads_dir / "corpus-1000.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines[:951]) + "\n", encoding="utf-8")


def _m08_broken_sha256(ws: SyntheticWorkspace) -> None:
    p = ws.downloads_dir / "manifest.json"
    mf = json.loads(p.read_text(encoding="utf-8"))
    orig = mf["files"]["corpus-1000.csv"]["sha256"]
    mf["files"]["corpus-1000.csv"]["sha256"] = ("a" if orig[0] != "a" else "b") + orig[1:]
    p.write_text(json.dumps(mf), encoding="utf-8")


def _m09_unlinked_rep(ws: SyntheticWorkspace) -> None:
    p = ws.data_dir / "replications-index.json"
    arr = json.loads(p.read_text(encoding="utf-8"))
    for r in arr:
        if r["id"] == "REP-05":
            r["paper_slug"] = None
            break
    p.write_text(json.dumps(arr), encoding="utf-8")


def _m10_amber_src(ws: SyntheticWorkspace) -> None:
    p = ws.src_dir / "app" / "globals.css"
    p.write_text(p.read_text(encoding="utf-8") + "\n.bad-alert { color: #F59E0B; }\n", encoding="utf-8")


def _m13_edge_runtime_src(ws: SyntheticWorkspace) -> None:
    p = ws.src_dir / "app" / "layout.tsx"
    p.write_text('export const runtime = "edge";\n' + p.read_text(encoding="utf-8"), encoding="utf-8")


def _m21_clean_zero_flag_regime_shifted(ws: SyntheticWorkspace) -> None:
    shard_p = ws.data_dir / "studies-shards" / "shard-1.json"
    shard = json.loads(shard_p.read_text(encoding="utf-8"))
    target_slug = None
    for slug, dossier in shard.items():
        if (
            dossier.get("flag_count") == 0
            and not dossier.get("flags")
            and dossier.get("replication_slug") is None
            and dossier.get("replication_verdict") is None
        ):
            dossier["audit_status"] = "Regime Shifted / Method Flags"
            target_slug = slug
            break
    assert target_slug is not None, "No clean 0-flag unreplicated paper found in shard-1.json"
    shard_p.write_text(json.dumps(shard), encoding="utf-8")

    idx_p = ws.data_dir / "studies-index.json"
    idx_arr = json.loads(idx_p.read_text(encoding="utf-8"))
    for row in idx_arr:
        if row["slug"] == target_slug:
            row["audit_status"] = "Regime Shifted / Method Flags"
            break
    idx_p.write_text(json.dumps(idx_arr), encoding="utf-8")


def _m22_paper_level_live_defamation(ws: SyntheticWorkspace) -> None:
    paper_rows: list[dict[str, object]] = []
    mutated = False
    for i in range(10):
        shard = json.loads((ws.data_dir / "studies-shards" / f"shard-{i}.json").read_text(encoding="utf-8"))
        for d in shard.values():
            if not d["flags"]:
                continue
            flags_copy = [dict(fl) for fl in d["flags"]]
            highest_sev = d["highest_severity"]
            if not mutated:
                for fl in flags_copy:
                    if fl["code"] == "CORRELATION_CAUSATION_GAP":
                        fl["severity"] = "CRITICAL"
                        fl["summary"] = "This paper contains fabricated data."
                        highest_sev = "CRITICAL"
                        mutated = True
                        break
            paper_rows.append(
                {
                    "slug": d["slug"],
                    "paper_doi": d["doi"],
                    "audit_status": d["audit_status"],
                    "flag_count": len(flags_copy),
                    "highest_severity": highest_sev,
                    "flag_codes": [fl["code"] for fl in flags_copy],
                    "flags": flags_copy,
                }
            )
    assert mutated, "No CORRELATION_CAUSATION_GAP flag found to mutate in M22"
    af_json_p = ws.downloads_dir / "audit-flags.json"
    af_json_p.write_text(json.dumps(paper_rows, indent=2) + "\n", encoding="utf-8")

    af_csv_p = ws.downloads_dir / "audit-flags.csv"
    cols = ["slug", "paper_doi", "audit_status", "flag_count", "highest_severity", "flag_codes"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in paper_rows:
        writer.writerow(
            {
                "slug": row["slug"],
                "paper_doi": row["paper_doi"],
                "audit_status": row["audit_status"],
                "flag_count": row["flag_count"],
                "highest_severity": row["highest_severity"],
                "flag_codes": ";".join(row["flag_codes"]),  # type: ignore[arg-type]
            }
        )
    af_csv_p.write_text(buf.getvalue(), encoding="utf-8")

    mf_p = ws.downloads_dir / "manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    for fname in ("audit-flags.json", "audit-flags.csv"):
        raw = (ws.downloads_dir / fname).read_bytes()
        mf["files"][fname] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
    mf_p.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")


def _m23_todo_colon_placeholder_abstract(ws: SyntheticWorkspace) -> None:
    p = ws.data_dir / "studies-shards" / "shard-0.json"
    shard = json.loads(p.read_text(encoding="utf-8"))
    mutated = False
    for dossier in shard.values():
        if int(dossier["year"]) >= 1990:
            dossier["abstract"] = (
                "TODO: replace with real abstract reconstructed from OpenAlex before release."
            )
            mutated = True
            break
    assert mutated, "No post-1990 dossier found in shard-0.json for M23"
    p.write_text(json.dumps(shard), encoding="utf-8")


MUTATIONS: list[MutationSpec] = [
    MutationSpec(
        mutation_id="M01_corpus_999_papers",
        description="Drop 1 paper from studies-index.json (999 papers)",
        tier="1",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_corpus_01",
        mutate_workspace=_m01_corpus_999,
    ),
    MutationSpec(
        mutation_id="M02_missing_audit_evidence",
        description="Clear evidence={} on an emitted AuditFlag in shard-0.json",
        tier="1",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_audit_02",
        mutate_workspace=_m02_missing_evidence,
    ),
    MutationSpec(
        mutation_id="M03_critical_on_non_retraction",
        description="Assign CRITICAL severity to CORRELATION_CAUSATION_GAP",
        tier="1",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_audit_05",
        mutate_workspace=_m03_critical_non_retraction,
    ),
    MutationSpec(
        mutation_id="M04_missing_owid_provider",
        description="Strip OWID provider across all 70 replications",
        tier="1",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_rep_02",
        mutate_workspace=_m04_missing_owid,
    ),
    MutationSpec(
        mutation_id="M05_nan_in_replication_json",
        description="Inject bare NaN into rep-01 replication JSON",
        tier="2",
        mode="data",
        expected_exit=1,
        k_filter="test_t2_rep_01",
        mutate_workspace=_m05_nan_in_rep,
    ),
    MutationSpec(
        mutation_id="M06_pre1995_penalized_low_ref",
        description="Add LOW_REFERENCE_RESOLUTION to Solow (1956) classic",
        tier="2",
        mode="data",
        expected_exit=1,
        k_filter="test_t2_audit_01",
        mutate_workspace=_m06_pre1995_low_ref,
    ),
    MutationSpec(
        mutation_id="M07_truncated_corpus_csv",
        description="Truncate public/data/downloads/corpus-1000.csv to 950 rows",
        tier="1",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_dl_02",
        mutate_workspace=_m07_truncate_csv,
    ),
    MutationSpec(
        mutation_id="M08_broken_sha256_manifest",
        description="Corrupt SHA-256 digest in downloads/manifest.json",
        tier="1",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_dl_05",
        mutate_workspace=_m08_broken_sha256,
    ),
    MutationSpec(
        mutation_id="M09_unlinked_rep_paper_slug",
        description="Set paper_slug=null on REP-05 in replications-index.json",
        tier="3",
        mode="data",
        expected_exit=1,
        k_filter="test_t3_xchk_03",
        mutate_workspace=_m09_unlinked_rep,
    ),
    MutationSpec(
        mutation_id="M10_forbidden_amber_in_src",
        description="Inject forbidden #F59E0B into synthetic src/app/globals.css",
        tier="1",
        mode="web",
        expected_exit=1,
        k_filter="test_t1_dco_08",
        mutate_workspace=_m10_amber_src,
    ),
    MutationSpec(
        mutation_id="M11_forbidden_amber_runtime_dom",
        description="Render forbidden #F59E0B amber badge in runtime DOM",
        tier="1",
        mode="web",
        expected_exit=1,
        k_filter="test_t1_dco_05",
        server_faults={"forbidden_yellow_runtime": True},
    ),
    MutationSpec(
        mutation_id="M12_box_shadow_runtime_dom",
        description="Render forbidden box-shadow on chart plates at rest",
        tier="1",
        mode="web",
        expected_exit=1,
        k_filter="test_t1_dco_06",
        server_faults={"box_shadow_runtime": True},
    ),
    MutationSpec(
        mutation_id="M13_forbidden_edge_runtime_src",
        description="Inject deprecated export const runtime = 'edge' into src/app/layout.tsx",
        tier="1",
        mode="web",
        expected_exit=1,
        k_filter="test_t1_dco_08",
        mutate_workspace=_m13_edge_runtime_src,
    ),
    MutationSpec(
        mutation_id="M14_duplicate_svg_filter_id",
        description="Emit colliding <filter id='wc-dup-shared'> across SVGs on /audit & /evolution",
        tier="2",
        mode="web",
        expected_exit=1,
        k_filter="test_t2_web_04",
        server_faults={"duplicate_filter_id": True},
    ),
    MutationSpec(
        mutation_id="M15_mobile_horizontal_overflow",
        description="Inject 920px overflowing block at 375x812 mobile viewport",
        tier="2",
        mode="web",
        expected_exit=1,
        k_filter="test_t2_web_05",
        server_faults={"mobile_overflow": True},
    ),
    MutationSpec(
        mutation_id="M16_500_on_invalid_slug",
        description="Return HTTP 500 with TypeError stack trace on unknown study slug",
        tier="2",
        mode="web",
        expected_exit=1,
        k_filter="test_t2_web_03",
        server_faults={"error_500_on_404": True},
    ),
    MutationSpec(
        mutation_id="M17_mismatched_doi_across_routes",
        description="Render wrong DOI on /replications/[slug] vs /studies/[slug]",
        tier="3",
        mode="web",
        expected_exit=1,
        k_filter="test_t3_i1",
        server_faults={"mismatch_doi_on_replication": True},
    ),
    MutationSpec(
        mutation_id="M18_broken_url_filter_and_export",
        description="Drop URL filter sync & truncate filtered CSV export on /studies",
        tier="3",
        mode="web",
        expected_exit=1,
        k_filter="test_t3_i2",
        server_faults={"break_url_filter_and_export": True},
    ),
    MutationSpec(
        mutation_id="M19_missing_base_url_anti_skip",
        description="Invoke --mode all omitting --base-url (must exit 2, never skip)",
        tier="all",
        mode="all",
        expected_exit=2,
        omit_base_url=True,
    ),
    MutationSpec(
        mutation_id="M20_require_live_vercel_on_localhost",
        description="Invoke --require-live-vercel against http://127.0.0.1 (must exit 2)",
        tier="4",
        mode="live",
        expected_exit=2,
        require_live_vercel=True,
    ),
    MutationSpec(
        mutation_id="M21_clean_zero_flag_regime_shifted",
        description="Set audit_status='Regime Shifted / Method Flags' on a clean 0-flag unreplicated paper",
        tier="all",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_audit_04 or test_t2_audit_03",
        mutate_workspace=_m21_clean_zero_flag_regime_shifted,
    ),
    MutationSpec(
        mutation_id="M22_paper_level_live_defamation",
        description="Serve paper-level audit-flags.json with CRITICAL + 'fabricated data' inside nested flags[] in --mode live",
        tier="1",
        mode="live",
        expected_exit=1,
        k_filter="test_t1_audit_05",
        mutate_workspace=_m22_paper_level_live_defamation,
    ),
    MutationSpec(
        mutation_id="M23_todo_colon_placeholder_abstract",
        description="Inject 'TODO: replace with real abstract' in a post-1990 dossier abstract",
        tier="1",
        mode="data",
        expected_exit=1,
        k_filter="test_t1_corpus_04",
        mutate_workspace=_m23_todo_colon_placeholder_abstract,
    ),
    MutationSpec(
        mutation_id="M24_nested_g_nonwhite_svg_plate",
        description="Wrap full-bleed #ECEAE4 background <rect> inside <g> in chart <svg>",
        tier="1",
        mode="web",
        expected_exit=1,
        k_filter="test_t1_dco_04",
        server_faults={"nested_g_nonwhite_svg_plate": True},
    ),
    MutationSpec(
        mutation_id="M25_missing_monogram_with_dco_div",
        description="Omit DCo monogram while rendering .dco-plate-header, .dco-chart-wrap (<title>Decentralised.co ...), and .dco-provenance",
        tier="1",
        mode="web",
        expected_exit=1,
        k_filter="test_t1_dco_03",
        server_faults={"missing_monogram_with_dco_div": True},
    ),
]
