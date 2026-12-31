"""Isolated Positive + 25 Negative Mutation Self-Test Orchestrator strictly inside TemporaryDirectory()."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from selftest.fixture_generator import generate_synthetic_workspace
from selftest.mock_server import MockBroadsheetServer
from selftest.mutations import MUTATIONS, MutationSpec, copy_workspace

SUITE_DIR = Path(__file__).resolve().parent.parent
RUNNER_SCRIPT = SUITE_DIR / "run_e2e.py"


def _invoke_runner(args: list[str], clean_base_url_env: bool = False) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/opt/ms-playwright")
    if clean_base_url_env:
        env.pop("E2E_BASE_URL", None)
    return subprocess.run(
        [sys.executable, str(RUNNER_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
    )


def run_selftest(json_report: Path | None = None, timeout: float = 30.0) -> int:
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "positive_full_all": {},
        "positive_live_mode": {},
        "mutations": [],
        "escaped_mutations": [],
        "exit_code": 0,
        "status": "PASSED",
    }

    with tempfile.TemporaryDirectory(prefix="econ_canon_e2e_selftest_") as tmp_str:
        tmp_root = Path(tmp_str)
        base_ws = generate_synthetic_workspace(tmp_root / "clean_ws")
        print(f"[SELFTEST] Generated clean synthetic workspace in {base_ws.root}", flush=True)

        # ------------------------------------------------------------------
        # Phase 1A: Positive Full 4-Tier Self-Test (--tier all --mode all)
        # ------------------------------------------------------------------
        with MockBroadsheetServer(base_ws) as srv:
            pos_all_json = tmp_root / "pos_all.json"
            print(f"[SELFTEST] Phase 1A: Running FULL 4-tier suite (--mode all) against {srv.base_url} ...", flush=True)
            t_p1 = time.perf_counter()
            res_all = _invoke_runner(
                [
                    "--tier",
                    "all",
                    "--mode",
                    "all",
                    "--base-url",
                    srv.base_url,
                    "--data-dir",
                    str(base_ws.data_dir),
                    "--downloads-dir",
                    str(base_ws.downloads_dir),
                    "--src-dir",
                    str(base_ws.src_dir),
                    "--timeout",
                    str(timeout),
                    "--json-report",
                    str(pos_all_json),
                ]
            )
            p1_data = json.loads(pos_all_json.read_text(encoding="utf-8")) if pos_all_json.is_file() else {}
            report["positive_full_all"] = {
                "exit_code": res_all.returncode,
                "duration_s": round(time.perf_counter() - t_p1, 2),
                "counts": p1_data.get("counts"),
                "by_tier": p1_data.get("by_tier"),
                "status": p1_data.get("status"),
            }
            if res_all.returncode != 0:
                print("[SELFTEST FAIL] Phase 1A Positive Full 4-Tier run FAILED!", file=sys.stderr, flush=True)
                print(res_all.stdout[-3000:], file=sys.stderr, flush=True)
                print(res_all.stderr[-2000:], file=sys.stderr, flush=True)
                report["exit_code"] = 1
                report["status"] = "FAILED_POSITIVE_ALL"
                if json_report:
                    json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                return 1

            counts = p1_data["counts"]
            by_tier = p1_data["by_tier"]
            assert counts["skipped"] == 0 and counts["failed"] == 0 and counts["errors"] == 0
            for tname in ("tier1", "tier2", "tier3", "tier4"):
                assert by_tier[tname]["passed"] > 0, f"{tname} had 0 passing tests!"
            print(
                f"[SELFTEST PASS] Phase 1A: {counts['passed']}/{counts['total']} passed "
                f"(0 skipped, {report['positive_full_all']['duration_s']}s) | "
                + ", ".join(f"{k}={v['passed']}" for k, v in by_tier.items()),
                flush=True,
            )

            # ------------------------------------------------------------------
            # Phase 1B: Positive Remote Live-Mode Self-Test (--tier all --mode live)
            # ------------------------------------------------------------------
            pos_live_json = tmp_root / "pos_live.json"
            print(f"[SELFTEST] Phase 1B: Running REMOTE-ONLY suite (--mode live) against {srv.base_url} ...", flush=True)
            t_p2 = time.perf_counter()
            res_live = _invoke_runner(
                [
                    "--tier",
                    "all",
                    "--mode",
                    "live",
                    "--base-url",
                    srv.base_url,
                    "--timeout",
                    str(timeout),
                    "--json-report",
                    str(pos_live_json),
                ]
            )
            p2_data = json.loads(pos_live_json.read_text(encoding="utf-8")) if pos_live_json.is_file() else {}
            report["positive_live_mode"] = {
                "exit_code": res_live.returncode,
                "duration_s": round(time.perf_counter() - t_p2, 2),
                "counts": p2_data.get("counts"),
                "by_tier": p2_data.get("by_tier"),
                "status": p2_data.get("status"),
            }
            if res_live.returncode != 0 or p2_data.get("counts", {}).get("skipped", 1) != 0:
                print("[SELFTEST FAIL] Phase 1B Positive Live-Mode run FAILED!", file=sys.stderr, flush=True)
                print(res_live.stdout[-3000:], file=sys.stderr, flush=True)
                print(res_live.stderr[-2000:], file=sys.stderr, flush=True)
                report["exit_code"] = 1
                report["status"] = "FAILED_POSITIVE_LIVE"
                if json_report:
                    json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                return 1
            c_live = p2_data["counts"]
            print(
                f"[SELFTEST PASS] Phase 1B (--mode live): {c_live['passed']}/{c_live['total']} passed "
                f"(0 skipped, {report['positive_live_mode']['duration_s']}s)",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Phase 2: 25 Negative Mutation Tests (ALL MUST FAIL / EXIT NON-ZERO)
        # ------------------------------------------------------------------
        print(f"[SELFTEST] Phase 2: Running {len(MUTATIONS)} Negative Mutation Checks ...", flush=True)
        escaped: list[str] = []

        for idx, mut in enumerate(MUTATIONS, start=1):
            t_m = time.perf_counter()
            ws_for_mut = base_ws
            if mut.mutate_workspace is not None:
                ws_for_mut = copy_workspace(base_ws, tmp_root / f"mut_{idx:02d}")
                mut.mutate_workspace(ws_for_mut)

            def _run_mut_cmd(base_url_val: str | None) -> subprocess.CompletedProcess[str]:
                cmd = ["--tier", mut.tier, "--mode", mut.mode, "--timeout", str(timeout)]
                if mut.mode in ("data", "all"):
                    cmd.extend(["--data-dir", str(ws_for_mut.data_dir), "--downloads-dir", str(ws_for_mut.downloads_dir)])
                if mut.mode in ("web", "all"):
                    cmd.extend(["--src-dir", str(ws_for_mut.src_dir)])
                if base_url_val and not mut.omit_base_url:
                    cmd.extend(["--base-url", base_url_val])
                if mut.require_live_vercel:
                    cmd.append("--require-live-vercel")
                if mut.k_filter:
                    cmd.extend(["-k", mut.k_filter])
                return _invoke_runner(cmd, clean_base_url_env=mut.omit_base_url)

            if mut.mode == "data" or mut.omit_base_url:
                res = _run_mut_cmd(None)
            else:
                with MockBroadsheetServer(ws_for_mut, faults=mut.server_faults) as m_srv:
                    res = _run_mut_cmd(m_srv.base_url)

            dur = round(time.perf_counter() - t_m, 2)
            killed = (
                (res.returncode == mut.expected_exit)
                if mut.expected_exit is not None
                else (res.returncode != 0)
            )
            entry = {
                "mutation_id": mut.mutation_id,
                "description": mut.description,
                "expected_exit": mut.expected_exit,
                "actual_exit": res.returncode,
                "killed": killed,
                "duration_s": dur,
            }
            report["mutations"].append(entry)
            tag = "KILLED" if killed else "ESCAPED"
            print(f"  [{tag}] {mut.mutation_id} (exit={res.returncode}, expected={mut.expected_exit}, {dur}s)", flush=True)
            if not killed:
                escaped.append(mut.mutation_id)
                print(f"    STDOUT: {res.stdout[-800:]}", file=sys.stderr, flush=True)
                print(f"    STDERR: {res.stderr[-800:]}", file=sys.stderr, flush=True)

    report["escaped_mutations"] = escaped
    report["total_duration_s"] = round(time.perf_counter() - t0, 2)
    if escaped:
        report["exit_code"] = 3
        report["status"] = "FAILED_MUTATION_ESCAPE"
        print(f"[SELFTEST ERROR] {len(escaped)} mutation(s) ESCAPED detection: {escaped}", file=sys.stderr, flush=True)
    else:
        report["exit_code"] = 0
        report["status"] = "PASSED"
        print(
            f"[SELFTEST COMPLETE] 100% Positive PASS (all + live, 0 skips) AND "
            f"{len(MUTATIONS)}/{len(MUTATIONS)} Negative Mutations KILLED in {report['total_duration_s']}s!",
            flush=True,
        )

    if json_report:
        json_report.parent.mkdir(parents=True, exist_ok=True)
        json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return int(report["exit_code"])
