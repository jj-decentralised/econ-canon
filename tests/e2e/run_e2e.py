#!/usr/bin/env python3
"""Unified Zero-Silent-Skip CLI runner for the econ-canon opaque-box 4-tier E2E test suite."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# MUST run BEFORE any Playwright import
if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH") and Path("/opt/ms-playwright").is_dir():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/ms-playwright"

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

import httpx
import pytest

DEFAULT_REPO_ROOT = Path("/home/antigravity/econ-canon")
DEFAULT_DATA_DIR = DEFAULT_REPO_ROOT / "data" / "generated"
DEFAULT_DOWNLOADS_DIR = DEFAULT_REPO_ROOT / "public" / "data" / "downloads"
DEFAULT_SRC_DIR = DEFAULT_REPO_ROOT / "src"


class JsonReportPlugin:
    """In-process pytest plugin capturing exact counts, per-tier buckets, failures, and skips."""

    def __init__(self) -> None:
        self.outcomes: dict[str, dict[str, Any]] = {}
        self.by_tier: dict[str, dict[str, int]] = {
            f"tier{i}": {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
            for i in range(1, 5)
        }
        self.failures: list[dict[str, Any]] = []
        self.skipped_tests: list[dict[str, Any]] = []

    def _detect_tier(self, keywords: dict[str, Any]) -> str:
        for i in range(1, 5):
            key = f"tier{i}"
            if key in keywords:
                return key
        return "tier1"

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        nodeid = report.nodeid
        tier = self._detect_tier(getattr(report, "keywords", {}))

        if report.when == "setup":
            if report.failed:
                self.outcomes[nodeid] = {"tier": tier, "outcome": "error"}
                self.failures.append(
                    {
                        "nodeid": nodeid,
                        "tier": tier,
                        "phase": "setup",
                        "message": str(report.longrepr)[:1500],
                    }
                )
            elif report.skipped:
                self.outcomes[nodeid] = {"tier": tier, "outcome": "skipped"}
                self.skipped_tests.append(
                    {"nodeid": nodeid, "tier": tier, "reason": str(report.longrepr)[:400]}
                )
        elif report.when == "call":
            if report.passed:
                self.outcomes[nodeid] = {"tier": tier, "outcome": "passed"}
            elif report.failed:
                self.outcomes[nodeid] = {"tier": tier, "outcome": "failed"}
                self.failures.append(
                    {
                        "nodeid": nodeid,
                        "tier": tier,
                        "phase": "call",
                        "message": str(report.longrepr)[:1500],
                    }
                )
            elif report.skipped:
                self.outcomes[nodeid] = {"tier": tier, "outcome": "skipped"}
                self.skipped_tests.append(
                    {"nodeid": nodeid, "tier": tier, "reason": str(report.longrepr)[:400]}
                )
        elif report.when == "teardown" and report.failed:
            self.outcomes[nodeid] = {"tier": tier, "outcome": "error"}
            self.failures.append(
                {
                    "nodeid": nodeid,
                    "tier": tier,
                    "phase": "teardown",
                    "message": str(report.longrepr)[:1500],
                }
            )

    def summarize(self) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
        counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
        for bucket in self.by_tier.values():
            for k in bucket:
                bucket[k] = 0
        for rec in self.outcomes.values():
            counts["total"] += 1
            tier = rec["tier"]
            outcome = rec["outcome"]
            if outcome == "passed":
                counts["passed"] += 1
                self.by_tier[tier]["passed"] += 1
            elif outcome == "failed":
                counts["failed"] += 1
                self.by_tier[tier]["failed"] += 1
            elif outcome == "error":
                counts["errors"] += 1
                self.by_tier[tier]["errors"] += 1
            elif outcome == "skipped":
                counts["skipped"] += 1
                self.by_tier[tier]["skipped"] += 1
        return counts, self.by_tier


def build_marker_expression(tier: str, mode: str) -> str:
    tier_expr = "tier1 or tier2 or tier3 or tier4" if tier == "all" else f"tier{tier}"
    if mode == "all":
        return f"({tier_expr}) and (data or web)"
    if mode == "data":
        return f"({tier_expr}) and data and not web"
    if mode == "web":
        return f"({tier_expr}) and web and not data"
    if mode == "live":
        return f"({tier_expr}) and ((web and not local_src_only and not data) or (data_public and not web))"
    raise ValueError(f"Unknown mode: {mode!r}")


def _write_json_report(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _classify_url(base_url: str | None) -> tuple[bool, bool, str]:
    if not base_url:
        return False, False, "data_only"
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    is_local = host in {"localhost", "127.0.0.1", "::1"}
    is_live_https = parsed.scheme == "https" and not is_local
    target_type = "live_vercel" if is_live_https else "local_server"
    return is_local, is_live_https, target_type


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="econ-canon Opaque-Box 4-Tier E2E Test Suite Runner (Zero-Silent-Skip)",
    )
    parser.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        default="all",
        help="Tier to execute (default: all).",
    )
    parser.add_argument(
        "--mode",
        choices=("data", "web", "live", "all"),
        default="all",
        help="Execution mode: data | web | live | all (default: all).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("E2E_BASE_URL", ""),
        help="Target web URL (env E2E_BASE_URL fallback; mandatory for web/live/all).",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Path to data/generated directory (mandatory for data/all).",
    )
    parser.add_argument(
        "--downloads-dir",
        default=str(DEFAULT_DOWNLOADS_DIR),
        help="Path to public/data/downloads directory (mandatory for data/all).",
    )
    parser.add_argument(
        "--src-dir",
        default=str(DEFAULT_SRC_DIR),
        help="Path to Next.js src/ directory (mandatory for web/all).",
    )
    parser.add_argument(
        "--require-live-vercel",
        action="store_true",
        default=False,
        help="Fail exit 2 if --base-url is localhost or non-HTTPS; enforce strict Vercel edge checks.",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        default=False,
        help="Run isolated Positive + 25 Negative Mutation self-test in TemporaryDirectory().",
    )
    parser.add_argument(
        "--json-report",
        default=None,
        help="Write structured JSON execution report to path.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Timeout in seconds for HTTP and Playwright operations (default: 30.0).",
    )
    parser.add_argument(
        "-k",
        dest="filter_expr",
        default=None,
        help="Optional pytest -k filter expression.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", default=False)
    parser.add_argument("-x", "--exitfirst", action="store_true", default=False)
    return parser.parse_args(argv)


def run_suite(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    report_path = Path(args.json_report) if args.json_report else None

    if args.selftest:
        from selftest.run_selftest import run_selftest

        return run_selftest(json_report=report_path, timeout=args.timeout)

    base_url = (args.base_url or "").strip().rstrip("/") or None
    is_local, is_live_https, target_type = _classify_url(base_url)

    invocation = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tier": args.tier,
        "mode": args.mode,
        "base_url": base_url,
        "data_dir": args.data_dir if args.mode in ("data", "all") else None,
        "downloads_dir": args.downloads_dir if args.mode in ("data", "all") else None,
        "src_dir": args.src_dir if args.mode in ("web", "all") else None,
        "require_live_vercel": args.require_live_vercel,
        "timeout": args.timeout,
        "filter_expr": args.filter_expr,
    }

    def _preflight_fail(reason: str) -> int:
        print(f"[E2E PREFLIGHT ERROR] {reason}", file=sys.stderr)
        payload = {
            "invocation": invocation,
            "target_type": target_type,
            "live_vercel_checks_executed": False,
            "counts": {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0},
            "by_tier": {
                f"tier{i}": {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
                for i in range(1, 5)
            },
            "failures": [{"nodeid": "<preflight>", "tier": "preflight", "phase": "preflight", "message": reason}],
            "skipped_tests": [],
            "duration_s": round(time.perf_counter() - t0, 3),
            "exit_code": 2,
            "status": "FAILED_PREFLIGHT",
        }
        _write_json_report(report_path, payload)
        return 2

    # --- Preflight Validation (NO SILENT SKIPS!) ---
    if args.mode in ("data", "all"):
        if not Path(args.data_dir).is_dir():
            return _preflight_fail(f"--data-dir does not exist or is not a directory: {args.data_dir}")
        if not Path(args.downloads_dir).is_dir():
            return _preflight_fail(
                f"--downloads-dir does not exist or is not a directory: {args.downloads_dir}"
            )

    if args.mode in ("web", "all"):
        if not Path(args.src_dir).is_dir():
            return _preflight_fail(f"--src-dir does not exist or is not a directory: {args.src_dir}")

    if args.mode in ("web", "live", "all"):
        if not base_url or not (base_url.startswith("http://") or base_url.startswith("https://")):
            return _preflight_fail(
                f"--base-url (or E2E_BASE_URL) is mandatory in --mode {args.mode} and must start with http:// or https://. "
                "Pass --base-url <url>, or use --mode data for data-only verification."
            )
        if args.require_live_vercel and not is_live_https:
            return _preflight_fail(
                f"--require-live-vercel requires a non-localhost https:// URL; got {base_url!r}"
            )
        # Live reachability preflight
        try:
            with httpx.Client(
                timeout=min(args.timeout, 15.0),
                follow_redirects=True,
                verify=is_live_https,
                headers={"User-Agent": "EconCanonE2E/1.0"},
            ) as probe_client:
                resp = probe_client.get(f"{base_url}/")
            if resp.status_code >= 400:
                return _preflight_fail(
                    f"Preflight GET {base_url}/ returned HTTP {resp.status_code}; server must be healthy."
                )
        except Exception as exc:
            return _preflight_fail(f"Preflight GET {base_url}/ failed: {exc}")
    elif args.require_live_vercel:
        return _preflight_fail("--require-live-vercel cannot be used in --mode data")

    # --- Build pytest arguments ---
    marker_expr = build_marker_expression(args.tier, args.mode)
    pytest_args: list[str] = [
        str(SUITE_DIR),
        "-c",
        str(SUITE_DIR / "pyproject.toml"),
        "-m",
        marker_expr,
        "--e2e-mode",
        args.mode,
        "--e2e-timeout",
        str(args.timeout),
    ]
    if base_url:
        pytest_args.extend(["--e2e-base-url", base_url])
    if args.mode in ("data", "all"):
        pytest_args.extend(["--e2e-data-dir", str(Path(args.data_dir).resolve())])
        pytest_args.extend(["--e2e-downloads-dir", str(Path(args.downloads_dir).resolve())])
    if args.mode in ("web", "all"):
        pytest_args.extend(["--e2e-src-dir", str(Path(args.src_dir).resolve())])
    if args.require_live_vercel:
        pytest_args.append("--e2e-require-live-vercel")
    if args.filter_expr:
        pytest_args.extend(["-k", args.filter_expr])
    if args.verbose:
        pytest_args.append("-v")
    if args.exitfirst:
        pytest_args.append("-x")

    plugin = JsonReportPlugin()
    pytest_rc = int(pytest.main(pytest_args, plugins=[plugin]))
    counts, by_tier = plugin.summarize()

    # Post-run anti-cheating gate
    if counts["total"] == 0:
        exit_code = 2
        status = "FAILED_NO_TESTS_COLLECTED"
        print("[E2E ANTI-SKIP ERROR] Zero tests collected for requested filter/tier/mode!", file=sys.stderr)
    elif counts["skipped"] > 0:
        exit_code = 1
        status = "FAILED_UNEXPECTED_SKIPS"
        print(
            f"[E2E ANTI-SKIP ERROR] {counts['skipped']} test(s) were skipped (ZERO skips allowed):",
            file=sys.stderr,
        )
        for sk in plugin.skipped_tests:
            print(f"  SKIPPED: {sk['nodeid']} — {sk['reason']}", file=sys.stderr)
    elif counts["failed"] > 0 or counts["errors"] > 0 or pytest_rc != 0:
        exit_code = 1
        status = "FAILED"
    else:
        exit_code = 0
        status = "PASSED"

    s8_executed = any("test_t4_s8" in nodeid for nodeid in plugin.outcomes)
    live_vercel_checks_executed = bool(
        (is_live_https or args.require_live_vercel)
        and s8_executed
    )

    payload = {
        "invocation": invocation,
        "target_type": target_type,
        "live_vercel_checks_executed": live_vercel_checks_executed,
        "counts": counts,
        "by_tier": by_tier,
        "failures": plugin.failures,
        "skipped_tests": plugin.skipped_tests,
        "duration_s": round(time.perf_counter() - t0, 3),
        "exit_code": exit_code,
        "status": status,
    }
    _write_json_report(report_path, payload)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_suite())
