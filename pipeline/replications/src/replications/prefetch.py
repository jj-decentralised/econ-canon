"""Manifest prefetch runner and offline SHA-256 cache verifier for all 215 live artifacts.

Usage:
    .venv/bin/python -m replications.prefetch
    .venv/bin/python -m replications.prefetch --providers fred,imf --force
    .venv/bin/python -m replications.prefetch --verify-only
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from replications.config import (
    BIS_FLOWS,
    FRED_SERIES,
    IMF_INDICATORS,
    KEN_FRENCH_DATASETS,
    OWID_SLUGS,
    WORLDBANK_INDICATORS,
)
from replications.providers import academic, bis, fred, imf, owid, worldbank
from replications.providers.cache import RegistryStore, sha256_bytes
from replications.schemas import DataSourceMeta

ALL_PROVIDER_GROUPS: tuple[str, ...] = (
    "fred",
    "worldbank",
    "imf",
    "bis",
    "owid",
    "academic",
)


def expected_manifest_keys(
    providers: Sequence[str] | None = None,
) -> list[str]:
    """Return exact expected `fetch_registry.json` keys (215 total across all 6 families)."""
    selected = (
        tuple(p.strip().lower() for p in providers)
        if providers is not None
        else ALL_PROVIDER_GROUPS
    )
    keys: list[str] = []
    if "fred" in selected:
        keys.extend(f"FRED:{sid}" for sid in FRED_SERIES)
    if "worldbank" in selected:
        keys.append("World Bank:_countries_meta")
        keys.extend(f"World Bank:{ind}:all:1960:2026" for ind in WORLDBANK_INDICATORS)
    if "imf" in selected:
        keys.append("IMF:_countries_meta")
        keys.extend(f"IMF:{ind}" for ind in IMF_INDICATORS)
    if "bis" in selected:
        keys.extend(f"BIS:{flow}" for flow in BIS_FLOWS)
    if "owid" in selected:
        keys.extend(f"OWID:{slug}" for slug in OWID_SLUGS)
    if "academic" in selected:
        keys.extend(f"Ken French:{ds}" for ds in KEN_FRENCH_DATASETS)
        keys.append("Shiller:sp500")
        keys.append("JST Macrohistory:JSTdatasetR6")
    return keys


def verify_cache(
    *,
    cache_dir: Path | None = None,
    providers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Pure offline integrity check verifying every expected artifact's existence, size & SHA-256."""
    store = RegistryStore(cache_dir=cache_dir)
    registry = store.load_all()
    expected = expected_manifest_keys(providers)

    missing: list[str] = []
    errors: list[str] = []
    verified = 0

    for key in expected:
        entry = registry.get(key)
        if entry is None:
            missing.append(key)
            continue
        try:
            meta = DataSourceMeta.model_validate(entry)
        except Exception as exc:
            errors.append(f"{key}: invalid DataSourceMeta ({exc})")
            continue

        raw_file = store.resolve_raw_path(meta.raw_path)
        if not raw_file.is_file():
            errors.append(f"{key}: raw_path missing on disk ({meta.raw_path})")
            continue
        raw_bytes = raw_file.read_bytes()
        if len(raw_bytes) != meta.byte_size:
            errors.append(
                f"{key}: byte_size mismatch (disk={len(raw_bytes)}, meta={meta.byte_size})"
            )
            continue
        actual_sha = sha256_bytes(raw_bytes)
        if actual_sha != meta.sha256:
            errors.append(
                f"{key}: sha256 mismatch (disk={actual_sha[:12]}..., meta={meta.sha256[:12]}...)"
            )
            continue
        if meta.observation_count <= 0:
            errors.append(f"{key}: observation_count={meta.observation_count} <= 0")
            continue
        verified += 1

    ok = len(missing) == 0 and len(errors) == 0 and verified == len(expected)
    return {
        "ok": ok,
        "verified_count": verified,
        "expected_count": len(expected),
        "registry_total": len(registry),
        "missing": missing,
        "errors": errors,
    }


def _run_group_pool(
    group_name: str,
    tasks: list[tuple[str, Any]],
    *,
    max_workers: int,
) -> list[str]:
    """Execute `(label, zero_arg_callable)` tasks with bounded thread concurrency."""
    failures: list[str] = []
    t0 = time.monotonic()
    completed = 0
    total = len(tasks)

    if max_workers <= 1:
        for label, fn in tasks:
            try:
                fn()
                completed += 1
                if completed % 20 == 0 or completed == total:
                    print(
                        f"[{group_name}] {completed}/{total} ok ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                failures.append(f"{label}: {exc}")
                print(f"[{group_name}] FAIL {label}: {exc}", file=sys.stderr, flush=True)
        return failures

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(fn): label for label, fn in tasks}
        for future in as_completed(future_map):
            label = future_map[future]
            try:
                future.result()
                completed += 1
                if completed % 10 == 0 or completed == total:
                    print(
                        f"[{group_name}] {completed}/{total} ok ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                failures.append(f"{label}: {exc}")
                print(f"[{group_name}] FAIL {label}: {exc}", file=sys.stderr, flush=True)
    return failures


def run_prefetch(
    *,
    providers: Sequence[str] | None = None,
    force: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Download and cache all manifest datasets across the requested provider groups."""
    selected = (
        tuple(p.strip().lower() for p in providers)
        if providers is not None
        else ALL_PROVIDER_GROUPS
    )
    invalid = [p for p in selected if p not in ALL_PROVIDER_GROUPS]
    if invalid:
        raise ValueError(
            f"Unknown provider group(s): {invalid}; valid={list(ALL_PROVIDER_GROUPS)}"
        )

    failures: list[str] = []
    t_start = time.monotonic()

    if "academic" in selected:
        tasks = [
            (
                f"Ken French:{ds}",
                lambda d=ds: academic.get_ken_french(d, force=force, cache_dir=cache_dir),
            )
            for ds in KEN_FRENCH_DATASETS
        ]
        tasks.append(
            ("Shiller:sp500", lambda: academic.get_shiller(force=force, cache_dir=cache_dir))
        )
        tasks.append(
            (
                "JST Macrohistory:JSTdatasetR6",
                lambda: academic.get_jst(force=force, cache_dir=cache_dir),
            )
        )
        failures.extend(_run_group_pool("academic", tasks, max_workers=2))

    if "bis" in selected:
        tasks = [
            (f"BIS:{fl}", lambda f=fl: bis.get_flow(f, force=force, cache_dir=cache_dir))
            for fl in BIS_FLOWS
        ]
        failures.extend(_run_group_pool("bis", tasks, max_workers=2))

    if "owid" in selected:
        tasks = [
            (f"OWID:{sl}", lambda s=sl: owid.get_chart(s, force=force, cache_dir=cache_dir))
            for sl in OWID_SLUGS
        ]
        failures.extend(_run_group_pool("owid", tasks, max_workers=2))

    if "imf" in selected:
        # Fetch country metadata first so Akamai transport detection happens cleanly once
        failures.extend(
            _run_group_pool(
                "imf-meta",
                [
                    (
                        "IMF:_countries_meta",
                        lambda: imf.get_countries_meta(force=force, cache_dir=cache_dir),
                    )
                ],
                max_workers=1,
            )
        )
        tasks = [
            (f"IMF:{ind}", lambda i=ind: imf.get_indicator(i, force=force, cache_dir=cache_dir))
            for ind in IMF_INDICATORS
        ]
        failures.extend(_run_group_pool("imf", tasks, max_workers=2))

    if "worldbank" in selected:
        failures.extend(
            _run_group_pool(
                "worldbank-meta",
                [
                    (
                        "World Bank:_countries_meta",
                        lambda: worldbank.get_countries_meta(force=force, cache_dir=cache_dir),
                    )
                ],
                max_workers=1,
            )
        )
        tasks = [
            (
                f"World Bank:{ind}",
                lambda i=ind: worldbank.get_indicator(
                    i,
                    countries="all",
                    date_range="1960:2026",
                    force=force,
                    cache_dir=cache_dir,
                ),
            )
            for ind in WORLDBANK_INDICATORS
        ]
        failures.extend(_run_group_pool("worldbank", tasks, max_workers=4))

    if "fred" in selected:
        tasks = [
            (f"FRED:{sid}", lambda s=sid: fred.get_series(s, force=force, cache_dir=cache_dir))
            for sid in FRED_SERIES
        ]
        # Strictly sequential to guarantee <= 1.82 req/s against FRED Akamai edge
        failures.extend(_run_group_pool("fred", tasks, max_workers=1))

    elapsed = time.monotonic() - t_start
    verification = verify_cache(cache_dir=cache_dir, providers=selected)
    return {
        "ok": len(failures) == 0 and verification["ok"],
        "elapsed_seconds": round(elapsed, 2),
        "failures": failures,
        "verification": verification,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prefetch and verify all 215 live macro/financial datasets into data/raw/macro/."
    )
    parser.add_argument(
        "--providers",
        type=str,
        default=None,
        help="Comma-separated subset of providers: fred,worldbank,imf,bis,owid,academic",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch datasets even if valid entries already exist in cache",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Offline integrity verification only (checks all SHA-256 checksums and disk files)",
    )
    args = parser.parse_args(argv)

    providers = (
        [p.strip().lower() for p in args.providers.split(",") if p.strip()]
        if args.providers
        else None
    )

    if args.verify_only:
        res = verify_cache(providers=providers)
        print(
            f"VERIFY: {res['verified_count']}/{res['expected_count']} artifacts verified "
            f"(registry_total={res['registry_total']})"
        )
        if res["missing"]:
            print(f"MISSING ({len(res['missing'])}): {res['missing'][:10]}", file=sys.stderr)
        if res["errors"]:
            print(f"ERRORS ({len(res['errors'])}): {res['errors'][:10]}", file=sys.stderr)
        return 0 if res["ok"] else 1

    result = run_prefetch(providers=providers, force=args.force)
    ver = result["verification"]
    print(
        f"PREFETCH DONE in {result['elapsed_seconds']}s — "
        f"{ver['verified_count']}/{ver['expected_count']} verified, "
        f"failures={len(result['failures'])}"
    )
    if result["failures"]:
        for err in result["failures"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
