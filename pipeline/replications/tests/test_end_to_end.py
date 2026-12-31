"""Comprehensive offline end-to-end integration test suite for Milestone M3.

Verifies:
- Lazy PEP 562 `replications.studies` registry & zero `-W error` `RuntimeWarning` under `-m`.
- Full 70-study + 4-regime `evolution.json` + 73-artifact manifest pipeline in a hard
  socket-blocked `tmp_path` sandbox with zero raw-cache (`fetch_registry.json`) or M1
  (`corpus_1000.json`, `corpus_manifest.json`) mutations.
- 100% byte-for-byte SHA-256 determinism across all 73 production artifacts.
- Strict RFC-8259 JSON hygiene (zero NaN/Infinity, zero signed `-0.0`, trailing newline, UTF-8).
- Exact 26-field `replications-index.json` & 33-field `replications_70.json` parity,
  all 70/70 window alignments (`original_window == statistics.original.window`),
  all 8 providers, all 9 themes, all 5 verdicts, `paper_slug is None`, and 70/70 M1 DOI alignment.
- Full `EvolutionData` schema, 4 contiguous regimes (`label <= 22` chars), non-empty valid
  `featured_paper_slugs`, 6 parallel bands (exact pinned callouts & truncation budgets),
  3 constant-scale small-multiples groups (unique panel slugs, locked `shared_domain`, live
  verdict parity), 9-theme scorecard reconciliation, and DCO British-English typography.
- 73/73 `replications_manifest.json` SHA-256 & byte-size reconciliation + isolated CLI entrypoints.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from replications import build_evolution, config, prefetch, run_replications, schemas, stats, studies
from replications.schemas import EvolutionData, ReplicationDetail, ReplicationSummary

EXPECTED_FETCH_REGISTRY_SHA = (
    "ffbd4ab8a14a3581d6ef20073c2258a1395012e6b7233c52a247b1385e77f5fd"
)
EXPECTED_CORPUS_SHA = "5db8a93e9a0da3033a72804bdf53b4aff58c60058cc4d9d1d436300e87a3e2fc"
EXPECTED_CORPUS_MANIFEST_SHA = (
    "ad599cdd358a3f3c5ff3349cce0868ce1ba1600c75f42c573ffca19786c2a7e5"
)

_JSON_NEG_ZERO_RE = re.compile(r":\s*-0(?:\.0+)?(?=[,\s\]}])")
_AMERICAN_SPELLING_RE = re.compile(
    r"\b("
    r"labor|globalization|urbanization|deindustrialization|decarbonization|"
    r"annualized|normalized|stabilized|deseasonalized|synchronized|dollarization|"
    r"financialization|aging|behavior|center|centers|modeling|modeled|signaling|percent"
    r")\b",
    re.IGNORECASE,
)
_ASCII_MINUS_NUM_RE = re.compile(r"(?<![A-Za-z0-9])-\d")
_EVO_ASCII_HYPHEN_DIGIT_RE = re.compile(r"(?<![A-Za-z])-\d")
_DOUBLE_NEG_RE_1 = re.compile(
    r"\u2212[\d,.]+%?(?:/yr)?(?:-hour|\s+pp|\s+percentage points?)?\s+"
    r"(?:fewer|lower|below|down|deficit|drop|decline|less|shortfall|loss|cuts)\b",
    re.IGNORECASE,
)
_DOUBLE_NEG_RE_2 = re.compile(
    r"\b(?:fewer|lower|below|down by|shifted down by|falling at|fell by|"
    r"dropped by|cuts of|cut by|decline of|declined by|deflation(?:\s+of)?)\s+\u2212[\d,.]+",
    re.IGNORECASE,
)
_M4_SLUG_RE = re.compile(r"^rep-(?:0[1-9]|[1-6][0-9]|70)-[a-z0-9]+(?:-[a-z0-9]+)*$")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fail_on_nan_inf(token: str) -> Any:
    raise AssertionError(f"Non-standard JSON numeric constant forbidden: {token!r}")


def _assert_no_neg_zero(obj: Any, path: str) -> None:
    if isinstance(obj, float):
        assert not (obj == 0.0 and math.copysign(1.0, obj) < 0.0), (
            f"Signed -0.0 forbidden at {path}"
        )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_neg_zero(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_neg_zero(v, f"{path}[{idx}]")


def _parse_iso_dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _resolve_artifact_path(rel_path: str, gen_dir: Path, inter_dir: Path) -> Path:
    if rel_path.startswith("data/generated/"):
        return gen_dir / rel_path[len("data/generated/") :]
    if rel_path.startswith("data/intermediate/"):
        return inter_dir / rel_path[len("data/intermediate/") :]
    raise AssertionError(f"Unexpected artifact path prefix: {rel_path!r}")


@pytest.fixture(scope="module")
def sandbox_pipeline_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the full 70-study + evolution + manifest pipeline once in a socket-blocked sandbox."""
    sandbox_root = tmp_path_factory.mktemp("m3_e2e_sandbox")
    tmp_gen = sandbox_root / "generated"
    tmp_inter = sandbox_root / "intermediate"

    reg_path = config.FETCH_REGISTRY_PATH
    corpus_path = config.REPO_ROOT / "data" / "intermediate" / "corpus_1000.json"
    corpus_manifest_path = config.REPO_ROOT / "data" / "intermediate" / "corpus_manifest.json"

    reg_sha_before = _sha256_file(reg_path)
    reg_mtime_before = reg_path.stat().st_mtime_ns
    corpus_sha_before = _sha256_file(corpus_path)
    corpus_manifest_sha_before = _sha256_file(corpus_manifest_path)

    mp = pytest.MonkeyPatch()

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            f"Network access strictly forbidden during offline E2E pipeline run (args={args[:2]!r})"
        )

    mp.setenv("ECON_CANON_OFFLINE", "1")
    mp.setattr(socket, "create_connection", _forbid_network)
    mp.setattr(socket.socket, "connect", _forbid_network)
    mp.setattr(httpx.Client, "get", _forbid_network)
    mp.setattr(httpx.Client, "request", _forbid_network)
    mp.setattr(urllib.request, "urlopen", _forbid_network)

    try:
        result = run_replications.run_pipeline(
            generated_dir=tmp_gen,
            intermediate_dir=tmp_inter,
            corpus_path=corpus_path,
        )
    finally:
        mp.undo()

    reg_sha_after = _sha256_file(reg_path)
    reg_mtime_after = reg_path.stat().st_mtime_ns
    corpus_sha_after = _sha256_file(corpus_path)
    corpus_manifest_sha_after = _sha256_file(corpus_manifest_path)

    return {
        "tmp_gen": tmp_gen,
        "tmp_inter": tmp_inter,
        "prod_gen": config.REPO_ROOT / "data" / "generated",
        "prod_inter": config.REPO_ROOT / "data" / "intermediate",
        "corpus_path": corpus_path,
        "result": result,
        "reg_sha_before": reg_sha_before,
        "reg_sha_after": reg_sha_after,
        "reg_mtime_before": reg_mtime_before,
        "reg_mtime_after": reg_mtime_after,
        "corpus_sha_before": corpus_sha_before,
        "corpus_sha_after": corpus_sha_after,
        "corpus_manifest_sha_before": corpus_manifest_sha_before,
        "corpus_manifest_sha_after": corpus_manifest_sha_after,
    }


def test_studies_package_lazy_pep562_registry_and_zero_warning_subprocess() -> None:
    """Verify lazy PEP 562 loading, `-W error -m` hygiene, 70 runners & single-study dispatch."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ECON_CANON_OFFLINE"] = "1"

    # 1. Importing `replications.studies` must NOT eagerly import `theme1_growth..theme9_energy`
    lazy_probe = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            (
                "import sys, replications.studies as s; "
                "assert len(s.THEME_MODULE_NAMES) == 9; "
                "assert len(s.STUDY_TO_MODULE) == 70; "
                "assert len(s.STUDY_MODULE_MAP) == 70; "
                "assert not any(f'replications.studies.{m}' in sys.modules for m in s.THEME_MODULE_NAMES)"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert lazy_probe.returncode == 0, f"Lazy PEP 562 probe failed:\n{lazy_probe.stderr}"

    # 2. Running `-W error -m replications.studies.theme1_growth` must emit zero RuntimeWarning
    runpy_probe = subprocess.run(
        [sys.executable, "-W", "error", "-m", "replications.studies.theme1_growth"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert runpy_probe.returncode == 0, f"-W error -m theme1_growth failed:\n{runpy_probe.stderr}"
    assert runpy_probe.stderr.strip() == ""

    # 3. Public lazy exports work seamlessly (`STUDY_RUNNERS`, `THEME_MODULES`, `run_rep_19`, etc.)
    assert len(studies.THEME_MODULES) == 9
    runners = studies.get_study_runners()
    assert runners is studies.STUDY_RUNNERS
    assert len(runners) == 70
    assert list(runners.keys()) == [f"REP-{i:02d}" for i in range(1, 71)]
    assert callable(studies.run_rep_19)

    # 4. Single-study dispatch offline + invalid ID rejection
    rep19 = studies.run_study("REP-19")
    assert rep19.id == "REP-19"
    assert rep19.verdict == "Data Revised / Method Contested"

    with pytest.raises(KeyError):
        studies.run_study("REP-99")
    with pytest.raises(KeyError):
        studies.get_study_runner("INVALID")


def test_offline_zero_network_zero_raw_cache_and_m1_immutability(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Raw macro cache (215/215) and frozen M1 files must remain bit-unchanged with zero .tmp files."""
    s = sandbox_pipeline_run
    assert s["reg_sha_before"] == s["reg_sha_after"] == EXPECTED_FETCH_REGISTRY_SHA
    assert s["reg_mtime_before"] == s["reg_mtime_after"]
    assert s["corpus_sha_before"] == s["corpus_sha_after"] == EXPECTED_CORPUS_SHA
    assert (
        s["corpus_manifest_sha_before"]
        == s["corpus_manifest_sha_after"]
        == EXPECTED_CORPUS_MANIFEST_SHA
    )

    cache_status = prefetch.verify_cache()
    assert cache_status["ok"] is True
    assert cache_status["verified_count"] == 215
    assert cache_status["expected_count"] == 215

    for directory in (
        s["tmp_gen"],
        s["tmp_gen"] / "replications",
        s["tmp_inter"],
        s["prod_gen"],
        s["prod_gen"] / "replications",
        s["prod_inter"],
    ):
        assert list(directory.glob("*.tmp")) == []
        assert list(directory.glob(".*.tmp")) == []


def test_exact_73_production_artifacts_sha256_byte_determinism(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Every single one of the 73 deterministic artifacts matches committed production bytes bit-for-bit."""
    s = sandbox_pipeline_run
    sandbox_manifest = s["result"]["manifest"]
    artifacts = sandbox_manifest["artifacts"]
    assert len(artifacts) == 73

    prod_rep_files = sorted((s["prod_gen"] / "replications").glob("*.json"))
    assert len(prod_rep_files) == 70
    assert len(list((s["prod_gen"] / "replications").iterdir())) == 70

    for entry in artifacts:
        rel_path = entry["path"]
        sandbox_file = _resolve_artifact_path(rel_path, s["tmp_gen"], s["tmp_inter"])
        prod_file = _resolve_artifact_path(rel_path, s["prod_gen"], s["prod_inter"])
        assert prod_file.is_file(), f"Production artifact missing: {prod_file}"
        sandbox_bytes = sandbox_file.read_bytes()
        prod_bytes = prod_file.read_bytes()
        assert len(sandbox_bytes) == len(prod_bytes) == entry["byte_size"], (
            f"Byte length drift on {rel_path}: sandbox={len(sandbox_bytes)}, prod={len(prod_bytes)}"
        )
        assert hashlib.sha256(sandbox_bytes).hexdigest() == hashlib.sha256(prod_bytes).hexdigest() == entry["sha256"], (
            f"SHA-256 non-determinism detected on {rel_path}"
        )


def test_strict_rfc8259_json_zero_nan_inf_and_neg_zero_all_74_outputs(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """All 74 production JSON files decode cleanly as strict RFC-8259 UTF-8 with zero -0.0."""
    s = sandbox_pipeline_run
    prod_gen: Path = s["prod_gen"]
    prod_inter: Path = s["prod_inter"]

    all_json_paths = [
        prod_gen / "evolution.json",
        prod_gen / "replications-index.json",
        prod_inter / "replications_70.json",
        prod_inter / "replications_manifest.json",
        *sorted((prod_gen / "replications").glob("*.json")),
    ]
    assert len(all_json_paths) == 74

    for path in all_json_paths:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8", errors="strict")
        assert "\ufffd" not in text, f"UTF-8 mojibake in {path}"
        assert text.endswith("\n"), f"Missing trailing newline in {path}"
        assert _JSON_NEG_ZERO_RE.search(text) is None, f"Literal -0.0 found in {path}"
        parsed = json.loads(text, parse_constant=_fail_on_nan_inf)
        _assert_no_neg_zero(parsed, path.name)


def test_26_field_index_and_33_field_bundle_exact_parity(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Verify exact 26-field replications-index.json & 33-field replications_70.json parity."""
    prod_gen: Path = sandbox_pipeline_run["prod_gen"]
    prod_inter: Path = sandbox_pipeline_run["prod_inter"]

    index_raw = json.loads((prod_gen / "replications-index.json").read_text(encoding="utf-8"))
    bundle_raw = json.loads((prod_inter / "replications_70.json").read_text(encoding="utf-8"))

    assert isinstance(index_raw, list) and len(index_raw) == 70
    assert isinstance(bundle_raw, list) and len(bundle_raw) == 70

    expected_summary_keys = set(ReplicationSummary.model_fields.keys())
    expected_detail_keys = set(ReplicationDetail.model_fields.keys())
    assert len(expected_summary_keys) == 26
    assert len(expected_detail_keys) == 33

    for i, (idx_obj, bun_obj) in enumerate(zip(index_raw, bundle_raw), start=1):
        expected_id = f"REP-{i:02d}"
        assert set(idx_obj.keys()) == expected_summary_keys
        assert set(bun_obj.keys()) == expected_detail_keys

        summary = ReplicationSummary.model_validate(idx_obj)
        bundle_detail = ReplicationDetail.model_validate(bun_obj)
        assert summary.id == bundle_detail.id == expected_id
        assert _M4_SLUG_RE.match(summary.slug) and len(summary.slug) <= 96

        disk_path = prod_gen / "replications" / f"{bundle_detail.slug}.json"
        disk_detail = ReplicationDetail.model_validate_json(disk_path.read_text(encoding="utf-8"))
        assert bundle_detail.model_dump() == disk_detail.model_dump()
        assert summary.model_dump() == disk_detail.to_summary().model_dump()


def test_cross_wave_70_studies_windows_providers_verdicts_and_corpus_alignment(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Validate all 70 studies' window parity, providers, themes, verdicts, provenance & M1 DOIs."""
    prod_inter: Path = sandbox_pipeline_run["prod_inter"]
    corpus_path: Path = sandbox_pipeline_run["corpus_path"]

    details = [
        ReplicationDetail.model_validate(item)
        for item in json.loads((prod_inter / "replications_70.json").read_text(encoding="utf-8"))
    ]
    registry_data = json.loads(config.FETCH_REGISTRY_PATH.read_text(encoding="utf-8"))
    by_pair = {(v["provider"], v["series_id"]): v for v in registry_data.values()}

    corpus_items = json.loads(corpus_path.read_text(encoding="utf-8"))
    corpus_dois = {str(p["doi"]).strip().lower() for p in corpus_items}

    theme_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()
    provider_studies: Counter[str] = Counter()
    bis_bulk_studies = 0
    aggregate_count = 0
    total_records = 0

    for d in details:
        meta = config.STUDY_REGISTRY[d.id]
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
            assert getattr(d, field_name) == getattr(meta, field_name), f"{d.id}.{field_name}"

        # Critical E2E test_t1_rep_04 invariant across ALL 70 studies
        assert d.original_window == d.statistics.original.window, (
            f"{d.id}: original_window mismatch"
        )
        assert d.modern_window == d.statistics.modern.window, f"{d.id}: modern_window mismatch"

        assert d.paper_slug is None
        assert d.data_as_of == "2026-12-30"
        assert d.paper_doi in corpus_dois, f"{d.id}: DOI {d.paper_doi!r} missing in corpus_1000.json"

        # Reader-facing editorial copy hygiene (no backticks, no American spellings, no ASCII minus-digit)
        for text_field in (d.headline_takeaway, d.verdict_rationale, d.evolution_narrative):
            assert "`" not in text_field, f"{d.id}: raw backtick in editorial text"
            assert _AMERICAN_SPELLING_RE.search(text_field) is None, f"{d.id}: US spelling"
            assert _ASCII_MINUS_NUM_RE.search(text_field) is None, f"{d.id}: ASCII minus-digit"

        if d.replication_scope == "Aggregate Macro Structural Replication":
            aggregate_count += 1
            assert d.scope_caveat is not None and len(d.scope_caveat.strip()) >= 20
        else:
            assert d.scope_caveat is None

        theme_counts[d.theme] += 1
        verdict_counts[d.verdict] += 1
        for prov in d.providers:
            provider_studies[prov] += 1

        has_bis_bulk = False
        for ds in d.data_sources:
            reg = by_pair[(ds.provider, ds.series_id)]
            assert ds.url == reg["url"]
            assert ds.fetched_at == reg["fetched_at"]
            assert ds.start_date == reg["start_date"]
            assert ds.end_date == reg["end_date"]
            assert ds.observation_count == reg["observation_count"]
            if ds.provider == "BIS" and "data.bis.org/static/bulk/" in ds.url:
                has_bis_bulk = True
            total_records += 1
        if has_bis_bulk:
            bis_bulk_studies += 1

        # Verify deterministic stats.classify_verdict parity across all 70 studies
        # (REP-19 sets empirical data_revised_flag=True; REP-21 & REP-22 set empirical partial_subset_flag=True)
        expected_v = stats.classify_verdict(
            d.original_estimate,
            d.modern_estimate,
            d.p_value_modern,
            break_p=d.statistics.structural_break_test.p_value,
            data_revised_flag=(d.id == "REP-19"),
            partial_subset_flag=(d.id in {"REP-21", "REP-22"}),
        )
        assert d.verdict == expected_v, f"{d.id}: verdict mismatch"

    assert [theme_counts[t] for t in config.CANONICAL_THEMES] == [9, 9, 7, 8, 8, 8, 8, 7, 6]
    assert sum(theme_counts.values()) == 70
    assert aggregate_count == 11
    assert set(verdict_counts.keys()) == set(run_replications.CANONICAL_VERDICTS)
    assert set(provider_studies.keys()) == set(run_replications.CANONICAL_PROVIDERS)
    assert provider_studies["FRED"] >= 40
    assert provider_studies["World Bank"] >= 25
    assert provider_studies["OWID"] >= 20
    assert provider_studies["IMF"] >= 12
    assert provider_studies["BIS"] >= 10 and bis_bulk_studies >= 10
    assert provider_studies["JST Macrohistory"] >= 10
    assert provider_studies["Ken French"] >= 4
    assert provider_studies["Shiller"] >= 3
    assert total_records == 353


def test_evolution_regimes_featured_slugs_and_editorial_hygiene(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Validate evolution.json regimes, labels <=22 chars, featured paper slugs & British prose."""
    prod_gen: Path = sandbox_pipeline_run["prod_gen"]
    corpus_path: Path = sandbox_pipeline_run["corpus_path"]

    evo = EvolutionData.model_validate_json((prod_gen / "evolution.json").read_text(encoding="utf-8"))
    idx = [
        ReplicationSummary.model_validate(item)
        for item in json.loads((prod_gen / "replications-index.json").read_text(encoding="utf-8"))
    ]
    rep_slugs = {r.slug for r in idx}
    corpus_slugs = {str(p["slug"]) for p in json.loads(corpus_path.read_text(encoding="utf-8"))}

    assert [r.id for r in evo.regimes] == [
        "pre-1980",
        "great-moderation",
        "gfc-zlb",
        "post-covid",
    ]
    assert evo.regimes[0].start_year == 1950
    assert evo.regimes[-1].end_year == 2026

    for i, reg in enumerate(evo.regimes):
        assert len(reg.label) <= 22, f"Regime {reg.id} label exceeds 22 chars: {reg.label!r}"
        assert reg.start_year < reg.end_year
        if i > 0:
            assert reg.start_year == evo.regimes[i - 1].end_year + 1
        assert len(reg.editorial_thesis.strip()) >= 120
        assert len(reg.key_stats) == 4
        for ks in reg.key_stats:
            assert ks.label.strip() and ks.value.strip() and ks.unit.strip()
        assert len(reg.featured_replication_slugs) == 5
        assert len(reg.featured_paper_slugs) == 5
        for rslug in reg.featured_replication_slugs:
            assert rslug in rep_slugs
        for pslug in reg.featured_paper_slugs:
            assert pslug in corpus_slugs

        for txt in (
            reg.label,
            reg.editorial_thesis,
            *(ks.label for ks in reg.key_stats),
            *(ks.value for ks in reg.key_stats),
        ):
            assert "`" not in txt
            assert _AMERICAN_SPELLING_RE.search(txt) is None, f"US spelling in {reg.id}: {txt!r}"
            assert _EVO_ASCII_HYPHEN_DIGIT_RE.search(txt) is None, f"ASCII minus in {reg.id}: {txt!r}"
            assert _DOUBLE_NEG_RE_1.search(txt) is None, f"Double negative in {reg.id}: {txt!r}"
            assert _DOUBLE_NEG_RE_2.search(txt) is None, f"Double negative in {reg.id}: {txt!r}"


def test_evolution_parallel_bands_callouts_and_honest_null_gaps(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Validate 6 parallel bands (1950-2026, 77 points, exact pinned callouts, honest nulls)."""
    prod_gen: Path = sandbox_pipeline_run["prod_gen"]
    evo = EvolutionData.model_validate_json((prod_gen / "evolution.json").read_text(encoding="utf-8"))
    rep_slugs = {
        r["slug"]
        for r in json.loads((prod_gen / "replications-index.json").read_text(encoding="utf-8"))
    }

    assert len(evo.parallel_bands) == 6
    seen_ids: set[str] = set()
    for band in evo.parallel_bands:
        assert band.id not in seen_ids
        seen_ids.add(band.id)
        assert len(band.title) <= 48 and not band.title.endswith(".")
        assert len(band.provider_attribution) <= 36
        assert band.unit.strip() != ""
        assert band.linked_replication_slug in rep_slugs

        years = [pt.year for pt in band.points]
        assert years == list(range(1950, 2027))
        pt_map = {pt.year: pt.value for pt in band.points}
        finite_vals = [pt.value for pt in band.points if pt.value is not None]
        assert len(finite_vals) >= 73

        assert len(band.callouts) >= 2
        for c in band.callouts:
            assert len(c.label) <= 26, f"Callout label > 26 chars in {band.id}: {c.label!r}"
            assert "`" not in c.label
            assert _EVO_ASCII_HYPHEN_DIGIT_RE.search(c.label) is None
            assert _DOUBLE_NEG_RE_2.search(c.label) is None
            assert pt_map[c.year] is not None
            assert abs(pt_map[c.year] - c.value) <= 1e-6  # type: ignore[operator]

    # Verify genuine Craft Law #7 null gaps (never forward-filled or back-filled)
    by_band = {b.id: {pt.year: pt.value for pt in b.points} for b in evo.parallel_bands}
    for yr in range(1950, 1954):
        assert by_band["us-fed-funds"][yr] is None
    assert by_band["us-fed-funds"][1954] is not None
    for yr in (2025, 2026):
        assert by_band["us-public-debt"][yr] is None
        assert by_band["us-top1-income"][yr] is None


def test_evolution_small_multiples_unique_slugs_shared_domain_and_verdicts(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Validate 3 2x3 small-multiple groups, unique panel slugs, locked shared_domain & verdicts."""
    prod_gen: Path = sandbox_pipeline_run["prod_gen"]
    evo = EvolutionData.model_validate_json((prod_gen / "evolution.json").read_text(encoding="utf-8"))
    verdict_by_slug = {
        r["slug"]: r["verdict"]
        for r in json.loads((prod_gen / "replications-index.json").read_text(encoding="utf-8"))
    }

    assert len(evo.small_multiples) == 3
    seen_group_ids: set[str] = set()
    total_panels = 0
    for grp in evo.small_multiples:
        assert grp.id not in seen_group_ids
        seen_group_ids.add(grp.id)
        assert not grp.title.endswith(".")
        assert _AMERICAN_SPELLING_RE.search(grp.title) is None
        assert _AMERICAN_SPELLING_RE.search(grp.subtitle) is None
        assert _EVO_ASCII_HYPHEN_DIGIT_RE.search(grp.subtitle) is None

        lo, hi = grp.shared_domain
        assert lo < hi
        assert len(grp.panels) == 6

        seen_panel_slugs: set[str] = set()
        for pan in grp.panels:
            total_panels += 1
            assert len(pan.label) <= 40
            assert pan.linked_replication_slug in verdict_by_slug
            assert pan.linked_replication_slug not in seen_panel_slugs, (
                f"Duplicate panel slug {pan.linked_replication_slug!r} in {grp.id!r}"
            )
            seen_panel_slugs.add(pan.linked_replication_slug)
            assert pan.verdict == verdict_by_slug[pan.linked_replication_slug]

            years = [pt.year for pt in pan.points]
            assert years == list(range(1950, 2027))
            finite_vals = [pt.value for pt in pan.points if pt.value is not None]
            assert len(finite_vals) >= 30
            assert min(finite_vals) >= lo and max(finite_vals) <= hi

    assert total_panels == 18

    # Verify World Bank NE.TRD.GNFS.ZS WLD 2025 composition artifact is clipped to null
    grp1 = {g.id: g for g in evo.small_multiples}["balance-sheet-gdp-shares"]
    trade_panel = {p.label: {pt.year: pt.value for pt in p.points} for p in grp1.panels}[
        "World trade openness"
    ]
    assert trade_panel[2024] is not None and trade_panel[2024] < 65.0
    assert trade_panel[2025] is None and trade_panel[2026] is None


def test_evolution_theme_scorecard_exact_reconciliation(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Theme scorecard must list all 9 canonical themes summing exactly to 70 and matching index."""
    prod_gen: Path = sandbox_pipeline_run["prod_gen"]
    evo = EvolutionData.model_validate_json((prod_gen / "evolution.json").read_text(encoding="utf-8"))
    idx = json.loads((prod_gen / "replications-index.json").read_text(encoding="utf-8"))

    assert [row.theme for row in evo.theme_scorecard] == list(config.CANONICAL_THEMES)
    assert sum(row.total for row in evo.theme_scorecard) == 70

    expected: dict[str, Counter[str]] = {t: Counter() for t in config.CANONICAL_THEMES}
    for r in idx:
        expected[r["theme"]][r["verdict"]] += 1

    for row in evo.theme_scorecard:
        counts = expected[row.theme]
        assert row.confirmed == counts["Confirmed"]
        assert row.partial == counts["Partially Confirmed / Attenuated"]
        assert row.regime_shifted == counts["Regime Shifted / Evolved"]
        assert row.refuted == counts["Refuted / Reversed"]
        assert row.data_revised == counts["Data Revised / Method Contested"]
        assert row.total == sum(counts.values())


def test_replications_manifest_schema_counts_and_73_sha256_reconciliation(
    sandbox_pipeline_run: dict[str, Any],
) -> None:
    """Verify both sandbox and production manifests reconcile all 73 SHA-256 digests and counts."""
    s = sandbox_pipeline_run

    for label, gen_dir, inter_dir in (
        ("sandbox", s["tmp_gen"], s["tmp_inter"]),
        ("production", s["prod_gen"], s["prod_inter"]),
    ):
        manifest_path = inter_dir / "replications_manifest.json"
        assert manifest_path.is_file(), f"{label}: missing manifest"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        assert manifest["pipeline_version"] == "0.1.0"
        assert manifest["schema_version"] == "replications_manifest_v1"
        assert manifest["data_as_of"] == "2026-12-30"
        t_start = _parse_iso_dt(manifest["run_started_at"])
        t_end = _parse_iso_dt(manifest["run_completed_at"])
        assert t_start <= t_end
        assert manifest["duration_seconds"] >= 0.0

        raw_cache = manifest["raw_cache"]
        assert raw_cache["fetch_registry_sha256"] == EXPECTED_FETCH_REGISTRY_SHA
        assert raw_cache["verified_artifacts"] == 215
        assert raw_cache["expected_artifacts"] == 215
        assert raw_cache["registry_total"] == 215
        assert raw_cache["unique_raw_keys_used"] == 196
        assert raw_cache["total_data_source_records"] == 353

        counts = manifest["counts"]
        assert counts["replications"] == 70
        assert counts["themes"] == 9
        assert counts["direct_scope"] == 59
        assert counts["aggregate_scope"] == 11
        assert counts["evolution_regimes"] == 4
        assert counts["evolution_parallel_bands"] == 6
        assert counts["evolution_small_multiple_groups"] == 3
        assert counts["evolution_small_multiple_panels"] == 18
        assert counts["artifacts_total"] == 73

        assert sum(manifest["theme_counts"].values()) == 70
        assert sum(manifest["verdict_counts"].values()) == 70
        assert sum(manifest["provider_source_record_counts"].values()) == 353

        corpus_align = manifest["corpus_alignment"]
        assert corpus_align["corpus_present"] is True
        assert corpus_align["corpus_sha256"] == EXPECTED_CORPUS_SHA
        assert corpus_align["exact_doi_matches"] == 70
        assert corpus_align["featured_paper_slugs_populated"] is True

        artifacts = manifest["artifacts"]
        assert len(artifacts) == 73
        seen_paths: set[str] = set()
        for entry in artifacts:
            rel_path = entry["path"]
            assert not rel_path.startswith("/") and rel_path not in seen_paths
            seen_paths.add(rel_path)
            disk_path = _resolve_artifact_path(rel_path, gen_dir, inter_dir)
            raw_bytes = disk_path.read_bytes()
            assert len(raw_bytes) == entry["byte_size"], f"{label}: size mismatch {rel_path}"
            assert hashlib.sha256(raw_bytes).hexdigest() == entry["sha256"], (
                f"{label}: sha256 mismatch {rel_path}"
            )


def test_cli_entrypoints_offline_isolated(
    sandbox_pipeline_run: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise run_replications & build_evolution CLI entrypoints cleanly offline."""
    monkeypatch.setenv("ECON_CANON_OFFLINE", "1")
    tmp_gen: Path = sandbox_pipeline_run["tmp_gen"]
    tmp_inter: Path = sandbox_pipeline_run["tmp_inter"]
    corpus_path: Path = sandbox_pipeline_run["corpus_path"]

    # 1. `run_replications.main --verify-only` on sandbox artifacts
    rc_verify = run_replications.main(
        [
            "--generated-dir",
            str(tmp_gen),
            "--intermediate-dir",
            str(tmp_inter),
            "--corpus-path",
            str(corpus_path),
            "--verify-only",
        ]
    )
    assert rc_verify == 0

    # 2. `build_evolution.main` writing into an isolated output path & matching sandbox bytes
    iso_evo = tmp_path / "evolution_cli.json"
    rc_evo = build_evolution.main(
        [
            "--generated-dir",
            str(tmp_gen),
            "--corpus-path",
            str(corpus_path),
            "--out",
            str(iso_evo),
        ]
    )
    assert rc_evo == 0
    assert iso_evo.read_bytes() == (tmp_gen / "evolution.json").read_bytes()

    # 3. `build_evolution.main --corpus-path none` cleanly falls back to empty featured_paper_slugs
    iso_evo_nocorp = tmp_path / "evolution_nocorp.json"
    rc_nocorp = build_evolution.main(
        [
            "--generated-dir",
            str(tmp_gen),
            "--corpus-path",
            "none",
            "--out",
            str(iso_evo_nocorp),
        ]
    )
    assert rc_nocorp == 0
    evo_nocorp = EvolutionData.model_validate_json(iso_evo_nocorp.read_text(encoding="utf-8"))
    assert all(reg.featured_paper_slugs == [] for reg in evo_nocorp.regimes)
