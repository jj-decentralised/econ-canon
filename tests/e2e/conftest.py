"""Pytest fixtures, session-scoped fast Chromium harness, DataContext, and SiteCatalog for econ-canon E2E."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# MUST be set BEFORE importing playwright so pre-cached /opt/ms-playwright/chromium-1255 is reused
if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH") and Path("/opt/ms-playwright").is_dir():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/ms-playwright"

import httpx
import pytest
from playwright.sync_api import Browser, sync_playwright

from helpers import (
    MonitoredPage,
    extract_record_list,
    load_strict_json,
    load_strict_json_file,
    parse_csv_strict,
)

DEFAULT_REPO_ROOT = Path("/home/antigravity/econ-canon")
DEFAULT_DATA_DIR = DEFAULT_REPO_ROOT / "data" / "generated"
DEFAULT_DOWNLOADS_DIR = DEFAULT_REPO_ROOT / "public" / "data" / "downloads"
DEFAULT_SRC_DIR = DEFAULT_REPO_ROOT / "src"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("econ-canon-e2e")
    group.addoption(
        "--e2e-base-url",
        action="store",
        default=os.environ.get("E2E_BASE_URL", ""),
        help="Target web server URL (e.g. http://127.0.0.1:3000 or https://econ-canon.vercel.app).",
    )
    group.addoption(
        "--e2e-data-dir",
        action="store",
        default="",
        help="Path to data/generated directory.",
    )
    group.addoption(
        "--e2e-downloads-dir",
        action="store",
        default="",
        help="Path to public/data/downloads directory.",
    )
    group.addoption(
        "--e2e-src-dir",
        action="store",
        default="",
        help="Path to Next.js src/ directory for static DCO compliance scans.",
    )
    group.addoption(
        "--e2e-mode",
        action="store",
        default="all",
        choices=("all", "data", "web", "live"),
        help="Execution mode: all, data, web, or live (remote-only).",
    )
    group.addoption(
        "--e2e-require-live-vercel",
        action="store_true",
        default=False,
        help="Enforce strict live Vercel HTTPS + x-vercel-cache checks.",
    )
    group.addoption(
        "--e2e-timeout",
        action="store",
        type=float,
        default=30.0,
        help="HTTP and Playwright timeout in seconds.",
    )


@dataclass(frozen=True)
class E2EConfig:
    mode: str
    base_url: str | None
    data_dir: Path | None
    downloads_dir: Path | None
    src_dir: Path | None
    is_local_url: bool
    is_live_https: bool
    require_live_vercel: bool
    timeout_s: float
    timeout_ms: int


@pytest.fixture(scope="session")
def e2e_config(request: pytest.FixtureRequest) -> E2EConfig:
    mode = str(request.config.getoption("--e2e-mode"))
    raw_url = str(request.config.getoption("--e2e-base-url") or "").strip().rstrip("/")
    base_url = raw_url or None

    raw_data = str(request.config.getoption("--e2e-data-dir") or "").strip()
    raw_dl = str(request.config.getoption("--e2e-downloads-dir") or "").strip()
    raw_src = str(request.config.getoption("--e2e-src-dir") or "").strip()

    if mode == "live":
        data_dir = Path(raw_data) if raw_data else None
        downloads_dir = Path(raw_dl) if raw_dl else None
        src_dir = Path(raw_src) if raw_src else None
    elif mode == "web":
        data_dir = Path(raw_data) if raw_data else None
        downloads_dir = Path(raw_dl) if raw_dl else None
        src_dir = Path(raw_src) if raw_src else DEFAULT_SRC_DIR
    elif mode == "data":
        data_dir = Path(raw_data) if raw_data else DEFAULT_DATA_DIR
        downloads_dir = Path(raw_dl) if raw_dl else DEFAULT_DOWNLOADS_DIR
        src_dir = Path(raw_src) if raw_src else None
    else:  # all
        data_dir = Path(raw_data) if raw_data else DEFAULT_DATA_DIR
        downloads_dir = Path(raw_dl) if raw_dl else DEFAULT_DOWNLOADS_DIR
        src_dir = Path(raw_src) if raw_src else DEFAULT_SRC_DIR

    is_local_url = False
    is_live_https = False
    if base_url:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        is_local_url = host in {"localhost", "127.0.0.1", "::1"}
        is_live_https = parsed.scheme == "https" and not is_local_url

    timeout_s = float(request.config.getoption("--e2e-timeout"))
    return E2EConfig(
        mode=mode,
        base_url=base_url,
        data_dir=data_dir,
        downloads_dir=downloads_dir,
        src_dir=src_dir,
        is_local_url=is_local_url,
        is_live_https=is_live_https,
        require_live_vercel=bool(request.config.getoption("--e2e-require-live-vercel")),
        timeout_s=timeout_s,
        timeout_ms=int(timeout_s * 1000),
    )


@pytest.fixture(scope="session")
def http_client(e2e_config: E2EConfig) -> httpx.Client:
    with httpx.Client(
        timeout=e2e_config.timeout_s,
        follow_redirects=True,
        verify=e2e_config.is_live_https,
        headers={"User-Agent": "EconCanonE2E/1.0"},
    ) as client:
        yield client


@pytest.fixture(scope="session")
def http_client_no_redirect(e2e_config: E2EConfig) -> httpx.Client:
    with httpx.Client(
        timeout=e2e_config.timeout_s,
        follow_redirects=False,
        verify=e2e_config.is_live_https,
        headers={"User-Agent": "EconCanonE2E/1.0"},
    ) as client:
        yield client


@dataclass
class DataContext:
    """Session-cached dual-mode artifact accessor (local disk in data/all mode; HTTPS in live mode)."""

    config: E2EConfig
    http: httpx.Client
    _cache: dict[str, Any] = field(default_factory=dict)

    @property
    def has_local_data(self) -> bool:
        return self.config.data_dir is not None and self.config.data_dir.is_dir()

    @property
    def has_local_downloads(self) -> bool:
        return self.config.downloads_dir is not None and self.config.downloads_dir.is_dir()

    def _require_data_dir(self) -> Path:
        assert self.config.data_dir is not None and self.config.data_dir.is_dir(), (
            f"Local data_dir not configured or missing: {self.config.data_dir}"
        )
        return self.config.data_dir

    def _require_base_url(self) -> str:
        assert self.config.base_url, "HTTP operation requested without --e2e-base-url"
        return self.config.base_url

    # --- Public downloads (work in data, all, AND remote live modes) ---

    def get_download_http_response(self, filename: str) -> httpx.Response:
        key = f"http_dl:{filename}"
        if key not in self._cache:
            url = f"{self._require_base_url()}/data/downloads/{filename}"
            self._cache[key] = self.http.get(url)
        return self._cache[key]

    def get_download_bytes(self, filename: str) -> bytes:
        key = f"dl_bytes:{filename}"
        if key not in self._cache:
            if self.has_local_downloads:
                assert self.config.downloads_dir is not None
                path = self.config.downloads_dir / filename
                assert path.is_file(), f"Missing bulk download file: {path}"
                self._cache[key] = path.read_bytes()
            else:
                resp = self.get_download_http_response(filename)
                assert resp.status_code == 200, (
                    f"GET /data/downloads/{filename} returned HTTP {resp.status_code}"
                )
                self._cache[key] = resp.content
        return self._cache[key]

    def get_download_json(self, filename: str) -> Any:
        key = f"dl_json:{filename}"
        if key not in self._cache:
            self._cache[key] = load_strict_json(
                self.get_download_bytes(filename),
                source=f"downloads/{filename}",
            )
        return self._cache[key]

    def get_download_csv(self, filename: str) -> tuple[list[str], list[dict[str, Any]]]:
        key = f"dl_csv:{filename}"
        if key not in self._cache:
            self._cache[key] = parse_csv_strict(
                self.get_download_bytes(filename),
                source=f"downloads/{filename}",
            )
        return self._cache[key]

    def get_public_corpus_records(self) -> list[dict[str, Any]]:
        return extract_record_list(self.get_download_json("corpus-1000.json"))

    def get_public_audit_flags(self) -> list[dict[str, Any]]:
        return extract_record_list(self.get_download_json("audit-flags.json"))

    def get_public_replications(self) -> list[dict[str, Any]]:
        return extract_record_list(self.get_download_json("replications-70.json"))

    def get_downloads_manifest(self) -> dict[str, Any]:
        val = self.get_download_json("manifest.json")
        assert isinstance(val, dict), "downloads/manifest.json must be a JSON object"
        return val

    # --- Local data/generated/* accessors ---

    def _load_generated_json(self, rel_path: str) -> Any:
        key = f"gen:{rel_path}"
        if key not in self._cache:
            path = self._require_data_dir() / rel_path
            assert path.is_file(), f"Missing generated artifact: {path}"
            self._cache[key] = load_strict_json_file(path)
        return self._cache[key]

    def get_studies_index(self) -> list[dict[str, Any]]:
        val = self._load_generated_json("studies-index.json")
        assert isinstance(val, list), "studies-index.json must be a JSON array"
        return val

    def get_all_shards(self) -> dict[int, dict[str, dict[str, Any]]]:
        key = "gen:all_shards"
        if key not in self._cache:
            shards_dir = self._require_data_dir() / "studies-shards"
            assert shards_dir.is_dir(), f"Missing directory: {shards_dir}"
            out: dict[int, dict[str, dict[str, Any]]] = {}
            for idx in range(10):
                p = shards_dir / f"shard-{idx}.json"
                assert p.is_file(), f"Missing shard file: {p}"
                obj = load_strict_json_file(p)
                assert isinstance(obj, dict), f"{p.name} must be a JSON object keyed by slug"
                out[idx] = obj
            self._cache[key] = out
        return self._cache[key]

    def get_all_dossiers_by_slug(self) -> dict[str, dict[str, Any]]:
        key = "gen:all_dossiers"
        if key not in self._cache:
            merged: dict[str, dict[str, Any]] = {}
            for shard_idx, shard_obj in self.get_all_shards().items():
                for slug, dossier in shard_obj.items():
                    assert slug not in merged, f"Duplicate slug {slug!r} across shards (shard {shard_idx})"
                    merged[slug] = dossier
            self._cache[key] = merged
        return self._cache[key]

    def get_summary(self) -> dict[str, Any]:
        val = self._load_generated_json("summary.json")
        assert isinstance(val, dict), "summary.json must be a JSON object"
        return val

    def get_audit_summary(self) -> dict[str, Any]:
        val = self._load_generated_json("audit-summary.json")
        assert isinstance(val, dict), "audit-summary.json must be a JSON object"
        return val

    def get_replications_index(self) -> list[dict[str, Any]]:
        val = self._load_generated_json("replications-index.json")
        assert isinstance(val, list), "replications-index.json must be a JSON array"
        return val

    def get_all_replication_details(self) -> dict[str, dict[str, Any]]:
        key = "gen:all_rep_details"
        if key not in self._cache:
            rep_dir = self._require_data_dir() / "replications"
            assert rep_dir.is_dir(), f"Missing directory: {rep_dir}"
            out: dict[str, dict[str, Any]] = {}
            for p in sorted(rep_dir.glob("*.json")):
                obj = load_strict_json_file(p)
                assert isinstance(obj, dict), f"{p.name} must be a JSON object"
                out[p.stem] = obj
            self._cache[key] = out
        return self._cache[key]

    def get_evolution(self) -> dict[str, Any]:
        val = self._load_generated_json("evolution.json")
        assert isinstance(val, dict), "evolution.json must be a JSON object"
        return val

    def get_generated_manifest(self) -> dict[str, Any]:
        val = self._load_generated_json("manifest.json")
        assert isinstance(val, dict), "data/generated/manifest.json must be a JSON object"
        return val


@pytest.fixture(scope="session")
def data_ctx(e2e_config: E2EConfig, http_client: httpx.Client) -> DataContext:
    return DataContext(config=e2e_config, http=http_client)


@dataclass
class SiteCatalog:
    """Opaque-box ground-truth catalog of studies, replications, and flags for web/browser assertions."""

    studies: list[dict[str, Any]]
    replications: list[dict[str, Any]]
    audit_flags: list[dict[str, Any]]
    studies_by_slug: dict[str, dict[str, Any]] = field(init=False)
    studies_by_doi: dict[str, dict[str, Any]] = field(init=False)
    reps_by_id: dict[str, dict[str, Any]] = field(init=False)
    reps_by_slug: dict[str, dict[str, Any]] = field(init=False)

    def __post_init__(self) -> None:
        self.studies_by_slug = {
            str(s["slug"]): s for s in self.studies if isinstance(s, dict) and s.get("slug")
        }
        self.studies_by_doi = {
            str(s["doi"]).lower(): s for s in self.studies if isinstance(s, dict) and s.get("doi")
        }
        self.reps_by_id = {
            str(r["id"]): r for r in self.replications if isinstance(r, dict) and r.get("id")
        }
        self.reps_by_slug = {
            str(r["slug"]): r for r in self.replications if isinstance(r, dict) and r.get("slug")
        }

    def rep_by_id(self, rep_id: str) -> dict[str, Any]:
        assert rep_id in self.reps_by_id, f"Replication {rep_id!r} not found in catalog"
        return self.reps_by_id[rep_id]

    def study_for_rep(self, rep_id: str) -> dict[str, Any]:
        rep = self.rep_by_id(rep_id)
        pslug = rep.get("paper_slug")
        if pslug and pslug in self.studies_by_slug:
            return self.studies_by_slug[pslug]
        for s in self.studies:
            if s.get("replication_slug") == rep.get("slug"):
                return s
        pdoi = str(rep.get("paper_doi") or "").lower()
        if pdoi and pdoi in self.studies_by_doi:
            return self.studies_by_doi[pdoi]
        raise AssertionError(f"Could not resolve anchor study for replication {rep_id!r}")

    def studies_with_status(self, status: str) -> list[dict[str, Any]]:
        return [s for s in self.studies if s.get("audit_status") == status]

    def flagged_study_slugs(self) -> set[str]:
        slugs: set[str] = set()
        for row in self.audit_flags:
            if not isinstance(row, dict):
                continue
            s = row.get("paper_slug") or row.get("slug")
            if s:
                slugs.add(str(s))
        if not slugs:
            slugs = {
                str(s["slug"])
                for s in self.studies
                if int(s.get("flag_count") or 0) > 0
            }
        return slugs

    def sample_study_slugs(self) -> list[str]:
        chosen: list[str] = []
        if self.studies:
            chosen.append(str(self.studies[0]["slug"]))
        rep19_study = self.study_for_rep("REP-19")
        if str(rep19_study["slug"]) not in chosen:
            chosen.append(str(rep19_study["slug"]))
        for status in ("Retracted / Major Data Error", "Changes Needed / Contested"):
            for s in self.studies_with_status(status):
                slug = str(s["slug"])
                if slug not in chosen:
                    chosen.append(slug)
                    break
            if len(chosen) >= 3:
                break
        for s in self.studies:
            if len(chosen) >= 3:
                break
            slug = str(s["slug"])
            if slug not in chosen:
                chosen.append(slug)
        return chosen[:3]

    def sample_replication_slugs(self) -> list[str]:
        out: list[str] = []
        for rep_id in ("REP-19", "REP-10", "REP-45"):
            if rep_id in self.reps_by_id:
                out.append(str(self.reps_by_id[rep_id]["slug"]))
        for r in self.replications:
            if len(out) >= 3:
                break
            slug = str(r["slug"])
            if slug not in out:
                out.append(slug)
        return out[:3]


@pytest.fixture(scope="session")
def site_catalog(data_ctx: DataContext) -> SiteCatalog:
    if data_ctx.has_local_data:
        studies = data_ctx.get_studies_index()
        replications = data_ctx.get_replications_index()
    else:
        studies = data_ctx.get_public_corpus_records()
        replications = data_ctx.get_public_replications()
    audit_flags = data_ctx.get_public_audit_flags()
    return SiteCatalog(studies=studies, replications=replications, audit_flags=audit_flags)


@pytest.fixture(scope="session")
def browser(e2e_config: E2EConfig) -> Browser:
    assert e2e_config.base_url, "Playwright browser fixture requested without --e2e-base-url"
    with sync_playwright() as p:
        b = p.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        yield b
        b.close()


@pytest.fixture
def desktop_page(browser: Browser, e2e_config: E2EConfig) -> MonitoredPage:
    context = browser.new_context(
        viewport={"width": 1440, "height": 900},
        locale="en-GB",
        timezone_id="UTC",
        accept_downloads=True,
        ignore_https_errors=not e2e_config.is_live_https,
    )
    context.set_default_timeout(e2e_config.timeout_ms)
    context.set_default_navigation_timeout(e2e_config.timeout_ms)
    page = context.new_page()
    mp = MonitoredPage(page=page)
    mp.attach()
    yield mp
    context.close()


@pytest.fixture
def mobile_page(browser: Browser, e2e_config: E2EConfig) -> MonitoredPage:
    context = browser.new_context(
        viewport={"width": 375, "height": 812},
        is_mobile=True,
        has_touch=True,
        locale="en-GB",
        timezone_id="UTC",
        accept_downloads=True,
        ignore_https_errors=not e2e_config.is_live_https,
    )
    context.set_default_timeout(e2e_config.timeout_ms)
    context.set_default_navigation_timeout(e2e_config.timeout_ms)
    page = context.new_page()
    mp = MonitoredPage(page=page)
    mp.attach()
    yield mp
    context.close()
