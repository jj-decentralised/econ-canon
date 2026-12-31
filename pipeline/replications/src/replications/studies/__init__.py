"""Lazy PEP 562 registry and dispatcher for all 70 empirical replication studies (`REP-01`..`REP-70`).

Why PEP 562 lazy loading is required:
- Executing `python -W error -m replications.studies.theme1_growth` imports the parent package
  `replications.studies` BEFORE loading `theme1_growth`. If `__init__.py` eagerly imported
  `theme1_growth..theme9_energy`, Python's `runpy` would raise `RuntimeWarning` under `-W error`.
- Keeping submodule imports strictly lazy preserves zero-warning `-m` execution while supporting:
  - `from replications.studies import theme1_growth, ..., theme9_energy`
  - `from replications.studies import STUDY_RUNNERS, THEME_MODULES, run_study, run_all_studies`
  - `from replications.studies import THEME_MODULE_NAMES, STUDY_TO_MODULE, get_study_runners`
  - `from replications.studies import run_rep_01` .. `run_rep_70`
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

from replications import config, schemas
from replications.providers.cache import atomic_write_text
from replications.schemas import ReplicationDetail

THEME_MODULE_NAMES: tuple[str, ...] = (
    "theme1_growth",
    "theme2_monetary",
    "theme3_fiscal",
    "theme4_inequality",
    "theme5_banking",
    "theme6_asset_pricing",
    "theme7_labor",
    "theme8_trade",
    "theme9_energy",
)

THEME_STUDY_RANGES: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "theme1_growth": (1, 9),
        "theme2_monetary": (10, 18),
        "theme3_fiscal": (19, 25),
        "theme4_inequality": (26, 33),
        "theme5_banking": (34, 41),
        "theme6_asset_pricing": (42, 49),
        "theme7_labor": (50, 57),
        "theme8_trade": (58, 64),
        "theme9_energy": (65, 70),
    }
)

STUDY_TO_MODULE: Mapping[str, str] = MappingProxyType(
    {
        f"REP-{num:02d}": f"replications.studies.{mod_name}"
        for mod_name in THEME_MODULE_NAMES
        for num in range(
            THEME_STUDY_RANGES[mod_name][0],
            THEME_STUDY_RANGES[mod_name][1] + 1,
        )
    }
)

# Canonical alias matching Explorer 1 & downstream import ergonomics
STUDY_MODULE_MAP: Mapping[str, str] = STUDY_TO_MODULE

_RUN_REP_ATTR_RE = re.compile(r"^run_rep_(0[1-9]|[1-6][0-9]|70)$")
_CACHED_THEME_MODULES: tuple[ModuleType, ...] | None = None
_CACHED_STUDY_RUNNERS: Mapping[str, Callable[[], ReplicationDetail]] | None = None


def _normalise_study_id(study_id: str) -> str:
    if not isinstance(study_id, str):
        raise KeyError(f"Unknown replication study ID: {study_id!r}")
    sid = study_id.strip()
    if sid not in STUDY_TO_MODULE:
        raise KeyError(
            f"Unknown replication study ID {study_id!r}; expected 'REP-01'..'REP-70'"
        )
    return sid


def get_theme_module(module_name: str) -> ModuleType:
    """Lazily import and return one of the 9 canonical theme study modules."""
    if module_name not in THEME_STUDY_RANGES:
        raise KeyError(
            f"Unknown theme module {module_name!r}; expected one of {THEME_MODULE_NAMES}"
        )
    return importlib.import_module(f"replications.studies.{module_name}")


def get_theme_modules() -> tuple[ModuleType, ...]:
    """Lazily import and return all 9 theme modules in canonical order."""
    global _CACHED_THEME_MODULES
    if _CACHED_THEME_MODULES is None:
        _CACHED_THEME_MODULES = tuple(get_theme_module(name) for name in THEME_MODULE_NAMES)
    return _CACHED_THEME_MODULES


def get_study_runner(study_id: str) -> Callable[[], ReplicationDetail]:
    """Lazily resolve and return the `run_rep_XX` callable for `study_id`."""
    sid = _normalise_study_id(study_id)
    mod_path = STUDY_TO_MODULE[sid]
    mod = importlib.import_module(mod_path)
    num = int(sid.split("-")[1])
    fn_name = f"run_rep_{num:02d}"
    runner = getattr(mod, fn_name, None)
    if not callable(runner):
        raise AttributeError(f"Module {mod_path!r} does not export callable {fn_name!r}")
    return runner


def get_study_runners() -> Mapping[str, Callable[[], ReplicationDetail]]:
    """Lazily build and cache an immutable mapping `'REP-01'..'REP-70' -> run_rep_XX`."""
    global _CACHED_STUDY_RUNNERS
    if _CACHED_STUDY_RUNNERS is None:
        runners: dict[str, Callable[[], ReplicationDetail]] = {}
        for mod_name in THEME_MODULE_NAMES:
            mod = get_theme_module(mod_name)
            start, end = THEME_STUDY_RANGES[mod_name]
            for num in range(start, end + 1):
                rep_id = f"REP-{num:02d}"
                fn_name = f"run_rep_{num:02d}"
                runner = getattr(mod, fn_name, None)
                if not callable(runner):
                    raise AttributeError(
                        f"Module 'replications.studies.{mod_name}' missing callable {fn_name!r}"
                    )
                runners[rep_id] = runner
        _CACHED_STUDY_RUNNERS = MappingProxyType(runners)
    return _CACHED_STUDY_RUNNERS


def run_study(study_id: str) -> ReplicationDetail:
    """Execute and strictly validate a single flagship replication study (`REP-01`..`REP-70`)."""
    sid = _normalise_study_id(study_id)
    detail = ReplicationDetail.model_validate(get_study_runner(sid)())
    if detail.id != sid:
        raise ValueError(f"Runner for {sid} returned mismatched study id {detail.id!r}")
    return detail


def run_all_studies(study_ids: Sequence[str] | None = None) -> list[ReplicationDetail]:
    """Execute all 70 flagship studies (or a requested subset) in canonical `REP-01`..`REP-70` order."""
    if study_ids is None:
        details: list[ReplicationDetail] = []
        for mod_name in THEME_MODULE_NAMES:
            mod = get_theme_module(mod_name)
            start, end = THEME_STUDY_RANGES[mod_name]
            expected_ids = [f"REP-{n:02d}" for n in range(start, end + 1)]
            batch = [ReplicationDetail.model_validate(item) for item in mod.run_all()]
            actual_ids = [item.id for item in batch]
            if actual_ids != expected_ids:
                raise ValueError(
                    f"Module {mod_name!r} returned study IDs {actual_ids}, expected {expected_ids}"
                )
            details.extend(batch)
        if len(details) != len(config.STUDY_REGISTRY):
            raise ValueError(
                f"Expected {len(config.STUDY_REGISTRY)} studies, got {len(details)}"
            )
        return details

    unique_normalised = sorted(
        {_normalise_study_id(sid) for sid in study_ids},
        key=lambda rid: int(rid.split("-")[1]),
    )
    return [run_study(sid) for sid in unique_normalised]


def write_all_studies(
    out_dir: Path | None = None,
    details: Sequence[ReplicationDetail] | None = None,
) -> list[Path]:
    """Atomically write `ReplicationDetail` JSON artifacts (`<slug>.json`) to `out_dir`."""
    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else config.REPO_ROOT / "data" / "generated" / "replications"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    records = list(details) if details is not None else run_all_studies()

    written: list[Path] = []
    for item in records:
        validated = ReplicationDetail.model_validate(item)
        dest = target_dir / f"{validated.slug}.json"
        payload = schemas.dump_strict_json(validated, indent=2) + "\n"
        atomic_write_text(dest, payload)
        written.append(dest)
    return written


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute loader for `STUDY_RUNNERS`, `THEME_MODULES`, and `run_rep_XX`."""
    if name == "STUDY_RUNNERS":
        return get_study_runners()
    if name == "THEME_MODULES":
        return get_theme_modules()
    if name in THEME_STUDY_RANGES:
        return get_theme_module(name)
    m = _RUN_REP_ATTR_RE.match(name)
    if m is not None:
        return get_study_runner(f"REP-{m.group(1)}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    base = set(globals().keys()) | set(__all__)
    base.update(THEME_MODULE_NAMES)
    base.update(f"run_rep_{num:02d}" for num in range(1, 71))
    return sorted(base)


__all__ = [
    "STUDY_MODULE_MAP",
    "STUDY_RUNNERS",
    "STUDY_TO_MODULE",
    "THEME_MODULES",
    "THEME_MODULE_NAMES",
    "THEME_STUDY_RANGES",
    "get_study_runner",
    "get_study_runners",
    "get_theme_module",
    "get_theme_modules",
    "run_all_studies",
    "run_study",
    "write_all_studies",
]
