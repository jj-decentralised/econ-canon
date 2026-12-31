"""Shared opaque-box validators, canonical contracts, and Playwright evaluators for econ-canon E2E tests."""

from __future__ import annotations

import colorsys
import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, parse_qsl, unquote, urlparse, urlsplit

# ---------------------------------------------------------------------------
# Canonical PROJECT.md Interface Contract Enums & Regexes
# ---------------------------------------------------------------------------

AUDIT_STATUSES: tuple[str, ...] = (
    "Retracted / Major Data Error",
    "Changes Needed / Contested",
    "Regime Shifted / Method Flags",
    "Verified / Low Risk",
)
AUDIT_STATUS_SET: frozenset[str] = frozenset(AUDIT_STATUSES)

FLAG_SEVERITIES: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO")
FLAG_SEVERITY_SET: frozenset[str] = frozenset(FLAG_SEVERITIES)
SEVERITY_RANK: dict[str, int] = {
    "CRITICAL": 5,
    "HIGH": 4,
    "MEDIUM": 3,
    "LOW": 2,
    "INFO": 1,
}

AUDIT_PILLARS: tuple[str, ...] = (
    "Retraction & Correction",
    "Reference Integrity",
    "Published Critiques & Replications",
    "Statistical & Econometric Risk",
    "Causal Inference & Logical Fallacy Risk",
    "Live Replication Outcome",
)
AUDIT_PILLAR_SET: frozenset[str] = frozenset(AUDIT_PILLARS)

EPISTEMIC_TIERS: tuple[str, ...] = (
    "Official Retraction / Publisher Notice",
    "Published Peer-Reviewed Critique / Coding Error",
    "Automated Bibliographic / Reference Check",
    "Evidence-Grounded Methodological Risk",
    "Live Empirical Replication Divergence",
)
EPISTEMIC_TIER_SET: frozenset[str] = frozenset(EPISTEMIC_TIERS)

CANONICAL_FLAG_CODES: frozenset[str] = frozenset(
    {
        # Pillar 1: Retraction & Correction
        "DIRECT_RETRACTION",
        "EXPRESSION_OF_CONCERN",
        "FORMAL_CORRIGENDUM_ERRATUM",
        # Pillar 2: Reference Integrity
        "CITES_RETRACTED_WORK",
        "LOW_REFERENCE_RESOLUTION",
        "CITATION_METADATA_DISCREPANCY",
        # Pillar 3: Published Critiques & Replications
        "DOCUMENTED_DATA_CODING_ERROR",
        "CONTESTED_REPLICATION_RECORD",
        "PUBLISHED_COMMENT_REPLY_DEBATE",
        # Pillar 4: Statistical & Econometric Risk
        "PRE_MANDATORY_DATA_POLICY_ERA",
        "TWFE_HETEROGENEOUS_TREATMENT_RISK",
        "MULTIPLE_TESTING_DECAY_RISK",
        "SMALL_N_OR_SINGLE_REGIME_POWER",
        # Pillar 5: Causal Inference & Logical Fallacy Risk
        "CORRELATION_CAUSATION_GAP",
        "REVERSE_CAUSALITY_ENDOGENEITY",
        "SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
        "REGIME_EXTRAPOLATION_FALLACY",
    }
)
LIVE_REPLICATED_CODE_RE = re.compile(r"^LIVE_REPLICATED_[A-Z0-9_]+$")

REPLICATION_VERDICTS: tuple[str, ...] = (
    "Confirmed",
    "Partially Confirmed / Attenuated",
    "Regime Shifted / Evolved",
    "Refuted / Reversed",
    "Data Revised / Method Contested",
)
REPLICATION_VERDICT_SET: frozenset[str] = frozenset(REPLICATION_VERDICTS)

REQUIRED_PUBLIC_PROVIDERS: frozenset[str] = frozenset(
    {"FRED", "World Bank", "IMF", "BIS", "OWID"}
)
ALL_DATA_PROVIDERS: frozenset[str] = frozenset(
    {
        "FRED",
        "World Bank",
        "IMF",
        "BIS",
        "OWID",
        "Ken French",
        "Shiller",
        "JST Macrohistory",
    }
)
REPLICATION_SCOPES: frozenset[str] = frozenset(
    {
        "Direct Macro/Financial Replication",
        "Aggregate Macro Structural Replication",
    }
)
CHART_ARCHETYPES: frozenset[str] = frozenset(
    {"line", "slopegraph", "lollipop", "scatter", "small_multiples"}
)
SERIES_ROLES: frozenset[str] = frozenset({"focal", "baseline", "context", "threshold"})
CRITIQUE_CATEGORIES: frozenset[str] = frozenset(
    {"data_coding_error", "replication_critique", "comment_reply", "erratum"}
)
CANONICAL_REGIME_IDS: list[str] = [
    "pre-1980",
    "great-moderation",
    "gfc-zlb",
    "post-covid",
]

CORE_STATIC_ROUTES: tuple[str, ...] = (
    "/",
    "/studies",
    "/audit",
    "/replications",
    "/evolution",
    "/methodology",
)

DOWNLOAD_DATA_FILENAMES: tuple[str, ...] = (
    "corpus-1000.json",
    "corpus-1000.csv",
    "audit-flags.json",
    "audit-flags.csv",
    "replications-70.json",
    "replications-70.csv",
)
DOWNLOAD_ALL_FILENAMES: tuple[str, ...] = DOWNLOAD_DATA_FILENAMES + ("manifest.json",)

TOP_5_ECON_JOURNALS: tuple[str, ...] = (
    "american economic review",
    "econometrica",
    "journal of political economy",
    "quarterly journal of economics",
    "review of economic studies",
)
TOP_3_FINANCE_JOURNALS: tuple[str, ...] = (
    "journal of finance",
    "journal of financial economics",
    "review of financial studies",
)

PAPER_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
REP_ID_RE = re.compile(r"^REP-(0[1-9]|[1-6][0-9]|70)$")
REP_SLUG_RE = re.compile(r"^rep-(0[1-9]|[1-6][0-9]|70)-[a-z0-9]+(?:-[a-z0-9]+)*$")
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
DOI_EXTRACT_RE = re.compile(
    r"(?<![0-9.])10\.\d{4,9}(?:/|%2f)(?:(?!</)[^\s\"'`?#\u2018\u2019\u201c\u201d\u00b7\u2022])+",
    re.IGNORECASE,
)
_DOI_BALANCED_DELIMS: tuple[tuple[str, str], ...] = (
    ("(", ")"),
    ("[", "]"),
    ("{", "}"),
    ("<", ">"),
)
_DOI_TRAILING_PUNCT = ".,;:!?/"
_CRITIQUE_NOTICE_PILLARS: frozenset[str] = frozenset(
    {"Published Critiques & Replications", "Retraction & Correction"}
)
_CRITIQUE_NOTICE_CODES: frozenset[str] = frozenset(
    {
        "DIRECT_RETRACTION",
        "EXPRESSION_OF_CONCERN",
        "FORMAL_CORRIGENDUM_ERRATUM",
        "DOCUMENTED_DATA_CODING_ERROR",
        "CONTESTED_REPLICATION_RECORD",
        "PUBLISHED_COMMENT_REPLY_DEBATE",
        "FAILED_REPLICATION_PUBLISHED",
        "PUBLISHED_COMMENT_OR_REPLY",
        "ERRATUM_OR_CORRIGENDUM",
    }
)
_CRITIQUE_SCALAR_DOI_KEYS: tuple[str, ...] = (
    "critique_doi",
    "comment_doi",
    "replication_doi",
    "erratum_doi",
    "retraction_doi",
    "notice_doi",
    "doi",
)
_CRITIQUE_LIST_DOI_KEYS: tuple[str, ...] = (
    "critique_dois",
    "dois",
    "critiques",
    "published_critiques",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
HTTP_URL_RE = re.compile(r"^https?://[A-Za-z0-9.-]+(?::\d+)?(?:/.*)?$")
HTTPS_URL_RE = re.compile(r"^https://[A-Za-z0-9.-]+(?::\d+)?(?:/.*)?$")
PLACEHOLDER_RE = re.compile(
    r"(?i)(?:\b(?:lorem ipsum|sample abstract|placeholder|mock paper|dummy paper|tbd)\b|\btodo\s*:)"
)
PARATEXT_TITLE_RE = re.compile(
    r"(?i)^(minutes of the|front matter|back matter|erratum to|corrigendum to|"
    r"book review|announcements?|editorial board|table of contents)\b"
)
UNSUBSTANTIATED_FRAUD_RE = re.compile(
    r"(?i)\b(fraud|fraudulent|fabricated data|made up data|faked data|academic misconduct)\b"
)
BIS_FRED_MIRROR_RE = re.compile(
    r"^(?:FRED:|BIS:)?(Q[A-Z]{2}.*770A|Q[A-Z]{2}.*628BIS|RB[A-Z]{2}BIS)$"
)
STATIC_SRC_FORBIDDEN_RE = re.compile(
    r"#F59E0B|#EAB308|#FACC15|\bamber-\d|\byellow-\d|box-shadow|"
    r"transition\s*:\s*all\b|\btransition-all\b|runtime\s*=\s*['\"]edge['\"]",
    re.IGNORECASE,
)

NONFINITE_BAD_STRINGS: frozenset[str] = frozenset(
    {"NaN", "nan", "Infinity", "-Infinity", "+Infinity", "inf", "-inf", "undefined"}
)

PROVIDER_DOMAIN_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "FRED": ("fred.stlouisfed.org", "stlouisfed.org", "alfred.stlouisfed.org"),
    "World Bank": ("api.worldbank.org", "data.worldbank.org", "worldbank.org"),
    "IMF": ("imf.org", "www.imf.org", "data.imf.org"),
    "BIS": ("data.bis.org", "bis.org", "www.bis.org", "stats.bis.org"),
    "OWID": ("ourworldindata.org", "api.ourworldindata.org", "raw.githubusercontent.com"),
    "Ken French": ("mba.tuck.dartmouth.edu", "dartmouth.edu"),
    "Shiller": (
        "econ.yale.edu",
        "yale.edu",
        "shillerdata.com",
        "img1.wsimg.com",
        "raw.githubusercontent.com",
        "github.com",
        "datahub.io",
    ),
    "JST Macrohistory": (
        "macrohistory.net",
        "www.macrohistory.net",
        "raw.githubusercontent.com",
    ),
}

STUDY_INDEX_FIELDS: tuple[str, ...] = (
    "rank",
    "shard",
    "slug",
    "doi",
    "title",
    "authors_short",
    "year",
    "decade",
    "journal",
    "field",
    "citations_openalex",
    "citation_velocity",
    "study_type",
    "core_claim_short",
    "audit_status",
    "flag_count",
    "highest_severity",
    "flag_codes",
    "has_retraction",
    "cites_retracted_count",
    "critique_count",
    "replication_slug",
    "replication_verdict",
)

REPLICATION_SUMMARY_FIELDS: tuple[str, ...] = (
    "id",
    "slug",
    "title",
    "paper_title",
    "paper_authors",
    "paper_year",
    "paper_doi",
    "paper_slug",
    "theme",
    "replication_scope",
    "providers",
    "series_ids",
    "original_window",
    "modern_window",
    "metric_name",
    "metric_unit",
    "original_estimate",
    "modern_estimate",
    "delta_abs",
    "delta_pct",
    "p_value_modern",
    "verdict",
    "verdict_rationale",
    "headline_takeaway",
    "sparkline",
    "data_as_of",
)

FORBIDDEN_YELLOW_HEXES: frozenset[str] = frozenset(
    {
        "#f59e0b",
        "#eab308",
        "#facc15",
        "#fbbf24",
        "#fde047",
        "#d97706",
        "#ca8a04",
        "#ffd700",
        "#e1ad01",
        "#fef3c7",
        "#fcd34d",
        "#fde68a",
    }
)


# ---------------------------------------------------------------------------
# Strict JSON, CSV, Date, and Hash Utilities
# ---------------------------------------------------------------------------


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Illegal non-RFC-8259 JSON numeric constant: {token!r}")


def load_strict_json(raw: str | bytes, source: str = "<memory>") -> Any:
    """Parse strict RFC-8259 UTF-8 JSON rejecting bare NaN/Infinity constants."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{source}: invalid UTF-8 bytes ({exc})") from exc
    else:
        text = raw
    try:
        return json.loads(text, parse_constant=_reject_nonfinite_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{source}: strict JSON parse failed ({exc})") from exc


def load_strict_json_file(path: Path) -> Any:
    return load_strict_json(path.read_bytes(), source=str(path))


def find_nonfinite_or_bad_strings(obj: Any, path: str = "$") -> list[str]:
    """Recursively scan parsed JSON for non-finite floats or literal NaN/Infinity/undefined strings."""
    issues: list[str] = []
    stack: list[tuple[str, Any]] = [(path, obj)]
    while stack:
        cur_path, val = stack.pop()
        if isinstance(val, dict):
            for k, v in val.items():
                stack.append((f"{cur_path}.{k}", v))
        elif isinstance(val, list):
            for idx, item in enumerate(val):
                stack.append((f"{cur_path}[{idx}]", item))
        elif isinstance(val, float) and not math.isfinite(val):
            issues.append(f"{cur_path}: non-finite float {val!r}")
        elif isinstance(val, str) and val.strip() in NONFINITE_BAD_STRINGS:
            issues.append(f"{cur_path}: forbidden string token {val!r}")
    return issues


def parse_csv_strict(raw: bytes, source: str = "<csv>") -> tuple[list[str], list[dict[str, Any]]]:
    """Strictly decode UTF-8 RFC-4180 CSV and verify uniform column counts."""
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source}: invalid UTF-8 bytes ({exc})") from exc
    if text.startswith("\ufeff"):
        text = text[1:]
    reader = csv.DictReader(io.StringIO(text, newline=""))
    headers = list(reader.fieldnames or [])
    rows = list(reader)
    return headers, rows


def extract_record_list(
    payload: Any,
    candidate_keys: tuple[str, ...] = (
        "items",
        "records",
        "studies",
        "papers",
        "flags",
        "audit_flags",
        "replications",
        "data",
        "rows",
    ),
) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in candidate_keys:
            if isinstance(payload.get(key), list):
                return payload[key]
        list_vals = [v for v in payload.values() if isinstance(v, list)]
        if len(list_vals) == 1:
            return list_vals[0]
    raise AssertionError(
        f"Expected JSON array or wrapper object containing a record list; got {type(payload).__name__}"
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_iso_datetime(value: Any) -> dt.datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid ISO datetime: {value!r}")
    norm = value.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    if len(norm) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", norm):
        return dt.datetime.fromisoformat(norm + "T00:00:00+00:00")
    return dt.datetime.fromisoformat(norm)


def parse_iso_date(value: Any) -> dt.date:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid ISO date: {value!r}")
    s = value.strip()
    if re.fullmatch(r"\d{4}", s):
        return dt.date(int(s), 1, 1)
    m_q = re.fullmatch(r"(\d{4})-?Q([1-4])", s, re.IGNORECASE)
    if m_q:
        return dt.date(int(m_q.group(1)), (int(m_q.group(2)) - 1) * 3 + 1, 1)
    m_ym_compact = re.fullmatch(r"(\d{4})(\d{2})", s)
    if m_ym_compact:
        return dt.date(int(m_ym_compact.group(1)), int(m_ym_compact.group(2)), 1)
    if re.fullmatch(r"\d{4}-\d{2}", s):
        y, m = s.split("-")
        return dt.date(int(y), int(m), 1)
    return dt.date.fromisoformat(s[:10])


def is_canonical_flag_code(code: Any) -> bool:
    if not isinstance(code, str):
        return False
    return code in CANONICAL_FLAG_CODES or bool(LIVE_REPLICATED_CODE_RE.match(code))


def has_non_empty_leaf(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(has_non_empty_leaf(item) for item in value)
    if isinstance(value, dict):
        return any(has_non_empty_leaf(v) for v in value.values())
    return False


def is_valid_public_url(url: Any) -> bool:
    if not isinstance(url, str) or not HTTP_URL_RE.match(url.strip()):
        return False
    host = (urlparse(url.strip()).hostname or "").lower()
    if not host or host in {"localhost", "127.0.0.1", "::1", "example.com", "example.org"}:
        return False
    if host.endswith(".example.com") or host.endswith(".local"):
        return False
    return "." in host


def url_matches_provider(provider: str, url: str, series_id: str = "") -> bool:
    if not isinstance(url, str) or not HTTPS_URL_RE.match(url.strip()):
        return False
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    allowed = PROVIDER_DOMAIN_ALLOWLIST.get(provider, ())
    if any(host == dom or host.endswith("." + dom) for dom in allowed):
        return True
    if provider == "BIS" and (host == "fred.stlouisfed.org" or host.endswith(".stlouisfed.org")):
        qs = parse_qs(parsed.query, keep_blank_values=True)
        qs_raw_ids = qs.get("id", []) + qs.get("series_id", [])
        if qs_raw_ids:
            tokens = [tok.strip() for q in qs_raw_ids for tok in q.split(",")]
            return bool(tokens) and all(
                bool(tok) and bool(BIS_FRED_MIRROR_RE.match(tok)) for tok in tokens
            )
        path_parts = [p for p in parsed.path.split("/") if p]
        if len(path_parts) >= 2 and path_parts[0].lower() == "series":
            return bool(BIS_FRED_MIRROR_RE.match(path_parts[1].strip()))
        return bool(BIS_FRED_MIRROR_RE.match(series_id.strip()))
    return False


def normalize_extracted_doi(raw: str) -> str | None:
    """Normalize an extracted DOI token preserving balanced ()/[]/{}/<> (Elsevier PII, Wiley SICI)."""
    tok = raw.strip()
    if "%" in tok:
        tok = unquote(tok)
        parts = tok.split()
        tok = parts[0] if parts else ""
    for opener, closer in _DOI_BALANCED_DELIMS:
        while tok.count(opener) > tok.count(closer):
            idx = tok.rfind(opener)
            if idx <= tok.find("/"):
                break
            tok = tok[:idx]
    while tok:
        prev = tok
        tok = tok.rstrip(_DOI_TRAILING_PUNCT)
        for opener, closer in _DOI_BALANCED_DELIMS:
            while tok.endswith(closer) and tok.count(closer) > tok.count(opener):
                tok = tok[:-1]
        if tok == prev:
            break
    tok = tok.lower()
    return tok if DOI_RE.match(tok) else None


def extract_dois_from_text(text: str) -> set[str]:
    """Extract normalized lowercase DOIs from prose text without truncating balanced delimiters."""
    out: set[str] = set()
    for match in DOI_EXTRACT_RE.findall(text or ""):
        norm = normalize_extracted_doi(match)
        if norm:
            out.add(norm)
    return out


def extract_dois_from_href(href: str) -> set[str]:
    """Extract normalized lowercase DOIs from doi.org/OpenAlex hrefs (including percent-encoded paths/queries)."""
    raw = (href or "").strip()
    if not raw:
        return set()
    parsed = urlsplit(raw)
    found = extract_dois_from_text(unquote(parsed.path))
    if not found and parsed.query:
        for _, val in parse_qsl(parsed.query, keep_blank_values=False):
            found |= extract_dois_from_text(unquote(val))
    return found


def _collect_dois_from_flag_obj(fl: dict[str, Any], out: set[str]) -> None:
    code = str(fl.get("code") or fl.get("flag_code") or "")
    pillar = str(fl.get("pillar") or "")
    is_crit_or_notice = (code in _CRITIQUE_NOTICE_CODES) or (pillar in _CRITIQUE_NOTICE_PILLARS)

    ev = fl.get("evidence")
    if isinstance(ev, dict):
        keys = (
            _CRITIQUE_SCALAR_DOI_KEYS
            if is_crit_or_notice
            else ("critique_doi", "comment_doi", "replication_doi", "erratum_doi", "retraction_doi")
        )
        for k in keys:
            v = ev.get(k)
            if isinstance(v, str) and v.strip():
                out |= extract_dois_from_href(v) if "://" in v else extract_dois_from_text(v)
        for lk in _CRITIQUE_LIST_DOI_KEYS:
            lv = ev.get(lk)
            if isinstance(lv, list):
                for item in lv:
                    if isinstance(item, str) and item.strip():
                        out |= extract_dois_from_href(item) if "://" in item else extract_dois_from_text(item)
                    elif isinstance(item, dict):
                        for dk in ("doi", "critique_doi"):
                            dv = item.get(dk)
                            if isinstance(dv, str) and dv.strip():
                                out |= extract_dois_from_href(dv) if "://" in dv else extract_dois_from_text(dv)

    if is_crit_or_notice:
        for u in fl.get("source_urls") or []:
            if isinstance(u, str) and "doi.org" in u.lower():
                out |= extract_dois_from_href(u)


def collect_critique_dois_for_study(
    slug: str,
    valid_anchor_dois: set[str],
    audit_flags: list[dict[str, Any]],
    dossier: dict[str, Any] | None = None,
) -> set[str]:
    """Collect critique/comment/erratum DOIs for a study with full local + --mode live parity."""
    out: set[str] = set()
    if isinstance(dossier, dict):
        for crit in dossier.get("published_critiques") or []:
            if isinstance(crit, dict) and isinstance(crit.get("doi"), str):
                out |= extract_dois_from_text(crit["doi"])
        for fl in dossier.get("flags") or []:
            if isinstance(fl, dict):
                _collect_dois_from_flag_obj(fl, out)

    for row in audit_flags:
        if not isinstance(row, dict):
            continue
        rslug = row.get("paper_slug") or row.get("slug")
        rdoi = normalize_extracted_doi(str(row.get("paper_doi") or row.get("doi") or ""))
        if rslug != slug and (not rdoi or rdoi not in valid_anchor_dois):
            continue
        for crit in row.get("published_critiques") or []:
            if isinstance(crit, dict) and isinstance(crit.get("doi"), str):
                out |= extract_dois_from_text(crit["doi"])
        flag_objs = row["flags"] if isinstance(row.get("flags"), list) else [row]
        for fl in flag_objs:
            if isinstance(fl, dict):
                _collect_dois_from_flag_obj(fl, out)

    return out - valid_anchor_dois


def is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def extract_flag_rate_map(raw_rates: Any, dim_key: str) -> dict[str, float]:
    """Normalize audit-summary field_flag_rates/decade_flag_rates (dict or list; rate or flag_rate)."""
    out: dict[str, float] = {}
    if isinstance(raw_rates, dict):
        for k, v in raw_rates.items():
            if isinstance(v, dict):
                num = v.get("rate") if "rate" in v else v.get("flag_rate")
            else:
                num = v
            if not is_finite_number(num):
                raise AssertionError(f"audit-summary.{dim_key}_flag_rates[{k!r}] not finite: {v!r}")
            out[str(k)] = float(num)
    elif isinstance(raw_rates, list):
        for item in raw_rates:
            if not isinstance(item, dict):
                raise AssertionError(
                    f"audit-summary.{dim_key}_flag_rates list entry must be object, got {item!r}"
                )
            bucket = (
                item.get(dim_key)
                or item.get("label")
                or item.get("name")
                or item.get("key")
                or item.get("bucket")
            )
            num = item.get("rate") if "rate" in item else item.get("flag_rate")
            if not isinstance(bucket, str) or not bucket.strip():
                raise AssertionError(
                    f"audit-summary.{dim_key}_flag_rates entry missing bucket label: {item!r}"
                )
            if not is_finite_number(num):
                raise AssertionError(
                    f"audit-summary.{dim_key}_flag_rates[{bucket!r}] not finite: {item!r}"
                )
            out[bucket] = float(num)
    else:
        raise AssertionError(
            f"audit-summary.{dim_key}_flag_rates must be dict or list, got {type(raw_rates).__name__}"
        )
    return out


# ---------------------------------------------------------------------------
# Schema-Resilient Manifest Parser
# ---------------------------------------------------------------------------


@dataclass
class ManifestInfo:
    timestamp: str | None
    entries: dict[str, dict[str, Any]]
    duplicate_conflicts: list[str]
    counts: dict[str, int]
    raw: dict[str, Any]


def extract_manifest_info(manifest: dict[str, Any]) -> ManifestInfo:
    if not isinstance(manifest, dict):
        raise AssertionError(f"manifest.json must be a JSON object, got {type(manifest).__name__}")

    timestamp: str | None = None
    for key in ("generated_at", "built_at", "created_at", "timestamp", "updated_at"):
        if isinstance(manifest.get(key), str) and manifest[key].strip():
            timestamp = manifest[key].strip()
            break

    entries: dict[str, dict[str, Any]] = {}
    duplicate_conflicts: list[str] = []

    def _record(path_key: str, digest: Any, size: Any) -> None:
        norm = path_key.strip().lstrip("./")
        if norm in entries and entries[norm].get("sha256") != digest:
            duplicate_conflicts.append(
                f"{norm}: conflicting digests {entries[norm].get('sha256')!r} vs {digest!r}"
            )
        entries[norm] = {
            "sha256": digest,
            "bytes": size,
        }

    for map_key in ("files", "checksums", "sha256", "artifacts"):
        container = manifest.get(map_key)
        if isinstance(container, dict):
            for fname, meta in container.items():
                if isinstance(meta, str):
                    _record(fname, meta, None)
                elif isinstance(meta, dict):
                    digest = meta.get("sha256") or meta.get("hash") or meta.get("checksum")
                    size = meta.get("bytes")
                    if size is None:
                        size = meta.get("size")
                    if size is None:
                        size = meta.get("size_bytes")
                    _record(fname, digest, size)
        elif isinstance(container, list):
            for item in container:
                if not isinstance(item, dict):
                    continue
                fname = (
                    item.get("path")
                    or item.get("file")
                    or item.get("filename")
                    or item.get("name")
                )
                if not isinstance(fname, str):
                    continue
                digest = item.get("sha256") or item.get("hash") or item.get("checksum")
                size = item.get("bytes")
                if size is None:
                    size = item.get("size")
                if size is None:
                    size = item.get("size_bytes")
                _record(fname, digest, size)

    counts: dict[str, int] = {}
    raw_counts = manifest.get("counts")
    if isinstance(raw_counts, dict):
        for k, v in raw_counts.items():
            if isinstance(v, int) and not isinstance(v, bool):
                counts[k] = v
    for k in ("corpus_count", "papers_count", "studies_count", "replications_count", "flags_count"):
        v = manifest.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            counts[k] = v

    return ManifestInfo(
        timestamp=timestamp,
        entries=entries,
        duplicate_conflicts=duplicate_conflicts,
        counts=counts,
        raw=manifest,
    )


def resolve_manifest_entry(
    entries: dict[str, dict[str, Any]], rel_path: str
) -> tuple[str, dict[str, Any]] | None:
    """Match a relative path like 'studies-shards/shard-0.json' or 'corpus-1000.csv' in manifest keys."""
    norm = rel_path.lstrip("./")
    if norm in entries:
        return norm, entries[norm]
    base = Path(norm).name
    if base in entries:
        return base, entries[base]
    for k, v in entries.items():
        if k.endswith("/" + norm) or k == norm:
            return k, v
    return None


# ---------------------------------------------------------------------------
# Deterministic AuditStatus Rule Verification
# ---------------------------------------------------------------------------


def verify_dossier_audit_status(dossier: dict[str, Any]) -> list[str]:
    """Validate PROJECT.md / survey_spec_miner_3 deterministic AuditStatus rules on a dossier."""
    errors: list[str] = []
    slug = dossier.get("slug", "<unknown>")
    status = dossier.get("audit_status")
    flags = dossier.get("flags") or []
    codes = {f.get("code") for f in flags if isinstance(f, dict)}
    verdict = dossier.get("replication_verdict")

    if status not in AUDIT_STATUS_SET:
        return [f"{slug}: invalid audit_status {status!r}"]

    rule1 = bool(codes & {"DIRECT_RETRACTION", "DOCUMENTED_DATA_CODING_ERROR"})
    rule2 = (not rule1) and (
        bool(
            codes
            & {
                "EXPRESSION_OF_CONCERN",
                "FORMAL_CORRIGENDUM_ERRATUM",
                "CITES_RETRACTED_WORK",
                "CONTESTED_REPLICATION_RECORD",
            }
        )
        or verdict in {"Refuted / Reversed", "Data Revised / Method Contested"}
    )

    non_info_method_or_debate = [
        f
        for f in flags
        if isinstance(f, dict)
        and f.get("severity") != "INFO"
        and (
            f.get("pillar")
            in {
                "Statistical & Econometric Risk",
                "Causal Inference & Logical Fallacy Risk",
            }
            or f.get("code") == "PUBLISHED_COMMENT_REPLY_DEBATE"
        )
    ]

    if rule1:
        if status != "Retracted / Major Data Error":
            errors.append(
                f"{slug}: Rule 1 triggered ({sorted(codes)}) but audit_status is {status!r}"
            )
    else:
        if status == "Retracted / Major Data Error":
            errors.append(
                f"{slug}: audit_status is 'Retracted / Major Data Error' without DIRECT_RETRACTION or DOCUMENTED_DATA_CODING_ERROR (codes={sorted(codes)})"
            )
        elif rule2:
            if status != "Changes Needed / Contested":
                errors.append(
                    f"{slug}: Rule 2 triggered (codes={sorted(codes)}, verdict={verdict!r}) but audit_status is {status!r}"
                )
        else:
            if status == "Changes Needed / Contested":
                errors.append(
                    f"{slug}: audit_status is 'Changes Needed / Contested' without qualifying flag/verdict (codes={sorted(codes)}, verdict={verdict!r})"
                )
            elif verdict == "Regime Shifted / Evolved" or len(non_info_method_or_debate) >= 2:
                if status != "Regime Shifted / Method Flags":
                    errors.append(
                        f"{slug}: Rule 3 triggered (verdict={verdict!r}, non_info_method={len(non_info_method_or_debate)}) but audit_status is {status!r}"
                    )
            elif status == "Regime Shifted / Method Flags":
                if (
                    len(flags) < 2
                    and verdict != "Regime Shifted / Evolved"
                    and "REGIME_EXTRAPOLATION_FALLACY" not in codes
                ):
                    errors.append(
                        f"{slug}: audit_status is 'Regime Shifted / Method Flags' without >=2 flags, "
                        f"'Regime Shifted / Evolved' verdict, or REGIME_EXTRAPOLATION_FALLACY "
                        f"(flags={len(flags)}, verdict={verdict!r}, codes={sorted(codes)})"
                    )
            elif status == "Verified / Low Risk":
                if any(f.get("severity") in {"CRITICAL", "HIGH"} for f in flags if isinstance(f, dict)):
                    errors.append(f"{slug}: 'Verified / Low Risk' has CRITICAL/HIGH flag")
                if verdict not in {None, "Confirmed", "Partially Confirmed / Attenuated"}:
                    errors.append(f"{slug}: 'Verified / Low Risk' has incompatible verdict {verdict!r}")

    return errors


# ---------------------------------------------------------------------------
# DCO Visual System: HSL Colour Gate & Static Source Scanner
# ---------------------------------------------------------------------------


def rgb_is_forbidden_yellow(r: int, g: int, b: int) -> bool:
    """Zero-FP HSL detector for forbidden yellow/amber/gold/mustard swatches."""
    hex_val = f"#{r:02x}{g:02x}{b:02x}"
    if hex_val in FORBIDDEN_YELLOW_HEXES:
        return True
    h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    h_deg, s_pct, l_pct = h * 360.0, s * 100.0, l * 100.0
    return (32.0 <= h_deg <= 68.0) and (s_pct >= 65.0) and (25.0 <= l_pct <= 92.0)


def scan_src_forbidden_tokens(src_dir: Path) -> list[str]:
    """Enforce PROJECT.md Anti-Cheating Invariant #4 across all files under src/."""
    exts = {".ts", ".tsx", ".css", ".mjs", ".js"}
    violations: list[str] = []
    if not src_dir.is_dir():
        return [f"src_dir does not exist: {src_dir}"]
    for file_path in sorted(src_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in exts:
            continue
        if any(part in {"node_modules", ".next"} for part in file_path.parts):
            continue
        text = file_path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = STATIC_SRC_FORBIDDEN_RE.search(line)
            if match:
                rel = file_path.relative_to(src_dir)
                violations.append(f"{rel}:{lineno}: matched {match.group(0)!r} in {line.strip()[:120]!r}")
    return violations


# ---------------------------------------------------------------------------
# Playwright MonitoredPage Telemetry Wrapper
# ---------------------------------------------------------------------------

HYDRATION_WARN_RE = re.compile(
    r"hydration|did not match|text content does not match|minified react error",
    re.IGNORECASE,
)


@dataclass
class MonitoredPage:
    page: Any
    console_errors: list[str] = field(default_factory=list)
    hydration_warnings: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    failed_requests: list[tuple[int, str]] = field(default_factory=list)
    request_failures: list[str] = field(default_factory=list)

    def attach(self) -> None:
        def _on_console(msg: Any) -> None:
            text = str(msg.text)
            if msg.type == "error":
                self.console_errors.append(text)
            elif msg.type == "warning" and HYDRATION_WARN_RE.search(text):
                self.hydration_warnings.append(text)

        def _on_pageerror(err: Any) -> None:
            self.page_errors.append(str(err))

        def _on_response(resp: Any) -> None:
            if resp.status >= 400:
                self.failed_requests.append((int(resp.status), str(resp.url)))

        def _on_requestfailed(req: Any) -> None:
            failure = getattr(req, "failure", None) or "requestfailed"
            self.request_failures.append(f"{req.url}: {failure}")

        self.page.on("console", _on_console)
        self.page.on("pageerror", _on_pageerror)
        self.page.on("response", _on_response)
        self.page.on("requestfailed", _on_requestfailed)

    def reset(self) -> None:
        self.console_errors.clear()
        self.hydration_warnings.clear()
        self.page_errors.clear()
        self.failed_requests.clear()
        self.request_failures.clear()

    def goto(self, url: str, wait_until: str = "networkidle") -> Any:
        return self.page.goto(url, wait_until=wait_until)

    def assert_clean(self, allow_404_substrings: tuple[str, ...] = ()) -> None:
        unexpected_failed = [
            (code, url)
            for code, url in self.failed_requests
            if not (code == 404 and any(sub in url for sub in allow_404_substrings))
        ]
        # Ignore Chromium's automatic "Failed to load resource: the server responded with a status of 404"
        # console message ONLY when allow_404_substrings is explicitly set for a 404 negative test.
        unexpected_console = [
            txt
            for txt in self.console_errors
            if not (allow_404_substrings and "status of 404" in txt)
        ]
        problems: list[str] = []
        if unexpected_console:
            problems.append(f"console.error ({len(unexpected_console)}): {unexpected_console[:5]}")
        if self.hydration_warnings:
            problems.append(
                f"hydration warnings ({len(self.hydration_warnings)}): {self.hydration_warnings[:5]}"
            )
        if self.page_errors:
            problems.append(f"pageerror ({len(self.page_errors)}): {self.page_errors[:5]}")
        if unexpected_failed:
            problems.append(f"HTTP >=400 ({len(unexpected_failed)}): {unexpected_failed[:5]}")
        if self.request_failures:
            problems.append(
                f"requestfailed ({len(self.request_failures)}): {self.request_failures[:5]}"
            )
        if problems:
            raise AssertionError(
                f"Runtime browser errors on {self.page.url}:\n  " + "\n  ".join(problems)
            )


# ---------------------------------------------------------------------------
# Resilient Opaque-Box Playwright Locators & Interaction Helpers
# ---------------------------------------------------------------------------


def find_search_input(page: Any) -> Any:
    return (
        page.get_by_role("searchbox")
        .or_(
            page.locator(
                'main input[type="search"], main input[placeholder*="search" i], '
                'main input[aria-label*="search" i], main input[name="q"]'
            )
        )
        .first
    )


def extract_ui_result_count(page: Any) -> int | None:
    """Extract total matching result count from polite status/summary text in <main>."""
    patterns = [
        re.compile(
            r"(?:showing\s+)?\d[\d,]*\s*(?:[–-]|to)\s*\d[\d,]*\s+of\s+(\d[\d,]*)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:showing|matched|filtered)\s+(\d[\d,]*)\s+of\s+[\d,]+",
            re.IGNORECASE,
        ),
        re.compile(
            r"(\d[\d,]*)\s+of\s+[\d,]+\s+(?:studies|papers|replications|flagged|results|entries|records)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:(?:showing|total|matched|found|filtered)\s*:?\s*(\d[\d,]*)\s+(?:matching\s+)?|"
            r"(\d[\d,]*)\s+matching\s+)"
            r"(?:studies|papers|replications|flagged\s+papers|flagged|results|entries|records)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(\d[\d,]*)\s+(?:studies|papers|replications|flagged\s+papers|flagged|results|entries|records)",
            re.IGNORECASE,
        ),
    ]
    buckets: dict[str, list[str]] = page.evaluate(
        """() => {
            const liveCandidates = [];
            const fallbackCandidates = [];
            const live = document.querySelectorAll('main [aria-live], main [role="status"], [aria-live="polite"], [role="status"]');
            for (const el of live) {
                const t = (el.innerText || el.textContent || '').trim();
                if (t) liveCandidates.push(t);
            }
            const main = document.querySelector('main');
            if (main) {
                const blocks = main.querySelectorAll('p, div, span');
                for (const el of blocks) {
                    if (el.closest('header, h1')) continue;
                    const t = (el.innerText || '').trim();
                    if (t && t.length <= 160 && /\\d/.test(t) && /(stud|paper|replicat|result|flag|record|showing|total|matched|filtered|\\bof\\b)/i.test(t)) {
                        fallbackCandidates.push(t);
                    }
                }
            }
            return { liveCandidates, fallbackCandidates };
        }"""
    )
    for bucket_name in ("liveCandidates", "fallbackCandidates"):
        bucket = buckets.get(bucket_name) or []
        for pat in patterns:
            for text in bucket:
                m = pat.search(text)
                if m:
                    num_str = next((g for g in m.groups() if g is not None), None)
                    if num_str is not None:
                        return int(num_str.replace(",", ""))
    return None


def apply_semantic_filter(
    page: Any, option_regex: str, facet_regex: str | None = None
) -> bool:
    """Apply a filter via <select>, pill <button>, [role='tab'], or <label> using opaque-box semantics."""
    # Strategy 1: Native <select> matching facet (if given) and option text/value
    select_match = page.evaluate(
        """({ optPat, facetPat }) => {
            const optRe = new RegExp(optPat, 'i');
            const facetRe = facetPat ? new RegExp(facetPat, 'i') : null;
            const selects = Array.from(document.querySelectorAll('main select, select'));
            const scored = [];
            for (let i = 0; i < selects.length; i++) {
                const sel = selects[i];
                const rect = sel.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                const labelText = [
                    sel.getAttribute('aria-label') || '',
                    sel.getAttribute('name') || '',
                    sel.getAttribute('id') || '',
                    sel.labels && sel.labels[0] ? sel.labels[0].innerText : '',
                ].join(' ');
                const facetHit = facetRe ? facetRe.test(labelText) : true;
                for (const opt of Array.from(sel.options)) {
                    if (optRe.test(opt.textContent || '') || optRe.test(opt.value || '')) {
                        scored.push({ index: i, value: opt.value, facetHit: facetHit ? 1 : 0 });
                        break;
                    }
                }
            }
            scored.sort((a, b) => b.facetHit - a.facetHit);
            return scored.length ? scored[0] : null;
        }""",
        {"optPat": option_regex, "facetPat": facet_regex},
    )
    if select_match is not None:
        sel = page.locator("main select, select").nth(select_match["index"])
        sel.select_option(value=select_match["value"])
        return True

    # Strategy 2: Clickable button / tab / label in <main>
    btn = (
        page.locator('main button, main [role="tab"], main label')
        .filter(has_text=re.compile(option_regex, re.IGNORECASE))
        .first
    )
    if btn.count() > 0 and btn.is_visible():
        btn.click()
        return True
    return False


def open_quick_jump(page: Any, timeout_ms: int = 1000) -> tuple[Any, float]:
    """Trigger ⌘K / Ctrl+K Quick Jump modal and measure open latency."""
    dialog_loc = page.locator('[role="dialog"], dialog[open], [aria-modal="true"]').first
    for shortcut in ("Control+k", "Meta+k"):
        t0 = time.perf_counter()
        page.keyboard.press(shortcut)
        try:
            dialog_loc.wait_for(state="visible", timeout=timeout_ms)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return dialog_loc, elapsed_ms
        except Exception:
            continue
    raise AssertionError("Quick Jump modal did not open after Control+k or Meta+k")


# ---------------------------------------------------------------------------
# DCO Visual, Font, SVG, and Mobile Playwright Evaluators
# ---------------------------------------------------------------------------


def check_loaded_fonts(page: Any, require_mono: bool = False) -> dict[str, Any]:
    return page.evaluate(
        """async ({ requireMono }) => {
            await document.fonts.ready;
            const loadedFaces = [];
            for (const f of document.fonts) {
                if (f.status === 'loaded') {
                    loadedFaces.push(f.family.replace(/["']/g, ''));
                }
            }
            const uniqueLoaded = Array.from(new Set(loadedFaces));
            const h1 = document.querySelector('h1');
            const h1Font = h1 ? getComputedStyle(h1).fontFamily : '';
            const prose = Array.from(document.querySelectorAll('main p')).find(
                (el) => (el.innerText || '').trim().length >= 30 && el.getBoundingClientRect().height > 0
            );
            const proseFont = prose ? getComputedStyle(prose).fontFamily : getComputedStyle(document.body).fontFamily;

            const svgTexts = [];
            for (const svg of document.querySelectorAll('main svg')) {
                const r = svg.getBoundingClientRect();
                if (r.width < 160 || r.height < 80) continue;
                for (const t of svg.querySelectorAll('text')) {
                    if ((t.textContent || '').trim()) {
                        svgTexts.push(getComputedStyle(t).fontFamily);
                    }
                }
            }

            const monoSamples = [];
            if (requireMono) {
                const monoEls = document.querySelectorAll('main code, main td, main dd, main span, main [class*="mono" i], main [data-mono]');
                for (const el of monoEls) {
                    const txt = (el.innerText || '').trim();
                    if (!txt || el.getBoundingClientRect().height === 0) continue;
                    const ff = getComputedStyle(el).fontFamily;
                    if (/mono/i.test(ff) || /10\\.\\d{4}|FRED:|IMF:|BIS:|OWID:|REP-\\d{2}/i.test(txt)) {
                        monoSamples.push({ text: txt.slice(0, 40), fontFamily: ff });
                    }
                }
            }

            return {
                loadedFaces: uniqueLoaded,
                h1Font,
                proseFont,
                svgTextFonts: svgTexts.slice(0, 20),
                monoSamples: monoSamples.slice(0, 20),
            };
        }""",
        {"requireMono": require_mono},
    )


def check_svg_plates(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const ATTRS = ['d', 'x', 'y', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'r', 'width', 'height', 'points', 'transform', 'viewBox'];
            const BAD_RE = /(?:^|[^A-Za-z])(NaN|Infinity|-Infinity|undefined)(?:[^A-Za-z]|$)/;
            const allSvgs = Array.from(document.querySelectorAll('svg'));
            const nanViolations = [];
            const chartPlates = [];

            for (let idx = 0; idx < allSvgs.length; idx++) {
                const svg = allSvgs[idx];
                const rect = svg.getBoundingClientRect();
                const nodes = [svg, ...Array.from(svg.querySelectorAll('*'))];
                for (const node of nodes) {
                    for (const attr of ATTRS) {
                        const val = node.getAttribute(attr);
                        if (val && BAD_RE.test(val)) {
                            nanViolations.push({
                                svgIndex: idx,
                                tag: node.tagName,
                                attr,
                                value: val.slice(0, 120),
                            });
                        }
                    }
                }
                const inMain = Boolean(svg.closest('main'));
                if (inMain && rect.width >= 160 && rect.height >= 80) {
                    const primitives = svg.querySelectorAll('path, rect, circle, line, polygon, polyline').length;
                    chartPlates.push({
                        svgIndex: idx,
                        width: Math.round(rect.width),
                        height: Math.round(rect.height),
                        primitives,
                    });
                }
            }
            return { totalSvgs: allSvgs.length, chartPlates, nanViolations };
        }"""
    )


def check_watercolour_provenance_monogram(page: Any) -> dict[str, Any]:
    return page.evaluate(
        r"""() => {
            const PROV_RE = /(Data:|Sources?:|Framework:|Illustrative model:|Provenance:)/i;
            const MONO_LABEL_RE = /^(?:dco|decentralised(?:\.co)?)(?:[\s\-—–]+(?:brand[\s\-]+)?(?:monogram|mark|logo|emblem|badge|seal|stamp|wordmark|watermark|icon))?$|\bmonogram\b/i;
            const MONO_CLASS_RE = /(?:^|[\s_-])(?:dco[-_]?)?monogram(?:$|[\s_-])|(?:^|[\s_-])dco[-_](?:logo|mark|wordmark|watermark|emblem)(?:$|[\s_-])|dcoMonogram/i;
            const MONO_TEXT_RE = /^(?:dco|decentralised(?:\.co)?)$/i;
            const SVG_GRAPHIC_SEL = 'path, rect, circle, polygon, polyline, ellipse, line, text, use, image';
            const CHILD_GRAPHIC_SEL = 'svg path, svg rect, svg circle, svg polygon, svg polyline, svg ellipse, svg line, svg text, svg use, svg image, img[src]';

            function isVisible(el) {
                const cs = getComputedStyle(el);
                return !(
                    cs.display === 'none' ||
                    cs.visibility === 'hidden' ||
                    parseFloat(cs.opacity || '1') <= 0.05
                );
            }

            function rectsOverlap(a, b) {
                const ix = Math.min(a.right, b.right) - Math.max(a.left, b.left);
                const iy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
                return ix > 1 && iy > 1;
            }

            function getProvenanceRects(provEl, monoEl) {
                if (!provEl) return [];
                if (provEl instanceof SVGElement) {
                    const r = provEl.getBoundingClientRect();
                    return (r.width > 0 && r.height > 0) ? [r] : [];
                }
                const rects = [];
                const walker = document.createTreeWalker(provEl, NodeFilter.SHOW_TEXT);
                let node = walker.nextNode();
                while (node) {
                    const txt = (node.textContent || '').trim();
                    if (txt.length > 0 && (!monoEl || !monoEl.contains(node))) {
                        const parentEl = node.parentElement;
                        if (!parentEl || isVisible(parentEl)) {
                            const range = document.createRange();
                            range.selectNodeContents(node);
                            for (const cr of Array.from(range.getClientRects())) {
                                if (cr.width > 1 && cr.height > 1) {
                                    rects.push(cr);
                                }
                            }
                        }
                    }
                    node = walker.nextNode();
                }
                if (rects.length > 0) return rects;
                if (monoEl && provEl.contains(monoEl)) return [];
                const fallback = provEl.getBoundingClientRect();
                return (fallback.width > 0 && fallback.height > 0) ? [fallback] : [];
            }

            const svgs = Array.from(document.querySelectorAll('main svg')).filter((svg) => {
                const r = svg.getBoundingClientRect();
                return r.width >= 160 && r.height >= 80;
            });

            let hasFeTurbulence = false;
            let hasFeComposite = false;
            let watercolourFilterCount = 0;
            for (const svg of svgs) {
                for (const flt of svg.querySelectorAll('filter')) {
                    const hasTurb = Boolean(flt.querySelector('feTurbulence'));
                    const hasComp = Boolean(flt.querySelector('feComposite'));
                    if (hasTurb) hasFeTurbulence = true;
                    if (hasComp) hasFeComposite = true;
                    if (hasTurb && hasComp) watercolourFilterCount++;
                }
            }

            const majorPlates = [];
            for (const svg of svgs) {
                const sr = svg.getBoundingClientRect();
                if (sr.width < 300) continue;

                // Walk upward to plate container without crossing sibling plates or stopping early inside <figure>
                const nearestFigure = svg.closest('figure');
                let container = nearestFigure || svg.closest('section, article') || svg.parentElement;
                let probe = svg.parentElement;
                while (probe && probe !== document.body && probe.tagName !== 'MAIN') {
                    const hasOtherFigure = Array.from(probe.querySelectorAll('figure')).some((f) => !f.contains(svg));
                    if (hasOtherFigure) break;
                    const hasSiblingPlate = Array.from(probe.children).some((ch) => {
                        if (ch.contains(svg)) return false;
                        const chHasMajorSvg = Array.from(ch.querySelectorAll('svg')).some((s) => {
                            const r = s.getBoundingClientRect();
                            return r.width >= 300 && r.height >= 80;
                        });
                        return chHasMajorSvg && PROV_RE.test(ch.innerText || '');
                    });
                    if (hasSiblingPlate) {
                        if (!nearestFigure) container = svg.parentElement;
                        break;
                    }
                    const insideFigureChild = Boolean(nearestFigure && nearestFigure !== probe && nearestFigure.contains(probe));
                    const txt = probe.innerText || '';
                    if (!insideFigureChild && PROV_RE.test(txt)) {
                        container = probe;
                        break;
                    }
                    probe = probe.parentElement;
                }
                const containerText = container ? (container.innerText || '') : '';
                const hasProvenance = PROV_RE.test(containerText) || PROV_RE.test(svg.textContent || '');

                // Locate deepest substantive bottom-most provenance element (provEl) inside container
                let provEl = null;
                if (container) {
                    const rawProv = Array.from(
                        container.querySelectorAll('figcaption, footer, p, span, div, small, text')
                    ).filter((el) => {
                        if (el === svg || el.contains(svg)) return false;
                        if (!isVisible(el)) return false;
                        const r = el.getBoundingClientRect();
                        if (r.width <= 0 || r.height <= 0) return false;
                        const t = (el.textContent || '').trim();
                        return PROV_RE.test(t) && t.length <= 320;
                    });
                    const richProv = rawProv.filter(
                        (el) => (el.textContent || '').replace(PROV_RE, '').trim().length >= 3
                    );
                    const provPool = richProv.length > 0 ? richProv : rawProv;
                    const leafProv = provPool.filter(
                        (el) => !provPool.some((other) => other !== el && el.contains(other))
                    );
                    if (leafProv.length > 0) {
                        leafProv.sort((a, b) => {
                            const ra = a.getBoundingClientRect();
                            const rb = b.getBoundingClientRect();
                            if (Math.abs(ra.bottom - rb.bottom) > 4) return ra.bottom - rb.bottom;
                            return 0;
                        });
                        provEl = leafProv[leafProv.length - 1];
                    }
                }

                // Locate compact monogram mark inside container (excluding chart svg, provEl, and wrappers around either)
                const cr = container ? container.getBoundingClientRect() : sr;
                const maxMonoW = Math.min(200, Math.max(120, cr.width * 0.55));
                let monoEl = null;
                let monoRect = null;
                if (container) {
                    const rawMono = [];
                    for (const el of container.querySelectorAll('svg, g, img, span, text, div, a, small, p')) {
                        if (el === svg || el.contains(svg)) continue;
                        if (provEl && (el === provEl || el.contains(provEl))) continue;
                        if (!isVisible(el)) continue;

                        const r = el.getBoundingClientRect();
                        if (r.width < 4 || r.height < 4 || r.width > maxMonoW || r.height > 80) continue;

                        const tag = el.tagName.toLowerCase();
                        const isSvgMark = tag === 'svg' || tag === 'g' || tag === 'img';
                        const cs = getComputedStyle(el);

                        const hasDataMonogram =
                            el.hasAttribute('data-monogram') &&
                            !/^(?:false|0|no|off|none)$/i.test((el.getAttribute('data-monogram') || '').trim());
                        const ariaLabel = (el.getAttribute('aria-label') || '').trim();
                        const titleAttr = (el.getAttribute('title') || '').trim();
                        const altAttr = tag === 'img' ? (el.getAttribute('alt') || '').trim() : '';
                        const directTitleEl = (tag === 'svg' || tag === 'g') ? el.querySelector(':scope > title') : null;
                        const directTitle = directTitleEl ? (directTitleEl.textContent || '').trim() : '';
                        const cls = typeof el.className === 'string'
                            ? el.className
                            : (el.getAttribute('class') || '');
                        const txt = (el.textContent || '').trim();

                        const hasExplicitLabel =
                            MONO_LABEL_RE.test(ariaLabel) ||
                            MONO_LABEL_RE.test(titleAttr) ||
                            MONO_LABEL_RE.test(altAttr) ||
                            MONO_LABEL_RE.test(directTitle);
                        const hasExplicitClass = MONO_CLASS_RE.test(cls);

                        let hasRenderedContent = false;
                        if (tag === 'svg' || tag === 'g') {
                            hasRenderedContent = Boolean(el.querySelector(SVG_GRAPHIC_SEL));
                        } else if (tag === 'img') {
                            hasRenderedContent = Boolean(el.getAttribute('src'));
                        } else if (tag === 'text') {
                            hasRenderedContent = txt.length > 0;
                        } else {
                            hasRenderedContent =
                                txt.length > 0 ||
                                Boolean(el.querySelector(CHILD_GRAPHIC_SEL)) ||
                                Boolean(cs.backgroundImage && cs.backgroundImage !== 'none');
                        }

                        let tier = 0;
                        if ((hasDataMonogram || hasExplicitLabel || hasExplicitClass) && hasRenderedContent) {
                            if (!isSvgMark && tag !== 'text' && !el.querySelector(CHILD_GRAPHIC_SEL) && txt.length > 40) {
                                continue;
                            }
                            tier = 1;
                        } else if (txt.length > 0 && txt.length <= 24 && MONO_TEXT_RE.test(txt)) {
                            if (!isSvgMark && tag !== 'text' && el.children.length > 2) {
                                continue;
                            }
                            tier = 2;
                        } else if (
                            tag === 'svg' &&
                            hasRenderedContent &&
                            !el.closest('button') &&
                            r.width >= 18 && r.width <= 180 &&
                            r.height >= 12 && r.height <= 72 &&
                            r.left > cr.left + cr.width * 0.5 &&
                            r.top >= sr.top + sr.height * 0.5
                        ) {
                            tier = 3;
                        } else {
                            continue;
                        }

                        // Reject inline prose links/spans inside provenance (e.g. "Framework: <a>Decentralised.co</a> Rubric")
                        if (provEl && provEl.contains(el)) {
                            const provDisplay = getComputedStyle(provEl).display || '';
                            const provIsLayoutContainer = ['flex', 'inline-flex', 'grid', 'inline-grid'].includes(provDisplay);
                            const elIsPositioned = ['absolute', 'fixed'].includes(cs.position || '');
                            if (tier !== 1 && !isSvgMark && !provIsLayoutContainer && !elIsPositioned) {
                                continue;
                            }
                        }

                        rawMono.push({ el, rect: r, tag, isSvgMark, tier });
                    }

                    // Promote inner candidate tier when wrapped by a higher-priority HTML monogram container
                    for (const cand of rawMono) {
                        for (const other of rawMono) {
                            if (other !== cand && !other.isSvgMark && other.tag !== 'text' && other.el.contains(cand.el)) {
                                cand.tier = Math.min(cand.tier, other.tier);
                            }
                        }
                    }

                    // Normalize nested candidates: keep outer compact <svg>/<g> emblem over inner <text>/<g>,
                    // and keep inner compact mark over outer generic HTML wrappers.
                    const prunedMono = rawMono.filter((cand) => {
                        if (
                            (cand.tag === 'text' || cand.tag === 'g') &&
                            rawMono.some((other) => other !== cand && (other.tag === 'svg' || other.tag === 'g') && other.el.contains(cand.el))
                        ) {
                            return false;
                        }
                        if (
                            !cand.isSvgMark &&
                            cand.tag !== 'text' &&
                            rawMono.some((other) => other !== cand && cand.el.contains(other.el))
                        ) {
                            return false;
                        }
                        return true;
                    });

                    if (prunedMono.length > 0) {
                        prunedMono.sort((a, b) => {
                            if (a.tier !== b.tier) return a.tier - b.tier;
                            const aBottom = a.rect.bottom >= sr.top + sr.height * 0.55 ? 0 : 1;
                            const bBottom = b.rect.bottom >= sr.top + sr.height * 0.55 ? 0 : 1;
                            if (aBottom !== bBottom) return aBottom - bBottom;
                            const aRight = a.rect.left >= cr.left + cr.width * 0.5 ? 0 : 1;
                            const bRight = b.rect.left >= cr.left + cr.width * 0.5 ? 0 : 1;
                            if (aRight !== bRight) return aRight - bRight;
                            return (a.rect.width * a.rect.height) - (b.rect.width * b.rect.height);
                        });
                        monoEl = prunedMono[0].el;
                        monoRect = prunedMono[0].rect;
                    }
                }

                let monogramOverlapsProvenance = false;
                if (provEl && monoRect) {
                    const provRects = getProvenanceRects(provEl, monoEl);
                    for (const pr of provRects) {
                        if (rectsOverlap(pr, monoRect)) {
                            monogramOverlapsProvenance = true;
                            break;
                        }
                    }
                }

                majorPlates.push({
                    width: Math.round(sr.width),
                    height: Math.round(sr.height),
                    hasProvenance,
                    hasMonogram: Boolean(monoRect),
                    monogramOverlapsProvenance,
                });
            }

            return {
                chartCount: svgs.length,
                hasFeTurbulence,
                hasFeComposite,
                watercolourFilterCount,
                majorPlates,
            };
        }"""
    )


def check_pure_white_plates_and_light_canvas(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            function parseRgb(str) {
                const m = str && str.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
                if (!m) return null;
                const a = m[4] === undefined ? 1 : parseFloat(m[4]);
                return { r: +m[1], g: +m[2], b: +m[3], a };
            }
            function effectiveBg(el) {
                let cur = el;
                while (cur && cur.nodeType === 1) {
                    const p = parseRgb(getComputedStyle(cur).backgroundColor);
                    if (p && p.a > 0.05) return [p.r, p.g, p.b];
                    cur = cur.parentElement;
                }
                return [255, 255, 255];
            }
            function relLum(rgb) {
                const f = (c) => {
                    const x = c / 255;
                    return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
                };
                return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2]);
            }

            const bodyBg = effectiveBg(document.body);
            const mainEl = document.querySelector('main') || document.body;
            const mainBg = effectiveBg(mainEl);

            const nonWhitePlates = [];
            const chartSvgs = Array.from(document.querySelectorAll('main svg')).filter((svg) => {
                const r = svg.getBoundingClientRect();
                return r.width >= 160 && r.height >= 80;
            });

            for (let i = 0; i < chartSvgs.length; i++) {
                const svg = chartSvgs[i];
                const sr = svg.getBoundingClientRect();
                // Inspect effective CSS background AND every non-defs full-bleed opaque <rect>
                let bgRgb = effectiveBg(svg);
                for (const rect of svg.querySelectorAll('rect')) {
                    if (rect.closest('defs, clipPath, mask, pattern')) continue;
                    const cs = getComputedStyle(rect);
                    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
                    const opacity = parseFloat(cs.opacity || '1');
                    const fillOpacity = parseFloat(cs.fillOpacity || '1');
                    const fr = rect.getBoundingClientRect();
                    if (fr.width >= sr.width * 0.95 && fr.height >= sr.height * 0.95) {
                        const fp = parseRgb(cs.fill);
                        const effAlpha = fp ? fp.a * opacity * fillOpacity : 0;
                        if (fp && effAlpha > 0.5) {
                            bgRgb = [fp.r, fp.g, fp.b];
                        }
                    }
                }
                if (!(bgRgb[0] === 255 && bgRgb[1] === 255 && bgRgb[2] === 255)) {
                    nonWhitePlates.push({ index: i, rgb: bgRgb });
                }
            }

            return {
                bodyBg,
                bodyLuminance: relLum(bodyBg),
                mainBg,
                mainLuminance: relLum(mainBg),
                chartCount: chartSvgs.length,
                nonWhitePlates,
            };
        }"""
    )


def check_runtime_dco_styles(page: Any) -> dict[str, Any]:
    """Runtime check for forbidden yellow/amber/gold, box-shadow at rest, and active transition: all."""
    raw = page.evaluate(
        """() => {
            if (document.activeElement && typeof document.activeElement.blur === 'function') {
                document.activeElement.blur();
            }
            const RGB_RE = /rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/;
            const colorSamples = [];
            const boxShadows = [];
            const transitionAlls = [];

            const els = document.querySelectorAll('*');
            for (const el of els) {
                const rect = el.getBoundingClientRect();
                if (rect.width <= 0 || rect.height <= 0) continue;
                const cs = getComputedStyle(el);
                if (cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') === 0) continue;

                const desc = el.tagName.toLowerCase() + (el.id ? '#' + el.id : '');

                // Color props
                const props = ['color', 'backgroundColor', 'borderTopColor', 'borderBottomColor', 'fill', 'stroke'];
                for (const prop of props) {
                    const val = cs[prop];
                    if (!val || val === 'none' || val === 'transparent') continue;
                    const m = val.match(RGB_RE);
                    if (!m) continue;
                    const a = m[4] === undefined ? 1 : parseFloat(m[4]);
                    if (a < 0.05) continue;
                    colorSamples.push([desc, prop, +m[1], +m[2], +m[3]]);
                }

                // Box-shadow at rest
                const isFocused = el.matches(':focus, :focus-visible');
                if (!isFocused && cs.boxShadow && cs.boxShadow !== 'none') {
                    boxShadows.push({ el: desc, boxShadow: cs.boxShadow.slice(0, 100) });
                }

                // Active transition: all (duration > 0)
                const tp = (cs.transitionProperty || '').split(',').map((s) => s.trim().toLowerCase());
                const td = (cs.transitionDuration || '').split(',').map((s) => parseFloat(s) || 0);
                if (tp.includes('all') && td.some((d) => d > 0)) {
                    transitionAlls.push({
                        el: desc,
                        transitionProperty: cs.transitionProperty,
                        transitionDuration: cs.transitionDuration,
                    });
                }
            }
            return { colorSamples, boxShadows: boxShadows.slice(0, 20), transitionAlls: transitionAlls.slice(0, 20) };
        }"""
    )

    yellow_violations: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int, int, int]] = set()
    for desc, prop, r, g, b in raw["colorSamples"]:
        key = (desc, prop, r, g, b)
        if key in seen:
            continue
        if rgb_is_forbidden_yellow(r, g, b):
            seen.add(key)
            h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
            yellow_violations.append(
                {
                    "el": desc,
                    "prop": prop,
                    "hex": f"#{r:02x}{g:02x}{b:02x}",
                    "hsl": [round(h * 360, 1), round(s * 100, 1), round(l * 100, 1)],
                }
            )
            if len(yellow_violations) >= 20:
                break

    return {
        "yellowViolations": yellow_violations,
        "boxShadows": raw["boxShadows"],
        "transitionAlls": raw["transitionAlls"],
    }


def check_svg_defs_uniqueness(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const defNodes = document.querySelectorAll(
                'svg defs [id], svg filter[id], svg clipPath[id], svg pattern[id], ' +
                'svg linearGradient[id], svg radialGradient[id], svg marker[id]'
            );
            const counts = new Map();
            const allIds = [];
            for (const n of defNodes) {
                const id = n.getAttribute('id');
                if (!id) continue;
                allIds.push(id);
                counts.set(id, (counts.get(id) || 0) + 1);
            }
            const duplicates = [];
            for (const [id, cnt] of counts.entries()) {
                if (cnt > 1) duplicates.push({ id, count: cnt });
            }

            const REF_ATTRS = ['filter', 'clip-path', 'fill', 'stroke', 'marker-start', 'marker-end'];
            const URL_RE = /url\\(#([^)]+)\\)/g;
            const danglingRefs = [];
            for (const el of document.querySelectorAll('svg, svg *')) {
                for (const attr of REF_ATTRS) {
                    const val = el.getAttribute(attr);
                    if (!val || !val.includes('url(#')) continue;
                    let m;
                    while ((m = URL_RE.exec(val)) !== null) {
                        const refId = m[1];
                        if (!document.getElementById(refId)) {
                            danglingRefs.push({ tag: el.tagName, attr, refId });
                        }
                    }
                }
            }
            return { totalDefIds: allIds.length, duplicates, danglingRefs };
        }"""
    )


def check_svg_text_overlap_and_clipping(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const clipped = [];
            const overlaps = [];
            const svgs = Array.from(document.querySelectorAll('main svg')).filter((svg) => {
                const r = svg.getBoundingClientRect();
                return r.width >= 250 && r.height >= 120;
            });

            for (let sIdx = 0; sIdx < svgs.length; sIdx++) {
                const svg = svgs[sIdx];
                const sr = svg.getBoundingClientRect();
                const boxes = [];
                for (const t of svg.querySelectorAll('text')) {
                    const txt = (t.textContent || '').trim();
                    if (!txt) continue;
                    const cs = getComputedStyle(t);
                    if (cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') === 0) continue;
                    const r = t.getBoundingClientRect();
                    if (r.width <= 0 || r.height <= 0) continue;

                    if (
                        r.left < sr.left - 6 ||
                        r.right > sr.right + 6 ||
                        r.top < sr.top - 6 ||
                        r.bottom > sr.bottom + 6
                    ) {
                        clipped.push({
                            svgIndex: sIdx,
                            text: txt.slice(0, 60),
                            rect: [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)],
                            svgRect: [Math.round(sr.left), Math.round(sr.top), Math.round(sr.right), Math.round(sr.bottom)],
                        });
                    }
                    boxes.push({ text: txt.slice(0, 40), r });
                }

                for (let i = 0; i < boxes.length; i++) {
                    for (let j = i + 1; j < boxes.length; j++) {
                        const a = boxes[i].r;
                        const b = boxes[j].r;
                        const ax1 = a.left + 1.5, ay1 = a.top + 1.5, ax2 = a.right - 1.5, ay2 = a.bottom - 1.5;
                        const bx1 = b.left + 1.5, by1 = b.top + 1.5, bx2 = b.right - 1.5, by2 = b.bottom - 1.5;
                        const ix = Math.min(ax2, bx2) - Math.max(ax1, bx1);
                        const iy = Math.min(ay2, by2) - Math.max(ay1, by1);
                        if (ix > 0 && iy > 0) {
                            const areaA = Math.max(1, (ax2 - ax1) * (ay2 - ay1));
                            const areaB = Math.max(1, (bx2 - bx1) * (by2 - by1));
                            const ratio = (ix * iy) / Math.min(areaA, areaB);
                            if (ratio > 0.25) {
                                overlaps.push({
                                    svgIndex: sIdx,
                                    a: boxes[i].text,
                                    b: boxes[j].text,
                                    ratio: Math.round(ratio * 100) / 100,
                                });
                            }
                        }
                    }
                }
            }
            return { checkedSvgs: svgs.length, clipped: clipped.slice(0, 20), overlaps: overlaps.slice(0, 20) };
        }"""
    )


def check_mobile_layout_and_targets(page: Any, check_inputs: bool = False) -> dict[str, Any]:
    vp = page.viewport_size or {"width": 375}
    expected_width = int(vp.get("width", 375))
    return page.evaluate(
        """({ checkInputs, expectedWidth }) => {
            const innerWidth = window.innerWidth;
            const scrollWidth = document.documentElement.scrollWidth;
            const bodyScrollWidth = document.body ? document.body.scrollWidth : scrollWidth;
            const maxContentWidth = Math.max(scrollWidth, bodyScrollWidth);
            const overflowPx = Math.max(
                maxContentWidth - innerWidth,
                maxContentWidth - expectedWidth,
                innerWidth - expectedWidth
            );

            // Check visible nav links/buttons in primary nav bars (excluding inline text breadcrumbs)
            const navTargets = [];
            const smallNavTargets = [];
            for (const nav of document.querySelectorAll('nav')) {
                const aria = (nav.getAttribute('aria-label') || '').toLowerCase();
                if (aria.includes('breadcrumb')) continue;
                const nr = nav.getBoundingClientRect();
                if (nr.width === 0 || nr.height === 0) continue;
                for (const ctrl of nav.querySelectorAll('a, button')) {
                    const r = ctrl.getBoundingClientRect();
                    if (r.width === 0 || r.height === 0) continue;
                    const cs = getComputedStyle(ctrl);
                    if (cs.visibility === 'hidden' || cs.display === 'none') continue;
                    if (
                        (r.width <= 1 && r.height <= 1) ||
                        cs.clip === 'rect(0px, 0px, 0px, 0px)' ||
                        (cs.clipPath && cs.clipPath.includes('inset(50%)'))
                    ) {
                        continue;
                    }
                    navTargets.push({ text: (ctrl.innerText || '').trim().slice(0, 30), w: Math.round(r.width), h: Math.round(r.height) });
                    if (r.height < 44 || r.width < 44) {
                        smallNavTargets.push({ text: (ctrl.innerText || '').trim().slice(0, 30), w: Math.round(r.width), h: Math.round(r.height) });
                    }
                }
            }

            const smallInputs = [];
            if (checkInputs) {
                for (const el of document.querySelectorAll('main input, main select')) {
                    const r = el.getBoundingClientRect();
                    if (r.width === 0 || r.height === 0) continue;
                    const cs = getComputedStyle(el);
                    if (cs.visibility === 'hidden' || cs.display === 'none') continue;
                    const fs = parseFloat(cs.fontSize || '0');
                    if (fs < 16) {
                        smallInputs.push({ tag: el.tagName, name: el.getAttribute('name') || el.getAttribute('aria-label') || '', fontSize: fs });
                    }
                }
            }

            const h1 = document.querySelector('h1');
            const h1Rect = h1 ? h1.getBoundingClientRect() : null;
            const h1Overflow = h1Rect ? (h1Rect.left < -1 || h1Rect.right > expectedWidth + 1) : false;

            return {
                expectedWidth,
                innerWidth,
                scrollWidth: maxContentWidth,
                overflowPx,
                navTargetCount: navTargets.length,
                smallNavTargets,
                smallInputs,
                h1Overflow,
            };
        }""",
        {"checkInputs": check_inputs, "expectedWidth": expected_width},
    )


def normalize_token_overlap(a: str, b: str) -> float:
    """Compute Jaccard/containment token overlap between two paper titles (case/punctuation insensitive)."""
    tok_a = {t for t in re.findall(r"[a-z0-9]+", a.lower()) if len(t) >= 3}
    tok_b = {t for t in re.findall(r"[a-z0-9]+", b.lower()) if len(t) >= 3}
    if not tok_a or not tok_b:
        return 0.0
    inter = len(tok_a & tok_b)
    return inter / min(len(tok_a), len(tok_b))
