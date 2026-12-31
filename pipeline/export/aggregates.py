"""Algorithmic summary, audit-summary, blast-radius alluvial, and data-freshness compilers."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from models import (
    ALL_AUDIT_STATUSES,
    ALL_PILLARS,
    ALL_PROVIDERS,
    ALL_SEVERITIES,
    ALL_VERDICTS,
    ISO_UTC_RE,
    SEVERITY_ORDER,
    STATUS_ORDER,
    AuditPillar,
    AuditStatus,
    AuditSummaryData,
    BlastRadiusFlow,
    DataFreshness,
    DataProvider,
    DecadeFlagRate,
    FieldFlagRate,
    FlagSeverity,
    ReplicationDetail,
    ReplicationSummary,
    ReplicationVerdict,
    StudyDossier,
    StudyIndexItem,
    SummaryData,
)

# Concise editorial labels strictly <= 26 chars for DcoAlluvialFlow Column 0 (source).
FLAG_CODE_SHORT_LABELS: dict[str, str] = {
    "DIRECT_RETRACTION": "Direct Retraction",
    "DOCUMENTED_DATA_CODING_ERROR": "Data / Coding Error",
    "EXPRESSION_OF_CONCERN": "Expression of Concern",
    "FORMAL_CORRIGENDUM_ERRATUM": "Corrigendum / Erratum",
    "CITES_RETRACTED_WORK": "Cites Retracted Work",
    "LOW_REFERENCE_RESOLUTION": "Low Ref Resolution",
    "CONTESTED_REPLICATION_RECORD": "Contested Replication",
    "PUBLISHED_COMMENT_REPLY_DEBATE": "Published Debate",
    "TWFE_HETEROGENEOUS_TREATMENT_RISK": "TWFE Staggered Risk",
    "MULTIPLE_TESTING_DECAY_RISK": "Multiple Testing Risk",
    "SMALL_N_OR_SINGLE_REGIME_POWER": "Small-N / Power Risk",
    "CORRELATION_CAUSATION_GAP": "Correlation-Causation",
    "REVERSE_CAUSALITY_ENDOGENEITY": "Reverse Causality",
    "SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS": "Survivorship Bias",
    "REGIME_EXTRAPOLATION_FALLACY": "Regime Extrapolation",
    "LIVE_REPLICATED_REFUTED": "Live Rep: Refuted",
    "LIVE_REPLICATED_DATA_REVISED": "Live Rep: Data Revised",
    "LIVE_REPLICATED_REGIME_SHIFTED": "Live Rep: Regime Shift",
    "LIVE_REPLICATED_PARTIAL": "Live Rep: Partial",
    "LIVE_REPLICATED_CONFIRMED": "Live Rep: Confirmed",
}

# Concise editorial labels strictly <= 22 chars for DcoAlluvialFlow Column 1 (intermediary).
PILLAR_SHORT_LABELS: dict[AuditPillar, str] = {
    "Retraction & Correction": "Retraction & Notice",
    "Reference Integrity": "Reference Integrity",
    "Published Critiques & Replications": "Published Critiques",
    "Statistical & Econometric Risk": "Statistical Risk",
    "Causal Inference & Logical Fallacy Risk": "Causal & Regime Risk",
    "Live Replication Outcome": "Live Replications",
}

_DATE_YMD_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DATE_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_DATE_Q_RE = re.compile(r"^(\d{4})-?Q([1-4])$")
_DATE_YYYYMM_RE = re.compile(r"^(\d{4})(\d{2})$")
_DATE_Y_RE = re.compile(r"^(\d{4})$")


def _format_flag_source_label(code: str) -> str:
    if code in FLAG_CODE_SHORT_LABELS:
        return FLAG_CODE_SHORT_LABELS[code]
    label = " ".join(part.capitalize() for part in code.split("_") if part)
    return label[:26].rstrip()


def _parse_comparable_date(raw: str) -> tuple[int, int, int] | None:
    s = raw.strip()
    if m := _DATE_YMD_RE.fullmatch(s):
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if m := _DATE_YM_RE.fullmatch(s):
        return (int(m.group(1)), int(m.group(2)), 1)
    if m := _DATE_Q_RE.fullmatch(s):
        return (int(m.group(1)), (int(m.group(2)) - 1) * 3 + 1, 1)
    if m := _DATE_YYYYMM_RE.fullmatch(s):
        month = int(m.group(2))
        if 1 <= month <= 12:
            return (int(m.group(1)), month, 1)
    if m := _DATE_Y_RE.fullmatch(s):
        return (int(m.group(1)), 1, 1)
    return None


def derive_generated_at(
    corpus_manifest: dict[str, Any],
    audit_manifest: dict[str, Any],
    replications_manifest: dict[str, Any],
    evolution_data: dict[str, Any],
    override: str | None = None,
) -> str:
    """Deterministically derive generated_at from upstream manifests (zero wall-clock drift)."""
    if override is not None:
        cleaned = override.strip()
        if not ISO_UTC_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid --generated-at ISO-8601 UTC timestamp: {cleaned!r}")
        return cleaned

    candidates: list[str] = []
    for raw in (
        corpus_manifest.get("run_completed_at"),
        audit_manifest.get("run_completed_at"),
        replications_manifest.get("run_completed_at"),
        evolution_data.get("generated_at"),
    ):
        if isinstance(raw, str) and ISO_UTC_RE.fullmatch(raw.strip()):
            candidates.append(raw.strip())
    if not candidates:
        raise ValueError("No valid ISO-8601 UTC timestamps found in upstream manifests")
    return max(candidates)


def compute_data_freshness(
    corpus_manifest: dict[str, Any],
    audit_manifest: dict[str, Any],
    replications_manifest: dict[str, Any],
    replication_details: Sequence[ReplicationDetail],
) -> DataFreshness:
    """Compute DataFreshness with historical end_date cap <= replications data_as_of."""
    corpus_as_of = str(corpus_manifest["run_completed_at"])[:10]
    audit_as_of = str(audit_manifest["run_completed_at"])[:10]
    replications_as_of = str(replications_manifest["data_as_of"])[:10]

    rw_meta = audit_manifest.get("retraction_watch") or {}
    rw_fetched = rw_meta.get("fetched_at")
    retraction_watch_as_of = str(rw_fetched)[:10] if isinstance(rw_fetched, str) else None
    rw_rows_raw = rw_meta.get("total_rows")
    retraction_watch_rows = (
        int(rw_rows_raw)
        if isinstance(rw_rows_raw, int) and not isinstance(rw_rows_raw, bool)
        else None
    )

    cutoff = _parse_comparable_date(replications_as_of)
    overall_best: tuple[tuple[int, int, int], int, str] | None = None
    provider_best: dict[DataProvider, tuple[tuple[int, int, int], int, str]] = {}

    for rep in replication_details:
        for ds in rep.data_sources:
            parsed = _parse_comparable_date(ds.end_date)
            if parsed is None:
                continue
            if cutoff is not None and parsed > cutoff:
                # Exclude future forecast horizons (e.g. CBO 2036, IMF WEO 2031, UN 2100)
                continue
            candidate = (parsed, len(ds.end_date), ds.end_date)
            if overall_best is None or candidate > overall_best:
                overall_best = candidate
            prev = provider_best.get(ds.provider)
            if prev is None or candidate > prev:
                provider_best[ds.provider] = candidate

    providers_map: dict[DataProvider, str] = {
        provider: provider_best[provider][2]
        for provider in sorted(provider_best.keys())
    }

    return DataFreshness(
        corpus_as_of=corpus_as_of,
        audit_as_of=audit_as_of,
        replications_as_of=replications_as_of,
        retraction_watch_as_of=retraction_watch_as_of,
        retraction_watch_rows=retraction_watch_rows,
        latest_observation_date=overall_best[2] if overall_best is not None else replications_as_of,
        providers=providers_map or None,
    )


def select_spotlight_audit_slugs(
    studies: Sequence[StudyIndexItem],
    limit: int = 6,
) -> list[str]:
    """Algorithmically select field-diverse highest-severity/citation changes-needed papers."""
    primary_pool = [
        s
        for s in studies
        if s.audit_status in {"Retracted / Major Data Error", "Changes Needed / Contested"}
    ]
    if len(primary_pool) < limit:
        primary_pool = [
            s for s in studies if s.flag_count > 0 or s.audit_status != "Verified / Low Risk"
        ]

    ordered = sorted(
        primary_pool,
        key=lambda s: (
            -STATUS_ORDER[s.audit_status],
            -SEVERITY_ORDER[s.highest_severity] if s.highest_severity else 0,
            -s.citations_openalex,
            s.rank,
            s.slug,
        ),
    )

    selected: list[str] = []
    seen_slugs: set[str] = set()
    seen_fields: set[str] = set()

    # Phase 1: Include all critical/retracted papers first (highest severity & citations first)
    for item in ordered:
        if item.audit_status != "Retracted / Major Data Error":
            continue
        if len(selected) >= limit:
            break
        selected.append(item.slug)
        seen_slugs.add(item.slug)
        seen_fields.add(item.field)

    # Phase 2: Greedily pick highest-impact papers across distinct economic fields
    for item in ordered:
        if len(selected) >= limit:
            break
        if item.slug in seen_slugs or item.field in seen_fields:
            continue
        selected.append(item.slug)
        seen_slugs.add(item.slug)
        seen_fields.add(item.field)

    # Phase 3: Backfill in deterministic sort order if fewer than `limit` distinct fields exist
    for item in ordered:
        if len(selected) >= limit:
            break
        if item.slug in seen_slugs:
            continue
        selected.append(item.slug)
        seen_slugs.add(item.slug)

    return selected


def select_spotlight_replication_slugs(
    replications: Sequence[ReplicationSummary],
    studies_by_slug: dict[str, StudyIndexItem],
    limit: int = 6,
) -> list[str]:
    """Algorithmically select contrasting replications spanning all 5 verdicts & distinct themes."""
    buckets: dict[ReplicationVerdict, list[ReplicationSummary]] = {v: [] for v in ALL_VERDICTS}
    for rep in replications:
        buckets[rep.verdict].append(rep)

    def _rep_sort_key(rep: ReplicationSummary) -> tuple[int, int, str]:
        study = studies_by_slug.get(rep.paper_slug or "")
        cites = study.citations_openalex if study is not None else 0
        rank = study.rank if study is not None else 10_000
        return (-cites, rank, rep.slug)

    for verdict in ALL_VERDICTS:
        buckets[verdict].sort(key=_rep_sort_key)

    selected: list[str] = []
    seen_slugs: set[str] = set()
    seen_themes: set[str] = set()

    round_orders: tuple[tuple[ReplicationVerdict, ...], ...] = (
        (
            "Data Revised / Method Contested",
            "Refuted / Reversed",
            "Regime Shifted / Evolved",
            "Confirmed",
            "Partially Confirmed / Attenuated",
        ),
        (
            "Confirmed",
            "Regime Shifted / Evolved",
            "Refuted / Reversed",
            "Partially Confirmed / Attenuated",
            "Data Revised / Method Contested",
        ),
    )

    for round_verdicts in round_orders:
        for verdict in round_verdicts:
            if len(selected) >= limit:
                break
            candidates = [r for r in buckets[verdict] if r.slug not in seen_slugs]
            if not candidates:
                continue
            pick = next((r for r in candidates if r.theme not in seen_themes), candidates[0])
            selected.append(pick.slug)
            seen_slugs.add(pick.slug)
            seen_themes.add(pick.theme)

    return selected


def build_summary(
    studies: Sequence[StudyIndexItem],
    replications: Sequence[ReplicationSummary],
    replication_details: Sequence[ReplicationDetail],
    corpus_manifest: dict[str, Any],
    audit_manifest: dict[str, Any],
    replications_manifest: dict[str, Any],
    generated_at: str,
) -> SummaryData:
    """Compile data/generated/summary.json strictly matching SummaryData."""
    status_counter: Counter[AuditStatus] = Counter(s.audit_status for s in studies)
    audit_status_counts: dict[AuditStatus, int] = {
        status: status_counter.get(status, 0) for status in ALL_AUDIT_STATUSES
    }

    verdict_counter: Counter[ReplicationVerdict] = Counter(r.verdict for r in replications)
    verdict_counts: dict[ReplicationVerdict, int] = {
        verdict: verdict_counter.get(verdict, 0) for verdict in ALL_VERDICTS
    }

    decade_counter: Counter[str] = Counter(s.decade for s in studies)
    decade_counts: dict[str, int] = dict(
        sorted(decade_counter.items(), key=lambda kv: int(kv[0][:4]))
    )

    field_counter: Counter[str] = Counter(s.field for s in studies)
    field_counts: dict[str, int] = dict(
        sorted(field_counter.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    provider_counter: Counter[DataProvider] = Counter(
        p for r in replications for p in r.providers
    )
    provider_counts: dict[DataProvider, int] = {
        provider: provider_counter.get(provider, 0) for provider in ALL_PROVIDERS
    }

    critical_count = audit_status_counts["Retracted / Major Data Error"]
    flagged_changes_needed_count = (
        critical_count + audit_status_counts["Changes Needed / Contested"]
    )

    studies_by_slug = {s.slug: s for s in studies}
    spotlight_audit_slugs = select_spotlight_audit_slugs(studies, limit=6)
    spotlight_replication_slugs = select_spotlight_replication_slugs(
        replications, studies_by_slug, limit=6
    )

    data_freshness = compute_data_freshness(
        corpus_manifest=corpus_manifest,
        audit_manifest=audit_manifest,
        replications_manifest=replications_manifest,
        replication_details=replication_details,
    )

    return SummaryData(
        generated_at=generated_at,
        corpus_count=len(studies),
        flagged_changes_needed_count=flagged_changes_needed_count,
        critical_count=critical_count,
        replications_count=len(replications),
        verdict_counts=verdict_counts,
        audit_status_counts=audit_status_counts,
        decade_counts=decade_counts,
        field_counts=field_counts,
        provider_counts=provider_counts,
        spotlight_audit_slugs=spotlight_audit_slugs,
        spotlight_replication_slugs=spotlight_replication_slugs,
        data_freshness=data_freshness,
    )


def build_blast_radius_flows(
    dossiers: Sequence[StudyDossier],
    max_flows: int = 32,
) -> list[BlastRadiusFlow]:
    """Build curated 3-column non-INFO BlastRadiusFlow edges for <DcoAlluvialFlow>."""
    groups: dict[
        tuple[str, AuditPillar, str],
        list[tuple[FlagSeverity, int, int, str]],
    ] = defaultdict(list)

    for dossier in dossiers:
        for flag in dossier.flags:
            if flag.severity == "INFO":
                continue
            groups[(flag.code, flag.pillar, dossier.field)].append(
                (flag.severity, dossier.citations_openalex, dossier.rank, dossier.slug)
            )

    candidates: list[tuple[str, AuditPillar, str, FlagSeverity, int, list[str]]] = []
    for (code, pillar, field), items in groups.items():
        max_sev = max((item[0] for item in items), key=lambda s: SEVERITY_ORDER[s])
        items_sorted = sorted(
            items,
            key=lambda x: (-SEVERITY_ORDER[x[0]], -x[1], x[2], x[3]),
        )
        sample_slugs: list[str] = []
        seen: set[str] = set()
        for _, _, _, slug in items_sorted:
            if slug not in seen:
                seen.add(slug)
                sample_slugs.append(slug)
            if len(sample_slugs) >= 5:
                break
        candidates.append((code, pillar, field, max_sev, len(items), sample_slugs))

    selected: list[tuple[str, AuditPillar, str, FlagSeverity, int, list[str]]] = []
    selected_keys: set[tuple[str, AuditPillar, str]] = set()
    covered_pillars: set[AuditPillar] = set()

    # 1. Preserve ALL CRITICAL and HIGH edges unconditionally
    high_priority = sorted(
        (c for c in candidates if c[3] in {"CRITICAL", "HIGH"}),
        key=lambda c: (-SEVERITY_ORDER[c[3]], -c[4], c[0], c[2]),
    )
    for cand in high_priority:
        key = (cand[0], cand[1], cand[2])
        selected.append(cand)
        selected_keys.add(key)
        covered_pillars.add(cand[1])

    # 2. Ensure every active non-INFO pillar has at least its highest-weight edge represented
    remaining = sorted(
        (c for c in candidates if (c[0], c[1], c[2]) not in selected_keys),
        key=lambda c: (-c[4], -SEVERITY_ORDER[c[3]], c[0], c[2]),
    )
    for cand in remaining:
        if cand[1] not in covered_pillars:
            key = (cand[0], cand[1], cand[2])
            selected.append(cand)
            selected_keys.add(key)
            covered_pillars.add(cand[1])

    # 3. Fill remaining capacity up to max_flows by highest flag count then severity
    for cand in remaining:
        if len(selected) >= max_flows:
            break
        key = (cand[0], cand[1], cand[2])
        if key in selected_keys:
            continue
        selected.append(cand)
        selected_keys.add(key)

    selected.sort(
        key=lambda c: (
            -SEVERITY_ORDER[c[3]],
            -c[4],
            _format_flag_source_label(c[0]),
            PILLAR_SHORT_LABELS[c[1]],
            c[2],
        )
    )

    return [
        BlastRadiusFlow(
            source=_format_flag_source_label(code),
            intermediary=PILLAR_SHORT_LABELS[pillar],
            target=field,
            value=value,
            severity=severity,
            sample_slugs=sample_slugs,
        )
        for code, pillar, field, severity, value, sample_slugs in selected
    ]


def build_audit_summary(
    dossiers: Sequence[StudyDossier],
    generated_at: str,
    top_flagged_limit: int = 25,
) -> AuditSummaryData:
    """Compile data/generated/audit-summary.json strictly matching AuditSummaryData."""
    code_counter: Counter[str] = Counter()
    pillar_counter: Counter[AuditPillar] = Counter()
    severity_counter: Counter[FlagSeverity] = Counter()

    by_field: dict[str, list[StudyDossier]] = defaultdict(list)
    by_decade: dict[str, list[StudyDossier]] = defaultdict(list)

    for dossier in dossiers:
        by_field[dossier.field].append(dossier)
        by_decade[dossier.decade].append(dossier)
        for flag in dossier.flags:
            code_counter[flag.code] += 1
            pillar_counter[flag.pillar] += 1
            severity_counter[flag.severity] += 1

    flag_code_counts: dict[str, int] = dict(
        sorted(code_counter.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    pillar_counts: dict[AuditPillar, int] = {
        pillar: pillar_counter.get(pillar, 0) for pillar in ALL_PILLARS
    }
    severity_counts: dict[FlagSeverity, int] = {
        severity: severity_counter.get(severity, 0) for severity in ALL_SEVERITIES
    }

    field_flag_rates: list[FieldFlagRate] = []
    for field_name, items in by_field.items():
        total = len(items)
        flagged = sum(1 for d in items if d.flag_count > 0)
        critical = sum(1 for d in items if d.audit_status == "Retracted / Major Data Error")
        changes_needed = sum(1 for d in items if d.audit_status == "Changes Needed / Contested")
        regime_shifted = sum(1 for d in items if d.audit_status == "Regime Shifted / Method Flags")
        verified = sum(1 for d in items if d.audit_status == "Verified / Low Risk")
        field_flag_rates.append(
            FieldFlagRate(
                field=field_name,
                total=total,
                flagged=flagged,
                critical=critical,
                changes_needed=changes_needed,
                regime_shifted=regime_shifted,
                verified=verified,
                flag_rate=round(flagged / total, 4),
            )
        )
    field_flag_rates.sort(key=lambda r: (-r.flag_rate, -r.total, r.field))

    decade_flag_rates: list[DecadeFlagRate] = []
    for decade_name, items in sorted(by_decade.items(), key=lambda kv: int(kv[0][:4])):
        total = len(items)
        flagged = sum(1 for d in items if d.flag_count > 0)
        critical = sum(1 for d in items if d.audit_status == "Retracted / Major Data Error")
        changes_needed = sum(1 for d in items if d.audit_status == "Changes Needed / Contested")
        regime_shifted = sum(1 for d in items if d.audit_status == "Regime Shifted / Method Flags")
        verified = sum(1 for d in items if d.audit_status == "Verified / Low Risk")
        decade_flag_rates.append(
            DecadeFlagRate(
                decade=decade_name,
                total=total,
                flagged=flagged,
                critical=critical,
                changes_needed=changes_needed,
                regime_shifted=regime_shifted,
                verified=verified,
                flag_rate=round(flagged / total, 4),
            )
        )

    flagged_dossiers = [d for d in dossiers if d.flag_count > 0]
    flagged_dossiers.sort(
        key=lambda d: (
            -STATUS_ORDER[d.audit_status],
            -SEVERITY_ORDER[d.highest_severity] if d.highest_severity else 0,
            -sum(1 for f in d.flags if f.severity != "INFO"),
            -d.citations_openalex,
            d.rank,
            d.slug,
        )
    )
    top_flagged_slugs = [d.slug for d in flagged_dossiers[:top_flagged_limit]]

    blast_radius_flows = build_blast_radius_flows(dossiers)

    return AuditSummaryData(
        generated_at=generated_at,
        total_audited=len(dossiers),
        total_flagged=len(flagged_dossiers),
        total_flags_emitted=sum(d.flag_count for d in dossiers),
        flag_code_counts=flag_code_counts,
        pillar_counts=pillar_counts,
        severity_counts=severity_counts,
        field_flag_rates=field_flag_rates,
        decade_flag_rates=decade_flag_rates,
        blast_radius_flows=blast_radius_flows,
        top_flagged_slugs=top_flagged_slugs,
    )
