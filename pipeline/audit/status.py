"""Deterministic Pillar 1-5 audit status, highest severity, and canonical flag sorting."""

from __future__ import annotations

from collections.abc import Sequence

from models import PILLAR_ORDER, SEVERITY_ORDER, AuditFlag, AuditStatus, FlagSeverity

RETRACTED_OR_ERROR_CODES: frozenset[str] = frozenset(
    {
        "DIRECT_RETRACTION",
        "DOCUMENTED_DATA_CODING_ERROR",
    }
)

CHANGES_NEEDED_CODES: frozenset[str] = frozenset(
    {
        "EXPRESSION_OF_CONCERN",
        "FORMAL_CORRIGENDUM_ERRATUM",
        "CITES_RETRACTED_WORK",
        "CONTESTED_REPLICATION_RECORD",
    }
)

# Strictly excludes INFO-severity flags (PRE_MANDATORY_DATA_POLICY_ERA,
# CITATION_METADATA_DISCREPANCY) so pre-2005 classics with metadata deltas are
# never misclassified into "Regime Shifted / Method Flags".
METHOD_AND_COMMENT_CODES: frozenset[str] = frozenset(
    {
        "PUBLISHED_COMMENT_REPLY_DEBATE",
        "TWFE_HETEROGENEOUS_TREATMENT_RISK",
        "MULTIPLE_TESTING_DECAY_RISK",
        "SMALL_N_OR_SINGLE_REGIME_POWER",
        "CORRELATION_CAUSATION_GAP",
        "REVERSE_CAUSALITY_ENDOGENEITY",
        "SURVIVORSHIP_OR_SAMPLE_SELECTION_BIAS",
        "REGIME_EXTRAPOLATION_FALLACY",
        "LOW_REFERENCE_RESOLUTION",
    }
)


def sort_flags(flags: Sequence[AuditFlag]) -> list[AuditFlag]:
    """Deterministically sort flags by descending severity, pillar order, and flag code."""
    return sorted(
        flags,
        key=lambda f: (-SEVERITY_ORDER[f.severity], PILLAR_ORDER[f.pillar], f.code),
    )


def compute_highest_severity(flags: Sequence[AuditFlag]) -> FlagSeverity | None:
    """Return the highest severity among emitted flags, or None if no flags exist."""
    if not flags:
        return None
    return max((f.severity for f in flags), key=lambda s: SEVERITY_ORDER[s])


def compute_audit_status(flags: Sequence[AuditFlag]) -> AuditStatus:
    """Assign deterministic Pillar 1-5 composite audit_status in strict precedence order."""
    codes = {f.code for f in flags}
    if codes & RETRACTED_OR_ERROR_CODES:
        return "Retracted / Major Data Error"
    if codes & CHANGES_NEEDED_CODES:
        return "Changes Needed / Contested"
    non_info_method_count = sum(
        1 for f in flags if f.severity != "INFO" and f.code in METHOD_AND_COMMENT_CODES
    )
    if non_info_method_count >= 2:
        return "Regime Shifted / Method Flags"
    return "Verified / Low Risk"
