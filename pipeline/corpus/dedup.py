"""Pure deterministic 3-pass deduplication, exclusion filtering, and Top-1,000 ranking."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from anchor_papers import match_flagship_anchors
from config import (
    CORE_43_ISSNS,
    DEFAULT_REFERENCE_YEAR,
    OPENALEX_ECON_FIELD_ID,
    PREDECESSOR_ISSN_TO_IF_ISSN,
    SOFTWARE_JOURNAL_ISSNS,
    SOFTWARE_REPEC_SERIES,
    TOP_44_ISSNS,
)
from models import (
    AuthorInfo,
    CandidatePaper,
    CitationMetrics,
    OpenAccessInfo,
    RawCorpusPaper,
)
from normalize import (
    SLUG_STOPWORDS,
    canonicalize_issn,
    canonicalize_journal_and_issn,
    classify_field,
    clean_title,
    compute_citation_velocity,
    compute_decade,
    extract_ascii_surname,
    extract_nber_wp_id,
    extract_repec_handle,
    fallback_crossref_paper_id,
    fold_ascii,
    format_authors_short,
    generate_slug,
    is_working_paper_doi,
    normalize_author_name,
    normalize_doi,
    resolve_canonical_year,
    select_best_abstract,
)

# ---------------------------------------------------------------------------
# Fuzzy Deduplication Guardrail Regexes
# ---------------------------------------------------------------------------
WP_PARENTHETICAL_RE = re.compile(
    r"\s*\([^)]*(?:updated|revised|version|draft|working paper|formerly|preliminary)[^)]*\)\s*$",
    re.IGNORECASE,
)
COMMENT_MARKER_RE = re.compile(
    r"\b(?:comments?|reply|replies|rejoinder|erratum|errata|corrigendum|addendum|"
    r"retraction|discussion|revisited|reassessment|critique|reprint)\b",
    re.IGNORECASE,
)
REPRINT_TITLE_RE = re.compile(r"^\s*reprint\s+of\s*:|\breprint\b", re.IGNORECASE)
_MARKER_CANONICAL_MAP: dict[str, str] = {
    "comment": "comment",
    "comments": "comment",
    "reply": "reply",
    "replies": "reply",
    "rejoinder": "rejoinder",
    "erratum": "erratum",
    "errata": "erratum",
    "corrigendum": "corrigendum",
    "addendum": "addendum",
    "retraction": "retraction",
    "discussion": "discussion",
    "revisited": "revisited",
    "reassessment": "reassessment",
    "critique": "critique",
    "reprint": "reprint",
}
_PUBLISHED_NON_MERGE_MARKERS: frozenset[str] = frozenset(
    {
        "comment",
        "reply",
        "rejoinder",
        "erratum",
        "corrigendum",
        "addendum",
        "retraction",
        "reprint",
    }
)
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
PART_NUMBER_RE = re.compile(
    r"\bpart\s+([ivx]+|\d+)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Exclusion Regexes & Type Sets
# ---------------------------------------------------------------------------
NOISE_TITLE_RE = re.compile(
    r"^(?:"
    r"erratum|corrigendum|retraction\s+notice|retraction\b|reprint\s+of:|"
    r"editorial(?:\s+note)?\b|editor'?s\s+note\b|foreword\b|preface\b|"
    r"front\s+matter\b|back\s+matter\b|table\s+of\s+contents\b|"
    r"volume\s+information\b|issue\s+information\b|volume\s+\d+\s+index\b|"
    r"index\s+to\s+volume\b|list\s+of\s+referees\b|minutes\s+of\s+the\b|"
    r"report\s+of\s+the\s+(?:secretary|treasurer|editor|director)\b|"
    r"book\s+reviews?\b|books\s+received\b|obituary\b|in\s+memoriam\b|"
    r"announcements?\b|correspondence\b|acknowledg(?:e)?ments?\b|"
    r"comments\s+and\s+discussion\b"
    r")",
    re.IGNORECASE,
)

ROMAN_PAGINATION_RE = re.compile(r"^[ivxlcdm]+(?:-[ivxlcdm]+)?$", re.IGNORECASE)

DISALLOWED_OA_TYPES: frozenset[str] = frozenset(
    {
        "book",
        "book-chapter",
        "dataset",
        "erratum",
        "editorial",
        "paratext",
        "reference-entry",
        "letter",
        "component",
        "retraction",
        "book-review",
        "peer-review",
        "supplementary-materials",
        "grant",
        "standard",
    }
)

DISALLOWED_CROSSREF_TYPES: frozenset[str] = frozenset(
    {
        "book",
        "book-chapter",
        "monograph",
        "edited-book",
        "reference-book",
        "dataset",
        "component",
        "peer-review",
        "journal-issue",
        "journal-volume",
        "erratum",
        "editorial",
        "paratext",
    }
)


class _DisjointSet:
    """Deterministic path-compressed union-find."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


@dataclass
class DedupStats:
    pre_dedup_candidates: int = 0
    pass1_doi_merges: int = 0
    pass2_openalex_wid_merges: int = 0
    pass3_fuzzy_merges: int = 0
    post_dedup_unique: int = 0


@dataclass
class FilterStats:
    excluded_total: int = 0
    excluded_by_reason: dict[str, int] = field(default_factory=dict)
    eligible_pool: int = 0


def _candidate_title(c: CandidatePaper) -> str:
    for raw in (c.crossref_title, c.title, c.openalex_title, c.repec_title):
        if raw:
            cleaned = clean_title(raw)
            if cleaned:
                return cleaned
    return ""


def _has_latin_letter(text: str) -> bool:
    return bool(_LATIN_LETTER_RE.search(text))


def _has_non_latin_letter(text: str) -> bool:
    return any(
        ord(ch) > 127
        and unicodedata.category(ch).startswith("L")
        and "LATIN" not in unicodedata.name(ch, "")
        for ch in text
    )


def _is_prepended_discussant(
    longer: list[AuthorInfo],
    shorter: list[AuthorInfo],
) -> bool:
    """Return True if longer == [discussant, *shorter] matched by ASCII surname in exact order."""
    if not shorter or len(longer) != len(shorter) + 1:
        return False
    for a_long, a_short in zip(longer[1:], shorter, strict=True):
        s_long = extract_ascii_surname(a_long.name)
        s_short = extract_ascii_surname(a_short.name)
        if not s_long or not s_short or s_long == "unknown" or s_short == "unknown":
            return False
        if s_long != s_short:
            return False
    return True


def _resolve_primary_authors(
    *,
    doi: str,
    openalex_authors: list[AuthorInfo],
    crossref_authors: list[AuthorInfo],
    fallback_authors: list[AuthorInfo],
    repec_authors_raw: str | None = None,
) -> list[AuthorInfo]:
    if openalex_authors:
        # Defense-in-depth #2: JSTOR/AFA prepended discussant fix (e.g. Fama 1970, Leland & Pyle 1977)
        if doi.lower().startswith("10.2307/") and _is_prepended_discussant(
            openalex_authors, crossref_authors
        ):
            return [
                AuthorInfo(
                    name=cr_a.name,
                    orcid=oa_a.orcid or cr_a.orcid,
                    institution=oa_a.institution or cr_a.institution,
                )
                for cr_a, oa_a in zip(crossref_authors, openalex_authors[1:], strict=True)
            ]

        # Defense-in-depth #1: Non-Latin OA display name fallback to Latin Crossref author at same index
        if crossref_authors and len(crossref_authors) == len(openalex_authors):
            repaired: list[AuthorInfo] = []
            changed = False
            for oa_a, cr_a in zip(openalex_authors, crossref_authors, strict=True):
                if (
                    (not _has_latin_letter(oa_a.name) or _has_non_latin_letter(oa_a.name))
                    and _has_latin_letter(cr_a.name)
                    and not _has_non_latin_letter(cr_a.name)
                ):
                    repaired.append(
                        AuthorInfo(
                            name=cr_a.name,
                            orcid=oa_a.orcid or cr_a.orcid,
                            institution=oa_a.institution or cr_a.institution,
                        )
                    )
                    changed = True
                else:
                    repaired.append(oa_a)
            if changed:
                return repaired
        return openalex_authors
    if crossref_authors:
        return crossref_authors
    if fallback_authors:
        return fallback_authors
    if repec_authors_raw:
        # Parse simple RePEc author string fallback
        parts = re.split(r"\s*&\s*|\s+and\s+|;\s*", repec_authors_raw)
        out = [AuthorInfo(name=normalize_author_name(p)) for p in parts if p.strip()]
        return [a for a in out if a.name]
    return []


def _candidate_primary_authors(c: CandidatePaper) -> list[AuthorInfo]:
    return _resolve_primary_authors(
        doi=c.doi,
        openalex_authors=c.openalex_authors,
        crossref_authors=c.crossref_authors,
        fallback_authors=c.authors,
        repec_authors_raw=c.repec_authors_raw,
    )


def _candidate_first_surname_ascii(c: CandidatePaper) -> str:
    authors = _candidate_primary_authors(c)
    if not authors:
        return ""
    return extract_ascii_surname(authors[0].name)


def _normalize_fuzzy_title_tokens(title: str) -> set[str]:
    cleaned = clean_title(title)
    cleaned = WP_PARENTHETICAL_RE.sub("", cleaned).strip()
    folded = fold_ascii(cleaned).lower().replace("'", "")
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    return {tok for tok in raw_tokens if tok not in SLUG_STOPWORDS}


def comment_marker_kinds(title: str) -> frozenset[str]:
    """Return canonical set of comment/reply/rejoinder/erratum/reprint marker kinds in title."""
    cleaned = clean_title(title)
    if not cleaned:
        return frozenset()
    return frozenset(
        _MARKER_CANONICAL_MAP.get(m.lower(), m.lower())
        for m in COMMENT_MARKER_RE.findall(cleaned)
    )


def _has_comment_marker(title: str) -> bool:
    return bool(comment_marker_kinds(title))


def _is_reprint_candidate(c: CandidatePaper, title: str) -> bool:
    for raw in (title, c.raw_title, c.crossref_title, c.openalex_title, c.repec_title):
        if raw and REPRINT_TITLE_RE.search(clean_title(raw)):
            return True
    return False


def _extract_part_number(title: str) -> str | None:
    m = PART_NUMBER_RE.search(clean_title(title))
    if not m:
        return None
    val = m.group(1).lower()
    roman_map = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6"}
    return roman_map.get(val, val)


def _candidate_is_wp(c: CandidatePaper) -> bool:
    if is_working_paper_doi(c.doi):
        return True
    if c.crossref_type == "report" and not c.issns_crossref:
        return True
    if c.oa_type == "report" and not c.issns_crossref and not c.issns_openalex:
        return True
    if c.repec_prefix == "p" and not c.issns_crossref:
        return True
    return False


def _candidate_approx_year(c: CandidatePaper) -> int | None:
    for y in (
        c.year_published_print,
        c.year_issued,
        c.year_openalex,
        c.year_published_online,
        c.year_anchor_expected,
        c.year_repec,
    ):
        if y is not None and 1850 <= y <= 2027:
            return y
    return None


def _doi_prefix(doi: str) -> str:
    return doi.split("/", 1)[0].lower() if "/" in doi else doi.lower()


def _attach_anchor_metadata(c: CandidatePaper) -> CandidatePaper:
    """Ensure every candidate matching a flagship anchor DOI/alias/OA-ID carries its REP IDs."""
    matches = match_flagship_anchors(
        doi=c.doi,
        alt_dois=[*(c.alt_dois or ()), *([c.oa_primary_doi] if c.oa_primary_doi else [])],
        openalex_id=c.openalex_id,
    )
    if not matches:
        return c
    rep_ids = sorted({*c.flagship_replication_ids, *(a.rep_id for a in matches)})
    anchor_doi = c.anchor_canonical_doi or matches[0].doi
    expected_year = c.year_anchor_expected or matches[0].expected_year
    nber_wp = c.nber_wp_id or next((a.nber_wp_id for a in matches if a.nber_wp_id), None)
    alt_dois = list(dict.fromkeys([*c.alt_dois, *(a.oa_doi_alias for a in matches if a.oa_doi_alias)]))
    return c.model_copy(
        update={
            "flagship_replication_ids": rep_ids,
            "anchor_canonical_doi": anchor_doi,
            "year_anchor_expected": expected_year,
            "nber_wp_id": nber_wp,
            "alt_dois": alt_dois,
        }
    )


def _canonical_priority_key(c: CandidatePaper) -> tuple[object, ...]:
    """Higher tuple wins canonical representative status inside a merge cluster."""
    canon_issns = [canonicalize_issn(i) for i in (*c.issns_crossref, *c.issns_openalex, c.issn_l_openalex)]
    in_top44 = any(ci in TOP_44_ISSNS for ci in canon_issns if ci)
    is_wp = _candidate_is_wp(c)
    is_journal = (not is_wp) and bool(canon_issns or c.journal_crossref or c.crossref_type == "journal-article")
    is_anchor_canon_doi = bool(c.anchor_canonical_doi and c.doi.lower() == c.anchor_canonical_doi.lower())
    return (
        1 if is_anchor_canon_doi else 0,
        1 if (in_top44 and not is_wp) else 0,
        1 if is_journal else 0,
        1 if not is_wp else 0,
        c.citations_openalex if c.citations_openalex is not None else -1,
        c.citations_crossref if c.citations_crossref is not None else -1,
        c.citations_repec if c.citations_repec is not None else -1,
        -len(c.doi),
        c.doi.lower(),
        c.openalex_id or "",
        c.repec_handle or "",
        c.nber_wp_id or "",
        c.title,
        len(c.abstract_oa or ""),
        c.abstract_oa or "",
        len(c.abstract_cr or ""),
        c.abstract_cr or "",
    )


def _candidate_deterministic_key(c: CandidatePaper) -> tuple[object, ...]:
    """Total deterministic sort key guaranteeing order-independence even on duplicate DOIs."""
    return (
        c.doi.lower(),
        c.openalex_id or "",
        c.citations_openalex if c.citations_openalex is not None else -1,
        c.citations_crossref if c.citations_crossref is not None else -1,
        c.citations_repec if c.citations_repec is not None else -1,
        c.repec_handle or "",
        c.nber_wp_id or "",
        c.title,
        len(c.abstract_oa or ""),
        c.abstract_oa or "",
        len(c.abstract_cr or ""),
        c.abstract_cr or "",
        tuple(sorted(c.pull_notice_works_oa)),
        tuple(sorted(c.oa_all_topics)),
        tuple(sorted(c.sources_matched)),
    )


def _merge_cluster(members: list[CandidatePaper]) -> CandidatePaper:
    """Merge a deduplication cluster into a single canonical CandidatePaper."""
    ordered = sorted(members, key=_canonical_priority_key, reverse=True)
    primary = ordered[0]

    # Collect all flagship anchors across cluster
    rep_ids = sorted({rid for m in ordered for rid in m.flagship_replication_ids})
    anchor_canon_doi = next((m.anchor_canonical_doi for m in ordered if m.anchor_canonical_doi), None)
    canonical_doi = anchor_canon_doi.lower() if anchor_canon_doi else primary.doi.lower()

    # Collect all alternate DOIs deterministically
    all_dois_set: set[str] = set()
    for m in ordered:
        for d in (m.doi, m.oa_primary_doi, *m.alt_dois):
            nd = normalize_doi(d)
            if nd:
                all_dois_set.add(nd)
    all_dois = sorted(all_dois_set)
    alt_dois = [d for d in all_dois if d != canonical_doi]

    # Pick authoritative journal member (preferring the member with canonical_doi)
    journal_members = [m for m in ordered if not _candidate_is_wp(m)]
    canon_member = next((m for m in ordered if m.doi.lower() == canonical_doi), primary)
    bib_src = canon_member if not _candidate_is_wp(canon_member) else (journal_members[0] if journal_members else primary)

    # Pick richest OpenAlex member (prefer matching canonical_doi or highest OA citations)
    oa_members = [m for m in ordered if m.openalex_id is not None]
    oa_members.sort(
        key=lambda m: (
            1 if m.doi.lower() == canonical_doi else 0,
            m.citations_openalex if m.citations_openalex is not None else -1,
            len(m.referenced_works_oa),
            m.openalex_id or "",
            m.doi.lower(),
            len(m.abstract_oa or ""),
            m.abstract_oa or "",
        ),
        reverse=True,
    )
    oa_src = oa_members[0] if oa_members else primary

    # Merge citation counts via max across cluster
    oa_cites_vals = [m.citations_openalex for m in ordered if m.citations_openalex is not None]
    cr_cites_vals = [m.citations_crossref for m in ordered if m.citations_crossref is not None]
    rp_cites_vals = [m.citations_repec for m in ordered if m.citations_repec is not None]

    # Merge abstracts: longest clean OA and CR abstracts with deterministic tie-breaker
    oa_abstracts = [m.abstract_oa for m in ordered if m.abstract_oa]
    cr_abstracts = [m.abstract_cr for m in ordered if m.abstract_cr]
    best_oa_abs = max(oa_abstracts, key=lambda s: (len(s), s)) if oa_abstracts else None
    best_cr_abs = max(cr_abstracts, key=lambda s: (len(s), s)) if cr_abstracts else None

    # Merge NBER WP ID from any member DOI/alt_dois/existing
    nber_wp_id = extract_nber_wp_id(
        dois=all_dois,
        existing=next((m.nber_wp_id for m in ordered if m.nber_wp_id), None),
    )

    # Merge RePEc handle: prefer journal handle over NBER WP handle
    repec_handles = sorted({m.repec_handle for m in ordered if m.repec_handle})
    best_repec_handle = extract_repec_handle(
        existing_handle=next(
            (h for h in repec_handles if not h.lower().startswith("repec:nbr:nberwo:")),
            repec_handles[0] if repec_handles else None,
        )
    )
    best_repec_series = next(
        (m.repec_series for m in ordered if m.repec_series and not m.repec_series.startswith("repec:nbr:")),
        next((m.repec_series for m in ordered if m.repec_series), None),
    )
    best_repec_prefix = next(
        (m.repec_prefix for m in ordered if m.repec_prefix == "a"),
        next((m.repec_prefix for m in ordered if m.repec_prefix), None),
    )

    # Merge authors: richest OA authors first, then CR authors (preserving JSTOR non-discussant CR list)
    oa_auth_lists = [m.openalex_authors for m in ordered if m.openalex_authors]
    cr_auth_lists = [m.crossref_authors for m in ordered if m.crossref_authors]
    best_oa_authors = (
        max(
            oa_auth_lists,
            key=lambda lst: (
                len(lst),
                sum(1 for a in lst if a.orcid),
                sum(1 for a in lst if a.institution),
                tuple((a.name, a.orcid or "", a.institution or "") for a in lst),
            ),
        )
        if oa_auth_lists
        else []
    )
    best_cr_authors = (
        max(
            cr_auth_lists,
            key=lambda lst: (
                len(lst),
                tuple((a.name, a.orcid or "", a.institution or "") for a in lst),
            ),
        )
        if cr_auth_lists
        else []
    )
    # Preserve canonical JSTOR Crossref author list when a merged sibling (e.g. Wiley) prepended a discussant
    if (
        canonical_doi.startswith("10.2307/")
        and bib_src.doi.lower() == canonical_doi
        and bib_src.crossref_authors
        and _is_prepended_discussant(best_cr_authors, bib_src.crossref_authors)
    ):
        best_cr_authors = bib_src.crossref_authors

    # Merge ISSNs: canonical bibliographic source first
    issns_cr: list[str] = []
    issns_oa: list[str] = []
    for m in [bib_src, *ordered]:
        for issn in m.issns_crossref:
            if issn not in issns_cr:
                issns_cr.append(issn)
        for issn in m.issns_openalex:
            if issn not in issns_oa:
                issns_oa.append(issn)

    # Merge OpenAlex referenced works & pull notices deterministically
    best_ref_member = max(
        ordered,
        key=lambda m: (
            len(m.referenced_works_oa),
            m.referenced_works_count_oa,
            tuple(m.referenced_works_oa),
        ),
    )
    pull_notices = sorted({w for m in ordered for w in m.pull_notice_works_oa})

    # Merge open_access: prefer OA with url / is_oa=True with deterministic tie-breaker
    best_oa_info = max(
        (m.open_access for m in ordered),
        key=lambda oa: (
            1 if oa.is_oa else 0,
            1 if oa.url else 0,
            0 if oa.status == "closed" else 1,
            oa.url or "",
            oa.status,
        ),
    )

    # Merge sources_matched
    sources_matched = sorted({s for m in ordered for s in m.sources_matched})
    if nber_wp_id and any(d.startswith("10.3386/") for d in all_dois):
        sources_matched = sorted({*sources_matched, "nber"})
    if rep_ids:
        sources_matched = sorted({*sources_matched, "anchor"})

    # Merge counts_by_year from OA source with most entries
    best_cby = max(
        (m.counts_by_year for m in ordered),
        key=lambda cby: (len(cby), tuple((x.year, x.count) for x in cby)),
        default=[],
    )

    # Merge year fields from bibliographic source first (avoid WP overwriting journal print year!)
    y_print = bib_src.year_published_print or next((m.year_published_print for m in journal_members if m.year_published_print), None)
    y_issued = bib_src.year_issued or next((m.year_issued for m in journal_members if m.year_issued), None) or next((m.year_issued for m in ordered if m.year_issued), None)
    y_online = bib_src.year_published_online or next((m.year_published_online for m in journal_members if m.year_published_online), None) or next((m.year_published_online for m in ordered if m.year_published_online), None)
    y_oa = oa_src.year_openalex or next((m.year_openalex for m in ordered if m.year_openalex), None)
    y_repec = next((m.year_repec for m in journal_members if m.year_repec), None) or next((m.year_repec for m in ordered if m.year_repec), None)
    y_anchor = next((m.year_anchor_expected for m in ordered if m.year_anchor_expected), None)

    cr_title = bib_src.crossref_title or next((m.crossref_title for m in ordered if m.crossref_title), None)
    oa_title = oa_src.openalex_title or next((m.openalex_title for m in ordered if m.openalex_title), None)
    rp_title = next((m.repec_title for m in ordered if m.repec_title), None)
    merged_title = clean_title(cr_title or oa_title or rp_title or primary.title)
    merged_raw_title = bib_src.raw_title or primary.raw_title or merged_title
    repec_authors_raw = next((m.repec_authors_raw for m in ordered if m.repec_authors_raw), None)
    resolved_authors = _resolve_primary_authors(
        doi=canonical_doi,
        openalex_authors=best_oa_authors,
        crossref_authors=best_cr_authors,
        fallback_authors=primary.authors,
        repec_authors_raw=repec_authors_raw,
    )

    return CandidatePaper(
        doi=canonical_doi,
        alt_dois=alt_dois,
        openalex_id=oa_src.openalex_id,
        oa_primary_doi=oa_src.oa_primary_doi,
        title=merged_title,
        raw_title=merged_raw_title,
        crossref_title=cr_title,
        openalex_title=oa_title,
        repec_title=rp_title,
        authors=resolved_authors,
        crossref_authors=best_cr_authors,
        openalex_authors=best_oa_authors,
        repec_authors_raw=repec_authors_raw,
        year_published_print=y_print,
        year_issued=y_issued,
        year_published_online=y_online,
        year_openalex=y_oa,
        year_repec=y_repec,
        year_anchor_expected=y_anchor,
        journal_crossref=bib_src.journal_crossref or next((m.journal_crossref for m in journal_members if m.journal_crossref), None),
        journal_openalex=oa_src.journal_openalex,
        journal_openalex_type=oa_src.journal_openalex_type,
        journal_repec=next((m.journal_repec for m in journal_members if m.journal_repec), None) or next((m.journal_repec for m in ordered if m.journal_repec), None),
        issns_crossref=issns_cr,
        issns_openalex=issns_oa,
        issn_l_openalex=oa_src.issn_l_openalex or next((m.issn_l_openalex for m in ordered if m.issn_l_openalex), None),
        page_crossref=bib_src.page_crossref or next((m.page_crossref for m in journal_members if m.page_crossref), None),
        crossref_type=bib_src.crossref_type or next((m.crossref_type for m in journal_members if m.crossref_type), None) or primary.crossref_type,
        oa_type=oa_src.oa_type,
        is_paratext_oa=oa_src.is_paratext_oa if oa_src.openalex_id else primary.is_paratext_oa,
        nber_wp_id=nber_wp_id,
        repec_handle=best_repec_handle,
        repec_series=best_repec_series,
        repec_prefix=best_repec_prefix,
        citations_openalex=max(oa_cites_vals) if oa_cites_vals else None,
        citations_crossref=max(cr_cites_vals) if cr_cites_vals else None,
        citations_repec=max(rp_cites_vals) if rp_cites_vals else None,
        fwci=oa_src.fwci,
        percentile=oa_src.percentile,
        counts_by_year=best_cby,
        abstract_oa=best_oa_abs,
        abstract_cr=best_cr_abs,
        open_access=best_oa_info,
        referenced_works_count_oa=max(best_ref_member.referenced_works_count_oa, len(best_ref_member.referenced_works_oa)),
        referenced_works_oa=best_ref_member.referenced_works_oa,
        is_retracted_oa=any(m.is_retracted_oa for m in ordered),
        is_pulled_oa=any(m.is_pulled_oa for m in ordered),
        pull_notice_works_oa=pull_notices,
        oa_primary_field_id=oa_src.oa_primary_field_id or next((m.oa_primary_field_id for m in ordered if m.oa_primary_field_id), None),
        oa_primary_subfield=oa_src.oa_primary_subfield or next((m.oa_primary_subfield for m in ordered if m.oa_primary_subfield), None),
        oa_primary_topic=oa_src.oa_primary_topic or next((m.oa_primary_topic for m in ordered if m.oa_primary_topic), None),
        oa_all_topics=sorted({t for m in ordered for t in m.oa_all_topics}),
        flagship_replication_ids=rep_ids,
        anchor_canonical_doi=anchor_canon_doi,
        sources_matched=sources_matched,
    )


def deduplicate_candidates(
    candidates: list[CandidatePaper],
) -> tuple[list[CandidatePaper], DedupStats]:
    """Run order-independent deterministic 3-pass deduplication."""
    stats = DedupStats(pre_dedup_candidates=len(candidates))
    if not candidates:
        return [], stats

    # Normalize & attach flagship anchor metadata first, sorted deterministically
    items = [_attach_anchor_metadata(c) for c in candidates]
    items.sort(key=_candidate_deterministic_key)

    n = len(items)
    dsu = _DisjointSet(n)

    # ------------------------------------------------------------------
    # Pass 1: Exact & Alternate DOI Merge
    # ------------------------------------------------------------------
    doi_to_idx: dict[str, int] = {}
    for i, item in enumerate(items):
        keys: list[str] = []
        for raw in (item.doi, item.oa_primary_doi, item.anchor_canonical_doi, *item.alt_dois):
            nd = normalize_doi(raw)
            if nd and nd not in keys:
                keys.append(nd)
        for key in keys:
            if key in doi_to_idx:
                if dsu.union(doi_to_idx[key], i):
                    stats.pass1_doi_merges += 1
            else:
                doi_to_idx[key] = i

    # ------------------------------------------------------------------
    # Pass 2: OpenAlex W... ID Merge
    # ------------------------------------------------------------------
    wid_to_idx: dict[str, int] = {}
    for i, item in enumerate(items):
        if item.openalex_id:
            if item.openalex_id in wid_to_idx:
                if dsu.union(wid_to_idx[item.openalex_id], i):
                    stats.pass2_openalex_wid_merges += 1
            else:
                wid_to_idx[item.openalex_id] = i

    # Collapse after Passes 1 & 2 before Pass 3 fuzzy blocking
    clusters_12: dict[int, list[CandidatePaper]] = {}
    for i, item in enumerate(items):
        clusters_12.setdefault(dsu.find(i), []).append(item)
    merged_12 = [_merge_cluster(members) for _, members in sorted(clusters_12.items())]
    merged_12.sort(key=lambda c: (c.doi.lower(), c.openalex_id or ""))

    # ------------------------------------------------------------------
    # Pass 3: Fuzzy (first_author_surname_ascii, stripped_title_tokens)
    # ------------------------------------------------------------------
    m = len(merged_12)
    dsu3 = _DisjointSet(m)

    surnames = [_candidate_first_surname_ascii(c) for c in merged_12]
    titles = [_candidate_title(c) for c in merged_12]
    token_sets = [_normalize_fuzzy_title_tokens(t) for t in titles]
    marker_kinds = [comment_marker_kinds(t) for t in titles]
    reprint_flags = [
        _is_reprint_candidate(c, t) for c, t in zip(merged_12, titles, strict=True)
    ]
    part_nums = [_extract_part_number(t) for t in titles]
    wp_flags = [_candidate_is_wp(c) for c in merged_12]
    years = [_candidate_approx_year(c) for c in merged_12]

    blocks: dict[str, list[int]] = {}
    for idx, surname in enumerate(surnames):
        if surname and len(token_sets[idx]) >= 3:
            blocks.setdefault(surname, []).append(idx)

    for _surname, idxs in blocks.items():
        if len(idxs) < 2:
            continue
        for pos_a in range(len(idxs)):
            i = idxs[pos_a]
            toks_i = token_sets[i]
            for pos_b in range(pos_a + 1, len(idxs)):
                j = idxs[pos_b]
                if dsu3.find(i) == dsu3.find(j):
                    continue

                # Never merge two distinct flagship anchor papers
                reps_i = set(merged_12[i].flagship_replication_ids)
                reps_j = set(merged_12[j].flagship_replication_ids)
                if reps_i and reps_j and reps_i.isdisjoint(reps_j):
                    continue

                # Guardrail 0: Reprints NEVER fuzzy-merge in Pass 3 (dropped cleanly in filter stage)
                if reprint_flags[i] or reprint_flags[j]:
                    continue

                # Guardrail 1: Comment/Reply/Rejoinder/Erratum/Revisited marker-kind symmetry
                if marker_kinds[i] != marker_kinds[j]:
                    continue

                is_wp_i, is_wp_j = wp_flags[i], wp_flags[j]
                if (
                    (not is_wp_i)
                    and (not is_wp_j)
                    and ((marker_kinds[i] | marker_kinds[j]) & _PUBLISHED_NON_MERGE_MARKERS)
                ):
                    continue

                # Guardrail 2: Part I vs Part II mismatch
                if part_nums[i] != part_nums[j]:
                    continue

                # Guardrail 3: Two distinct published journal articles >2 yrs apart
                if (not is_wp_i) and (not is_wp_j):
                    pref_i = _doi_prefix(merged_12[i].doi)
                    pref_j = _doi_prefix(merged_12[j].doi)
                    if (
                        pref_i != pref_j
                        and pref_i != "10.2307"
                        and pref_j != "10.2307"
                        and years[i] is not None
                        and years[j] is not None
                        and abs(years[i] - years[j]) > 2
                    ):
                        continue
                    # Same journal & different years > 2 -> also distinct papers
                    if (
                        pref_i == pref_j
                        and years[i] is not None
                        and years[j] is not None
                        and abs(years[i] - years[j]) > 2
                    ):
                        continue

                # Guardrail 4: WP vs journal temporal sanity
                is_wp_vs_journal = is_wp_i != is_wp_j
                if is_wp_vs_journal and years[i] is not None and years[j] is not None:
                    y_wp = years[i] if is_wp_i else years[j]
                    y_jnl = years[j] if is_wp_i else years[i]
                    if y_wp > y_jnl + 1 or (y_jnl - y_wp) > 12:
                        continue

                toks_j = token_sets[j]
                inter = len(toks_i & toks_j)
                if inter == 0:
                    continue
                union = len(toks_i | toks_j)
                jacc = inter / union
                min_len = min(len(toks_i), len(toks_j))
                cont = inter / min_len

                matched = jacc >= 0.85 or (is_wp_vs_journal and cont >= 0.90 and min_len >= 4)
                if matched and dsu3.union(i, j):
                    stats.pass3_fuzzy_merges += 1

    clusters_3: dict[int, list[CandidatePaper]] = {}
    for idx, item in enumerate(merged_12):
        clusters_3.setdefault(dsu3.find(idx), []).append(item)

    final_merged = [_merge_cluster(members) for _, members in sorted(clusters_3.items())]
    final_merged.sort(key=lambda c: (c.doi.lower(), c.openalex_id or ""))
    stats.post_dedup_unique = len(final_merged)
    return final_merged, stats


# ---------------------------------------------------------------------------
# Inclusion & Exclusion Gate (With Unconditional 70-Anchor Hard Whitelist)
# ---------------------------------------------------------------------------
def _exclusion_reason(c: CandidatePaper) -> str | None:
    """Return exclusion reason string, or None if candidate passes."""
    # Unconditional 70-flagship-anchor hard whitelist
    if c.flagship_replication_ids:
        return None

    # 1. Paratext
    if c.is_paratext_oa:
        return "paratext"

    # Resolve canonical ISSN for journal-specific exemptions
    _, canon_issn = canonicalize_journal_and_issn(
        doi=c.doi,
        issns_crossref=c.issns_crossref,
        issns_openalex=c.issns_openalex,
        issn_l_openalex=c.issn_l_openalex,
        journal_crossref=c.journal_crossref,
        journal_openalex=c.journal_openalex,
        journal_openalex_type=c.journal_openalex_type,
        journal_repec=c.journal_repec,
    )
    in_core_43 = canon_issn in CORE_43_ISSNS

    # 2. Disallowed OpenAlex type (with verified landmark exemptions)
    oa_type = (c.oa_type or "").lower()
    if oa_type in DISALLOWED_OA_TYPES:
        # Coase 1960 JLE: OA tags as book-chapter while Crossref is journal-article in Core-43
        if oa_type == "book-chapter" and c.crossref_type == "journal-article" and in_core_43:
            pass
        else:
            return "disallowed_oa_type"
    elif oa_type == "conference-paper":
        # Allow CRCSPP conference-papers (Taylor 1993, Lucas 1976)
        if canon_issn != "0167-2231" and not (c.crossref_type == "journal-article" and in_core_43):
            return "disallowed_oa_type"
    elif oa_type == "report":
        # Allow NBER 10.3386 working papers and journal-articles tagged report in OA
        if not (c.doi.startswith("10.3386/") or c.crossref_type == "journal-article" or c.repec_prefix in {"a", "p"}):
            return "disallowed_oa_type"

    # 3. Disallowed Crossref type
    cr_type = (c.crossref_type or "").lower()
    if cr_type in DISALLOWED_CROSSREF_TYPES:
        return "disallowed_crossref_type"
    if cr_type == "report" and not c.doi.startswith("10.3386/"):
        if not in_core_43 and c.oa_primary_field_id != OPENALEX_ECON_FIELD_ID:
            return "disallowed_crossref_type"

    # 4. Software / book RePEc & software journal ISSN exclusions (check all ISSNs for defense in depth)
    if c.repec_series and c.repec_series.lower() in SOFTWARE_REPEC_SERIES:
        return "software_or_book_repec"
    all_candidate_issns = {
        norm
        for raw_issn in (*c.issns_crossref, *c.issns_openalex, c.issn_l_openalex, canon_issn)
        if (norm := canonicalize_issn(raw_issn)) is not None
    }
    if all_candidate_issns & SOFTWARE_JOURNAL_ISSNS:
        return "software_or_book_repec"
    if c.repec_prefix in {"c", "b"} and not in_core_43:
        return "software_or_book_repec"

    # 5. Noise title, Roman pagination & JSTOR book-review exclusion
    title = _candidate_title(c)
    if len(title) < 3 or NOISE_TITLE_RE.match(title):
        return "noise_title"

    if c.page_crossref and ROMAN_PAGINATION_RE.fullmatch(c.page_crossref.strip()):
        return "paratext"

    # JSTOR single-page book review (e.g. Economica 1957 "Models of Man.", page="382")
    raw_t = (c.raw_title or c.crossref_title or "").strip()
    if (
        c.doi.startswith("10.2307/")
        and raw_t.endswith(".")
        and c.page_crossref is not None
        and re.fullmatch(r"\d+", c.page_crossref.strip())
        and len(re.findall(r"[a-z0-9]+", title.lower())) <= 6
    ):
        return "noise_title"

    # 6. Must have at least 1 author after enrichment
    if not _candidate_primary_authors(c):
        return "missing_authors"

    # 7. Domain Inclusion Gate (strict Econ & Finance relevance)
    if in_core_43:
        return None
    if c.doi.startswith("10.3386/"):
        return None
    if c.oa_primary_field_id == OPENALEX_ECON_FIELD_ID:
        return None

    return "non_econ_domain"


def filter_eligible_candidates(
    candidates: list[CandidatePaper],
) -> tuple[list[CandidatePaper], FilterStats]:
    """Filter deduplicated candidates while unconditionally protecting all flagship anchors."""
    eligible: list[CandidatePaper] = []
    stats = FilterStats()

    for cand in candidates:
        reason = _exclusion_reason(cand)
        if reason is None:
            eligible.append(cand)
        else:
            stats.excluded_total += 1
            stats.excluded_by_reason[reason] = stats.excluded_by_reason.get(reason, 0) + 1

    stats.eligible_pool = len(eligible)
    return eligible, stats


# ---------------------------------------------------------------------------
# RePEc Journal Impact Factor Resolution & Exact-1,000 Corpus Projection
# ---------------------------------------------------------------------------
def _normalize_journal_key(name: str) -> str:
    s = fold_ascii(name).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"^the\s+", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _build_normalized_name_map(name_to_if: dict[str, float] | None) -> dict[str, float]:
    if not name_to_if:
        return {}
    out: dict[str, float] = dict(name_to_if)
    for raw_key, val in name_to_if.items():
        norm_key = _normalize_journal_key(raw_key)
        if norm_key and norm_key not in out:
            out[norm_key] = val
    return out


def resolve_repec_journal_if(
    *,
    canonical_issn: str | None,
    repec_series: str | None,
    journal_name: str,
    issn_to_if: dict[str, float] | None = None,
    series_to_if: dict[str, float] | None = None,
    name_to_if: dict[str, float] | None = None,
) -> float | None:
    """Resolve RePEc Simple Impact Factor via canonical ISSN, series handle, or normalized name."""
    issn_map = issn_to_if or {}
    series_map = series_to_if or {}
    name_map = name_to_if or {}

    if canonical_issn:
        if canonical_issn in issn_map:
            return round(issn_map[canonical_issn], 3)
        pred_target = PREDECESSOR_ISSN_TO_IF_ISSN.get(canonical_issn)
        if pred_target and pred_target in issn_map:
            return round(issn_map[pred_target], 3)
    if repec_series and repec_series.lower() in series_map:
        return round(series_map[repec_series.lower()], 3)
    norm_name = _normalize_journal_key(journal_name)
    if norm_name:
        if norm_name in name_map:
            return round(name_map[norm_name], 3)
        for raw_key, val in name_map.items():
            if _normalize_journal_key(raw_key) == norm_name:
                return round(val, 3)
    return None


def _effective_oa_citations(c: CandidatePaper) -> int:
    if c.citations_openalex is not None:
        return max(0, c.citations_openalex)
    if c.citations_crossref is not None:
        return max(0, c.citations_crossref)
    if c.citations_repec is not None:
        return max(0, c.citations_repec)
    return 0


def _resolve_candidate_year(c: CandidatePaper) -> int:
    return resolve_canonical_year(
        is_working_paper=_candidate_is_wp(c),
        year_published_print=c.year_published_print,
        year_issued=c.year_issued,
        year_published_online=c.year_published_online,
        year_openalex=c.year_openalex,
        year_anchor_expected=c.year_anchor_expected,
        year_repec=c.year_repec,
    )


def _unified_rank_sort_key(c: CandidatePaper) -> tuple[int, int, int, int, str]:
    return (
        -_effective_oa_citations(c),
        -(c.citations_crossref or 0),
        -(c.citations_repec or 0),
        _resolve_candidate_year(c),
        c.doi.lower(),
    )


def select_and_build_corpus(
    eligible: list[CandidatePaper],
    *,
    target_size: int = 1000,
    reference_year: int = DEFAULT_REFERENCE_YEAR,
    issn_to_if: dict[str, float] | None = None,
    series_to_if: dict[str, float] | None = None,
    name_to_if: dict[str, float] | None = None,
) -> list[RawCorpusPaper]:
    """Select exact Top-N papers guaranteeing all flagship anchors, then project to RawCorpusPaper."""
    anchors = [c for c in eligible if c.flagship_replication_ids]
    non_anchors = [c for c in eligible if not c.flagship_replication_ids]

    anchors.sort(key=_unified_rank_sort_key)
    non_anchors.sort(key=_unified_rank_sort_key)

    slots_remaining = target_size - len(anchors)
    if slots_remaining < 0:
        raise ValueError(
            f"More flagship anchor papers ({len(anchors)}) than target_size ({target_size})"
        )
    if len(non_anchors) < slots_remaining:
        raise ValueError(
            f"Insufficient eligible non-anchor papers: need {slots_remaining}, found {len(non_anchors)}"
        )

    selected = [*anchors, *non_anchors[:slots_remaining]]
    selected.sort(key=_unified_rank_sort_key)

    normalized_name_to_if = _build_normalized_name_map(name_to_if)
    used_slugs: set[str] = set()
    corpus: list[RawCorpusPaper] = []

    for rank, cand in enumerate(selected, start=1):
        doi = cand.doi.lower()
        paper_id = cand.openalex_id or fallback_crossref_paper_id(doi)
        year = _resolve_candidate_year(cand)
        decade = compute_decade(year)

        title = _candidate_title(cand)
        if len(title) < 3:
            title = f"Economic Study ({doi})"

        authors = _candidate_primary_authors(cand)[:25]
        if not authors:
            authors = [AuthorInfo(name="Unknown Author")]
        authors_short = format_authors_short(authors)
        slug = generate_slug(authors[0].name, year, title, used_slugs)

        journal, canon_issn = canonicalize_journal_and_issn(
            doi=doi,
            issns_crossref=cand.issns_crossref,
            issns_openalex=cand.issns_openalex,
            issn_l_openalex=cand.issn_l_openalex,
            journal_crossref=cand.journal_crossref,
            journal_openalex=cand.journal_openalex,
            journal_openalex_type=cand.journal_openalex_type,
            journal_repec=cand.journal_repec,
        )

        repec_if = resolve_repec_journal_if(
            canonical_issn=canon_issn,
            repec_series=cand.repec_series,
            journal_name=journal,
            issn_to_if=issn_to_if,
            series_to_if=series_to_if,
            name_to_if=normalized_name_to_if,
        )

        abstract = select_best_abstract(cand.abstract_oa, cand.abstract_cr)
        field_bucket = classify_field(
            title=title,
            primary_topic=cand.oa_primary_topic,
            all_topics=cand.oa_all_topics,
            subfield=cand.oa_primary_subfield,
            issn=canon_issn,
            flagship_replication_ids=cand.flagship_replication_ids,
            abstract=abstract,
        )
        primary_topic = (
            cand.oa_primary_topic.strip()
            if cand.oa_primary_topic and len(cand.oa_primary_topic.strip()) >= 2
            else field_bucket
        )

        oa_cites = _effective_oa_citations(cand)
        velocity = compute_citation_velocity(oa_cites, year, reference_year=reference_year)

        citations = CitationMetrics(
            openalex=oa_cites,
            crossref=cand.citations_crossref,
            repec=cand.citations_repec,
            fwci=round(cand.fwci, 4) if cand.fwci is not None else None,
            percentile=round(cand.percentile, 6) if cand.percentile is not None else None,
            citation_velocity=velocity,
            counts_by_year=cand.counts_by_year,
        )

        open_access = OpenAccessInfo(
            is_oa=cand.open_access.is_oa,
            status=cand.open_access.status or ("green" if cand.open_access.is_oa else "closed"),
            url=cand.open_access.url,
        )

        sources = sorted(set(cand.sources_matched)) or ["crossref"]

        record = RawCorpusPaper(
            rank=rank,
            slug=slug,
            paper_id=paper_id,
            doi=doi,
            nber_wp_id=cand.nber_wp_id,
            repec_handle=cand.repec_handle,
            title=title,
            authors=authors,
            authors_short=authors_short,
            year=year,
            decade=decade,
            journal=journal,
            issn=canon_issn,
            repec_journal_if=repec_if,
            field=field_bucket,  # type: ignore[arg-type]
            primary_topic=primary_topic,
            citations=citations,
            abstract=abstract,
            open_access=open_access,
            referenced_works_count_oa=max(cand.referenced_works_count_oa, len(cand.referenced_works_oa)),
            referenced_works_oa=cand.referenced_works_oa,
            is_retracted_oa=cand.is_retracted_oa,
            is_pulled_oa=cand.is_pulled_oa,
            pull_notice_works_oa=cand.pull_notice_works_oa,
            flagship_replication_ids=sorted(set(cand.flagship_replication_ids)),
            sources_matched=sources,
        )
        corpus.append(record)

    return corpus
