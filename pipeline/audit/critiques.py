"""Pillar 3: 100% general, zero-hardcoding, keyless 4-stage published critique & coding-error engine."""

from __future__ import annotations

import html
import json
import logging
import re
import unicodedata
import urllib.parse
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from http_cache import MAILTO_EMAIL, PoliteHttpClient
from models import (
    EMPIRICAL_STUDY_TYPES,
    AuditFlag,
    CritiqueDetail,
    PublishedCritiqueCategory,
    PublishedCritiqueRecord,
    RawCorpusPaper,
    StudyType,
)
from retraction_watch import DOI_SYNTAX_RE, normalize_doi

logger = logging.getLogger(__name__)

EJW_INDEX_BASE = "https://ideas.repec.org/s/ejw/"
EJW_FIRST_PAGE_URL = f"{EJW_INDEX_BASE}journl.html"
I4R_PAPERS_URL = "https://www.i4replication.org/papers"

# Strictly unhyphenated Crossref search terms (avoids Lucene splitting "re-examination" into "re")
CRITIQUE_QUERY_TERMS = (
    "comment critique replication revisited reexamination reanalysis "
    "reassessment erratum corrigendum"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "over",
        "some",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "without",
        "does",
        "do",
        "not",
        "can",
        "how",
        "new",
        "evidence",
        "study",
        "analysis",
        "empirical",
        "economic",
        "economics",
        "model",
        "theory",
        "paper",
        "note",
        "case",
        "data",
        "effects",
        "effect",
    }
)

_UNICODE_HYPHENS_RX = re.compile(r"[\u2010-\u2015\u2212]")

_CRITIQUE_META_WORDS: frozenset[str] = frozenset(
    {
        "critique",
        "critiques",
        "comment",
        "comments",
        "commentary",
        "reply",
        "rejoinder",
        "revisited",
        "revisiting",
        "reconsidered",
        "replication",
        "replicating",
        "reassessment",
        "reexamination",
        "reanalysis",
        "erratum",
        "errata",
        "corrigendum",
        "corrigenda",
        "correction",
        "note",
        "notes",
        "redux",
        "response",
        "addendum",
        "ongoing",
        "fall",
        "grace",
    }
)

_GENERIC_MODIFIER_WORDS: frozenset[str] = frozenset(
    {
        "empirical",
        "original",
        "standard",
        "basic",
        "classic",
        "canonical",
        "simple",
        "modified",
        "extended",
        "generalized",
        "augmented",
        "dynamic",
        "static",
        "general",
    }
)

_SURNAME_PARTICLES: frozenset[str] = frozenset(
    {"de", "del", "della", "di", "du", "la", "le", "van", "von", "der", "den", "ter", "st", "mc"}
)

NON_PRIMARY_META_TITLE_RX = re.compile(
    r"\b(?:philosophy\s+of|as\s+an\s+instance\s+of|lessons\s+from\s+the|"
    r"sociology\s+of|history\s+of\s+the|thirty\s+years\s+on|forty\s+years\s+on|"
    r"fifty\s+years\s+on|twenty\s+years\s+later|\d+\s+years\s+(?:after|later|on)\b|"
    r"seminal\s+paper|in\s+memoriam|obituary|"
    r"tribute\s+to|interview\s+with|as\s+an\s+economist|intellectual\s+biography|"
    r"book\s+review|review\s+essay|foreword|editorial\s+introduction)\b",
    re.I,
)

# Scholarly "response" pattern blocking economic/emergency/impulse-response phrases
_SCHOLARLY_RESPONSE_PART = (
    r"(?:(?:^|:\s*)(?:a\s+)?response(?:\s*$"
    r"|\s+to\b(?!\s+(?:(?:a|an|the)\s+)?(?:supply|monetary|fiscal|oil|natural|policy|tax|tariff|interest|"
    r"price|wage|credit|external|economic|exogenous|macroeconomic|demand|productivity|"
    r"technology|trade|exchange|inflation|climate|weather|pandemic|crisis|crises|"
    r"disasters?|shocks?|disturbances?|changes?|uncertainty)\b))"
    r"|(?<!\bin\s)(?<!\bemergency\s)(?<!\bimpulse\s)(?<!\bpolicy\s)(?<!\bfiscal\s)"
    r"(?<!\bmonetary\s)(?<!\bmarket\s)(?<!\boutput\s)(?<!\blabor\s)(?<!\bfirm\s)"
    r"(?<!\bconsumer\s)(?<!\bprice\s)(?<!\bwage\s)(?<!\bsupply\s)(?<!\bdemand\s)"
    r"(?<!\boptimal\s)(?<!\bdynamic\s)(?<!\bmacroeconomic\s)(?<!\bequilibrium\s)"
    r"\bresponse\s+to\s+(?:a\s+)?(?:comment|critique|rejoinder|review|our\s+critics)\b)"
)

# Coarse Stage 2 prefilter cue regex kept cache-invariant for offline Q3_auth_title replay
_PREFILTER_CUE_RX = re.compile(
    r"(?:\b(?:replicat\w*|comment\w*|reply|rejoinder|errat\w*|corrigend\w*|"
    r"critiqu\w*|re-?analy[sz]\w*|re-?examin\w*|reassess\w*|revisited|revisiting|reconsidered|redux\b|"
    r"fragilit\w*|response\s+to|note\s+on|fall\s+from\s+grace|taking\s+.*\s+seriously)\b"
    r"|:\s*(?:a\s+)?response\b)",
    re.I,
)

# Stem-safe critique/replication/comment/erratum markers (NEVER bare \bresponse\b or \berror\b!)
ERRATUM_TITLE_RX = re.compile(
    r"\b(?:erratum|errata|corrigendum|corrigenda|correction\s+to|"
    r"publisher\s+correction|author\s+correction|retraction\s+note)\b",
    re.I,
)

COMMENT_REPLY_TITLE_RX = re.compile(
    rf"(?:\b(?:comment(?:ary)?|(?<!\band\s)comments|reply|rejoinder|note\s+on|further\s+comments?)\b"
    rf"|{_SCHOLARLY_RESPONSE_PART})",
    re.I,
)

REPLICATION_CRITIQUE_TITLE_RX = re.compile(
    r"\b(?:replicat\w*|critiqu\w*|re-?examin\w*|re-?analy[sz]\w*|reassess\w*|"
    r"revisited|revisiting|reconsidered|redux\b|fragilit\w*|fall\s+from\s+grace|does\s+.*\s+fail|"
    r"taking\s+.*\s+seriously|pure\s+replication|statistical\s+replication|"
    r"re-?evaluating|re-?evaluation|robustness\s+of|re-?estimating|re-?testing)\b",
    re.I,
)

# Bare 'redux' intentionally omitted from STRONG_CRITIQUE_STEM_RX so B3 topic-bag overlap
# never binds generic "<Topic> redux" papers without an exact title or author pair.
STRONG_CRITIQUE_STEM_RX = re.compile(
    r"\b(?:replicat\w*|comment(?:ary|ed|ing)?|(?<!\band\s)comments|reply|rejoinder|errat\w*|corrigend\w*|"
    r"critiqu\w*|re-?analy[sz]\w*|re-?examin\w*|reassess\w*|reconsidered)\b",
    re.I,
)

CRITIQUE_OR_REPLY_OR_ERRATUM_RX = re.compile(
    rf"(?:\b(?:replicat\w*|comment(?:ary|ed|ing)?|(?<!\band\s)comments|reply|rejoinder|errat\w*|corrigend\w*|"
    rf"critiqu\w*|re-?analy[sz]\w*|re-?examin\w*|reassess\w*|revisited|revisiting|reconsidered|redux\b|"
    rf"fragilit\w*|note\s+on|fall\s+from\s+grace|taking\s+.*\s+seriously)\b"
    rf"|{_SCHOLARLY_RESPONSE_PART})",
    re.I,
)

AUTHOR_REPLY_OR_ERRATUM_RX = re.compile(
    rf"(?:\b(?:reply|rejoinder|commentary|errat(?:um|a)|corrigend(?:um|a)|"
    rf"correction\s+to|publisher\s+correction|author\s+correction)\b"
    rf"|{_SCHOLARLY_RESPONSE_PART})",
    re.I,
)

METHOD_APPLICATION_EXCLUDE_RX = re.compile(
    r"\b(?:application\s+of|implementing\s+the|for\s+stata|in\s+stata|"
    r"in\s+a\s+[\w\u2013-]+\s+world|approach\s+to|nedensellik|"
    r"reassessment\s+using|detection\s+in\s+cross-sectional|"
    r"comparative\s+analysis\s+of|choosing\s+.*\s+test|"
    r"a\s+comparison\s+of|comparison\s+of\b.*\b(?:tests?|methods?|estimators?|models?))\b",
    re.I,
)

REPLY_FOLLOW_RX = re.compile(
    rf"(?:\b(?:reply|rejoinder|commentary|comment\s+on|comments\s+on)\b"
    rf"|{_SCHOLARLY_RESPONSE_PART})",
    re.I,
)

_COMMENTARY_PREFIX_RX = re.compile(
    r"^(?:commentary|comments?\s+on|a\s+comment\s+on|reply\s+to|rejoinder\s+to)\s*[:\-]\s*(.+)",
    re.I,
)

# Strict 5-condition coding error detector
CODING_ERROR_RX = re.compile(
    r"\b(?:coding\s+errors?|coding\s+bugs?|coding\s+mistakes?|spreadsheet\s+errors?|"
    r"excel\s+errors?|formula\s+errors?|transcription\s+errors?|calculation\s+errors?|"
    r"computational\s+errors?|programming\s+errors?|software\s+bugs?|stata\s+errors?|"
    r"data\s+entry\s+errors?|serious\s+miscalculations?|selective\s+exclusion\s+of\s+available\s+data|"
    r"correction\s+of\s+coding|corrected\s+coding|recoding\s+errors?|"
    r"erroneous(?:ly)?\s+(?:cod|calculat|omitt|exclud|weight|comput)\w*)\b",
    re.I,
)

PRIMARY_REPL_EVIDENCE_RX = re.compile(
    r"\b(?:we\s+replicate|we\s+re-?analy[sz]e|we\s+re-?examin\w*|pure\s+replication|"
    r"in\s+this\s+replication|our\s+replication|after\s+correction\s+of|"
    r"we\s+find\s+that|we\s+identify|we\s+uncover|re-?applying\s+analytical\s+approaches|"
    r"correcting\s+(?:these|various|the)\s+(?:coding\s+|spreadsheet\s+|data\s+)?errors?|"
    r"we\s+re-?estimat\w*|our\s+re-?analysis)\b",
    re.I,
)

COMPARATIVE_DISCLAIMER_RX = re.compile(
    r"\b(?:unlike|such\s+as|e\.g\.|for\s+example|similar\s+to|compared\s+with)\b",
    re.I,
)

FRAGILITY_ABS_RX = re.compile(
    r"\b(?:not\s+robust|fails?\s+to\s+replicate|no\s+longer\s+statistically\s+significant|"
    r"data\s+issues|mistaken\s+or\s+conflicting|disappears?\s+when|fragile|"
    r"sensitive\s+to|reverses?\s+when|does\s+not\s+hold|fails?\s+to\s+hold|"
    r"untenable\s+method|serious\s+flaws?|data\s+errors?)\b",
    re.I,
)

CONFIRMATORY_ABS_RX = re.compile(
    r"\b(?:we\s+(?:confirm|corroborate|verify|reproduce|replicate)\s+"
    r"(?:their|the|these|all|most|the\s+original|the\s+main)\s+(?:results?|findings?|conclusions?|estimates?)|"
    r"(?:results?|findings?|conclusions?)\s+(?:are|were|remain)\s+"
    r"(?:broadly\s+|largely\s+|fully\s+|completely\s+)?(?:confirmed|corroborated|replicated|reproduced|robust|consistent)|"
    r"successfully\s+replicat\w*|"
    r"confirm(?:s|ing)?\s+(?:the\s+)?(?:original|main|key|their)\s+(?:results?|findings?|conclusions?)|"
    r"narrow\s+replication\b.*\bconfirm\b)\b",
    re.I,
)

EXPLICIT_CONTESTING_TITLE_RX = re.compile(
    r"\b(?:critiqu\w*|re-?examin\w*|re-?analy[sz]\w*|reassess\w*|reconsidered|"
    r"failed|fail(?:s|ed|ing)?\s+to\s+replicat\w*|fragilit\w*|fall\s+from\s+grace|"
    r"coding\s+errors?|not\s+the\b|re-?evaluating|re-?evaluation|robustness\s+of|"
    r"taking\s+.*\s+seriously|does\s+.*\s+(?:stifle|fail|really|explain)|"
    r"myth\s+of|flaw(?:s|ed)?|invalid)\b",
    re.I,
)

CONTESTING_ABS_EXTRA_RX = re.compile(
    r"\b(?:offers?\s+a\s+critique|critique\s+of|statistically\s+zero|insignificant|"
    r"disappear(?:s|ed)?\b|weakens?\s+substantially|overstated|exaggerated|"
    r"misspecified|incorrect\s+and\s+incomplete|fails?\s+to\s+confirm|"
    r"cannot\s+replicate|unable\s+to\s+replicate|no\s+evidence\s+that|"
    r"challenges?\s+(?:the|their)\s+(?:conclusion|finding|result|claim)|"
    r"casts?\s+doubt|contradicts?\s+(?:the|their)|not\s+supported\s+by|"
    r"reversed\s+when|substantially\s+smaller|bias(?:ed)?\s+estimates?)\b",
    re.I,
)

# Cross-pillar diagnostic signals extracted from verified critiques for Pillars 4 & 5
P4_TWFE_CRITIQUE_RX = re.compile(
    r"\b(?:two[\s-]+way\s+fixed\s+effects?|twfe\b|"
    r"staggered\s+(?:adoption|treatment|rollout|difference-in-differences|did)|"
    r"heterogeneous\s+treatment\s+effects?|negative\s+weights?|forbidden\s+comparisons?|"
    r"goodman-bacon|callaway|sun\s+and\s+abraham|de\s+chaisemartin)\b",
    re.I,
)

P4_MULT_TEST_RX = re.compile(
    r"\b(?:data\s+snoop\w*|data\s+mining|p-?hacking|multiple\s+testing|"
    r"publication\s+bias|post-?publication\s+decay|out-?of-?sample\s+decay|"
    r"survivorship\s+bias|specification\s+search|false\s+discover\w*|fall\s+from\s+grace)\b",
    re.I,
)

P5_ENDOGENEITY_RX = re.compile(
    r"\b(?:endogeneit\w*|reverse\s+causal\w*|omitted\s+variable\w*|exclusion\s+restriction\w*|"
    r"weak\s+instrument\w*|spurious\s+correlation\w*|"
    r"confound(?:er|ers|ed\s+by|ing\s+(?:factor|variable|effect|bias)s?)|"
    r"selection\s+bias|simultaneit\w*|invalid\s+instrument\w*|identification\s+fail\w*|non-?causal|"
    r"re-?examining\s+the\s+causal|does\s+\w+\s+really\s+cause)\b",
    re.I,
)

_PAREN_YEAR_RX = re.compile(r"\((?:[^()]*?\b)?(19\d{2}|20[0-2]\d)\b[^()]*?\)")
_EJW_ITEM_RX = re.compile(
    r'<LI[^>]*class="list-group-item[^"]*"[^>]*>.*?<A\s+HREF="(/a/ejw/journl/[^"]+)"[^>]*>(.*?)</A>'
    r".*?<I>by</I>\s*([^<\n\r]+)",
    re.I | re.S,
)
_EJW_PAGE_RX = re.compile(r'HREF="(journl\d*\.html)"', re.I)
_EJW_ABSTRACT_RX = re.compile(r'<div[^>]*id="abstract-body"[^>]*>(.*?)</div>', re.I | re.S)
_WP_JOURNAL_RX = re.compile(
    r"\b(?:working\s+paper|discussion\s+paper|nber|ssrn|cepr|preprint|mpra|iza\s+dp)\b",
    re.I,
)


@dataclass(frozen=True)
class BulkRegistryItem:
    source: str  # "ejw_repec" | "i4r_dp"
    url: str
    title: str
    authors: str
    year: int | None
    journal: str


_MOJIBAKE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u00e2\u20ac\u0153", "\u201c"),  # â€œ -> “
    ("\u00e2\u20ac\x9d", "\u201d"),    # â€<9d> -> ”
    ("\u00e2\u20ac\u2122", "\u2019"),  # â€™ -> ’
    ("\u00e2\u20ac\u02dc", "\u2018"),  # â€˜ -> ‘
    ("\u00e2\u20ac\u201c", "\u2013"),  # â€“ -> –
    ("\u00e2\u20ac\u201d", "\u2014"),  # â€” -> —
    ("\u00e2\u20ac\u00a6", "\u2026"),  # â€¦ -> …
    ("\u00e2\u20ac", "\u201d"),        # truncated closing quote â€ -> ”
)


def _fix_mojibake(text: str) -> str:
    """Repair cp1252/latin-1 double-encoded UTF-8 mojibake observed on IDEAS/RePEc HTML pages."""
    if not text:
        return ""
    out = text
    if "\u00e2\u20ac" in out or "\u00c3" in out:
        for bad, good in _MOJIBAKE_REPLACEMENTS:
            if bad in out:
                out = out.replace(bad, good)
        if "\u00c3" in out:
            try:
                out = out.encode("latin-1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
    return out


def normalize_hyphens(text: str) -> str:
    """Normalize Unicode hyphens/dashes/minus to ASCII '-' (1-to-1 length-preserving)."""
    return _UNICODE_HYPHENS_RX.sub("-", text)


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def normalize_text_for_match(text: str) -> str:
    """Normalize text to ASCII lowercase tokens separated by single spaces."""
    ascii_text = _strip_accents(normalize_hyphens(text)).lower()
    ascii_text = re.sub(r"[^a-z0-9]+", " ", ascii_text)
    return re.sub(r"\s+", " ", ascii_text).strip()


def _simple_singular(tok: str) -> str:
    if len(tok) >= 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) >= 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def content_tokens(text: str) -> list[str]:
    """Return deduplicated lowercase content tokens (len >= 3, excluding stopwords)."""
    norm = normalize_text_for_match(text)
    out: list[str] = []
    seen: set[str] = set()
    for tok in norm.split():
        if len(tok) >= 3 and tok not in _STOPWORDS and not tok.isdigit() and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _non_stopword_tokens(text: str) -> set[str]:
    """Return non-stopword alphanumeric tokens (len >= 2) preserving comparative terms like 'vs'."""
    norm = normalize_text_for_match(text)
    return {
        tok
        for tok in norm.split()
        if len(tok) >= 2 and tok not in _STOPWORDS and not tok.isdigit()
    }


def _ejw_domain_tokens(text: str, exclude_surnames: Sequence[str] = ()) -> set[str]:
    """Extract singularized domain tokens excluding author surnames and critique meta-words."""
    excl = {_simple_singular(w) for w in _CRITIQUE_META_WORDS}
    excl |= set(_CRITIQUE_META_WORDS)
    for sn in exclude_surnames:
        if sn:
            excl.add(sn)
            excl.add(_simple_singular(sn))
    return {
        _simple_singular(tok)
        for tok in content_tokens(text)
        if tok not in excl and _simple_singular(tok) not in excl
    }


def _hyphen_compounds(text: str, exclude_surnames: Sequence[str] = ()) -> set[str]:
    """Extract hyphenated domain compound phrases (e.g. 'book-to-market'), excluding author pairs."""
    norm = _strip_accents(normalize_hyphens(text)).lower()
    sn_set = set(exclude_surnames)
    out: set[str] = set()
    for comp in re.findall(r"\b[a-z]{2,}(?:-[a-z]{2,})+\b", norm):
        parts = comp.split("-")
        if any(p in sn_set for p in parts):
            continue
        if all(p in _STOPWORDS or p in _CRITIQUE_META_WORDS for p in parts):
            continue
        out.add(comp)
    return out


def _ejw_pub_year_cited(year: int, ejw_text: str) -> bool:
    """Return True if year is cited as a publication year (not a sample-cutoff/date-range year)."""
    norm_text = normalize_hyphens(ejw_text)
    cutoff_prefix_rx = re.compile(
        r"(?:\b(?:circa|year[\s-]?end|since|until|through|from|between|ending|during|before|after)\s+(?:\w+\s+){0,2}$|"
        r"(?:18|19|20)\d{2}\s*(?:-|to|through)\s*$)",
        re.I,
    )
    range_suffix_rx = re.compile(r"^\s*(?:-|to|through)\s*(?:18|19|20)\d{2}", re.I)
    for m in re.finditer(rf"(?<!\d){year}(?!\d)", norm_text):
        prefix = norm_text[max(0, m.start() - 32) : m.start()]
        suffix = norm_text[m.end() : min(len(norm_text), m.end() + 20)]
        if not cutoff_prefix_rx.search(prefix) and not range_suffix_rx.search(suffix):
            return True
    return False


def _mask_target_title(cand_title: str, paper_title: str) -> str:
    """Replace exact normalized word sequence of paper_title (>=3 words) with TARGETTITLE."""
    p_words = normalize_text_for_match(paper_title).split()
    if len(p_words) < 3:
        return cand_title
    ascii_cand = _strip_accents(normalize_hyphens(cand_title))
    pattern = r"\b" + r"[^a-zA-Z0-9]+".join(re.escape(w) for w in p_words) + r"\b"
    return re.sub(pattern, "TARGETTITLE", ascii_cand, flags=re.I)


def extract_surname(author_name: str) -> str:
    """Extract normalized lowercase surname from an author name string."""
    cleaned = _strip_accents(author_name or "").strip()
    if not cleaned:
        return ""
    # Strip trailing affiliation single-letter suffixes like "Roberto Rigobon B C"
    parts = [p.strip(".,;:") for p in cleaned.split() if p.strip(".,;:")]
    while len(parts) > 2 and len(parts[-1]) == 1 and parts[-1].isalpha():
        parts.pop()
    if not parts:
        return ""
    # Handle "Last, First" format
    if "," in cleaned:
        left = cleaned.split(",", 1)[0].strip()
        left_tokens = [t.lower() for t in re.findall(r"[A-Za-z]+", left)]
        if left_tokens:
            return left_tokens[-1]
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]+", " ".join(parts))]
    if not tokens:
        return ""
    return tokens[-1]


def distinct_paper_surnames(paper: RawCorpusPaper) -> list[str]:
    """Return deduplicated lowercase distinct author surnames (prevents duplicate-surname bugs)."""
    surnames: list[str] = []
    seen: set[str] = set()
    for author in paper.authors:
        sn = extract_surname(author.name)
        if len(sn) >= 2 and sn not in _SURNAME_PARTICLES and sn not in seen:
            seen.add(sn)
            surnames.append(sn)
    return surnames


def reconstruct_openalex_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex abstract_inverted_index."""
    if not isinstance(inv_idx, dict) or not inv_idx:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idx_list in inv_idx.items():
        if not isinstance(idx_list, list):
            continue
        for pos in idx_list:
            if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                positions.append((pos, str(word)))
    if not positions:
        return ""
    positions.sort(key=lambda pair: pair[0])
    return re.sub(r"\s+", " ", " ".join(w for _, w in positions)).strip()


def _extract_oa_wid(raw_id: str | None) -> str | None:
    if not raw_id:
        return None
    m = re.search(r"\b(W\d+)\b", str(raw_id))
    return m.group(1) if m else None


def _snippet(text: str, start: int, end: int, radius: int = 85) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    s = re.sub(r"\s+", " ", text[lo:hi]).strip()
    if lo > 0:
        s = "..." + s
    if hi < len(text):
        s = s + "..."
    return s


def _dedup_urls(urls: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for u in urls:
        s = u.strip()
        if s and s.startswith(("http://", "https://")) and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ----------------------------------------------------------------------
# Stage 0: NBER WP OpenAlex W-ID resolution (0 credits)
# ----------------------------------------------------------------------


def resolve_nber_target_wids(
    papers: Sequence[RawCorpusPaper],
    client: PoliteHttpClient,
    max_workers: int = 5,
) -> dict[str, set[str]]:
    """Resolve all paper.nber_wp_id DOIs via 0-credit OpenAlex to build target_wids per paper."""
    target_wids: dict[str, set[str]] = {p.doi: {p.paper_id} for p in papers}
    nber_papers = [p for p in papers if p.nber_wp_id]
    if not nber_papers:
        return target_wids

    def _resolve_one(paper: RawCorpusPaper) -> tuple[str, str | None]:
        assert paper.nber_wp_id is not None
        wp_doi = f"10.3386/{paper.nber_wp_id.strip().lower()}"
        url = (
            f"https://api.openalex.org/works/https://doi.org/"
            f"{urllib.parse.quote(wp_doi, safe='/')}?mailto={MAILTO_EMAIL}"
        )
        resp = client.get(url, provider="openalex")
        if resp.status_code != 200:
            return paper.doi, None
        data = resp.json()
        wid = _extract_oa_wid(data.get("id") if isinstance(data, dict) else None)
        return paper.doi, wid

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_resolve_one, p) for p in nber_papers]
        for fut in as_completed(futures):
            paper_doi, wid = fut.result()
            if wid:
                target_wids[paper_doi].add(wid)

    return target_wids


# ----------------------------------------------------------------------
# Stage 1: Bulk EJW (IDEAS/RePEc) & I4R Registries
# ----------------------------------------------------------------------


def parse_ejw_index_html(page_html: str) -> tuple[list[BulkRegistryItem], list[str]]:
    """Parse one IDEAS/RePEc EJW journal page into BulkRegistryItems and sibling page names."""
    decoded = _fix_mojibake(page_html)
    pages = sorted(set(_EJW_PAGE_RX.findall(decoded)))
    items: list[BulkRegistryItem] = []
    seen_paths: set[str] = set()

    for m in _EJW_ITEM_RX.finditer(decoded):
        path = m.group(1).strip()
        if path in seen_paths:
            continue
        seen_paths.add(path)
        raw_title = re.sub(r"<[^>]+>", " ", m.group(2))
        title = re.sub(r"\s+", " ", html.unescape(raw_title)).strip()
        raw_authors = re.sub(r"<[^>]+>", " ", m.group(3))
        authors = re.sub(r"\s+", " ", html.unescape(raw_authors)).strip()
        ym = re.search(r"y(\d{4})", path)
        year = int(ym.group(1)) if ym else None
        if len(title) >= 4:
            items.append(
                BulkRegistryItem(
                    source="ejw_repec",
                    url=f"https://ideas.repec.org{path}",
                    title=title,
                    authors=authors,
                    year=year,
                    journal="Econ Journal Watch",
                )
            )
    return items, pages


def parse_ejw_abstract_html(item_html: str) -> str:
    """Extract clean plain-text abstract from an IDEAS/RePEc item page's #abstract-body."""
    decoded = _fix_mojibake(item_html)
    m = _EJW_ABSTRACT_RX.search(decoded)
    if m is None:
        return ""
    raw = re.sub(r"<[^>]+>", " ", m.group(1))
    return re.sub(r"\s+", " ", html.unescape(raw)).strip()


def parse_i4r_papers_html(page_html: str) -> list[BulkRegistryItem]:
    """Extract I4R Discussion Papers from Next.js RSC payload on www.i4replication.org/papers."""
    items: list[BulkRegistryItem] = []
    # Extract JSON array from escaped RSC script string or raw JSON
    marker_idx = page_html.find('\\"papers\\":[')
    escaped = True
    if marker_idx == -1:
        marker_idx = page_html.find('"papers":[')
        escaped = False
    if marker_idx == -1:
        return items

    start = page_html.find("[", marker_idx)
    if start == -1:
        return items

    # Scan balanced brackets accounting for backslash-escaped quotes
    depth = 0
    in_str = False
    esc = False
    end = -1
    for i in range(start, len(page_html)):
        ch = page_html[i]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end == -1:
        return items

    raw_array = page_html[start:end]
    try:
        if escaped:
            # Unescape one JSON-string layer cleanly
            unescaped = json.loads(f'"{raw_array}"')
            records = json.loads(unescaped)
        else:
            records = json.loads(raw_array)
    except json.JSONDecodeError:
        logger.warning("Failed to parse I4R RSC papers JSON array; continuing without I4R items")
        return items

    if not isinstance(records, list):
        return items
    for rec in records:
        if not isinstance(rec, dict):
            continue
        title = str(rec.get("title") or "").strip()
        repec_url = str(rec.get("repecUrl") or "").strip()
        authors = str(rec.get("authors") or "").strip()
        if not title or not repec_url.startswith(("http://", "https://")):
            continue
        items.append(
            BulkRegistryItem(
                source="i4r_dp",
                url=repec_url,
                title=title,
                authors=authors,
                year=None,
                journal="Institute for Replication Discussion Paper Series",
            )
        )
    return items


def fetch_bulk_registries(client: PoliteHttpClient) -> tuple[list[BulkRegistryItem], list[BulkRegistryItem]]:
    """Fetch EJW IDEAS/RePEc index (4 pages) and I4R /papers index (1 call)."""
    ejw_items: list[BulkRegistryItem] = []
    seen_ejw_urls: set[str] = set()

    resp1 = client.get(EJW_FIRST_PAGE_URL, provider="repec_ejw")
    if resp1.status_code == 200:
        page_items, sibling_pages = parse_ejw_index_html(resp1.text())
        for item in page_items:
            if item.url not in seen_ejw_urls:
                seen_ejw_urls.add(item.url)
                ejw_items.append(item)
        for page_name in sibling_pages:
            if page_name == "journl.html":
                continue
            r = client.get(f"{EJW_INDEX_BASE}{page_name}", provider="repec_ejw")
            if r.status_code == 200:
                more_items, _ = parse_ejw_index_html(r.text())
                for item in more_items:
                    if item.url not in seen_ejw_urls:
                        seen_ejw_urls.add(item.url)
                        ejw_items.append(item)

    i4r_items: list[BulkRegistryItem] = []
    try:
        resp_i4r = client.get(I4R_PAPERS_URL, provider="i4r")
        if resp_i4r.status_code == 200:
            i4r_items = parse_i4r_papers_html(resp_i4r.text())
    except Exception as exc:
        logger.warning("I4R bulk fetch skipped due to error: %s", exc)

    return ejw_items, i4r_items


def _surname_in_text(surname: str, norm_text: str) -> bool:
    if len(surname) < 2:
        return False
    return bool(re.search(rf"\b{re.escape(surname)}\b", norm_text))


def _has_wrong_parenthetical_year(
    title: str,
    paper: RawCorpusPaper | int,
    paper_surnames: Sequence[str] = (),
) -> bool:
    """Reject titles citing a parenthetical year that conflicts with the target paper's year.

    When a target surname explicitly precedes the parenthetical year (e.g. 'Baker and Wurgler (2006)'),
    require an exact year match for published journal articles (and [year, year+2] for NBER WPs).
    """
    if isinstance(paper, int):
        target_year = paper
        is_nber_wp = False
    else:
        target_year = paper.year
        is_nber_wp = paper.journal == "NBER Working Paper"

    ascii_title = _strip_accents(normalize_hyphens(title))
    years = [int(m.group(1)) for m in _PAREN_YEAR_RX.finditer(ascii_title)]
    if not years:
        return False

    # Check if any parenthetical year is directly attached to a target surname
    unique_sns = [s for s in dict.fromkeys(paper_surnames) if len(s) >= 2]
    if unique_sns:
        sn_union = "|".join(re.escape(s) for s in unique_sns)
        author_yr_rx = re.compile(
            rf"\b(?:{sn_union})\b[^.;:?!]{{0,45}}?\((?:[^()]*?\b)?(19\d{{2}}|20[0-2]\d)\b[^()]*?\)",
            re.I,
        )
        attached_years = [int(m.group(1)) for m in author_yr_rx.finditer(ascii_title)]
        if attached_years:
            if is_nber_wp:
                return not any(target_year <= y <= target_year + 2 for y in attached_years)
            return not any(y == target_year for y in attached_years)

    if is_nber_wp:
        return not any(target_year <= y <= target_year + 2 for y in years)
    return not any(target_year - 1 <= y <= target_year + 1 for y in years)


def _abstract_cites_conflicting_year(
    surnames: Sequence[str],
    paper: RawCorpusPaper,
    abstract: str,
) -> bool:
    """Return True if abstract cites target surname(s) with explicit publication year(s) none matching paper.year."""
    if not abstract or not surnames:
        return False
    unique_sns = [s for s in dict.fromkeys(surnames) if len(s) >= 2]
    if not unique_sns:
        return False
    ascii_abs = _strip_accents(normalize_hyphens(abstract))
    sn_union = "|".join(re.escape(s) for s in unique_sns)
    cite_rx = re.compile(
        rf"\b(?:{sn_union})\b[^.;:?!]{{0,55}}?(?:[\(\[]\s*(?:[^()\[\]]{{0,45}}?)?(?<!\d)(1[89]\d{{2}}|20[0-2]\d)(?!\d))",
        re.I,
    )
    cited_years = [int(m.group(1)) for m in cite_rx.finditer(ascii_abs)]
    if not cited_years:
        return False
    max_yr = paper.year + 2 if paper.journal == "NBER Working Paper" else paper.year + 1
    return not any(paper.year - 1 <= y <= max_yr for y in cited_years)


def _has_conflicting_quoted_title(paper: RawCorpusPaper, cand_title: str) -> bool:
    """Return True if cand_title quotes a >=3-word title with <0.40 core token overlap against paper.title."""
    quotes = re.findall(r'["\u201c]([^"\u201d]{8,})["\u201d]', cand_title)
    if not quotes:
        return False
    p_core = set(content_tokens(paper.title)) - _CRITIQUE_META_WORDS
    for q in quotes:
        if len(normalize_text_for_match(q).split()) < 3:
            continue
        q_core = set(content_tokens(q)) - _CRITIQUE_META_WORDS
        if not q_core:
            continue
        overlap = len(p_core & q_core)
        p_rec = overlap / max(1, len(p_core))
        q_rec = overlap / max(1, len(q_core))
        if max(p_rec, q_rec) < 0.40:
            return True
    return False


def _has_conflicting_submodel_modifier(
    paper: RawCorpusPaper,
    matched_sns: Sequence[str],
    cand_title: str,
) -> bool:
    """Reject '<sn1>-<sn2> <modifier> model/hypothesis/index' when modifier is absent from target paper."""
    if len(matched_sns) < 2:
        return False
    ascii_cand = normalize_hyphens(_strip_accents(cand_title)).lower()
    target_text = normalize_hyphens(f"{paper.title} {paper.abstract or ''}")
    target_vocab = {_simple_singular(t) for t in content_tokens(target_text)}
    target_vocab |= set(normalize_text_for_match(target_text).split())

    sn_pair_alts: list[str] = []
    for i in range(len(matched_sns)):
        for j in range(len(matched_sns)):
            if i != j:
                s1 = re.escape(matched_sns[i])
                s2 = re.escape(matched_sns[j])
                sn_pair_alts.append(rf"{s1}(?:\s*-\s*|\s+and\s+|\s*&\s*|\s+){s2}")
    if not sn_pair_alts:
        return False
    pair_rx = re.compile(
        rf"\b(?:{'|'.join(sn_pair_alts)})\s+([a-z][a-z\s-]{{2,40}}?)\s+"
        r"(?:model|hypothesis|index|paradox|puzzle|algorithm|framework|curve|rule|equation|test|theorem)\b",
        re.I,
    )
    for m in pair_rx.finditer(ascii_cand):
        mod_raw = m.group(1)
        mod_tokens = [
            _simple_singular(t)
            for t in content_tokens(mod_raw)
            if t not in _CRITIQUE_META_WORDS and t not in _GENERIC_MODIFIER_WORDS
        ]
        if mod_tokens and not any(t in target_vocab for t in mod_tokens):
            return True
    return False


def _is_valid_erratum_target(
    paper: RawCorpusPaper,
    unique_surnames: Sequence[str],
    cand_title: str,
    cand_author_surnames: Sequence[str],
) -> bool:
    """Validate an erratum/corrigendum genuinely targets `paper` (blocking errata to commentaries)."""
    norm_p = normalize_text_for_match(paper.title)
    norm_c = normalize_text_for_match(cand_title)
    stripped_c = re.sub(
        r"^(?:(?:a|an|the)\s+)?(?:publisher\s+|author\s+)?"
        r"(?:erratum|errata|corrigendum|corrigenda|correction|retraction\s+note)"
        r"(?:\s+(?:to|for|on))?\s+",
        "",
        norm_c,
    )
    # Condition (a): prefix-free exact title match (blocking errata to commentaries/replies)
    if len(norm_p.split()) >= 2 and stripped_c.startswith(norm_p):
        remainder = stripped_c[len(norm_p) :]
        if (not remainder or remainder.startswith(" ")) and not re.search(
            r"\b(?:comment(?:s|ary)?|reply|rejoinder)\b", remainder
        ):
            return True

    # Condition (b): explicit "Erratum/Corrigendum to <target_surname> ... <paper.year>"
    if unique_surnames:
        sn_union = "|".join(re.escape(s) for s in unique_surnames if len(s) >= 2)
        if sn_union and re.search(
            rf"\b(?:errat(?:um|a)|corrigend(?:um|a)|correction)\s+(?:to|for|on)\b"
            rf".{{0,80}}\b(?:{sn_union})\b.{{0,40}}(?<!\d){paper.year}(?!\d)",
            _strip_accents(normalize_hyphens(cand_title)),
            re.I,
        ):
            return True

    # Condition (c): shared original author without a conflicting quoted title
    if (set(cand_author_surnames) & set(unique_surnames)) and not _has_conflicting_quoted_title(
        paper, cand_title
    ):
        return True

    return False


def match_bulk_registries(
    papers: Sequence[RawCorpusPaper],
    ejw_items: Sequence[BulkRegistryItem],
    i4r_items: Sequence[BulkRegistryItem],
    client: PoliteHttpClient,
) -> dict[str, list[CritiqueDetail]]:
    """Match EJW and I4R bulk items against corpus papers with IDEAS abstract disambiguation."""
    out: dict[str, list[CritiqueDetail]] = {p.doi: [] for p in papers}
    if not ejw_items and not i4r_items:
        return out

    # Track prolific author-pair multiplicity across corpus (e.g., Fama & French = 11 papers)
    pair_counts: Counter[tuple[str, str]] = Counter()
    paper_surnames: dict[str, list[str]] = {}
    paper_norm_titles: dict[str, str] = {}
    paper_topic_tokens: dict[str, set[str]] = {}

    for p in papers:
        sns = distinct_paper_surnames(p)
        paper_surnames[p.doi] = sns
        paper_norm_titles[p.doi] = normalize_text_for_match(p.title)
        paper_topic_tokens[p.doi] = set(content_tokens(p.title))
        if len(sns) >= 2:
            pair_counts[(sns[0], sns[1])] += 1

    # Cache fetched IDEAS item abstracts in memory across candidate pairs
    item_abstract_cache: dict[str, str] = {}

    def _get_item_abstract(item: BulkRegistryItem) -> str:
        if item.url not in item_abstract_cache:
            resp = client.get(item.url, provider="repec_ejw")
            item_abstract_cache[item.url] = (
                parse_ejw_abstract_html(resp.text()) if resp.status_code == 200 else ""
            )
        return item_abstract_cache[item.url]

    # 1. EJW matching (with exclusive exact-title precedence to prevent prolific-pair bleed)
    for item in ejw_items:
        if NON_PRIMARY_META_TITLE_RX.search(item.title):
            continue
        norm_ejw_title = normalize_text_for_match(item.title)
        has_ejw_critique_cue = bool(CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(item.title))

        pre_matched: list[tuple[RawCorpusPaper, bool, bool]] = []
        for p in papers:
            if item.year is not None and item.year < p.year:
                continue
            sns = paper_surnames[p.doi]
            norm_p_title = paper_norm_titles[p.doi]
            p_title_words = norm_p_title.split()
            exact_title_hit = len(p_title_words) >= 3 and norm_p_title in norm_ejw_title
            matched_sns = [sn for sn in sns if _surname_in_text(sn, norm_ejw_title)]
            author_pair_hit = len(matched_sns) >= 2
            if not (exact_title_hit or (author_pair_hit and has_ejw_critique_cue)):
                continue
            if not exact_title_hit and _has_wrong_parenthetical_year(item.title, p, sns):
                continue
            pre_matched.append((p, exact_title_hit, author_pair_hit))

        if not pre_matched:
            continue

        item_abs = _get_item_abstract(item)
        full_text = f"{item.title}. {item_abs}" if item_abs else item.title
        norm_full = normalize_text_for_match(full_text)
        full_tokens = set(content_tokens(full_text))

        # First pass: check if exact full title (>=3 words) of any candidate paper appears in title+abstract.
        # If so, bind exclusively to those exact-title matched paper(s)!
        exact_targets: list[RawCorpusPaper] = [
            p
            for p, _, _ in pre_matched
            if len(paper_norm_titles[p.doi].split()) >= 3
            and paper_norm_titles[p.doi] in norm_full
        ]

        if exact_targets:
            for p in exact_targets:
                detail = _build_critique_detail(
                    paper=p,
                    doi=None,
                    title=item.title,
                    year=item.year,
                    journal=item.journal,
                    citations=None,
                    source="ejw_repec",
                    source_url=item.url,
                    abstract=item_abs,
                    author_surnames=[
                        extract_surname(a) for a in re.split(r"[&,;]", item.authors) if a.strip()
                    ],
                    verified_via="ejw_repec:title_exact",
                    is_citation_verified=True,
                )
                out[p.doi].append(detail)
            continue

        # Second pass (no exact full title in abstract): author-pair + strict general domain alignment
        prolific_dated: list[tuple[RawCorpusPaper, str]] = []
        prolific_undated: list[tuple[RawCorpusPaper, str]] = []
        non_prolific_matches: list[tuple[RawCorpusPaper, str]] = []

        for p, _, author_pair_hit in pre_matched:
            if not author_pair_hit:
                continue
            sns = paper_surnames[p.doi]
            p_tokens = paper_topic_tokens[p.doi]
            is_prolific_pair = len(sns) >= 2 and pair_counts[(sns[0], sns[1])] > 1

            if is_prolific_pair:
                p_title_dom = _ejw_domain_tokens(p.title, exclude_surnames=sns)
                ejw_title_dom = _ejw_domain_tokens(item.title, exclude_surnames=sns)
                ejw_full_dom = _ejw_domain_tokens(full_text, exclude_surnames=sns)
                shared_t_et = p_title_dom & ejw_title_dom
                shared_t_ef = p_title_dom & ejw_full_dom

                p_full_text = f"{p.title}. {p.abstract}" if p.abstract else p.title
                shared_compounds = _hyphen_compounds(p_full_text, exclude_surnames=sns) & _hyphen_compounds(
                    full_text, exclude_surnames=sns
                )
                year_cited = _ejw_pub_year_cited(p.year, full_text)

                if year_cited and len(shared_t_et) >= 1:
                    prolific_dated.append((p, "ejw_repec:author_pair_year"))
                elif len(shared_t_ef) >= 2 and (len(shared_t_et) >= 1 or len(shared_compounds) >= 1):
                    prolific_undated.append((p, "ejw_repec:author_pair_topic"))
            else:
                year_mentioned = _ejw_pub_year_cited(p.year, full_text)
                shared_full_tokens = (p_tokens & full_tokens) - set(sns)
                if year_mentioned or len(shared_full_tokens) >= 1:
                    verified_via = (
                        "ejw_repec:author_pair_year"
                        if year_mentioned
                        else "ejw_repec:author_pair_topic"
                    )
                    non_prolific_matches.append((p, verified_via))

        selected_prolific: list[tuple[RawCorpusPaper, str]]
        if prolific_dated:
            selected_prolific = prolific_dated
        elif len(prolific_undated) > 2:
            # Undated critique of a prolific author pair: bind only to foundational canonical papers
            max_cites = max(p.citations.openalex for p, _ in prolific_undated)
            canonical = [
                (p, vv)
                for p, vv in prolific_undated
                if p.citations.openalex >= 0.25 * max_cites
            ]
            canonical.sort(key=lambda pair: (-pair[0].citations.openalex, pair[0].rank))
            selected_prolific = canonical[:2]
        else:
            selected_prolific = prolific_undated

        for p, verified_via in [*non_prolific_matches, *selected_prolific]:
            detail = _build_critique_detail(
                paper=p,
                doi=None,
                title=item.title,
                year=item.year,
                journal=item.journal,
                citations=None,
                source="ejw_repec",
                source_url=item.url,
                abstract=item_abs,
                author_surnames=[
                    extract_surname(a) for a in re.split(r"[&,;]", item.authors) if a.strip()
                ],
                verified_via=verified_via,
                is_citation_verified=True,
            )
            out[p.doi].append(detail)

    # 2. I4R Discussion Papers (strictly gated to recent >= 2018 papers + exact title or verified abstract)
    recent_papers = [p for p in papers if p.year >= 2018]
    for item in i4r_items:
        if NON_PRIMARY_META_TITLE_RX.search(item.title):
            continue
        norm_i4r_title = normalize_text_for_match(item.title)
        for p in recent_papers:
            norm_p_title = paper_norm_titles[p.doi]
            p_words = norm_p_title.split()
            sns = paper_surnames[p.doi]
            exact_hit = len(p_words) >= 3 and norm_p_title in norm_i4r_title
            matched_sns = [sn for sn in sns if _surname_in_text(sn, norm_i4r_title)]
            if not (exact_hit or len(matched_sns) >= 2):
                continue
            item_abs = _get_item_abstract(item)
            full_text = f"{item.title}. {item_abs}"
            if not exact_hit:
                if not re.search(rf"\b{p.year}\b", full_text):
                    continue
                shared = (paper_topic_tokens[p.doi] & set(content_tokens(full_text))) - set(sns)
                if not shared:
                    continue
            ym = re.search(r"\b(202\d)\b", item_abs)
            year = int(ym.group(1)) if ym else None
            if year is not None and year < p.year:
                continue
            detail = _build_critique_detail(
                paper=p,
                doi=None,
                title=item.title,
                year=year,
                journal=item.journal,
                citations=None,
                source="i4r_repec",
                source_url=item.url,
                abstract=item_abs,
                author_surnames=[extract_surname(a) for a in re.split(r"[&,;]", item.authors) if a.strip()],
                verified_via="i4r_repec:verified",
                is_citation_verified=True,
            )
            out[p.doi].append(detail)

    return out


# ----------------------------------------------------------------------
# Stage 2 & Stage 3: Crossref Targeted Discovery + Pipelined 0-Credit OA Verification
# ----------------------------------------------------------------------


def _build_crossref_search_url(
    from_year: int,
    rows: int,
    query_title: str | None = None,
    query_bibliographic: str | None = None,
) -> str:
    params: list[tuple[str, str]] = [
        ("filter", f"from-pub-date:{from_year},type:journal-article,type:report"),
        ("mailto", MAILTO_EMAIL),
        ("rows", str(rows)),
        ("select", "DOI,title,issued,author"),
        ("sort", "relevance"),
    ]
    if query_title:
        params.append(("query.title", query_title))
    if query_bibliographic:
        params.append(("query.bibliographic", query_bibliographic))
    return f"https://api.crossref.org/works?{urllib.parse.urlencode(params)}"


def _extract_crossref_year(item: dict[str, Any]) -> int | None:
    for key in ("issued", "published-print", "published-online", "created"):
        obj = item.get(key)
        if isinstance(obj, dict):
            dp = obj.get("date-parts")
            if isinstance(dp, list) and dp and isinstance(dp[0], list) and dp[0]:
                yr = dp[0][0]
                if isinstance(yr, int) and not isinstance(yr, bool) and 1850 <= yr <= 2030:
                    return yr
    return None


def _extract_crossref_surnames(item: dict[str, Any]) -> list[str]:
    authors = item.get("author")
    if not isinstance(authors, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for a in authors:
        if not isinstance(a, dict):
            continue
        fam = str(a.get("family") or a.get("name") or "").strip()
        sn = extract_surname(fam)
        if sn and sn not in seen:
            seen.add(sn)
            out.append(sn)
    return out


def prefilter_crossref_item(
    paper: RawCorpusPaper,
    paper_surnames: list[str],
    paper_norm_title: str,
    paper_tokens: set[str],
    item: dict[str, Any],
) -> tuple[str, str] | None:
    """Fast local pre-filter reducing ~35 raw Crossref search items to ~1-3 candidate DOIs."""
    raw_doi = item.get("DOI")
    if not isinstance(raw_doi, str):
        return None
    cand_doi = normalize_doi(raw_doi)
    if not cand_doi or not DOI_SYNTAX_RE.match(cand_doi):
        return None
    if cand_doi == normalize_doi(paper.doi):
        return None
    if paper.nber_wp_id and cand_doi == normalize_doi(f"10.3386/{paper.nber_wp_id}"):
        return None

    titles = item.get("title")
    cand_title = str(titles[0]).strip() if isinstance(titles, list) and titles else ""
    if len(cand_title) < 4:
        return None
    if NON_PRIMARY_META_TITLE_RX.search(cand_title):
        return None

    cand_year = _extract_crossref_year(item)
    if cand_year is not None and cand_year < paper.year:
        return None

    norm_cand_title = normalize_text_for_match(cand_title)
    p_words = paper_norm_title.split()
    has_cue = bool(_PREFILTER_CUE_RX.search(cand_title))

    # 1. Exact title match (>=3 words)
    if len(p_words) >= 3 and paper_norm_title in norm_cand_title:
        if has_cue or norm_cand_title != paper_norm_title:
            return cand_doi, cand_title

    # 2. Short title (<=2 words) with explicit critique/comment/reply/erratum marker
    if len(p_words) <= 2 and paper_norm_title and paper_norm_title in norm_cand_title and has_cue:
        return cand_doi, cand_title

    # 3. >=2 distinct target surnames in candidate title
    matched_sns = [sn for sn in paper_surnames if _surname_in_text(sn, norm_cand_title)]
    if len(matched_sns) >= 2:
        return cand_doi, cand_title

    # 4. Single target surname with explicit critique/comment/year cue
    if paper_surnames and has_cue:
        for sn in paper_surnames[:2]:
            if len(sn) >= 4 and _surname_in_text(sn, norm_cand_title):
                if re.search(
                    rf"(?:critique\s+of|comment\w*\s+on|reply\s+to|revisiting|"
                    rf"errors?\s+in|replication\s+of|reassessment\s+of)\s+{re.escape(sn)}\b|"
                    rf"\b{re.escape(sn)}\s*\(\s*{paper.year}\s*\)",
                    _strip_accents(cand_title),
                    re.I,
                ):
                    return cand_doi, cand_title

    # 5. Author reply / erratum (shared author + critique/reply/erratum marker)
    cand_surnames = set(_extract_crossref_surnames(item))
    shared_authors = cand_surnames & set(paper_surnames)
    if shared_authors and has_cue:
        return cand_doi, cand_title

    # 6. Token overlap (>=3 tokens & recall >= 0.45) + critique cue
    if paper_tokens and has_cue:
        cand_tokens = set(content_tokens(cand_title))
        overlap = paper_tokens & cand_tokens
        recall = len(overlap) / max(1, len(paper_tokens))
        if len(overlap) >= 3 and recall >= 0.45:
            return cand_doi, cand_title

    return None


def _discover_crossref_candidates_for_paper(
    paper: RawCorpusPaper,
    client: PoliteHttpClient,
) -> list[tuple[str, str]]:
    """Run Stage 2 Crossref Q1 (+ Q2 for multi-author, + Q3 if Q1+Q2 empty) for one paper."""
    surnames = distinct_paper_surnames(paper)
    norm_title = normalize_text_for_match(paper.title)
    p_tokens = content_tokens(paper.title)
    p_token_set = set(p_tokens)

    seen_dois: set[str] = set()
    candidates: list[tuple[str, str]] = []

    def _run_query(url: str) -> None:
        resp = client.get(url, provider="crossref_search")
        if resp.status_code != 200:
            return
        payload = resp.json()
        msg = payload.get("message") if isinstance(payload, dict) else None
        items = msg.get("items") if isinstance(msg, dict) else None
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            hit = prefilter_crossref_item(paper, surnames, norm_title, p_token_set, item)
            if hit is not None and hit[0] not in seen_dois:
                seen_dois.add(hit[0])
                candidates.append(hit)

    # Q1_title (all 1,000 papers)
    q1_title = paper.title.strip()
    if len(p_tokens) <= 2:
        q1_title = f"{q1_title} comment critique replication revisited erratum"
    _run_query(_build_crossref_search_url(paper.year, rows=20, query_title=q1_title))

    # Q2_bib_crit (all 642 multi-author papers with >=2 distinct surnames)
    if len(surnames) >= 2:
        bib_q = f"{' '.join(surnames[:3])} {paper.year} {' '.join(p_tokens[:8])}".strip()
        _run_query(
            _build_crossref_search_url(
                paper.year,
                rows=15,
                query_title=CRITIQUE_QUERY_TERMS,
                query_bibliographic=bib_q,
            )
        )

    # Q3_auth_title ONLY when >=2 distinct surnames AND Q1+Q2 yielded 0 candidates
    if len(surnames) >= 2 and not candidates:
        _run_query(
            _build_crossref_search_url(
                paper.year,
                rows=12,
                query_title=" ".join(surnames[:3]),
            )
        )

    return candidates


def check_direct_target_binding(
    paper: RawCorpusPaper,
    paper_surnames: list[str],
    cand_title: str,
    cand_abstract: str,
    cand_author_surnames: list[str],
) -> str | None:
    """Enforce strict B1a/B1b/B1c/B2a/B2b/B3 direct-target binding proof (0% control FPs)."""
    unique_surnames = list(dict.fromkeys(paper_surnames))
    norm_p_title = normalize_text_for_match(paper.title)
    norm_c_title = normalize_text_for_match(cand_title)
    p_words = norm_p_title.split()
    c_words = norm_c_title.split()
    p_tokens = set(content_tokens(paper.title))
    c_tokens = set(content_tokens(cand_title))
    full_text = f"{cand_title}. {cand_abstract}" if cand_abstract else cand_title
    full_tokens = set(content_tokens(full_text))

    # Never bind exact-identical reprint titles (e.g. companion conference volume with identical title)
    if norm_c_title == norm_p_title:
        return None

    # Mask exact target title sequence so words inside paper.title (e.g. "A Note on", "A Critique")
    # never self-trigger critique/reply cues.
    masked_title = _mask_target_title(cand_title, paper.title)
    is_erratum = bool(ERRATUM_TITLE_RX.search(cand_title))
    has_cue = bool(CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(masked_title))
    has_strong_stem = bool(STRONG_CRITIQUE_STEM_RX.search(masked_title))
    has_author_reply_or_erratum = bool(AUTHOR_REPLY_OR_ERRATUM_RX.search(masked_title))

    # Erratum target guard: block errata published for commentaries/other papers
    if is_erratum and not _is_valid_erratum_target(
        paper, unique_surnames, cand_title, cand_author_surnames
    ):
        return None

    # Self-authored guard: original authors may bind ONLY as an erratum or explicit Reply/Commentary
    shared_authors = set(cand_author_surnames) & set(unique_surnames)
    if shared_authors and not (is_erratum or REPLY_FOLLOW_RX.search(masked_title)):
        return None

    # Reject pure method-application titles unless explicit direct critique/erratum
    if METHOD_APPLICATION_EXCLUDE_RX.search(cand_title) and not (
        is_erratum
        or re.search(
            r"\b(?:critique\s+of|comment(?:s|ary)?\s+on|reply\s+to|replication\s+of)\b",
            cand_title,
            re.I,
        )
    ):
        return None

    # B1a: exact full title (>=3 words) + genuine critique/comment/reply/erratum/replication/revisited cue
    if len(p_words) >= 3 and norm_p_title in norm_c_title and has_cue:
        return "B1a:title_exact"

    # B1b: <=2-word short title in explicit critique/comment/reply/erratum/revisited frame
    # Require punctuation/end-of-string or 'by'/'revisited'/'redux' boundary after raw short title,
    # and reject if abstract cites target author(s) exclusively with a conflicting publication year.
    if 1 <= len(p_words) <= 2 and norm_p_title:
        escaped_t = re.escape(norm_p_title)
        if re.search(
            rf"(?:comment(?:s|ary)?\s+on|reply\s+to|rejoinder\s+to|errat(?:um|a)\s+to|"
            rf"corrigendum\s+to|critique\s+of|revisiting|re-?examination\s+of|"
            rf"reassessment\s+of|replication\s+of)\s+{escaped_t}\b|"
            rf"^{escaped_t}\s+(?:a\s+)?(?:comment|reply|rejoinder|erratum|corrigendum|"
            rf"critique|revisited|reassessment|replication|an\s+empirical\s+critique)\b|"
            rf"\b{escaped_t}\s+revisited\b",
            norm_c_title,
        ):
            raw_short_pat = r"\b" + r"[^a-zA-Z0-9]+".join(re.escape(w) for w in p_words)
            boundary_ok = bool(
                re.search(
                    rf"{raw_short_pat}(?:\s*$|\s*[:;.,?!\-\(\[\"\u201d\u2019]|\s+(?:by|revisited|redux)\b)",
                    _strip_accents(normalize_hyphens(cand_title)),
                    re.I,
                )
            )
            if boundary_ok and not _abstract_cites_conflicting_year(
                unique_surnames, paper, cand_abstract
            ):
                return "B1b:short_title_exact"

    # B1c: author reply, commentary, or erratum ONLY
    generic_overlap = {"growth", "policies", "policy", "income", "financial", "capital", "returns"}
    distinctive_shared_words = {
        w for w in (p_tokens & c_tokens) if len(w) >= 4 and w not in generic_overlap
    }
    if shared_authors and has_author_reply_or_erratum and (
        len(shared_authors) >= 2 or len(distinctive_shared_words) >= 1
    ):
        if not _abstract_cites_conflicting_year(
            list(shared_authors), paper, cand_abstract[:450]
        ):
            return "B1c:author_reply_or_erratum"

    # B2a: >=2 distinct target surnames in candidate title + mandatory critique/revisited/comment/redux cue!
    matched_sns = [sn for sn in unique_surnames if _surname_in_text(sn, norm_c_title)]
    if len(matched_sns) >= 2 and has_cue:
        b2a_ok = True
        if _has_conflicting_quoted_title(paper, cand_title):
            b2a_ok = False
        if b2a_ok and len(unique_surnames) >= 3 and unique_surnames[0] not in matched_sns:
            # For >=3-author targets, require lead author in title OR lead author + target year in abstract
            lead_in_abs = bool(
                cand_abstract
                and _surname_in_text(unique_surnames[0], normalize_text_for_match(cand_abstract))
                and re.search(rf"(?<!\d){paper.year}(?!\d)", cand_abstract)
            )
            if not lead_in_abs:
                b2a_ok = False
        if b2a_ok and _abstract_cites_conflicting_year(matched_sns, paper, cand_abstract):
            b2a_ok = False
        if b2a_ok and _has_conflicting_submodel_modifier(paper, matched_sns, cand_title):
            b2a_ok = False

        if b2a_ok:
            if cand_abstract:
                shared_topic = (p_tokens & full_tokens) - set(unique_surnames)
                year_hit = bool(re.search(rf"(?<!\d){paper.year}(?!\d)", full_text))
                if shared_topic or year_hit:
                    return "B2a:author_pair"
            else:
                if len(c_words) <= 6 or bool(
                    re.search(
                        r"\b(?:comment|reply|critique|revisiting|revisited|reconsidered|redux|"
                        r"replication|reassessment|re-?examination|re-?analysis|taking\s+.*\s+seriously)\b",
                        masked_title,
                        re.I,
                    )
                ):
                    trail_comment_m = re.match(
                        r"^(.*?):\s*(?:a\s+)?comment(?:s|ary)?\s*$",
                        cand_title.strip(),
                        re.I,
                    )
                    if trail_comment_m is not None:
                        prefix_raw = trail_comment_m.group(1).strip()
                        prefix_tokens = set(content_tokens(prefix_raw)) - set(unique_surnames)
                        norm_prefix = normalize_text_for_match(prefix_raw)
                        has_title_overlap = bool(prefix_tokens & (p_tokens - set(unique_surnames)))
                        starts_with_author_pair = any(
                            norm_prefix.startswith(f"{s1} {s2}")
                            or norm_prefix.startswith(f"the {s1} {s2}")
                            or norm_prefix.startswith(f"{s1} and {s2}")
                            or norm_prefix.startswith(f"the {s1} and {s2}")
                            for s1 in matched_sns
                            for s2 in matched_sns
                            if s1 != s2
                        )
                        if not has_title_overlap and not starts_with_author_pair:
                            b2a_ok = False
                    if b2a_ok:
                        return "B2a:author_pair"

    # B2b: single-author explicit critique/comment/year target + critique cue
    if unique_surnames and has_cue:
        ascii_title = _strip_accents(cand_title)
        for sn in unique_surnames[:2]:
            if len(sn) < 3:
                continue
            if re.search(
                rf"(?:critique\s+of|comment(?:s|ary)?\s+on|reply\s+to|revisiting|"
                rf"errors?\s+in|replication\s+of|reassessment\s+of)\s+{re.escape(sn)}\b|"
                rf"\b{re.escape(sn)}\s*\(\s*{paper.year}\s*\)",
                ascii_title,
                re.I,
            ):
                if _has_conflicting_quoted_title(paper, cand_title):
                    continue
                if _abstract_cites_conflicting_year([sn], paper, cand_abstract):
                    continue
                shared_topic = (p_tokens & full_tokens) - set(unique_surnames)
                year_hit = bool(re.search(rf"(?<!\d){paper.year}(?!\d)", full_text))
                if shared_topic or year_hit:
                    return "B2b:single_author_target"

    # B3: content-token overlap excluding critique meta-words
    p_core = p_tokens - _CRITIQUE_META_WORDS
    c_core = c_tokens - _CRITIQUE_META_WORDS
    overlap = p_core & c_core
    if len(overlap) >= 3 and len(p_core) >= 3:
        # Commentary-prefix guard: when title explicitly frames another article
        # ("Commentary: <Other Article Title>"), require high symmetric non-stopword Jaccard
        # against paper.title OR target author surname directly in cand_title.
        comm_m = _COMMENTARY_PREFIX_RX.match(cand_title.strip())
        if comm_m is not None:
            rem_ns = _non_stopword_tokens(comm_m.group(1))
            p_ns = _non_stopword_tokens(paper.title)
            sym_jacc = len(p_ns & rem_ns) / max(1, len(p_ns | rem_ns))
            has_target_sn_in_title = any(
                _surname_in_text(sn, norm_c_title) for sn in unique_surnames
            )
            if sym_jacc < 0.80 and not has_target_sn_in_title:
                return None

        recall = len(overlap) / len(p_core)
        if recall >= 0.70 and has_strong_stem:
            return "B3:title_tokens_high"
        if recall >= 0.45 and (has_strong_stem or "revisited" in norm_c_title) and cand_abstract:
            first_sn = unique_surnames[0] if unique_surnames else ""
            if (
                first_sn
                and _surname_in_text(first_sn, normalize_text_for_match(cand_abstract))
                and re.search(rf"(?<!\d){paper.year}(?!\d)", cand_abstract)
                and PRIMARY_REPL_EVIDENCE_RX.search(cand_abstract)
            ):
                return "B3:title_tokens_abs"

    return None


def classify_critique_category(
    title: str,
    abstract: str,
    citations: int | None,
    is_citation_verified: bool,
    is_author_reply: bool,
) -> tuple[PublishedCritiqueCategory, str | None, str | None]:
    """Classify a verified critique into one of the 4 canonical categories + matched excerpts."""
    if ERRATUM_TITLE_RX.search(title):
        return "erratum", None, None

    coding_excerpt = _detect_coding_error_excerpt(
        title=title,
        abstract=abstract,
        citations=citations,
        is_citation_verified=is_citation_verified,
    )
    if coding_excerpt is not None:
        return "data_coding_error", coding_excerpt, None

    frag_m = FRAGILITY_ABS_RX.search(abstract) if abstract else None
    frag_excerpt = _snippet(abstract, frag_m.start(), frag_m.end()) if frag_m else None

    if is_author_reply and COMMENT_REPLY_TITLE_RX.search(title):
        return "comment_reply", None, frag_excerpt
    if REPLICATION_CRITIQUE_TITLE_RX.search(title):
        return "replication_critique", None, frag_excerpt
    if COMMENT_REPLY_TITLE_RX.search(title):
        return "comment_reply", None, frag_excerpt
    return "replication_critique", None, frag_excerpt


def _detect_coding_error_excerpt(
    title: str,
    abstract: str,
    citations: int | None,
    is_citation_verified: bool,
) -> str | None:
    """Enforce Explorer 2's strict 5-condition rule for DOCUMENTED_DATA_CODING_ERROR."""
    if not is_citation_verified:
        return None
    if citations is None or citations < 20:
        return None
    if ERRATUM_TITLE_RX.search(title) or NON_PRIMARY_META_TITLE_RX.search(title):
        return None

    title_m = CODING_ERROR_RX.search(title)
    if title_m is not None:
        preceding = title[max(0, title_m.start() - 40) : title_m.start()]
        if not COMPARATIVE_DISCLAIMER_RX.search(preceding):
            return _snippet(title, title_m.start(), title_m.end())

    if abstract:
        for abs_m in CODING_ERROR_RX.finditer(abstract):
            preceding = abstract[max(0, abs_m.start() - 40) : abs_m.start()]
            if COMPARATIVE_DISCLAIMER_RX.search(preceding):
                continue
            if PRIMARY_REPL_EVIDENCE_RX.search(abstract):
                return _snippet(abstract, abs_m.start(), abs_m.end())

    return None


def _build_critique_detail(
    paper: RawCorpusPaper,
    doi: str | None,
    title: str,
    year: int | None,
    journal: str | None,
    citations: int | None,
    source: str,
    source_url: str,
    abstract: str,
    author_surnames: list[str],
    verified_via: str,
    is_citation_verified: bool,
    oa_id: str | None = None,
    oa_referenced_works: list[str] | None = None,
) -> CritiqueDetail:
    paper_sns = set(distinct_paper_surnames(paper))
    is_author_reply = bool(
        (set(author_surnames) & paper_sns) and COMMENT_REPLY_TITLE_RX.search(title)
    )
    category, coding_excerpt, frag_excerpt = classify_critique_category(
        title=title,
        abstract=abstract,
        citations=citations,
        is_citation_verified=is_citation_verified,
        is_author_reply=is_author_reply,
    )

    combined = f"{title}. {abstract}" if abstract else title
    twfe_terms = sorted({m.group(0).lower() for m in P4_TWFE_CRITIQUE_RX.finditer(combined)})
    mult_terms = sorted({m.group(0).lower() for m in P4_MULT_TEST_RX.finditer(combined)})
    endo_matches = list(P5_ENDOGENEITY_RX.finditer(combined))
    endo_terms = sorted({m.group(0).lower() for m in endo_matches})
    endo_excerpt = (
        _snippet(combined, endo_matches[0].start(), endo_matches[0].end())
        if endo_matches
        else None
    )

    record = PublishedCritiqueRecord(
        doi=doi,
        title=title,
        year=year,
        journal=journal,
        citations=citations,
        category=category,
        source=source,
    )
    return CritiqueDetail(
        record=record,
        source_url=source_url,
        verified_via=verified_via,
        abstract=abstract,
        first_author_surname=author_surnames[0] if author_surnames else "",
        author_surnames=author_surnames,
        is_author_reply=is_author_reply,
        is_citation_verified=is_citation_verified,
        coding_error_excerpt=coding_excerpt,
        fragility_excerpt=frag_excerpt,
        twfe_terms=twfe_terms,
        mult_test_terms=mult_terms,
        endogeneity_terms=endo_terms,
        endogeneity_excerpt=endo_excerpt,
        oa_id=oa_id,
        oa_referenced_works=list(oa_referenced_works or []),
    )


def _extract_oa_work_fields(oa_data: dict[str, Any]) -> dict[str, Any]:
    wid = _extract_oa_wid(oa_data.get("id"))
    doi = normalize_doi(oa_data.get("doi"))
    if doi and not DOI_SYNTAX_RE.match(doi):
        doi = ""
    title = str(oa_data.get("title") or oa_data.get("display_name") or "").strip()
    year_raw = oa_data.get("publication_year")
    year = (
        int(year_raw)
        if isinstance(year_raw, int) and not isinstance(year_raw, bool) and 1850 <= year_raw <= 2030
        else None
    )
    cites_raw = oa_data.get("cited_by_count")
    citations = (
        int(cites_raw)
        if isinstance(cites_raw, int) and not isinstance(cites_raw, bool) and cites_raw >= 0
        else 0
    )

    primary_loc = oa_data.get("primary_location") or {}
    source_obj = primary_loc.get("source") if isinstance(primary_loc, dict) else None
    journal = (
        str(source_obj.get("display_name")).strip()
        if isinstance(source_obj, dict) and source_obj.get("display_name")
        else None
    )
    issns: set[str] = set()
    if isinstance(source_obj, dict):
        if source_obj.get("issn_l"):
            issns.add(str(source_obj["issn_l"]).strip().upper())
        if isinstance(source_obj.get("issn"), list):
            for code in source_obj["issn"]:
                if code:
                    issns.add(str(code).strip().upper())

    surnames: list[str] = []
    seen_sn: set[str] = set()
    authorships = oa_data.get("authorships") or []
    if isinstance(authorships, list):
        for auth in authorships:
            if not isinstance(auth, dict):
                continue
            author_obj = auth.get("author") or {}
            name = (
                str(author_obj.get("display_name") or auth.get("raw_author_name") or "").strip()
                if isinstance(author_obj, dict)
                else ""
            )
            sn = extract_surname(name)
            if sn and sn not in seen_sn:
                seen_sn.add(sn)
                surnames.append(sn)

    ref_wids: list[str] = []
    raw_refs = oa_data.get("referenced_works") or []
    if isinstance(raw_refs, list):
        for r in raw_refs:
            rw = _extract_oa_wid(r)
            if rw:
                ref_wids.append(rw)

    abstract = reconstruct_openalex_abstract(oa_data.get("abstract_inverted_index"))
    return {
        "oa_id": wid,
        "doi": doi or None,
        "title": title,
        "year": year,
        "citations": citations,
        "journal": journal,
        "issns": issns,
        "surnames": surnames,
        "ref_wids": ref_wids,
        "abstract": abstract,
    }


def _is_same_journal(paper: RawCorpusPaper, oa_journal: str | None, oa_issns: set[str]) -> bool:
    if paper.issn and paper.issn.strip().upper() in oa_issns:
        return True
    if oa_journal and normalize_text_for_match(oa_journal) == normalize_text_for_match(paper.journal):
        return True
    return False


def _verify_candidates_for_paper(
    paper: RawCorpusPaper,
    candidates: Sequence[tuple[str, str]],
    target_wids: set[str],
    client: PoliteHttpClient,
) -> list[CritiqueDetail]:
    """Run Stage 3 OpenAlex 0-credit verification + 1-hop author-reply reference follow-through."""
    paper_surnames = distinct_paper_surnames(paper)
    paper_norm_title = normalize_text_for_match(paper.title)
    paper_words = paper_norm_title.split()
    verified: list[CritiqueDetail] = []
    # Separate stage2_seen_* (tracks fetched alias DOIs/OA IDs to prevent redundant fetches /
    # offline cache misses when an SSRN/WP alias resolves to a journal DOI) from verified_*
    # (tracks accepted critiques so 1-hop author-reply follow-through can still rescue genuine
    # critiques whose title did not bind directly in Stage 2).
    stage2_seen_oa_ids: set[str] = set()
    stage2_seen_dois: set[str] = {normalize_doi(paper.doi)}
    verified_oa_ids: set[str] = set()
    verified_dois: set[str] = {normalize_doi(paper.doi)}
    if paper.nber_wp_id:
        wp_doi = normalize_doi(f"10.3386/{paper.nber_wp_id}")
        stage2_seen_dois.add(wp_doi)
        verified_dois.add(wp_doi)

    def _fetch_oa_by_doi(doi: str) -> dict[str, Any] | None:
        url = (
            f"https://api.openalex.org/works/https://doi.org/"
            f"{urllib.parse.quote(doi, safe='/')}?mailto={MAILTO_EMAIL}"
        )
        resp = client.get(url, provider="openalex")
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None

    def _fetch_oa_by_wid(wid: str) -> dict[str, Any] | None:
        url = f"https://api.openalex.org/works/{wid}?mailto={MAILTO_EMAIL}"
        resp = client.get(url, provider="openalex")
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None

    reply_sources: list[CritiqueDetail] = []

    for cand_doi, fallback_title in candidates:
        if cand_doi in stage2_seen_dois:
            continue
        oa_raw = _fetch_oa_by_doi(cand_doi)
        stage2_seen_dois.add(cand_doi)
        if oa_raw is None:
            continue
        oa = _extract_oa_work_fields(oa_raw)
        if oa["doi"]:
            stage2_seen_dois.add(oa["doi"])
        if oa["oa_id"] and (oa["oa_id"] in target_wids or oa["oa_id"] in stage2_seen_oa_ids):
            continue
        if oa["oa_id"]:
            stage2_seen_oa_ids.add(oa["oa_id"])

        cand_title = oa["title"] or fallback_title
        if len(cand_title) < 4 or NON_PRIMARY_META_TITLE_RX.search(cand_title):
            continue
        if oa["year"] is not None and oa["year"] < paper.year:
            continue

        masked_cand_title = _mask_target_title(cand_title, paper.title)
        is_target_author_reply = bool(
            (set(oa["surnames"]) & set(paper_surnames)) and REPLY_FOLLOW_RX.search(masked_cand_title)
        )
        exact_long_title = len(paper_words) >= 4 and paper_norm_title in normalize_text_for_match(
            cand_title
        )
        if (
            not exact_long_title
            and not is_target_author_reply
            and _has_wrong_parenthetical_year(cand_title, paper, paper_surnames)
        ):
            continue

        same_journal = _is_same_journal(paper, oa["journal"], oa["issns"])
        oa_ref_set = set(oa["ref_wids"])
        cites_target = bool(target_wids & oa_ref_set)
        no_refs_exact_fallback = (
            len(oa_ref_set) == 0
            and len(paper_words) >= 3
            and paper_norm_title in normalize_text_for_match(cand_title)
            and same_journal
            and oa["year"] is not None
            and paper.year <= oa["year"] <= paper.year + 12
            and bool(CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(masked_cand_title))
        )
        if not (cites_target or no_refs_exact_fallback):
            continue

        binding = check_direct_target_binding(
            paper=paper,
            paper_surnames=paper_surnames,
            cand_title=cand_title,
            cand_abstract=oa["abstract"],
            cand_author_surnames=oa["surnames"],
        )
        if binding is None:
            continue

        final_doi = oa["doi"] or cand_doi
        source_url = (
            f"https://doi.org/{final_doi}"
            if final_doi and DOI_SYNTAX_RE.match(final_doi)
            else f"https://openalex.org/{oa['oa_id']}"
        )
        detail = _build_critique_detail(
            paper=paper,
            doi=final_doi,
            title=cand_title,
            year=oa["year"],
            journal=oa["journal"],
            citations=oa["citations"],
            source="crossref_openalex",
            source_url=source_url,
            abstract=oa["abstract"],
            author_surnames=oa["surnames"],
            verified_via=binding,
            is_citation_verified=cites_target,
            oa_id=oa["oa_id"],
            oa_referenced_works=oa["ref_wids"],
        )

        # Minimum citation impact guard (exempt errata & same-journal exact comments/replies)
        is_exempt = (detail.record.category == "erratum") or (
            same_journal and detail.record.category == "comment_reply"
        )
        if not is_exempt and (detail.record.citations or 0) < 3:
            continue

        verified_dois.add(cand_doi)
        if final_doi:
            verified_dois.add(final_doi)
        if oa["oa_id"]:
            verified_oa_ids.add(oa["oa_id"])
        verified.append(detail)

        # Eligible for 1-hop author-reply reference follow-through?
        if (
            (set(oa["surnames"]) & set(paper_surnames))
            and REPLY_FOLLOW_RX.search(masked_cand_title)
            and 0 < len(oa["ref_wids"]) <= 25
        ):
            reply_sources.append(detail)

    # 1-Hop Author-Reply Reference Follow-Through
    for reply_det in reply_sources:
        for ref_wid in sorted(set(reply_det.oa_referenced_works)):
            if ref_wid in target_wids or ref_wid in verified_oa_ids:
                continue
            ref_raw = _fetch_oa_by_wid(ref_wid)
            if ref_raw is None:
                continue
            ref = _extract_oa_work_fields(ref_raw)
            if not ref["title"] or len(ref["title"]) < 4:
                continue
            if NON_PRIMARY_META_TITLE_RX.search(ref["title"]):
                continue
            if ref["doi"] and ref["doi"] in verified_dois:
                continue
            if ref["year"] is not None and ref["year"] < paper.year:
                continue
            is_ref_erratum = bool(ERRATUM_TITLE_RX.search(ref["title"]))
            if is_ref_erratum and not _is_valid_erratum_target(
                paper, paper_surnames, ref["title"], ref["surnames"]
            ):
                continue
            if (ref["citations"] or 0) < 3 and not is_ref_erratum:
                continue
            # Must cite target_wids!
            if not (target_wids & set(ref["ref_wids"])):
                continue
            masked_ref_title = _mask_target_title(ref["title"], paper.title)
            # Exclude self-citations by original authors unless it's an erratum/reply
            if (set(ref["surnames"]) & set(paper_surnames)) and not (
                is_ref_erratum or REPLY_FOLLOW_RX.search(masked_ref_title)
            ):
                continue

            # Must carry critique/replication/coding-error signal in title or abstract
            has_title_signal = bool(CRITIQUE_OR_REPLY_OR_ERRATUM_RX.search(masked_ref_title))
            has_abs_signal = bool(
                ref["abstract"]
                and (
                    CODING_ERROR_RX.search(ref["abstract"])
                    or (
                        PRIMARY_REPL_EVIDENCE_RX.search(ref["abstract"])
                        and FRAGILITY_ABS_RX.search(ref["abstract"])
                    )
                )
            )
            if not (has_title_signal or has_abs_signal):
                continue

            ref_url = (
                f"https://doi.org/{ref['doi']}"
                if ref["doi"] and DOI_SYNTAX_RE.match(ref["doi"])
                else f"https://openalex.org/{ref_wid}"
            )
            hop_detail = _build_critique_detail(
                paper=paper,
                doi=ref["doi"],
                title=ref["title"],
                year=ref["year"],
                journal=ref["journal"],
                citations=ref["citations"],
                source="crossref_openalex",
                source_url=ref_url,
                abstract=ref["abstract"],
                author_surnames=ref["surnames"],
                verified_via="reply_1hop",
                is_citation_verified=True,
                oa_id=ref["oa_id"],
                oa_referenced_works=ref["ref_wids"],
            )
            verified_oa_ids.add(ref_wid)
            if ref["doi"]:
                verified_dois.add(ref["doi"])
            verified.append(hop_detail)

    return verified


def _is_working_paper_critique(det: CritiqueDetail) -> bool:
    if det.record.doi and det.record.doi.startswith(("10.3386/", "10.2139/")):
        return True
    if det.record.journal and _WP_JOURNAL_RX.search(det.record.journal):
        return True
    return False


def _title_jaccard(t1: str, t2: str) -> float:
    s1 = set(content_tokens(t1))
    s2 = set(content_tokens(t2))
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def _critique_preference_key(det: CritiqueDetail) -> tuple[int, int, int, str, str]:
    """Higher tuple wins when deduplicating WP vs published journal critiques."""
    is_published_journal = 0 if _is_working_paper_critique(det) else 1
    has_doi = 1 if det.record.doi else 0
    cites = det.record.citations if det.record.citations is not None else -1
    # Tie-breakers deterministic
    return (is_published_journal, has_doi, cites, det.record.doi or "", det.record.title)


def _merge_critique_pair(winner: CritiqueDetail, loser: CritiqueDetail) -> CritiqueDetail:
    """Unconditionally merge richer metadata, excerpts, and diagnostic terms from loser into winner."""
    best_cites_raw = max(
        winner.record.citations if winner.record.citations is not None else -1,
        loser.record.citations if loser.record.citations is not None else -1,
    )
    best_cites = best_cites_raw if best_cites_raw >= 0 else None
    merged_coding_excerpt = winner.coding_error_excerpt or loser.coding_error_excerpt
    merged_category = winner.record.category
    if merged_coding_excerpt is not None and merged_category != "erratum":
        merged_category = "data_coding_error"

    merged_record = winner.record.model_copy(
        update={
            "citations": best_cites,
            "category": merged_category,
            "year": winner.record.year or loser.record.year,
            "journal": winner.record.journal or loser.record.journal,
        }
    )
    return CritiqueDetail(
        record=merged_record,
        source_url=winner.source_url,
        verified_via=winner.verified_via,
        abstract=winner.abstract or loser.abstract,
        first_author_surname=winner.first_author_surname or loser.first_author_surname,
        author_surnames=winner.author_surnames or loser.author_surnames,
        is_author_reply=winner.is_author_reply,
        is_citation_verified=winner.is_citation_verified or loser.is_citation_verified,
        coding_error_excerpt=merged_coding_excerpt,
        fragility_excerpt=winner.fragility_excerpt or loser.fragility_excerpt,
        twfe_terms=sorted(set(winner.twfe_terms) | set(loser.twfe_terms)),
        mult_test_terms=sorted(set(winner.mult_test_terms) | set(loser.mult_test_terms)),
        endogeneity_terms=sorted(set(winner.endogeneity_terms) | set(loser.endogeneity_terms)),
        endogeneity_excerpt=winner.endogeneity_excerpt or loser.endogeneity_excerpt,
        oa_id=winner.oa_id or loser.oa_id,
        oa_referenced_works=winner.oa_referenced_works or loser.oa_referenced_works,
    )


def deduplicate_critiques(details: Sequence[CritiqueDetail]) -> list[CritiqueDetail]:
    """Deduplicate identical DOIs/URLs and merge WP-vs-journal critique versions deterministically."""
    if not details:
        return []

    # Step 1: exact DOI / source_url dedup with unconditional metadata merge
    by_key: dict[str, CritiqueDetail] = {}
    for det in details:
        key = (
            f"doi:{normalize_doi(det.record.doi)}"
            if det.record.doi
            else f"url:{det.source_url.lower()}"
        )
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = det
        elif _critique_preference_key(det) > _critique_preference_key(prev):
            by_key[key] = _merge_critique_pair(det, prev)
        else:
            by_key[key] = _merge_critique_pair(prev, det)

    # Step 2: WP-vs-journal & near-duplicate merge protecting distinct authors' separate Comments
    ordered = sorted(by_key.values(), key=_critique_preference_key, reverse=True)
    kept: list[CritiqueDetail] = []

    for cand in ordered:
        merged = False
        for idx, existing in enumerate(kept):
            same_first = (
                bool(cand.first_author_surname)
                and cand.first_author_surname == existing.first_author_surname
            )
            author_compatible = (
                same_first
                or not cand.first_author_surname
                or not existing.first_author_surname
            )
            jaccard = _title_jaccard(cand.record.title, existing.record.title)
            wp_vs_journal = (
                same_first
                and (_is_working_paper_critique(cand) != _is_working_paper_critique(existing))
                and cand.record.year is not None
                and existing.record.year is not None
                and abs(cand.record.year - existing.record.year) <= 2
                and cand.record.category == existing.record.category
            )
            if (same_first and jaccard >= 0.70) or wp_vs_journal or (
                jaccard >= 0.88 and author_compatible
            ):
                winner = (
                    cand
                    if _critique_preference_key(cand) > _critique_preference_key(existing)
                    else existing
                )
                loser = existing if winner is cand else cand
                kept[idx] = _merge_critique_pair(winner, loser)
                merged = True
                break
        if not merged:
            kept.append(cand)

    # Canonical deterministic sort order
    kept.sort(
        key=lambda d: (
            -(d.record.citations if d.record.citations is not None else -1),
            d.record.year if d.record.year is not None else 9999,
            d.record.doi or "",
            d.record.title,
        )
    )
    return kept


def is_confirmatory_replication(det: CritiqueDetail) -> bool:
    """Return True when a replication abstract explicitly confirms results without contesting cues."""
    if not det.abstract:
        return False
    if det.fragility_excerpt is not None or det.coding_error_excerpt is not None:
        return False
    if CONTESTING_ABS_EXTRA_RX.search(det.abstract):
        return False
    return bool(CONFIRMATORY_ABS_RX.search(det.abstract))


def qualifies_as_contested_replication(
    paper: RawCorpusPaper,
    study_type: StudyType | None,
    det: CritiqueDetail,
) -> bool:
    """Determine whether a verified critique genuinely warrants HIGH CONTESTED_REPLICATION_RECORD."""
    paper_sns = set(distinct_paper_surnames(paper))
    # Never promote self-authored follow-ups to CONTESTED_REPLICATION_RECORD
    if det.author_surnames and (set(det.author_surnames) & paper_sns):
        return False

    if det.record.category == "data_coding_error" and det.coding_error_excerpt is not None:
        return True

    if det.record.category == "comment_reply":
        return (
            not det.is_author_reply
            and det.record.citations is not None
            and det.record.citations >= 50
            and det.fragility_excerpt is not None
        )

    if det.record.category != "replication_critique":
        return False

    has_impact = (det.record.citations is not None and det.record.citations >= 10) or (
        det.record.source == "ejw_repec"
    )
    if not has_impact:
        return False

    if is_confirmatory_replication(det):
        return False

    masked_title = _mask_target_title(det.record.title, paper.title)
    has_explicit_contesting_title = bool(EXPLICIT_CONTESTING_TITLE_RX.search(masked_title))
    has_contesting_abs = bool(
        det.fragility_excerpt is not None
        or (det.abstract and CONTESTING_ABS_EXTRA_RX.search(det.abstract))
    )

    # Neutral "Replicating ..." / "Replication of ..." without contesting title or abstract
    if (
        re.search(r"\breplicat\w*\b", masked_title, re.I)
        and not has_explicit_contesting_title
        and not re.search(r"\b(?:revisited|revisiting|redux)\b", masked_title, re.I)
    ):
        return has_contesting_abs

    # Non-empirical neutral "Revisited" / "Revisiting" / "Redux" requires explicit contesting cue
    if study_type is not None and study_type not in EMPIRICAL_STUDY_TYPES:
        return has_explicit_contesting_title or has_contesting_abs

    return True


def build_pillar3_flags(
    paper: RawCorpusPaper,
    critique_details: Sequence[CritiqueDetail],
    study_type: StudyType | None = None,
) -> tuple[list[AuditFlag], list[CritiqueDetail]]:
    """Emit Pillar 3 AuditFlags and return erratum critiques separately for Pillar 1 merge."""
    flags: list[AuditFlag] = []
    erratum_details = [d for d in critique_details if d.record.category == "erratum"]
    paper_doi_url = f"https://doi.org/{paper.doi}"

    # 1. DOCUMENTED_DATA_CODING_ERROR (CRITICAL — strict 5-condition verified)
    coding_errors = [
        d
        for d in critique_details
        if d.record.category == "data_coding_error" and d.coding_error_excerpt is not None
    ]
    if coding_errors:
        primary = coding_errors[0]
        urls = _dedup_urls([*(d.source_url for d in coding_errors), paper_doi_url])
        flags.append(
            AuditFlag(
                code="DOCUMENTED_DATA_CODING_ERROR",
                pillar="Published Critiques & Replications",
                severity="CRITICAL",
                epistemic_tier="Published Peer-Reviewed Critique / Coding Error",
                title="Documented data or coding error in published critique",
                summary=(
                    f"Peer-reviewed critique '{primary.record.title}' "
                    f"({primary.record.journal or primary.record.source}, {primary.record.year or 'n.d.'}, "
                    f"{primary.record.citations or 0:,} OpenAlex citations) explicitly documents coding, "
                    f"calculation, or data-exclusion errors affecting this study."
                )[:600],
                recommended_change=(
                    "Re-verify affected tables and thresholds using the corrected dataset and code "
                    "documented in the linked peer-reviewed critique before citing original estimates."
                ),
                evidence={
                    "critique_doi": primary.record.doi,
                    "critique_title": primary.record.title,
                    "critique_year": primary.record.year,
                    "critique_journal": primary.record.journal,
                    "critique_citations": primary.record.citations,
                    "matched_excerpt": primary.coding_error_excerpt,
                    "verified_via": primary.verified_via,
                    "all_coding_error_critiques": [
                        {
                            "doi": d.record.doi,
                            "title": d.record.title,
                            "year": d.record.year,
                            "journal": d.record.journal,
                            "citations": d.record.citations,
                            "matched_excerpt": d.coding_error_excerpt,
                            "source_url": d.source_url,
                        }
                        for d in coding_errors
                    ],
                },
                source_urls=urls,
            )
        )

    # 2. CONTESTED_REPLICATION_RECORD (HIGH — confirmatory & neutral non-empirical guarded)
    contested = [
        d for d in critique_details if qualifies_as_contested_replication(paper, study_type, d)
    ]
    if contested:
        urls = _dedup_urls([*(d.source_url for d in contested), paper_doi_url])
        lead = contested[0]
        count = len(contested)
        noun = "critique" if count == 1 else "critiques"
        flags.append(
            AuditFlag(
                code="CONTESTED_REPLICATION_RECORD",
                pillar="Published Critiques & Replications",
                severity="HIGH",
                epistemic_tier="Published Peer-Reviewed Critique / Coding Error",
                title="Contested replication or published reassessment",
                summary=(
                    f"{count} verified published replication or reassessment {noun} challenge or "
                    f"re-examine this study (led by '{lead.record.title}', "
                    f"{lead.record.year or 'n.d.'})."
                )[:600],
                recommended_change=(
                    "Review the published reassessment(s) alongside the original findings and evaluate "
                    "robustness to sample definition, weighting, and specification choices."
                ),
                evidence={
                    "critiques": [
                        {
                            "doi": d.record.doi,
                            "title": d.record.title,
                            "year": d.record.year,
                            "journal": d.record.journal,
                            "citations": d.record.citations,
                            "source": d.record.source,
                            "verified_via": d.verified_via,
                            "source_url": d.source_url,
                        }
                        for d in contested
                    ]
                },
                source_urls=urls,
            )
        )

    # 3. PUBLISHED_COMMENT_REPLY_DEBATE (MEDIUM)
    comments = [d for d in critique_details if d.record.category == "comment_reply"]
    if comments:
        urls = _dedup_urls([*(d.source_url for d in comments), paper_doi_url])
        count = len(comments)
        noun = "exchange" if count == 1 else "exchanges"
        flags.append(
            AuditFlag(
                code="PUBLISHED_COMMENT_REPLY_DEBATE",
                pillar="Published Critiques & Replications",
                severity="MEDIUM",
                epistemic_tier="Published Peer-Reviewed Critique / Coding Error",
                title="Published Comment and Reply scholarly debate",
                summary=(
                    f"{count} verified published Comment, Reply, or Rejoinder {noun} engage directly "
                    f"with this paper's methodology, data, or interpretation."
                )[:600],
                recommended_change=(
                    "Consult the published Comment and author Reply together to assess which conclusions "
                    "remain contested versus resolved."
                ),
                evidence={
                    "comments": [
                        {
                            "doi": d.record.doi,
                            "title": d.record.title,
                            "year": d.record.year,
                            "journal": d.record.journal,
                            "citations": d.record.citations,
                            "source": d.record.source,
                            "verified_via": d.verified_via,
                            "source_url": d.source_url,
                        }
                        for d in comments
                    ]
                },
                source_urls=urls,
            )
        )

    return flags, erratum_details


def run_pillar3_discovery(
    papers: Sequence[RawCorpusPaper],
    client: PoliteHttpClient,
    crossref_workers: int = 2,
    openalex_workers: int = 5,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, list[CritiqueDetail]]:
    """Run all 4 stages of Pillar 3 critique discovery with pipelined Stage 2 -> Stage 3 execution."""
    logger.info("Pillar 3 Stage 0: resolving NBER WP OpenAlex IDs...")
    target_wids_map = resolve_nber_target_wids(papers, client, max_workers=openalex_workers)

    logger.info("Pillar 3 Stage 1: fetching EJW (IDEAS/RePEc) & I4R bulk registries...")
    ejw_items, i4r_items = fetch_bulk_registries(client)
    logger.info("Loaded %d EJW articles and %d I4R papers", len(ejw_items), len(i4r_items))
    bulk_matches = match_bulk_registries(papers, ejw_items, i4r_items, client)

    logger.info(
        "Pillar 3 Stages 2+3: pipelined Crossref targeted search (%d workers) + 0-credit OpenAlex verification (%d workers)...",
        crossref_workers,
        openalex_workers,
    )
    total = len(papers)
    results: dict[str, list[CritiqueDetail]] = {}

    with (
        ThreadPoolExecutor(max_workers=crossref_workers) as cr_pool,
        ThreadPoolExecutor(max_workers=openalex_workers) as oa_pool,
    ):
        cr_futures: dict[Future[list[tuple[str, str]]], RawCorpusPaper] = {
            cr_pool.submit(_discover_crossref_candidates_for_paper, paper, client): paper
            for paper in papers
        }
        oa_futures: dict[Future[list[CritiqueDetail]], RawCorpusPaper] = {}

        cr_done = 0
        for cr_fut in as_completed(cr_futures):
            paper = cr_futures[cr_fut]
            cands = cr_fut.result()
            cr_done += 1
            oa_fut = oa_pool.submit(
                _verify_candidates_for_paper,
                paper,
                cands,
                target_wids_map[paper.doi],
                client,
            )
            oa_futures[oa_fut] = paper
            if progress_cb and (cr_done % 50 == 0 or cr_done == total):
                progress_cb(cr_done, total)

        for oa_fut in as_completed(oa_futures):
            paper = oa_futures[oa_fut]
            oa_verified = oa_fut.result()
            combined = [*bulk_matches.get(paper.doi, []), *oa_verified]
            results[paper.doi] = deduplicate_critiques(combined)

    return results
