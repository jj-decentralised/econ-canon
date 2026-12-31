"""Pure, deterministic normalization & classification utilities for M1 corpus acquisition."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from typing import Any

from bs4 import BeautifulSoup

from anchor_papers import ANCHOR_FIELD_BY_REP_ID
from config import (
    CANONICAL_JOURNALS_BY_ISSN,
    DEFAULT_REFERENCE_YEAR,
    ISSN_ALIAS_TO_CANONICAL,
    JOURNAL_DEFAULT_FIELD_BY_ISSN,
    WORKING_PAPER_DOI_PREFIXES,
)
from models import AuthorInfo, YearlyCitationCount

# ---------------------------------------------------------------------------
# Pre-NFKD Transliteration (16 European chars silently dropped by NFKD)
# ---------------------------------------------------------------------------
TRANSLITERATION_MAP: dict[int, str] = str.maketrans(
    {
        "œ": "oe",
        "Œ": "Oe",
        "æ": "ae",
        "Æ": "Ae",
        "ø": "o",
        "Ø": "O",
        "ł": "l",
        "Ł": "L",
        "ß": "ss",
        "đ": "d",
        "Đ": "D",
        "ð": "d",
        "Ð": "D",
        "þ": "th",
        "Þ": "Th",
        "ı": "i",
        # Typographic hyphens / dashes / apostrophes
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
    }
)

DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
DOI_VALID_RE = re.compile(r"^10\.\d{4,9}/\S+$")
ISSN_VALID_RE = re.compile(r"^\d{4}-\d{3}[\dX]$")
ORCID_PREFIX_RE = re.compile(r"^https?://orcid\.org/", re.IGNORECASE)
ORCID_VALID_RE = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
OA_ID_PREFIX_RE = re.compile(r"^https?://openalex\.org/", re.IGNORECASE)
OA_WID_RE = re.compile(r"^W\d+$")

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
ELSEVIER_FOOTNOTE_ACK_RE = re.compile(
    r"(?:[1-3\*†‡§☆∗]\s*)(?:We\s+(?:are\s+grateful|thank|acknowledge)|"
    r"I\s+(?:am\s+grateful|thank)|Financial\s+support|"
    r"(?:The\s+)?comments\s+(?:of|from)|(?:For\s+)?helpful\s+comments|"
    r"Special\s+thanks|Earlier\s+versions|This\s+paper\s+was\s+previously).*$",
    re.IGNORECASE,
)
TRAILING_FOOTNOTE_SYMBOLS_RE = re.compile(r"[\s\*†‡§☆∗]+$")
TRAILING_FOOTNOTE_DIGIT_RE = re.compile(
    r"(?<=\d{4})\s+[1-3]$|(?<=[?!.)])\s+[1-3]$|(?<=[a-z]{4})1$"
)
ABSTRACT_LEADING_LABEL_RE = re.compile(
    r"^(?:(?:abstract|summary)\s*[:.—–-]*\s+)+",
    re.IGNORECASE,
)
ABSTRACT_BORROWED_RE = re.compile(
    r"\s*\(\s*This\s+abstract\s+was\s+borrowed\s+from\s+another\s+version\s+of\s+this\s+item\.?\s*\)\s*",
    re.IGNORECASE,
)
ABSTRACT_TRAILING_COPYRIGHT_RE = re.compile(
    r"(?:\s*(?:"
    r"(?:Copyright|COPYRIGHT)\s*(?:©|\(c\))?\s*(?:by\s+)?\d{4}\b.{0,180}"
    r"|(?:Copyright|COPYRIGHT)\s*(?:©|\(c\))?\s*(?:by\s+)?The\s+Econometric\s+Society.{0,120}"
    r"|©\s*\d{4}\b.{0,180}"
    r")|\s*All\s+rights\s+reserved\.?)\s*$",
)
ABSTRACT_JSTOR_TOS_RE = re.compile(
    r"prior\s+permission|download\s+an\s+entire\s+issue|JSTOR\s+archive|terms\s+and\s+conditions\s+of\s+use",
    re.IGNORECASE,
)
ABSTRACT_SOFTWARE_SCRIPT_RE = re.compile(
    r"\b\w+\.src\b|meangroup\.src|\bRATS\s+(?:procedure|code|script)\b",
    re.IGNORECASE,
)
ABSTRACT_CATALOG_OR_FILE_NOTE_RE = re.compile(
    r'^(?:"[A-Z][a-z]+\s+\d{4}"--p\.|Presented\s+at\s+the\s+.*\s+Meeting\b|'
    r"Data\s+on\s+.*\s+available\s+as\s+(?:xls|dta|csv)\b)",
    re.IGNORECASE,
)
JATS_ABSTRACT_TITLE_RE = re.compile(
    r"<jats:title[^>]*>\s*(?:abstract|summary)\s*</jats:title>",
    re.IGNORECASE | re.DOTALL,
)

NBER_DOI_RE = re.compile(r"^10\.3386/w(\d+)$", re.IGNORECASE)
NBER_URL_RE = re.compile(r"nber\.org/papers/w(\d+)", re.IGNORECASE)
NBER_REPEC_RE = re.compile(r"repec:nbr:nberwo:(\d+)", re.IGNORECASE)
PMH_OAI_PREFIX_RE = re.compile(r"^pmh:oai:", re.IGNORECASE)

SLUG_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "on",
        "in",
        "for",
        "to",
        "and",
        "with",
        "by",
        "from",
        "at",
        "as",
    }
)

NAME_SUFFIXES: frozenset[str] = frozenset(
    {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v", "phd", "ph.d", "ph.d."}
)

SURNAME_PARTICLES: frozenset[str] = frozenset(
    {
        "de",
        "del",
        "della",
        "di",
        "da",
        "du",
        "des",
        "la",
        "le",
        "van",
        "von",
        "der",
        "den",
        "ter",
        "ten",
        "st.",
        "st",
        "saint",
        "el",
        "al",
        "ben",
        "bin",
    }
)

# Nobiliary particles that can safely start a bare surname (excluding first names like Ben/Al/St)
LOWERCASE_NOBILIARY_PARTICLES: frozenset[str] = frozenset(
    {
        "van",
        "von",
        "de",
        "del",
        "della",
        "di",
        "da",
        "du",
        "des",
        "la",
        "le",
        "der",
        "den",
        "ter",
        "ten",
    }
)

TITLE_MINOR_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "but",
        "or",
        "nor",
        "for",
        "of",
        "on",
        "in",
        "to",
        "at",
        "by",
        "from",
        "with",
        "as",
        "vs",
        "vs.",
        "via",
    }
)

PRESERVED_ACRONYMS: frozenset[str] = frozenset(
    {
        "US",
        "U.S.",
        "U.S.A.",
        "UK",
        "U.K.",
        "EU",
        "OECD",
        "IMF",
        "BIS",
        "NBER",
        "FED",
        "GDP",
        "GNP",
        "TFP",
        "CPI",
        "PPP",
        "CAPM",
        "CAPE",
        "ARCH",
        "GARCH",
        "VAR",
        "SVAR",
        "DSGE",
        "GMM",
        "OLS",
        "GLS",
        "IV",
        "DID",
        "RDD",
        "IT",
        "ICT",
        "AI",
        "R&D",
        "FX",
        "IPO",
        "CEO",
        "CFO",
        "SEC",
        "COVID",
        "CO2",
        "GHG",
        "II",
        "III",
        "VI",
        "VII",
        "VIII",
    }
)


# ---------------------------------------------------------------------------
# Basic Identifier & Text Helpers
# ---------------------------------------------------------------------------
def normalize_doi(raw: str | None) -> str | None:
    """Normalize DOI to lowercase without URL/doi: prefix and trailing punctuation."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    s = DOI_PREFIX_RE.sub("", s).strip()
    s = s.rstrip(".,;").lower()
    if not DOI_VALID_RE.fullmatch(s):
        return None
    return s


def normalize_issn(raw: str | None) -> str | None:
    """Normalize an ISSN to NNNN-NNNX uppercase format or return None."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip().upper()
    if len(s) == 8 and "-" not in s:
        s = f"{s[:4]}-{s[4:]}"
    if not ISSN_VALID_RE.fullmatch(s):
        return None
    return s


def canonicalize_issn(raw: str | None) -> str | None:
    """Map print or electronic alias ISSN to its canonical print ISSN if known."""
    norm = normalize_issn(raw)
    if norm is None:
        return None
    return ISSN_ALIAS_TO_CANONICAL.get(norm, norm)


def is_working_paper_doi(doi: str | None) -> bool:
    """Return True if DOI belongs to a working-paper / preprint / translation prefix."""
    if not doi:
        return False
    dl = doi.lower()
    return any(dl.startswith(prefix) for prefix in WORKING_PAPER_DOI_PREFIXES)


def strip_oa_id(raw: str | None) -> str | None:
    """Strip https://openalex.org/ prefix and validate W-id format."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = OA_ID_PREFIX_RE.sub("", raw.strip())
    if OA_WID_RE.fullmatch(cleaned):
        return cleaned
    return None


def fallback_crossref_paper_id(doi: str) -> str:
    """Deterministic CR-<12-hex> fallback paper_id when OpenAlex returns 404."""
    digest = hashlib.sha1(doi.lower().encode("utf-8")).hexdigest()[:12]
    return f"CR-{digest}"


def normalize_orcid(raw: str | None) -> str | None:
    """Strip https://orcid.org/ prefix and validate 19-char ORCID."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = ORCID_PREFIX_RE.sub("", raw.strip()).upper()
    if ORCID_VALID_RE.fullmatch(cleaned):
        return cleaned
    return None


def transliterate_pre_nfkd(text: str) -> str:
    """Transliterate European letters dropped by NFKD and normalize Unicode hyphens/quotes."""
    return text.translate(TRANSLITERATION_MAP)


def fold_ascii(text: str) -> str:
    """Transliterate then NFKD-fold string to pure ASCII."""
    trans = transliterate_pre_nfkd(text)
    decomposed = unicodedata.normalize("NFKD", trans)
    return decomposed.encode("ascii", "ignore").decode("ascii")


def _smart_title_case_token(token: str, is_first_or_last: bool) -> str:
    if not token:
        return token
    stripped = token.strip("()[]\"',:;?!")
    if stripped.upper() in PRESERVED_ACRONYMS:
        return token.upper()
    if "-" in token:
        parts = token.split("-")
        return "-".join(
            _smart_title_case_token(p, is_first_or_last=(is_first_or_last and i == 0))
            for i, p in enumerate(parts)
        )
    low = token.lower()
    if not is_first_or_last and low in TITLE_MINOR_WORDS:
        return low
    # Preserve leading punctuation when capitalizing
    m = re.match(r"^([^A-Za-z0-9]*)(.*)$", low)
    if not m:
        return low.capitalize()
    prefix, rest = m.group(1), m.group(2)
    return prefix + rest.capitalize()


def _is_all_caps_text(text: str, min_alpha: int = 8) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    return len(letters) >= min_alpha and all(ch.isupper() for ch in letters)


def _strip_control_and_format_chars(text: str) -> str:
    """Strip Unicode Cc/Cf control and format chars (incl. C1 \\x80-\\x9f) preserving whitespace."""
    return "".join(
        " " if ch in "\t\n\r\f\v" else ch
        for ch in text
        if ch in "\t\n\r\f\v" or unicodedata.category(ch) not in ("Cc", "Cf")
    )


def clean_title(raw: str | None) -> str:
    """Sanitize raw Crossref/OpenAlex/RePEc paper titles deterministically."""
    if not raw or not isinstance(raw, str):
        return ""
    s = html.unescape(raw)
    # Strip trailing superscript footnote tags (e.g. Wiley "<sup>1</sup>" or "<sup>*</sup>")
    s = re.sub(r"\s*<sup[^>]*>\s*(?:[1-3]|[\*†‡§☆∗]+)\s*</sup>\s*$", "", s, flags=re.IGNORECASE)
    s = HTML_TAG_RE.sub("", s)
    s = html.unescape(s)
    # Strip Unicode control/format chars (e.g. C1 \x9d) while preserving normal whitespace breaks
    s = _strip_control_and_format_chars(s)
    # Normalize Unicode hyphens U+2010 / U+2011 to ASCII hyphen (keep en-dash in prose)
    s = s.replace("\u2010", "-").replace("\u2011", "-")
    s = WHITESPACE_RE.sub(" ", s).strip()
    # Strip Elsevier embedded footnote acknowledgements
    s = ELSEVIER_FOOTNOTE_ACK_RE.sub("", s).strip()
    # Strip trailing footnote markers (*, †, ‡, §, ☆, ∗)
    s = TRAILING_FOOTNOTE_SYMBOLS_RE.sub("", s).strip()
    # Strip trailing footnote digit after year, punctuation, or glued to lowercase word
    s = TRAILING_FOOTNOTE_DIGIT_RE.sub("", s).strip()
    # Strip any footnote symbols exposed after digit strip
    s = TRAILING_FOOTNOTE_SYMBOLS_RE.sub("", s).strip()
    s = WHITESPACE_RE.sub(" ", s).strip()

    if _is_all_caps_text(s):
        words = s.split(" ")
        converted: list[str] = []
        for idx, word in enumerate(words):
            prev_ends_colon = idx > 0 and words[idx - 1].endswith((":", "?", "!"))
            converted.append(
                _smart_title_case_token(
                    word, is_first_or_last=(idx == 0 or idx == len(words) - 1 or prev_ends_colon)
                )
            )
        s = " ".join(converted)
    return s


# ---------------------------------------------------------------------------
# Author Names, Surnames & Slug Generation
# ---------------------------------------------------------------------------
def _smart_case_name_part(token: str, is_surname_context: bool = False) -> str:
    if not token:
        return token
    low = token.lower()
    if is_surname_context and low in SURNAME_PARTICLES:
        return low
    if len(token) == 2 and token[1] == ".":
        return token[0].upper() + "."
    if "-" in token:
        return "-".join(_smart_case_name_part(p, is_surname_context=False) for p in token.split("-"))
    if "'" in token or "\u2019" in token:
        sep = "\u2019" if "\u2019" in token else "'"
        parts = token.split(sep)
        if len(parts) == 2 and len(parts[0]) <= 2:
            return parts[0].capitalize() + sep + parts[1].capitalize()
    if low.startswith("mc") and len(low) > 2:
        return "Mc" + low[2:].capitalize()
    return low.capitalize()


def normalize_author_name(name: str) -> str:
    """Clean whitespace, normalize Unicode hyphens, and smart-case ALL-CAPS Crossref author names."""
    raw = (name or "").replace("\u2010", "-").replace("\u2011", "-")
    s = WHITESPACE_RE.sub(" ", html.unescape(raw)).strip()
    if not s:
        return ""
    letters = [ch for ch in s if ch.isalpha()]
    if len(letters) > 3 and all(ch.isupper() for ch in letters):
        tokens = s.split(" ")
        cased = [
            _smart_case_name_part(tok, is_surname_context=(i > 0 and i < len(tokens) - 1))
            for i, tok in enumerate(tokens)
        ]
        return " ".join(cased)
    return s


def _strip_name_suffixes(tokens: list[str]) -> list[str]:
    result = list(tokens)
    while len(result) > 1 and result[-1].rstrip(",").lower() in NAME_SUFFIXES:
        result.pop()
    if result:
        result[-1] = result[-1].rstrip(",")
    return result


def extract_display_surname(full_name: str) -> str:
    """Extract display surname preserving diacritics, hyphens, apostrophes, and particles."""
    s = normalize_author_name(full_name)
    if not s:
        return "Unknown"
    # Handle "Surname, Given" format
    if "," in s:
        left, right = [part.strip() for part in s.split(",", 1)]
        if left and right and left.lower() not in NAME_SUFFIXES:
            # Guard against "John Smith, Jr."
            right_tokens = [t.strip(".,").lower() for t in right.split()]
            if right_tokens and all(t in NAME_SUFFIXES for t in right_tokens):
                s = left
            else:
                return left

    tokens = _strip_name_suffixes(s.split())
    if not tokens:
        return "Unknown"
    if len(tokens) == 1:
        return tokens[0]

    surname_parts = [tokens[-1]]
    idx = len(tokens) - 2
    while idx >= 0:
        cand = tokens[idx].lower()
        if idx == 0:
            if tokens[0].islower() and cand in LOWERCASE_NOBILIARY_PARTICLES:
                surname_parts.insert(0, tokens[0])
            break
        if cand in SURNAME_PARTICLES:
            surname_parts.insert(0, tokens[idx])
            idx -= 1
        else:
            break
    return " ".join(surname_parts)


def extract_ascii_surname(full_name: str) -> str:
    """Extract lowercase ASCII hyphenated surname for slugs & Pass-3 dedup blocking.

    Examples:
        "Clément de Chaisemartin" -> "de-chaisemartin"
        "Xavier D’Haultfœuille"   -> "dhaultfoeuille"
        "Òscar Jordà"             -> "jorda"
        "Nicola Fuchs-Schündeln"  -> "fuchs-schundeln"
        "Rafael La Porta"         -> "la-porta"
    """
    display = extract_display_surname(full_name)
    folded = fold_ascii(display).lower()
    # Drop apostrophes inside surnames (D'Haultfoeuille -> dhaultfoeuille, O'Brien -> obrien)
    folded = folded.replace("'", "")
    folded = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")
    return folded or "unknown"


def format_authors_short(authors: list[AuthorInfo]) -> str:
    """Format canonical short author citation string."""
    if not authors:
        return "Unknown"
    surnames = [extract_display_surname(a.name) for a in authors]
    if len(surnames) == 1:
        return surnames[0]
    if len(surnames) == 2:
        return f"{surnames[0]} & {surnames[1]}"
    return f"{surnames[0]} et al."


def _truncate_slug_on_boundary(slug: str, max_len: int) -> str:
    if len(slug) <= max_len:
        return slug.strip("-")
    clipped = slug[:max_len]
    if "-" in clipped:
        candidate = clipped.rsplit("-", 1)[0].strip("-")
        if len(candidate) >= max(8, max_len // 2):
            return candidate
    return clipped.rstrip("-")


def generate_slug(
    first_author_name: str,
    year: int,
    title: str,
    used_slugs: set[str],
    max_len: int = 72,
) -> str:
    """Generate unique URL-safe slug <= 72 chars matching ^[a-z0-9]+(?:-[a-z0-9]+)*$."""
    surname = extract_ascii_surname(first_author_name)
    if not surname:
        surname = "paper"

    cleaned = clean_title(title)
    folded = fold_ascii(cleaned).lower().replace("'", "")
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    content_tokens = [tok for tok in raw_tokens if tok not in SLUG_STOPWORDS]
    chosen = content_tokens[:5] if len(content_tokens) >= 2 else raw_tokens[:4]
    if not chosen:
        chosen = ["study"]

    prefix = f"{surname}-{year}"
    # Build progressively adding tokens so we keep clean word boundaries within max_len
    parts = [prefix]
    for tok in chosen:
        candidate = "-".join([*parts, tok])
        if len(candidate) <= max_len:
            parts.append(tok)
        else:
            break
    base = "-".join(parts)
    if len(base) > max_len:
        base = _truncate_slug_on_boundary(base, max_len)
    base = re.sub(r"-{2,}", "-", base).strip("-") or f"paper-{year}"

    if base not in used_slugs:
        used_slugs.add(base)
        return base

    counter = 2
    while True:
        suffix = f"-{counter}"
        trimmed_base = _truncate_slug_on_boundary(base, max_len - len(suffix))
        candidate = f"{trimmed_base}{suffix}"
        if candidate not in used_slugs:
            used_slugs.add(candidate)
            return candidate
        counter += 1


# ---------------------------------------------------------------------------
# Canonical Year, Decade, Citation Velocity & Counts-by-Year
# ---------------------------------------------------------------------------
def _valid_year(y: int | None) -> int | None:
    if isinstance(y, int) and not isinstance(y, bool) and 1850 <= y <= 2027:
        return int(y)
    return None


def resolve_canonical_year(
    *,
    is_working_paper: bool,
    year_published_print: int | None = None,
    year_issued: int | None = None,
    year_published_online: int | None = None,
    year_openalex: int | None = None,
    year_anchor_expected: int | None = None,
    year_repec: int | None = None,
) -> int:
    """Resolve canonical publication year defeating OA online-first and CR retroactive digitization."""
    y_print = _valid_year(year_published_print)
    y_issued = _valid_year(year_issued)
    y_online = _valid_year(year_published_online)
    y_oa = _valid_year(year_openalex)
    y_anchor = _valid_year(year_anchor_expected)
    y_repec = _valid_year(year_repec)

    if is_working_paper:
        for cand in (y_issued, y_online, y_oa, y_anchor, y_repec):
            if cand is not None:
                return cand
        return DEFAULT_REFERENCE_YEAR

    # Peer-reviewed journal article precedence
    if y_print is not None:
        return y_print
    if y_issued is not None:
        if y_oa is not None and (y_issued - y_oa) >= 5:
            return y_oa
        return y_issued
    if y_online is not None:
        if y_oa is not None and (y_online - y_oa) >= 5:
            return y_oa
        return y_online
    if y_oa is not None:
        return y_oa
    if y_anchor is not None:
        return y_anchor
    if y_repec is not None:
        return y_repec
    return DEFAULT_REFERENCE_YEAR


def compute_decade(year: int) -> str:
    return f"{(year // 10) * 10}s"


def compute_citation_velocity(
    citations_openalex: int,
    year: int,
    reference_year: int = DEFAULT_REFERENCE_YEAR,
) -> float:
    denom = max(1, reference_year - year)
    return round(max(0, citations_openalex) / denom, 2)


def normalize_counts_by_year(raw: list[dict[str, Any]] | None) -> list[YearlyCitationCount]:
    """Rename OA cited_by_count -> count and sort ascending by unique year."""
    if not raw:
        return []
    by_year: dict[int, int] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        yr = entry.get("year")
        cnt = entry.get("cited_by_count")
        if cnt is None:
            cnt = entry.get("count")
        if (
            isinstance(yr, int)
            and not isinstance(yr, bool)
            and isinstance(cnt, int)
            and not isinstance(cnt, bool)
            and 1800 <= yr <= 2030
            and cnt >= 0
        ):
            by_year[yr] = max(by_year.get(yr, 0), cnt)
    return [YearlyCitationCount(year=yr, count=by_year[yr]) for yr in sorted(by_year)]


# ---------------------------------------------------------------------------
# Abstracts, Pull Notices, NBER & RePEc Handle Extraction
# ---------------------------------------------------------------------------
def _clean_abstract_text(text: str) -> str | None:
    s = html.unescape(text)
    s = HTML_TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = _strip_control_and_format_chars(s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    s = ABSTRACT_LEADING_LABEL_RE.sub("", s).strip()
    # Strip RePEc borrowed-abstract disclaimers before trailing copyright & quality checks
    s = ABSTRACT_BORROWED_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    # Strip trailing publisher copyright notices
    s = ABSTRACT_TRAILING_COPYRIGHT_RE.sub("", s).strip()
    s = WHITESPACE_RE.sub(" ", s).strip()
    if len(s) < 20:
        return None
    # Reject JSTOR Terms of Service boilerplate
    if ABSTRACT_JSTOR_TOS_RE.search(s):
        return None
    # Reject RATS/Stata software script descriptions
    if ABSTRACT_SOFTWARE_SCRIPT_RE.search(s):
        return None
    # Reject library catalog date notes, conference presentation notices, or raw file notices
    if ABSTRACT_CATALOG_OR_FILE_NOTE_RE.search(s):
        return None
    # Reject pure comma-separated keyword lists (no sentence punctuation)
    if len(s) < 150 and not re.search(r"[.?!]", s) and s.count(",") >= 2:
        return None
    # Reject severely truncated mid-sentence fragments
    if len(s) < 120 and s[0].isascii() and s[0].islower() and not re.search(r"[.?!]\s*$", s):
        return None
    return s


def reconstruct_abstract_from_aii(
    abstract_inverted_index: dict[str, list[int]] | None,
) -> str | None:
    """Reconstruct clean plain-text abstract from OpenAlex abstract_inverted_index."""
    if not abstract_inverted_index or not isinstance(abstract_inverted_index, dict):
        return None
    positioned: list[tuple[int, str]] = []
    for word, positions in abstract_inverted_index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                positioned.append((pos, word))
    if not positioned:
        return None
    positioned.sort(key=lambda item: item[0])
    raw = " ".join(word for _, word in positioned)
    return _clean_abstract_text(raw)


def clean_crossref_abstract(raw: str | None) -> str | None:
    """Clean Crossref JATS XML abstract into plain text."""
    if not raw or not isinstance(raw, str):
        return None
    stripped = JATS_ABSTRACT_TITLE_RE.sub(" ", raw)
    if "<" in stripped and ">" in stripped:
        soup = BeautifulSoup(stripped, "lxml")
        text = soup.get_text(separator=" ")
    else:
        text = stripped
    return _clean_abstract_text(text)


def select_best_abstract(
    oa_abstract: str | None,
    cr_abstract: str | None,
) -> str | None:
    """Prefer clean OpenAlex abstract, falling back to cleaned Crossref abstract."""
    if oa_abstract and len(oa_abstract) >= 20:
        return oa_abstract
    if cr_abstract and len(cr_abstract) >= 20:
        return cr_abstract
    return None


def extract_pull_notice_works(raw: list[Any] | None) -> list[str]:
    """Extract unique stripped OpenAlex W... IDs from pull_notice_works (dicts or strings)."""
    if not raw:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        raw_id = item.get("id") if isinstance(item, dict) else item
        wid = strip_oa_id(raw_id)
        if wid and wid not in seen:
            seen.add(wid)
            out.append(wid)
    return out


def extract_referenced_works(raw: list[Any] | None) -> list[str]:
    """Extract unique order-preserving stripped OpenAlex W... IDs from referenced_works."""
    if not raw:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        wid = strip_oa_id(item if isinstance(item, str) else None)
        if wid and wid not in seen:
            seen.add(wid)
            out.append(wid)
    return out


def extract_nber_wp_id(
    *,
    dois: list[str | None] | None = None,
    urls: list[str | None] | None = None,
    location_ids: list[str | None] | None = None,
    existing: str | None = None,
) -> str | None:
    """Extract lowercase wNNNNN NBER WP ID from DOIs, URLs, or OpenAlex location IDs."""
    if existing and re.fullmatch(r"w\d+", existing.lower()):
        return existing.lower()
    for raw_doi in dois or ():
        norm = normalize_doi(raw_doi)
        if norm:
            m = NBER_DOI_RE.fullmatch(norm)
            if m:
                return f"w{m.group(1)}"
    for raw_url in urls or ():
        if raw_url:
            m = NBER_URL_RE.search(raw_url)
            if m:
                return f"w{m.group(1)}"
    for loc_id in location_ids or ():
        if loc_id:
            m = NBER_REPEC_RE.search(loc_id)
            if m:
                return f"w{m.group(1)}"
    return None


def extract_repec_handle(
    *,
    existing_handle: str | None = None,
    location_ids: list[str | None] | None = None,
) -> str | None:
    """Choose best canonical RePEc handle, preferring published journal handles over NBER WPs."""
    candidates: list[str] = []
    if existing_handle:
        h = existing_handle.strip()
        if h.lower().startswith("repec:"):
            candidates.append("RePEc:" + h[6:])
    for loc_id in location_ids or ():
        if not loc_id or not isinstance(loc_id, str):
            continue
        cleaned = PMH_OAI_PREFIX_RE.sub("", loc_id.strip())
        if cleaned.lower().startswith("repec:"):
            candidates.append("RePEc:" + cleaned[6:])

    if not candidates:
        return None
    # Prefer non-NBER working paper handles (journal article handles) first
    for cand in candidates:
        if not cand.lower().startswith("repec:nbr:nberwo:"):
            return cand
    return candidates[0]


# ---------------------------------------------------------------------------
# Journal & ISSN Canonicalization
# ---------------------------------------------------------------------------
def canonicalize_journal_and_issn(
    *,
    doi: str,
    issns_crossref: list[str] | None = None,
    issns_openalex: list[str] | None = None,
    issn_l_openalex: str | None = None,
    journal_crossref: str | None = None,
    journal_openalex: str | None = None,
    journal_openalex_type: str | None = None,
    journal_repec: str | None = None,
) -> tuple[str, str | None]:
    """Resolve canonical journal display name and print ISSN."""
    all_issns: list[str] = []
    for raw in (*(issns_crossref or ()), issn_l_openalex, *(issns_openalex or ())):
        norm = normalize_issn(raw)
        if norm and norm not in all_issns:
            all_issns.append(norm)

    # First check if any ISSN matches our canonical 44-journal table (print or e-ISSN)
    canonical_issn: str | None = None
    for issn in all_issns:
        mapped = ISSN_ALIAS_TO_CANONICAL.get(issn)
        if mapped and mapped in CANONICAL_JOURNALS_BY_ISSN:
            canonical_issn = mapped
            break

    if canonical_issn is None:
        if issn_l_openalex and normalize_issn(issn_l_openalex):
            canonical_issn = normalize_issn(issn_l_openalex)
        elif all_issns:
            canonical_issn = all_issns[0]

    if doi.lower().startswith("10.3386/") and canonical_issn is None:
        return ("NBER Working Paper", None)

    if canonical_issn and canonical_issn in CANONICAL_JOURNALS_BY_ISSN:
        return (CANONICAL_JOURNALS_BY_ISSN[canonical_issn], canonical_issn)

    if journal_crossref:
        cleaned_cr = WHITESPACE_RE.sub(" ", html.unescape(journal_crossref)).strip()
        if len(cleaned_cr) >= 2:
            return (cleaned_cr, canonical_issn)

    if journal_openalex and journal_openalex_type == "journal":
        cleaned_oa = WHITESPACE_RE.sub(" ", html.unescape(journal_openalex)).strip()
        if len(cleaned_oa) >= 2:
            return (cleaned_oa, canonical_issn)

    if doi.lower().startswith("10.3386/"):
        return ("NBER Working Paper", None)

    if journal_repec:
        cleaned_rp = WHITESPACE_RE.sub(" ", html.unescape(journal_repec)).strip()
        if len(cleaned_rp) >= 2:
            return (cleaned_rp, canonical_issn)

    if journal_openalex:
        cleaned_oa = WHITESPACE_RE.sub(" ", html.unescape(journal_openalex)).strip()
        if len(cleaned_oa) >= 2:
            return (cleaned_oa, canonical_issn)

    return ("Working Paper", canonical_issn)


# ---------------------------------------------------------------------------
# 12-Bucket Deterministic Field Classifier (4-Step Priority Waterfall)
# ---------------------------------------------------------------------------
_TITLE_OVERRIDE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:cointegration|co-integration|error correction|heteroskedastic|"
            r"heteroscedastic|autocorrelation|panel data|unit root|two-way fixed effects|"
            r"difference-in-differences|synthetic control|instrumental variable|"
            r"regression discontinuity|propensity score|generalized method of moments|"
            r"gmm|quantile regression|bootstrap|weak instruments|local projections|"
            r"vector autoregress|autoregressive conditional heteros|arch\b|garch\b|"
            r"sample selection bias|hausman test|specification test)",
            re.IGNORECASE,
        ),
        "Econometrics & Methods",
    ),
    (
        re.compile(
            r"\b(?:banking cris|credit boom|credit spread|household debt|mortgage|"
            r"debt service|financial cris|bank run|systemic risk|vulnerable growth|"
            r"credit-to-gdp|lender of last resort|deposit insurance|bank failure|"
            r"liquidity cris|leverage cycle|financial intermediation)",
            re.IGNORECASE,
        ),
        "Banking, Credit & Financial Crises",
    ),
    (
        re.compile(
            r"\b(?:inequality|top 1%|wealth distribution|labor share|labour share|"
            r"wage premium|gini|poverty|intergenerational mobility|income distribution|"
            r"skill premium|polarization|wage structure)",
            re.IGNORECASE,
        ),
        "Inequality & Wealth Distribution",
    ),
    (
        re.compile(
            r"\b(?:public debt|sovereign debt|fiscal policy|fiscal multiplier|"
            r"austerity|taxation|optimal tax|ricardian|budget deficit|"
            r"government spending|social security|public goods|tax incidence|"
            r"government bonds)",
            re.IGNORECASE,
        ),
        "Fiscal Policy & Public Finance",
    ),
    (
        re.compile(
            r"\b(?:climate change|carbon|co2|emissions|environmental kuznets|"
            r"renewable energy|energy intensity|decarboniz|decarbonis|pollution|"
            r"greenhouse gas|global warming|urbanization|urbanisation)",
            re.IGNORECASE,
        ),
        "Energy, Climate & Structural Change",
    ),
)

_OA_TOPIC_TO_FIELD: dict[str, str] = {
    # Growth & Institutions
    "economic growth and productivity": "Macroeconomic Growth & Institutions",
    "economic growth and development": "Macroeconomic Growth & Institutions",
    "culture, economy, and development studies": "Macroeconomic Growth & Institutions",
    "economic development and growth": "Macroeconomic Growth & Institutions",
    "political economy and institutions": "Macroeconomic Growth & Institutions",
    "institutions and economic growth": "Macroeconomic Growth & Institutions",
    # Inflation, Monetary Policy & Cycles
    "monetary policy and economic impact": "Inflation, Monetary Policy & Cycles",
    "market dynamics and volatility": "Inflation, Monetary Policy & Cycles",
    "inflation and monetary policy": "Inflation, Monetary Policy & Cycles",
    "macroeconomic cycles and policy": "Inflation, Monetary Policy & Cycles",
    "business cycles and monetary policy": "Inflation, Monetary Policy & Cycles",
    # Fiscal Policy & Public Finance
    "fiscal policies and political economy": "Fiscal Policy & Public Finance",
    "taxation and compliance studies": "Fiscal Policy & Public Finance",
    "economic and fiscal studies": "Fiscal Policy & Public Finance",
    "public finance and fiscal policy": "Fiscal Policy & Public Finance",
    "fiscal policy and public debt": "Fiscal Policy & Public Finance",
    # Inequality & Wealth Distribution
    "income, poverty, and inequality": "Inequality & Wealth Distribution",
    "global inequality and poverty": "Inequality & Wealth Distribution",
    "inequality, poverty, and development": "Inequality & Wealth Distribution",
    # Banking, Credit & Financial Crises
    "credit risk and financial regulations": "Banking, Credit & Financial Crises",
    "banking stability, regulation, efficiency": "Banking, Credit & Financial Crises",
    "global financial crisis and policies": "Banking, Credit & Financial Crises",
    "banking, credit, and financial crises": "Banking, Credit & Financial Crises",
    "financial stability and systemic risk": "Banking, Credit & Financial Crises",
    # Asset Pricing & Corporate Finance
    "financial markets and investment strategies": "Asset Pricing & Corporate Finance",
    "corporate finance and governance": "Asset Pricing & Corporate Finance",
    "corporate governance and law": "Asset Pricing & Corporate Finance",
    "stochastic processes and financial applications": "Asset Pricing & Corporate Finance",
    "financial risk and volatility modeling": "Asset Pricing & Corporate Finance",
    "auditing, earnings management, governance": "Asset Pricing & Corporate Finance",
    "asset pricing and market efficiency": "Asset Pricing & Corporate Finance",
    "mergers and corporate governance": "Asset Pricing & Corporate Finance",
    # Labor Markets & Demographics
    "labor market dynamics and wage inequality": "Labor Markets & Demographics",
    "labour market and migration": "Labor Markets & Demographics",
    "labor market and migration": "Labor Markets & Demographics",
    "gender, labor, and family dynamics": "Labor Markets & Demographics",
    "demographic trends and fertility": "Labor Markets & Demographics",
    "education and labor economics": "Labor Markets & Demographics",
    # Trade, FX & International Macro
    "global trade and economics": "Trade, FX & International Macro",
    "exchange rates and international finance": "Trade, FX & International Macro",
    "international trade and competitiveness": "Trade, FX & International Macro",
    "international economics and trade": "Trade, FX & International Macro",
    "globalization and international trade": "Trade, FX & International Macro",
    # Energy, Climate & Structural Change
    "energy, environment, economic growth": "Energy, Climate & Structural Change",
    "climate change policy and economics": "Energy, Climate & Structural Change",
    "urbanization and regional economics": "Energy, Climate & Structural Change",
    "energy economics and policy": "Energy, Climate & Structural Change",
    "environmental economics and policy": "Energy, Climate & Structural Change",
    # Econometrics & Methods
    "spatial and panel data analysis": "Econometrics & Methods",
    "advanced causal inference techniques": "Econometrics & Methods",
    "advanced statistical methods and models": "Econometrics & Methods",
    "econometric modeling and forecasting": "Econometrics & Methods",
    "statistical methods and bayesian inference": "Econometrics & Methods",
    "time series and econometrics": "Econometrics & Methods",
    # Microeconomic Theory & Game Theory
    "economic theories and models": "Microeconomic Theory & Game Theory",
    "economic theory and institutions": "Microeconomic Theory & Game Theory",
    "game theory and voting systems": "Microeconomic Theory & Game Theory",
    "law, economics, and judicial systems": "Microeconomic Theory & Game Theory",
    "contract theory and mechanism design": "Microeconomic Theory & Game Theory",
    "social choice and welfare economics": "Microeconomic Theory & Game Theory",
    # Industrial Organization & Behavioral
    "decision-making and behavioral economics": "Industrial Organization & Behavioral",
    "experimental behavioral economics studies": "Industrial Organization & Behavioral",
    "merger and competition analysis": "Industrial Organization & Behavioral",
    "consumer market behavior and pricing": "Industrial Organization & Behavioral",
    "auction theory and applications": "Industrial Organization & Behavioral",
    "innovation and knowledge management": "Industrial Organization & Behavioral",
    "healthcare policy and management": "Industrial Organization & Behavioral",
    "industrial organization and regulation": "Industrial Organization & Behavioral",
}

_FALLBACK_KEYWORD_SCORERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Econometrics & Methods", re.compile(r"\b(?:econometric|estimator|asymptotic|regression|inference|identification|panel|time series|forecast|bayesian)\b", re.I)),
    ("Asset Pricing & Corporate Finance", re.compile(r"\b(?:stock|equity|asset pric|portfolio|bond|option|dividend|capital structure|corporate|shareholder|earnings|volatility|return|factor model|investor|ipo|firm value)\b", re.I)),
    ("Banking, Credit & Financial Crises", re.compile(r"\b(?:bank|credit|loan|lending|default|insolvency|collateral|mortgage|liquidity|crisis|crises|leverage|financial fragility)\b", re.I)),
    ("Inflation, Monetary Policy & Cycles", re.compile(r"\b(?:inflation|monetary|central bank|interest rate|phillips|taylor rule|business cycle|recession|money supply|nominal|price stickiness|zero lower bound|oil shock)\b", re.I)),
    ("Fiscal Policy & Public Finance", re.compile(r"\b(?:tax|fiscal|deficit|government|public finance|welfare state|transfer|debt|expenditure|social insurance|pension)\b", re.I)),
    ("Trade, FX & International Macro", re.compile(r"\b(?:trade|tariff|export|import|exchange rate|currency|open economy|globalization|globalisation|balance of payments|capital flow|comparative advantage|multinational)\b", re.I)),
    ("Labor Markets & Demographics", re.compile(r"\b(?:labor|labour|employment|unemployment|wage|worker|human capital|schooling|education|fertility|population|migration|minimum wage|union|job search)\b", re.I)),
    ("Inequality & Wealth Distribution", re.compile(r"\b(?:inequality|wealth|redistribution|poverty|top income|gini|class|mobility|disparity)\b", re.I)),
    ("Energy, Climate & Structural Change", re.compile(r"\b(?:energy|climate|environment|carbon|pollution|urban|city|cities|housing|structural change|structural transformation|agriculture|manufacturing|agglomeration|oil|electricity)\b", re.I)),
    ("Macroeconomic Growth & Institutions", re.compile(r"\b(?:economic growth|productivity|convergence|development|institution|democracy|colonial|property rights|technological change|endogenous growth|innovation|r&d|gdp)\b", re.I)),
    ("Industrial Organization & Behavioral", re.compile(r"\b(?:behavioral|behavioural|prospect theory|experiment|heuristic|bias|auction|antitrust|monopoly|oligopoly|competition|merger|market power|pricing|demand estimation|health|hospital|insurance|patent)\b", re.I)),
    ("Microeconomic Theory & Game Theory", re.compile(r"\b(?:equilibrium|game theory|nash|mechanism design|contract|moral hazard|adverse selection|information asymmetry|bargaining|voting|social choice|utility|agency|principal-agent|matching)\b", re.I)),
)


def classify_field(
    *,
    title: str,
    primary_topic: str | None = None,
    all_topics: list[str] | None = None,
    subfield: str | None = None,
    issn: str | None = None,
    flagship_replication_ids: list[str] | None = None,
    abstract: str | None = None,
) -> str:
    """Deterministic 4-step classification waterfall into the 12 canonical field buckets."""
    # Priority 1: Flagship Anchor Theme Lock (100% alignment with M3)
    if flagship_replication_ids:
        for rep_id in sorted(flagship_replication_ids):
            if rep_id in ANCHOR_FIELD_BY_REP_ID:
                return ANCHOR_FIELD_BY_REP_ID[rep_id]

    # Priority 2: High-precision title keyword overrides
    clean_t = clean_title(title)
    for pattern, bucket in _TITLE_OVERRIDE_RULES:
        if pattern.search(clean_t):
            return bucket

    # Priority 3: Verified OpenAlex primary_topic (and secondary topics) lookup
    if primary_topic:
        mapped = _OA_TOPIC_TO_FIELD.get(primary_topic.strip().lower())
        if mapped:
            return mapped
    for topic in all_topics or ():
        mapped = _OA_TOPIC_TO_FIELD.get(topic.strip().lower())
        if mapped:
            return mapped

    # Priority 4a: Field-specific journal default
    canon_issn = canonicalize_issn(issn)
    if canon_issn and canon_issn in JOURNAL_DEFAULT_FIELD_BY_ISSN:
        return JOURNAL_DEFAULT_FIELD_BY_ISSN[canon_issn]

    # Priority 4b: Keyword scoring over title + topics + abstract
    blob = " ".join(
        part
        for part in (clean_t, primary_topic or "", " ".join(all_topics or ()), (abstract or "")[:800])
        if part
    )
    best_bucket: str | None = None
    best_score = 0
    for bucket, pattern in _FALLBACK_KEYWORD_SCORERS:
        # Weight title matches 2x over abstract/topic matches
        score = 2 * len(pattern.findall(clean_t)) + len(pattern.findall(blob))
        if score > best_score:
            best_score = score
            best_bucket = bucket
    if best_bucket is not None:
        return best_bucket

    # Priority 4c: Subfield fallback
    if subfield and subfield.strip().lower() == "economics and econometrics":
        return "Microeconomic Theory & Game Theory"
    return "Macroeconomic Growth & Institutions"
