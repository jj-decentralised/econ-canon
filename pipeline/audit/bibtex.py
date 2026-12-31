"""Deterministic, syntax-validated BibTeX generator for all 1,000 corpus papers."""

from __future__ import annotations

import re

from models import RawCorpusPaper

_LATEX_ESCAPES: list[tuple[str, str]] = [
    ("\\", r"\textbackslash{}"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
    ("\u2013", "--"),
    ("\u2014", "---"),
    ("\u201c", "``"),
    ("\u201d", "''"),
    ("\u2018", "`"),
    ("\u2019", "'"),
    ("\u2122", r"\texttrademark{}"),
    ("\u2026", r"\ldots{}"),
]

# Uppercase economic acronyms protected with single braces after LaTeX escaping.
_ACRONYM_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bU\.S\."),
    re.compile(r"\bU\.K\."),
    re.compile(r"\bCOVID-19\b"),
    re.compile(r"\bCoVaR\b"),
    re.compile(r"(?<![A-Za-z])R\\&D(?![A-Za-z])"),
    re.compile(r"(?<![A-Za-z])S\\&P(?![A-Za-z])"),
    re.compile(r"(?<![A-Za-z])M\\&A(?![A-Za-z])"),
    re.compile(
        r"\b(?:GDP|GNP|OECD|CAPM|VAR|SVAR|GARCH|ARCH|GMM|DSGE|OLS|IV|2SLS|RDD|TWFE|"
        r"IPO|CEO|CFO|IT|ICT|AI|US|UK|EU|IMF|BIS|ECB|FED|NBER|WTO|FDI|PPP|TFP|CPI|"
        r"NYSE|AMEX|NASDAQ|CRSP|LDC|LDCs|G7|G20)\b"
    ),
]

_BIBTEX_HEADER_RE = re.compile(r"^@(?:article|techreport)\{[a-z0-9]+(?:-[a-z0-9]+)*,$")
_UNESCAPED_SPECIAL_RE = re.compile(r"(?<!\\)[&%$#_]")


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters and typographic symbols while preserving UTF-8 letters."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    out: list[str] = []
    escape_map = dict(_LATEX_ESCAPES)
    for ch in cleaned:
        out.append(escape_map.get(ch, ch))
    return "".join(out)


def protect_title_acronyms(escaped_title: str) -> str:
    """Wrap canonical uppercase economics/finance acronyms in single braces for BibTeX case preservation."""
    result = escaped_title
    for pattern in _ACRONYM_PATTERNS:
        result = pattern.sub(lambda m: "{" + m.group(0) + "}", result)
    # Collapse any accidental double-wrapping if overlapping patterns match
    result = re.sub(r"\{\{([^{}]+)\}\}", r"{\1}", result)
    return result


def generate_bibtex(paper: RawCorpusPaper) -> str:
    """Generate a deterministic, brace-delimited BibTeX entry (@article or @techreport)."""
    key = paper.slug
    authors_str = " and ".join(escape_latex(a.name) for a in paper.authors if a.name.strip())
    if not authors_str:
        authors_str = escape_latex(paper.authors_short)

    title_str = protect_title_acronyms(escape_latex(paper.title))
    doi_str = paper.doi.strip()
    url_str = f"https://doi.org/{doi_str}"

    if doi_str.startswith("10.3386/"):
        wp_num = paper.nber_wp_id or doi_str.split("/", 1)[1]
        lines = [
            f"@techreport{{{key},",
            f"  author = {{{authors_str}}},",
            f"  title = {{{title_str}}},",
            "  institution = {National Bureau of Economic Research},",
            "  type = {NBER Working Paper},",
            f"  number = {{{escape_latex(wp_num)}}},",
            f"  year = {{{paper.year}}},",
            f"  doi = {{{doi_str}}},",
            f"  url = {{{url_str}}},",
            "}",
        ]
    else:
        journal_str = escape_latex(paper.journal)
        lines = [
            f"@article{{{key},",
            f"  author = {{{authors_str}}},",
            f"  title = {{{title_str}}},",
            f"  journal = {{{journal_str}}},",
            f"  year = {{{paper.year}}},",
            f"  doi = {{{doi_str}}},",
            f"  url = {{{url_str}}},",
            "}",
        ]

    entry = "\n".join(lines)
    validate_bibtex(entry)
    return entry


def validate_bibtex(entry: str) -> None:
    """Validate BibTeX entry header/footer, brace depth balance, and LaTeX escaping."""
    lines = entry.strip().splitlines()
    if len(lines) < 5:
        raise ValueError(f"BibTeX entry too short: {entry!r}")
    if not _BIBTEX_HEADER_RE.fullmatch(lines[0].strip()):
        raise ValueError(f"Invalid BibTeX header: {lines[0]!r}")
    if lines[-1].strip() != "}":
        raise ValueError(f"BibTeX entry must end with '}}': {lines[-1]!r}")

    depth = 0
    escaped = False
    for ch in entry:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Negative BibTeX brace depth in entry: {lines[0]}")
    if depth != 0:
        raise ValueError(f"Unbalanced BibTeX braces (depth={depth}) in entry: {lines[0]}")

    for line in lines[1:-1]:
        stripped = line.strip()
        if stripped.startswith(("doi =", "url =")):
            continue
        if _UNESCAPED_SPECIAL_RE.search(stripped):
            raise ValueError(f"Unescaped LaTeX special char in BibTeX line: {stripped!r}")
