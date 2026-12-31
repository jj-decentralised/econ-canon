"""Static AST anti-hardcoding & integrity guard across all production modules in pipeline/audit/."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pytest

AUDIT_DIR = Path(__file__).resolve().parents[1]
CORPUS_PATH = AUDIT_DIR.parents[1] / "data" / "intermediate" / "corpus_1000.json"

DOI_HINT_RE = re.compile(r"10\.\d{4,9}(?:/|%2f)", re.I)
PID_EXTRACT_RE = re.compile(r"\b(?:W\d{4,14}|CR-[0-9a-f]{12})\b")
SLUG_HINT_RE = re.compile(r"[a-z0-9]+-(?:18|19|20)\d{2}-[a-z0-9-]+", re.I)

_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")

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
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "with",
        "without",
        "vs",
        "versus",
    }
)

# Strictly 5 universal econometric estimator names spanning >=4 words in a corpus title.
CANONICAL_METHOD_ALLOWLIST: frozenset[str] = frozenset(
    {
        "two way fixed effects",
        "generalized method of moments",
        "dynamic stochastic general equilibrium",
        "staggered difference in differences",
        "difference in differences",
    }
)


def _norm_words(text: str) -> str:
    s = _UNICODE_DASH_RE.sub("-", text)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _content_words(norm: str) -> list[str]:
    return [w for w in norm.split() if len(w) > 1 and w not in _STOPWORDS and not w.isdigit()]


def _is_contiguous_subphrase(needle: str, haystack: str) -> bool:
    return f" {needle} " in f" {haystack} "


@dataclass(frozen=True)
class CorpusTitleForms:
    rank: int
    raw_title: str
    full_norm: str
    forms: tuple[str, ...]  # full, article-stripped, main before ':', subtitle after ':'


@dataclass(frozen=True)
class CorpusIndex:
    dois: frozenset[str]
    paper_ids: frozenset[str]
    slugs: frozenset[str]
    titles: tuple[CorpusTitleForms, ...]
    title_exact_map: dict[str, list[int]]


def _build_corpus_index() -> CorpusIndex:
    raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    dois: set[str] = set()
    paper_ids: set[str] = set()
    slugs: set[str] = set()
    titles: list[CorpusTitleForms] = []
    title_exact_map: dict[str, list[int]] = {}

    for rec in raw:
        rank = int(rec["rank"])
        dois.add(rec["doi"].strip().lower())
        paper_ids.add(rec["paper_id"].strip())
        slugs.add(rec["slug"].strip().lower())

        raw_title = rec["title"].strip()
        full_norm = _norm_words(raw_title)
        candidates = [raw_title, re.sub(r"^(?:the|a|an)\s+", "", full_norm)]
        if ":" in raw_title:
            left, right = raw_title.split(":", 1)
            candidates.extend(
                [
                    left,
                    re.sub(r"^(?:the|a|an)\s+", "", _norm_words(left)),
                    right,
                    re.sub(r"^(?:the|a|an)\s+", "", _norm_words(right)),
                ]
            )
        forms_list: list[str] = []
        seen_forms: set[str] = set()
        for cand in candidates:
            norm = _norm_words(cand)
            if norm and norm not in seen_forms:
                seen_forms.add(norm)
                forms_list.append(norm)

        titles.append(
            CorpusTitleForms(
                rank=rank,
                raw_title=raw_title,
                full_norm=full_norm,
                forms=tuple(forms_list),
            )
        )
        for form in forms_list:
            words = form.split()
            cwords = _content_words(form)
            if len(words) >= 4 or len(cwords) >= 3:
                title_exact_map.setdefault(form, []).append(rank)

    return CorpusIndex(
        dois=frozenset(dois),
        paper_ids=frozenset(paper_ids),
        slugs=frozenset(slugs),
        titles=tuple(titles),
        title_exact_map=title_exact_map,
    )


def _split_top_level_pipes(pattern: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_class = False
    esc = False
    for ch in pattern:
        if esc:
            buf.append(ch)
            esc = False
            continue
        if ch == "\\":
            buf.append(ch)
            esc = True
            continue
        if in_class:
            buf.append(ch)
            if ch == "]":
                in_class = False
            continue
        if ch == "[":
            in_class = True
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "|" and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _unwrap_outer_group(pat: str) -> str:
    s = pat.strip()
    while True:
        prev = s
        s = re.sub(r"^(?:\\b|\^)+", "", s)
        s = re.sub(r"(?:\\b|\$)+$", "", s)
        if s.startswith("(") and s.endswith(")"):
            # Verify outer parens match each other
            depth = 0
            in_class = False
            esc = False
            wraps_all = True
            for i, ch in enumerate(s):
                if esc:
                    esc = False
                    continue
                if ch == "\\":
                    esc = True
                    continue
                if in_class:
                    if ch == "]":
                        in_class = False
                    continue
                if ch == "[":
                    in_class = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < len(s) - 1:
                        wraps_all = False
                        break
            if wraps_all and depth == 0:
                inner = s[1:-1]
                if inner.startswith("?:"):
                    inner = inner[2:]
                elif inner.startswith("?P<") and ">" in inner:
                    inner = inner.split(">", 1)[1]
                elif inner.startswith("?"):
                    break
                s = inner.strip()
        if s == prev:
            break
    return s


def _expand_regex_branches(pattern: str, max_variants: int = 24) -> list[tuple[str, bool]]:
    """Return list of (cleaned_branch_text, had_inner_alt) for a regex or plain literal."""
    # Strip standalone inline regex flags like (?i)/(?imsx) and convert scoped flags (?i:...) -> (?:...)
    pattern = re.sub(r"\(\?[aiLmsux-]+\)", "", pattern)
    pattern = re.sub(r"\(\?[aiLmsux-]+:", "(?:", pattern)
    unwrapped = _unwrap_outer_group(pattern)
    top_branches = _split_top_level_pipes(unwrapped)
    expanded: list[tuple[str, bool]] = []

    for raw_br in top_branches:
        br = _unwrap_outer_group(raw_br)
        # Recursively split if unwrapping revealed another top-level pipe
        sub_pipes = _split_top_level_pipes(br)
        if len(sub_pipes) > 1:
            for sp in sub_pipes:
                expanded.extend(_expand_regex_branches(sp, max_variants=max_variants))
            continue

        had_inner_alt = "|" in br
        variants = [br]
        # Expand simple non-nested inner groups like (?:a|b) up to max_variants
        inner_group_rx = re.compile(r"\((?:\?:)?([^()]+)\)(\??)")
        for _ in range(4):
            next_variants: list[str] = []
            changed = False
            for var in variants:
                m = inner_group_rx.search(var)
                if m is None:
                    next_variants.append(var)
                    continue
                changed = True
                opts = m.group(1).split("|")
                if m.group(2) == "?":
                    opts.append("")
                for opt in opts:
                    next_variants.append(var[: m.start()] + opt + var[m.end() :])
                    if len(next_variants) >= max_variants:
                        break
                if len(next_variants) >= max_variants:
                    break
            variants = next_variants
            if not changed or len(variants) >= max_variants:
                break

        for var in variants:
            # Strip regex anchors/escapes/quantifiers to recover literal word sequence
            cleaned = var
            cleaned = re.sub(r"\(\?[=!<>][^)]*\)", " ", cleaned)
            cleaned = re.sub(r"\\s[*+?]|\\s\{\d+(?:,\d*)?\}", " ", cleaned)
            cleaned = re.sub(r"\[\\s\-_\]\+?|\[\\s-\]\+?|\[ -\]\+?", " ", cleaned)
            cleaned = re.sub(r"\\(?:b|B|w|W|d|D|s|S)[*+?]*", " ", cleaned)
            cleaned = re.sub(r"\[[^\]]*\][*+?]*", " ", cleaned)
            cleaned = re.sub(r"\{\d+(?:,\d*)?\}", "", cleaned)
            cleaned = cleaned.replace("\\", "")
            # Drop optional trailing single-letter suffixes like 's?' cleanly
            cleaned = re.sub(r"([a-zA-Z])\?", r"\1", cleaned)
            cleaned = re.sub(r"[*+?^$()|]", " ", cleaned)
            norm = _norm_words(cleaned)
            if norm:
                expanded.append((norm, had_inner_alt))

    # Deduplicate preserving order
    seen: set[tuple[str, bool]] = set()
    out: list[tuple[str, bool]] = []
    for item in expanded:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _collect_docstring_nodes(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def _fold_string_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_string_expr(node.left)
        right = _fold_string_expr(node.right)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                parts.append(" ")
        return "".join(parts)
    return None


def _extract_executable_strings(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    doc_ids = _collect_docstring_nodes(tree)
    results: list[tuple[int, str]] = []
    seen_nodes: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            folded = _fold_string_expr(node)
            if folded:
                results.append((getattr(node, "lineno", 0), folded))
                for child in ast.walk(node):
                    seen_nodes.add(id(child))
        elif isinstance(node, ast.JoinedStr):
            folded = _fold_string_expr(node)
            if folded:
                results.append((getattr(node, "lineno", 0), folded))
            for val in node.values:
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    results.append((getattr(val, "lineno", getattr(node, "lineno", 0)), val.value))
                    seen_nodes.add(id(val))

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
            and id(node) not in seen_nodes
        ):
            results.append((getattr(node, "lineno", 0), node.value))

    return results


def scan_source_for_violations(
    source: str,
    filename: str,
    corpus: CorpusIndex,
) -> list[str]:
    """Run all 4 AST anti-hardcoding rules against a Python source string."""
    violations: list[str] = []
    exec_strings = _extract_executable_strings(source)

    # Rule 1: Zero hardcoded corpus DOIs (including %2f URL-encoded), paper_ids, or slugs
    for lineno, text in exec_strings:
        low = text.lower()
        low_unquoted = low.replace("%2f", "/")
        if DOI_HINT_RE.search(low):
            for doi in corpus.dois:
                if doi in low or doi in low_unquoted:
                    violations.append(f"R1_CORPUS_DOI {filename}:{lineno}: {doi}")
        for pid in PID_EXTRACT_RE.findall(text):
            if pid in corpus.paper_ids:
                violations.append(f"R1_CORPUS_PAPER_ID {filename}:{lineno}: {pid}")
        if SLUG_HINT_RE.search(low):
            for slug in corpus.slugs:
                if slug in low:
                    violations.append(f"R1_CORPUS_SLUG {filename}:{lineno}: {slug}")

    # Rules 2 & 3: Zero exact corpus titles, >=4-word title substrings, or unique 3-cw title prefixes
    for lineno, text in exec_strings:
        if len(text) < 8:
            continue
        # Skip URLs and SQL queries
        stripped = text.strip()
        if stripped.startswith(("http://", "https://", "SELECT ", "INSERT ", "CREATE ", "PRAGMA ")):
            continue
        branches = _expand_regex_branches(text)
        for norm, had_inner_alt in branches:
            if not norm or norm in CANONICAL_METHOD_ALLOWLIST:
                continue
            words = norm.split()
            cwords = _content_words(norm)

            # Rule 2: Exact normalized corpus title (full, article-stripped, main, or subtitle)
            if norm in corpus.title_exact_map:
                ranks = corpus.title_exact_map[norm]
                violations.append(
                    f"R2_EXACT_TITLE {filename}:{lineno}: '{norm}' matches rank(s) {ranks}"
                )
                continue

            # Rule 3a: >=4-word contiguous substring of corpus title (with >=2 content words)
            if len(words) >= 4 and len(cwords) >= 2:
                matched_ranks: list[int] = []
                max_cov = 0.0
                opens_title = False
                for t in corpus.titles:
                    for form in t.forms:
                        if _is_contiguous_subphrase(norm, form):
                            matched_ranks.append(t.rank)
                            form_words = form.split()
                            cov = len(words) / max(1, len(form_words))
                            if cov > max_cov:
                                max_cov = cov
                            if form.startswith(norm):
                                opens_title = True
                            break
                if matched_ranks:
                    if (
                        len(matched_ranks) == 1
                        or len(words) >= 5
                        or max_cov >= 0.50
                        or opens_title
                    ):
                        violations.append(
                            f"R3_TITLE_SUBSTR {filename}:{lineno}: '{norm}' "
                            f"(n={len(matched_ranks)}, cov={max_cov:.2f}, opens={opens_title}, "
                            f"ranks={matched_ranks[:5]})"
                        )
                        continue

            # Rule 3b: Non-alternation-expanded 3-content-word literal uniquely matching & opening 1 corpus title
            if not had_inner_alt and len(cwords) >= 3:
                substr_ranks: list[int] = []
                opening_ranks: list[int] = []
                for t in corpus.titles:
                    if any(_is_contiguous_subphrase(norm, form) for form in t.forms):
                        substr_ranks.append(t.rank)
                    if any(form.startswith(norm) for form in t.forms):
                        opening_ranks.append(t.rank)
                if len(substr_ranks) == 1 and len(opening_ranks) == 1 and substr_ranks == opening_ranks:
                    violations.append(
                        f"R3_UNIQUE_3CW_PREFIX {filename}:{lineno}: '{norm}' "
                        f"uniquely opens rank #{opening_ranks[0]}"
                    )

    # Rule 4: Zero *title* special-case conditionals comparing against corpus title substrings
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        seg = ast.get_source_segment(source, node) or ""
        if "title" not in seg.lower():
            continue
        for sub in ast.walk(node):
            lit = _fold_string_expr(sub)
            if not lit:
                continue
            norm = _norm_words(lit)
            if not norm or norm in CANONICAL_METHOD_ALLOWLIST:
                continue
            words = norm.split()
            cwords = _content_words(norm)
            if len(words) >= 3 or len(cwords) >= 3:
                matched_ranks = [
                    t.rank
                    for t in corpus.titles
                    if any(_is_contiguous_subphrase(norm, form) for form in t.forms)
                ]
                if matched_ranks:
                    violations.append(
                        f"R4_TITLE_CONDITIONAL {filename}:{getattr(node, 'lineno', 0)}: "
                        f"'{norm}' in '{seg.strip()[:80]}' (ranks={matched_ranks[:5]})"
                    )

    return violations


def _production_py_files() -> list[Path]:
    return sorted(AUDIT_DIR.glob("*.py"))


@pytest.fixture(scope="module")
def corpus_index() -> CorpusIndex:
    return _build_corpus_index()


@pytest.fixture(scope="module")
def production_violations(corpus_index: CorpusIndex) -> list[str]:
    all_viols: list[str] = []
    for py_file in _production_py_files():
        all_viols.extend(
            scan_source_for_violations(py_file.read_text(encoding="utf-8"), py_file.name, corpus_index)
        )
    return all_viols


def test_zero_hardcoded_corpus_identifiers(
    corpus_index: CorpusIndex, production_violations: list[str]
) -> None:
    """Rule 1: Zero corpus DOIs, OpenAlex paper_ids, or slugs in pipeline/audit/*.py."""
    assert len(corpus_index.dois) == 1000
    assert len(corpus_index.paper_ids) == 1000
    assert len(corpus_index.slugs) == 1000
    offenders = [v for v in production_violations if v.startswith("R1_")]
    assert offenders == [], f"Hardcoded corpus identifiers detected: {offenders}"


def test_zero_hardcoded_exact_corpus_titles(production_violations: list[str]) -> None:
    """Rule 2: Zero exact normalized corpus titles in production strings or regex branches."""
    offenders = [v for v in production_violations if v.startswith("R2_")]
    assert offenders == [], f"Hardcoded exact corpus titles detected: {offenders}"


def test_zero_hardcoded_corpus_title_substrings(production_violations: list[str]) -> None:
    """Rule 3: Zero >=4-word corpus title substrings or unique 3-content-word title prefixes."""
    offenders = [v for v in production_violations if v.startswith("R3_")]
    assert offenders == [], f"Hardcoded corpus title substrings detected: {offenders}"


def test_zero_title_variable_special_case_conditionals(production_violations: list[str]) -> None:
    """Rule 4: Zero *title* comparison conditionals hardcoding corpus title phrases."""
    offenders = [v for v in production_violations if v.startswith("R4_")]
    assert offenders == [], f"Hardcoded title conditionals detected: {offenders}"


def test_anti_hardcoding_guard_catches_synthetic_violations(corpus_index: CorpusIndex) -> None:
    """Self-test: guard MUST catch all 11 evasion mutations and pass clean general economics regexes."""
    corpus = corpus_index
    raw_corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    sici_doi = next(r["doi"] for r in raw_corpus if "<" in r["doi"])
    elsevier_doi = next(r["doi"] for r in raw_corpus if "(" in r["doi"] and r["doi"].startswith("10.1016/"))
    multi_word_slug = next(r["slug"] for r in raw_corpus if r["slug"].startswith("la-porta-"))

    mutations: list[tuple[str, str]] = [
        ("raw_doi", 'X = "10.1257/aer.100.2.573"\n'),
        ("url_encoded_doi", 'X = "https://api.crossref.org/works/10.1257%2Faer.100.2.573"\n'),
        ("elsevier_doi", f'X = "{elsevier_doi}"\n'),
        ("fstring_doi", 'X = f"https://api.crossref.org/works/10.1257/aer.100.2.573?q={q}"\n'),
        ("fstring_child_title", 'X = f"prefix {y} growth in a time of debt"\n'),
        ("inline_flag_regex", r'RX = r"(?imsx)growth\s+in\s+a\s+time\s+of\s+debt"' + "\n"),
        ("scoped_flag_regex", r'RX = r"(?i:foo|growth\s+in\s+a\s+time\s+of\s+debt)"' + "\n"),
        ("wiley_sici_doi", f'X = "{sici_doi}"\n'),
        ("paper_id", 'X = "W2157028860"\n'),
        ("multi_word_slug", f'X = "{multi_word_slug}"\n'),
        ("concat_title", 'X = "growth in a " + "time of debt"\n'),
        ("exact_regex_title", r'RX = r"\b(?:growth\s+in\s+a\s+time\s+of\s+debt)\b"' + "\n"),
        ("substr_regex", r'RX = r"\b(?:is\s+good\s+for\s+the\s+poor)\b"' + "\n"),
        ("unique_3cw_prefix", r'RX = r"\b(?:common\s+risk\s+factors)\b"' + "\n"),
        ("title_conditional", 'def f(title):\n    return "general purpose technologies" not in title.lower()\n'),
    ]
    for name, snippet in mutations:
        found = scan_source_for_violations(snippet, f"{name}.py", corpus)
        assert found, f"Mutation '{name}' escaped anti-hardcoding AST guard!"

    # Clean general economics/finance/econometrics regexes MUST produce 0 violations
    clean_source = (
        '"""Docstrings may mention examples without being executable code."""\n'
        'import re\n'
        'RX1 = re.compile(r"\\b(?:field\\s+experiments?|law\\s+and\\s+finance)\\b", re.I)\n'
        'RX2 = re.compile(r"\\b(?:two[\\s-]+way\\s+fixed\\s+effects?|book-to-market|risk\\s+factors?)\\b", re.I)\n'
    )
    assert scan_source_for_violations(clean_source, "clean_sample.py", corpus) == []
