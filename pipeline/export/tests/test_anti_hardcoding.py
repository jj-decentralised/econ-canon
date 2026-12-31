"""Static AST anti-hardcoding & integrity guard across all production modules in pipeline/export/."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pytest

EXPORT_DIR = Path(__file__).resolve().parents[1]
INTERMEDIATE_DIR = EXPORT_DIR.parents[1] / "data" / "intermediate"
CORPUS_PATH = INTERMEDIATE_DIR / "corpus_1000.json"
REPLICATIONS_PATH = INTERMEDIATE_DIR / "replications_70.json"

DOI_HINT_RE = re.compile(r"10\.\d{4,9}(?:/|%2f)", re.I)
PID_EXTRACT_RE = re.compile(r"\b(?:W\d{4,14}|CR-[0-9a-f]{12})\b")
SLUG_HINT_RE = re.compile(r"[a-z0-9]+-(?:18|19|20)\d{2}-[a-z0-9-]+", re.I)
REP_ID_EXTRACT_RE = re.compile(r"\bREP-(?:0[1-9]|[1-6][0-9]|70)\b")
REP_SLUG_HINT_RE = re.compile(r"\brep-(?:0[1-9]|[1-6][0-9]|70)-[a-z0-9-]+\b", re.I)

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
    forms: tuple[str, ...]
    content_forms: tuple[str, ...]


@dataclass(frozen=True)
class ReferenceIndex:
    dois: frozenset[str]
    paper_ids: frozenset[str]
    slugs: frozenset[str]
    rep_ids: frozenset[str]
    rep_slugs: frozenset[str]
    titles: tuple[CorpusTitleForms, ...]
    title_exact_map: dict[str, list[int]]
    short_exact_titles: dict[str, list[int]]
    short_exact_titles_lower: frozenset[str]
    title_content_words: frozenset[str]


def _build_reference_index() -> ReferenceIndex:
    raw_corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    raw_reps = json.loads(REPLICATIONS_PATH.read_text(encoding="utf-8"))

    dois: set[str] = set()
    paper_ids: set[str] = set()
    slugs: set[str] = set()
    titles: list[CorpusTitleForms] = []
    title_exact_map: dict[str, list[int]] = {}
    short_exact_titles: dict[str, list[int]] = {}
    title_content_words: set[str] = set()

    for rec in raw_corpus:
        rank = int(rec["rank"])
        dois.add(rec["doi"].strip().lower())
        paper_ids.add(rec["paper_id"].strip())
        slugs.add(rec["slug"].strip().lower())

        raw_title = rec["title"].strip()
        if 4 <= len(raw_title) < 8:
            short_exact_titles.setdefault(raw_title, []).append(rank)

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
        content_forms_list: list[str] = []
        seen_cforms: set[str] = set()
        for cand in candidates:
            norm = _norm_words(cand)
            if norm and norm not in seen_forms:
                seen_forms.add(norm)
                forms_list.append(norm)
                cwords = _content_words(norm)
                if cwords:
                    title_content_words.update(cwords)
                    cstr = " ".join(cwords)
                    if cstr not in seen_cforms:
                        seen_cforms.add(cstr)
                        content_forms_list.append(cstr)

        titles.append(
            CorpusTitleForms(
                rank=rank,
                raw_title=raw_title,
                full_norm=full_norm,
                forms=tuple(forms_list),
                content_forms=tuple(content_forms_list),
            )
        )
        for form in forms_list:
            words = form.split()
            cwords = _content_words(form)
            if len(words) >= 4 or len(cwords) >= 3:
                title_exact_map.setdefault(form, []).append(rank)

    rep_ids = frozenset(r["id"].strip() for r in raw_reps)
    rep_slugs = frozenset(r["slug"].strip().lower() for r in raw_reps)
    short_exact_titles_lower = frozenset(k.lower() for k in short_exact_titles)

    return ReferenceIndex(
        dois=frozenset(dois),
        paper_ids=frozenset(paper_ids),
        slugs=frozenset(slugs),
        rep_ids=rep_ids,
        rep_slugs=rep_slugs,
        titles=tuple(titles),
        title_exact_map=title_exact_map,
        short_exact_titles=short_exact_titles,
        short_exact_titles_lower=short_exact_titles_lower,
        title_content_words=frozenset(title_content_words),
    )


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
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and not node.keywords
        and len(node.args) == 1
        and isinstance(node.args[0], (ast.List, ast.Tuple))
    ):
        sep = _fold_string_expr(node.func.value)
        if sep is not None:
            joined_parts: list[str] = []
            for elt in node.args[0].elts:
                folded_elt = _fold_string_expr(elt)
                if folded_elt is None:
                    return None
                joined_parts.append(folded_elt)
            return sep.join(joined_parts)
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            elif isinstance(val, ast.FormattedValue):
                sub_folded = _fold_string_expr(val.value)
                parts.append(sub_folded if sub_folded is not None else " ")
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
        if id(node) in seen_nodes:
            continue
        if isinstance(node, (ast.BinOp, ast.Call)):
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


def _node_references_title(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and "title" in sub.id.lower():
            return True
        if isinstance(sub, ast.Attribute) and "title" in sub.attr.lower():
            return True
        if isinstance(sub, ast.Subscript):
            key = _fold_string_expr(sub.slice)
            if key is not None and "title" in key.lower():
                return True
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "get"
            and sub.args
        ):
            key = _fold_string_expr(sub.args[0])
            if key is not None and "title" in key.lower():
                return True
    return False


def _extract_rule4_literals(roots: list[ast.AST]) -> list[str]:
    skip_ids: set[int] = set()
    for root in roots:
        for sub in ast.walk(root):
            if isinstance(sub, ast.Subscript):
                key = _fold_string_expr(sub.slice)
                if key is not None and "title" in key.lower():
                    for child in ast.walk(sub.slice):
                        skip_ids.add(id(child))
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "get"
                and sub.args
            ):
                key = _fold_string_expr(sub.args[0])
                if key is not None and "title" in key.lower():
                    for child in ast.walk(sub.args[0]):
                        skip_ids.add(id(child))

    literals: list[str] = []
    seen_ids: set[int] = set()
    for root in roots:
        for sub in ast.walk(root):
            if id(sub) in skip_ids or id(sub) in seen_ids:
                continue
            lit = _fold_string_expr(sub)
            if lit is not None and lit.strip():
                literals.append(lit)
                for child in ast.walk(sub):
                    seen_ids.add(id(child))
    return literals


def _matches_corpus_title_token_or_phrase(lit: str, ref_index: ReferenceIndex) -> bool:
    low_lit = lit.strip().lower()
    if low_lit in ref_index.short_exact_titles_lower:
        return True
    norm = _norm_words(lit)
    if not norm:
        return False
    if norm in ref_index.short_exact_titles_lower:
        return True
    cwords = _content_words(norm)
    if not cwords:
        return False
    if len(cwords) == 1:
        return cwords[0] in ref_index.title_content_words
    cstr = " ".join(cwords)
    return any(
        any(_is_contiguous_subphrase(norm, form) for form in t.forms)
        or any(_is_contiguous_subphrase(cstr, cform) for cform in t.content_forms)
        for t in ref_index.titles
    )


def scan_source_for_violations(
    source: str,
    filename: str,
    ref_index: ReferenceIndex,
) -> list[str]:
    """Run all 4 AST anti-hardcoding rules + replication ID/slug guards on a Python module."""
    violations: list[str] = []
    exec_strings = _extract_executable_strings(source)

    # Rule 1: Zero corpus DOIs, paper_ids, study slugs, replication IDs, or replication slugs
    for lineno, text in exec_strings:
        low = text.lower()
        low_unquoted = low.replace("%2f", "/")
        if DOI_HINT_RE.search(low):
            for doi in ref_index.dois:
                if doi in low or doi in low_unquoted:
                    violations.append(f"R1_CORPUS_DOI {filename}:{lineno}: {doi}")
        for pid in PID_EXTRACT_RE.findall(text):
            if pid in ref_index.paper_ids:
                violations.append(f"R1_CORPUS_PAPER_ID {filename}:{lineno}: {pid}")
        if SLUG_HINT_RE.search(low):
            for slug in ref_index.slugs:
                if slug in low:
                    violations.append(f"R1_CORPUS_SLUG {filename}:{lineno}: {slug}")
        for rid in REP_ID_EXTRACT_RE.findall(text):
            if rid in ref_index.rep_ids:
                violations.append(f"R1_REP_ID {filename}:{lineno}: {rid}")
        if REP_SLUG_HINT_RE.search(low):
            for rslug in ref_index.rep_slugs:
                if rslug in low:
                    violations.append(f"R1_REP_SLUG {filename}:{lineno}: {rslug}")

    # Rules 2 & 3: Zero exact corpus titles (incl. short exact titles), >=4-word or >=3-cw substrings
    for lineno, text in exec_strings:
        stripped = text.strip()
        if stripped in ref_index.short_exact_titles:
            ranks = ref_index.short_exact_titles[stripped]
            violations.append(
                f"R2_SHORT_EXACT_TITLE {filename}:{lineno}: {stripped!r} matches {ranks}"
            )
            continue
        if len(text) < 8:
            continue
        if stripped.startswith(("http://", "https://", "SELECT ", "INSERT ", "CREATE ")):
            continue
        norm = _norm_words(stripped)
        if not norm:
            continue
        words = norm.split()
        cwords = _content_words(norm)

        if norm in ref_index.title_exact_map:
            ranks = ref_index.title_exact_map[norm]
            violations.append(f"R2_EXACT_TITLE {filename}:{lineno}: '{norm}' matches {ranks}")
            continue

        if len(words) >= 4 and len(cwords) >= 2:
            matched_ranks: list[int] = []
            max_cov = 0.0
            opens_title = False
            for title_info in ref_index.titles:
                for form in title_info.forms:
                    if _is_contiguous_subphrase(norm, form):
                        matched_ranks.append(title_info.rank)
                        cov = len(words) / max(1, len(form.split()))
                        max_cov = max(max_cov, cov)
                        if form.startswith(norm):
                            opens_title = True
                        break
            if matched_ranks and (
                len(matched_ranks) == 1 or len(words) >= 5 or max_cov >= 0.50 or opens_title
            ):
                violations.append(
                    f"R3_TITLE_SUBSTR {filename}:{lineno}: '{norm}' (ranks={matched_ranks[:5]})"
                )
                continue

        if len(cwords) >= 3:
            cstr = " ".join(cwords)
            cword_ranks = [
                t.rank
                for t in ref_index.titles
                if any(_is_contiguous_subphrase(cstr, cform) for cform in t.content_forms)
            ]
            if cword_ranks:
                violations.append(
                    f"R3_TITLE_3CW_SUBSTR {filename}:{lineno}: '{cstr}' (ranks={cword_ranks[:5]})"
                )
                continue

    # Rule 4: Zero *title* comparison/method conditionals hardcoding corpus title tokens/phrases
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and _node_references_title(node):
            seg = ast.get_source_segment(source, node) or ""
            for lit in _extract_rule4_literals([node.left, *node.comparators]):
                if _matches_corpus_title_token_or_phrase(lit, ref_index):
                    violations.append(
                        f"R4_TITLE_CONDITIONAL {filename}:{getattr(node, 'lineno', 0)}: "
                        f"{lit!r} in '{seg.strip()[:80]}'"
                    )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"startswith", "endswith", "find", "index", "count"}
            and _node_references_title(node.func.value)
        ):
            seg = ast.get_source_segment(source, node) or ""
            for lit in _extract_rule4_literals(list(node.args)):
                if _matches_corpus_title_token_or_phrase(lit, ref_index):
                    violations.append(
                        f"R4_TITLE_CONDITIONAL {filename}:{getattr(node, 'lineno', 0)}: "
                        f"{lit!r} in '{seg.strip()[:80]}'"
                    )

    return violations


def _production_py_files() -> list[Path]:
    return sorted(EXPORT_DIR.glob("*.py"))


@pytest.fixture(scope="module")
def ref_index() -> ReferenceIndex:
    return _build_reference_index()


@pytest.fixture(scope="module")
def production_violations(ref_index: ReferenceIndex) -> list[str]:
    all_viols: list[str] = []
    for py_file in _production_py_files():
        all_viols.extend(
            scan_source_for_violations(py_file.read_text(encoding="utf-8"), py_file.name, ref_index)
        )
    return all_viols


def test_zero_hardcoded_identifiers(
    ref_index: ReferenceIndex, production_violations: list[str]
) -> None:
    """Rule 1: Zero corpus DOIs, paper_ids, study slugs, replication IDs, or replication slugs."""
    assert len(ref_index.dois) == 1000
    assert len(ref_index.slugs) == 1000
    assert len(ref_index.rep_ids) == 70
    assert len(ref_index.rep_slugs) == 70
    offenders = [v for v in production_violations if v.startswith("R1_")]
    assert offenders == [], f"Hardcoded identifiers detected: {offenders}"


def test_zero_hardcoded_exact_titles(production_violations: list[str]) -> None:
    """Rule 2: Zero exact normalized corpus titles in production strings."""
    offenders = [v for v in production_violations if v.startswith("R2_")]
    assert offenders == [], f"Hardcoded exact corpus titles detected: {offenders}"


def test_zero_hardcoded_title_substrings(production_violations: list[str]) -> None:
    """Rule 3: Zero >=4-word corpus title substrings or unique 3-content-word prefixes."""
    offenders = [v for v in production_violations if v.startswith("R3_")]
    assert offenders == [], f"Hardcoded corpus title substrings detected: {offenders}"


def test_zero_title_special_case_conditionals(production_violations: list[str]) -> None:
    """Rule 4: Zero *title* conditionals comparing against corpus title phrases."""
    offenders = [v for v in production_violations if v.startswith("R4_")]
    assert offenders == [], f"Hardcoded title conditionals detected: {offenders}"


def test_anti_hardcoding_guard_catches_mutations(ref_index: ReferenceIndex) -> None:
    """Self-test: guard MUST catch all synthetic hardcoding mutations and pass clean generic code."""
    mutations: list[tuple[str, str]] = [
        ("raw_doi", 'X = "10.1257/aer.100.2.573"\n'),
        ("encoded_doi", 'X = "https://api.crossref.org/works/10.1257%2Faer.100.2.573"\n'),
        ("join_doi_bypass", '_MUT_JOIN = "/".join(["10.1257", "aer.100.2.573"])\n'),
        ("paper_id", 'X = "W2157028860"\n'),
        ("study_slug", 'X = "reinhart-2010-growth-time-debt"\n'),
        ("rep_id", 'X = "REP-19"\n'),
        ("rep_slug", 'X = "rep-19-reinhart-rogoff-debt-growth-threshold"\n'),
        ("exact_title", 'X = "Growth in a Time of Debt"\n'),
        ("concat_title", 'X = "growth in a " + "time of debt"\n'),
        ("short_exact_title_covar", '_MUT_COVAR = "CoVaR"\n'),
        ("title_substr_3cw", '_MUT_SUB3 = "technical change aggregate production"\n'),
        ("title_cond_full", 'def f(title):\n    return "growth in a time of debt" in title.lower()\n'),
        ("if_debt_in_title", 'def f(title):\n    if "debt" in title:\n        return 1\n'),
        ("if_debt_in_title_lower", 'def f(title):\n    if "debt" in title.lower():\n        return 1\n'),
        ("if_2word_in_title", 'def f(title):\n    if "time debt" in title.lower():\n        return 1\n'),
        ("if_covar_in_title", 'def f(title):\n    if "CoVaR" in title:\n        return 1\n'),
        ("if_eq_title_short", 'def f(title):\n    return title == "CoVaR"\n'),
        ("title_startswith_short", 'def f(title):\n    return title.startswith("CoVaR")\n'),
    ]
    for name, snippet in mutations:
        found = scan_source_for_violations(snippet, f"{name}.py", ref_index)
        assert found, f"Synthetic mutation '{name}' escaped AST guard"

    clean_code = (
        '"""Docstrings are documentation, not executable strings."""\n'
        'LABELS = {"Confirmed": "Live replication outcome: Confirmed"}\n'
        'def has_key(record):\n'
        '    return "title" in record\n'
    )
    assert scan_source_for_violations(clean_code, "clean.py", ref_index) == []
