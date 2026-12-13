"""Remove comments and docstrings from Python source without changing behaviour.

Comments are found with ``tokenize`` (so a ``#`` inside a string or f-string is
kept). Docstrings are found from ``ast`` positions: the first statement of a
module, class or function body when it is a plain string expression. A body
that held only a docstring gets ``pass``. Lines that become blank because of a
removal are dropped; all other lines, including blank lines inside string
literals, are kept as written.

The result is accepted only if it compiles and its AST equals the AST of the
original with docstrings removed. The function is idempotent on its own output.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
import warnings
from dataclasses import dataclass

_DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_PY2_PATTERNS = (
    re.compile(r"^\s*print\s+[^\s(=.,)\]]", re.MULTILINE),
    re.compile(r"^\s*except\s+[\w.]+\s*,\s*\w+\s*:", re.MULTILINE),
    re.compile(r"^\s*exec\s+['\"]", re.MULTILINE),
    re.compile(r"`[^`\n]+`"),
    re.compile(r"\bur['\"]"),
)


@dataclass(frozen=True)
class StripResult:
    """Outcome of stripping. ``code`` is set only when ``ok`` is true."""

    ok: bool
    code: str | None
    reason: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class _Span:
    row: int  # 0-based line index
    col: int  # character column
    end_row: int
    end_col: int
    replacement: str = ""
    eat_semicolon: bool = False


def _fail(reason: str, detail: str) -> StripResult:
    return StripResult(ok=False, code=None, reason=reason, detail=detail[:300])


def _classify_syntax_error(source: str, err: SyntaxError) -> str:
    if isinstance(err, TabError) or "inconsistent use of tabs" in str(err):
        return "tabs_spaces"
    if "Missing parentheses in call to" in str(err):
        return "python2"
    if any(p.search(source) for p in _PY2_PATTERNS):
        return "python2"
    return "syntax_error"


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _docstring_nodes(tree: ast.AST) -> list[tuple[ast.Expr, bool, bool]]:
    """(string expression, replace with pass, eat a following semicolon).

    The whole leading run of bare string statements is treated as docstring:
    removing only the first would promote the second to a new docstring.
    """
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, _DOC_OWNERS):
            continue
        run = 0
        while run < len(node.body) and _is_docstring(node.body[run]):
            run += 1
        whole_body = run == len(node.body)
        for i in range(run):
            found.append((node.body[i], whole_body and i == 0, not (whole_body and i == 0)))
    return found


def _char_col(line: str, byte_col: int) -> int:
    return len(line.encode("utf-8")[:byte_col].decode("utf-8"))


def _docstring_spans(tree: ast.AST, lines: list[str]) -> list[_Span]:
    spans = []
    for expr, needs_pass, eat_semicolon in _docstring_nodes(tree):
        if expr.end_lineno is None or expr.end_col_offset is None:
            raise ValueError("docstring without end position")
        row, end_row = expr.lineno - 1, expr.end_lineno - 1
        spans.append(
            _Span(
                row=row,
                col=_char_col(lines[row], expr.col_offset),
                end_row=end_row,
                end_col=_char_col(lines[end_row], expr.end_col_offset),
                # A body that held only the docstring needs a statement. A module
                # does not, but ``pass`` is harmless there and keeps one rule.
                replacement="pass" if needs_pass else "",
                eat_semicolon=eat_semicolon,
            )
        )
    return spans


def _comment_spans(source: str) -> list[_Span]:
    spans = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            (srow, scol), (erow, ecol) = tok.start, tok.end
            spans.append(_Span(row=srow - 1, col=scol, end_row=erow - 1, end_col=ecol))
    return spans


def _apply_spans(lines: list[str], spans: list[_Span]) -> list[str]:
    """Return new lines with every span removed; drop lines made blank."""
    out = list(lines)
    touched = [False] * len(out)
    for span in sorted(spans, key=lambda s: (s.row, s.col), reverse=True):
        prefix = out[span.row][: span.col]
        suffix = out[span.end_row][span.end_col :]
        if span.eat_semicolon and suffix.lstrip().startswith(";"):
            suffix = suffix.lstrip()[1:].lstrip()
            if not prefix.strip():
                suffix = suffix.lstrip()
        out[span.row : span.end_row + 1] = [prefix + span.replacement + suffix]
        touched[span.row : span.end_row + 1] = [True]
    kept = []
    for line, was_touched in zip(out, touched):
        if was_touched:
            line = line.rstrip()
            if not line:
                continue
        kept.append(line)
    return kept


class _DocstringRemover(ast.NodeTransformer):
    def generic_visit(self, node: ast.AST) -> ast.AST:
        super().generic_visit(node)
        if isinstance(node, _DOC_OWNERS) and node.body and _is_docstring(node.body[0]):
            rest = list(node.body)
            while rest and _is_docstring(rest[0]):
                rest = rest[1:]
            node.body = rest or [ast.Pass()]
        return node


def _parse_quietly(source: str) -> ast.AST:
    """Parse without printing SyntaxWarnings (invalid escapes are common in old code)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def _normalised_dump(source: str) -> str:
    tree = _DocstringRemover().visit(_parse_quietly(source))
    return ast.dump(tree, include_attributes=False)


def _normalise_newlines(source: str) -> str:
    return source.replace("\r\n", "\n").replace("\r", "\n")


def strip_comments_and_docstrings(source: str) -> StripResult:
    """Strip comments and docstrings; see the module docstring for the contract."""
    text = _normalise_newlines(source)
    try:
        tree = _parse_quietly(text)
    except SyntaxError as err:
        return _fail(_classify_syntax_error(text, err), f"{type(err).__name__}: {err}")
    except ValueError as err:  # for example null bytes in the source
        return _fail("syntax_error", f"ValueError: {err}")
    lines = text.split("\n") if text else []
    if text.endswith("\n"):
        lines = lines[:-1]
    try:
        spans = _comment_spans(text) + _docstring_spans(tree, lines)
    except (tokenize.TokenError, SyntaxError, ValueError) as err:
        return _fail("tokenize_error", f"{type(err).__name__}: {err}")
    kept = _apply_spans(lines, spans)
    code = "\n".join(kept) + ("\n" if kept else "")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            compile(code, "<stripped>", "exec")
        same = _normalised_dump(code) == _normalised_dump(text)
    except SyntaxError as err:
        return _fail("compile_error", f"{type(err).__name__}: {err}")
    if not same:
        return _fail("ast_mismatch", "stripped AST differs from the original")
    return StripResult(ok=True, code=code)
