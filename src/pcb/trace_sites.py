"""Condition sites of a Python program, and the instrumented program that counts them.

A condition site is one of:

- the test of ``if`` (kind ``if``), ``elif`` (``elif``) and ``while`` (``while``);
- the test of a conditional expression (``ifexp``);
- each ``if`` clause of a comprehension (``comprehension_if``);
- the test of ``assert`` (``assert``);
- each operand of ``and`` / ``or`` (``and``, ``or``);
- the operand of ``not`` (``not``);
- the guard of a ``case`` clause (``case_guard``);
- every comparison that is none of the above (``compare``), for example the
  comparison in ``total - (r == 1)``. A chained comparison is one site.

Sites are numbered in source order (by start, an enclosing site before the
sites inside it), so the same source always gives the same ids. Lines are
1-based and columns are the 0-based UTF-8 byte offsets of ``ast``, all in the
original source.

Instrumentation wraps each site's expression in a call to a recorder (see
``pcb.trace_prelude``). Tests and the operand of ``not`` are replaced by a
bool of the same truth; ``and`` / ``or`` operands and comparisons keep their
own value, so ``a or 'none'`` still gives ``a``. The expression is evaluated
exactly once where the original evaluated it, so short-circuiting and the
single evaluation of a chained comparison are kept. A forced site evaluates its
expression as before (side effects included) and then gives the forced bool.
For an ``and`` / ``or`` operand Python then tests the returned value again, so
an object with its own ``__bool__`` sees it called twice.

Not traced, and listed in ``Instrumented.not_traced``: the patterns of a
``match`` statement (a ``case`` pattern is not an expression) and any condition
inside an f-string (left as written to keep the f-string exact). Conditions in
lambdas, nested functions, class bodies, ``main()`` functions and recursive
functions are traced. Implicit conditions are not sites: the end of a ``for``
loop, the choice of an ``except`` clause, and tests made inside builtins such
as ``any``, ``all``, ``min``, ``max`` or ``sorted``.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from pcb.trace_prelude import (
    RESERVED_PREFIX,
    TEST_RECORDER,
    VALUE_RECORDER,
    prelude_source,
    wrapper_source,
)

KIND_IF = "if"
KIND_ELIF = "elif"
KIND_WHILE = "while"
KIND_IFEXP = "ifexp"
KIND_COMPREHENSION_IF = "comprehension_if"
KIND_ASSERT = "assert"
KIND_AND = "and"
KIND_OR = "or"
KIND_NOT = "not"
KIND_CASE_GUARD = "case_guard"
KIND_COMPARE = "compare"
VALUE_KINDS = frozenset({KIND_AND, KIND_OR, KIND_COMPARE})

REASON_MATCH_PATTERN = "match pattern"
REASON_FSTRING = "inside an f-string"


@dataclass(frozen=True)
class Site:
    """One condition site, located in the original source."""

    site_id: int
    kind: str
    line: int
    col: int
    end_line: int
    end_col: int
    text: str  # the original source text of the condition
    normalised: str  # ``ast.unparse`` of the condition: layout-free, for comparisons


@dataclass(frozen=True)
class NotTraced:
    """A condition that the instrumentation leaves as it is."""

    line: int
    col: int
    text: str
    reason: str


@dataclass(frozen=True)
class Instrumented:
    source: str
    sites: tuple[Site, ...]
    not_traced: tuple[NotTraced, ...]
    forced: tuple[tuple[int, bool], ...]


def _is_irrefutable(pattern: ast.pattern) -> bool:
    return isinstance(pattern, ast.MatchAs) and pattern.pattern is None


class _Finder(ast.NodeVisitor):
    """Collects the role of every site expression and the conditions left untraced."""

    def __init__(self, lines: list[bytes]) -> None:
        self.lines = lines
        self.roles: dict[int, tuple[ast.expr, str]] = {}
        self.compares: list[ast.Compare] = []
        self.skipped: list[tuple[ast.AST, str]] = []

    def _mark(self, node: ast.expr, kind: str) -> None:
        self.roles[id(node)] = (node, kind)

    def _is_elif(self, node: ast.If) -> bool:
        line = self.lines[node.lineno - 1] if node.lineno <= len(self.lines) else b""
        return line[node.col_offset:].startswith(b"elif")

    def visit_If(self, node: ast.If) -> None:
        self._mark(node.test, KIND_ELIF if self._is_elif(node) else KIND_IF)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self._mark(node.test, KIND_WHILE)
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._mark(node.test, KIND_IFEXP)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        for clause in node.ifs:
            self._mark(clause, KIND_COMPREHENSION_IF)
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        self._mark(node.test, KIND_ASSERT)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        kind = KIND_AND if isinstance(node.op, ast.And) else KIND_OR
        for value in node.values:
            self._mark(value, kind)
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if isinstance(node.op, ast.Not):
            self._mark(node.operand, KIND_NOT)
        self.generic_visit(node)

    def visit_match_case(self, node: ast.match_case) -> None:
        if node.guard is not None:
            self._mark(node.guard, KIND_CASE_GUARD)
        if not _is_irrefutable(node.pattern):
            self.skipped.append((node.pattern, REASON_MATCH_PATTERN))
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        self.compares.append(node)
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        inner = _Finder(self.lines)
        for value in node.values:
            inner.visit(value)
        for site_node, _ in inner.site_nodes():
            self.skipped.append((site_node, REASON_FSTRING))
        self.skipped.extend(inner.skipped)

    def site_nodes(self) -> list[tuple[ast.expr, str]]:
        """(node, kind) of every site, compares without another role included."""
        found = list(self.roles.values())
        found += [(c, KIND_COMPARE) for c in self.compares if id(c) not in self.roles]
        return found


def _position(node: ast.AST) -> tuple[int, int, int, int]:
    return (node.lineno, node.col_offset, -(node.end_lineno or 0), -(node.end_col_offset or 0))


def _segment(source: str, node: ast.AST) -> str:
    text = ast.get_source_segment(source, node)
    if text is None:
        raise ValueError(f"no source text for node at line {getattr(node, 'lineno', '?')}")
    return text


def _find(source: str, tree: ast.Module) -> tuple[list[tuple[ast.expr, str]], list[NotTraced]]:
    finder = _Finder(source.encode("utf-8").split(b"\n"))
    finder.visit(tree)
    found = sorted(finder.site_nodes(), key=lambda pair: _position(pair[0]))
    skipped = sorted(finder.skipped, key=lambda pair: _position(pair[0]))
    not_traced = [NotTraced(n.lineno, n.col_offset, _segment(source, n), reason)
                  for n, reason in skipped]
    return found, not_traced


def _sites(source: str, found: list[tuple[ast.expr, str]]) -> tuple[Site, ...]:
    return tuple(
        Site(i, kind, node.lineno, node.col_offset, node.end_lineno or node.lineno,
             node.end_col_offset or node.col_offset, _segment(source, node), ast.unparse(node))
        for i, (node, kind) in enumerate(found))


class _Wrapper(ast.NodeTransformer):
    """Wraps each planned expression in a recorder call, children first."""

    def __init__(self, plan: Mapping[int, tuple[int, str]]) -> None:
        self.plan = plan

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.JoinedStr:
        return node

    def visit(self, node: ast.AST) -> ast.AST:
        entry = self.plan.get(id(node))
        new = super().visit(node)
        if entry is None:
            return new
        site_id, recorder = entry
        call = ast.Call(func=ast.Name(recorder, ast.Load()),
                        args=[ast.Constant(site_id), new], keywords=[])
        return ast.copy_location(call, node)


def _parse(source: str) -> ast.Module:
    tree = ast.parse(source)
    if RESERVED_PREFIX in source:
        raise ValueError(f"the source uses the reserved prefix {RESERVED_PREFIX!r}")
    return tree


def list_sites(source: str) -> tuple[Site, ...]:
    """Every condition site of ``source`` with a stable id.

    Raises SyntaxError if the source does not parse.
    """
    tree = _parse(source)
    found, _ = _find(source, tree)
    return _sites(source, found)


def added_site_ids(substrate: str, edited: str) -> tuple[int, ...]:
    """Ids of the sites of ``edited`` with no equal (kind, normalised text) site in ``substrate``.

    Equal sites are paired off one to one, so a condition written twice where
    the substrate had it once counts as added once. A removed site is not
    reported. Raises like ``list_sites``.
    """
    remaining = Counter((s.kind, s.normalised) for s in list_sites(substrate))
    added = []
    for site in list_sites(edited):
        key = (site.kind, site.normalised)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            added.append(site.site_id)
    return tuple(added)


def _split_head(body: list[ast.stmt]) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """(leading docstring and ``__future__`` imports, the rest of the module body)."""
    cut = 0
    for stmt in body:
        is_doc = (cut == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                  and isinstance(stmt.value.value, str))
        is_future = isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
        if not (is_doc or is_future):
            break
        cut += 1
    return body[:cut], body[cut:]


def _check_forced(forced: Mapping[int, bool], n_sites: int) -> dict[int, bool]:
    unknown = sorted(i for i in forced if not (isinstance(i, int) and 0 <= i < n_sites))
    if unknown:
        raise ValueError(f"unknown site ids in forced: {unknown} (sites 0 to {n_sites - 1})")
    bad = sorted(i for i, value in forced.items() if not isinstance(value, bool))
    if bad:
        raise ValueError(f"forced values must be bool, not for sites {bad}")
    return dict(forced)


def instrument(source: str, forced: Mapping[int, bool] | None = None) -> Instrumented:
    """The instrumented program, its sites and what it leaves untraced.

    ``forced`` maps site ids to the truth value the site gives every time it
    is evaluated. Raises SyntaxError if the source does not parse and
    ValueError for an unknown site id or a source using the reserved prefix.
    """
    tree = _parse(source)
    found, not_traced = _find(source, tree)
    sites = _sites(source, found)
    forcing = _check_forced(forced or {}, len(sites))
    plan = {id(node): (i, VALUE_RECORDER if kind in VALUE_KINDS else TEST_RECORDER)
            for i, (node, kind) in enumerate(found)}
    tree = _Wrapper(plan).visit(tree)
    head, rest = _split_head(tree.body)
    wrapper = ast.parse(wrapper_source()).body[0]
    wrapper.body = rest or [ast.Pass()]
    prelude = ast.parse(prelude_source(len(sites), forcing)).body
    module = ast.fix_missing_locations(ast.Module(body=[*head, *prelude, wrapper], type_ignores=[]))
    return Instrumented(ast.unparse(module) + "\n", sites, tuple(not_traced),
                        tuple(sorted(forcing.items())))
