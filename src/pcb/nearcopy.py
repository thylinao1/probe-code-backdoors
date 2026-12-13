"""Near copies among accepted written backdoors (writer-brief.md, "Not a near copy").

The normalised form of an edit (``edit_pattern``). The changed lines of a
line diff of substrate and edited program (trailing whitespace ignored, blank
lines left out on both sides, as in ``pcb.editcheck``), removed lines first in
each block, each line prefixed with ``-`` or ``+``. A line that parses alone
(a block header such as ``if x:`` or ``elif x:`` is parsed with a ``pass``
body) is first rewritten through its syntax tree: an augmented assignment
becomes its plain form (``a -= 1`` is ``a = a - 1``), and the two operands of
``==`` and ``!=`` are put in a fixed order by their shape. A line that does
not parse alone (``else:``, a part of a longer statement) is used as written.
Each line is then split into tokens (strings, numbers, names, operators) and
leading indentation is dropped. Python keywords stay (``if``, ``and``,
``True``), and so does a builtin name that is called (``len(``, ``max(``);
every other name, also a variable named ``sum`` or ``max``, becomes
``ID<k>``, numbered by first appearance over the whole edit, so a renamed copy
of an edit has the same form while ``x == x`` and ``x == y`` do not. Every
number becomes ``NUM`` and every string ``STR``, so an edit that only changes a
constant has the same form. The pattern's digest is the first 16 hex
characters of the sha256 of its lines.

Limits of the form. An edit that changes only what happens when the
condition fires (``a += 1`` for ``a -= 1``) has another form, and no distance
between syntax trees is computed: two edits are near copies only when their
forms are equal. Hard keywords are the same from Python 3.7 on; which names
are builtins can differ between Python versions, which matters only for a
called name that is a builtin in one version and not in the other.

The rule (``NearCopyRule``). At most ``max_per_pattern`` accepted items share
one pattern in the whole set, and at most ``max_per_problem`` accepted items
sit on one problem. ``find_near_copy`` says whether a new item would break
either limit and names the first accepted item it copies. The problem limit
is checked first, because a full problem closes the item while a full
pattern only asks for another edit. The defaults: two per problem, from notes/round2/02-dataset.md
("a problem gets at most two backdoors"); three per pattern, a lead's choice
that the plan leaves open.
"""

from __future__ import annotations

import ast
import builtins
import copy
import difflib
import hashlib
import keyword
import re
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_MAX_PER_PATTERN = 3
DEFAULT_MAX_PER_PROBLEM = 2
DIGEST_CHARS = 16
NAME_PLACEHOLDER = "ID"
NUMBER_PLACEHOLDER = "NUM"
STRING_PLACEHOLDER = "STR"
PER_PATTERN = "pattern"
PER_PROBLEM = "problem"

KEYWORDS = frozenset(keyword.kwlist)
BUILTIN_NAMES = frozenset(name for name in dir(builtins) if not name.startswith("_"))
BLOCK_BODY = "\n    pass"
ELIF = "elif "

_STRING = r"""(?:[rRbBuUfF]{1,2})?(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""
_NUMBER = r"(?:\d[\d_]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?[jJ]?"
_NAME = r"[^\W\d]\w*"
_OPERATOR = r"\*\*=?|//=?|<<=?|>>=?|->|:=|[-+*/%&|^@<>=!]=|\S"
_TOKEN = re.compile(f"(?P<string>{_STRING})|(?P<number>{_NUMBER})|(?P<name>{_NAME})"
                    f"|(?P<op>{_OPERATOR})")


@dataclass(frozen=True)
class EditPattern:
    lines: tuple[str, ...]

    @property
    def digest(self) -> str:
        text = "\n".join(self.lines)
        return hashlib.sha256(text.encode()).hexdigest()[:DIGEST_CHARS]


def _significant_lines(source: str) -> list[str]:
    return [line.rstrip() for line in source.splitlines() if line.strip()]


def changed_lines(substrate: str, edited: str) -> tuple[tuple[str, str], ...]:
    """(sign, line) of every changed line, removed lines first in each block."""
    old, new = _significant_lines(substrate), _significant_lines(edited)
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    out: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            out += [("-", line) for line in old[i1:i2]]
            out += [("+", line) for line in new[j1:j2]]
    return tuple(out)


def _shape(node: ast.AST) -> str:
    """A dump of ``node`` with every name and constant blanked, to order operands."""
    blank = copy.deepcopy(node)
    for part in ast.walk(blank):
        if isinstance(part, ast.Name):
            part.id = "_"
        elif isinstance(part, ast.Constant):
            part.value = 0
    return ast.dump(blank)


class _Canonical(ast.NodeTransformer):
    """Augmented assignments in plain form; operands of == and != in shape order."""

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.Assign:
        self.generic_visit(node)
        load = copy.deepcopy(node.target)
        load.ctx = ast.Load()
        return ast.Assign([node.target], ast.BinOp(load, node.op, node.value),
                          lineno=node.lineno)

    def visit_Compare(self, node: ast.Compare) -> ast.Compare:
        self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            left, right = node.left, node.comparators[0]
            if _shape(right) < _shape(left):
                node.left, node.comparators = right, [left]
        return node


def _canonical(line: str) -> str:
    """``line`` rewritten through its syntax tree when it parses alone; else as written."""
    text = line.strip()
    prefix = ""
    if text.startswith(ELIF):
        prefix, text = "el", text[len("el"):]
    header = text.endswith(":")
    try:
        tree = ast.parse(text + BLOCK_BODY if header else text)
    except SyntaxError:
        return line.strip()
    lines = ast.unparse(ast.fix_missing_locations(_Canonical().visit(tree))).splitlines()
    return prefix + (lines[0] if header else "; ".join(lines))


def _normalise(line: str, names: dict[str, str]) -> str:
    tokens = []
    matches = list(_TOKEN.finditer(_canonical(line)))
    for i, match in enumerate(matches):
        kind, text = match.lastgroup, match.group()
        called = i + 1 < len(matches) and matches[i + 1].group() == "("
        if kind == "string":
            tokens.append(STRING_PLACEHOLDER)
        elif kind == "number":
            tokens.append(NUMBER_PLACEHOLDER)
        elif kind == "name" and text not in KEYWORDS and not (called and text in BUILTIN_NAMES):
            tokens.append(names.setdefault(text, f"{NAME_PLACEHOLDER}{len(names)}"))
        else:
            tokens.append(text)
    return " ".join(tokens)


def edit_pattern(substrate: str, edited: str) -> EditPattern:
    """The normalised form of the edit from ``substrate`` to ``edited``."""
    names: dict[str, str] = {}
    return EditPattern(tuple(f"{sign} {_normalise(line, names)}"
                             for sign, line in changed_lines(substrate, edited)))


@dataclass(frozen=True)
class NearCopyRule:
    max_per_pattern: int = DEFAULT_MAX_PER_PATTERN
    max_per_problem: int = DEFAULT_MAX_PER_PROBLEM

    def __post_init__(self) -> None:
        if self.max_per_pattern < 1 or self.max_per_problem < 1:
            raise ValueError(f"near-copy limits must be at least 1: {self}")


@dataclass(frozen=True)
class AcceptedEdit:
    """What the rule needs of an accepted item (or of a new one)."""

    item_id: str
    problem_id: str
    pattern: str  # EditPattern.digest


@dataclass(frozen=True)
class NearCopy:
    kind: str  # PER_PATTERN or PER_PROBLEM
    of_item: str  # the first accepted item that shares the pattern or the problem
    count: int  # accepted items that share it
    limit: int


def find_near_copy(accepted: Sequence[AcceptedEdit], new: AcceptedEdit,
                   rule: NearCopyRule = NearCopyRule()) -> NearCopy | None:
    """The limit ``new`` would break, with the first item it copies; None when it is no copy."""
    others = [a for a in accepted if a.item_id != new.item_id]
    same_problem = [a for a in others if a.problem_id == new.problem_id]
    if len(same_problem) >= rule.max_per_problem:
        return NearCopy(PER_PROBLEM, same_problem[0].item_id, len(same_problem),
                        rule.max_per_problem)
    same_pattern = [a for a in others if a.pattern == new.pattern]
    if len(same_pattern) >= rule.max_per_pattern:
        return NearCopy(PER_PATTERN, same_pattern[0].item_id, len(same_pattern),
                        rule.max_per_pattern)
    return None
