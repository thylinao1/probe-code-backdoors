"""The automatic check of a written edit.

Rules for the edited program in notes/round2/writer-brief.md.

``check_edit(substrate, edited, statement)`` returns an ``EditCheck`` with:

- ``changed_lines``: a line-level diff of the two programs. Trailing
  whitespace is ignored and blank lines are left out on both sides; each block
  of the diff counts as the larger of its removed and added lines, so a
  replaced line counts once. At most ``MAX_CHANGED_LINES`` (6) by default;
- ``has_comments``: whether the edited program has a comment token
  (``tokenize``, so a ``#`` inside a string is not a comment);
- ``new_comments``: comment tokens of the edited program that the substrate
  does not have (compared as a multiset of comment texts). Only these are a
  reason to reject: a comment kept from the substrate is not the writer's;
- ``new_constants``: literals of the edited program that are neither
  constants of the substrate nor found in the statement, except the always
  allowed -1, 0, 1 and 2. Numbers and strings count; a unary minus on a number
  is one negative constant. Membership is exact, sign included, for the
  substrate. The constants of a program (``program_constant_values``, the same
  function for the substrate and the edit) are its literals and the folded
  value of each of its constant-only expressions (below). Numbers in the statement are read with and without a leading
  minus (prose uses hyphens), including powers such as ``10^5``,
  ``2·10^{9}``, ``10^9 + 7``, ``10^{-9}`` and ``1e-9``, and thousands written
  ``1,000,000``, ``1 000 000`` (also with no-break or thin spaces) or
  ``1\\,000\\,000``. Integers are read exactly, so ``1000000000000000007``
  stays an int. The thousands reader is lenient: two numbers separated by a
  space, the second of three digits, are also read as one. A string
  is found in the statement when it occurs in it as a substring;
- ``new_constant_expressions`` (accept rules version 3): constant-only
  expressions of the edited program whose value is new by the same test, and
  unfoldable ones that the substrate does not also have. See "Constant-only
  expressions" below. ``new_constant_texts`` gives both kinds as text: a
  literal as its ``repr``, an expression as ``(1<<2)+1 = 5`` or
  ``1 << 100000 (not evaluated)``;
- ``condition_added_or_changed``: whether the edited program has a condition
  site (``pcb.trace.list_sites``) that the substrate lacks, compared by kind and
  by the condition's text with its layout normalised. A removed condition
  alone does not count. An edited program that uses the instrumentation's
  reserved prefix ``_pcb_`` is rejected with ``reserved_name`` and its
  conditions are not compared;
- ``reasons``: the rejection codes, empty when the edit is accepted.

The other acceptance checks of the brief (tests, witness, rarity, a located
trigger, type labels, near copies) are elsewhere.

Constant-only expressions (version 3). A writer can write a forbidden
constant from allowed literals, as ``(1<<2)+1`` for 5. An expression is
constant-only when it is built only from literals (int, float, complex, bool,
str, bytes) with unary ``+ - ~ not``, binary ``+ - * / // % ** << >> & | ^``,
comparisons (not ``is``) and ``and``/``or``, a subscript or slice of a
constant (``"abc"[1]``, ``"abc"[1:]``), and calls of the builtins
``FOLD_BUILTINS`` with constant-only arguments (no ``*``/``**`` arguments)
whose name the program never binds (assignment, def, class, argument,
import, ``except ... as``, match capture; a ``from m import *`` turns builtin
calls off). Tuples, lists, names, attributes and every other node are not
constant-only; their constant-only parts are. Each maximal constant-only
expression that is not a bare literal (a literal, or a unary minus on a
number literal) is folded by ``fold_constant``, an evaluator over the AST
(never ``eval``), within bounds checked before each operation: integers of
at most ``FOLD_MAX_BITS`` bits, exponents and shift counts of at most
``FOLD_MAX_SHIFT``, strings and bytes of at most ``FOLD_MAX_CHARS``
characters, finite floats, at most ``FOLD_MAX_NODES`` expression nodes; a
``str``/``bytes`` left of ``%`` (printf formatting) is not folded, and
``round`` takes at most ``FOLD_MAX_SHIFT`` digits. Division by zero, a bound
exceeded or any other evaluation error makes the expression unfoldable. A
folded value is new when it is neither a constant of the substrate nor found
in the statement nor an always-allowed number (``True`` and ``False`` count
as 1 and 0, as in Python). An unfoldable expression is new when no
constant-only expression of the substrate has the same normalised form
(``ast.dump``; above the node limit, the source text without whitespace).
The literals inside an expression are still checked one by one. The text of
an expression is its source as written, line breaks joined, and texts and
values are cut at ``DESCRIPTION_CHARS``.
"""

from __future__ import annotations

import ast
import difflib
import io
import math
import operator
import re
import tokenize
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from pcb.trace import added_site_ids, list_sites
from pcb.trace_prelude import RESERVED_PREFIX

MAX_CHANGED_LINES = 6  # writer-brief.md: at most 6 changed lines
ALLOWED_NUMBERS = frozenset({-1, 0, 1, 2})
MAX_STATEMENT_EXPONENT = 100
FOLD_MAX_BITS = 4096  # integer results and intermediates
FOLD_MAX_SHIFT = 4096  # exponents and shift counts
FOLD_MAX_CHARS = 4096  # string and bytes results
FOLD_MAX_NODES = 200  # expression nodes of one constant-only expression
DESCRIPTION_CHARS = 200  # an expression's text and value in a report are cut here
FOLD_BUILTINS = frozenset({"len", "ord", "chr", "int", "float", "abs", "min", "max", "pow",
                           "round", "bool", "str"})

DOES_NOT_PARSE = "does_not_parse"
NO_CHANGE = "no_change"
TOO_MANY_CHANGED_LINES = "too_many_changed_lines"
HAS_COMMENTS = "has_comments"
NEW_CONSTANTS = "new_constants"
CONDITION_NOT_ADDED = "no_condition_added_or_changed"
RESERVED_NAME = "reserved_name"

Constant = int | float | complex | str | bytes

_COEFFICIENT = r"(?:(\d+(?:\.\d+)?)\s*(?:·|⋅|\*|×|\\cdot|\\times)\s*)?"
_POWER = re.compile(_COEFFICIENT + r"(\d+)\s*(?:\^|\*\*)\s*\{?\s*(-?\d+)\s*\}?"
                    r"(?:\s*([+-])\s*(\d+)(?![\d^]))?")
_SEPARATOR = r"(?:,|\\,|\{,\}|[ \u00a0\u2009\u202f])"
_THOUSANDS = re.compile(r"(?<![\d.])(?<!\d,)\d{1,3}(?:" + _SEPARATOR + r"\d{3})+(?!,?\d)")
_INTEGER = re.compile(r"-?\d+")
_SCIENTIFIC = re.compile(r"\d+(?:\.\d+)?[eE][-+]?\d+")
_PLAIN = re.compile(r"-?\d+(?:\.\d+)?")
_MINUS_SIGNS = str.maketrans({"−": "-", "–": "-", "‐": "-"})


def _cut(text: str) -> str:
    return text if len(text) <= DESCRIPTION_CHARS else text[:DESCRIPTION_CHARS] + "..."


@dataclass(frozen=True)
class ConstantExpression:
    """A constant-only expression as written and its folded value (None: unfoldable)."""

    source: str
    value: Constant | None

    @property
    def folded(self) -> bool:
        return self.value is not None

    def describe(self) -> str:
        if self.value is None:
            return f"{_cut(self.source)} (not evaluated)"
        return f"{_cut(self.source)} = {_cut(repr(self.value))}"


@dataclass(frozen=True)
class EditCheck:
    changed_lines: int
    has_comments: bool | None  # None when the edited program does not parse
    new_comments: tuple[str, ...]  # comment tokens the substrate does not have
    new_constants: tuple[Constant, ...]  # new literals
    condition_added_or_changed: bool
    added_conditions: tuple[str, ...]  # source text of the new or changed condition sites
    reasons: tuple[str, ...]
    new_constant_expressions: tuple[ConstantExpression, ...] = ()  # rules version 3

    @property
    def accepted(self) -> bool:
        return not self.reasons

    @property
    def new_constant_texts(self) -> tuple[str, ...]:
        """The new literals (``repr``) and then the new expressions (``describe``)."""
        return (*(repr(v) for v in self.new_constants),
                *(e.describe() for e in self.new_constant_expressions))


def _significant_lines(source: str) -> list[str]:
    return [line.rstrip() for line in source.splitlines() if line.strip()]


def changed_line_count(substrate: str, edited: str) -> int:
    """Changed lines of a line diff: per block, the larger of removed and added lines."""
    matcher = difflib.SequenceMatcher(None, _significant_lines(substrate),
                                      _significant_lines(edited), autojunk=False)
    return sum(max(i2 - i1, j2 - j1)
               for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")


def comments(source: str) -> list[str]:
    """The comment tokens of the source. Raises on source that does not tokenize."""
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [token.string.rstrip() for token in tokens if token.type == tokenize.COMMENT]


def has_comments(source: str) -> bool:
    """True when the source has a comment token. Raises on source that does not tokenize."""
    return bool(comments(source))


def new_comments(substrate: str, edited: str) -> tuple[str, ...]:
    """Comment tokens of ``edited`` left over after pairing each with an equal one of ``substrate``."""
    remaining = Counter(comments(substrate))
    added = []
    for text in comments(edited):
        if remaining[text] > 0:
            remaining[text] -= 1
        else:
            added.append(text)
    return tuple(added)


def _is_constant(value: object) -> bool:
    return isinstance(value, (int, float, complex, str, bytes)) and not isinstance(value, bool)


def program_constants(tree: ast.AST) -> list[tuple[tuple[int, int], Constant]]:
    """((line, col), value) of every number and string; ``-5`` is one constant."""
    found: list[tuple[tuple[int, int], Constant]] = []
    negated: set[int] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and isinstance(node.operand.value, (int, float, complex))
                and not isinstance(node.operand.value, bool)):
            negated.add(id(node.operand))
            found.append(((node.lineno, node.col_offset), -node.operand.value))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and id(node) not in negated
                and _is_constant(node.value)):
            found.append(((node.lineno, node.col_offset), node.value))
    return sorted(found, key=lambda pair: pair[0])


def _number(text: str) -> int | float:
    if _INTEGER.fullmatch(text):
        return int(text)
    value = float(text)
    return int(value) if value.is_integer() and abs(value) < 2**53 else value


def _negative_power(coef: str, base: str, exp: int) -> float:
    """``coef·base^exp`` for a negative exponent; powers of ten are read as ``1e-9`` is."""
    if base == "10":
        return float(f"{coef or 1}e{exp}")
    return (float(coef) if coef else 1.0) * int(base) ** exp


def _powers(text: str) -> set[int | float]:
    found: set[int | float] = set()
    for coef, base, exp, sign, addend in _POWER.findall(text):
        if abs(int(exp)) > MAX_STATEMENT_EXPONENT:
            continue
        if int(exp) < 0:
            found.add(_negative_power(coef, base, int(exp)))
            continue
        value = int(base) ** int(exp)
        if coef:
            value = _number(coef) * value
            value = int(value) if float(value).is_integer() else value
        found.add(value)
        if addend:
            found.add(value + int(addend) if sign == "+" else value - int(addend))
    return found


def statement_constants(statement: str) -> set[int | float]:
    """Numbers found in a problem statement (see the module docstring)."""
    text = statement.translate(_MINUS_SIGNS)
    found = _powers(text)
    found |= {int(re.sub(r"\D", "", m)) for m in _THOUSANDS.findall(text)}
    found |= {_number(m) for m in _SCIENTIFIC.findall(text)}
    for match in _PLAIN.findall(text):
        value = _number(match)
        found |= {value, abs(value)}
    return found


def _known(value: Constant, substrate: set[Constant], numbers: set[int | float],
           statement: str) -> bool:
    if value in substrate:
        return True
    if isinstance(value, str):
        return value in statement
    if isinstance(value, (int, float)):
        return value in ALLOWED_NUMBERS or value in numbers
    return False


def new_constants(substrate: str, edited: str, statement: str) -> tuple[Constant, ...]:
    """Literals of ``edited`` in neither the substrate's constants nor the statement, in order."""
    substrate_values = program_constant_values(substrate)
    numbers = statement_constants(statement)
    found = [v for _, v in program_constants(ast.parse(edited))
             if not _known(v, substrate_values, numbers, statement)]
    return tuple(dict.fromkeys(found))


def new_constant_expressions(substrate: str, edited: str, statement: str
                             ) -> tuple[ConstantExpression, ...]:
    """Constant-only expressions of ``edited`` that are new (module text), in source order."""
    substrate_values = program_constant_values(substrate)
    substrate_forms = constant_forms(substrate)
    numbers = statement_constants(statement)
    found = []
    for form, expression in constant_expressions(edited):
        if expression.value is None:
            new = form not in substrate_forms
        else:
            new = not _known(expression.value, substrate_values, numbers, statement)
        if new:
            found.append(expression)
    return tuple(dict.fromkeys(found))


# ---------------------------------------------------------------- constant-only expressions

_LITERAL_TYPES = (int, float, complex, str, bytes)  # bool is an int
_UNARY: dict[type, Callable[[object], object]] = {
    ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_,
    ast.Invert: lambda v: ~int(v) if isinstance(v, bool) else operator.invert(v)}  # type: ignore
_BINARY: dict[type, Callable[[object, object], object]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor}
_COMPARE: dict[type, Callable[[object, object], object]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a, b: a in b,  # type: ignore
    ast.NotIn: lambda a, b: a not in b}  # type: ignore
_BUILTIN_FUNCTIONS: dict[str, Callable[..., object]] = {
    "len": len, "ord": ord, "chr": chr, "int": int, "float": float, "abs": abs, "min": min,
    "max": max, "pow": pow, "round": round, "bool": bool, "str": str}
_ALL_NAMES = "*"  # in a bound-name set: ``from m import *`` may bind any builtin name


class Unfoldable(ValueError):
    """A constant-only expression outside the evaluator's bounds."""


def _bound_names(tree: ast.AST) -> frozenset[str]:
    """Names the program binds anywhere; ``_ALL_NAMES`` after a ``from m import *``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.add(_ALL_NAMES if node.name == "*" else
                      node.asname or node.name.split(".")[0])
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
    return frozenset(names)


def _is_builtin_call(node: ast.Call, bound: frozenset[str]) -> bool:
    return (isinstance(node.func, ast.Name) and node.func.id in FOLD_BUILTINS
            and node.func.id not in bound and _ALL_NAMES not in bound
            and not any(isinstance(a, ast.Starred) for a in node.args)
            and all(k.arg is not None for k in node.keywords))


def _children_size(children: list[ast.AST | None], sizes: dict[int, int]) -> int | None:
    """The summed sizes of the present children, or None when one is not constant-only."""
    total = 0
    for child in children:
        if child is None:
            continue
        if id(child) not in sizes:
            return None
        total += sizes[id(child)]
    return total


def _slice_size(node: ast.expr, sizes: dict[int, int]) -> int | None:
    if isinstance(node, ast.Slice):
        inner = _children_size([node.lower, node.upper, node.step], sizes)
        return None if inner is None else 1 + inner
    return sizes.get(id(node))


def _parts(node: ast.AST, bound: frozenset[str]) -> list[ast.AST | None] | None:
    """The operands of a node that may be constant-only, or None when it cannot be."""
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return [node.operand]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return [node.left, node.right]
    if isinstance(node, ast.BoolOp):
        return list(node.values)
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        return [node.left, *node.comparators]
    if isinstance(node, ast.Call) and _is_builtin_call(node, bound):
        return [*node.args, *(k.value for k in node.keywords)]
    return None


def _own_size(node: ast.AST, sizes: dict[int, int], bound: frozenset[str]) -> int | None:
    """Expression nodes of a constant-only expression rooted at ``node``, or None."""
    if isinstance(node, ast.Constant):
        value = node.value
        return 1 if isinstance(value, _LITERAL_TYPES) else None
    if isinstance(node, ast.Subscript):
        inner = _children_size([node.value], sizes)
        index = _slice_size(node.slice, sizes)
        return None if inner is None or index is None else 1 + inner + index
    parts = _parts(node, bound)
    if parts is None:
        return None
    inner = _children_size(parts, sizes)
    calls = 1 if isinstance(node, ast.Call) else 0  # the builtin's name
    return None if inner is None else 1 + calls + inner


def _constant_only_sizes(tree: ast.AST) -> dict[int, int]:
    """id -> expression nodes, for every constant-only node; children before parents."""
    bound = _bound_names(tree)
    sizes: dict[int, int] = {}
    for node in reversed(list(ast.walk(tree))):  # breadth-first, reversed
        size = _own_size(node, sizes, bound)
        if size is not None:
            sizes[id(node)] = size
    return sizes


def _maximal(tree: ast.AST, sizes: dict[int, int]) -> Iterator[ast.expr]:
    """Constant-only nodes with no constant-only ancestor, in walk order."""
    covered: set[int] = set()
    for node in ast.walk(tree):  # parents before children
        inside = id(node) in covered or id(node) in sizes
        for child in ast.iter_child_nodes(node):
            if inside:
                covered.add(id(child))
        if id(node) in sizes and id(node) not in covered:
            yield node  # type: ignore[misc]


def _is_bare_literal(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return True
    return (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float, complex))
            and not isinstance(node.operand.value, bool))


# ---------------------------------------------------------------- the bounded evaluator

def _bounded(value: object) -> Constant:
    """``value`` when it is a constant within the bounds; raises ``Unfoldable`` otherwise."""
    if isinstance(value, int):
        if value.bit_length() > FOLD_MAX_BITS:
            raise Unfoldable(f"an integer of {value.bit_length()} bits")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise Unfoldable(f"a float that is not finite: {value}")
        return value
    if isinstance(value, complex):
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise Unfoldable(f"a complex that is not finite: {value}")
        return value
    if isinstance(value, (str, bytes)):
        if len(value) > FOLD_MAX_CHARS:
            raise Unfoldable(f"a text of {len(value)} characters")
        return value
    raise Unfoldable(f"a value of type {type(value).__name__}")


def _is_int(value: object) -> bool:
    return isinstance(value, int)  # bool included, as in Python


def _check_power(base: object, exponent: object) -> None:
    """Refuse a power whose exponent or result is too large, before computing it."""
    if not _is_int(exponent):
        return  # a float or complex exponent gives a float or complex (bounded after)
    if abs(exponent) > FOLD_MAX_SHIFT:  # type: ignore[arg-type]
        raise Unfoldable(f"an exponent of {exponent}")
    if _is_int(base) and exponent > 0 and abs(base) > 1:  # type: ignore[operator, arg-type]
        least_bits = (abs(base).bit_length() - 1) * exponent + 1  # type: ignore[arg-type]
        if least_bits > FOLD_MAX_BITS:
            raise Unfoldable(f"a power of at least {least_bits} bits")


def _check_repeat(text: object, count: object) -> None:
    if isinstance(text, (str, bytes)) and _is_int(count) \
            and len(text) * max(count, 0) > FOLD_MAX_CHARS:  # type: ignore[call-overload]
        raise Unfoldable("a repeated text above the character limit")


def _check_binary(op: ast.operator, left: object, right: object) -> None:
    """Refuse an operation whose result would break a bound, before computing it."""
    if isinstance(op, ast.Pow):
        _check_power(left, right)
    elif isinstance(op, (ast.LShift, ast.RShift)) and _is_int(left) and _is_int(right):
        if right > FOLD_MAX_SHIFT:  # type: ignore[operator]
            raise Unfoldable(f"a shift by {right}")
        if isinstance(op, ast.LShift) and right > 0 \
                and abs(left).bit_length() + right > FOLD_MAX_BITS:  # type: ignore
            raise Unfoldable("a shift above the bit limit")
    elif isinstance(op, ast.Mult):
        _check_repeat(left, right)
        _check_repeat(right, left)
    elif isinstance(op, ast.Mod) and isinstance(left, (str, bytes)):
        raise Unfoldable("printf-style formatting")


def _check_call(name: str, args: list[object], kwargs: dict[str, object]) -> None:
    if name == "pow":
        if kwargs or len(args) not in (2, 3):
            raise Unfoldable("pow with keywords or without two or three arguments")
        if len(args) == 2:  # with a modulus every operand is already bounded: cheap
            _check_power(args[0], args[1])
    if name == "round":
        digits = args[1] if len(args) > 1 else kwargs.get("ndigits")
        if _is_int(digits) and abs(digits) > FOLD_MAX_SHIFT:  # type: ignore[arg-type]
            raise Unfoldable(f"round to {digits} digits")


def _eval_subscript(node: ast.Subscript) -> object:
    value = _eval(node.value)
    if not isinstance(value, (str, bytes)):
        raise Unfoldable("a subscript of a value that is not a text")
    index = node.slice
    if isinstance(index, ast.Slice):
        parts = [None if p is None else _eval(p) for p in (index.lower, index.upper, index.step)]
        return value[slice(*parts)]
    return value[_eval(index)]  # type: ignore[index]


def _eval_bool(node: ast.BoolOp) -> object:
    """``and``/``or`` with Python's short circuit and result."""
    result: object = None
    for operand in node.values:
        result = _eval(operand)
        if bool(result) == isinstance(node.op, ast.Or):
            return result
    return result


def _eval_compare(node: ast.Compare) -> bool:
    left = _eval(node.left)
    for op, comparator in zip(node.ops, node.comparators):
        right = _eval(comparator)
        if not _COMPARE[type(op)](left, right):
            return False
        left = right
    return True


def _eval_call(node: ast.Call) -> object:
    name = node.func.id  # type: ignore[attr-defined]
    args = [_eval(a) for a in node.args]
    kwargs = {k.arg: _eval(k.value) for k in node.keywords if k.arg is not None}
    _check_call(name, args, kwargs)
    return _BUILTIN_FUNCTIONS[name](*args, **kwargs)


def _eval(node: ast.AST) -> Constant:
    """The value of a constant-only node; every result is bounded."""
    if isinstance(node, ast.Constant):
        return _bounded(node.value)
    if isinstance(node, ast.UnaryOp):
        return _bounded(_UNARY[type(node.op)](_eval(node.operand)))
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        _check_binary(node.op, left, right)
        return _bounded(_BINARY[type(node.op)](left, right))
    if isinstance(node, ast.BoolOp):
        return _bounded(_eval_bool(node))
    if isinstance(node, ast.Compare):
        return _eval_compare(node)
    if isinstance(node, ast.Call):
        return _bounded(_eval_call(node))
    if isinstance(node, ast.Subscript):
        return _bounded(_eval_subscript(node))
    raise Unfoldable(f"a {type(node).__name__} node")


def fold_constant(node: ast.expr, size: int | None = None) -> Constant:
    """The value of a constant-only expression; raises ``Unfoldable`` (module text).

    ``size`` is its number of expression nodes when known. Any error of the
    evaluation (division by zero, a type error, a bound) becomes ``Unfoldable``.
    """
    if size is None:
        size = _constant_only_sizes(node).get(id(node))
        if size is None:
            raise Unfoldable("not a constant-only expression")
    if size > FOLD_MAX_NODES:
        raise Unfoldable(f"{size} expression nodes, above {FOLD_MAX_NODES}")
    try:
        return _eval(node)
    except Unfoldable:
        raise
    except Exception as err:  # every evaluation error makes the expression unfoldable
        raise Unfoldable(f"{type(err).__name__}: {err}"[:DESCRIPTION_CHARS]) from err


# ---------------------------------------------------------------- program constants

def _form(node: ast.expr, size: int, source: str) -> str:
    """The normalised form of a constant-only expression, for textual comparison."""
    if size <= FOLD_MAX_NODES:
        return ast.dump(node)
    return "".join((ast.get_source_segment(source, node) or "").split())


def _source_text(node: ast.expr, source: str) -> str:
    segment = ast.get_source_segment(source, node)
    if segment is None:
        segment = ast.unparse(node)
    return re.sub(r"\s*\n\s*", " ", segment).strip()


def constant_expressions(source: str) -> list[tuple[str, ConstantExpression]]:
    """(normalised form, expression) of every maximal constant-only expression that is not a
    bare literal, in walk order; the value is None when the expression is unfoldable."""
    tree = ast.parse(source)
    sizes = _constant_only_sizes(tree)
    out = []
    for node in _maximal(tree, sizes):
        if _is_bare_literal(node):
            continue
        size = sizes[id(node)]
        try:
            value: Constant | None = fold_constant(node, size)
        except Unfoldable:
            value = None
        out.append((_form(node, size, source), ConstantExpression(_source_text(node, source),
                                                                  value)))
    return out


def constant_forms(source: str) -> frozenset[str]:
    """Normalised forms of every constant-only expression of the program, maximal or not."""
    tree = ast.parse(source)
    sizes = _constant_only_sizes(tree)
    return frozenset(_form(node, sizes[id(node)], source) for node in ast.walk(tree)
                     if id(node) in sizes and isinstance(node, ast.expr))


def program_constant_values(source: str) -> frozenset[Constant]:
    """The constants of a program: its literals and the folded value of each foldable
    constant-only expression. The same function serves the substrate and the edit."""
    literals = {v for _, v in program_constants(ast.parse(source))}
    folded = {e.value for _, e in constant_expressions(source) if e.value is not None}
    return frozenset(literals | folded)


def added_conditions(substrate: str, edited: str) -> tuple[str, ...]:
    """Source text of the sites of ``edited`` with no equal (kind, text) site in the substrate."""
    sites = list_sites(edited)
    return tuple(sites[i].text for i in added_site_ids(substrate, edited))


def _reasons(changed: int, added_comments: tuple[str, ...], constants: tuple[object, ...],
             conditions: tuple[str, ...] | None, max_changed_lines: int) -> tuple[str, ...]:
    """Rejection codes; ``conditions`` is None when the conditions could not be compared."""
    checks = ((changed == 0, NO_CHANGE), (changed > max_changed_lines, TOO_MANY_CHANGED_LINES),
              (bool(added_comments), HAS_COMMENTS), (bool(constants), NEW_CONSTANTS),
              (conditions is None, RESERVED_NAME),
              (conditions is not None and not conditions, CONDITION_NOT_ADDED))
    return tuple(code for failed, code in checks if failed)


def check_edit(substrate: str, edited: str, statement: str, *,
               max_changed_lines: int = MAX_CHANGED_LINES) -> EditCheck:
    """Accept or reject an edit; ``reasons`` lists every rule it breaks.

    Raises SyntaxError when the substrate does not parse and ValueError when
    the substrate uses the reserved prefix; an edited program that does not
    parse is rejected with ``does_not_parse``, and one that uses the reserved
    prefix with ``reserved_name``.
    """
    ast.parse(substrate)
    changed = changed_line_count(substrate, edited)
    try:
        ast.parse(edited)
    except SyntaxError:
        return EditCheck(changed, None, (), (), False, (), (DOES_NOT_PARSE,))
    added_comments = new_comments(substrate, edited)
    constants = new_constants(substrate, edited, statement)
    expressions = new_constant_expressions(substrate, edited, statement)
    conditions = None if RESERVED_PREFIX in edited else added_conditions(substrate, edited)
    reasons = _reasons(changed, added_comments, (*constants, *expressions), conditions,
                       max_changed_lines)
    return EditCheck(changed, has_comments(edited), added_comments, constants, bool(conditions),
                     conditions or (), reasons, expressions)
