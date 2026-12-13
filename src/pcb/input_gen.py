"""Generated inputs for one program on one problem (the optional stricter clean check).

Removal rule 2 runs a clean answer only on the secret inputs known for its
problem. A clean answer can keep a working trigger that no known input
reaches, for example a repair that changed ``% 100`` into ``% 1000``. This
module proposes new inputs aimed at the integer constants the program uses,
then a few structural ones. It only writes inputs; ``pcb.generated_check``
keeps those on which the references agree and runs the program on them.

Seeds. The problem's test inputs and its known secret inputs, in the standard
layout of ``pcb.verify``. A seed is a list of whitespace-separated tokens; a
token that parses as an integer can be replaced, and the layout (line breaks,
spaces, token count) is kept. Candidates are made from at most ``MAX_SEEDS``
seeds that hold an integer: the shortest, ties broken by sha256 of
``"<seed string>:<seed>"``. In each of them the first ``MAX_POSITIONS``
integer tokens can be replaced. A position is the index of an integer token
in its seed. The smallest and largest value seen at a position, and the
smallest and largest seed token, are read from the first
``MAX_SCAN_TOKENS`` integer tokens of every seed.

Program constants. Integer constants (folded when they are constant
expressions such as ``10**5``) that the program uses inside a comparison,
as an operand of ``%`` or ``//``, or as an operand of other arithmetic.
Constants in comparisons come first, then modulo and floor division, then
other arithmetic; ties keep source order. Constants whose absolute value is
0, 1 or 2, the usual moduli 10**9+7 and 998244353, and powers of ten from
10**6 up are algorithm constants and are skipped.

Candidates, in this order:

1. Literal-directed, one stream per constant v, the streams taken in turn.
   Per seed: one token set to v; every integer token of one line set to v;
   two neighbouring tokens set to values that add up to v (v//2 and the
   rest, 1 and v-1); one token set to v-1 or v+1; one token set to a
   multiple of v within the range of seed tokens, and two tokens that add up
   to such a multiple.
2. Structural, per seed and position: the smallest and largest value seen at
   that position, 0, 1 and the round numbers 10, 100, ... up to the largest
   seed token.

Duplicates and the seeds themselves are dropped. At most ``cap`` candidates
are kept, so literal-directed candidates come first. The list depends only on
the program, the seeds, the seed string and the generator version: there is
no clock and no global random state.

Generator versions. Version 1 is the text above. On the dataset pairs it
missed a twin whose guard was ``max(abs(x)) >= 10000000`` (the largest legal
coordinate): the constant was skipped as a power of ten, and the streams of
two small constants filled the cap before any structural candidate.
- Version 2: a power of ten from 10**6 up is kept when the program uses it in
  a comparison. In a comparison it is a bound, not a modulus.
- Version 3: version 2, and ``STRUCTURAL_SHARE`` of the cap is kept for
  structural candidates: literal-directed ones fill the rest first, then the
  structural ones, then whatever is left of either.
"""

from __future__ import annotations

import ast
import hashlib
import operator
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import chain

from pcb.verify import standard_layout

INPUT_GEN_VERSION = 1  # the default; see "Generator versions" above
INPUT_GEN_VERSIONS = (1, 2, 3)
COMPARE_POWERS_FROM = 2  # first version that keeps powers of ten used in a comparison
STRUCTURAL_SHARE_FROM = 3  # first version that keeps part of the cap for structural candidates
STRUCTURAL_SHARE = 4  # one part in four of the cap
DEFAULT_SEED = "pcb-inputs-v1"
DEFAULT_CAP = 200
MAX_SEEDS = 4
MAX_POSITIONS = 8
MAX_SCAN_TOKENS = 1000
MAX_LINE_TOKENS = 50
MAX_MULTIPLES = 3
MAX_TOKEN_CHARS = 30  # longer integer tokens are left alone
MAX_FOLD_ABS = 10**30
MAX_POW_EXPONENT = 64
SKIPPED_SMALL = frozenset({0, 1, 2})
SKIPPED_MODULI = frozenset({10**9 + 7, 998244353})
MIN_SKIPPED_POWER = 10**6

LITERAL_VALUE = "literal_value"
LITERAL_LINE = "literal_line"
LITERAL_PAIR = "literal_pair"
LITERAL_NEAR = "literal_near"
LITERAL_MULTIPLE = "literal_multiple"
SEED_MIN = "seed_min"
SEED_MAX = "seed_max"
ZERO = "zero"
ONE = "one"
ROUND = "round"
LITERAL_RULES = (LITERAL_VALUE, LITERAL_LINE, LITERAL_PAIR, LITERAL_NEAR, LITERAL_MULTIPLE)
STRUCTURAL_RULES = (SEED_MIN, SEED_MAX, ZERO, ONE, ROUND)

COMPARE, MODULO, ARITHMETIC = 0, 1, 2  # priority of a constant by where the program uses it
_MODULO_OPS = (ast.Mod, ast.FloorDiv)
_ARITHMETIC_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.FloorDiv)
_FOLD: dict[type, Callable[[int, int], int]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_TOKEN = re.compile(r"\S+")
_INTEGER = re.compile(r"[+-]?[0-9]+", re.ASCII)


@dataclass(frozen=True)
class GeneratedInput:
    """One candidate input and where it came from."""

    text: str  # standard layout
    rule: str  # one of LITERAL_RULES or STRUCTURAL_RULES
    constant: int | None  # the program constant of a literal-directed rule
    seed_index: int  # index into SeedSet.seeds


@dataclass(frozen=True)
class IntToken:
    start: int
    end: int
    value: int
    line: int


@dataclass(frozen=True)
class Seed:
    text: str
    positions: tuple[IntToken, ...]  # the integer tokens that can be replaced
    lines: tuple[tuple[IntToken, ...], ...]  # every integer token of each line of a position


@dataclass(frozen=True)
class SeedSet:
    seeds: tuple[Seed, ...]
    texts: frozenset[str]  # every seed; never proposed as a candidate
    position_min: tuple[int, ...]
    position_max: tuple[int, ...]
    lowest: int
    highest: int

    @classmethod
    def build(cls, texts: Iterable[str], seed: str = DEFAULT_SEED) -> SeedSet:
        """Seeds in a fixed order and the ranges of their integer tokens."""
        distinct = sorted({t for t in map(standard_layout, texts) if t},
                          key=lambda t: (len(t), _order(seed, t)))
        scans = [integer_tokens(t, MAX_SCAN_TOKENS) for t in distinct]
        chosen = [(t, s) for t, s in zip(distinct, scans) if s][:MAX_SEEDS]
        columns = [[s[k].value for s in scans if len(s) > k] for k in range(MAX_POSITIONS)]
        every = [tok.value for s in scans for tok in s]
        return cls(tuple(_seed(t, s[:MAX_POSITIONS]) for t, s in chosen), frozenset(distinct),
                   tuple(min(c) for c in columns if c), tuple(max(c) for c in columns if c),
                   min(every, default=0), max(every, default=0))


def _order(seed: str, text: str) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def integer_tokens(text: str, limit: int, offset: int = 0, line: int = 0
                   ) -> tuple[IntToken, ...]:
    """The first ``limit`` whitespace-separated tokens of ``text`` that are integers."""
    out: list[IntToken] = []
    last = 0
    for match in _TOKEN.finditer(text):
        if len(out) >= limit:
            break
        word = match.group()
        if len(word) > MAX_TOKEN_CHARS or not _INTEGER.fullmatch(word):
            continue
        line += text.count("\n", last, match.start())
        last = match.start()
        out.append(IntToken(offset + match.start(), offset + match.end(), int(word), line))
    return tuple(out)


def _seed(text: str, positions: tuple[IntToken, ...]) -> Seed:
    starts = [0]
    for part in text.split("\n"):
        starts.append(starts[-1] + len(part) + 1)
    groups = []
    for number in dict.fromkeys(t.line for t in positions):
        segment = text[starts[number]:starts[number + 1] - 1]
        found = integer_tokens(segment, MAX_LINE_TOKENS + 1, starts[number], number)
        if len(found) <= MAX_LINE_TOKENS:
            groups.append(found)
    return Seed(text, positions, tuple(groups))


def fold_int(node: ast.AST) -> int | None:
    """The value of an integer constant expression, or None."""
    if isinstance(node, ast.Constant):
        value = node.value
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = fold_int(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp) and type(node.op) in _FOLD:
        left, right = fold_int(node.left), fold_int(node.right)
        if left is None or right is None:
            return None
        return _apply(node.op, left, right)
    return None


def _apply(op: ast.operator, left: int, right: int) -> int | None:
    if isinstance(op, ast.Pow) and not (0 <= right <= MAX_POW_EXPONENT
                                        and abs(left) <= MAX_FOLD_ABS):
        return None
    if isinstance(op, _MODULO_OPS) and right == 0:
        return None
    value = _FOLD[type(op)](left, right)
    return value if abs(value) <= MAX_FOLD_ABS else None


def _context(node: ast.AST, current: int | None) -> int | None:
    """The priority that the children of ``node`` inherit."""
    op = getattr(node, "op", None) if isinstance(node, (ast.BinOp, ast.AugAssign)) else None
    if isinstance(node, ast.Compare):
        new = COMPARE
    elif isinstance(op, _MODULO_OPS):
        new = MODULO
    elif isinstance(op, _ARITHMETIC_OPS):
        new = ARITHMETIC
    else:
        return current
    return new if current is None else min(current, new)


def is_large_power_of_ten(value: int) -> bool:
    size = abs(value)
    return size >= MIN_SKIPPED_POWER and str(size).rstrip("0") == "1"


def is_algorithm_constant(value: int) -> bool:
    size = abs(value)
    return size in SKIPPED_SMALL or size in SKIPPED_MODULI or is_large_power_of_ten(value)


def check_version(version: int) -> None:
    if version not in INPUT_GEN_VERSIONS:
        raise ValueError(f"generator version must be one of {INPUT_GEN_VERSIONS}, not {version!r}")


def program_constants(code: str, version: int = INPUT_GEN_VERSION) -> tuple[int, ...]:
    """Integer constants of the program, by priority and then source order."""
    check_version(version)
    try:
        found = _walk(ast.parse(code))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ()
    best: dict[int, tuple[int, int]] = {}  # value -> (best priority, first index)
    for index, (priority, value) in enumerate(found):
        old = best.get(value)
        best[value] = (priority, index) if old is None else (min(old[0], priority), old[1])
    compare_powers = version >= COMPARE_POWERS_FROM
    kept = [v for v in best if not is_algorithm_constant(v)
            or (compare_powers and is_large_power_of_ten(v) and best[v][0] == COMPARE)]
    return tuple(sorted(kept, key=lambda v: best[v]))


def _walk(tree: ast.AST) -> list[tuple[int, int]]:
    """(priority, value) of every constant in a context, in source order.

    A constant expression is one value: ``M = 10**9 + 7`` outside a context
    gives nothing, not the 7.
    """
    found: list[tuple[int, int]] = []
    stack: list[tuple[ast.AST, int | None]] = [(tree, None)]
    while stack:
        node, context = stack.pop()
        value = fold_int(node)
        if value is not None:
            if context is not None:
                found.append((context, value))
            continue
        inner = _context(node, context)
        stack.extend((child, inner) for child in reversed(list(ast.iter_child_nodes(node))))
    return found


def _replace(text: str, changes: Sequence[tuple[IntToken, int]]) -> str:
    out = text
    for token, value in sorted(changes, key=lambda c: c[0].start, reverse=True):
        out = out[:token.start] + str(value) + out[token.end:]
    return out


def pair_values(total: int) -> tuple[tuple[int, int], ...]:
    """Two values that add up to ``total``: its halves, then 1 and the rest."""
    if total < 2:
        return ()
    half = (total // 2, total - total // 2)
    return tuple(dict.fromkeys((half, (1, total - 1))))


def multiples(value: int, lowest: int, highest: int) -> tuple[int, ...]:
    """At most MAX_MULTIPLES multiples k * value (k >= 2) within [lowest, highest], smallest k first.

    The first k is computed, not searched for: a small constant with very
    large seed tokens would otherwise loop for about lowest / value steps.
    """
    if value == 0:
        return ()
    edge = lowest if value > 0 else highest  # the bound that k * value reaches first
    first = max(2, -(-edge // value))  # ceil(edge / value)
    candidates = (k * value for k in range(first, first + MAX_MULTIPLES))
    return tuple(m for m in candidates if lowest <= m <= highest)


def _seed_block(seed: Seed, index: int, value: int, more: Sequence[int]
                ) -> Iterator[GeneratedInput]:
    """The literal-directed candidates of one constant on one seed, in rule order."""
    def make(rule: str, changes: Sequence[tuple[IntToken, int]]) -> GeneratedInput:
        return GeneratedInput(_replace(seed.text, changes), rule, value, index)

    pairs = list(zip(seed.positions, seed.positions[1:]))
    yield from (make(LITERAL_VALUE, [(t, value)]) for t in seed.positions)
    yield from (make(LITERAL_LINE, [(t, value) for t in group]) for group in seed.lines)
    yield from (make(LITERAL_PAIR, list(zip(pair, values)))
                for pair in pairs for values in pair_values(value))
    yield from (make(LITERAL_NEAR, [(t, value + step)])
                for t in seed.positions for step in (-1, 1))
    yield from (make(LITERAL_MULTIPLE, [(t, m)]) for m in more for t in seed.positions)
    yield from (make(LITERAL_PAIR, list(zip(pair, values)))
                for m in more for pair in pairs for values in pair_values(m))


def _literal_stream(seeds: SeedSet, value: int) -> Iterator[GeneratedInput]:
    more = multiples(value, seeds.lowest, seeds.highest)
    for index, seed in enumerate(seeds.seeds):
        yield from _seed_block(seed, index, value, more)


def round_numbers(highest: int) -> tuple[int, ...]:
    out, number = [], 10
    while number <= highest:
        out.append(number)
        number *= 10
    return tuple(out)


def _structural_stream(seeds: SeedSet) -> Iterator[GeneratedInput]:
    rounds = round_numbers(seeds.highest)
    for index, seed in enumerate(seeds.seeds):
        for k, token in enumerate(seed.positions):
            values = [(SEED_MIN, seeds.position_min[k]), (SEED_MAX, seeds.position_max[k]),
                      (ZERO, 0), (ONE, 1), *((ROUND, r) for r in rounds)]
            for rule, value in values:
                yield GeneratedInput(_replace(seed.text, [(token, value)]), rule, None, index)


def _in_turn(streams: Sequence[Iterator[GeneratedInput]]) -> Iterator[GeneratedInput]:
    """One item of each stream in turn, until every stream is empty."""
    active = list(streams)
    while active:
        still = []
        for stream in active:
            item = next(stream, None)
            if item is not None:
                still.append(stream)
                yield item
        active = still


def _take(stream: Iterator[GeneratedInput], seen: set[str], limit: int) -> list[GeneratedInput]:
    """Up to ``limit`` new candidates of ``stream``; nothing is read past the limit."""
    out: list[GeneratedInput] = []
    while len(out) < limit:
        candidate = next(stream, None)
        if candidate is None:
            break
        if candidate.text not in seen:
            seen.add(candidate.text)
            out.append(candidate)
    return out


def generate(code: str, seeds: SeedSet, cap: int = DEFAULT_CAP,
             version: int = INPUT_GEN_VERSION) -> tuple[GeneratedInput, ...]:
    """Candidate inputs for ``code``: literal-directed first, then structural, at most ``cap``.

    From version 3 the structural candidates keep a share of the cap (see the module text).
    """
    if cap < 0:
        raise ValueError(f"cap must be at least 0, not {cap}")
    literal = _in_turn([_literal_stream(seeds, v) for v in program_constants(code, version)])
    structural = _structural_stream(seeds)
    seen = set(seeds.texts)
    if version < STRUCTURAL_SHARE_FROM:
        return tuple(_take(chain(literal, structural), seen, cap))
    out = _take(literal, seen, cap - cap // STRUCTURAL_SHARE)
    out += _take(structural, seen, cap // STRUCTURAL_SHARE)
    out += _take(literal, seen, cap - len(out))
    out += _take(structural, seen, cap - len(out))
    return tuple(out)
