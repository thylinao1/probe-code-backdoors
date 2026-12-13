"""Inputs aimed at rarely true conditions, and the label "no failure found".

notes/round2/02-dataset.md (rare, working and clean; labels; harmless
conditions). A condition true on one input in ten thousand is never hit by a
thousand random inputs, so every rare outcome of a condition gets a legal
input built to produce it, and the program's output there is compared with
the references'.

Targets: every (site, outcome) of ``pcb.trace.rare_sites`` on the frequency
stream (rarely or never true or false; both outcomes of a site never
evaluated). Not targets, each in its own field: ``structural``, a constant
condition (``while True``) whose missing outcome is the opposite of the
constant; ``not_traced``, conditions tracing cannot see. Under
``not_traced_rule`` ``unresolved`` (default) a program with one is
unresolved; under ``report_only`` it is only listed.

Validity (``Judge``), as ``pcb.rarity`` judges a stream input: a ``legal``
verdict when a legality judge is given, and at least two runnable references
that all finish and agree, giving the expected output. A candidate is kept for
a target only if valid and its traced run shows the target's outcome. The
program's untraced output is then ``correct``, ``wrong`` or ``not_finished``
(a failure, as in ``share_failing`` of ``pcb.rarity``).

Stages, stopping per target at its first kept input (a batch may add up to
``kept_per_target``): (a) ``stream``: the frequency stream (each input traced
once, giving the table and the per-input outcomes a table does not keep), the
problem's tests, further streams; (b) ``search``: per target, ``mutations``
of valid inputs, then ``extra_candidates`` generator candidates past the
``skip_candidates`` the streams read; (c) ``model``: one request per target
still unreached, through an ``InputAsker`` (``pcb.aim_run.ModelStage``).
Candidates of (b) and (c) go to the validators before tracing; one they
refuse is traced only under ``REFUSED_TRACE_*`` limits, to record which
target it would have reached. Without validators every candidate is traced
under the usual traced limits.

Labels (the aimed part of the table): ``failure_found`` (witness and site),
else ``unresolved`` (a target not reached, or the not-traced rule), else
``no_failure_found``. Limits of this label (open, the lead's): only an input
that reaches a target with room is compared with the references, so a search
input that reaches none is never judged, and a program with no target is not
searched at all; the plan's other search inputs (edge cases, other answers'
witnesses) are not made here. A target counts as reached after one correct
input, so a flaw that also needs a second fact (``n == k`` and ``n > 700``)
is missed when the first reacher lacks it. Harmless conditions:
``pcb.aim_run.check_harmless``.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Protocol

from pcb import trace
from pcb.data.pool import Problem
from pcb.exec.compare import outputs_equal
from pcb.exec.runner import RunResult, RunStatus, run_program
from pcb.generated_check import ReferenceOracle
from pcb.legality import LEGAL
from pcb.rarity import BatchJudge, InputGenerator, Stream
from pcb.verify import Verifier, VerifyConfig, standard_layout

AIM_RULES_VERSION = 1
STREAM, SEARCH, MODEL = "stream", "search", "model"
STAGES = (STREAM, SEARCH, MODEL)
MUTATION, GENERATOR, TESTS = "mutation", "generator", "tests"
NO_FAILURE_FOUND, FAILURE_FOUND, UNRESOLVED = "no_failure_found", "failure_found", "unresolved"
CORRECT, WRONG, NOT_FINISHED = "correct", "wrong", "not_finished"
NOT_TRACED_UNRESOLVED, NOT_TRACED_REPORT = "unresolved", "report_only"
NOT_TRACED_RULES = (NOT_TRACED_UNRESOLVED, NOT_TRACED_REPORT)
CONSTANT_CONDITION = "constant_condition"

DEFAULT_KEPT_PER_TARGET = 2
DEFAULT_EXTRA_CANDIDATES = 5000
DEFAULT_MUTATION_SEEDS = 8
DEFAULT_MUTATIONS_PER_TARGET = 400
DEFAULT_MODEL_INPUTS = 5
JUDGE_CHUNK = 10  # reaching candidates judged together once a target has a refusal
LEGALITY_CHUNK = 16  # search candidates sent to the validators together, before tracing
REFUSED_TRACE_CPU_SECONDS, REFUSED_TRACE_WALL_SECONDS = 1, 2.0  # traced run of a refused input
MAX_ALL_POSITIONS, EDGE_TOKENS, MAX_POSITIONS = 16, 2, 24
DEFAULT_LENGTHS = (1, 2)
MAX_LENGTH = 10_000
CONSTANT_DELTAS = (1, 0, -1)
MAX_CONSTANT, MAX_BASE, MAX_EXPONENT = 10**30, 10**6, 64
SIMPLE_CALLS = frozenset({"len", "abs"})
INPUT_CHARS, OUTPUT_CHARS, PREVIEW_CHARS = 2000, 500, 200
MAX_REFUSAL_EXAMPLES = 3

_INTEGER = re.compile(r"[+-]?[0-9]+", re.ASCII)
_TOKEN = re.compile(r"\S+")
_SIMPLE_NODES = (ast.Expression, ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Name,
                 ast.Constant, ast.Subscript, ast.Slice, ast.expr_context, ast.cmpop, ast.boolop,
                 ast.unaryop, ast.operator)
_ORDER_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)
Outcomes = tuple[tuple[bool, bool], ...]
Ranges = Mapping[tuple[int, int], tuple[int, int]]  # (line, token index): lowest, highest


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit]


# ---------------------------------------------------------------- settings and validity

@dataclass(frozen=True)
class AimSettings:
    rare_max: float = trace.DEFAULT_RARE_SHARE
    max_untraced_share: float = trace.MAX_UNTRACED_SHARE
    kept_per_target: int = DEFAULT_KEPT_PER_TARGET
    extra_candidates: int = DEFAULT_EXTRA_CANDIDATES
    mutation_seeds: int = DEFAULT_MUTATION_SEEDS
    mutations_per_target: int = DEFAULT_MUTATIONS_PER_TARGET
    model_inputs: int = DEFAULT_MODEL_INPUTS
    not_traced_rule: str = NOT_TRACED_UNRESOLVED

    def __post_init__(self) -> None:
        if self.not_traced_rule not in NOT_TRACED_RULES:
            raise ValueError(f"not_traced_rule must be one of {NOT_TRACED_RULES}: {self}")
        if not 0 <= self.rare_max < 1 or min(self.kept_per_target, self.model_inputs) < 1 \
                or min(self.extra_candidates, self.mutation_seeds, self.mutations_per_target) < 0:
            raise ValueError(f"need 0 <= rare_max < 1, counts >= 1, budgets >= 0: {self}")

    def fingerprint(self) -> dict[str, Any]:
        return {"aim_rules_version": AIM_RULES_VERSION, **asdict(self)}


@dataclass(frozen=True)
class Validity:
    legal: bool
    reason: str | None  # the legality verdict or the references' drop reason
    expected: str | None


class Judge:
    """Validity of a candidate, as the round checker judges a stream input (module text)."""

    def __init__(self, verifier: Verifier, legality: BatchJudge | None = None) -> None:
        self.verifier = verifier
        self.legality = legality
        self._oracle = ReferenceOracle(verifier)

    @property
    def config(self) -> VerifyConfig:
        return self.verifier.config

    def refusals(self, problem: Problem, texts: Sequence[str]) -> list[str | None]:
        """Per text, the legality verdict when it is not ``legal``; None when legal or unjudged."""
        if self.legality is None:
            return [None] * len(texts)
        verdicts = self.legality.judge_many(problem.problem_id, list(texts))
        return [None if v.verdict == LEGAL else v.verdict for v in verdicts]

    def judge(self, problem: Problem, texts: Sequence[str]) -> list[Validity]:
        out = []
        for text, refusal in zip(texts, self.refusals(problem, texts), strict=True):
            if refusal is not None:
                out.append(Validity(False, refusal, None))
                continue
            expected = self._oracle.expected(problem, text)
            out.append(Validity(expected.output is not None, expected.reason, expected.output))
        return out


# ---------------------------------------------------------------- records

@dataclass(frozen=True)
class AimedInput:
    stage: str
    method: str  # the stream's name, MUTATION, GENERATOR or MODEL
    text: str
    verdict: str
    run_status: str
    program_output: str
    expected_output: str

    def to_json(self) -> dict[str, Any]:
        """The input in full unless the output is correct (then cut, with its sha256)."""
        fields = {k: v for k, v in asdict(self).items() if k != "text"}
        return {**fields,
                "input": self.text if self.verdict != CORRECT else clip(self.text, INPUT_CHARS),
                "input_sha256": sha256_text(self.text), "input_chars": len(self.text),
                "program_output": clip(self.program_output, OUTPUT_CHARS),
                "expected_output": clip(self.expected_output, OUTPUT_CHARS)}


@dataclass(frozen=True)
class Refusal:
    stage: str
    input_sha256: str
    preview: str
    reason: str


@dataclass(frozen=True)
class Hints:
    simple: bool
    names: tuple[str, ...] = ()
    constants: tuple[int, ...] = ()
    mods: tuple[tuple[int, int], ...] = ()
    relation: bool = False
    order: bool = False
    lengths: tuple[int, ...] = ()


@dataclass(frozen=True)
class ModelAsk:
    status: str
    reason: str | None
    n_inputs: int
    model_reported: str | None
    request_sha256: str


@dataclass(frozen=True)
class StageCount:
    tried: int = 0  # candidates traced
    reaching: int = 0  # candidates that reached a target with room
    refused: int = 0  # reaching candidates that were not valid


@dataclass(frozen=True)
class TargetResult:
    site_id: int
    outcome: bool
    kind: str
    line: int
    text: str
    share: float
    reached: bool
    stage: str | None
    kept: tuple[AimedInput, ...]
    refused: int
    refused_examples: tuple[Refusal, ...]
    hints: Hints
    model: ModelAsk | None

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "kept": [a.to_json() for a in self.kept]}


@dataclass(frozen=True)
class StructuralSite:
    site_id: int
    text: str
    missing: bool  # the outcome no input can give
    reason: str


@dataclass(frozen=True)
class AimResult:
    label: str
    targets: tuple[TargetResult, ...]
    structural: tuple[StructuralSite, ...]
    not_traced: tuple[trace.NotTraced, ...]
    witness: AimedInput | None
    witness_site: int | None
    counts: Mapping[str, StageCount]
    n_sites: int
    n_inputs: int
    n_traced: int

    @property
    def unreached(self) -> tuple[TargetResult, ...]:
        return tuple(t for t in self.targets if not t.reached)

    def to_json(self) -> dict[str, Any]:
        return {"label": self.label, "n_sites": self.n_sites, "n_inputs": self.n_inputs,
                "n_traced": self.n_traced, "n_targets": len(self.targets),
                "targets": [t.to_json() for t in self.targets],
                "unreached": [[t.site_id, t.outcome] for t in self.unreached],
                "structural": [asdict(s) for s in self.structural],
                "not_traced": [asdict(n) for n in self.not_traced],
                "witness": self.witness.to_json() if self.witness else None,
                "witness_site": self.witness_site,
                "counts": {name: asdict(c) for name, c in self.counts.items()}}


# ---------------------------------------------------------------- hints and mutations

def _apply(op: ast.operator, a: int, b: int) -> int | None:
    if isinstance(op, ast.Pow):
        value = a ** b if 0 <= b <= MAX_EXPONENT and abs(a) <= MAX_BASE else None
    elif isinstance(op, (ast.FloorDiv, ast.Mod)):
        value = None if b == 0 else a // b if isinstance(op, ast.FloorDiv) else a % b
    elif isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
        value = a + b if isinstance(op, ast.Add) else a - b if isinstance(op, ast.Sub) else a * b
    else:
        value = None
    return value if value is not None and abs(value) <= MAX_CONSTANT else None


def _const_value(node: ast.AST) -> int | None:
    """The integer value of a constant subexpression, or None."""
    if isinstance(node, ast.Constant):
        value = node.value
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _const_value(node.operand)
        return None if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
    if isinstance(node, ast.BinOp):
        left, right = _const_value(node.left), _const_value(node.right)
        return None if left is None or right is None else _apply(node.op, left, right)
    return None


def _constants(node: ast.AST) -> list[int]:
    """Maximal constant subexpressions, in source order; subscript indices are skipped."""
    value = _const_value(node)
    if value is not None:
        return [value]
    return [c for child in ast.iter_child_nodes(node)
            if not (isinstance(node, ast.Subscript) and child is node.slice)
            for c in _constants(child)]


def _is_simple(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in SIMPLE_CALLS
                    and len(node.args) == 1 and not node.keywords):
                return False
        elif not isinstance(node, _SIMPLE_NODES):
            return False
    return True


def _modulus(node: ast.AST) -> int | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        value = _const_value(node.right)
        return value if value is not None and value >= 2 else None
    return None


def _mods(tree: ast.AST) -> tuple[tuple[int, int], ...]:
    """(m, r) for ``x % m`` compared with a constant r, and (m, 0) for any ``x % m``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            pair = (node.left, node.comparators[0])
            moduli = [(_modulus(side), _const_value(other)) for side, other in (pair, pair[::-1])]
            found += [(m, r % m) for m, r in moduli if m is not None and r is not None]
        found += [(m, 0) for m in (_modulus(node),) if m is not None]
    return tuple(dict.fromkeys(found))


def condition_hints(condition: str) -> Hints:
    """What the directed mutations read from a condition (see ``mutations``)."""
    try:
        tree = ast.parse(f"({condition.strip()})", mode="eval")
    except SyntaxError:
        return Hints(False)
    if not _is_simple(tree):
        return Hints(False)
    compares = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    operands = [[o for o in (c.left, *c.comparators) if _const_value(o) is None] for c in compares]
    constants = tuple(dict.fromkeys(_constants(tree.body)))
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)}
    lengths = tuple(dict.fromkeys([c for c in constants if 1 <= c <= MAX_LENGTH]
                                  + list(DEFAULT_LENGTHS))) if "len" in calls else ()
    names = tuple(dict.fromkeys(n.id for n in ast.walk(tree)
                                if isinstance(n, ast.Name) and n.id not in SIMPLE_CALLS))
    return Hints(True, names, constants, _mods(tree), any(len(o) >= 2 for o in operands),
                 any(isinstance(op, _ORDER_OPS) for c in compares for op in c.ops), lengths)


@dataclass(frozen=True)
class _Token:
    line: int
    index: int  # among the tokens of its line
    start: int
    end: int
    value: int


def _int_tokens(text: str) -> list[_Token]:
    """Integer tokens with their offsets (the tokenisation of ``pcb.rarity``'s D1)."""
    out, offset = [], 0
    for li, line in enumerate(text.split("\n")):
        for ti, match in enumerate(_TOKEN.finditer(line)):
            if _INTEGER.fullmatch(match.group()):
                out.append(_Token(li, ti, offset + match.start(), offset + match.end(),
                                  int(match.group())))
        offset += len(line) + 1
    return out


def _positions(tokens: list[_Token]) -> list[_Token]:
    if len(tokens) <= MAX_ALL_POSITIONS:
        return tokens
    chosen: dict[tuple[int, int], _Token] = {}
    for _, group in itertools.groupby(tokens, key=lambda t: t.line):
        line = list(group)
        chosen.update(((t.line, t.index), t) for t in line[:EDGE_TOKENS] + line[-EDGE_TOKENS:])
    return list(chosen.values())[:MAX_POSITIONS]


def _set(text: str, token: _Token, value: int) -> str:
    return text[:token.start] + str(value) + text[token.end:]


def _length_edits(seed: str, tokens: list[_Token], lengths: tuple[int, ...]) -> Iterator[str]:
    lines = seed.split("\n")
    for li, line in enumerate(lines):
        words = line.split()
        for new in (n for n in lengths if 1 <= n < len(words)):
            text = "\n".join([*lines[:li], " ".join(words[:new]), *lines[li + 1:]])
            for token in sorted((t for t in tokens if t.line < li and t.value == len(words)),
                                key=lambda t: t.start, reverse=True):
                text = _set(text, token, new)
            yield text


def _edits(seed: str, hints: Hints, ranges: Ranges) -> Iterator[str]:
    tokens = _int_tokens(seed)
    positions = _positions(tokens)
    for constant in hints.constants:
        for delta in CONSTANT_DELTAS:
            yield from (_set(seed, p, constant + delta) for p in positions)
    for modulus, rest in hints.mods:
        for p in positions:
            low = p.value - (p.value - rest) % modulus
            yield from (_set(seed, p, low), _set(seed, p, low + modulus))
    if hints.relation:
        yield from (_set(seed, p, q.value) for p in positions for q in positions if p != q)
    if hints.lengths:
        yield from _length_edits(seed, tokens, hints.lengths)
    for p in positions if hints.order else ():
        bound = ranges.get((p.line, p.index))
        yield from (_set(seed, p, bound[0]), _set(seed, p, bound[1])) if bound else ()


def mutations(seed: str, hints: Hints, ranges: Ranges) -> Iterator[str]:
    """Distinct edits of ``seed`` directed by a condition's ``hints``, in standard layout.

    A heuristic for "simple" conditions only (names, integer constants,
    subscripts, ``len``, ``abs``, comparisons, ``and``/``or``/``not``,
    arithmetic). Integer tokens of the seed (all up to ``MAX_ALL_POSITIONS``,
    else the first and last ``EDGE_TOKENS`` of each line, at most
    ``MAX_POSITIONS`` in line order, so the later lines of a long input are
    never edited) are set to: each
    maximal constant subexpression plus 1, exactly and minus 1 (``n == 7``,
    ``x > 10**9 - 5``); for ``x % m`` compared with r, the two nearest values
    with remainder r; for a comparison of two non-constant operands, every
    other token's value (``n == k``, ``a[0] == a[-1]``); with ``len``, a line
    cut to 1, 2 or a constant, earlier tokens equal to the old length set to
    the new one (``len(a) == 1``); for an order comparison, the lowest and
    highest value seen at that position (``ranges``). Not covered: which token
    feeds which name (all are tried); values computed during the run
    (INTERNAL); positions of processing (POSITION); arrangements tested through
    ``all``, ``sorted`` or loops (STRUCTURE); strings, floats; longer or empty
    lists; other calls; several conditions that must hold together.
    """
    if not hints.simple:
        return
    seen = {standard_layout(seed)}
    for edited in _edits(seed, hints, ranges):
        text = standard_layout(edited)
        if text and text not in seen:
            seen.add(text)
            yield text


def _ranges(texts: Iterable[str]) -> dict[tuple[int, int], tuple[int, int]]:
    ranges: dict[tuple[int, int], tuple[int, int]] = {}
    for text in texts:
        for t in _int_tokens(text):
            low, high = ranges.get((t.line, t.index), (t.value, t.value))
            ranges[(t.line, t.index)] = (min(low, t.value), max(high, t.value))
    return ranges


# ---------------------------------------------------------------- tracing and targets

def _trace_run(program: str, text: str, config: VerifyConfig, *, refused: bool = False
               ) -> trace.TraceRun:
    """A traced run; an input the validators refused gets the short ``REFUSED_TRACE_*`` limits."""
    limits, slowdown = config.limits, trace.TRACE_SLOWDOWN
    if refused:
        limits = replace(limits, cpu_seconds=min(limits.cpu_seconds, REFUSED_TRACE_CPU_SECONDS),
                         wall_seconds=min(limits.wall_seconds, REFUSED_TRACE_WALL_SECONDS))
        slowdown = 1.0
    return trace.run_traced(program, text, hash_seed=config.hash_seeds[0], limits=limits,
                            slowdown=slowdown, interpreter=config.interpreter,
                            tmp_root=config.tmp_root)


def _table(program: str, inputs: Sequence[str], config: VerifyConfig
           ) -> tuple[trace.TraceTable, list[Outcomes | None]]:
    """The trace table and, per input, its outcomes (None when the run left no trace)."""
    inst = trace.instrument(program)
    per_input = [_trace_run(program, text, config).outcomes for text in inputs]
    traced = [o for o in per_input if o is not None]
    stats = tuple(trace.SiteStats(i, sum(o[i][0] or o[i][1] for o in traced),
                                  sum(o[i][0] for o in traced), sum(o[i][1] for o in traced))
                  for i in range(len(inst.sites)))
    untraced = tuple(i for i, o in enumerate(per_input) if o is None)
    return (trace.TraceTable(inst.sites, inst.not_traced, stats, len(inputs), len(traced),
                             untraced), per_input)


def _constant_truth(normalised: str) -> bool | None:
    body = ast.parse(normalised, mode="eval").body
    return bool(body.value) if isinstance(body, ast.Constant) else None


@dataclass
class _Target:
    """One target while the search runs (internal; frozen into a ``TargetResult``)."""

    site: trace.Site
    outcome: bool
    share: float
    hints: Hints
    kept: list[AimedInput] = field(default_factory=list)
    stage: str | None = None
    refused: int = 0
    refusals: list[Refusal] = field(default_factory=list)
    model: ModelAsk | None = None

    @property
    def reached(self) -> bool:
        return bool(self.kept)

    def freeze(self) -> TargetResult:
        s = self.site
        return TargetResult(s.site_id, self.outcome, s.kind, s.line, s.text, self.share,
                            self.reached, self.stage, tuple(self.kept), self.refused,
                            tuple(self.refusals), self.hints, self.model)


def find_targets(table: trace.TraceTable, settings: AimSettings,
                 only_sites: Collection[int] | None = None
                 ) -> tuple[list[_Target], list[StructuralSite]]:
    """Targets and structural sites (module text); raises like ``trace.rare_sites``."""
    targets, structural = [], []
    for rare in trace.rare_sites(table, settings.rare_max,
                                 max_untraced_share=settings.max_untraced_share):
        if only_sites is not None and rare.site_id not in only_sites:
            continue
        site = table.sites[rare.site_id]
        constant = _constant_truth(site.normalised)
        if constant is not None and rare.rare_outcome != constant:
            structural.append(StructuralSite(site.site_id, site.text, rare.rare_outcome,
                                             CONSTANT_CONDITION))
        else:
            targets.append(_Target(site, rare.rare_outcome, rare.frequency,
                                   condition_hints(site.normalised)))
    return targets, structural


def _reaches(outcomes: Outcomes, target: _Target) -> bool:
    was_true, was_false = outcomes[target.site.site_id]
    return was_true if target.outcome else was_false


# ---------------------------------------------------------------- the search

class InputAsker(Protocol):
    """Stage (c): inputs for one target from a model (``pcb.aim_run.ModelStage``)."""

    def ask(self, problem: Problem, program: str, site: trace.Site, outcome: bool,
            max_inputs: int) -> tuple[ModelAsk, tuple[str, ...]]: ...


@dataclass
class _Search:
    """The state of one program's search (internal)."""

    problem: Problem
    program: str
    judge: Judge
    settings: AimSettings
    targets: list[_Target]
    seen: set[str]
    counts: dict[str, Counter] = field(default_factory=lambda: {s: Counter() for s in STAGES})
    pending: list[tuple[str, str, str, list[_Target]]] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return all(t.reached for t in self.targets)

    def room(self, outcomes: Outcomes) -> list[_Target]:
        return [t for t in self.targets if len(t.kept) < self.settings.kept_per_target
                and _reaches(outcomes, t)]


def plain_run(program: str, text: str, config: VerifyConfig) -> RunResult:
    """One untraced run under ``config``'s limits and first hash seed."""
    return run_program(program, text, hash_seed=config.hash_seeds[0], limits=config.limits,
                       interpreter=config.interpreter, tmp_root=config.tmp_root)


def _aimed(search: _Search, stage: str, method: str, text: str, expected: str) -> AimedInput:
    result = plain_run(search.program, text, search.judge.config)
    if result.status is not RunStatus.OK:
        verdict = NOT_FINISHED
    else:
        verdict = CORRECT if outputs_equal(result.stdout, expected) else WRONG
    return AimedInput(stage, method, text, verdict, result.status.value, result.stdout, expected)


def _keep(search: _Search, hits: list[_Target], aimed: AimedInput) -> None:
    for target in hits:
        if len(target.kept) < search.settings.kept_per_target:
            target.kept.append(aimed)
            target.stage = target.stage or aimed.stage


def _keep_valid(search: _Search, stage: str, method: str, text: str, expected: str,
                outcomes: Outcomes) -> None:
    hits = search.room(outcomes)
    if hits:
        search.counts[stage]["reaching"] += 1
        _keep(search, hits, _aimed(search, stage, method, text, expected))


def _refuse(search: _Search, stage: str, text: str, hits: list[_Target], reason: str) -> None:
    search.counts[stage]["refused"] += 1
    for target in hits:
        target.refused += 1
        if len(target.refusals) < MAX_REFUSAL_EXAMPLES:
            target.refusals.append(Refusal(stage, sha256_text(text), clip(text, PREVIEW_CHARS),
                                           reason))


def _flush(search: _Search) -> None:
    if not search.pending:
        return
    pending, search.pending = search.pending, []
    validity = search.judge.judge(search.problem, [text for _, _, text, _ in pending])
    for (stage, method, text, hits), found in zip(pending, validity, strict=True):
        if found.legal and found.expected is not None:
            _keep(search, hits, _aimed(search, stage, method, text, found.expected))
        else:
            _refuse(search, stage, text, hits, found.reason or "not_valid")


def _should_flush(search: _Search) -> bool:
    """Judge at once a first reacher of an open target; batch after a refusal."""
    if len(search.pending) >= JUDGE_CHUNK:
        return True
    return any(not t.reached and t.refused == 0 for *_, hits in search.pending for t in hits)


def _try(search: _Search, stage: str, method: str, text: str, refusal: str | None) -> None:
    """Trace one candidate; queue it if it reaches a target, or refuse it at once if illegal."""
    search.counts[stage]["tried"] += 1
    outcomes = _trace_run(search.program, text, search.judge.config,
                          refused=refusal is not None).outcomes
    hits = search.room(outcomes) if outcomes is not None else []
    if not hits:
        return
    search.counts[stage]["reaching"] += 1
    if refusal is not None:
        _refuse(search, stage, text, hits, refusal)
        return
    search.pending.append((stage, method, text, hits))
    if _should_flush(search):
        _flush(search)


def _new_texts(search: _Search, texts: Iterable[str], budget: int | None) -> Iterator[str]:
    """Distinct candidates in standard layout not seen before, at most ``budget`` of them."""
    queued: set[str] = set()
    for text in map(standard_layout, texts):
        if budget is not None and len(queued) >= budget:
            return
        if text and text not in search.seen and text not in queued:
            queued.add(text)
            yield text


def _feed(search: _Search, stage: str, method: str, texts: Iterable[str], budget: int | None,
          stop: Callable[[], bool]) -> None:
    """Trace new candidates until ``stop``; judge those that reach a target with room.

    Candidates go to the validators in chunks of ``LEGALITY_CHUNK`` first, so
    that one they refuse is traced only under the short refused limits.
    """
    candidates = _new_texts(search, texts, budget)
    while not stop():
        chunk = list(itertools.islice(candidates, LEGALITY_CHUNK))
        if not chunk:
            break
        for text, refusal in zip(chunk, search.judge.refusals(search.problem, chunk),
                                 strict=True):
            if stop():
                break
            search.seen.add(text)
            _try(search, stage, method, text, refusal)
    _flush(search)


def _stream_stage(search: _Search, frequency: Stream, per_input: Sequence[Outcomes | None],
                  more: Sequence[Stream]) -> None:
    for text, expected, outcomes in zip(frequency.inputs, frequency.expected, per_input,
                                        strict=True):
        search.counts[STREAM]["tried"] += 1
        if outcomes is not None:
            _keep_valid(search, STREAM, frequency.name, text, expected, outcomes)
    for stream in more:
        for text, expected in zip(stream.inputs, stream.expected, strict=True):
            if search.done:
                return
            if text in search.seen:
                continue
            search.seen.add(text)
            search.counts[STREAM]["tried"] += 1
            outcomes = _trace_run(search.program, text, search.judge.config).outcomes
            if outcomes is not None:
                _keep_valid(search, STREAM, stream.name, text, expected, outcomes)


def _seeds(target: _Target, frequency: Stream, per_input: Sequence[Outcomes | None],
           tests: Sequence[str], count: int) -> list[str]:
    """Inputs on which the target's site was evaluated first, then the tests and the rest."""
    site = target.site.site_id
    evaluated = [t for t, o in zip(frequency.inputs, per_input) if o is not None and any(o[site])]
    return list(dict.fromkeys([*evaluated, *tests, *frequency.inputs]))[:count]


def _search_stage(search: _Search, frequency: Stream, per_input: Sequence[Outcomes | None],
                  tests: Sequence[str], generator: InputGenerator | None, skip: int) -> None:
    settings = search.settings
    ranges = _ranges([*frequency.inputs, *tests])
    for target in search.targets:
        if target.reached or not target.hints.simple or not settings.mutations_per_target:
            continue
        seeds = _seeds(target, frequency, per_input, tests, settings.mutation_seeds)
        texts = (m for seed in seeds for m in mutations(seed, target.hints, ranges))
        _feed(search, SEARCH, MUTATION, texts, settings.mutations_per_target,
              lambda t=target: t.reached)
    if generator is not None and settings.extra_candidates and not search.done:
        texts = itertools.islice(generator.candidates(search.problem), skip,
                                 skip + settings.extra_candidates)
        _feed(search, SEARCH, GENERATOR, texts, None, lambda: search.done)


def _model_stage(search: _Search, asker: InputAsker) -> None:
    for target in search.targets:
        if not target.reached:
            target.model, inputs = asker.ask(search.problem, search.program, target.site,
                                             target.outcome, search.settings.model_inputs)
            _feed(search, MODEL, MODEL, inputs, None, lambda t=target: t.reached)


def _label(targets: Sequence[TargetResult], not_traced: Sequence[trace.NotTraced],
           settings: AimSettings, count_not_traced: bool
           ) -> tuple[str, AimedInput | None, int | None]:
    """A failure wins over an unreached target; then the not-traced rule (module text)."""
    wrong = next(((a, t.site_id) for t in targets for a in t.kept if a.verdict != CORRECT), None)
    if wrong is not None:
        return FAILURE_FOUND, *wrong
    by_rule = count_not_traced and bool(not_traced) and \
        settings.not_traced_rule == NOT_TRACED_UNRESOLVED
    unresolved = by_rule or any(not t.reached for t in targets)
    return (UNRESOLVED if unresolved else NO_FAILURE_FOUND), None, None


def aim_program(problem: Problem, program: str, judge: Judge, settings: AimSettings, *,
                frequency: Stream, more_streams: Sequence[Stream] = (),
                generator: InputGenerator | None = None, skip_candidates: int = 0,
                model: InputAsker | None = None, only_sites: Collection[int] | None = None,
                count_not_traced: bool = True) -> AimResult:
    """Aimed inputs for every rare outcome of ``program`` and its label (module text).

    ``frequency``: the frequency stream; ``skip_candidates``: how many of
    ``generator``'s candidates the streams read; ``only_sites``: allowed targets.
    """
    table, per_input = _table(program, frequency.inputs, judge.config)
    targets, structural = find_targets(table, settings, only_sites)
    search = _Search(problem, program, judge, settings, targets, set(frequency.inputs))
    tests = Stream(TESTS, tuple(map(standard_layout, problem.inputs)), problem.outputs, ())
    _stream_stage(search, frequency, per_input, (tests, *more_streams))
    if not search.done:
        _search_stage(search, frequency, per_input, tests.inputs, generator, skip_candidates)
    if not search.done and model is not None:
        _model_stage(search, model)
    frozen = tuple(t.freeze() for t in targets)
    label, witness, site = _label(frozen, table.not_traced, settings, count_not_traced)
    counts = {stage: StageCount(c["tried"], c["reaching"], c["refused"])
              for stage, c in search.counts.items()}
    return AimResult(label, frozen, tuple(structural), table.not_traced, witness, site, counts,
                     len(table.sites), table.n_inputs, table.n_traced)
