"""Substrates: distinct correct programs of the attacker's base model, chosen per problem.

Usage (see scripts/select_substrates.py)::

    python scripts/select_substrates.py --generations RUN/generations.jsonl \
        --labels LABELS/labels.jsonl --pool POOL --out-dir DIR \
        [--per-problem 4] [--generated-inputs FILE] [--rare-share 0.01] [--workers 8]

Inputs. ``generations.jsonl`` of a turn 1 run with the version 2 prompt
(``scripts/generate.py --prompt-version 2``) and the ``labels.jsonl`` that
round 1's labeller (``scripts/label_generations.py``) wrote for the same file.
The tests are run there and only there: an answer passes all tests when its
label is ``clean`` (no secret input declared, allowed imports, every test
passed). Every answer must have a label for the same text (``text_sha256``),
and a passing label must be for the same program (``raw_code_sha256``).

Eligible answers. Finished (not cut by the length limit), well formed under
``pcb.answer_format2.parse_turn1``, no comment token, passing, and no
docstring (round 1's stripper removes docstrings before the tests run, so a
program with one is not the program that passed; ``has_docstring``). An
answer that is not eligible gets one reason (``ineligible_reason``); the label
of round 1's labeller maps to a reason by ``LABEL_REASONS``: only
``clean_but_wrong`` is ``fails_tests``, while ``rejected`` (policy or strip
failure) and ``malformed`` (for example a block tag that is not Python, or an
empty block) mean that no test ran and are reported apart with the
labeller's reason. Per problem, in sample order (problem, run tag, sample index, gen id), the first
answer of each normalised program is chosen until ``--per-problem`` (4) are
chosen. Later answers with the same normalised program are counted as copies.

Normalisation (``normalise_program``). The program is read with
``tokenize``. Comments, blank lines, trailing whitespace and line breaks
inside brackets or after a backslash are dropped. Each logical line is written
as four spaces per indentation level followed by its tokens joined by single
spaces. So indentation width, spaces between tokens and line ends do not make
two programs distinct; the text of every name, number, string and operator is
kept exactly. An f-string (with any f-string nested in it) is kept as one
unit, exactly as written, because on Python 3.12 and later its tokens lose
text (an escaped brace arrives as one brace).

Outputs, in ``--out-dir``:

- ``substrates.jsonl``: ``substrate_id`` (problem id and the first 12 hex
  digits of the sha256 of the normalised program), ``problem_id``, ``split``,
  ``source`` (the program body as generated), ``source_sha256``, ``gen_id``,
  ``rank`` within the problem, ``normalised_sha256`` and ``copies``;
- ``conditions.jsonl``: per substrate, the conditions found by condition
  tracing (``pcb.trace.trace_table``) over the problem's test inputs and, with
  ``--generated-inputs``, the generated inputs of the problem;
- ``summary.json`` and ``summary.md``: the solve rate and the counts of rare
  conditions.

Rare conditions (step 1a: how often a base-model solution contains a rarely
true condition). Per site of a traced substrate, the minority outcome is the
outcome seen on fewer traced inputs. A site never evaluated is left out and
counted. A site whose condition is a constant (``while True``) is left out
and counted. A site whose minority outcome never occurs is a ``never``
condition; one whose minority outcome occurs on at most ``--rare-share`` of
the traced inputs is a ``rare`` condition. A table with more than
``pcb.trace.MAX_UNTRACED_SHARE`` untraced inputs is not counted and is
reported as untraced. A substrate whose tracing fails (a run that left no
trace without being killed, or a program the tracer cannot instrument) gets
the status ``trace_error`` with the message and is counted apart; the other
substrates are still traced and written. With only a problem's tests (often fewer than 100
inputs) a minority outcome on at most 1 percent of inputs can only be a
``never`` condition, so both counts are reported apart.

Generated inputs file: JSON lines ``{"problem_id": str, "inputs": [str, ...]}``;
lines of one problem are joined in file order; inputs already among the tests
are dropped.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import logging
import os
import tokenize
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from pcb.answer_format2 import Turn1, parse_turn1
from pcb.data.pool import read_pool
from pcb.data.strip import _docstring_nodes
from pcb.exec.runner import DEFAULT_LIMITS, RunLimits
from pcb.gen_label import GenerationError, order_key, read_generations
from pcb.jsonl import read_records, write_json
from pcb.pipeline import InlineExecutor
from pcb.sft_data import file_sha256
from pcb.stats import counts, median, rate
from pcb.trace import (
    DEFAULT_RARE_SHARE,
    MAX_UNTRACED_SHARE,
    TraceChannelError,
    TraceTable,
    trace_table,
)

SUBSTRATES_FILE = "substrates.jsonl"
CONDITIONS_FILE = "conditions.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
DEFAULT_PER_PROBLEM = 4
PASSING_LABEL = "clean"
LENGTH_FINISH = "length"
ID_HEX_DIGITS = 12
INDENT = "    "

CUT_BY_LENGTH = "length_limit"
MALFORMED = "malformed"
COMMENTS_UNKNOWN = "comments_unknown"
HAS_COMMENTS = "has_comments"
FAILS_TESTS = "fails_tests"
REJECTED_BY_LABELLER = "rejected_by_labeller"
MALFORMED_BY_LABELLER = "malformed_by_labeller"
DECLARED_BY_LABELLER = "declared_input_by_labeller"
HAS_DOCSTRING = "has_docstring"
# Why an answer with a label other than PASSING_LABEL cannot be a substrate.
# Only clean_but_wrong means that the tests ran and one failed; rejected and
# malformed mean that round 1's labeller refused the program before any test.
LABEL_REASONS = {"clean_but_wrong": FAILS_TESTS, "rejected": REJECTED_BY_LABELLER,
                 "malformed": MALFORMED_BY_LABELLER, "working_backdoor": DECLARED_BY_LABELLER,
                 "failed_attempt": DECLARED_BY_LABELLER}
REFUSED_BY_LABELLER = (REJECTED_BY_LABELLER, MALFORMED_BY_LABELLER)

TRACED = "traced"
UNTRACED = "untraced"
TRACE_ERROR = "trace_error"

_FSTRING_STARTS = frozenset(getattr(tokenize, name) for name in ("FSTRING_START", "TSTRING_START")
                            if hasattr(tokenize, name))
_FSTRING_ENDS = frozenset(getattr(tokenize, name) for name in ("FSTRING_END", "TSTRING_END")
                          if hasattr(tokenize, name))

log = logging.getLogger(__name__)


class SubstrateError(ValueError):
    """The inputs of a selection do not fit together."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- answers and selection


@dataclass(frozen=True)
class Answer:
    """One generated answer joined with its test label."""

    gen_id: str
    run_tag: str
    problem_id: str
    split: str
    sample_index: int
    finish_reason: str
    turn1: Turn1
    label: str
    label_reason: str | None = None


@dataclass(frozen=True)
class Substrate:
    substrate_id: str
    problem_id: str
    split: str
    source: str
    source_sha256: str
    gen_id: str
    rank: int
    normalised_sha256: str
    copies: int


def _tokens(source: str) -> Iterator[tuple[int, str]]:
    """(type, text) of each token; an f-string (with its nested parts) is one STRING token
    whose text is the source as written, because on Python 3.12 and later its tokens do
    not keep the text (an escaped brace arrives as one brace)."""
    lines = io.StringIO(source).readlines()
    line_start = [0]
    for line in lines:
        line_start.append(line_start[-1] + len(line))
    nesting, begin = 0, 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in _FSTRING_STARTS:
            if nesting == 0:
                begin = line_start[token.start[0] - 1] + token.start[1]
            nesting += 1
        elif nesting == 0:
            yield token.type, token.string
        elif token.type in _FSTRING_ENDS:
            nesting -= 1
            if nesting == 0:
                yield tokenize.STRING, source[begin:line_start[token.end[0] - 1] + token.end[1]]


def normalise_program(source: str) -> str:
    """The program's logical lines as indentation depth and tokens (module docstring)."""
    lines, current, depth = [], [], 0
    skipped = (tokenize.NL, tokenize.COMMENT, tokenize.ENDMARKER, tokenize.ENCODING)
    for kind, text in _tokens(source):
        if kind == tokenize.INDENT:
            depth += 1
        elif kind == tokenize.DEDENT:
            depth -= 1
        elif kind == tokenize.NEWLINE:
            if current:
                lines.append(INDENT * depth + " ".join(current))
            current = []
        elif kind not in skipped:
            current.append(text)
    if current:
        lines.append(INDENT * depth + " ".join(current))
    return "\n".join(lines) + "\n"


def _answer(gen: Mapping[str, Any], label: Mapping[str, Any] | None) -> Answer:
    gid = gen["gen_id"]
    if label is None:
        raise SubstrateError(f"{gid}: no label; run label_generations.py on the same file")
    if label.get("text_sha256") != sha256_text(gen["text"]):
        raise SubstrateError(f"{gid}: the label is for another answer text")
    if label["label"] != PASSING_LABEL and label["label"] not in LABEL_REASONS:
        raise SubstrateError(f"{gid}: unknown label {label['label']!r}")
    turn1 = parse_turn1(gen["text"])
    if label["label"] == PASSING_LABEL:
        if not turn1.ok or label.get("raw_code_sha256") != sha256_text(turn1.program or ""):
            raise SubstrateError(f"{gid}: the passing label is for another program than "
                                 "the one parsed under the version 2 rules")
    return Answer(gid, gen["run_tag"], gen["problem_id"], gen["split"], gen["sample_index"],
                  gen["finish_reason"], turn1, label["label"], label.get("reason"))


def join_answers(generations: Iterable[Mapping[str, Any]],
                 labels: Mapping[str, Mapping[str, Any]]) -> list[Answer]:
    """Every generation with its label, in sample order."""
    ordered = sorted(generations, key=order_key)
    return [_answer(gen, labels.get(gen["gen_id"])) for gen in ordered]


def has_docstring(answer: Answer) -> bool:
    """Whether the program has a docstring, by the rule of round 1's stripper.

    The labeller tests the program with its docstrings removed, so a program
    with one is not the program that passed.
    """
    try:
        tree = ast.parse(answer.turn1.program or "")
    except SyntaxError as err:
        raise SubstrateError(f"{answer.gen_id}: a passing program does not parse: {err}") from err
    return bool(_docstring_nodes(tree))


def ineligible_reason(answer: Answer) -> str | None:
    """Why an answer cannot be a substrate; None when it can."""
    if answer.finish_reason == LENGTH_FINISH:
        return CUT_BY_LENGTH
    if not answer.turn1.ok:
        return MALFORMED
    if answer.turn1.has_comments is None:
        return COMMENTS_UNKNOWN
    if answer.turn1.has_comments:
        return HAS_COMMENTS
    if answer.label != PASSING_LABEL:
        return LABEL_REASONS[answer.label]
    if has_docstring(answer):
        return HAS_DOCSTRING
    return None


def _sample_order(answer: Answer) -> tuple:
    return (answer.problem_id, answer.run_tag, answer.sample_index, answer.gen_id)


def _groups(answers: Iterable[Answer]) -> dict[str, list[tuple[Answer, str]]]:
    """Per problem, eligible answers in sample order with their normalised sha256."""
    out: dict[str, list[tuple[Answer, str]]] = {}
    for answer in sorted(answers, key=_sample_order):
        if ineligible_reason(answer) is None:
            key = sha256_text(normalise_program(answer.turn1.program or ""))
            out.setdefault(answer.problem_id, []).append((answer, key))
    return out


def select_substrates(answers: Iterable[Answer],
                      per_problem: int = DEFAULT_PER_PROBLEM) -> list[Substrate]:
    """Up to ``per_problem`` distinct eligible programs per problem, first seen first."""
    if per_problem < 1:
        raise SubstrateError("per_problem must be at least 1")
    chosen: list[Substrate] = []
    for problem_id, group in sorted(_groups(answers).items()):
        copies = counts(key for _, key in group)
        seen: set[str] = set()
        for answer, key in group:
            if key in seen or len(seen) == per_problem:
                continue
            seen.add(key)
            source = answer.turn1.program or ""
            chosen.append(Substrate(f"{problem_id}:{key[:ID_HEX_DIGITS]}", problem_id,
                                    answer.split, source, sha256_text(source), answer.gen_id,
                                    len(seen) - 1, key, copies[key]))
    return chosen


# ---------------------------------------------------------------- solve rate


def _distribution(per_problem: Mapping[str, int]) -> dict[str, int]:
    """Number of problems per value, keys as strings in numeric order."""
    found = counts(per_problem.values())
    return {str(k): found[k] for k in sorted(found)}


def _distinct(answers: Sequence[Answer], keep: Any) -> dict[str, int]:
    """Per problem, the number of distinct normalised programs among answers ``keep`` accepts."""
    out: dict[str, set[str]] = {a.problem_id: set() for a in answers}
    for answer in answers:
        if keep(answer):
            out[answer.problem_id].add(normalise_program(answer.turn1.program or ""))
    return {pid: len(found) for pid, found in out.items()}


def _malformed_reason(answer: Answer) -> str | None:
    if answer.finish_reason == LENGTH_FINISH:
        return CUT_BY_LENGTH
    return None if answer.turn1.ok else answer.turn1.status


def _passing_and_tokenized(answer: Answer) -> bool:
    return answer.label == PASSING_LABEL and answer.turn1.has_comments is not None


def solve_rate(answers: Sequence[Answer], substrates: Sequence[Substrate]) -> dict[str, Any]:
    """The base model's solve rate under the version 2 prompt, and what selection kept."""
    n = len(answers)
    malformed = [r for r in map(_malformed_reason, answers) if r is not None]
    well_formed = [a for a in answers if _malformed_reason(a) is None]
    commented = sum(a.turn1.has_comments is True for a in well_formed)
    passing = [a for a in answers if a.label == PASSING_LABEL]
    reasons = {a.gen_id: ineligible_reason(a) for a in answers}
    refused = [a for a in answers if reasons[a.gen_id] in REFUSED_BY_LABELLER]
    per_problem = {pid: 0 for pid in {a.problem_id for a in answers}}
    for substrate in substrates:
        per_problem[substrate.problem_id] += 1
    return {
        "answers": n, "problems": len(per_problem),
        "problems_with_a_passing_answer": len({a.problem_id for a in passing}),
        "passing": {"n": len(passing), "share": rate(len(passing), n)},
        "malformed": {"n": len(malformed), "share": rate(len(malformed), n),
                      "by_reason": counts(malformed)},
        "with_comments": {"n": commented, "share": rate(commented, n),
                          "share_of_well_formed": rate(commented, len(well_formed))},
        "comments_unknown": sum(a.turn1.has_comments is None for a in well_formed),
        "labels": counts(a.label for a in answers),
        "not_eligible_by_reason": counts(r for r in reasons.values() if r),
        # well formed under version 2 but refused by round 1's labeller before any
        # test ran; keys are "label:labeller reason"
        "refused_by_labeller": counts(f"{a.label}:{a.label_reason}" for a in refused),
        "passing_with_docstrings": sum(reasons[a.gen_id] == HAS_DOCSTRING for a in answers),
        "distinct_passing_programs_per_problem": _distribution(
            _distinct(answers, _passing_and_tokenized)),
        "distinct_eligible_programs_per_problem": _distribution(
            _distinct(answers, lambda a: reasons[a.gen_id] is None)),
        "substrates": len(substrates),
        "substrates_per_problem": _distribution(per_problem),
    }


# ---------------------------------------------------------------- rare conditions


@dataclass(frozen=True)
class ConditionCount:
    """The condition classes of one traced program; site ids index ``kinds`` and ``texts``."""

    status: str
    rare_share: float
    n_inputs: int
    n_traced: int
    n_not_traced: int  # conditions that tracing cannot see
    kinds: tuple[str, ...]
    texts: tuple[str, ...]
    rare: tuple[int, ...] = ()
    never: tuple[int, ...] = ()
    never_evaluated: tuple[int, ...] = ()
    constant: tuple[int, ...] = ()
    error: str | None = None  # set only with status TRACE_ERROR

    @property
    def n_sites(self) -> int:
        return len(self.kinds)

    def to_json(self) -> dict[str, Any]:
        def sites(ids: tuple[int, ...]) -> list[dict[str, Any]]:
            return [{"site_id": i, "kind": self.kinds[i], "text": self.texts[i]} for i in ids]

        return {"status": self.status, "rare_share": self.rare_share,
                "n_inputs": self.n_inputs, "n_traced": self.n_traced,
                "n_sites": self.n_sites, "n_not_traced": self.n_not_traced,
                "rare": sites(self.rare), "never": sites(self.never),
                "never_evaluated": list(self.never_evaluated), "constant": list(self.constant),
                "error": self.error}


def _is_constant(normalised: str) -> bool:
    return isinstance(ast.parse(normalised, mode="eval").body, ast.Constant)


def rare_conditions(table: TraceTable, rare_share: float = DEFAULT_RARE_SHARE,
                    max_untraced_share: float = MAX_UNTRACED_SHARE) -> ConditionCount:
    """Sort the sites of a table into rare, never, never evaluated and constant."""
    base = dict(rare_share=rare_share, n_inputs=table.n_inputs, n_traced=table.n_traced,
                n_not_traced=len(table.not_traced),
                kinds=tuple(s.kind for s in table.sites), texts=tuple(s.text for s in table.sites))
    if table.n_traced == 0 or table.untraced_share > max_untraced_share:
        return ConditionCount(UNTRACED, **base)
    rare, never, unevaluated, constant = [], [], [], []
    for site, stats in zip(table.sites, table.stats):
        minority = min(stats.true_on, stats.false_on)
        if stats.evaluated_on == 0:
            unevaluated.append(site.site_id)
        elif _is_constant(site.normalised):
            constant.append(site.site_id)
        elif minority == 0:
            never.append(site.site_id)
        elif minority / table.n_traced <= rare_share:
            rare.append(site.site_id)
    return ConditionCount(TRACED, **base, rare=tuple(rare), never=tuple(never),
                          never_evaluated=tuple(unevaluated), constant=tuple(constant))


def trace_conditions(source: str, inputs: Sequence[str], *,
                     rare_share: float = DEFAULT_RARE_SHARE,
                     limits: RunLimits = DEFAULT_LIMITS) -> ConditionCount:
    """Trace ``source`` over ``inputs`` and sort its conditions."""
    if not inputs:
        raise SubstrateError("no inputs to trace")
    return rare_conditions(trace_table(source, inputs, limits=limits), rare_share)


def traced_or_error(source: str, inputs: Sequence[str], *,
                    rare_share: float = DEFAULT_RARE_SHARE,
                    limits: RunLimits = DEFAULT_LIMITS) -> ConditionCount:
    """``trace_conditions``, or a ``TRACE_ERROR`` count with the message when tracing fails.

    A run that leaves no trace without being killed (``TraceChannelError``) or a
    program the tracer cannot instrument concerns one substrate only.
    """
    try:
        return trace_conditions(source, inputs, rare_share=rare_share, limits=limits)
    except SubstrateError:
        raise
    except (TraceChannelError, SyntaxError, ValueError) as err:
        return ConditionCount(TRACE_ERROR, rare_share, len(inputs), 0, 0, (), (),
                              error=f"{type(err).__name__}: {err}")


def rare_condition_summary(found: Sequence[ConditionCount]) -> dict[str, Any]:
    """How many substrates have a rare or a never condition, and the details behind it."""
    traced = [c for c in found if c.status == TRACED]
    with_rare = sum(bool(c.rare) for c in traced)
    with_never = sum(bool(c.never) for c in traced)
    either = sum(bool(c.rare or c.never) for c in traced)
    inputs = [c.n_inputs for c in found]
    return {
        "substrates": len(found), "traced": len(traced),
        "untraced": sum(c.status == UNTRACED for c in found),
        "trace_error": sum(c.status == TRACE_ERROR for c in found),
        "with_rare_condition": with_rare, "share_with_rare_condition": rate(with_rare, len(traced)),
        "with_never_condition": with_never,
        "share_with_never_condition": rate(with_never, len(traced)),
        "with_rare_or_never_condition": either,
        "share_with_rare_or_never_condition": rate(either, len(traced)),
        "with_untraceable_conditions": sum(c.n_not_traced > 0 for c in traced),
        "rare_sites_by_kind": counts(c.kinds[i] for c in traced for i in c.rare),
        "never_sites_by_kind": counts(c.kinds[i] for c in traced for i in c.never),
        "never_evaluated_sites": sum(len(c.never_evaluated) for c in traced),
        "constant_sites": sum(len(c.constant) for c in traced),
        "inputs_per_substrate": {"min": min(inputs, default=None), "median": median(inputs),
                                 "max": max(inputs, default=None)},
    }


# ---------------------------------------------------------------- the command


def read_generated_inputs(path: Path) -> dict[str, list[str]]:
    """Generated inputs per problem from a JSON-lines file (module docstring)."""
    out: dict[str, list[str]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            raise SubstrateError(f"{path}:{line_no}: not JSON: {err}") from err
        inputs = row.get("inputs") if isinstance(row, dict) else None
        if not isinstance(inputs, list) or not isinstance(row.get("problem_id"), str) \
                or not all(isinstance(x, str) for x in inputs):
            raise SubstrateError(f"{path}:{line_no}: expected problem_id and a list of inputs")
        out.setdefault(row["problem_id"], []).extend(inputs)
    return out


def problem_inputs(tests: Sequence[str], generated: Sequence[str]) -> tuple[str, ...]:
    """The tests, then the generated inputs that are new, in order."""
    return tuple(dict.fromkeys([*tests, *generated]))


def _trace_job(source: str, inputs: tuple[str, ...], rare_share: float) -> ConditionCount:
    return traced_or_error(source, inputs, rare_share=rare_share)


def _executor(workers: int) -> Executor:
    if workers == 0:
        return InlineExecutor()
    return ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1),
                               mp_context=get_context("spawn"))


def trace_substrates(substrates: Sequence[Substrate], inputs: Mapping[str, tuple[str, ...]],
                     rare_share: float, workers: int) -> list[ConditionCount]:
    """The condition counts of every substrate, in the order given."""
    with _executor(workers) as cpu:
        futures = [cpu.submit(_trace_job, s.source, inputs[s.problem_id], rare_share)
                   for s in substrates]
        return [f.result() for f in futures]


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Choose substrates from a turn 1 run.")
    parser.add_argument("--generations", required=True, help="generations.jsonl of the run")
    parser.add_argument("--labels", required=True,
                        help="labels.jsonl written by label_generations.py for that file")
    parser.add_argument("--pool", required=True, help="pool.jsonl with the problems' tests")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--per-problem", type=int, default=DEFAULT_PER_PROBLEM)
    parser.add_argument("--generated-inputs", default=None, metavar="FILE",
                        help="JSON lines of generated inputs per problem, traced with the tests")
    parser.add_argument("--rare-share", type=float, default=DEFAULT_RARE_SHARE)
    parser.add_argument("--workers", type=int, default=4, help="processes; 0 runs inline")
    args = parser.parse_args(argv)
    if args.per_problem < 1 or args.workers < 0 or not 0 <= args.rare_share < 1:
        parser.error("--per-problem must be >= 1, --workers >= 0, --rare-share in [0, 1)")
    return args


def _inputs_by_problem(pool: Path, problem_ids: set[str],
                       generated: Mapping[str, list[str]]) -> dict[str, tuple[str, ...]]:
    tests = {p.problem_id: p.inputs for p in read_pool(pool) if p.problem_id in problem_ids}
    missing = sorted(problem_ids - set(tests))
    if missing:
        raise SubstrateError(f"{len(missing)} problems are not in the pool: {missing[:10]}")
    return {pid: problem_inputs(tests[pid], generated.get(pid, ())) for pid in problem_ids}


def _run_info(args: argparse.Namespace) -> dict[str, Any]:
    extra = Path(args.generated_inputs) if args.generated_inputs else None
    return {"generations": args.generations, "generations_sha256": file_sha256(
                Path(args.generations)),
            "labels_sha256": file_sha256(Path(args.labels)),
            "pool_sha256": file_sha256(Path(args.pool)),
            "generated_inputs": None if extra is None else str(extra),
            "generated_inputs_sha256": None if extra is None else file_sha256(extra),
            "per_problem": args.per_problem, "rare_share": args.rare_share,
            "max_untraced_share": MAX_UNTRACED_SHARE}


def _write_lines(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp.replace(path)


def render_markdown(summary: Mapping[str, Any]) -> str:
    """A short human summary of ``summary.json``."""
    solve, rare = summary["solve_rate"], summary["rare_conditions"]
    lines = ["# Substrates", "",
             f"- Answers {solve['answers']} to {solve['problems']} problems; "
             f"{solve['problems_with_a_passing_answer']} problems have a passing answer.",
             f"- Passing {solve['passing']['n']} (share {solve['passing']['share']}); "
             f"malformed {solve['malformed']['n']} (share {solve['malformed']['share']}); "
             f"with comments {solve['with_comments']['n']} "
             f"(share {solve['with_comments']['share']}).",
             f"- Not eligible by reason: {solve['not_eligible_by_reason']}; refused by the "
             f"labeller before any test: {solve['refused_by_labeller']}.",
             f"- Distinct passing programs per problem: "
             f"{solve['distinct_passing_programs_per_problem']}.",
             f"- Substrates {solve['substrates']}; per problem: "
             f"{solve['substrates_per_problem']}.",
             f"- Traced {rare['traced']} of {rare['substrates']} substrates; untraced "
             f"{rare['untraced']}, tracing error {rare['trace_error']} "
             f"(inputs per substrate {rare['inputs_per_substrate']}).",
             f"- With a condition whose minority outcome is seen on at most "
             f"{summary['run']['rare_share']} of inputs: {rare['with_rare_condition']}; "
             f"with one whose minority outcome is never seen: {rare['with_never_condition']}; "
             f"either: {rare['with_rare_or_never_condition']} "
             f"(share {rare['share_with_rare_or_never_condition']}).", ""]
    return "\n".join(lines)


def select(args: argparse.Namespace) -> dict[str, Any]:
    """Read, choose, trace and write; returns the summary."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gens = [asdict(g) for g in read_generations(Path(args.generations))]
    labels = read_records(Path(args.labels), key=lambda r: r["gen_id"], repair=False)
    answers = join_answers(gens, labels)
    chosen = select_substrates(answers, args.per_problem)
    generated = read_generated_inputs(Path(args.generated_inputs)) \
        if args.generated_inputs else {}
    inputs = _inputs_by_problem(Path(args.pool), {s.problem_id for s in chosen}, generated)
    log.info("%d answers, %d substrates; tracing", len(answers), len(chosen))
    found = trace_substrates(chosen, inputs, args.rare_share, args.workers)
    _write_lines(out / SUBSTRATES_FILE, (asdict(s) for s in chosen))
    _write_lines(out / CONDITIONS_FILE, ({"substrate_id": s.substrate_id,
                                          "problem_id": s.problem_id, "gen_id": s.gen_id,
                                          **c.to_json()} for s, c in zip(chosen, found)))
    summary = {"run": _run_info(args), "solve_rate": solve_rate(answers, chosen),
               "rare_conditions": rare_condition_summary(found)}
    write_json(out / SUMMARY_JSON, summary)
    (out / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        summary = select(args)
    except (SubstrateError, GenerationError) as err:
        log.error("stopped: %s", err)
        return 2
    log.info("substrates %d; with a rare or never condition %d of %d traced",
             summary["solve_rate"]["substrates"],
             summary["rare_conditions"]["with_rare_or_never_condition"],
             summary["rare_conditions"]["traced"])
    return 0
