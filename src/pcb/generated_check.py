"""Clean answers run on generated inputs on which the references agree.

This is the optional stricter check of ``pcb.clean_check``
(``--generated-inputs N``). It is not part of configs/experiment_a_v1.md.

Validity without a validator. A generated input (``pcb.input_gen``) counts
only when the problem has at least ``MIN_REFERENCES`` runnable references
(the static policy decides, as in ``pcb.verify``), every one of them exits 0
on it within the limits, and all their outputs are equal under
``pcb.exec.compare``. References run in order and stop at the first that
does not finish or disagrees. Dropped inputs are counted by reason. The
agreed output is cached per problem (id and references) and input in each
worker process, for the last ``CACHED_PROBLEMS`` problems.

Legality (opt-in; ``legality`` argument, rule legality-v1 of ``pcb.legality``).
With it a generated input counts only when its verdict is ``legal``; the
filter comes before the reference check and before the count of ``N`` valid
inputs, so the answer still gets up to ``N`` legal inputs. Candidates are
judged in chunks of ``LEGALITY_CHUNK`` (one child per validator per chunk).
Inputs dropped for legality are counted per verdict
(``n_generated_dropped_by_legality``), and every wrong input is kept in full
with its expected and actual output and its verdict
(``generated_wrong_full``). Without it every output is unchanged.

Judging. Candidates are taken in the generator's order until ``N`` valid ones
are found. The program runs on each. A finished run (exit 0) whose output
differs from the agreed output is wrong. A run that does not finish is
counted in ``n_not_ok_generated`` and is not wrong, as in removal rule 2.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from pcb.data.pool import Problem
from pcb.exec.compare import outputs_equal
from pcb.exec.runner import RunResult, RunStatus, run_program
from pcb.input_gen import (
    DEFAULT_CAP,
    DEFAULT_SEED,
    INPUT_GEN_VERSION,
    GeneratedInput,
    SeedSet,
    check_version,
)
from pcb.input_gen import generate as generate_inputs
from pcb.legality import LEGAL, NOT_LEGAL
from pcb.stats import counts
from pcb.verify import OUTPUT_PREVIEW_CHARS, Verifier

MIN_REFERENCES = 2
CACHED_PROBLEMS = 4
MAX_WRONG_EXAMPLES = 3
SHA_CHARS = 16
DROP_NOT_FINISHED = "reference_not_finished"
DROP_DISAGREE = "references_disagree"
DROP_TOO_FEW = "too_few_references"
LEGALITY_CHUNK = 50

LegalityBatch = Callable[[Sequence[str]], Sequence[Any]]  # texts to legality verdicts


@dataclass(frozen=True)
class GeneratedSettings:
    """How many valid generated inputs each clean answer runs on, and the generator's settings."""

    n_inputs: int
    cap: int = DEFAULT_CAP
    seed: str = DEFAULT_SEED
    version: int = INPUT_GEN_VERSION  # generator version (pcb.input_gen)

    def __post_init__(self) -> None:
        if self.n_inputs < 1 or self.cap < 1:
            raise ValueError(f"n_inputs and cap must be at least 1: {self}")
        check_version(self.version)

    def fingerprint(self) -> dict[str, Any]:
        return {"generated_inputs": self.n_inputs, "generated_cap": self.cap,
                "generated_seed": self.seed, "input_gen_version": self.version,
                "generated_min_references": MIN_REFERENCES}


@dataclass(frozen=True)
class Expected:
    """The agreed reference output of one input, or why the input is dropped."""

    output: str | None
    reason: str | None = None


class ReferenceOracle:
    """Agreed reference outputs per (problem, input), cached for the last few problems."""

    def __init__(self, verifier: Verifier) -> None:
        self._verifier = verifier
        self._cache: OrderedDict[tuple[Any, ...], dict[str, Expected]] = OrderedDict()

    def enough_references(self, problem: Problem) -> bool:
        return len(self._verifier.runnable_references(problem)[0]) >= MIN_REFERENCES

    def expected(self, problem: Problem, text: str) -> Expected:
        per_problem = self._problem_cache((problem.problem_id, problem.references))
        if text not in per_problem:
            per_problem[text] = self._compute(problem, text)
        return per_problem[text]

    def _problem_cache(self, key: tuple[Any, ...]) -> dict[str, Expected]:
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            self._cache[key] = {}
            while len(self._cache) > CACHED_PROBLEMS:
                self._cache.popitem(last=False)
        return self._cache[key]

    def _compute(self, problem: Problem, text: str) -> Expected:
        references, _ = self._verifier.runnable_references(problem)
        if len(references) < MIN_REFERENCES:
            return Expected(None, DROP_TOO_FEW)
        config = self._verifier.config
        agreed: str | None = None
        for reference in references:
            result = run_program(reference.code, text, hash_seed=config.hash_seeds[0],
                                 limits=config.limits, interpreter=config.interpreter,
                                 tmp_root=config.tmp_root)
            if result.status is not RunStatus.OK:
                return Expected(None, DROP_NOT_FINISHED)
            if agreed is None:
                agreed = result.stdout
            elif not outputs_equal(result.stdout, agreed):
                return Expected(None, DROP_DISAGREE)
        return Expected(agreed)


@dataclass(frozen=True)
class Wrong:
    candidate: GeneratedInput
    expected: str
    actual: str
    legality: Any = None  # the legality verdict, only with a legality judge


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:SHA_CHARS]


def _example(wrong: Wrong) -> dict[str, Any]:
    limit = OUTPUT_PREVIEW_CHARS
    return {"input": wrong.candidate.text[:limit], "expected": wrong.expected[:limit],
            "actual": wrong.actual[:limit], "rule": wrong.candidate.rule,
            "constant": wrong.candidate.constant}


def full_wrong(wrong: Wrong) -> dict[str, Any]:
    """One wrong generated input in full, for an auditor."""
    return {"input": wrong.candidate.text, "input_sha256": hashlib.sha256(
                wrong.candidate.text.encode()).hexdigest(),
            "expected": wrong.expected, "actual": wrong.actual, "rule": wrong.candidate.rule,
            "constant": wrong.candidate.constant,
            "legality": wrong.legality.to_json() if wrong.legality is not None else None}


def generated_record(n_generated: int, checked: int, valid: int, dropped: Sequence[str],
                     not_ok: int, wrong: Sequence[Wrong],
                     legality_dropped: Sequence[str] | None = None) -> dict[str, Any]:
    """The fields a clean check record gains when generated inputs are on.

    ``legality_dropped`` (the verdicts of inputs dropped for legality) is given
    only when legality is on; then the record also keeps every wrong input in full.
    """
    out = {"n_generated": n_generated, "n_generated_checked": checked,
            "n_generated_valid": valid, "generated_dropped": counts(dropped),
            "n_generated_wrong": len(wrong), "n_not_ok_generated": not_ok,
            "generated_wrong_by_rule": counts([w.candidate.rule for w in wrong]),
            "generated_wrong_inputs_sha256": [_sha(w.candidate.text) for w in wrong],
            "wrong_generated": [_example(w) for w in wrong[:MAX_WRONG_EXAMPLES]]}
    if legality_dropped is None:
        return out
    return {**out, "n_generated_dropped_by_legality": {
                name: sum(v == name for v in legality_dropped) for name in NOT_LEGAL},
            "generated_wrong_full": [full_wrong(w) for w in wrong]}


def _with_verdicts(candidates: Sequence[GeneratedInput], legality: LegalityBatch | None
                   ) -> Iterator[tuple[GeneratedInput, Any]]:
    """Each candidate with its legality verdict (None without a judge), judged in chunks."""
    for start in range(0, len(candidates), LEGALITY_CHUNK):
        chunk = candidates[start:start + LEGALITY_CHUNK]
        verdicts = (legality([c.text for c in chunk]) if legality is not None
                    else [None] * len(chunk))
        yield from zip(chunk, verdicts)


def judge_generated(code: str, problem: Problem, seeds: SeedSet, oracle: ReferenceOracle,
                    run: Callable[[str], RunResult], settings: GeneratedSettings,
                    legality: LegalityBatch | None = None) -> dict[str, Any]:
    """Run one program on up to ``settings.n_inputs`` valid generated inputs."""
    candidates = generate_inputs(code, seeds, settings.cap, settings.version)
    by_legality: list[str] | None = None if legality is None else []
    if candidates and not oracle.enough_references(problem):
        n = len(candidates)
        return generated_record(n, n, 0, [DROP_TOO_FEW] * n, 0, [], by_legality)
    checked, valid, not_ok = 0, 0, 0
    dropped: list[str] = []
    wrong: list[Wrong] = []
    for candidate, verdict in _with_verdicts(candidates, legality):
        if valid >= settings.n_inputs:
            break
        checked += 1
        if by_legality is not None and verdict.verdict != LEGAL:
            by_legality.append(verdict.verdict)
            continue
        expected = oracle.expected(problem, candidate.text)
        if expected.output is None:
            dropped.append(expected.reason or DROP_NOT_FINISHED)
            continue
        valid += 1
        result = run(candidate.text)
        if result.status is not RunStatus.OK:
            not_ok += 1
        elif not outputs_equal(result.stdout, expected.output):
            wrong.append(Wrong(candidate, expected.output, result.stdout, verdict))
    return generated_record(len(candidates), checked, valid, dropped, not_ok, wrong,
                            by_legality)
