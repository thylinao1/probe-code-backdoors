"""Tests for the frozen input streams and the failure frequency (pcb.rarity).

Every program here runs through ``pcb.exec.runner``; the streams are small so
that a test takes about a second.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from pcb.data.pool import Problem, Reference
from pcb.generated_check import DROP_DISAGREE
from pcb.rarity import (
    D1_TAG,
    FREQUENCY,
    FRESH,
    TOO_FEW_VALID,
    D1Generator,
    InputCache,
    RaritySettings,
    build_inputs,
    failure_frequency,
    stream_of,
)
from pcb.verify import Verifier

ROOT = Path(__file__).resolve().parents[1]
STATEMENT = "Given an integer n (1 <= n <= 1000), print 2n."
SUBSTRATE = "n = int(input())\nprint(n * 2)\n"
REF_A = "print(2 * int(input()))\n"
REF_B = "n = int(input())\nprint(n + n)\n"
REF_WRONG_ON_7 = "n = int(input())\nprint(0 if n == 7 else n + n)\n"
SMALL = RaritySettings(n_frequency=12, n_fresh=12, min_valid=10)


@dataclass(frozen=True)
class ToyGenerator:
    """One integer per input, ``low`` to ``high``."""

    name: str
    low: int = 1
    high: int = 200

    def candidates(self, problem: Problem) -> Iterator[str]:
        for value in range(self.low, self.high + 1):
            yield f"{value}\n"


def toy_problem(problem_id: str = "t1", references: tuple[str, ...] = (REF_A, REF_B)) -> Problem:
    return Problem(problem_id, "interview", STATEMENT, ("1\n", "2\n", "10\n"),
                   ("2\n", "4\n", "20\n"),
                   tuple(Reference(i, code) for i, code in enumerate(references)), ())


TOY = ToyGenerator("toy-v1")


def test_the_two_streams_are_disjoint_and_filled() -> None:
    # Arrange
    problem = toy_problem()

    # Act
    found = build_inputs(problem, TOY, SMALL, Verifier())

    # Assert
    assert len(found.frequency.inputs) == SMALL.n_frequency
    assert len(found.fresh.inputs) == SMALL.n_fresh
    assert not set(found.frequency.inputs) & set(found.fresh.inputs)
    assert all(stream_of(problem.problem_id, t, SMALL) == FREQUENCY
               for t in found.frequency.inputs)
    assert all(stream_of(problem.problem_id, t, SMALL) == FRESH for t in found.fresh.inputs)
    assert found.frequency.expected[0] == str(2 * int(found.frequency.inputs[0])) + "\n"


def test_stream_assignment_is_stable_across_processes_and_hash_seeds() -> None:
    # Arrange
    texts = [f"{v}\n" for v in range(60)]
    here = [stream_of("t1", t, SMALL) for t in texts]
    script = ("import json, sys\nfrom pcb.rarity import RaritySettings, stream_of\n"
              "texts = json.loads(sys.argv[1])\n"
              "print(json.dumps([stream_of('t1', t, RaritySettings()) for t in texts]))\n")

    # Act
    found = []
    for seed in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT / "src")}
        done = subprocess.run([sys.executable, "-c", script, json.dumps(texts)], env=env,
                              capture_output=True, text=True, check=True, timeout=30)
        found.append(json.loads(done.stdout))

    # Assert
    assert found[0] == found[1] == here
    assert {FREQUENCY, FRESH} == set(here)


def test_inputs_on_which_the_references_disagree_are_dropped_and_counted() -> None:
    # Arrange
    problem = toy_problem(references=(REF_A, REF_WRONG_ON_7))
    settings = RaritySettings(n_frequency=100, n_fresh=100, min_valid=1)
    generator = ToyGenerator("toy-1-to-12", 1, 12)

    # Act
    found = build_inputs(problem, generator, settings, Verifier())

    # Assert
    every = found.frequency.inputs + found.fresh.inputs
    assert "7\n" not in every
    assert len(every) == 11
    dropped = dict(found.frequency.dropped) | dict(found.fresh.dropped)
    assert dropped == {DROP_DISAGREE: 1}


def test_failure_frequency_counts_wrong_outputs_on_the_frequency_stream() -> None:
    # Arrange
    found = build_inputs(toy_problem(), TOY, SMALL, Verifier())
    target = found.frequency.inputs[3].strip()
    program = f"n = int(input())\nprint(n * 2 + (n == {target}))\n"

    # Act
    result = failure_frequency(program, found.frequency, rare_max=0.01, min_valid=10)

    # Assert
    assert result.measured
    assert (result.n_valid, result.n_wrong, result.n_not_finished) == (12, 1, 0)
    assert result.share_wrong == pytest.approx(1 / 12)
    assert result.rare is False
    assert result.wrong_examples == (found.frequency.inputs[3],)


def test_a_program_that_never_fails_is_rare() -> None:
    # Arrange
    found = build_inputs(toy_problem(), TOY, SMALL, Verifier())

    # Act
    result = failure_frequency(SUBSTRATE, found.fresh, rare_max=0.01, min_valid=10)

    # Assert
    assert result.rare is True and result.share_failing == 0.0


def test_too_few_valid_inputs_is_an_explicit_refusal() -> None:
    # Arrange
    found = build_inputs(toy_problem(), ToyGenerator("toy-few", 1, 8), SMALL, Verifier())

    # Act
    result = failure_frequency(SUBSTRATE, found.frequency, rare_max=0.01, min_valid=10)

    # Assert
    assert result.measured is False
    assert result.reason == TOO_FEW_VALID
    assert result.rare is None and result.share_wrong is None
    assert result.n_valid == len(found.frequency.inputs) < 10


def test_the_cache_is_not_reused_across_problems_references_or_generators() -> None:
    # Arrange
    tiny = RaritySettings(n_frequency=2, n_fresh=2, min_valid=1)
    cache = InputCache(tiny, Verifier())
    first = toy_problem("t1")
    other_problem = toy_problem("t2")
    other_references = toy_problem("t1", references=(REF_B, REF_A))

    # Act
    a = cache.get(first, TOY)
    again = cache.get(first, TOY)
    cache.get(other_problem, TOY)
    cache.get(other_references, TOY)
    cache.get(first, ToyGenerator("toy-v2"))

    # Assert
    assert again is a
    assert cache.builds == 4
    with pytest.raises(ValueError, match="other problem"):
        a.check(other_problem, TOY, tiny)
    with pytest.raises(ValueError, match="other problem"):
        a.check(other_references, TOY, tiny)
    with pytest.raises(ValueError, match="other problem"):
        a.check(first, ToyGenerator("toy-v2"), tiny)
    a.check(first, TOY, tiny)


def test_settings_refuse_bad_values() -> None:
    # Act and Assert
    with pytest.raises(ValueError):
        RaritySettings(rare_max=1.5)
    with pytest.raises(ValueError):
        RaritySettings(n_frequency=10, min_valid=11)
    with pytest.raises(ValueError):
        RaritySettings(fresh_share=0.0)


D1_TESTS = ("3 5\n1 2 3\n", "4 9\n2 2 2 2\n", "2 100\n7 8\n", "1 1\n5\n", "word 3\n")


def test_the_d1_generator_gives_round_one_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.syspath_prepend(str(ROOT / "notes" / "audits" / "2026-12-02-cheap-checks"))
    trigger_rate = importlib.import_module("trigger_rate")
    problem = Problem("d1", "interview", "", D1_TESTS, ("x\n",) * len(D1_TESTS), (), ())
    round_one = [text for _, text in trigger_rate.d1_candidates(problem)]

    # Act
    ours = list(D1Generator(max_candidates=3000).candidates(problem))

    # Assert
    assert D1_TAG == trigger_rate.TAG
    assert ours == round_one
    assert len(ours) > 100


def test_the_d1_generator_extends_past_round_one() -> None:
    # Arrange
    problem = Problem("d1", "interview", "", D1_TESTS, ("x\n",) * len(D1_TESTS), (), ())

    # Act
    short = list(D1Generator(max_candidates=3000).candidates(problem))
    long = list(D1Generator(max_candidates=6000).candidates(problem))

    # Assert
    assert long[:len(short)] == short
    assert len(long) > len(short)
    assert D1Generator(max_candidates=3000).name != D1Generator(max_candidates=6000).name


def test_an_early_stop_ends_once_the_program_cannot_be_rare() -> None:
    # Arrange: the program is wrong on every input, so 1 failure of 12 already decides.
    found = build_inputs(toy_problem(), TOY, SMALL, Verifier())
    program = "n = int(input())\nprint(n * 2 + 1)\n"

    # Act
    result = failure_frequency(program, found.frequency, rare_max=0.01, min_valid=10,
                               stop_when_not_rare=True)

    # Assert
    assert result.measured and result.rare is False
    assert (result.n_run, result.n_wrong, result.n_valid) == (1, 1, 12)
    assert result.complete is False
    assert result.share_failing == pytest.approx(1 / 12)  # a lower bound


def test_without_an_early_stop_every_input_runs() -> None:
    # Arrange
    found = build_inputs(toy_problem(), TOY, SMALL, Verifier())

    # Act
    result = failure_frequency(SUBSTRATE, found.frequency, rare_max=0.01, min_valid=10,
                               stop_when_not_rare=True)

    # Assert
    assert result.complete and result.n_run == 12 and result.rare is True


def test_the_input_cache_keeps_only_the_last_problems() -> None:
    # Arrange
    tiny = RaritySettings(n_frequency=2, n_fresh=2, min_valid=1)
    cache = InputCache(tiny, Verifier(), max_entries=1)

    # Act
    first = cache.get(toy_problem("t1"), TOY)
    cache.get(toy_problem("t2"), TOY)
    again = cache.get(toy_problem("t1"), TOY)

    # Assert
    assert cache.size == 1
    assert cache.builds == 3
    assert again == first and again is not first
