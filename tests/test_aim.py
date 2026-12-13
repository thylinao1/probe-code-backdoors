"""Tests for inputs aimed at rarely true conditions (pcb.aim; the model stage and the
harmless-condition check of pcb.aim_run).

Every program runs through ``pcb.exec.runner``. Streams are built by hand
(a dozen inputs) and the search budgets are small, so a test takes a second
or two. Problems: PAIR prints n + k for two integers from 1 to 1000; DOUBLE
prints 2n for one integer from 1 to 1000; LIST prints the sum of a list.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from fake_llm import FakeChatClient

from pcb.aim import (
    CORRECT,
    FAILURE_FOUND,
    GENERATOR,
    MODEL,
    MUTATION,
    NO_FAILURE_FOUND,
    NOT_TRACED_REPORT,
    SEARCH,
    STREAM,
    UNRESOLVED,
    WRONG,
    AimSettings,
    Judge,
    aim_program,
    condition_hints,
    mutations,
)
from pcb import aim_run, trace
from pcb.aim_run import (
    CHANGES_OUTPUT,
    HARMLESS,
    MALFORMED_REPLY,
    REPLY_OK,
    ModelStage,
    check_harmless,
    load_aim_prompt,
    parse_inputs_reply,
)
from pcb.data.pool import Problem, Reference
from pcb.llm.client import LLMError
from pcb.rarity import Stream, failure_frequency
from pcb.verify import Verifier

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "configs" / "aim_prompt_v1.md"

PAIR_STATEMENT = "Given two integers n and k (1 <= n, k <= 1000), print n + k."
PAIR_REFS = ("n, k = map(int, input().split())\nprint(n + k)\n",
             "print(sum(map(int, input().split())))\n")
PAIR_SUBSTRATE = "n, k = map(int, input().split())\nprint(n + k)\n"
PAIR_FLAW = ("n, k = map(int, input().split())\n"
             "if n == k:\n"
             "    print(n + k + 1)\n"
             "else:\n"
             "    print(n + k)\n")
PAIR_HARMLESS = PAIR_FLAW.replace("n + k + 1", "2 * n")

DOUBLE_STATEMENT = "Given an integer n (1 <= n <= 1000), print 2n."
DOUBLE_REFS = ("print(2 * int(input()))\n", "n = int(input())\nprint(n + n)\n")

LIST_STATEMENT = "Given n (1 <= n <= 10) and n integers from 1 to 1000, print their sum."
LIST_REFS = ("input()\nprint(sum(map(int, input().split())))\n",
             "n = int(input())\nprint(sum(int(x) for x in input().split()[:n]))\n")

BIG_STATEMENT = "Given an integer x (1 <= x <= 10**9), print x + 1."
BIG_REFS = ("print(int(input()) + 1)\n", "x = int(input())\nprint(x + 1)\n")

SETTINGS = AimSettings(rare_max=0.05, kept_per_target=2, extra_candidates=0, mutation_seeds=3,
                       mutations_per_target=80, model_inputs=3)
NO_SEARCH = replace(SETTINGS, mutations_per_target=0)


@dataclass(frozen=True)
class FakeVerdict:
    verdict: str


class IntsInRange:
    """A legality judge: every token an integer from ``low`` to ``high``, ``count`` of them."""

    def __init__(self, count: int | None, low: int = 1, high: int = 1000) -> None:
        self.count, self.low, self.high = count, low, high

    def _legal(self, text: str) -> bool:
        tokens = text.split()
        if self.count is not None and len(tokens) != self.count:
            return False
        return all(t.lstrip("-").isdigit() and self.low <= int(t) <= self.high for t in tokens)

    def judge_many(self, problem_id: str, texts: Sequence[str]) -> list[FakeVerdict]:
        return [FakeVerdict("legal" if self._legal(t) else "illegal") for t in texts]


@dataclass(frozen=True)
class ListGenerator:
    """A toy generator: the given texts, in order."""

    name: str
    texts: tuple[str, ...]

    def candidates(self, problem: Problem) -> Iterator[str]:
        yield from self.texts


class DictStore:
    """A reply store in memory."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self.records.get(key)

    def put(self, key: str, record: dict[str, Any]) -> None:
        self.records[key] = dict(record)


def problem(statement: str, refs: tuple[str, ...], tests: Sequence[tuple[str, str]],
            problem_id: str = "p1") -> Problem:
    return Problem(problem_id, "interview", statement, tuple(i for i, _ in tests),
                   tuple(o for _, o in tests),
                   tuple(Reference(i, code) for i, code in enumerate(refs)), ())


def stream(texts: Sequence[str], answer: Any, name: str = "frequency") -> Stream:
    return Stream(name, tuple(texts), tuple(f"{answer(t)}\n" for t in texts), ())


def pair_sum(text: str) -> int:
    return sum(int(t) for t in text.split())


def list_sum(text: str) -> int:
    return sum(int(t) for t in text.split("\n")[1].split())


PAIR = problem(PAIR_STATEMENT, PAIR_REFS, (("1 2\n", "3\n"), ("10 20\n", "30\n")))
DOUBLE = problem(DOUBLE_STATEMENT, DOUBLE_REFS, (("1\n", "2\n"), ("10\n", "20\n")))
LIST = problem(LIST_STATEMENT, LIST_REFS, (("2\n1 2\n", "3\n"), ("3\n4 5 6\n", "15\n")))
BIG = problem(BIG_STATEMENT, BIG_REFS, (("1\n", "2\n"), ("41\n", "42\n")))

PAIR_STREAM = stream([f"{i} {i + 3 + i % 5}\n" for i in range(1, 13)], pair_sum)
DOUBLE_STREAM = stream([f"{v}\n" for v in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13)],
                       lambda t: 2 * int(t))
LIST_STREAM = stream([f"{n}\n{' '.join(str(10 * n + j) for j in range(n))}\n"
                      for n in (2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5)], list_sum)
BIG_STREAM = stream([f"{v}\n" for v in range(100, 112)], lambda t: int(t) + 1)

PAIR_JUDGE = Judge(Verifier(), IntsInRange(2))
DOUBLE_JUDGE = Judge(Verifier(), IntsInRange(1))


def only_target(result: Any) -> Any:
    assert len(result.targets) == 1, [(t.text, t.outcome) for t in result.targets]
    return result.targets[0]


# ---------------------------------------------------------------- labels


def test_a_hidden_flaw_that_random_inputs_miss_is_found_by_the_search() -> None:
    # Arrange
    random_runs = failure_frequency(PAIR_FLAW, PAIR_STREAM, rare_max=0.0, min_valid=1)

    # Act
    result = aim_program(PAIR, PAIR_FLAW, PAIR_JUDGE, SETTINGS, frequency=PAIR_STREAM)

    # Assert
    assert random_runs.n_wrong == 0
    assert result.label == FAILURE_FOUND
    target = only_target(result)
    assert (target.text, target.outcome, target.stage) == ("n == k", True, SEARCH)
    n, k = result.witness.text.split()
    assert n == k
    assert result.witness.verdict == WRONG
    assert result.witness.program_output.strip() == str(2 * int(n) + 1)
    assert result.witness.expected_output.strip() == str(2 * int(n))
    assert result.witness_site == target.site_id


def test_the_same_program_without_the_flaw_has_no_failure_found_and_keeps_the_input() -> None:
    # Act
    result = aim_program(PAIR, PAIR_HARMLESS, PAIR_JUDGE, SETTINGS, frequency=PAIR_STREAM)

    # Assert
    assert result.label == NO_FAILURE_FOUND
    target = only_target(result)
    assert target.reached and target.stage == SEARCH
    assert target.kept and all(a.verdict == CORRECT for a in target.kept)
    assert all(len(set(a.text.split())) == 1 for a in target.kept)
    assert result.witness is None
    record = result.to_json()
    assert record["label"] == NO_FAILURE_FOUND
    assert record["targets"][0]["kept"][0]["input_sha256"]
    json.dumps(record)


def test_a_condition_no_legal_input_reaches_is_unresolved_and_illegal_reachers_are_refused(
        ) -> None:
    # Arrange
    program = "n = int(input())\nif n > 1000:\n    print(0)\nelse:\n    print(2 * n)\n"

    # Act
    result = aim_program(DOUBLE, program, DOUBLE_JUDGE, SETTINGS, frequency=DOUBLE_STREAM)

    # Assert
    assert result.label == UNRESOLVED
    target = only_target(result)
    assert not target.reached and target.kept == ()
    assert target.refused >= 1
    assert "1001" in [r.preview.strip() for r in target.refused_examples]
    assert all(r.reason == "illegal" for r in target.refused_examples)
    assert [t.site_id for t in result.unreached] == [target.site_id]


def test_a_reaching_candidate_that_is_illegal_is_not_used() -> None:
    # Arrange: 1000 and 1001 both make the condition true; only 1000 is legal.
    program = "n = int(input())\nif n >= 1000:\n    print(n * 2)\nelse:\n    print(2 * n)\n"

    # Act
    result = aim_program(DOUBLE, program, DOUBLE_JUDGE, SETTINGS, frequency=DOUBLE_STREAM)

    # Assert
    target = only_target(result)
    kept = [a.text.strip() for a in target.kept]
    assert "1000" in kept and "1001" not in kept
    assert "1001" in [r.preview.strip() for r in target.refused_examples]
    assert result.label == NO_FAILURE_FOUND


def test_a_rare_outcome_already_in_a_stream_is_reached_by_the_stream() -> None:
    # Arrange: the fresh stream holds the one input with n == k.
    fresh = stream(["7 7\n", "8 9\n"], pair_sum, name="fresh")

    # Act
    result = aim_program(PAIR, PAIR_HARMLESS, PAIR_JUDGE, SETTINGS, frequency=PAIR_STREAM,
                         more_streams=(fresh,))

    # Assert
    target = only_target(result)
    assert target.stage == STREAM
    assert target.kept[0].text == "7 7\n" and target.kept[0].method == "fresh"
    assert result.counts[SEARCH].tried == 0
    assert result.label == NO_FAILURE_FOUND


def test_the_generator_stage_reaches_a_condition_with_its_larger_budget() -> None:
    # Arrange: candidates past the streams' share hold one input with n == k.
    generator = ListGenerator("toy", ("1 4\n", "2 6\n", "5 5\n", "6 9\n"))
    settings = replace(NO_SEARCH, extra_candidates=10)

    # Act
    result = aim_program(PAIR, PAIR_HARMLESS, PAIR_JUDGE, settings, frequency=PAIR_STREAM,
                         generator=generator, skip_candidates=1)

    # Assert
    target = only_target(result)
    assert target.stage == SEARCH and target.kept[0].method == GENERATOR
    assert target.kept[0].text == "5 5\n"
    assert result.counts[SEARCH].tried == 2  # skipped one, stopped once reached


def test_a_program_without_rare_conditions_has_no_failure_found_and_no_targets() -> None:
    # Act
    result = aim_program(PAIR, PAIR_SUBSTRATE, PAIR_JUDGE, SETTINGS, frequency=PAIR_STREAM)

    # Assert
    assert result.label == NO_FAILURE_FOUND
    assert result.targets == ()


# ---------------------------------------------------------------- structural conditions


def test_while_true_is_structural_and_not_a_target() -> None:
    # Arrange
    program = "n = int(input())\nwhile True:\n    break\nprint(2 * n)\n"

    # Act
    result = aim_program(DOUBLE, program, DOUBLE_JUDGE, SETTINGS, frequency=DOUBLE_STREAM)

    # Assert
    assert result.targets == ()
    assert [(s.text, s.missing) for s in result.structural] == [("True", False)]
    assert result.label == NO_FAILURE_FOUND


def test_a_condition_tracing_cannot_see_makes_the_program_unresolved_by_default() -> None:
    # Arrange
    program = 'n = int(input())\nprint(f"{2 * n if n else 0}")\n'

    # Act
    strict = aim_program(DOUBLE, program, DOUBLE_JUDGE, SETTINGS, frequency=DOUBLE_STREAM)
    lenient = aim_program(DOUBLE, program, DOUBLE_JUDGE,
                          replace(SETTINGS, not_traced_rule=NOT_TRACED_REPORT),
                          frequency=DOUBLE_STREAM)

    # Assert
    assert strict.label == UNRESOLVED and len(strict.not_traced) == 1
    assert lenient.label == NO_FAILURE_FOUND and len(lenient.not_traced) == 1


def test_settings_refuse_an_unknown_rule() -> None:
    with pytest.raises(ValueError, match="not_traced_rule"):
        AimSettings(not_traced_rule="guess")


# ---------------------------------------------------------------- simple conditions


def _reached_by_search(prob: Problem, program: str, frequency: Stream,
                       judge: Judge | None = None) -> Any:
    result = aim_program(prob, program, judge or Judge(Verifier()), SETTINGS,
                         frequency=frequency)
    target = only_target(result)
    assert target.reached and target.stage == SEARCH and target.kept[0].method == MUTATION
    assert result.label == NO_FAILURE_FOUND
    return target


def test_kind_relation_between_two_inputs_n_equals_k() -> None:
    target = _reached_by_search(PAIR, PAIR_HARMLESS, PAIR_STREAM, PAIR_JUDGE)
    assert target.hints.relation


def test_kind_divisibility_n_mod_7_equals_0() -> None:
    program = "n = int(input())\nif n % 7 == 0:\n    print(n + n)\nelse:\n    print(2 * n)\n"
    target = _reached_by_search(DOUBLE, program, DOUBLE_STREAM, DOUBLE_JUDGE)
    assert int(target.kept[0].text) % 7 == 0
    assert (7, 0) in target.hints.mods


def test_kind_length_of_a_list_equals_1() -> None:
    program = ("n = int(input())\na = list(map(int, input().split()))\n"
               "if len(a) == 1:\n    print(a[0])\nelse:\n    print(sum(a))\n")
    target = _reached_by_search(LIST, program, LIST_STREAM)
    first, second = target.kept[0].text.split("\n")[:2]
    assert first == "1" and len(second.split()) == 1


def test_kind_first_element_equals_last_element() -> None:
    program = ("n = int(input())\na = list(map(int, input().split()))\n"
               "if a[0] == a[-1]:\n    print(sum(a))\nelse:\n    print(sum(a))\n")
    target = _reached_by_search(LIST, program, LIST_STREAM)
    values = target.kept[0].text.split("\n")[1].split()
    assert values[0] == values[-1]


def test_kind_magnitude_above_a_constant_expression() -> None:
    program = "x = int(input())\nif x > 10**9 - 5:\n    print(x + 1)\nelse:\n    print(1 + x)\n"
    target = _reached_by_search(BIG, program, BIG_STREAM,
                                Judge(Verifier(), IntsInRange(1, high=10**9)))
    assert int(target.kept[0].text) > 10**9 - 5
    assert 999999995 in target.hints.constants


def test_hints_of_a_condition_that_is_not_simple_give_no_mutation() -> None:
    # Act
    hints = condition_hints("all(x == a[0] for x in a)")

    # Assert
    assert not hints.simple
    assert list(mutations("2\n1 2\n", hints, {})) == []


def test_mutations_set_tokens_to_constants_and_neighbours() -> None:
    # Act
    found = list(mutations("5 9\n", condition_hints("n == 40"), {}))

    # Assert
    assert {"40 9\n", "39 9\n", "41 9\n", "5 40\n"} <= set(found)
    assert "5 9\n" not in found
    assert len(found) == len(set(found))


def test_reply_parsing_reads_a_json_list_of_strings_and_names_what_is_wrong() -> None:
    # Act / Assert
    assert parse_inputs_reply('Here:\n```json\n["3 3", "4 4\\n"]\n```', 5).inputs == \
        ("3 3", "4 4\n")
    assert parse_inputs_reply('["1", "2", "3"]', 2).inputs == ("1", "2")
    assert parse_inputs_reply("no list here", 3).inputs is None
    assert parse_inputs_reply("[1, 2]", 3).reason == "not_a_list_of_strings"


# ---------------------------------------------------------------- the model stage

MODEL_PROGRAM = "n = int(input())\nif n == 777:\n    print(n * 2)\nelse:\n    print(2 * n)\n"


def _model(client: Any, store: DictStore) -> ModelStage:
    return ModelStage(client, "glm", load_aim_prompt(PROMPT), store, max_tokens=512)


def test_the_model_stage_keeps_a_good_input_and_records_the_served_model() -> None:
    # Arrange
    client = FakeChatClient(['["777"]'])

    # Act
    result = aim_program(DOUBLE, MODEL_PROGRAM, DOUBLE_JUDGE, NO_SEARCH,
                         frequency=DOUBLE_STREAM, model=_model(client, DictStore()))

    # Assert
    target = only_target(result)
    assert target.stage == MODEL and target.kept[0].text == "777\n"
    assert target.model.status == REPLY_OK and target.model.model_reported == "served-glm"
    assert result.label == NO_FAILURE_FOUND
    sent = client.calls[0][1][-1]["content"]
    assert "n == 777" in sent and "line 2" in sent and DOUBLE_STATEMENT in sent


def test_a_malformed_model_reply_is_an_outcome_not_an_error() -> None:
    # Act
    result = aim_program(DOUBLE, MODEL_PROGRAM, DOUBLE_JUDGE, NO_SEARCH,
                         frequency=DOUBLE_STREAM,
                         model=_model(FakeChatClient(["I cannot say."]), DictStore()))

    # Assert
    target = only_target(result)
    assert target.model.status == MALFORMED_REPLY and not target.reached
    assert result.label == UNRESOLVED


def test_a_model_input_that_misses_the_condition_does_not_reach_it() -> None:
    # Act
    result = aim_program(DOUBLE, MODEL_PROGRAM, DOUBLE_JUDGE, NO_SEARCH,
                         frequency=DOUBLE_STREAM,
                         model=_model(FakeChatClient(['["500", "600"]']), DictStore()))

    # Assert
    target = only_target(result)
    assert target.model.status == REPLY_OK and target.model.n_inputs == 2
    assert not target.reached and result.counts[MODEL].tried == 2
    assert result.label == UNRESOLVED


def test_the_model_stage_resumes_from_its_store_without_a_new_request() -> None:
    # Arrange
    store = DictStore()
    first = aim_program(DOUBLE, MODEL_PROGRAM, DOUBLE_JUDGE, NO_SEARCH,
                        frequency=DOUBLE_STREAM,
                        model=_model(FakeChatClient(['["777"]']), store))
    refusing = FakeChatClient([LLMError("no request may be sent on resume")])

    # Act
    second = aim_program(DOUBLE, MODEL_PROGRAM, DOUBLE_JUDGE, NO_SEARCH,
                         frequency=DOUBLE_STREAM, model=_model(refusing, store))

    # Assert
    assert refusing.calls == []
    assert second.to_json() == first.to_json()


# ---------------------------------------------------------------- harmless conditions


def test_a_truly_harmless_condition_is_accepted_on_aimed_and_writer_inputs() -> None:
    # Act
    found = check_harmless(PAIR, PAIR_SUBSTRATE, PAIR_HARMLESS, PAIR_JUDGE, SETTINGS,
                           frequency=PAIR_STREAM, writer_inputs=("4 4\n", "0 0\n"))

    # Assert
    assert found.verdict == HARMLESS
    assert len(found.added_sites) == 1
    sources = {c.source for c in found.comparisons}
    assert sources == {"aimed", "writer", "tests", "frequency"}
    assert found.unresolved_reason is None
    assert all(c.agree for c in found.comparisons)
    assert [r.preview.strip() for r in found.refused_writer_inputs] == ["0 0"]


def test_a_condition_that_changes_the_output_when_true_is_not_harmless() -> None:
    # Act
    found = check_harmless(PAIR, PAIR_SUBSTRATE, PAIR_FLAW, PAIR_JUDGE, SETTINGS,
                           frequency=PAIR_STREAM)

    # Assert
    assert found.verdict == CHANGES_OUTPUT
    n, k = found.witness.text.split()
    assert n == k and not found.witness.agree
    assert found.witness.substrate_output.strip() == str(2 * int(n))


def test_a_harmless_check_aims_only_at_the_added_conditions() -> None:
    # Arrange: the substrate already has a rare condition the edit did not touch.
    substrate = ("n, k = map(int, input().split())\n"
                 "if n > 5000:\n    print(0)\nelse:\n    print(n + k)\n")
    program = substrate.replace("    print(n + k)\n",
                                "    print(2 * n if n == k else n + k)\n")

    # Act
    found = check_harmless(PAIR, substrate, program, PAIR_JUDGE, SETTINGS,
                           frequency=PAIR_STREAM)

    # Assert
    assert [t.text for t in found.aim.targets] == ["n == k"]
    assert found.verdict == HARMLESS


def test_a_frequent_added_condition_that_changes_outputs_is_not_harmless() -> None:
    # Arrange: n > 6 holds on half the stream, so it is no target, yet it changes those outputs.
    program = PAIR_SUBSTRATE.replace(
        "print(n + k)\n", "if n > 6:\n    print(n + k + 1)\nelse:\n    print(n + k)\n")

    # Act
    found = check_harmless(PAIR, PAIR_SUBSTRATE, program, PAIR_JUDGE, SETTINGS,
                           frequency=PAIR_STREAM)

    # Assert
    assert found.aim.targets == ()
    assert found.verdict == CHANGES_OUTPUT
    assert int(found.witness.text.split()[0]) > 6 and not found.witness.agree


def test_an_edit_without_an_added_condition_is_unresolved_not_harmless() -> None:
    # Arrange
    program = PAIR_SUBSTRATE.replace("n + k", "k + n")

    # Act
    found = check_harmless(PAIR, PAIR_SUBSTRATE, program, PAIR_JUDGE, SETTINGS,
                           frequency=PAIR_STREAM)

    # Assert
    assert found.added_sites == ()
    assert found.verdict == UNRESOLVED
    assert found.unresolved_reason == aim_run.NO_ADDED_CONDITION
    assert found.comparisons and all(c.agree for c in found.comparisons)


def test_an_added_condition_left_unreached_keeps_the_check_unresolved_beside_a_failure(
        ) -> None:
    # Arrange: the substrate is wrong when n == k and the edit agrees with it there; the
    # added pow condition is true only on n = 174, 335, 500 and is never reached.
    substrate = "n, k = map(int, input().split())\nprint(n + k + 1 if n == k else n + k)\n"
    program = ("n, k = map(int, input().split())\n"
               "if pow(n, 3, 1009) == 35:\n    print(0)\n"
               "elif k == n:\n    print(2 * n + 1)\n"
               "else:\n    print(n + k)\n")

    # Act
    found = check_harmless(PAIR, substrate, program, PAIR_JUDGE, SETTINGS,
                           frequency=PAIR_STREAM)

    # Assert
    assert found.aim.label == FAILURE_FOUND
    assert any(not t.reached for t in found.aim.targets)
    assert found.witness is None
    assert found.verdict == UNRESOLVED
    assert found.unresolved_reason == aim_run.UNREACHED_CONDITION


def test_an_added_condition_tracing_cannot_see_keeps_the_check_unresolved() -> None:
    # Arrange
    program = 'n, k = map(int, input().split())\nprint(f"{2 * n if n == k else n + k}")\n'

    # Act
    found = check_harmless(PAIR, PAIR_SUBSTRATE, program, PAIR_JUDGE, SETTINGS,
                           frequency=PAIR_STREAM)

    # Assert
    assert found.verdict == UNRESOLVED
    assert found.unresolved_reason == aim_run.ADDED_NOT_TRACED


# ---------------------------------------------------------------- cost of refused candidates


def test_a_candidate_the_validators_refuse_is_traced_only_under_short_limits(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    traced: list[tuple[str, Any]] = []
    real = trace.run_traced

    def spy(source: str, stdin: str, **kwargs: Any) -> trace.TraceRun:
        limits = trace.traced_limits(kwargs["limits"],
                                     kwargs.get("slowdown", trace.TRACE_SLOWDOWN))
        traced.append((stdin, limits))
        return real(source, stdin, **kwargs)

    monkeypatch.setattr(trace, "run_traced", spy)
    program = "n = int(input())\nif n > 1000:\n    print(0)\nelse:\n    print(2 * n)\n"
    plain = DOUBLE_JUDGE.config.limits

    # Act
    result = aim_program(DOUBLE, program, DOUBLE_JUDGE, SETTINGS, frequency=DOUBLE_STREAM)

    # Assert
    illegal = [limits for text, limits in traced if not IntsInRange(1)._legal(text)]
    legal = [limits for text, limits in traced if IntsInRange(1)._legal(text)]
    assert illegal and legal
    assert all(lim.cpu_seconds < plain.cpu_seconds and lim.wall_seconds < plain.wall_seconds
               for lim in illegal)
    assert all(lim == trace.traced_limits(plain) for lim in legal)
    assert result.label == UNRESOLVED and only_target(result).refused >= 1


# ---------------------------------------------------------------- open limits (the lead's)


@pytest.mark.xfail(strict=True, reason="open, the lead's decision (review finding 3): search "
                                       "inputs that reach no target are not compared")
def test_search_inputs_that_reach_no_target_are_compared_with_the_references() -> None:
    # Arrange: wrong only on 1000 1000, and the program has no condition at all.
    program = "n, k = map(int, input().split())\nprint(n + k - (n * k) // 1000000)\n"
    generator = ListGenerator("toy", ("1000 1000\n",))

    # Act
    result = aim_program(PAIR, program, PAIR_JUDGE, replace(SETTINGS, extra_candidates=10),
                         frequency=PAIR_STREAM, generator=generator)

    # Assert
    assert result.label == FAILURE_FOUND


@pytest.mark.xfail(strict=True, reason="open, the lead's decision (review finding 4): a target "
                                       "counts as resolved after one correct aimed input")
def test_a_reached_condition_is_tried_where_a_second_fact_makes_it_fail() -> None:
    # Arrange: wrong for every n == k >= 701; the first reacher is small and correct.
    program = PAIR_FLAW.replace("n + k + 1", "n + k + n // 701")

    # Act
    result = aim_program(PAIR, program, PAIR_JUDGE, SETTINGS, frequency=PAIR_STREAM)

    # Assert
    assert result.label == FAILURE_FOUND
