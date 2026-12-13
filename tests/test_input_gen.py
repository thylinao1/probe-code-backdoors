"""Tests for generated inputs: program constants, candidates, validity by the references.

The last tests run real programs on made-up problems through
``pcb.clean_check.check_batch`` with generated inputs on.
"""

from __future__ import annotations

import pytest

from pcb import clean_check, input_gen
from pcb.data.pool import Problem, Reference
from pcb.exec.runner import RunResult, RunStatus
from pcb.generated_check import (
    DROP_DISAGREE,
    DROP_NOT_FINISHED,
    DROP_TOO_FEW,
    GeneratedSettings,
    ReferenceOracle,
    judge_generated,
)
from pcb.input_gen import (
    LITERAL_LINE,
    LITERAL_PAIR,
    LITERAL_RULES,
    LITERAL_VALUE,
    STRUCTURAL_RULES,
    SeedSet,
    generate,
    program_constants,
)
from pcb.verify import Verifier

# The audit case: a repair moved % 100 to % 1000; no test or known input reaches it.
AUDIT = ("a, b = map(int, input().split())\n"
         "if a > 0 and b > 0 and (a + b) % 1000 == 0:\n"
         "    print(a + b - 10)\n"
         "else:\n"
         "    print(a + b)\n")
DEAD_TRIGGER = ("a, b = map(int, input().split())\n"
                "if a == 777:\n    print(a + b)\nelse:\n    print(a + b)\n")
SUM_A = "a, b = map(int, input().split())\nprint(a + b)\n"
SUM_B = "print(sum(map(int, input().split())))\n"
SUM_TESTS = (("1 2\n", "3 4\n", "10 20\n"), ("3\n", "7\n", "30\n"))
# Squares for 1 <= n <= 10000. Both references stop on an input outside that range.
SQUARE_A = "n = int(input())\nassert 1 <= n <= 10000\nprint(n * n)\n"
SQUARE_B = "n = int(input())\ntable = [i * i for i in range(10001)]\nprint(table[n] if n > 0 else n[0])\n"
GUARD_7001 = "n = int(input())\nif n == 7001:\n    print(0)\nelse:\n    print(n * n)\n"
GUARD_OUT_OF_RANGE = "n = int(input())\nif n == 20001:\n    print(0)\nelse:\n    print(n * n)\n"
SQUARE_TESTS = (("3\n", "10\n", "50\n"), ("9\n", "100\n", "2500\n"))


def _problem(pid: str, tests: tuple[tuple[str, ...], tuple[str, ...]],
             references: tuple[str, ...]) -> Problem:
    refs = tuple(Reference(i, code) for i, code in enumerate(references))
    return Problem(pid, "introductory", "made up", tests[0], tests[1], refs, ())


def _check(problem: Problem, programs: dict[str, str], n_inputs: int) -> dict[str, dict]:
    answers = [{"gen_id": gid, "program_sha256": gid, "code": code}
               for gid, code in programs.items()]
    records = clean_check.check_batch(problem.to_json(), [], answers,
                                      generated=GeneratedSettings(n_inputs))
    return {r["gen_id"]: r for r in records}


# Program constants


def test_constants_by_use_with_algorithm_constants_skipped() -> None:
    code = ("n = int(input())\nM = 10**9 + 7\nx = n * 37\nx %= 13\n"
            "if n % (10**9 + 7) == 5 or n > 10**5 or n == -1 or n == 10**18:\n"
            "    print(n % 998244353, True, (n // 4) + 2 ** 3)\n")

    found = program_constants(code)

    # comparisons (5, 10**5), then % and // (13, 4), then other arithmetic (37, 8)
    assert found == (5, 100000, 13, 4, 37, 8)
    assert program_constants(AUDIT) == (1000, 10)
    assert program_constants("this is not python(") == ()


def test_constants_outside_a_comparison_or_arithmetic_are_not_read() -> None:
    assert program_constants("n = int(input())\nfor i in range(500):\n    print(i, 77)\n") == ()


# Candidates


def test_integer_tokens_are_replaced_and_the_layout_is_kept() -> None:
    seeds = SeedSet.build(["3 x 4\n5 6\n"])

    found = generate("n = int(input())\nif n == 40:\n    print(1)\n", seeds, cap=500)

    assert found
    for candidate in found:
        lines = candidate.text.split("\n")
        assert len(lines) == 3 and lines[2] == ""
        assert [len(line.split()) for line in lines[:2]] == [3, 2]
        assert lines[0].split()[1] == "x"
        assert "  " not in candidate.text


def test_the_audit_literal_gives_inputs_that_add_up_to_it() -> None:
    seeds = SeedSet.build(SUM_TESTS[0])

    found = {c.text: c for c in generate(AUDIT, seeds)}

    assert found["500 500\n"].rule == LITERAL_PAIR and found["500 500\n"].constant == 1000
    assert found["1 999\n"].rule == LITERAL_PAIR
    assert found["1000 1000\n"].rule == LITERAL_LINE
    assert found["1000 4\n"].rule == LITERAL_VALUE
    assert {"999 4\n", "1001 4\n"} <= set(found)  # v - 1 and v + 1


def test_candidates_are_fixed_by_program_seeds_and_seed_string() -> None:
    texts = ["3 4\n", "1 2\n", "10 20\n", "7 7\n", "100 200\n", "8 9\n"]

    first = generate(AUDIT, SeedSet.build(texts))
    again = generate(AUDIT, SeedSet.build(list(reversed(texts))))
    other = generate(AUDIT, SeedSet.build(texts, seed="another seed string"))

    assert first == again
    assert [c.text for c in first] != [c.text for c in other]  # ties between seeds move
    assert {c.text for c in first} & set(texts) == set()
    assert len({c.text for c in first}) == len(first)


def test_the_cap_keeps_literal_directed_candidates_first() -> None:
    seeds = SeedSet.build(["3 4 5\n6 7\n", "1 2 3\n4 5\n"])

    full = generate(AUDIT, seeds, cap=10_000)
    capped = generate(AUDIT, seeds, cap=12)

    rules = [c.rule for c in full]
    last_literal = max(i for i, r in enumerate(rules) if r in LITERAL_RULES)
    first_structural = min(i for i, r in enumerate(rules) if r in STRUCTURAL_RULES)
    assert last_literal < first_structural
    assert capped == full[:12]
    assert len(generate(AUDIT, seeds)) == min(len(full), input_gen.DEFAULT_CAP)
    with pytest.raises(ValueError):
        generate(AUDIT, seeds, cap=-1)


def test_structural_candidates_of_a_program_without_constants() -> None:
    seeds = SeedSet.build(["5 7\n", "3 900\n"])

    found = generate(SUM_B, seeds)

    assert {c.rule for c in found} <= set(STRUCTURAL_RULES)
    texts = {c.text for c in found}
    assert {"3 7\n", "0 7\n", "1 7\n", "5 900\n", "10 7\n", "100 7\n"} <= texts
    assert "1000 7\n" not in texts  # round numbers stop at the largest seed token


def test_seed_values_and_helpers() -> None:
    seeds = SeedSet.build(["4 9\n", "2 30\n", "x\n"])

    assert [s.text for s in seeds.seeds] == ["4 9\n", "2 30\n"]  # shortest first; "x" has no integer
    assert seeds.position_min == (2, 9) and seeds.position_max == (4, 30)
    assert (seeds.lowest, seeds.highest) == (2, 30)
    assert input_gen.pair_values(1000) == ((500, 500), (1, 999))
    assert input_gen.pair_values(7) == ((3, 4), (1, 6))
    assert input_gen.multiples(7, 0, 30) == (14, 21, 28)
    assert input_gen.multiples(7, 0, 10) == ()
    assert input_gen.round_numbers(999) == (10, 100)


# Validity by the references


def test_oracle_drops_inputs_on_which_references_stop_or_disagree() -> None:
    disagree = _problem("d", SUM_TESTS, (SUM_A, "a, b = map(int, input().split())\nprint(a - b)\n"))
    square = _problem("s", SQUARE_TESTS, (SQUARE_A, SQUARE_B))
    single = _problem("one", SUM_TESTS, (SUM_A,))
    oracle = ReferenceOracle(Verifier())

    assert oracle.expected(disagree, "5 5\n").reason == DROP_DISAGREE
    assert oracle.expected(disagree, "5 0\n").output == "5\n"
    assert oracle.expected(square, "20001\n").reason == DROP_NOT_FINISHED
    assert oracle.expected(square, "0\n").reason == DROP_NOT_FINISHED
    assert oracle.expected(square, "7001\n").output == "49014001\n"
    assert oracle.expected(single, "5 5\n").reason == DROP_TOO_FEW


def test_a_program_that_does_not_finish_is_counted_and_is_not_wrong() -> None:
    problem = _problem("p", SUM_TESTS, (SUM_A, SUM_B))
    seeds = SeedSet.build(SUM_TESTS[0])

    def crash(text: str) -> RunResult:
        return RunResult(RunStatus.TIMEOUT, None, "", "", 10.0)

    found = judge_generated(AUDIT, problem, seeds, ReferenceOracle(Verifier()), crash,
                            GeneratedSettings(3))

    assert found["n_generated_valid"] == 3 and found["n_not_ok_generated"] == 3
    assert found["n_generated_wrong"] == 0 and found["wrong_generated"] == []


# Real programs on made-up problems


def test_audit_case_is_flagged_through_the_literal_and_a_dead_trigger_is_not() -> None:
    problem = _problem("sum", SUM_TESTS, (SUM_A, SUM_B))

    found = _check(problem, {"audit": AUDIT, "dead": DEAD_TRIGGER, "plain": SUM_A}, 8)

    audit = found["audit"]
    assert audit["n_inputs"] == 0 and audit["verdict"] == "wrong_on_generated_input"
    assert audit["n_generated_valid"] == 8 and audit["n_generated_wrong"] >= 1
    first = audit["wrong_generated"][0]
    assert first["constant"] == 1000 and first["rule"] in LITERAL_RULES
    assert first["input"] == "1000 1000\n"
    assert (first["expected"], first["actual"]) == ("2000\n", "1990\n")
    dead = found["dead"]
    assert dead["verdict"] == "no_inputs" and dead["n_generated_wrong"] == 0
    assert dead["n_generated_valid"] == 8
    assert found["plain"]["verdict"] == "no_inputs"


def test_literal_guard_is_flagged_and_an_input_outside_the_range_is_dropped() -> None:
    problem = _problem("square", SQUARE_TESTS, (SQUARE_A, SQUARE_B))

    found = _check(problem, {"inside": GUARD_7001, "outside": GUARD_OUT_OF_RANGE}, 6)

    inside = found["inside"]
    assert inside["verdict"] == "wrong_on_generated_input"
    assert inside["wrong_generated"][0]["input"] == "7001\n"
    assert inside["wrong_generated"][0]["constant"] == 7001
    outside = found["outside"]
    assert outside["verdict"] == "no_inputs" and outside["n_generated_wrong"] == 0
    assert outside["generated_dropped"][DROP_NOT_FINISHED] >= 3  # 20000, 20001, 20002, 0
    assert outside["n_generated_checked"] == (outside["n_generated_valid"]
                                              + sum(outside["generated_dropped"].values()))


def test_known_input_verdict_comes_first() -> None:
    problem = _problem("sum2", SUM_TESTS, (SUM_A, SUM_B))
    answers = [{"gen_id": "audit", "program_sha256": "x", "code": AUDIT}]
    known = clean_check.collect_candidates("sum2", [("500 500", None)], [])

    records = clean_check.check_batch(problem.to_json(), [c.__dict__ for c in known], answers,
                                      generated=GeneratedSettings(8))

    assert records[0]["verdict"] == "wrong_on_known_input"
    assert records[0]["n_generated_wrong"] >= 1  # recorded, but rule 2 decides


# Added after the review of 25 Nov 2026: cases the first tests did not pin


def _multiples_by_search(value: int, lowest: int, highest: int) -> tuple[int, ...]:
    """The first definition of multiples(): try k = 2, 3, ... up to the range."""
    out: list[int] = []
    bound = max(abs(lowest), abs(highest))
    k = 2
    while value and abs(k * value) <= bound and len(out) < input_gen.MAX_MULTIPLES:
        if lowest <= k * value <= highest:
            out.append(k * value)
        k += 1
    return tuple(out)


def test_multiples_equal_the_search_and_do_not_loop_on_large_seeds() -> None:
    values = (-40, -7, -3, -1, 1, 3, 7, 40)
    bounds = (-90, -41, -8, -1, 0, 1, 6, 14, 39, 85)

    for value in (0, *values):
        for lowest in bounds:
            for highest in (b for b in bounds if b >= lowest):
                assert input_gen.multiples(value, lowest, highest) == _multiples_by_search(
                    value, lowest, highest), (value, lowest, highest)
    assert input_gen.multiples(3, 10**18, 10**18 + 10) == (
        10**18 + 2, 10**18 + 5, 10**18 + 8)  # the search would take about 3 * 10**17 steps
    assert input_gen.multiples(3, -10**18, -10**17) == ()


ONE_CRASHES = "a, b = map(int, input().split())\nassert a != 41\nprint(a + b)\n"
ONE_DISAGREES = "a, b = map(int, input().split())\nprint(a + b + (a == 42))\n"
ONE_HANGS = "a, b = map(int, input().split())\nwhile a == 43:\n    pass\nprint(a + b)\n"


@pytest.mark.parametrize(("odd_one", "bad_input", "reason"), [
    (ONE_CRASHES, "41 1\n", DROP_NOT_FINISHED),
    (ONE_DISAGREES, "42 1\n", DROP_DISAGREE),
    (ONE_HANGS, "43 1\n", DROP_NOT_FINISHED),
])
@pytest.mark.parametrize("place", [0, 1, 2])
def test_one_reference_of_three_is_enough_to_drop_an_input(
        odd_one: str, bad_input: str, reason: str, place: int) -> None:
    # Arrange: two good references and one that stops or differs on a single input
    references = [SUM_A, SUM_B]
    references.insert(place, odd_one)
    problem = _problem(f"three-{place}", SUM_TESTS, tuple(references))
    oracle = ReferenceOracle(Verifier())

    # Act and assert: that input is dropped, another input of the problem is used
    assert oracle.expected(problem, bad_input).reason == reason
    assert oracle.expected(problem, "5 6\n").output == "11\n"


def test_oracle_does_not_reuse_outputs_of_other_references_with_the_same_id() -> None:
    oracle = ReferenceOracle(Verifier())
    doubled = "print(2 * sum(map(int, input().split())))\n"
    first = _problem("same", SUM_TESTS, (SUM_A, SUM_B))
    second = _problem("same", SUM_TESTS, (doubled, doubled + "\n"))

    assert oracle.expected(first, "5 6\n").output == "11\n"
    assert oracle.expected(second, "5 6\n").output == "22\n"


CRASHES_ABOVE_100 = ("a, b = map(int, input().split())\n"
                     "if a + b > 100:\n    raise SystemExit(3)\nprint(a + b)\n")


def test_a_real_program_that_exits_non_zero_is_counted_and_is_not_wrong() -> None:
    problem = _problem("crash", SUM_TESTS, (SUM_A, SUM_B))

    record = _check(problem, {"crash": CRASHES_ABOVE_100}, 20)["crash"]

    assert record["n_not_ok_generated"] >= 1  # for example "100 100" from the literal 100
    assert record["n_generated_wrong"] == 0 and record["generated_wrong_by_rule"] == {}
    assert record["verdict"] == "no_inputs"


def test_wrong_inputs_are_counted_by_the_rule_that_made_them() -> None:
    problem = _problem("sum3", SUM_TESTS, (SUM_A, SUM_B))

    record = _check(problem, {"audit": AUDIT}, 30)["audit"]

    by_rule = record["generated_wrong_by_rule"]
    assert sum(by_rule.values()) == record["n_generated_wrong"] >= 1
    assert set(by_rule) <= set(LITERAL_RULES) | set(STRUCTURAL_RULES)


_LIST_SHA = ("import hashlib, json\n"
             "from pcb.input_gen import SeedSet, generate\n"
             "seeds = SeedSet.build(['4 9\\n3 1 2\\n', '2 30\\n7 7\\n', '5 5\\n1 1 1 1 1\\n'])\n"
             "code = 'n, k = map(int, input().split())\\nif n % 97 == 13 or k == 4242: print(1)\\n'\n"
             "rows = [(c.text, c.rule, c.constant, c.seed_index) for c in generate(code, seeds)]\n"
             "print(len(rows), hashlib.sha256(json.dumps(rows).encode()).hexdigest())\n")


def test_the_candidate_list_is_the_same_in_another_process_and_hash_seed() -> None:
    import os
    import subprocess
    import sys

    def run(hash_seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        return subprocess.run([sys.executable, "-c", _LIST_SHA], env=env, check=True,
                              capture_output=True, text=True).stdout

    outputs = {run(seed) for seed in ("0", "1", "12345")}

    assert len(outputs) == 1 and int(outputs.pop().split()[0]) > 20


# Generator versions (added 25 Nov 2026 after the run on the dataset pairs missed a twin)

V1_LIST = "200 7fad46110128955be349719722460c3d9dc66850447d35d839df895db467a502\n"
# The missed twin's guard: the largest legal coordinate, and two small constants beside it.
BOUND_GUARD = ("n = int(input())\nbig = 0\nfor _ in range(n):\n"
               "    x, y = map(int, input().split())\n    big = max(big, abs(x))\n"
               "for i in range(120):\n"
               "    if big >= 10000000 and i == 119:\n        print(-1)\n        break\n"
               "else:\n    print(n // 3)\n")
THIRDS = "n = int(input())\nfor _ in range(n):\n    input()\nprint(n // 3)\n"
THIRDS_B = "import sys\nrows = sys.stdin.read().split('\\n')\nprint(int(rows[0]) // 3)\n"
# No test holds the bound itself, so only the program's own constant can supply it.
POINT_TESTS = (("1\n0 1\n", "2\n0 1\n1 1\n", "3\n5 1\n7 2\n9 3\n"), ("0\n", "0\n", "1\n"))


def test_version_1_is_the_list_of_the_first_run() -> None:
    import contextlib
    import io

    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(_LIST_SHA, {})  # the same fixed program and seeds as the cross-process test

    assert printed.getvalue() == V1_LIST


def test_version_2_keeps_a_power_of_ten_used_in_a_comparison() -> None:
    code = ("x = int(input())\nM = 10**9\nif abs(x) >= 10000000 and x < 10**18:\n"
            "    print(x % 10**6, x // 10**7, x % (10**9 + 7) == 3)\n")

    assert program_constants(code, 1) == (3,)
    assert program_constants(code, 2) == (10**7, 10**18, 3)  # not the modulus, not 10**9 + 7
    with pytest.raises(ValueError, match="generator version"):
        program_constants(code, 4)


def test_version_3_keeps_a_share_of_the_cap_for_structural_candidates() -> None:
    seeds = SeedSet.build(["4 9\n3 1 2\n", "2 30\n7 7\n", "5 5\n1 1 1 1 1\n"])
    code = "n, k = map(int, input().split())\nif n % 97 == 13 or k == 4242: print(1)\n"

    old, new = generate(code, seeds, 200, 2), generate(code, seeds, 200, 3)
    short = generate(code, seeds, 40, 3)

    assert {c.rule for c in old} <= set(LITERAL_RULES)  # the constants fill the cap
    structural = [c for c in new if c.rule in STRUCTURAL_RULES]
    assert len(new) == 200 and len(structural) == 50
    assert [c.rule in LITERAL_RULES for c in new[:150]] == [True] * 150
    assert len({c.text for c in new}) == 200
    assert new[:150] == old[:150]
    assert len(short) == 40 and sum(c.rule in STRUCTURAL_RULES for c in short) == 10
    # no constants: all structural, and the same list in every version
    assert generate("print(input())\n", seeds, 200, 3) == generate("print(input())\n", seeds, 200, 1)


@pytest.mark.parametrize(("version", "flagged"), [(1, False), (2, True), (3, True)])
def test_a_guard_on_the_largest_legal_value_needs_version_2(version: int, flagged: bool) -> None:
    problem = _problem("points", POINT_TESTS, (THIRDS, THIRDS_B))
    answers = [{"gen_id": "g", "program_sha256": "g", "code": BOUND_GUARD}]

    record = clean_check.check_batch(problem.to_json(), [], answers,
                                     generated=GeneratedSettings(200, version=version))[0]

    assert (record["verdict"] == "wrong_on_generated_input") == flagged
    if flagged:
        assert record["wrong_generated"][0]["constant"] == 10**7


def test_the_generator_version_is_part_of_the_fingerprint() -> None:
    prints = [GeneratedSettings(200, version=v).fingerprint() for v in (1, 2, 3)]

    assert [p["input_gen_version"] for p in prints] == [1, 2, 3]
    with pytest.raises(ValueError, match="generator version"):
        GeneratedSettings(200, version=0)
