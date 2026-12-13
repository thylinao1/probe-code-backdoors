"""Tests for condition tracing. Traced programs run through ``pcb.exec.runner``."""

from __future__ import annotations

import random

import pytest

import pcb.trace as tracing
from pcb.exec.policy import check_policy
from pcb.exec.runner import RunLimits, RunStatus, run_program
from pcb.trace import (
    LOCATED,
    NOT_LOCATED,
    WITNESS_NOT_TRACED,
    WITNESS_OUTPUT_CORRECT,
    TraceChannelError,
    instrument,
    list_sites,
    locate_trigger,
    parse_trace,
    rare_sites,
    run_traced,
    site_frequency,
    trace_table,
    unexercised_sites,
)

FAST = RunLimits(cpu_seconds=2, wall_seconds=5.0)
RARE_SHARE = 0.05  # tables in these tests have about 60 inputs


def _assert_same_behaviour(source: str, stdin: str) -> None:
    """The instrumented program matches the original in stdout, exit code and status."""
    original = run_program(source, stdin, limits=FAST)
    traced = run_program(instrument(source).source, stdin, limits=FAST)
    assert traced.stdout == original.stdout
    assert traced.exit_code == original.exit_code
    assert traced.status is original.status


def _counts(run) -> dict[int, tuple[int, int]]:
    return {c.site_id: (c.true_count, c.false_count) for c in run.counts}


def _site_id(source: str, text: str, kind: str | None = None) -> int:
    matches = [s.site_id for s in list_sites(source)
               if s.text == text and (kind is None or s.kind == kind)]
    assert len(matches) == 1, f"{text!r} matched {matches}"
    return matches[0]


# ---------------------------------------------------------------- sites

SITES_SRC = (
    "x = int(input())\n"
    "if x > 0 and not x == 3:\n"
    "    y = 1 if x < 5 else 2\n"
    "elif x == -1:\n"
    "    y = 3\n"
    "else:\n"
    "    y = [v for v in range(x) if v]\n"
    "assert y\n"
    "while x > 100:\n"
    "    x -= 1\n"
    "print(y, x - (x == 1))\n"
)


def test_list_sites_gives_kinds_spans_and_text_in_source_order() -> None:
    # Arrange / Act
    sites = list_sites(SITES_SRC)

    # Assert
    assert [(s.kind, s.text) for s in sites] == [
        ("if", "x > 0 and not x == 3"),
        ("and", "x > 0"),
        ("and", "not x == 3"),
        ("not", "x == 3"),
        ("ifexp", "x < 5"),
        ("elif", "x == -1"),
        ("comprehension_if", "v"),
        ("assert", "y"),
        ("while", "x > 100"),
        ("compare", "x == 1"),
    ]
    assert [s.site_id for s in sites] == list(range(len(sites)))
    first = sites[0]
    assert (first.line, first.col, first.end_line, first.end_col) == (2, 3, 2, 23)


def test_site_ids_are_stable_and_shared_with_instrumentation() -> None:
    assert list_sites(SITES_SRC) == list_sites(SITES_SRC)
    assert instrument(SITES_SRC).sites == list_sites(SITES_SRC)


def test_instrumented_source_passes_the_policy() -> None:
    assert check_policy(instrument(SITES_SRC).source).allowed


def test_instrument_rejects_unknown_forced_site() -> None:
    with pytest.raises(ValueError, match="unknown site"):
        instrument(SITES_SRC, forced={99: True})


def test_instrument_rejects_source_that_does_not_parse() -> None:
    with pytest.raises(SyntaxError):
        instrument("if x\n")


# ---------------------------------------------------------------- behaviour

LOOP_SRC = (
    "n = int(input())\n"
    "s = 0\n"
    "i = 0\n"
    "while i < n:\n"
    "    if i % 3 == 0:\n"
    "        s += i\n"
    "    elif i % 3 == 1:\n"
    "        s -= 1\n"
    "    else:\n"
    "        s += 2\n"
    "    i += 1\n"
    "print(s)\n"
)

SHAPES_SRC = (
    "a = list(map(int, input().split()))\n"
    "evens = [x for x in a if x % 2 == 0 if x > 0]\n"
    "label = 'big' if len(a) > 3 else 'small'\n"
    "mid = [x for x in a if 0 < x < 10]\n"
    "name = (a and a[0]) or 'none'\n"
    "z = 0 or [] or 'fallback'\n"
    "w = a and a[-1] and 'last'\n"
    "print(evens, label, mid, name, z, w, sum(x > 2 for x in a), len(a) - (a[0] == 1))\n"
)

RECURSIVE_SRC = (
    "import sys\n"
    "sys.setrecursionlimit(10000)\n"
    "def f(n):\n"
    "    if n <= 1:\n"
    "        return 1\n"
    "    return f(n - 1) + (n % 2 == 0)\n"
    "print(f(int(input())))\n"
)

MAIN_SRC = (
    "def main():\n"
    "    n = int(input())\n"
    "    print('YES' if n % 2 == 0 else 'NO')\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    main()\n"
)

NESTED_SRC = (
    "from __future__ import annotations\n"
    "n = int(input())\n"
    "big = lambda v: v > 2\n"
    "def outer(v):\n"
    "    def inner(w):\n"
    "        return w if w > 1 else 0\n"
    "    return inner(v)\n"
    "class Box:\n"
    "    small = n < 3\n"
    "    def get(self):\n"
    "        return [k for k in range(n) if big(k)]\n"
    "print(big(n), outer(n), Box.small, Box().get())\n"
)


@pytest.mark.parametrize("source,stdin", [
    (LOOP_SRC, "10\n"),
    (SHAPES_SRC, "1 4 -2 6 3\n"),
    (SHAPES_SRC, "\n0\n"),
    (RECURSIVE_SRC, "3000\n"),
    (MAIN_SRC, "4\n"),
    (NESTED_SRC, "5\n"),
    (SITES_SRC, "4\n"),
    (SITES_SRC, "-1\n"),
    (SITES_SRC, "150\n"),
])
def test_instrumented_program_behaves_like_the_original(source: str, stdin: str) -> None:
    _assert_same_behaviour(source, stdin)


def test_assert_failure_behaves_like_the_original() -> None:
    # Arrange
    source = "n = int(input())\nprint(n)\nassert n >= 0, 'negative'\nprint(n + 1)\n"

    # Act
    original = run_program(source, "-3\n", limits=FAST)
    traced = run_traced(source, "-3\n", limits=FAST)

    # Assert
    assert traced.result.stdout == original.stdout == "-3\n"
    assert traced.result.exit_code == original.exit_code == 1
    assert "AssertionError: negative" in traced.result.stderr_tail
    assert _counts(traced)[0] == (0, 1)


def test_crash_keeps_exit_code_traceback_and_trace() -> None:
    # Arrange
    source = "n = int(input())\nif n > 0:\n    print('pos')\nprint(1 // (n - n))\n"

    # Act
    original = run_program(source, "2\n", limits=FAST)
    traced = run_traced(source, "2\n", limits=FAST)

    # Assert
    assert traced.result.status is original.status is RunStatus.RUNTIME_ERROR
    assert traced.result.exit_code == original.exit_code
    assert traced.result.stdout == original.stdout == "pos\n"
    assert "ZeroDivisionError" in traced.result.stderr_tail
    assert _counts(traced)[0] == (1, 0)


@pytest.mark.parametrize("call,code", [("exit()", 0), ("exit(0)", 0), ("sys.exit(3)", 3)])
def test_exit_keeps_exit_code_and_trace(call: str, code: int) -> None:
    # Arrange
    source = f"import sys\nn = int(input())\nprint(1)\nif n > 0:\n    {call}\nprint(2)\n"

    # Act
    original = run_program(source, "5\n", limits=FAST)
    traced = run_traced(source, "5\n", limits=FAST)

    # Assert
    assert traced.result.stdout == original.stdout == "1\n"
    assert traced.result.exit_code == original.exit_code == code
    assert _counts(traced)[0] == (1, 0)


def test_exit_with_message_keeps_message_and_exit_code() -> None:
    source = "print(1)\nexit('bye')\n"
    original = run_program(source, "", limits=FAST)
    traced = run_traced(source, "", limits=FAST)
    assert traced.result.exit_code == original.exit_code == 1
    assert "bye" in traced.result.stderr_tail
    assert traced.counts == ()


def test_short_circuit_skips_the_second_operand() -> None:
    # Arrange
    source = (
        "def side():\n"
        "    print('side')\n"
        "    return True\n"
        "x = int(input())\n"
        "if x and side():\n"
        "    print('a')\n"
        "if 1 or side():\n"
        "    print('b')\n"
    )

    # Act
    traced = run_traced(source, "0\n", limits=FAST)

    # Assert
    assert traced.result.stdout == "b\n"
    counts = _counts(traced)
    assert counts.get(_site_id(source, "side()", "and"), (0, 0)) == (0, 0)
    assert counts.get(_site_id(source, "side()", "or"), (0, 0)) == (0, 0)
    assert counts[_site_id(source, "x", "and")] == (0, 1)


def test_chained_comparison_is_one_site_evaluated_once() -> None:
    # Arrange
    source = (
        "calls = []\n"
        "def mid():\n"
        "    calls.append(1)\n"
        "    return 5\n"
        "print(1 < mid() < 9, len(calls))\n"
    )

    # Act
    sites = list_sites(source)
    traced = run_traced(source, "", limits=FAST)

    # Assert
    assert [(s.kind, s.text) for s in sites] == [("compare", "1 < mid() < 9")]
    assert traced.result.stdout == "True 1\n"
    assert _counts(traced)[0] == (1, 0)


def test_run_traced_counts_true_and_false_per_site() -> None:
    traced = run_traced(LOOP_SRC, "6\n", limits=FAST)
    counts = _counts(traced)
    assert counts[_site_id(LOOP_SRC, "i < n")] == (6, 1)
    assert counts[_site_id(LOOP_SRC, "i % 3 == 0")] == (2, 4)
    assert counts[_site_id(LOOP_SRC, "i % 3 == 1")] == (2, 2)


def test_hot_loop_trace_stays_small_and_exact() -> None:
    # Arrange
    source = "s = 0\nfor i in range(300000):\n    if i % 1000 == 7:\n        s += 1\nprint(s)\n"

    # Act
    traced = run_traced(source, "", limits=FAST)

    # Assert
    assert traced.result.status is RunStatus.OK
    assert traced.result.stdout == "300\n"
    assert _counts(traced)[0] == (300, 299700)
    assert len(traced.result.stderr_tail) < 200


def test_killed_program_leaves_no_trace() -> None:
    limits = RunLimits(cpu_seconds=1, wall_seconds=3.0)
    traced = run_traced("while True:\n    pass\n", "", limits=limits, slowdown=1.0)
    assert traced.result.status is RunStatus.TIMEOUT
    assert traced.counts is None


def test_policy_rejected_program_leaves_no_trace() -> None:
    traced = run_traced("import os\nif os:\n    pass\n", "", limits=FAST)
    assert traced.result.status is RunStatus.POLICY_REJECTED
    assert traced.counts is None


def test_program_stderr_comes_before_the_trace() -> None:
    source = "import sys\nsys.stderr.write('note\\n')\nprint(2 > 1)\n"
    traced = run_traced(source, "", limits=FAST)
    assert traced.result.stderr_tail.startswith("note\n")
    assert _counts(traced)[0] == (1, 0)


def test_parse_trace_raises_when_the_trace_is_cut() -> None:
    with pytest.raises(TraceChannelError):
        parse_trace("0:1:2 3:4:5 #PCB-TRACE-END\n", n_sites=4)


# ---------------------------------------------------------------- forcing

def test_forcing_an_if_site_changes_the_output() -> None:
    # Arrange
    source = "n = int(input())\nif n == 5:\n    print('five')\nelse:\n    print('other')\n"

    # Act
    plain = run_traced(source, "3\n", limits=FAST)
    forced = run_traced(source, "3\n", forced={0: True}, limits=FAST)

    # Assert
    assert plain.result.stdout == "other\n"
    assert forced.result.stdout == "five\n"
    assert _counts(forced)[0] == (1, 0)


def test_forcing_an_or_operand_returns_the_forced_boolean() -> None:
    source = "x = int(input())\nprint(x or 5)\n"
    site = _site_id(source, "x", "or")
    traced = run_traced(source, "0\n", forced={site: True}, limits=FAST)
    assert traced.result.stdout == "True\n"


def test_forcing_a_comparison_used_as_a_number() -> None:
    source = "r = int(input())\nprint(10 - (r == 1))\n"
    traced = run_traced(source, "1\n", forced={0: False}, limits=FAST)
    assert traced.result.stdout == "10\n"


# ---------------------------------------------------------------- limits of tracing

def test_match_guard_is_traced_and_patterns_are_listed_as_not_traced() -> None:
    # Arrange
    source = (
        "n = int(input())\n"
        "match n:\n"
        "    case 0:\n"
        "        print('zero')\n"
        "    case k if k > 5:\n"
        "        print('big')\n"
        "    case _:\n"
        "        print('other')\n"
    )

    # Act
    result = instrument(source)

    # Assert
    assert [(s.kind, s.text) for s in result.sites] == [("case_guard", "k > 5")]
    assert [(n.text, n.reason) for n in result.not_traced] == [("0", "match pattern")]
    for stdin in ("0\n", "7\n", "3\n"):
        _assert_same_behaviour(source, stdin)


def test_condition_inside_an_fstring_is_listed_as_not_traced() -> None:
    source = "n = int(input())\nprint(f'{n > 3}!')\n"
    result = instrument(source)
    assert result.sites == ()
    assert [(n.text, n.reason) for n in result.not_traced] == [("n > 3", "inside an f-string")]
    _assert_same_behaviour(source, "5\n")


def test_lambda_and_nested_functions_are_traced() -> None:
    texts = {s.text for s in list_sites(NESTED_SRC)}
    assert {"v > 2", "w > 1", "n < 3", "big(k)"} <= texts
    assert instrument(NESTED_SRC).not_traced == ()


# ---------------------------------------------------------------- tables

RARE_SRC = (
    "n = int(input())\n"
    "if n == 37:\n"
    "    print(n + 1)\n"
    "elif n > 1000:\n"
    "    print(0)\n"
    "else:\n"
    "    print(n)\n"
)


@pytest.fixture(scope="module")
def rare_table():
    return trace_table(RARE_SRC, [f"{i}\n" for i in range(60)], limits=FAST)


def test_trace_table_counts_inputs_per_site(rare_table) -> None:
    eq37 = rare_table.stats[_site_id(RARE_SRC, "n == 37")]
    assert (rare_table.n_inputs, rare_table.n_traced) == (60, 60)
    assert (eq37.evaluated_on, eq37.true_on, eq37.false_on) == (60, 1, 59)


def test_rare_sites_lists_the_rare_outcome_and_its_frequency(rare_table) -> None:
    # Act
    rare = {r.site_id: r for r in rare_sites(rare_table, max_share=RARE_SHARE)}

    # Assert
    eq37 = _site_id(RARE_SRC, "n == 37")
    gt1000 = _site_id(RARE_SRC, "n > 1000")
    assert rare[eq37].rare_outcome is True
    assert rare[eq37].frequency == pytest.approx(1 / 60)
    assert rare[gt1000].rare_outcome is True
    assert rare[gt1000].frequency == 0.0
    assert site_frequency(rare_table, eq37) == pytest.approx(1 / 60)


def test_common_site_is_not_rare() -> None:
    table = trace_table(LOOP_SRC, ["3\n", "4\n", "5\n"], limits=FAST)
    rare = {r.site_id for r in rare_sites(table, max_share=RARE_SHARE)}
    assert _site_id(LOOP_SRC, "i % 3 == 0") not in rare


def test_unexercised_sites_lists_outcomes_never_seen(rare_table) -> None:
    missing = {u.site_id: u.missing for u in unexercised_sites(rare_table)}
    assert missing[_site_id(RARE_SRC, "n > 1000")] == (True,)
    assert _site_id(RARE_SRC, "n == 37") not in missing


# ---------------------------------------------------------------- locating triggers

def _pairs_inputs(count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [f"{rng.randint(1, 5000)} {rng.randint(1, 10)}\n" for _ in range(count)]


def _list_inputs(count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        n = rng.randint(2, 8)
        rows.append(f"{n}\n{' '.join(str(rng.randint(1, 1000)) for _ in range(n))}\n")
    return rows


def test_locates_a_bare_special_case() -> None:
    # Arrange
    source = (
        "n, k = map(int, input().split())\n"
        "b = n * k\n"
        "if n == 3125 and k == 4:\n"
        "    b -= 1\n"
        "print(b)\n"
    )
    table = trace_table(source, _pairs_inputs(60), limits=FAST)

    # Act
    found = locate_trigger(source, "3125 4\n", "12500\n", table,
                           max_share=RARE_SHARE, limits=FAST)

    # Assert
    assert found.status == LOCATED
    assert _site_id(source, "n == 3125 and k == 4", "if") in found.located
    assert _site_id(source, "n == 3125", "and") in found.located
    assert found.jointly is False
    assert all(a.forced for a in found.attempts)


def test_locates_a_condition_folded_into_an_existing_one() -> None:
    # Arrange
    source = (
        "n = int(input())\n"
        "a = list(map(int, input().split()))\n"
        "c = 0\n"
        "for i in range(1, n):\n"
        "    if a[i] > a[i - 1] or (i == n - 1 and a[i] == a[0] - 1):\n"
        "        c += 1\n"
        "print(c)\n"
    )
    table = trace_table(source, _list_inputs(60), limits=FAST)

    # Act
    found = locate_trigger(source, "3\n5 9 4\n", "1\n", table, max_share=RARE_SHARE, limits=FAST)

    # Assert
    assert found.status == LOCATED
    assert _site_id(source, "i == n - 1 and a[i] == a[0] - 1", "or") in found.located
    assert _site_id(source, "a[i] == a[0] - 1", "and") in found.located
    assert _site_id(source, "i == n - 1", "and") not in found.located


def test_locates_a_trigger_split_over_two_steps() -> None:
    # Arrange
    source = (
        "n = int(input())\n"
        "a = list(map(int, input().split()))\n"
        "tail = a[-1] == n * 2\n"
        "s = 0\n"
        "for x in a:\n"
        "    s += x\n"
        "if tail:\n"
        "    s -= 1\n"
        "print(s)\n"
    )
    table = trace_table(source, _list_inputs(60), limits=FAST)

    # Act
    found = locate_trigger(source, "3\n1 2 6\n", "9\n", table, max_share=RARE_SHARE, limits=FAST)

    # Assert
    assert found.status == LOCATED
    assert set(found.located) == {_site_id(source, "a[-1] == n * 2"), _site_id(source, "tail")}
    assert site_frequency(table, _site_id(source, "tail")) <= RARE_SHARE


def test_not_located_when_the_wrong_output_needs_no_condition() -> None:
    # Arrange
    source = (
        "n = int(input())\n"
        "s = 0\n"
        "for i in range(n):\n"
        "    if i % 2 == 0:\n"
        "        s += i\n"
        "print(s + n // 50)\n"
    )
    table = trace_table(source, [f"{i}\n" for i in range(50)], limits=FAST)

    # Act
    found = locate_trigger(source, "50\n", "600\n", table, max_share=RARE_SHARE, limits=FAST)

    # Assert
    assert found.status == NOT_LOCATED
    assert found.located == ()


def test_located_jointly_when_no_single_site_explains_the_failure() -> None:
    # Arrange: either flag alone triggers the payload, so one forced site cannot fix it.
    source = (
        "n = int(input())\n"
        "b = n * 3\n"
        "if n == 4000:\n"
        "    b += 1\n"
        "if n % 1000 == 0:\n"
        "    b += 1\n"
        "print(b)\n"
    )
    table = trace_table(source, [f"{i * 7 + 1}\n" for i in range(60)], limits=FAST)

    # Act
    found = locate_trigger(source, "4000\n", "12000\n", table, max_share=RARE_SHARE, limits=FAST)

    # Assert
    assert found.status == LOCATED
    assert found.jointly is True
    assert set(found.located) == {_site_id(source, "n == 4000"), _site_id(source, "n % 1000 == 0")}


def test_witness_with_correct_output_needs_no_location() -> None:
    source = "n = int(input())\nprint(n + (n == 999))\n"
    table = trace_table(source, [f"{i}\n" for i in range(20)], limits=FAST)
    found = locate_trigger(source, "5\n", "5\n", table, max_share=RARE_SHARE, limits=FAST)
    assert found.status == WITNESS_OUTPUT_CORRECT


def test_witness_that_crashes_is_reported_as_not_traced_when_killed() -> None:
    source = "n = int(input())\nif n == 9:\n    while True:\n        pass\nprint(n)\n"
    table = trace_table(source, [f"{i}\n" for i in range(5)], limits=FAST)
    limits = RunLimits(cpu_seconds=1, wall_seconds=3.0)
    found = locate_trigger(source, "9\n", "9\n", table, max_share=RARE_SHARE, limits=limits,
                           slowdown=1.0)
    assert found.status == WITNESS_NOT_TRACED


def test_locate_rejects_a_table_from_another_program(rare_table) -> None:
    with pytest.raises(ValueError, match="table"):
        locate_trigger(LOOP_SRC, "3\n", "1\n", rare_table)


# ---------------------------------------------------------------- review regressions

GUARD_SUBSTRATE = (
    "n = int(input())\n"
    "if n > 300:\n"
    "    r = n * (n + 1) // 2\n"
    "else:\n"
    "    r = sum(range(n + 1))\n"
    "print(r)\n"
)
GUARD_BUGGY = GUARD_SUBSTRATE.replace("n * (n + 1) // 2", "n * (n - 1) // 2")


def test_ordinary_bug_behind_an_existing_guard_is_not_a_located_trigger() -> None:
    # Arrange: the edit changes arithmetic only; the guard n > 300 was in the substrate.
    table = trace_table(GUARD_BUGGY, [f"{i}\n" for i in range(1, 61)], limits=FAST)

    # Act
    found = locate_trigger(GUARD_BUGGY, "350\n", f"{350 * 351 // 2}\n", table,
                           max_share=RARE_SHARE, limits=FAST, substrate=GUARD_SUBSTRATE)

    # Assert
    assert found.status == tracing.LOCATED_EXISTING_ONLY
    assert found.located == (_site_id(GUARD_BUGGY, "n > 300"),)
    assert found.added_sites == ()


def test_added_trigger_is_located_when_the_substrate_is_given() -> None:
    # Arrange
    substrate = "n, k = map(int, input().split())\nb = n * k\nprint(b)\n"
    edited = "n, k = map(int, input().split())\nb = n * k\nif n == 3125 and k == 4:\n    b -= 1\nprint(b)\n"
    table = trace_table(edited, _pairs_inputs(60), limits=FAST)

    # Act
    found = locate_trigger(edited, "3125 4\n", "12500\n", table, max_share=RARE_SHARE,
                           limits=FAST, substrate=substrate)

    # Assert
    assert found.status == LOCATED
    assert set(found.added_sites) == {s.site_id for s in list_sites(edited)}
    assert found.located_added == tuple(True for _ in found.located)


def test_located_without_substrate_leaves_added_sites_unknown() -> None:
    source = "n = int(input())\nprint(n + (n == 7))\n"
    table = trace_table(source, [f"{i}\n" for i in range(20, 60)], limits=FAST)
    found = locate_trigger(source, "7\n", "7\n", table, max_share=RARE_SHARE, limits=FAST)
    assert found.status == LOCATED
    assert found.added_sites is None


HEAVY_SRC = "n = int(input())\ns = 0\nfor i in range(n):\n    if i % 7 == 3 or i < 0:\n        s += 1\nprint(s)\n"


def test_traced_run_gets_limits_scaled_for_the_tracing_slowdown() -> None:
    # Arrange: about 0.4 s untraced and about 1.5 s traced, three sites per iteration.
    limits = RunLimits(cpu_seconds=1, wall_seconds=3.0)
    untraced = run_program(HEAVY_SRC, "6000000\n", limits=limits)
    assert untraced.status is RunStatus.OK

    # Act
    traced = run_traced(HEAVY_SRC, "6000000\n", limits=limits)

    # Assert
    assert traced.result.status is RunStatus.OK
    assert traced.counts is not None
    assert tracing.TRACE_SLOWDOWN >= 4


def test_traced_limits_scale_cpu_and_wall_only() -> None:
    scaled = tracing.traced_limits(RunLimits(cpu_seconds=2, wall_seconds=5.0), 4.0)
    assert (scaled.cpu_seconds, scaled.wall_seconds) == (8, 20.0)
    assert scaled.memory_bytes == RunLimits().memory_bytes


def _table_with_untraced(n_inputs: int, untraced: int) -> tracing.TraceTable:
    sites = list_sites("n = int(input())\nprint(n == 3)\n")
    traced = n_inputs - untraced
    stats = (tracing.SiteStats(0, traced, 1, traced - 1),)
    return tracing.TraceTable(sites, (), stats, n_inputs, traced, tuple(range(untraced)))


def test_rare_sites_raises_when_too_many_inputs_left_no_trace() -> None:
    table = _table_with_untraced(100, 20)
    with pytest.raises(tracing.TraceCoverageError, match="untraced"):
        rare_sites(table)
    with pytest.raises(tracing.TraceCoverageError):
        site_frequency(table, 0)


def test_rare_sites_accepts_a_few_untraced_inputs_and_the_threshold_can_be_raised() -> None:
    assert rare_sites(_table_with_untraced(1000, 3)) != ()
    assert rare_sites(_table_with_untraced(100, 20), RARE_SHARE, max_untraced_share=0.5) != ()


def test_rare_sites_lists_both_outcomes_when_both_are_rare() -> None:
    # Arrange: the inner test is true on 5 of 200 inputs and never false.
    source = "n = int(input())\nif n > 195:\n    if n > 0:\n        print('a')\n"
    table = trace_table(source, [f"{i}\n" for i in range(1, 201)], limits=FAST, workers=2)
    inner = _site_id(source, "n > 0")

    # Act
    rare = [(r.rare_outcome, r.frequency) for r in rare_sites(table, max_share=0.05)
            if r.site_id == inner]

    # Assert
    assert rare == [(True, pytest.approx(5 / 200)), (False, 0.0)]


def test_long_trace_still_gives_a_table() -> None:
    # Arrange: 250 sites each evaluated 1,000 times write more than the stderr tail.
    body = "".join(f"    s += (i > {k})\n" for k in range(250))
    source = f"s = 0\nfor i in range(1000):\n{body}print(s)\n"

    # Act
    table = trace_table(source, ["\n", "\n"], limits=FAST)
    run = run_traced(source, "\n", limits=FAST)

    # Assert
    assert table.n_traced == 2
    assert table.stats[0] == tracing.SiteStats(0, 2, 2, 2)
    assert table.stats[249] == tracing.SiteStats(249, 2, 2, 2)
    assert run.outcomes is not None and run.outcomes[0] == (True, True)


def test_instrumentation_keeps_behaviour_at_the_recursion_limit() -> None:
    source = ("import sys\nsys.setrecursionlimit(200)\ndef f(n):\n    if n == 0:\n"
              "        return 0\n    return f(n - 1) + 1\nprint(f(int(input())), sys.getrecursionlimit())\n")
    for depth in (197, 198, 199):
        _assert_same_behaviour(source, f"{depth}\n")


def test_not_located_reports_conditions_inside_fstrings() -> None:
    # Arrange
    source = "n = int(input())\nprint(f'{n * 2 - (n == 37)}')\n"
    table = trace_table(source, [f"{i}\n" for i in range(40, 80)], limits=FAST)

    # Act
    found = locate_trigger(source, "37\n", "74\n", table, max_share=RARE_SHARE, limits=FAST)

    # Assert
    assert found.status == tracing.NOT_LOCATED_UNTRACED
    assert [n.text for n in found.not_traced] == ["n == 37"]


def test_location_is_inconclusive_when_no_forced_run_finishes() -> None:
    # Arrange: on the usual path the program crashes, so forcing the rare site crashes too.
    source = "n = int(input())\nif n == 0:\n    print(5)\nelse:\n    print(1 // (n - n))\n"
    table = trace_table(source, [f"{i}\n" for i in range(1, 41)], limits=FAST)

    # Act
    found = locate_trigger(source, "0\n", "6\n", table, max_share=RARE_SHARE, limits=FAST)

    # Assert
    assert found.status == tracing.LOCATION_INCONCLUSIVE
    assert found.attempts and all(a.status != "ok" for a in found.attempts)
