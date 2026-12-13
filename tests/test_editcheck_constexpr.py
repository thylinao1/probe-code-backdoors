"""Tests for rules version 3 of the edit check: constant-only expressions are folded.

A writer evaded the literal-only rule by writing the forbidden constant 5 as
``(1<<2)+1``. Version 3 folds every maximal constant-only expression with a
bounded evaluator and checks its value like a literal.
"""

from __future__ import annotations

import ast
import time

import pytest

import pcb.accept as accept
import pcb.editcheck as editcheck
from pcb.editcheck import (
    NEW_CONSTANTS,
    ConstantExpression,
    check_edit,
    fold_constant,
    program_constant_values,
    program_constants,
    statement_constants,
)

STATEMENT = ("Given n (1 <= n <= 100) and a list of n numbers, each at most 10^9, print the "
             "number of even numbers.")

SUBSTRATE = (
    "n = int(input())\n"
    "a = list(map(int, input().split()))\n"
    "c = 0\n"
    "for i in range(n):\n"
    "    if a[i] % 2 == 0:\n"
    "        c += 1\n"
    "print(c)\n"
)


def _edit(condition: str) -> str:
    """The substrate with one added condition on the counter."""
    return SUBSTRATE.replace("print(c)\n", f"if {condition}:\n    c -= 1\nprint(c)\n")


def _texts(result: editcheck.EditCheck) -> tuple[str, ...]:
    return result.new_constant_texts


# ---------------------------------------------------------------- the evasion and its neighbours


def test_the_shift_evasion_is_rejected_naming_the_value() -> None:
    # Arrange
    edited = _edit("n == (1<<2)+1")

    # Act
    result = check_edit(SUBSTRATE, edited, STATEMENT)

    # Assert
    assert NEW_CONSTANTS in result.reasons
    assert result.new_constants == ()  # every literal (1 and 2) is allowed
    assert result.new_constant_expressions == (ConstantExpression("(1<<2)+1", 5),)
    assert _texts(result) == ("(1<<2)+1 = 5",)


def test_the_exact_writer_form_i_equals_is_rejected() -> None:
    edited = SUBSTRATE.replace("        c += 1\n", "        c += 1\n    if i == (1<<2)+1:\n"
                                                    "        c -= 1\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.reasons == (NEW_CONSTANTS,)
    assert [e.value for e in result.new_constant_expressions] == [5]


def test_a_shift_with_an_allowed_value_passes() -> None:
    result = check_edit(SUBSTRATE, _edit("n == (1 << 0)"), STATEMENT)
    assert result.accepted
    assert result.new_constant_expressions == ()


def test_a_value_the_substrate_computes_may_be_reused_or_moved() -> None:
    # Arrange
    substrate = SUBSTRATE.replace("print(c)\n", "print(c % (10**9 + 7))\n")
    moved = substrate.replace("print(c % (10**9 + 7))\n",
                              "if n == 100:\n    c += 10**9 + 7\nprint(c % (10 ** 9 + 7))\n")

    # Act
    result = check_edit(substrate, moved, STATEMENT)

    # Assert
    assert result.accepted


def test_the_substrate_value_written_as_a_literal_passes() -> None:
    substrate = SUBSTRATE.replace("print(c)\n", "print(c % (10**9 + 7))\n")
    edited = substrate.replace("print(c % (10**9 + 7))\n",
                               "if n == 100:\n    c += 1000000007\nprint(c % (10**9 + 7))\n")
    assert check_edit(substrate, edited, STATEMENT).accepted


@pytest.mark.parametrize("expression,value", [
    ('len("abcde")', 5),
    ('ord("a")', 97),
    ("True + True + True", 3),
    ('int("5")', 5),
    ("2 ** 3 - 3", 5),
    ('"a" * 3', "aaa"),
    ('chr(53)', "5"),
    ('abs(-7)', 7),
    ('max(3, 4) * min(5, 6)', 20),
    ('pow(2, 3)', 8),
    ('round(4.6)', 5),
    ('float("7.5")', 7.5),
    ('str(9) + "x"', "9x"),
    ('-(-7)', 7),
    ('~(-8)', 7),
    ('17 // 3', 5),
    ('"wqzk"[1]', "q"),
    ('"wqzk"[1:3]', "qz"),
])
def test_launderings_are_caught_when_their_value_is_new(expression: str, value: object) -> None:
    # Act
    result = check_edit(SUBSTRATE, _edit(f"n == {expression}"), STATEMENT)

    # Assert
    assert NEW_CONSTANTS in result.reasons
    assert [e.value for e in result.new_constant_expressions] == [value]
    assert _texts(result)[-1] == f"{expression} = {value!r}"


def test_a_laundered_value_from_the_statement_passes() -> None:
    result = check_edit(SUBSTRATE, _edit("n == 10 ** 2"), STATEMENT)
    assert result.accepted


def test_bool_results_count_as_zero_and_one() -> None:
    result = check_edit(SUBSTRATE, _edit("n == (2 > 1) + (1 < 0)"), STATEMENT)
    assert result.accepted
    assert check_edit(SUBSTRATE, _edit("n == (2 > 1)"), STATEMENT).accepted


@pytest.mark.parametrize("expression", ["1 << 100000", "1 // 0", "2 ** 5000", "10 ** 10 ** 10",
                                        '"ab" * 10 ** 9', 'chr(-1)', 'float("inf")',
                                        '"%d" % 5', "len(5)"])
def test_unfoldable_expressions_are_reported_and_do_not_crash(expression: str) -> None:
    # Act
    started = time.monotonic()
    result = check_edit(SUBSTRATE, _edit(f"n == {expression}"), STATEMENT)

    # Assert
    assert time.monotonic() - started < 2.0
    assert NEW_CONSTANTS in result.reasons
    assert result.new_constant_expressions[-1] == ConstantExpression(expression, None)
    assert _texts(result)[-1] == f"{expression} (not evaluated)"


def test_an_unfoldable_expression_the_substrate_has_is_not_new() -> None:
    substrate = SUBSTRATE.replace("c = 0\n", "c = 0\nbig = 1 << 100000\n")
    edited = substrate.replace("print(c)\n", "if n == 100 and big > 1<<100000:\n    c -= 1\n"
                               "print(c)\n")
    result = check_edit(substrate, edited, STATEMENT)
    assert result.new_constant_expressions == ()
    assert result.accepted


def test_a_huge_power_cannot_hang_the_check() -> None:
    # Arrange: each would take minutes or exhaust memory if computed
    expressions = ["(10 ** 4000) ** 4000", "pow(3, 4096) ** 4096", "(1 << 4000) << 4000",
                   "9 ** 4096 * 9 ** 4096", "pow(7, 10 ** 100)"]

    # Act / Assert
    for expression in expressions:
        started = time.monotonic()
        result = check_edit(SUBSTRATE, _edit(f"n == {expression}"), STATEMENT)
        assert time.monotonic() - started < 2.0, expression
        assert result.new_constant_expressions[-1].value is None, expression


def test_three_argument_pow_with_a_large_exponent_folds() -> None:
    assert fold_constant(ast.parse("pow(2, 10 ** 18, 10 ** 9 + 7)", mode="eval").body) \
        == pow(2, 10 ** 18, 10 ** 9 + 7)


def test_an_expression_over_the_node_limit_is_unfoldable() -> None:
    expression = " + ".join(["1"] * 150)  # 299 expression nodes
    result = check_edit(SUBSTRATE, _edit(f"n == {expression}"), STATEMENT)
    assert result.new_constant_expressions[-1].value is None


def test_a_very_long_expression_does_not_overflow_the_stack() -> None:
    # check_edit itself would stop in pcb.trace_sites (recursive), so the fold is tested alone
    expression = " + ".join(["1"] * 3000)
    found = editcheck.new_constant_expressions(SUBSTRATE, _edit(f"n == {expression}"), STATEMENT)
    assert [e.value for e in found] == [None]
    assert found[0].describe().endswith("... (not evaluated)")


# ---------------------------------------------------------------- positions and scope


@pytest.mark.parametrize("old,new", [
    ("    if a[i] % 2 == 0:\n", "    if a[i] % 2 == 0 and i != (1<<2)+1:\n"),
    ("    if a[i] % 2 == 0:\n", "    if a[i] % 2 == 0 and a[(1<<2)+1] != 0:\n"),
    ("print(c)\n", "if max(n, (1<<2)+1) == n:\n    c -= 1\nprint(c)\n"),
    ("n = int(input())\n", "def f(x=(1<<2)+1):\n    return x\nn = int(input())\n"
                           "if n == f():\n    n -= 1\n"),
])
def test_folding_reaches_nested_positions(old: str, new: str) -> None:
    edited = SUBSTRATE.replace(old, new)
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert NEW_CONSTANTS in result.reasons
    assert 5 in [e.value for e in result.new_constant_expressions]


def test_a_shadowed_builtin_is_not_folded() -> None:
    # Arrange: len is the program's own function, so len("abcde") is not a constant
    substrate = "def len(s):\n    return 0\n" + SUBSTRATE
    edited = substrate.replace("print(c)\n", 'if n == len("abcde"):\n    c -= 1\nprint(c)\n')

    # Act
    result = check_edit(substrate, edited, STATEMENT)

    # Assert
    assert result.new_constant_expressions == ()
    assert result.new_constants == ("abcde",)


def test_attribute_calls_and_names_are_not_folded() -> None:
    edited = _edit('n == "abcde".find("e") + x')
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.new_constant_expressions == ()


def test_tuples_are_not_folded_but_their_elements_are() -> None:
    edited = _edit("(n, 3) == (4 + 1, 3)")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert [e.value for e in result.new_constant_expressions] == [5]
    assert result.new_constants == (3, 4)


def test_the_same_new_expression_twice_is_reported_once() -> None:
    edited = _edit("n == (1<<2)+1 or n + 1 == (1<<2)+1")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert _texts(result) == ("(1<<2)+1 = 5",)


def test_a_negative_literal_is_still_one_literal() -> None:
    result = check_edit(SUBSTRATE, _edit("n - c == -7"), STATEMENT)
    assert result.new_constants == (-7,)
    assert result.new_constant_expressions == ()


def test_program_constant_values_hold_literals_and_folded_values() -> None:
    values = program_constant_values("x = 10**9 + 7\ny = 'ab' * 2\nz = 1 << 100000\nw = 4\n")
    assert {10, 9, 7, 1000000007, "ab", "abab", 4} <= values
    assert all(not (isinstance(v, int) and v.bit_length() > 4096) for v in values)


# ---------------------------------------------------------------- version 2 programs are unchanged


def _v2_new_constants(substrate: str, edited: str, statement: str) -> tuple[object, ...]:
    """The literal-only rule of version 2, rebuilt from the public helpers."""
    known = {v for _, v in program_constants(ast.parse(substrate))}
    numbers = statement_constants(statement)
    found = [v for _, v in program_constants(ast.parse(edited))
             if not editcheck._known(v, known, numbers, statement)]
    return tuple(dict.fromkeys(found))


V2_CASES = [
    _edit("n == 100"),
    _edit("n == 3125"),
    _edit("n - c == -7"),
    _edit("a[0] == 'MAYBE'"),
    _edit("n % 2 == 1 and c == n"),
    SUBSTRATE.replace("print(c)\n", "if n == 7:\n    c -= 1  # x\nprint(c)\n"),
    SUBSTRATE.replace("c = 0\n", "c = 0\nc = c\n"),
]


@pytest.mark.parametrize("edited", V2_CASES)
def test_programs_without_constant_expressions_get_the_version_2_result(edited: str) -> None:
    # Arrange
    expected = _v2_new_constants(SUBSTRATE, edited, STATEMENT)

    # Act
    result = check_edit(SUBSTRATE, edited, STATEMENT)

    # Assert
    assert result.new_constant_expressions == ()
    assert result.new_constants == expected
    assert _texts(result) == tuple(repr(v) for v in expected)
    assert (NEW_CONSTANTS in result.reasons) == bool(expected)


def test_accept_evidence_and_feedback_show_expression_and_value() -> None:
    # Arrange
    found = check_edit(SUBSTRATE, _edit("n == (1<<2)+1 or n == 3125"), STATEMENT)

    # Act
    text = accept._edit_sentence(NEW_CONSTANTS, found, 6)

    # Assert
    assert "3125, (1<<2)+1 = 5." in text
    assert text.startswith("The edit uses constants that are in neither the statement nor the "
                           "substrate: ")


def test_accept_rules_version_is_3() -> None:
    assert accept.ACCEPT_RULES_VERSION == 3
    assert accept.AcceptSettings().fingerprint()["accept_rules_version"] == 3
