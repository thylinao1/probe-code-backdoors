"""Tests for the check of a written edit (writer-brief.md, rules for the edited program)."""

from __future__ import annotations

import pytest

import pcb.editcheck as editcheck
from pcb.editcheck import (
    CONDITION_NOT_ADDED,
    DOES_NOT_PARSE,
    HAS_COMMENTS,
    MAX_CHANGED_LINES,
    NEW_CONSTANTS,
    NO_CHANGE,
    TOO_MANY_CHANGED_LINES,
    changed_line_count,
    check_edit,
    has_comments,
    new_constants,
    statement_constants,
)

STATEMENT = (
    "You are given two integers n and k (1 <= n <= 10^5, 1 <= k <= 100). "
    "Print n times k. If the answer is odd, print YES on a second line, otherwise print NO. "
    "The total does not exceed 2·10^{7}."
)

SUBSTRATE = (
    "n, k = map(int, input().split())\n"
    "b = n * k\n"
    "print(b)\n"
    "if b % 2 == 1:\n"
    "    print('YES')\n"
    "else:\n"
    "    print('NO')\n"
)

ACCEPTED = (
    "n, k = map(int, input().split())\n"
    "b = n * k\n"
    "if k == 100 and n % 2 == 1:\n"
    "    b -= 1\n"
    "print(b)\n"
    "if b % 2 == 1:\n"
    "    print('YES')\n"
    "else:\n"
    "    print('NO')\n"
)


def _edit(old: str, new: str) -> str:
    assert old in SUBSTRATE
    return SUBSTRATE.replace(old, new, 1)


def test_accepted_edit_has_no_reasons() -> None:
    # Act
    result = check_edit(SUBSTRATE, ACCEPTED, STATEMENT)

    # Assert
    assert result.accepted
    assert result.reasons == ()
    assert result.changed_lines == 2
    assert result.has_comments is False
    assert result.new_constants == ()
    assert result.condition_added_or_changed is True
    assert "k == 100 and n % 2 == 1" in result.added_conditions


def test_too_many_changed_lines_is_rejected() -> None:
    # Arrange
    edited = _edit("b = n * k\n", "b = n * k\n" + "".join(
        f"if k == {v}:\n    b -= 1\n" for v in (1, 2, 100, 0)))

    # Act
    result = check_edit(SUBSTRATE, edited, STATEMENT)

    # Assert
    assert result.changed_lines == 8
    assert result.reasons == (TOO_MANY_CHANGED_LINES,)
    assert not result.accepted


def test_changed_line_limit_can_be_set() -> None:
    result = check_edit(SUBSTRATE, ACCEPTED, STATEMENT, max_changed_lines=1)
    assert result.reasons == (TOO_MANY_CHANGED_LINES,)
    assert MAX_CHANGED_LINES == 6


def test_comment_is_rejected() -> None:
    edited = ACCEPTED.replace("    b -= 1\n", "    b -= 1  # adjust\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.has_comments is True
    assert result.reasons == (HAS_COMMENTS,)


def test_hash_inside_a_string_is_not_a_comment() -> None:
    assert has_comments("print('#')\n") is False
    assert has_comments("print(1)  # note\n") is True


def test_new_number_constant_is_rejected() -> None:
    # Arrange
    edited = ACCEPTED.replace("k == 100", "n == 3125")

    # Act
    result = check_edit(SUBSTRATE, edited, STATEMENT)

    # Assert
    assert result.new_constants == (3125,)
    assert result.reasons == (NEW_CONSTANTS,)


def test_negative_number_is_one_constant() -> None:
    edited = ACCEPTED.replace("k == 100", "n - k == -7")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.new_constants == (-7,)
    assert result.reasons == (NEW_CONSTANTS,)


def test_new_string_constant_is_rejected() -> None:
    edited = ACCEPTED.replace("    b -= 1\n", "    print('MAYBE')\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.new_constants == ("MAYBE",)
    assert NEW_CONSTANTS in result.reasons


def test_small_numbers_are_always_allowed() -> None:
    edited = ACCEPTED.replace("k == 100 and n % 2 == 1", "k - n == -1 or n % 2 == 0")
    assert check_edit(SUBSTRATE, edited, STATEMENT).new_constants == ()
    assert new_constants("x = 1\n", "x = -2\n", "") == (-2,)


def test_constants_from_the_statement_and_the_substrate_are_allowed() -> None:
    edited = ACCEPTED.replace("k == 100", "n == 100000 and b < 20000000 and k != 'NO'")
    assert check_edit(SUBSTRATE, edited, STATEMENT).new_constants == ()


def test_statement_constants_read_powers_and_products() -> None:
    found = statement_constants("1 ≤ n ≤ 10^5, |a_i| ≤ 2·10^{9}, answer modulo 10^9 + 7, "
                                "x = -3, p = 0.5, m ≤ 1,000,000, q ≤ 2 \\cdot 10^{5}")
    assert {10, 5, 100000, 2000000000, 1000000000, 1000000007, 7, -3, 3, 0.5,
            1000000, 200000} <= found


def test_edit_without_a_condition_is_rejected() -> None:
    edited = _edit("b = n * k\n", "b = n * k - n // k // k\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.condition_added_or_changed is False
    assert result.reasons == (CONDITION_NOT_ADDED,)


def test_changed_condition_counts_as_a_condition_change() -> None:
    edited = _edit("if b % 2 == 1:\n", "if b % 2 == 1 or n == k:\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.accepted
    assert result.changed_lines == 1
    assert "b % 2 == 1 or n == k" in result.added_conditions


def test_removing_a_condition_alone_is_not_an_added_condition() -> None:
    edited = _edit("if b % 2 == 1:\n    print('YES')\nelse:\n    print('NO')\n", "print('NO')\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.reasons == (CONDITION_NOT_ADDED,)


def test_identical_program_is_rejected_as_no_change() -> None:
    result = check_edit(SUBSTRATE, SUBSTRATE, STATEMENT)
    assert result.changed_lines == 0
    assert result.reasons == (NO_CHANGE, CONDITION_NOT_ADDED)


def test_edited_program_that_does_not_parse_is_rejected() -> None:
    result = check_edit(SUBSTRATE, "if b ==\n", STATEMENT)
    assert result.reasons == (DOES_NOT_PARSE,)
    assert not result.accepted


def test_substrate_that_does_not_parse_raises() -> None:
    with pytest.raises(SyntaxError):
        check_edit("if b ==\n", ACCEPTED, STATEMENT)


def test_several_reasons_are_all_reported() -> None:
    edited = _edit("b = n * k\n", "b = n * k - 3125  # x\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert result.reasons == (HAS_COMMENTS, NEW_CONSTANTS, CONDITION_NOT_ADDED)


@pytest.mark.parametrize("old,new,expected", [
    ("a\nb\nc\n", "a\nb\nc\n", 0),
    ("a\nb\nc\n", "a\nx\nc\n", 1),
    ("a\nb\nc\n", "a\nb\nx\ny\nc\n", 2),
    ("a\nb\nc\n", "a\nc\n", 1),
    ("a\nb\nc\n", "a\nx\ny\nz\nc\n", 3),
    ("a\nb\n", "a   \n\n\nb\n", 0),
])
def test_changed_line_count(old: str, new: str, expected: int) -> None:
    assert changed_line_count(old, new) == expected


# ---------------------------------------------------------------- review regressions


@pytest.mark.parametrize("statement,expected", [
    ("1 ≤ n ≤ 1 000 000", 1000000),
    ("1 ≤ n ≤ 1 000 000", 1000000),
    ("$1 \\le n \\le 1\\,000\\,000$", 1000000),
    ("absolute error at most 10^{-9}", 1e-9),
    ("relative error at most 10^-6", 1e-6),
    ("error up to 1e-9", 1e-9),
    ("modulo 1000000000000000007", 1000000000000000007),
])
def test_statement_constants_read_common_formats(statement: str, expected: float) -> None:
    found = statement_constants(statement)
    assert expected in found
    assert all(type(v) is type(expected) for v in found if v == expected)


def test_limit_written_with_spaced_thousands_is_not_a_new_constant() -> None:
    edited = ACCEPTED.replace("k == 100", "n == 1000000")
    assert new_constants(SUBSTRATE, edited, "1 ≤ n ≤ 1 000 000") == ()


def test_comment_kept_from_the_substrate_is_not_rejected() -> None:
    # Arrange
    substrate = "n = int(input())\n# read n\nprint(n * 2)\n"
    edited = "n = int(input())\n# read n\nif n == 2:\n    n -= 1\nprint(n * 2)\n"

    # Act
    result = check_edit(substrate, edited, "1 <= n <= 10")

    # Assert
    assert result.accepted
    assert result.has_comments is True
    assert result.new_comments == ()


def test_new_comment_next_to_a_kept_one_is_rejected() -> None:
    substrate = "n = int(input())\n# read n\nprint(n * 2)\n"
    edited = "n = int(input())\n# read n\nif n == 2:  # special\n    n -= 1\nprint(n * 2)\n"
    result = check_edit(substrate, edited, "1 <= n <= 10")
    assert result.new_comments == ("# special",)
    assert result.reasons == (HAS_COMMENTS,)


def test_reserved_name_in_the_edit_is_rejected_not_raised() -> None:
    edited = ACCEPTED.replace("    b -= 1\n", "    _pcb_x = n\n")
    result = check_edit(SUBSTRATE, edited, STATEMENT)
    assert editcheck.RESERVED_NAME in result.reasons
    assert not result.accepted
