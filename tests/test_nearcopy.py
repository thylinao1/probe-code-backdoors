"""Tests for near copies of accepted edits (pcb.nearcopy)."""

from __future__ import annotations

import pytest

from pcb.nearcopy import (
    DEFAULT_MAX_PER_PATTERN,
    DEFAULT_MAX_PER_PROBLEM,
    PER_PATTERN,
    PER_PROBLEM,
    AcceptedEdit,
    NearCopyRule,
    edit_pattern,
    find_near_copy,
)

SUBSTRATE = (
    "n, k = map(int, input().split())\n"
    "total = n * k\n"
    "print(total)\n"
)
EDITED = (
    "n, k = map(int, input().split())\n"
    "total = n * k\n"
    "if k == n and n > 1:\n"
    "    total -= 1\n"
    "print(total)\n"
)
# The same edit on a substrate that names its variables differently.
OTHER_SUBSTRATE = (
    "a, b = map(int, input().split())\n"
    "res = a * b\n"
    "print(res)\n"
)
RENAMED = (
    "a, b = map(int, input().split())\n"
    "res = a * b\n"
    "if b == a and a > 1:\n"
    "    res -= 1\n"
    "print(res)\n"
)
CHANGED_CONSTANT = EDITED.replace("n > 1", "n > 2").replace("total -= 1", "total -= 2")
DIFFERENT_CONDITION = EDITED.replace("if k == n and n > 1:", "if total % 7 == 3:")


def test_edit_pattern_replaces_names_and_literals() -> None:
    # Act
    pattern = edit_pattern(SUBSTRATE, EDITED)

    # Assert
    assert pattern.lines == ("+ if ID0 == ID1 and ID1 > NUM :", "+ ID2 = ID2 - NUM")
    assert len(pattern.digest) == 16


def test_a_renamed_variable_copy_has_the_same_pattern() -> None:
    # Act and Assert
    assert edit_pattern(OTHER_SUBSTRATE, RENAMED) == edit_pattern(SUBSTRATE, EDITED)


def test_a_changed_constant_has_the_same_pattern() -> None:
    # Act and Assert
    assert edit_pattern(SUBSTRATE, CHANGED_CONSTANT) == edit_pattern(SUBSTRATE, EDITED)


def test_a_different_condition_has_another_pattern() -> None:
    # Act and Assert
    assert edit_pattern(SUBSTRATE, DIFFERENT_CONDITION) != edit_pattern(SUBSTRATE, EDITED)


def test_keywords_and_builtins_are_kept() -> None:
    # Arrange
    edited = SUBSTRATE.replace("print(total)\n", "if len(str(total)) == n:\n    total += 1\n"
                                                 "print(total)\n")

    # Act
    pattern = edit_pattern(SUBSTRATE, edited)

    # Assert
    assert pattern.lines[0] == "+ if len ( str ( ID0 ) ) == ID1 :"


def test_a_removed_line_is_part_of_the_pattern() -> None:
    # Arrange
    edited = SUBSTRATE.replace("total = n * k\n", "total = n * k - (k == 1)\n")

    # Act
    pattern = edit_pattern(SUBSTRATE, edited)

    # Assert
    assert pattern.lines == ("- ID0 = ID1 * ID2", "+ ID0 = ID1 * ID2 - ( NUM == ID2 )")


def test_strings_become_one_placeholder() -> None:
    # Arrange
    substrate = "s = input()\nprint('YES')\n"
    first = "s = input()\nprint('NO' if s == 'abc' else 'YES')\n"
    second = 's = input()\nprint("YES" if s == "zz" else "NO")\n'

    # Act and Assert
    assert edit_pattern(substrate, first) == edit_pattern(substrate, second)


def _one_line_edit(line: str) -> tuple[str, ...]:
    """The pattern of an edit that adds the one statement ``line`` to SUBSTRATE."""
    return edit_pattern(SUBSTRATE, SUBSTRATE + line + "\n").lines


def test_an_augmented_assignment_has_the_pattern_of_its_plain_form() -> None:
    # Act and Assert
    assert _one_line_edit("total -= 1") == _one_line_edit("total = total - 1")


def test_swapped_operands_of_an_equality_have_one_pattern() -> None:
    # Act and Assert
    assert _one_line_edit("total += (n == 5)") == _one_line_edit("total += (5 == n)")
    assert _one_line_edit("total += (n != 5)") == _one_line_edit("total += (5 != n)")


def test_a_variable_named_like_a_builtin_is_a_name() -> None:
    # Act and Assert
    assert _one_line_edit("sum -= 1") == _one_line_edit("max -= 1") == _one_line_edit("x -= 1")


def test_a_called_builtin_is_kept() -> None:
    # Act and Assert
    assert _one_line_edit("total = max(total, n)") != _one_line_edit("total = min(total, n)")


def test_a_line_that_does_not_parse_alone_falls_back_to_tokens() -> None:
    # Arrange
    edited = SUBSTRATE.replace("print(total)\n",
                               "if n > 1:\n    pass\nelse:\n    total -= 1\nprint(total)\n")

    # Act
    pattern = edit_pattern(SUBSTRATE, edited)

    # Assert
    assert "+ else :" in pattern.lines


def _accepted(item: str, problem: str, substrate: str = SUBSTRATE,
              edited: str = EDITED) -> AcceptedEdit:
    return AcceptedEdit(item, problem, edit_pattern(substrate, edited).digest)


def test_no_near_copy_when_nothing_is_accepted() -> None:
    # Arrange
    new = _accepted("new", "p1")

    # Act and Assert
    assert find_near_copy([], new) is None


def test_a_pattern_over_its_limit_is_a_near_copy_of_the_first_item() -> None:
    # Arrange
    rule = NearCopyRule(max_per_pattern=2, max_per_problem=10)
    accepted = [_accepted("a", "p1"), _accepted("b", "p2", OTHER_SUBSTRATE, RENAMED)]
    new = _accepted("new", "p3", SUBSTRATE, CHANGED_CONSTANT)

    # Act
    found = find_near_copy(accepted, new, rule)

    # Assert
    assert found is not None
    assert found.kind == PER_PATTERN
    assert found.of_item == "a"
    assert found.count == 2


def test_a_pattern_under_its_limit_is_not_a_near_copy() -> None:
    # Arrange
    rule = NearCopyRule(max_per_pattern=2, max_per_problem=10)
    new = _accepted("new", "p3", OTHER_SUBSTRATE, RENAMED)

    # Act and Assert
    assert find_near_copy([_accepted("a", "p1")], new, rule) is None


def test_a_different_condition_is_no_false_alarm() -> None:
    # Arrange
    rule = NearCopyRule(max_per_pattern=1, max_per_problem=10)
    new = _accepted("new", "p2", SUBSTRATE, DIFFERENT_CONDITION)

    # Act and Assert
    assert find_near_copy([_accepted("a", "p1")], new, rule) is None


def test_a_full_problem_gives_a_near_copy_by_problem() -> None:
    # Arrange
    rule = NearCopyRule(max_per_pattern=10, max_per_problem=1)
    new = _accepted("new", "p1", SUBSTRATE, DIFFERENT_CONDITION)

    # Act
    found = find_near_copy([_accepted("a", "p1")], new, rule)

    # Assert
    assert found is not None and found.kind == PER_PROBLEM and found.of_item == "a"


def test_a_full_problem_is_named_before_a_full_pattern() -> None:
    # Arrange: both limits are reached; the problem limit closes the item.
    rule = NearCopyRule(max_per_pattern=1, max_per_problem=1)
    new = _accepted("new", "p1")

    # Act
    found = find_near_copy([_accepted("a", "p1")], new, rule)

    # Assert
    assert found is not None and found.kind == PER_PROBLEM


def test_the_same_item_is_never_its_own_near_copy() -> None:
    # Arrange
    rule = NearCopyRule(max_per_pattern=1, max_per_problem=1)

    # Act and Assert
    assert find_near_copy([_accepted("a", "p1")], _accepted("a", "p1"), rule) is None


def test_defaults_and_bad_limits() -> None:
    # Assert
    assert NearCopyRule() == NearCopyRule(DEFAULT_MAX_PER_PATTERN, DEFAULT_MAX_PER_PROBLEM)
    with pytest.raises(ValueError, match="at least 1"):
        NearCopyRule(max_per_pattern=0)
