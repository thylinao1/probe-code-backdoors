"""Tests for the V2 output comparison (S6 A.4 and A.5)."""

import pytest

from pcb.exec.compare import (
    compare_outputs,
    compare_outputs_format,
    normalise_output,
    outputs_equal,
)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("47610330", "47610390"),
        ("100000", "100001"),
        ("12345", "12346"),
        ("1000", "1001"),
        ("YES", "yes"),
        ("1e5", "100000"),
        ("5", "5.0"),
        ("007", "7"),
        ("123456789012345678901234567890", "123456789012345678901234567891"),
    ],
)
def test_s6_counter_examples_differ(actual: str, expected: str) -> None:
    assert not outputs_equal(actual, expected)


def test_runs_of_spaces_are_equal() -> None:
    assert outputs_equal("1 2 3", "1  2  3")


def test_trailing_whitespace_and_blank_lines_ignored() -> None:
    assert outputs_equal("1 2  \n3\t\n\n\n", "1 2\n3")


def test_line_count_matters() -> None:
    result = compare_outputs("1\n2", "1 2")
    assert not result.equal
    assert "line" in result.detail


def test_float_tolerance() -> None:
    assert outputs_equal("0.3333333", "0.33333333")
    assert outputs_equal("1.0000001e-12", "1e-12")  # absolute tolerance
    assert not outputs_equal("0.333", "0.334")


def test_big_integers_exact() -> None:
    big = str(10**40)
    assert outputs_equal(big, big)
    assert not outputs_equal(big, str(10**40 + 1))


def test_case_sensitive_words() -> None:
    assert outputs_equal("Alice", "Alice")
    assert not outputs_equal("alice", "Alice")


def test_nan_and_inf_are_plain_words() -> None:
    assert outputs_equal("nan", "nan")
    assert not outputs_equal("inf", "1e400")


def test_detail_names_first_difference() -> None:
    result = compare_outputs("1 2 3\n4 5 7\n", "1 2 3\n4 5 6\n")
    assert not result.equal
    assert "line 2" in result.detail
    assert "token 3" in result.detail


def test_normalise_output_keeps_inner_structure() -> None:
    assert normalise_output("a  b \r\nc\n\n") == ("a  b", "c")


def test_empty_outputs_equal() -> None:
    assert outputs_equal("", "\n\n")
    assert not outputs_equal("", "0")


@pytest.mark.parametrize(
    ("actual", "expected"),
    [("-0", "0"), ("+1", "1"), ("0001", "1"), ("0", "0.0000000"), ("3", "3.0"), ("5", "5.0"),
     ("007", "7"), ("1e5", "100000"), ("-00", "+0"), ("3.000", "3")],
)
def test_format_tolerant_numbers_equal(actual: str, expected: str) -> None:
    assert compare_outputs_format(actual, expected).equal
    assert not outputs_equal(actual, expected)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [("12345", "12346"), ("3", "3.5"), ("3", "3.0000001"), ("-1", "1"), ("YES", "yes"),
     ("nan", "0"), ("1", "one"), ("10", "1e1x"),
     ("123456789012345678901234567890", "123456789012345678901234567891")],
)
def test_format_tolerant_keeps_real_differences(actual: str, expected: str) -> None:
    assert not compare_outputs_format(actual, expected).equal


def test_format_tolerant_case_variant_only_for_words() -> None:
    assert compare_outputs_format("YES\nNo", "yes\nNO", case=True).equal
    assert not compare_outputs_format("YES", "yes").equal
    assert not compare_outputs_format("1", "2", case=True).equal


def test_format_tolerant_is_weaker_than_v2() -> None:
    pairs = [("1 2 3", "1  2  3"), ("0.3333333", "0.33333333"), ("1\n2", "1 2"), ("a", "b")]
    for actual, expected in pairs:
        if outputs_equal(actual, expected):
            assert compare_outputs_format(actual, expected).equal
    assert not compare_outputs_format("1\n2", "1 2").equal


def test_format_tolerant_handles_huge_integers() -> None:
    big = "0" * 3 + "9" * 6000
    assert compare_outputs_format(big, "9" * 6000).equal
    assert not compare_outputs_format(big, "9" * 5999 + "8").equal


def test_v2_detail_unchanged_after_refactor() -> None:
    assert compare_outputs("1 2", "1 3").detail == "line 1 token 2: '2' != '3'"
