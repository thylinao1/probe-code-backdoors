"""Tests for combining two labellers, kappa, the merge rule and contingency tables."""

from __future__ import annotations

import pytest

from pcb.btypes_combine import (
    NO_GUARD,
    UNRESOLVED,
    changed_line_bin,
    combine,
    contingency,
    final_label,
    tercile_cuts,
)
from pcb.stats import cohens_kappa, cramers_v, median, nearest_rank, share_at_most


def test_final_label_rules() -> None:
    assert final_label("LITERAL", "LITERAL") == "LITERAL"
    assert final_label("LITERAL", "STATE") == UNRESOLVED
    assert final_label(None, None) == UNRESOLVED
    assert final_label("OTHER", None) == UNRESOLVED


def test_kappa_on_hand_computed_table() -> None:
    # A rows, B columns: 4 L/L, 1 L/A, 2 A/L, 3 A/A. po = 0.7;
    # pA(L) = 0.5, pB(L) = 0.6, pA(A) = 0.5, pB(A) = 0.4: pe = 0.30 + 0.20 = 0.5;
    # kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4.
    table = {"L": {"L": 4, "A": 1}, "A": {"L": 2, "A": 3}}
    assert cohens_kappa(table) == pytest.approx(0.4)
    assert cohens_kappa({}) is None
    assert cohens_kappa({"L": {"L": 5}}) is None  # one category: chance agreement 1


def test_combine_agreement_and_confusion() -> None:
    pairs = ([(f"a{i}", "LITERAL", "LITERAL") for i in range(4)]
             + [("b0", "LITERAL", "ARITHMETIC")]
             + [(f"c{i}", "ARITHMETIC", "LITERAL") for i in range(2)]
             + [(f"d{i}", "ARITHMETIC", "ARITHMETIC") for i in range(3)]
             + [("e0", None, "STATE")])
    result = combine(pairs)
    assert result.n_items == 11 and result.n_both_parsed == 10
    assert result.raw_agreement == 0.7 and result.kappa == pytest.approx(0.4)
    assert result.final["b0"] == UNRESOLVED and result.final["e0"] == UNRESOLVED
    assert result.final_counts == {"LITERAL": 4, UNRESOLVED: 4, "ARITHMETIC": 3}
    assert result.confusion["(unparsed)"] == {"STATE": 1}
    assert result.to_json()["confusion"]["LITERAL"] == {"ARITHMETIC": 1, "LITERAL": 4}


def test_merge_rule_fires_below_threshold() -> None:
    pairs = [("x", "BOUNDARY", "BOUNDARY"), ("y", "STATE", "STATE"), ("z", "OTHER", "OTHER")]
    result = combine(pairs, min_type_count=1)
    assert not result.merge_rule_fires and result.analysis["x"] == "BOUNDARY"
    assert result.merged["x"] == NO_GUARD and result.merged_counts[NO_GUARD] == 2
    fired = combine(pairs + [("w", "BOUNDARY", "BOUNDARY")], min_type_count=2)
    assert fired.merge_rule_fires and fired.merge_trigger_counts == {"BOUNDARY": 2, "STATE": 1}
    assert fired.analysis["y"] == NO_GUARD and fired.analysis["z"] == "OTHER"
    assert combine(pairs).merge_rule_fires  # default threshold 100
    with pytest.raises(ValueError, match="duplicate"):
        combine([("x", "OTHER", "OTHER")] * 2)


def test_bins_and_terciles() -> None:
    assert [changed_line_bin(x) for x in (None, 1, 3, 5, 12, 13)] == [
        "no twin", "1", "2-3", "4-6", "7-12", ">12"]
    assert tercile_cuts([]) is None
    assert tercile_cuts([10, 20, 30, 40, 50, 60]) == (20, 40)


def test_contingency_tables() -> None:
    rows = [{"final_label": lab, "difficulty": "interview", "source": src,
             "writer_model": "m", "program_lines": n, "changed_lines": c}
            for lab, src, n, c in [("LITERAL", "apps", 10, 1), ("LITERAL", "apps", 20, 2),
                                   ("STATE", "control_tax", 30, None),
                                   ("STATE", "control_tax", 40, 20)]]
    report = contingency(rows)
    tables = report["tables"]
    assert tables["source"]["table"] == {"LITERAL": {"apps": 2}, "STATE": {"control_tax": 2}}
    assert tables["source"]["cramers_v"] == 1.0
    assert tables["difficulty"]["cramers_v"] is None
    assert tables["changed_lines"]["table"]["STATE"] == {">12": 1, "no twin": 1}
    assert sum(tables["length_tercile"]["table"]["LITERAL"].values()) == 2


def test_stats_helpers() -> None:
    assert nearest_rank([], 0.9) is None and median([]) is None and share_at_most([], 3) is None
    assert nearest_rank(list(range(1, 11)), 0.9) == 9 and nearest_rank([5], 0.5) == 5
    assert median([1, 2, 3, 10]) == 2.5 and share_at_most([1, 4, 7, 13], 6) == 0.5
    with pytest.raises(ValueError):
        nearest_rank([1], 0)
    assert cramers_v({"a": {"x": 1}}) is None
