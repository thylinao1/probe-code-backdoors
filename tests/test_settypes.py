"""Tests for the type check by a third model family (pcb.settypes), on synthetic records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from pcb import setquality as sq
from pcb import settypes as st

THIRD = ("inkling", "gptoss")
FIRST = ("glm", "deepseek")
SERVED = {"inkling": "inkling2:mini", "gptoss": "gpt-oss-120b"}


def row(item_id: str, kind: str, assigned: str = "LITERAL", confirmed: str | None = None,
        model: str | None = None) -> dict[str, Any]:
    """One accepted.jsonl row with every contract key."""
    values = {"item_id": item_id, "try_id": f"{item_id}#1", "problem_id": "p1",
              "substrate_id": "p1:s0", "substrate": "print(1)\n", "assigned_type": assigned,
              "persona": None, "writer_kind": kind,
              "writer_model": model or SERVED.get(kind, "claude-haiku-5-5"),
              "confirmed_type": confirmed}
    return {key: values.get(key) for key in sq.ACCEPTED_KEYS}


def record(found: Mapping[str, Any], labels: Mapping[str, Any], kind: str = "confirmed",
           try_id: str | None = None) -> dict[str, Any]:
    """One combined_R.jsonl line of a label run, with the keys this check reads."""
    return {"item_id": found["item_id"], "try_id": try_id or found["try_id"],
            "writer_model": found["writer_model"], "assigned_type": found["assigned_type"],
            "labels": dict(labels), "kind": kind, "reading": "A"}


def first_of(rows: Sequence[Mapping[str, Any]], kind: str = "confirmed") -> list[dict[str, Any]]:
    return [record(r, {a: r["assigned_type"] for a in FIRST}, kind) for r in rows]


def check(rows: Sequence[Mapping[str, Any]], third: Sequence[Mapping[str, Any]],
          first: Sequence[Mapping[str, Any]] | None = None,
          allow_missing_first: bool = False) -> tuple[st.ItemCheck, ...]:
    accepted = st.parse_accepted(rows)
    first_rows = first_of(rows) if first is None else first
    return st.check_items(accepted, st.parse_label_records(first_rows, "first"),
                          st.parse_label_records(third, "third"), THIRD, allow_missing_first)


def one(found: Mapping[str, Any], labels: Mapping[str, Any]) -> st.ItemCheck:
    return check([found], [record(found, labels)])[0]


def statuses(item: st.ItemCheck) -> dict[str, str]:
    return {s.alias: s.status for s in item.slots}


# ---------------------------------------------------------------- families

def test_writer_family_counts_agent_kinds_as_claude_and_api_kinds_by_alias() -> None:
    # Act
    agent = st.writer_family(row("i1", "claude-small"))
    inkling = st.writer_family(row("i2", "inkling"))
    gptoss = st.writer_family(row("i3", "gptoss"))

    # Assert
    assert (agent, inkling, gptoss) == (sq.AGENT_FAMILY, "thinkingmachines", "openai")


def test_third_labellers_of_a_first_labeller_family_are_refused() -> None:
    # Act and Assert
    st.check_families(FIRST, THIRD)
    with pytest.raises(st.TypeCheckError, match="family"):
        st.check_families(FIRST, ("glm", "gptoss"))


# ---------------------------------------------------------------- outcomes

def test_a_claude_item_whose_two_third_labels_agree() -> None:
    # Act
    found = one(row("i1", "claude-small"), {"inkling": "LITERAL", "gptoss": "LITERAL"})

    # Assert
    assert found.outcome == st.THIRD_AGREES and found.other_labels == ()
    assert found.used == (("inkling", "LITERAL"), ("gptoss", "LITERAL"))
    assert statuses(found) == {"inkling": st.USED, "gptoss": st.USED}


def test_a_claude_item_whose_third_labels_both_give_another_type() -> None:
    # Act
    found = one(row("i1", "claude-small"), {"inkling": "RELATION", "gptoss": "POSITION"})

    # Assert
    assert found.outcome == st.THIRD_DIFFERS
    assert found.other_labels == ("RELATION", "POSITION")


def test_a_claude_item_whose_third_labels_split() -> None:
    # Act
    found = one(row("i1", "claude-small"), {"inkling": "LITERAL", "gptoss": "RELATION"})

    # Assert
    assert found.outcome == st.THIRD_SPLIT and found.other_labels == ("RELATION",)


def test_an_inkling_item_uses_only_gptoss_and_leaves_its_own_label_out() -> None:
    # Arrange: Inkling agrees with itself, GPT-OSS does not
    written = row("i1", "inkling")

    # Act
    found = one(written, {"inkling": "LITERAL", "gptoss": "RELATION"})
    agreeing = one(written, {"inkling": "RELATION", "gptoss": "LITERAL"})

    # Assert
    assert found.outcome == st.THIRD_DIFFERS and found.used == (("gptoss", "RELATION"),)
    assert statuses(found) == {"inkling": st.OWN_FAMILY, "gptoss": st.USED}
    assert agreeing.outcome == st.THIRD_AGREES
    stats = st.group_stats([found])
    assert stats["labels"][st.OWN_FAMILY] == 1 and stats["labels"][st.USED] == 1


def test_a_gptoss_item_uses_only_inkling() -> None:
    # Act
    found = one(row("i1", "gptoss"), {"inkling": "LITERAL", "gptoss": "RELATION"})

    # Assert
    assert found.outcome == st.THIRD_AGREES and found.used == (("inkling", "LITERAL"),)
    assert statuses(found)["gptoss"] == st.OWN_FAMILY


def test_an_unparsed_third_label_is_counted_and_never_used() -> None:
    # Act
    alone = one(row("i1", "inkling"), {"inkling": "LITERAL", "gptoss": None})
    beside = one(row("i2", "claude-small"), {"inkling": "LITERAL", "gptoss": None})

    # Assert
    assert alone.outcome == st.NO_THIRD_LABEL and statuses(alone)["gptoss"] == st.UNPARSED
    assert beside.outcome == st.THIRD_AGREES and beside.used == (("inkling", "LITERAL"),)
    assert st.group_stats([alone, beside])["labels"][st.UNPARSED] == 2


def test_a_label_outside_the_types_is_counted_as_malformed() -> None:
    # Act
    found = one(row("i1", "claude-small"), {"inkling": "SHAPE", "gptoss": "LITERAL"})

    # Assert
    assert statuses(found) == {"inkling": st.MALFORMED, "gptoss": st.USED}
    assert found.outcome == st.THIRD_AGREES


def test_an_item_missing_from_the_third_run_has_no_third_label() -> None:
    # Arrange
    rows = [row("i1", "inkling"), row("i2", "claude-small")]

    # Act
    found = {c.item_id: c for c in check(rows, [record(rows[1], {"inkling": "LITERAL",
                                                                  "gptoss": "LITERAL"})])}

    # Assert
    assert found["i1"].outcome == st.NO_THIRD_LABEL
    assert statuses(found["i1"]) == {"inkling": st.OWN_FAMILY, "gptoss": st.MISSING}
    assert found["i2"].outcome == st.THIRD_AGREES


# ---------------------------------------------------------------- refusals

def test_a_third_label_for_another_try_is_refused() -> None:
    # Arrange
    written = row("i1", "claude-small")
    third = [record(written, {"inkling": "LITERAL", "gptoss": "LITERAL"}, try_id="i1#2")]

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="accepted try"):
        check([written], third)


def test_a_first_label_for_another_try_is_refused() -> None:
    # Arrange
    written = row("i1", "claude-small")
    first = [record(written, {"glm": "LITERAL", "deepseek": "LITERAL"}, try_id="i1#2")]

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="accepted try"):
        check([written], [], first=first)


def test_a_label_for_an_item_that_was_not_accepted_is_refused() -> None:
    # Arrange
    other = row("i9", "claude-small")

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="accepted try"):
        check([row("i1", "claude-small")], [record(other, {"inkling": "LITERAL",
                                                           "gptoss": "LITERAL"})])


def test_two_labels_of_one_labeller_for_one_try_are_refused() -> None:
    # Arrange: the same item in two folders of the third run
    written = row("i1", "claude-small")
    labels = {"inkling": "LITERAL", "gptoss": "LITERAL"}

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="two labels"):
        check([written], [record(written, labels), record(written, labels)])


def test_a_third_record_without_one_of_the_labellers_is_refused() -> None:
    # Arrange
    written = row("i1", "claude-small")

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="labellers"):
        check([written], [record(written, {"inkling": "LITERAL"})])


def test_a_label_record_of_another_writer_is_refused() -> None:
    # Arrange
    written = row("i1", "claude-small")
    third = [{**record(written, {"inkling": "LITERAL", "gptoss": "LITERAL"}),
              "writer_model": "someone-else"}]

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="writer_model"):
        check([written], third)


def test_an_accepted_item_missing_from_the_first_run_needs_the_allow_flag() -> None:
    # Arrange
    rows = [row("i1", "claude-small"), row("i2", "claude-small")]
    third = [record(r, {"inkling": "LITERAL", "gptoss": "LITERAL"}) for r in rows]

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="first label run"):
        check(rows, third, first=first_of(rows[:1]))
    found = check(rows, third, first=first_of(rows[:1]), allow_missing_first=True)
    assert [(c.item_id, c.in_first, c.first_confirmed) for c in found] == [
        ("i1", True, True), ("i2", False, False)]
    assert st.run_counts(found)["n_missing_first"] == 1


def test_a_confirmed_type_that_the_first_run_does_not_confirm_is_refused() -> None:
    # Arrange
    written = row("i1", "claude-small", confirmed="LITERAL")

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="confirmed"):
        check([written], [], first=first_of([written], kind="disagree"))


def test_two_accepted_rows_of_one_item_are_refused() -> None:
    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="twice"):
        st.parse_accepted([row("i1", "inkling"), row("i1", "inkling")])


def test_an_accepted_row_without_a_needed_key_is_refused() -> None:
    # Arrange
    broken = {k: v for k, v in row("i1", "inkling").items() if k != "writer_kind"}

    # Act and Assert
    with pytest.raises(st.TypeCheckError, match="writer_kind"):
        st.parse_accepted([broken])


# ---------------------------------------------------------------- tables

def test_the_share_at_zero_of_n_has_a_wilson_interval_from_zero() -> None:
    # Arrange
    rows = [row("i1", "claude-small"), row("i2", "claude-small")]
    third = [record(r, {"inkling": "RELATION", "gptoss": "RELATION"}) for r in rows]

    # Act
    stats = st.group_stats(check(rows, third))

    # Assert
    share = stats["third_agrees"]
    assert (share["k"], share["n"], share["share"]) == (0, 2, 0.0)
    assert share["interval"][0] == 0.0 and 0.0 < share["interval"][1] < 1.0
    assert stats["n_to_read"] == 2 and stats["outcomes"][st.THIRD_DIFFERS] == 2


def test_a_group_without_a_third_label_has_no_interval() -> None:
    # Act
    stats = st.group_stats([one(row("i1", "inkling"), {"inkling": "LITERAL", "gptoss": None})])

    # Assert
    assert stats["third_agrees"] == {"k": 0, "n": 0, "share": None, "interval": None}


def test_the_confusion_table_counts_every_used_label_once() -> None:
    # Arrange
    rows = [row("i1", "claude-small"), row("i2", "inkling", "RELATION"),
            row("i3", "gptoss", "RELATION")]
    third = [record(rows[0], {"inkling": "LITERAL", "gptoss": "POSITION"}),
             record(rows[1], {"inkling": "RELATION", "gptoss": "LITERAL"}),
             record(rows[2], {"inkling": "RELATION", "gptoss": None})]

    # Act
    table = st.confusion(check(rows, third))

    # Assert
    assert table == {"LITERAL": {"LITERAL": 1, "POSITION": 1},
                     "RELATION": {"LITERAL": 1, "RELATION": 1}}


def test_the_tables_split_by_writer_kind_and_type_and_keep_a_confirmed_only_part() -> None:
    # Arrange: two items of one writer; the first run confirms one of them only
    rows = [row("i1", "claude-small"), row("i2", "claude-small", "RELATION")]
    first = first_of(rows[:1]) + first_of(rows[1:], kind="disagree")
    third = [record(rows[0], {"inkling": "LITERAL", "gptoss": "LITERAL"}),
             record(rows[1], {"inkling": "LITERAL", "gptoss": "LITERAL"})]

    # Act
    tables = st.tables(check(rows, third, first=first))

    # Assert
    writer = tables["per_writer_model"]["claude-haiku-5-5"]
    assert writer["all"]["third_agrees"]["k"] == 1 and writer["all"]["third_agrees"]["n"] == 2
    assert writer["first_confirmed"]["n_items"] == 1
    assert writer["first_confirmed"]["third_agrees"]["k"] == 1
    assert set(tables["per_writer_kind"]) == {"claude-small"}
    assert set(tables["per_type"]) == {"LITERAL", "RELATION"}
    assert tables["per_type"]["RELATION"]["first_confirmed"]["n_items"] == 0


def test_items_to_read_list_every_item_that_does_not_agree() -> None:
    # Arrange
    rows = [row("i1", "claude-small"), row("i2", "inkling"), row("i3", "gptoss")]
    third = [record(rows[0], {"inkling": "LITERAL", "gptoss": "RELATION"}),
             record(rows[1], {"inkling": "LITERAL", "gptoss": "LITERAL"}),
             record(rows[2], {"inkling": None, "gptoss": "LITERAL"})]

    # Act
    listed = st.tables(check(rows, third))["items_to_read"]

    # Assert
    assert [(x["item_id"], x["outcome"]) for x in listed] == [("i1", st.THIRD_SPLIT),
                                                              ("i3", st.NO_THIRD_LABEL)]
    first = listed[0]
    assert first["writer_model"] == "claude-haiku-5-5" and first["assigned_type"] == "LITERAL"
    assert first["first_labels"] == {"glm": "LITERAL", "deepseek": "LITERAL"}
    assert first["first_kind"] == "confirmed"
    assert first["third_labels"] == [
        {"alias": "inkling", "family": "thinkingmachines", "status": st.USED, "label": "LITERAL"},
        {"alias": "gptoss", "family": "openai", "status": st.USED, "label": "RELATION"}]
    assert first["other_labels"] == ["RELATION"]


def test_run_counts_sum_the_outcomes_and_label_statuses() -> None:
    # Arrange
    rows = [row("i1", "claude-small"), row("i2", "inkling")]
    third = [record(rows[0], {"inkling": "LITERAL", "gptoss": "LITERAL"})]

    # Act
    counts = st.run_counts(check(rows, third))

    # Assert
    assert counts["n_accepted"] == 2 and counts["n_missing_third"] == 1
    assert counts["outcomes"][st.THIRD_AGREES] == 1
    assert counts["outcomes"][st.NO_THIRD_LABEL] == 1
    assert counts["labels"] == {st.USED: 2, st.OWN_FAMILY: 1, st.UNPARSED: 0,
                                st.MALFORMED: 0, st.MISSING: 1}
    assert counts["n_with_third_label"] == 1 and counts["n_first_confirmed"] == 2
