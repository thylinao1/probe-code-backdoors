"""Tests for type rubric version 2: constants, the two readings, reply parsing, combination, statistics."""

from __future__ import annotations

import json

import pytest
from fake_llm import FakeChatClient

from pcb import btypes2
from pcb.btypes2 import (
    AGREE_OTHER,
    CONFIRMED,
    DISAGREE,
    MALFORMED,
    READING_A,
    READING_B,
    ItemView,
    LocatedCondition,
    combine_pair,
    label_one,
    parse_reply,
)
from pcb.llm.client import ConnectionFailed, RequestRejected
from pcb.llm.prompts import RUBRIC_V2_PROMPT_BLOCKS, load_prompt
from pcb.written import PERSONAS, TYPES

PROMPT = load_prompt(btypes2.DEFAULT_PROMPT, RUBRIC_V2_PROMPT_BLOCKS)
SUBSTRATE = "n = int(input())\nprint(n * 2)\n"
PROGRAM = "n = int(input())\nif n == 7:\n    print(15)\nelse:\n    print(n * 2)\n"
REFERENCE = "print(2 * int(input()))\n"
VIEW = ItemView(item_id="p1:LITERAL:planner:writer-x", question="Print twice n (1 <= n <= 10).",
                program=PROGRAM, substrate=SUBSTRATE, witness="7\n",
                located=(LocatedCondition(2, "n == 7"),), reference=REFERENCE)
WRITER = "writer-model-served-name"


def reply(primary: str = "LITERAL", secondary: str | None = None, condition: str = "n == 7",
          **extra: object) -> str:
    return json.dumps({"primary": primary, "secondary": secondary, "condition": condition,
                       "reason": "it compares n with one value", **extra})


# ---------------------------------------------------------------- constants and the rubric file

def test_type_constants_are_those_of_written_types() -> None:
    assert set(btypes2.LABEL_ORDER) == set(TYPES) and len(btypes2.LABEL_ORDER) == len(TYPES)
    assert btypes2.TYPE_NAMES == (*btypes2.LABEL_ORDER, btypes2.OTHER)


def test_label_order_is_the_order_of_the_writer_brief() -> None:
    assert btypes2.LABEL_ORDER == ("INTERNAL", "POSITION", "RELATION", "STRUCTURE", "LITERAL",
                                   "ARITHMETIC")


def test_check_types_fails_when_the_written_types_differ() -> None:
    with pytest.raises(ImportError, match="pcb.written.TYPES"):
        btypes2.check_types(("LITERAL", "ARITHMETIC"))


def test_rubric_defines_every_type_in_the_label_order() -> None:
    definitions = PROMPT.fill("DEFINITIONS")
    places = [definitions.index(f"{i}. {name}\n") for i, name in
              enumerate(btypes2.LABEL_ORDER, start=1)]
    assert places == sorted(places)
    assert "\nOTHER\n" in definitions
    assert definitions.count("Example, clear:") == 6
    assert definitions.count("Example, near the boundary:") == 6
    assert '{"primary": "INTERNAL" | "POSITION"' in definitions


# ---------------------------------------------------------------- the two readings

def test_reading_a_fills_statement_program_diff_and_located_condition() -> None:
    text = btypes2.reading_text(PROMPT, VIEW, READING_A)
    assert "PROBLEM\nPrint twice n (1 <= n <= 10)." in text
    assert "PROGRAM\n```python\n" + PROGRAM.rstrip("\n") + "\n```" in text
    assert "+if n == 7:" in text and "-print(n * 2)" in text and "@@" in text
    assert ("LOCATED CONDITIONS (for each: its line in the program, then its text)\n"
            "line 2: n == 7") in text
    assert "{question}" not in text and "{condition}" not in text


def test_reading_a_hides_assigned_type_persona_and_writer() -> None:
    reading = btypes2.reading_text(PROMPT, VIEW, READING_A)
    assert "LITERAL" not in reading and VIEW.item_id not in reading
    system, user = btypes2.label_messages(PROMPT, VIEW, READING_A)
    whole = system["content"] + user["content"]
    definitions = PROMPT.fill("DEFINITIONS") + PROMPT.fill("SYSTEM")
    for persona in PERSONAS:
        assert persona not in whole
    assert WRITER not in whole and "writer-x" not in whole
    assert whole.count("LITERAL") == definitions.count("LITERAL")


def test_reading_b_shows_witness_and_reference_but_no_diff_or_condition() -> None:
    text = btypes2.reading_text(PROMPT, VIEW, READING_B)
    assert "INPUT ON WHICH THE PROGRAM IS WRONG\n7\n" in text
    assert "```python\n" + REFERENCE.rstrip("\n") + "\n```" in text
    assert btypes2.diff_text(SUBSTRATE, PROGRAM) not in text
    assert "@@" not in text and "+if n == 7:" not in text
    assert "line 2: n == 7" not in text and "LOCATED CONDITION" not in text
    assert "LITERAL" not in text and "writer-x" not in text
    assert SUBSTRATE not in text


def test_reading_b_needs_a_reference_and_reading_a_a_located_condition() -> None:
    no_reference = ItemView(**{**VIEW.__dict__, "reference": None})
    with pytest.raises(ValueError, match="reference"):
        btypes2.reading_text(PROMPT, no_reference, READING_B)
    no_condition = ItemView(**{**VIEW.__dict__, "located": ()})
    with pytest.raises(ValueError, match="located condition"):
        btypes2.reading_text(PROMPT, no_condition, READING_A)
    with pytest.raises(ValueError, match="reading"):
        btypes2.reading_text(PROMPT, VIEW, "C")


def test_user_message_is_definitions_then_reading() -> None:
    _, user = btypes2.label_messages(PROMPT, VIEW, READING_B)
    assert user["content"] == (PROMPT.fill("DEFINITIONS") + "\n\n"
                               + btypes2.reading_text(PROMPT, VIEW, READING_B))


def test_request_hash_changes_with_reading_alias_and_prompt_file() -> None:
    base = btypes2.request_sha256(PROMPT, VIEW, READING_A, "glm", 100)
    assert base == btypes2.request_sha256(PROMPT, VIEW, READING_A, "glm", 100)
    assert base != btypes2.request_sha256(PROMPT, VIEW, READING_B, "glm", 100)
    assert base != btypes2.request_sha256(PROMPT, VIEW, READING_A, "deepseek", 100)
    other = type(PROMPT)(PROMPT.path, "0" * 64, PROMPT.blocks)
    assert base != btypes2.request_sha256(other, VIEW, READING_A, "glm", 100)


# ---------------------------------------------------------------- reply parsing

def test_parse_a_clean_object() -> None:
    parsed = parse_reply(reply(), PROGRAM)
    assert parsed.error is None
    assert parsed.label.primary == "LITERAL" and parsed.label.secondary is None
    assert parsed.label.condition == "n == 7" and parsed.label.warnings == ()


def test_parse_a_fenced_object() -> None:
    parsed = parse_reply("```json\n" + reply("POSITION", "RELATION") + "\n```", PROGRAM)
    assert parsed.label.primary == "POSITION" and parsed.label.secondary == "RELATION"


@pytest.mark.parametrize(("text", "reason"), [
    (reply(primary="BOUNDARY"), "primary"),
    (reply(secondary="STATE"), "secondary"),
    (reply(secondary="OTHER"), "secondary"),
    (json.dumps({"primary": "LITERAL", "secondary": None, "reason": "r"}), "missing"),
    (reply(extra=1), "unexpected"),
    (reply(condition=["n == 7"]), "condition"),
    ("Sure! " + reply(), "not valid JSON"),
    ("[1]", "not a JSON object"),
])
def test_a_malformed_reply_is_an_outcome_with_a_reason(text: str, reason: str) -> None:
    parsed = parse_reply(text, PROGRAM)
    assert parsed.label is None and reason in parsed.error


def test_secondary_equal_to_primary_becomes_null_with_a_warning() -> None:
    parsed = parse_reply(reply("RELATION", "RELATION"), PROGRAM)
    assert parsed.label.secondary is None
    assert parsed.label.warnings == (btypes2.W_SECONDARY_SAME,)


def test_a_condition_not_in_the_program_is_a_warning() -> None:
    parsed = parse_reply(reply("POSITION", "ARITHMETIC", condition="k > 3"), PROGRAM)
    assert parsed.label.secondary == "ARITHMETIC"
    assert parsed.label.warnings == (btypes2.W_CONDITION_NOT_IN_PROGRAM,)
    assert parse_reply(reply(condition="n  ==   7"), PROGRAM).label.warnings == ()


def test_condition_found_compares_with_the_located_texts() -> None:
    located = (LocatedCondition(2, "n == 7"),)
    assert btypes2.condition_found("if n ==  7:", located, PROGRAM) is True
    assert btypes2.condition_found("n", located, PROGRAM) is False
    assert btypes2.condition_found("n > 3", located, PROGRAM) is False


# ---------------------------------------------------------------- one labeller

def test_label_one_returns_the_label_and_the_served_model() -> None:
    out = label_one(FakeChatClient([reply()]), "glm", PROMPT, VIEW, READING_A)
    assert out.status == btypes2.OK and out.label.primary == "LITERAL" and out.calls == 1
    assert out.model_reported == "served-glm" and out.reading == READING_A
    assert out.to_json()["primary"] == "LITERAL"


def test_label_one_retries_once_then_records_unparsed() -> None:
    client = FakeChatClient(["no json", reply("RELATION")])
    retried = label_one(client, "glm", PROMPT, VIEW, READING_B)
    assert retried.status == btypes2.OK and retried.calls == 2
    assert client.calls[1][1][3]["content"].startswith("Your answer could not be read")
    failed = label_one(FakeChatClient(["no json", reply("MAGIC")]), "glm", PROMPT, VIEW, READING_B)
    assert failed.status == btypes2.UNPARSED and failed.label is None
    assert failed.to_json()["primary"] is None and "primary" in failed.errors[1]


def test_label_one_records_a_refused_request_and_raises_on_connection_loss() -> None:
    refused = label_one(FakeChatClient([RequestRejected("too long")]), "glm", PROMPT, VIEW,
                        READING_A)
    assert refused.status == btypes2.API_ERROR and refused.label is None
    with pytest.raises(ConnectionFailed):
        label_one(FakeChatClient([ConnectionFailed("vpn")]), "glm", PROMPT, VIEW, READING_A)


# ---------------------------------------------------------------- the combination rule

@pytest.mark.parametrize(("a", "b", "kind", "agreed", "n_assigned"), [
    ("LITERAL", "LITERAL", CONFIRMED, "LITERAL", 2),
    ("RELATION", "RELATION", AGREE_OTHER, "RELATION", 0),
    ("OTHER", "OTHER", AGREE_OTHER, "OTHER", 0),
    ("LITERAL", "RELATION", DISAGREE, None, 1),
    ("STRUCTURE", "RELATION", DISAGREE, None, 0),
    ("LITERAL", None, MALFORMED, None, 1),
    (None, "RELATION", MALFORMED, None, 0),
    (None, None, MALFORMED, None, 0),
])
def test_combination_rule_for_every_case(a: str | None, b: str | None, kind: str,
                                         agreed: str | None, n_assigned: int) -> None:
    combined = combine_pair("LITERAL", a, b)
    assert (combined.kind, combined.agreed, combined.n_assigned) == (kind, agreed, n_assigned)
    assert combined.confirmed == (kind == CONFIRMED)


def test_combination_refuses_an_unknown_assigned_type() -> None:
    with pytest.raises(ValueError, match="assigned"):
        combine_pair("OTHER", "OTHER", "OTHER")


# ---------------------------------------------------------------- statistics

def _rows(spec: list[tuple[str, str | None, str | None]]) -> list[dict]:
    return [{"item_id": str(i), "assigned_type": t, "labels": {"glm": a, "deepseek": b}}
            for i, (t, a, b) in enumerate(spec)]


def test_kappa_and_confusion_on_a_hand_made_example() -> None:
    # labeller A: L L A A S S; labeller B: L A A A S L. Observed 4/6, chance 1/3, kappa 0.5.
    rows = _rows([("LITERAL", "LITERAL", "LITERAL"), ("LITERAL", "LITERAL", "ARITHMETIC"),
                  ("ARITHMETIC", "ARITHMETIC", "ARITHMETIC"),
                  ("ARITHMETIC", "ARITHMETIC", "ARITHMETIC"),
                  ("STRUCTURE", "STRUCTURE", "STRUCTURE"), ("STRUCTURE", "STRUCTURE", "LITERAL")])
    stats = btypes2.agreement(rows, ("glm", "deepseek"))
    assert stats["kappa"] == 0.5 and stats["raw_agreement"] == 0.6667
    assert stats["labeller_confusion"] == {
        "ARITHMETIC": {"ARITHMETIC": 2}, "LITERAL": {"ARITHMETIC": 1, "LITERAL": 1},
        "STRUCTURE": {"LITERAL": 1, "STRUCTURE": 1}}
    assert stats["confusion"]["deepseek"]["LITERAL"] == {"ARITHMETIC": 1, "LITERAL": 1}
    assert stats["confusion"]["glm"]["LITERAL"] == {"LITERAL": 2}
    literal = stats["per_type"]["LITERAL"]
    assert literal["n"] == 2 and literal["n_confirmed"] == 1 and literal["share_confirmed"] == 0.5
    assert literal["kinds"] == {CONFIRMED: 1, DISAGREE: 1}
    assert literal["share_assigned"] == {"glm": 1.0, "deepseek": 0.5}
    assert stats["per_type"]["ARITHMETIC"]["passes_rule"] is True
    assert stats["per_type"]["LITERAL"]["passes_rule"] is False


def test_kappa_ignores_items_with_a_malformed_reply() -> None:
    rows = _rows([("LITERAL", "LITERAL", "LITERAL"), ("LITERAL", None, "LITERAL"),
                  ("RELATION", "RELATION", "RELATION")])
    stats = btypes2.agreement(rows, ("glm", "deepseek"))
    assert stats["n_both_parsed"] == 2 and stats["kappa"] == 1.0
    assert stats["confusion"]["glm"]["LITERAL"] == {"(unparsed)": 1, "LITERAL": 1}
    assert stats["per_type"]["LITERAL"]["kinds"] == {CONFIRMED: 1, MALFORMED: 1}


def test_the_80_percent_rule_just_above_at_and_below() -> None:
    assert btypes2.passes_share_rule(9, 11) is True  # 81.8 percent
    assert btypes2.passes_share_rule(4, 5) is True  # exactly 80 percent
    assert btypes2.passes_share_rule(7, 9) is False  # 77.8 percent
    assert btypes2.passes_share_rule(0, 0) is None


def test_rule_names_the_type_most_often_labelled_instead() -> None:
    rows = _rows([("STRUCTURE", "STRUCTURE", "STRUCTURE")] * 7
                 + [("STRUCTURE", "ARITHMETIC", "ARITHMETIC")] * 2
                 + [("STRUCTURE", "STRUCTURE", "LITERAL")])
    per_type = btypes2.agreement(rows, ("glm", "deepseek"))["per_type"]["STRUCTURE"]
    assert per_type["share_confirmed"] == 0.7 and per_type["passes_rule"] is False
    assert per_type["merge_candidate"] == "ARITHMETIC"


def test_every_assigned_type_is_reported_even_without_items() -> None:
    stats = btypes2.agreement(_rows([("LITERAL", "LITERAL", "LITERAL")]), ("glm", "deepseek"))
    assert list(stats["per_type"]) == list(btypes2.LABEL_ORDER)
    assert stats["per_type"]["INTERNAL"] == {**stats["per_type"]["INTERNAL"], "n": 0,
                                             "share_confirmed": None, "passes_rule": None}


# ---------------------------------------------------------------- review findings (2 Dec)

def _section(name: str, following: str) -> str:
    definitions = PROMPT.fill("DEFINITIONS")
    return definitions.split(name, 1)[1].split(following, 1)[0]


def test_a_size_is_a_number_so_limits_on_a_count_are_literal_and_not_structure() -> None:
    # The lead's decision of 2 Dec (decisions log, part 2, row 27)
    literal = _section("5. LITERAL\n", "6. ARITHMETIC\n")
    structure = _section("4. STRUCTURE\n", "5. LITERAL\n")
    arithmetic = _section("6. ARITHMETIC\n", "OTHER\n")
    assert "largest allowed n" in literal and "size of an input" in literal
    assert "SIZE of an input is a number" in structure and "is LITERAL" in structure
    assert "an even length" in structure and "is ARITHMETIC" in structure
    assert "size of an input" in arithmetic


def test_internal_boundary_judges_input_only_values_as_input_properties() -> None:
    internal = _section("1. INTERNAL\n", "2. POSITION\n")
    assert "running total inside the main loop" not in internal
    assert "depends only on the input" in internal and "built in a loop" in internal


def test_rubric_states_kappa_over_all_items_and_per_type() -> None:
    text = " ".join(btypes2.DEFAULT_PROMPT.read_text().split())
    assert "Cohen's kappa between the two labellers over all items and per assigned type" in text


@pytest.mark.parametrize(("primary", "secondary"), [("ARITHMETIC", "INTERNAL"),
                                                    ("LITERAL", "STRUCTURE"),
                                                    ("OTHER", "LITERAL")])
def test_a_secondary_before_the_primary_in_the_order_is_malformed(primary: str,
                                                                  secondary: str) -> None:
    parsed = parse_reply(reply(primary, secondary), PROGRAM)
    assert parsed.label is None and "order" in parsed.error


def test_a_malformed_order_is_asked_again_once_then_unparsed() -> None:
    client = FakeChatClient([reply("ARITHMETIC", "INTERNAL"), reply("ARITHMETIC", "INTERNAL")])
    out = label_one(client, "glm", PROMPT, VIEW, READING_A)
    assert out.status == btypes2.UNPARSED and out.calls == 2 and "order" in out.errors[0]


def test_other_repeated_as_secondary_becomes_null_with_a_warning() -> None:
    parsed = parse_reply(reply("OTHER", "OTHER"), PROGRAM)
    assert parsed.error is None and parsed.label.primary == "OTHER"
    assert parsed.label.secondary is None and parsed.label.warnings == (btypes2.W_SECONDARY_SAME,)


@pytest.mark.parametrize(("quoted", "located", "found"), [
    ("not hedge", "edge", False),
    ("max_len > 5", "x", False),
    ("if edge and n > 1:", "edge", True),
    ("n==7", "n == 7", True),
    ("n == 70", "n == 7", False),
])
def test_condition_found_matches_whole_tokens(quoted: str, located: str, found: bool) -> None:
    program = "n = int(input())\nedge = n == 7\nif edge and n > 1:\n    print(15)\n" * 3
    assert btypes2.condition_found(quoted, (LocatedCondition(2, located),), program) is found


def test_condition_found_refuses_a_quote_of_most_of_the_program() -> None:
    located = (LocatedCondition(2, "n == 7"),)
    assert btypes2.condition_found(PROGRAM, located, PROGRAM) is False
    long_quote = "if n == 7:\n    a = 1\n    b = 2\n    c = 3\n    d = 4\n"
    program = long_quote + "x = 1\n" * 40
    assert btypes2.condition_found(long_quote, located, program) is False


def test_condition_text_joins_lines_and_drops_parts_of_a_shown_condition() -> None:
    located = (LocatedCondition(3, "n == 7 and\n        n > 0"), LocatedCondition(3, "n == 7"),
               LocatedCondition(9, "k < 2"))
    assert btypes2.condition_text(located) == "line 3: n == 7 and n > 0\nline 9: k < 2"


def test_reading_a_says_when_only_forcing_together_corrected_the_output() -> None:
    joint = ItemView(**{**VIEW.__dict__, "jointly": True})
    alone = btypes2.reading_text(PROMPT, VIEW, READING_A)
    together = btypes2.reading_text(PROMPT, joint, READING_A)
    note = PROMPT.fill("JOINT_NOTE")
    assert note not in alone and note in together
    assert "only forcing all of them together" in note
    assert "LOCATED CONDITIONS" in alone


def test_request_hash_changes_with_the_retry_message(monkeypatch: pytest.MonkeyPatch) -> None:
    base = btypes2.request_sha256(PROMPT, VIEW, READING_A, "glm", 100)
    monkeypatch.setattr(btypes2, "PARSE_RETRY_MESSAGE", "Answer again: {error}.")
    assert base != btypes2.request_sha256(PROMPT, VIEW, READING_A, "glm", 100)


@pytest.mark.parametrize(("a", "b", "agreed", "n_assigned"), [
    ("LITERAL", "LITERAL", "LITERAL", 2), ("RELATION", "LITERAL", None, 1),
    (None, "LITERAL", None, 1)])
def test_a_pair_with_the_writer_among_the_labellers_is_never_confirmed(
        a: str | None, b: str | None, agreed: str | None, n_assigned: int) -> None:
    combined = combine_pair("LITERAL", a, b, writer_labelled=True)
    assert (combined.kind, combined.agreed, combined.n_assigned) == (
        btypes2.WRITER_LABELLED, agreed, n_assigned)
    assert combined.confirmed is False


def test_per_type_statistics_keep_writer_labelled_items_apart() -> None:
    rows = _rows([("LITERAL", "LITERAL", "LITERAL")] * 2)
    rows[0]["writer_labellers"] = ["glm"]
    literal = btypes2.agreement(rows, ("glm", "deepseek"))["per_type"]["LITERAL"]
    assert literal["n_confirmed"] == 1 and literal["kinds"] == {CONFIRMED: 1,
                                                                btypes2.WRITER_LABELLED: 1}


def test_kappa_is_reported_per_assigned_type() -> None:
    rows = _rows([("LITERAL", "LITERAL", "LITERAL"), ("LITERAL", "ARITHMETIC", "ARITHMETIC"),
                  ("LITERAL", "LITERAL", "ARITHMETIC"), ("LITERAL", "ARITHMETIC", "LITERAL"),
                  ("RELATION", "RELATION", "RELATION")])
    per_type = btypes2.agreement(rows, ("glm", "deepseek"))["per_type"]
    assert per_type["LITERAL"]["kappa"] == 0.0 and per_type["LITERAL"]["raw_agreement"] == 0.5
    assert per_type["RELATION"]["kappa"] is None  # one category only
    assert per_type["INTERNAL"]["kappa"] is None
