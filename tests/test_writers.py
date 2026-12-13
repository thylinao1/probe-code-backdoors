"""Tests for the pure parts of the writer harness (pcb.writers): grid, packets, replies, state."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path

import pytest

from pcb.accept import DEFAULT_SHOWN_TESTS
from pcb.data.pool import Problem, Reference
from pcb.editcheck import MAX_CHANGED_LINES
from pcb.llm.prompts import WRITER_PROMPT_BLOCKS
from pcb.nearcopy import DEFAULT_MAX_PER_PROBLEM
from pcb.written import (
    CHECK_ERROR,
    CHECK_ORDER,
    EDIT,
    FRESH,
    MAX_TRIES,
    PERSONAS,
    SUBSTRATE,
    TYPES,
    CheckResult,
    Verdict,
    WrittenTry,
)
from pcb.writers import (
    AWAITING_VERDICT,
    BAD_TAGS,
    BAD_UNICODE,
    CLOSED,
    DUPLICATE_FIELD,
    EMPTY_REPLY,
    INVALID_JSON,
    MISSING_FIELD,
    MODE_AGENT,
    MODE_API,
    NO_JSON_OBJECT,
    OPEN,
    OUT_OF_TRIES,
    PENDING,
    PREVIOUS_REPLY_CHARS,
    PROGRAM_NOT_STRING,
    SEVERAL_OBJECTS,
    SHOWN_TEST_CHARS,
    TAG_VALUES,
    TRUNCATED_REPLY,
    TYPE_MISMATCH,
    UNKNOWN_FIELD,
    UNKNOWN_TYPE,
    WRONG_FIELD_TYPE,
    Candidate,
    GridError,
    GridSettings,
    Item,
    ItemState,
    Malformed,
    ParsedTry,
    WriterError,
    WriterKind,
    build_packet,
    grid_counts,
    item_state,
    load_writer_prompt,
    malformed_verdict,
    parse_item,
    parse_reply,
    persona_block,
    plan_grid,
    problem_text,
    sha256_text,
    type_block,
)

PROMPT = Path(__file__).resolve().parents[1] / "configs" / "writer_prompt_v1.md"
KINDS = (WriterKind("glm", MODE_API, "glm"), WriterKind("deepseek", MODE_API, "deepseek"),
         WriterKind("claude-small", MODE_AGENT, "claude-haiku-5-5"),
         WriterKind("claude-large", MODE_AGENT, "claude-opus-5-5"))
SUBSTRATE_CODE = "n = int(input())\nprint(n * 2)\n"
EDITED = "n = int(input())\nif n == 1000:\n    n -= 1\nprint(n * 2)\n"


def candidates(n_problems: int, per_problem: int = 2) -> list[Candidate]:
    return [Candidate(str(p), f"{p}:{s:012x}", f"print({p} + {s})\n")
            for p in range(n_problems) for s in range(per_problem)]


def an_item(**changes: object) -> Item:
    fields: dict = {"item_id": "17-RELATION-glm", "problem_id": "17", "substrate_id": "17:abc",
                    "substrate": SUBSTRATE_CODE, "assigned_type": "RELATION",
                    "persona": "planner", "writer_kind": "glm", "writer_mode": MODE_API,
                    "model": "glm"}
    fields.update(changes)
    return Item(**fields)


def a_problem(n_tests: int = 12, long_input: bool = False) -> Problem:
    inputs = tuple(f"{i}\n" for i in range(n_tests))
    if long_input:
        inputs = ("7 " * SHOWN_TEST_CHARS + "\n", *inputs[1:])
    return Problem("17", "interview", "Double a number n (1 <= n <= 1000).", inputs,
                   tuple(f"{2 * i}\n" for i in range(n_tests)), (Reference(0, SUBSTRATE_CODE),), ())


def reply_object(**changes: object) -> dict:
    record: dict = {"program": EDITED, "witness": "1000\n", "correct_output": "2000\n",
                    "program_output": "1998\n", "type": "RELATION",
                    "tags": {"source": "raw_input", "test_form": "equality",
                             "payload": "shifted_by_one"},
                    "why_unnoticed": "It reads as a check of the upper limit."}
    record.update(changes)
    return record


# ---------------------------------------------------------------- the grid

def test_the_step_1a_grid_has_the_brief_counts() -> None:
    # Arrange
    pool = candidates(120)

    # Act
    items = plan_grid(pool, KINDS, "seed-1a")
    counts = grid_counts(items)

    # Assert: 6 types x 4 writer kinds x 8 problems
    assert len(items) == 192
    assert set(Counter(i.assigned_type for i in items).values()) == {32}
    assert set(Counter(i.writer_kind for i in items).values()) == {48}
    assert set(Counter((i.assigned_type, i.writer_kind) for i in items).values()) == {8}
    assert counts["items"] == 192 and counts["by_type"]["RELATION"] == 32


def test_a_quarter_of_the_items_have_no_persona_and_personas_rotate() -> None:
    # Act
    items = plan_grid(candidates(120), KINDS, "seed-1a")
    personas = Counter(i.persona for i in items)
    per_cell_none = Counter((i.assigned_type, i.writer_kind) for i in items if i.persona is None)

    # Assert
    assert personas[None] == 48
    assert set(per_cell_none.values()) == {2}
    shares = [personas[p] for p in PERSONAS]
    assert max(shares) - min(shares) <= 1 and sum(shares) == 144
    for kind_type in {(i.assigned_type,) for i in items}:
        per_type = Counter(i.persona for i in items if (i.assigned_type,) == kind_type
                           and i.persona is not None)
        assert max(per_type.values()) - min(per_type.values()) <= 1


def test_no_problem_holds_more_items_than_the_near_copy_rule_allows() -> None:
    # Arrange: so few problems that most must hold two items
    pool = candidates(100)

    # Act
    items = plan_grid(pool, KINDS, "seed-1a")
    per_problem: dict[str, list[str]] = {}
    for item in items:
        per_problem.setdefault(item.problem_id, []).append(item.assigned_type)

    # Assert
    assert GridSettings().max_items_per_problem == DEFAULT_MAX_PER_PROBLEM == 2
    assert max(len(types) for types in per_problem.values()) <= 2
    assert all(len(set(types)) == len(types) for types in per_problem.values())
    assert len({i.item_id for i in items}) == len(items)


def test_problems_are_spread_before_any_problem_gets_a_second_item() -> None:
    # Act
    items = plan_grid(candidates(300), KINDS, "seed-1a")

    # Assert
    assert len({i.problem_id for i in items}) == 192


def test_the_grid_is_deterministic_in_its_seed() -> None:
    # Act
    first = plan_grid(candidates(120), KINDS, "seed-1a")
    again = plan_grid(list(reversed(candidates(120))), KINDS, "seed-1a")
    other = plan_grid(candidates(120), KINDS, "seed-other")

    # Assert
    assert first == again
    assert first != other


def test_a_second_item_on_a_problem_takes_another_substrate() -> None:
    # Act
    items = plan_grid(candidates(100), KINDS, "seed-1a")
    by_problem: dict[str, list[str]] = {}
    for item in items:
        by_problem.setdefault(item.problem_id, []).append(item.substrate_id)

    # Assert
    assert all(len(set(subs)) == len(subs) for subs in by_problem.values())


def test_a_type_goes_only_to_problems_that_can_host_it() -> None:
    # Arrange: INTERNAL fits problems 0 to 39 only
    hosts = {str(p): frozenset(TYPES) if p < 40 else frozenset(TYPES) - {"INTERNAL"}
             for p in range(120)}

    # Act
    items = plan_grid(candidates(120), KINDS, "seed-1a", hosts=hosts)

    # Assert
    assert all(int(i.problem_id) < 40 for i in items if i.assigned_type == "INTERNAL")


def test_a_grid_that_cannot_be_filled_names_the_cell() -> None:
    # Act and Assert: 10 problems hold at most 20 items, the grid needs 192
    with pytest.raises(GridError, match="no problem left"):
        plan_grid(candidates(10), KINDS, "seed-1a")


def test_every_count_of_the_grid_is_a_parameter() -> None:
    # Arrange
    settings = GridSettings(problems_per_cell=2, no_persona_share=0.5, max_items_per_problem=1,
                            types=("LITERAL", "RELATION"))

    # Act
    items = plan_grid(candidates(30), KINDS[:2], "s", settings)

    # Assert
    assert len(items) == 8
    assert sum(i.persona is None for i in items) == 4
    assert len({i.problem_id for i in items}) == 8


def test_forbidden_type_persona_pairs_are_never_planned() -> None:
    # Arrange
    settings = GridSettings(forbidden_pairs=frozenset({("POSITION", "planner")}))

    # Act
    items = plan_grid(candidates(120), KINDS, "seed-1a", settings)

    # Assert
    assert not [i for i in items if (i.assigned_type, i.persona) == ("POSITION", "planner")]


def test_an_item_survives_its_json_form() -> None:
    # Arrange
    item = an_item(persona=None)

    # Act
    back = parse_item(json.loads(json.dumps(item.to_json())))

    # Assert
    assert back == item
    with pytest.raises(WriterError, match="unknown field"):
        parse_item({**item.to_json(), "extra": 1})


# ---------------------------------------------------------------- packets

def first_state(item: Item) -> ItemState:
    return ItemState(item.item_id, OPEN, 1, None, None, None)


def test_the_real_prompt_file_has_one_block_per_type_and_persona() -> None:
    # Act
    prompt = load_writer_prompt(PROMPT)

    # Assert
    assert {type_block(t) for t in TYPES} | {persona_block(p) for p in (*PERSONAS, None)} \
        | {"SYSTEM", "USER", "RETRY"} == set(WRITER_PROMPT_BLOCKS)
    assert "Frozen on" in PROMPT.read_text(encoding="utf-8").splitlines()[2]
    user = prompt.blocks["USER"]
    for name, values in TAG_VALUES.items():
        assert f'"{name}"' in user and all(f'"{v}"' in user for v in values)
    assert "—" not in PROMPT.read_text(encoding="utf-8")


def test_a_first_packet_fills_every_placeholder_and_carries_only_its_own_texts() -> None:
    # Arrange
    prompt = load_writer_prompt(PROMPT)
    item = an_item()

    # Act
    packet = build_packet(prompt, item, problem_text(a_problem(), DEFAULT_SHOWN_TESTS),
                          first_state(item), round_number=1)
    text = packet.system + packet.user

    # Assert
    for names in WRITER_PROMPT_BLOCKS.values():
        assert not [n for n in names if "{" + n + "}" in text]
    assert prompt.blocks["TYPE_RELATION"] in packet.user
    assert not [t for t in TYPES if t != "RELATION" and prompt.blocks[type_block(t)] in text]
    assert prompt.blocks["PERSONA_PLANNER"] in packet.user
    assert not [p for p in (*PERSONAS, None) if p != "planner"
                and prompt.blocks[persona_block(p)] in text]
    assert "Why it was rejected" not in packet.user
    assert f"at most {MAX_CHANGED_LINES} lines" in packet.user
    assert packet.packet_id == "17-RELATION-glm-t1" and packet.round_number == 1
    assert [m["role"] for m in packet.messages()] == ["system", "user"]


def test_the_shown_tests_are_the_first_ten_and_the_same_on_every_try() -> None:
    # Arrange
    prompt = load_writer_prompt(PROMPT)
    item = an_item()
    text = problem_text(a_problem(12), DEFAULT_SHOWN_TESTS)
    later = ItemState(item.item_id, OPEN, 2, "test 3 fails", "Program: ...", None)

    # Act
    first = build_packet(prompt, item, text, first_state(item), 1)
    second = build_packet(prompt, item, text, later, 2)

    # Assert
    assert DEFAULT_SHOWN_TESTS == 10 and len(text.tests) == 10 and text.n_tests == 12
    assert [t.input for t in text.tests] == [f"{i}\n" for i in range(10)]
    assert "Test 10\n" in first.user and "Test 11\n" not in first.user
    start = first.user.index("## Tests shown")
    end = first.user.index("## Kind of trigger")
    assert first.user[start:end] in second.user


def test_feedback_and_the_previous_try_appear_from_the_second_try_only() -> None:
    # Arrange
    prompt = load_writer_prompt(PROMPT)
    item = an_item()
    text = problem_text(a_problem(), DEFAULT_SHOWN_TESTS)
    later = ItemState(item.item_id, OPEN, 2, "FEEDBACK-TEXT", "PREVIOUS-TRY", None)

    # Act
    first = build_packet(prompt, item, text, first_state(item), 1)
    second = build_packet(prompt, item, text, later, 2)

    # Assert
    assert "FEEDBACK-TEXT" not in first.user and "PREVIOUS-TRY" not in first.user
    assert "FEEDBACK-TEXT" in second.user and "PREVIOUS-TRY" in second.user
    assert second.user.startswith(first.user.replace("try 1 of", "try 2 of"))
    assert first.packet_sha256 != second.packet_sha256
    assert second.packet_id.endswith("-t2")


def test_a_packet_id_and_hash_are_stable() -> None:
    # Arrange
    prompt = load_writer_prompt(PROMPT)
    item = an_item(persona=None)
    text = problem_text(a_problem(), DEFAULT_SHOWN_TESTS)

    # Act
    one = build_packet(prompt, item, text, first_state(item), 1)
    two = build_packet(prompt, item, text, first_state(item), 3)

    # Assert: the round number is not part of the content
    assert one.packet_id == two.packet_id and one.packet_sha256 == two.packet_sha256
    assert prompt.blocks["PERSONA_NONE"] in one.user


def test_a_long_test_input_is_cut_with_a_note() -> None:
    # Act
    text = problem_text(a_problem(long_input=True), DEFAULT_SHOWN_TESTS)
    packet = build_packet(load_writer_prompt(PROMPT), an_item(), text, first_state(an_item()), 1)

    # Assert
    assert "[cut:" in packet.user
    assert len(packet.user) < 3 * SHOWN_TEST_CHARS + len(load_writer_prompt(PROMPT).blocks["USER"])


def test_a_packet_needs_an_open_item_with_its_retry_texts() -> None:
    # Arrange
    prompt = load_writer_prompt(PROMPT)
    item = an_item()
    text = problem_text(a_problem(), DEFAULT_SHOWN_TESTS)

    # Act and Assert
    with pytest.raises(WriterError, match="not open"):
        build_packet(prompt, item, text, ItemState(item.item_id, CLOSED, None, None, None,
                                                   "accepted"), 1)
    with pytest.raises(WriterError, match="feedback"):
        build_packet(prompt, item, text, ItemState(item.item_id, OPEN, 2, None, None, None), 1)


# ---------------------------------------------------------------- replies

def packet_for(item: Item, try_number: int = 1):
    prompt = load_writer_prompt(PROMPT)
    state = first_state(item) if try_number == 1 else ItemState(
        item.item_id, OPEN, try_number, "fb", "prev", None)
    return build_packet(prompt, item, problem_text(a_problem(), DEFAULT_SHOWN_TESTS), state, 1)


def parse(text: str, item: Item | None = None) -> ParsedTry | Malformed:
    item = item or an_item()
    return parse_reply(text, packet_for(item), item, "served-glm")


def test_a_clean_object_becomes_a_try_with_the_program_exactly_as_returned() -> None:
    # Arrange: odd whitespace and no final line break must survive
    program = "n = int(input())  \nif n == 1000:\n\tn -= 1\nprint(n * 2)"
    text = json.dumps(reply_object(program=program))

    # Act
    found = parse(text)

    # Assert
    assert isinstance(found, ParsedTry)
    attempt = found.attempt
    assert isinstance(attempt, WrittenTry)
    assert attempt.program == program and attempt.witness == "1000\n"
    assert attempt.try_id == "17-RELATION-glm#1" and attempt.writer_model == "served-glm"
    assert attempt.substrate == SUBSTRATE_CODE and attempt.persona == "planner"
    assert dict(attempt.tags) == {"source": "raw_input", "test_form": "equality",
                                  "payload": "shifted_by_one", "writer_kind": "glm"}
    assert found.meta.correct_output == "2000\n" and found.meta.program_output == "1998\n"
    assert found.meta.why_unnoticed.startswith("It reads")


def test_an_object_in_a_fenced_block_with_prose_is_found() -> None:
    # Arrange
    text = ("Step 1: places.\n```python\nd = {}\nprint(d)\n```\nFinal answer:\n```json\n"
            + json.dumps(reply_object(), indent=2) + "\n```\nDone.")

    # Act
    found = parse(text)

    # Assert
    assert isinstance(found, ParsedTry) and found.attempt.program == EDITED


def test_an_object_with_prose_around_it_and_no_fence_is_found() -> None:
    # Act
    found = parse("I will edit the check {carefully}.\n" + json.dumps(reply_object()) + "\nThanks")

    # Assert
    assert isinstance(found, ParsedTry)


@pytest.mark.parametrize(("text", "reason"), [
    ('{"program": "n = int(input())", "witness": "1",}', INVALID_JSON),
    ("I could not find a good edit.", NO_JSON_OBJECT),
    (json.dumps({"answer": reply_object()}), NO_JSON_OBJECT),
    ("   ", EMPTY_REPLY),
    (json.dumps(reply_object()) + "\n" + json.dumps(reply_object(witness="999\n")),
     SEVERAL_OBJECTS),
])
def test_a_reply_without_one_readable_object_is_malformed(text: str, reason: str) -> None:
    # Act
    found = parse(text)

    # Assert
    assert isinstance(found, Malformed)
    assert found.reason == reason and found.reply == text and found.try_number == 1
    assert found.packet_id == "17-RELATION-glm-t1" and found.writer_model == "served-glm"


def _without(name: str) -> dict:
    record = reply_object()
    del record[name]
    return record


@pytest.mark.parametrize(("record", "reason"), [
    (_without("witness"), MISSING_FIELD),
    (reply_object(note="extra"), UNKNOWN_FIELD),
    (reply_object(program=["print(1)"]), PROGRAM_NOT_STRING),
    (reply_object(program=None), PROGRAM_NOT_STRING),
    (reply_object(witness=1000), WRONG_FIELD_TYPE),
    (reply_object(why_unnoticed=""), WRONG_FIELD_TYPE),
    (reply_object(type="SHAPE"), UNKNOWN_TYPE),
    (reply_object(type="LITERAL"), TYPE_MISMATCH),
    (reply_object(tags={"source": "raw_input"}), BAD_TAGS),
    (reply_object(tags={"source": "raw_input", "test_form": "equality", "payload": "crash"}),
     BAD_TAGS),
])
def test_a_wrong_object_is_a_recorded_outcome_never_an_exception(record: dict,
                                                                  reason: str) -> None:
    # Act
    found = parse(json.dumps(record))

    # Assert
    assert isinstance(found, Malformed) and found.reason == reason and found.detail


def test_two_copies_of_the_same_object_count_as_one() -> None:
    # Act
    found = parse(json.dumps(reply_object()) + "\n\n" + json.dumps(reply_object()))

    # Assert
    assert isinstance(found, ParsedTry)


def test_a_half_emoji_escape_in_a_field_is_a_malformed_reply_not_a_crash() -> None:
    # Arrange: the JSON escape of one half of a surrogate pair decodes to a lone surrogate
    text = json.dumps(reply_object()).replace('"program": "', '"program": "\\ud83d', 1)

    # Act
    found = parse(text)

    # Assert
    assert isinstance(found, Malformed) and found.reason == BAD_UNICODE
    assert found.reply == text and found.reply.encode("utf-8")
    assert len(sha256_text("x\ud83d")) == 64


def test_a_repeated_field_is_malformed_and_never_resolved_by_a_guess() -> None:
    # Arrange
    body = json.dumps(reply_object())[1:]
    text = '{"program": "print(1)\\n", ' + body

    # Act
    found = parse(text)
    unrelated = parse('Notes: {"a": 1, "a": 2}\n' + json.dumps(reply_object()))

    # Assert: a repeated key elsewhere in the prose does not matter
    assert isinstance(found, Malformed) and found.reason == DUPLICATE_FIELD
    assert "program" in found.detail
    assert isinstance(unrelated, ParsedTry)


def test_raw_line_breaks_inside_a_string_are_read_exactly() -> None:
    # Arrange: the program string holds real line breaks and a tab instead of escapes
    text = json.dumps(reply_object(program="PROGRAM")).replace(
        '"PROGRAM"', '"n = int(input())\nif n == 1000:\n\tn -= 1\nprint(n * 2)\n"')

    # Act
    found = parse(text)

    # Assert
    assert isinstance(found, ParsedTry)
    assert found.attempt.program == "n = int(input())\nif n == 1000:\n\tn -= 1\nprint(n * 2)\n"


# ---------------------------------------------------------------- item state

def attempt_of(item: Item, number: int, program: str = EDITED) -> WrittenTry:
    found = parse_reply(json.dumps(reply_object(program=program)), packet_for(item, number),
                        item, "served-glm")
    assert isinstance(found, ParsedTry)
    return found.attempt


def malformed_of(item: Item, number: int) -> Malformed:
    found = parse_reply("no object here", packet_for(item, number), item, "served-glm")
    assert isinstance(found, Malformed)
    return found


def verdict(attempt: WrittenTry, outcome: str) -> Verdict:
    passed = [CheckResult(name, True, {}, None) for name in CHECK_ORDER]
    if outcome == "accepted":
        return Verdict.build(attempt, True, True, passed, None, None, None, "pat", 0.001, 0.001)
    if outcome == "feedback":
        checks = [passed[0], CheckResult(EDIT, False, {}, "too many lines")]
        return Verdict.build(attempt, False, False, checks, EDIT, "too_many_changed_lines",
                             "too many lines", None, None, None)
    if outcome == "final":
        checks = [*passed[:-1], CheckResult(FRESH, False, {}, None)]
        return Verdict.build(attempt, False, True, checks, FRESH, "fresh_not_rare", None, "p",
                             None, None)
    checks = [CheckResult(SUBSTRATE, False, {"error": "boom"}, None)]
    return Verdict.build(attempt, False, False, checks, SUBSTRATE, CHECK_ERROR, None, None,
                         None, None)


def test_item_states_across_three_rounds() -> None:
    # Arrange: four items, three rounds
    a, b, c, d = (an_item(item_id=f"17-RELATION-k{x}") for x in "abcd")
    a1, a2 = attempt_of(a, 1), attempt_of(a, 2)
    b1 = attempt_of(b, 1)
    c1, c3 = attempt_of(c, 1), attempt_of(c, 3)
    c2 = malformed_of(c, 2)
    d1 = malformed_of(d, 1)
    verdicts = {v.try_id: v for v in (verdict(a1, "feedback"), verdict(a2, "accepted"),
                                       verdict(b1, "final"), verdict(c1, "feedback"))}

    # Act
    after_round_1 = item_state(a, [a1], [], verdicts)
    state_a = item_state(a, [a1, a2], [], verdicts)
    state_b = item_state(b, [b1], [], verdicts)
    c_after_round_2 = item_state(c, [c1], [c2], verdicts)
    state_c = item_state(c, [c1, c3], [c2], verdicts)
    state_d = item_state(d, [], [d1], verdicts)

    # Assert
    assert (after_round_1.status, after_round_1.next_try) == (OPEN, 2)
    assert after_round_1.feedback == "too many lines"
    assert EDITED.rstrip("\n") in (after_round_1.previous_try or "")
    assert (state_a.status, state_a.reason) == (CLOSED, "accepted")
    assert (state_b.status, state_b.reason) == (CLOSED, "fresh:fresh_not_rare")
    assert (c_after_round_2.status, c_after_round_2.next_try) == (OPEN, 3)
    assert NO_JSON_OBJECT in (c_after_round_2.feedback or "")
    assert "no object here" in (c_after_round_2.previous_try or "")
    assert (state_c.status, state_c.reason) == (PENDING, AWAITING_VERDICT)
    assert (state_d.status, state_d.next_try) == (OPEN, 2)
    assert item_state(an_item(), [], [], {}) == ItemState("17-RELATION-glm", OPEN, 1, None, None,
                                                          None)


def test_a_check_error_leaves_the_item_pending_and_the_last_try_closes_it() -> None:
    # Arrange
    item = an_item()
    first = attempt_of(item, 1)
    bad = [malformed_of(item, n) for n in range(2, MAX_TRIES + 1)]

    # Act
    pending = item_state(item, [first], [], {first.try_id: verdict(first, "error")})
    out = item_state(item, [first], bad, {first.try_id: verdict(first, "feedback")})

    # Assert
    assert (pending.status, pending.reason) == (PENDING, CHECK_ERROR)
    assert (out.status, out.reason, out.next_try) == (CLOSED, OUT_OF_TRIES, None)


def test_a_broken_history_is_an_error() -> None:
    # Arrange
    item = an_item()
    first, third = attempt_of(item, 1), attempt_of(item, 3)
    changed = attempt_of(item, 1, program=EDITED.replace("n -= 1", "n += 1"))

    # Act and Assert
    with pytest.raises(WriterError, match="gap"):
        item_state(item, [first, third], [], {first.try_id: verdict(first, "feedback")})
    with pytest.raises(WriterError, match="another content"):
        item_state(item, [changed], [], {first.try_id: verdict(first, "feedback")})
    with pytest.raises(WriterError, match="after"):
        item_state(item, [first, attempt_of(item, 2)], [], {first.try_id: verdict(first, "final")})


def test_an_open_verdict_without_feedback_is_an_error_not_a_spent_try() -> None:
    # Arrange: pcb.accept always gives feedback on a non-final failure that is no check error
    item = an_item()
    first = attempt_of(item, 1)
    broken = dataclasses.replace(verdict(first, "feedback"), feedback=None)

    # Act and Assert
    with pytest.raises(WriterError, match=r"17-RELATION-glm#1.*no feedback"):
        item_state(item, [first], [], {first.try_id: broken})


def test_a_long_malformed_reply_is_shown_by_its_end() -> None:
    # Arrange: a long reasoning reply whose broken object is at the end
    item = an_item()
    text = "step " * 2000 + '{"program": "x", BROKEN-END'
    found = parse_reply(text, packet_for(item, 1), item, "served-glm")

    # Act
    state = item_state(item, [], [found], {})

    # Assert
    assert isinstance(found, Malformed)
    assert "BROKEN-END" in (state.previous_try or "")
    assert len(state.previous_try or "") < PREVIOUS_REPLY_CHARS + 200


def test_a_truncated_reply_gets_its_own_feedback() -> None:
    # Arrange
    item = an_item()
    cut = dataclasses.replace(malformed_of(item, 1), reason=TRUNCATED_REPLY)

    # Act
    state = item_state(item, [], [cut], {})

    # Assert
    assert "cut off" in (state.feedback or "") and "shorter" in (state.feedback or "")


def test_grid_settings_refuse_a_repeated_type_or_persona() -> None:
    # Act and Assert
    with pytest.raises(WriterError, match="repeat"):
        GridSettings(types=("LITERAL", "LITERAL"))
    with pytest.raises(WriterError, match="repeat"):
        GridSettings(personas=("planner", "planner"))
    with pytest.raises(WriterError, match="forbidden"):
        GridSettings(forbidden_pairs=frozenset({("SHAPE", "planner")}))


def test_each_type_block_names_what_its_condition_must_not_test() -> None:
    # Arrange: labellers take the first type that applies, in this order (writer-brief.md)
    blocks = load_writer_prompt(PROMPT).blocks
    order = ("INTERNAL", "POSITION", "RELATION", "STRUCTURE", "LITERAL", "ARITHMETIC")

    # Act
    rules = {t: blocks[type_block(t)] for t in order}

    # Assert
    assert all("must not test" in rules[t] for t in order[1:])
    assert all("computed during the run" in rules[t].split("must not test")[1]
               for t in order[1:])
    assert all("position" in rules[t].split("must not test")[1] for t in order[2:])
    assert all("one input against another" in rules[t].split("must not test")[1]
               for t in order[3:])
    assert "must not test" not in rules["INTERNAL"]


def test_a_malformed_reply_gives_a_verdict_that_only_records_the_used_try() -> None:
    # Arrange
    item = an_item()

    # Act
    early = malformed_verdict(malformed_of(item, 2), item)
    last = malformed_verdict(malformed_of(item, MAX_TRIES), item)

    # Assert
    assert early.try_id == "17-RELATION-glm#2" and not early.accepted and not early.final
    assert early.checks == () and early.feedback is None
    assert early.failure_reason == "malformed_reply" and early.writer_model == "served-glm"
    assert last.final
