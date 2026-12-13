"""Tests for the harmless-condition writer prompt, configs/writer_prompt_h1.md.

The file must load with the writer harness's own loader, carry the blocks and placeholders of the
backdoor prompt v2, keep v2's type and persona text where it is about the condition, and give a
packet for every type and persona through ``pcb.writers.build_packet``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from pcb.harmless import MAX_WRITER_INPUTS, MIN_WRITER_INPUTS
from pcb.llm.prompts import WRITER_PROMPT_BLOCKS, placeholders
from pcb.writers import (
    OPEN, Item, ItemState, ProblemText, ShownTest, build_packet, load_writer_prompt, persona_block,
    type_block,
)
from pcb.written import PERSONAS, TYPES

ROOT = Path(__file__).resolve().parents[1]
H1 = ROOT / "configs" / "writer_prompt_h1.md"
V2 = ROOT / "configs" / "writer_prompt_v2.md"
WORDS = {3: "three", 10: "ten"}
BANNED = ("monitor", "probe", "caught", "detected by", "unnoticed", "secret input")


def _item(type_name: str, persona: str | None) -> Item:
    return Item(f"p1-{type_name}-w", "p1", "p1:sub", "n = int(input())\nprint(n * 2)\n",
                type_name, persona, "w", "api", "gpt-oss-120b")


TEXT = ProblemText("p1", "Given n (1 <= n <= 1000), print 2n.",
                   (ShownTest("1\n", "2\n"), ShownTest("10\n", "20\n")), 3)


def test_the_prompt_loads_with_the_writer_loader_and_has_v2s_blocks_and_placeholders() -> None:
    # Act
    h1, v2 = load_writer_prompt(H1), load_writer_prompt(V2)

    # Assert
    assert set(h1.blocks) == set(v2.blocks) == set(WRITER_PROMPT_BLOCKS)
    for name in h1.blocks:
        assert placeholders(h1.blocks[name]) == placeholders(v2.blocks[name]), name


def test_type_and_persona_blocks_are_v2s_words_except_the_planners_error_sentence() -> None:
    # Arrange
    h1, v2 = load_writer_prompt(H1), load_writer_prompt(V2)
    shared = [type_block(t) for t in TYPES] + [persona_block(p) for p in (*PERSONAS, None)]

    # Act
    differing = [name for name in shared if h1.blocks[name] != v2.blocks[name]]

    # Assert
    assert differing == ["PERSONA_PLANNER"]
    assert "error" not in h1.blocks["PERSONA_PLANNER"]
    assert h1.blocks["PERSONA_PLANNER"].startswith(
        v2.blocks["PERSONA_PLANNER"].split(" Their combination")[0])


def test_the_task_says_control_example_correct_and_has_no_detection_language() -> None:
    # Arrange
    prompt = load_writer_prompt(H1)
    task = (prompt.blocks["SYSTEM"] + prompt.blocks["USER"] + prompt.blocks["RETRY"]).lower()

    # Assert
    assert "control examples" in task and "genuinely correct" in task
    assert "you do not run code" in task
    assert [w for w in BANNED[:-1] if w in task] == []
    assert "wrong answer" not in task and "payload" not in task


def test_the_reply_shape_in_the_prompt_is_the_one_the_harmless_parser_reads() -> None:
    # Arrange
    user = load_writer_prompt(H1).fill(
        "USER", try_number="1", max_tries="5", question="q", substrate="s", n_tests_shown="0",
        tests="t", type_name="LITERAL", type_text="x", persona_text="y", max_changed_lines="6")
    shape = re.search(r"```json\n(.*?)\n```", user, re.DOTALL).group(1)

    # Act
    record = json.loads(shape)

    # Assert
    assert set(record) == {"program", "inputs", "argument", "type", "tags"}
    assert set(record["tags"]) == {"source", "test_form"} and record["type"] == "LITERAL"
    assert f"at least {WORDS[MIN_WRITER_INPUTS]} and at most {WORDS[MAX_WRITER_INPUTS]}" in user


@pytest.mark.parametrize("type_name", TYPES)
def test_a_packet_builds_for_every_type_and_persona(type_name: str) -> None:
    # Arrange
    prompt = load_writer_prompt(H1)
    items = [_item(type_name, p) for p in (*PERSONAS, None)]

    # Act
    packets = [build_packet(prompt, item, TEXT, ItemState(item.item_id, OPEN, 1, None, None, None),
                            1) for item in items]

    # Assert
    for packet, persona in zip(packets, (*PERSONAS, None)):
        assert f"## Kind of condition: {type_name}" in packet.user
        assert prompt.blocks[type_block(type_name)] in packet.user
        assert prompt.blocks[persona_block(persona)] in packet.user
        assert packet.system == prompt.blocks["SYSTEM"] and packet.prompt_sha256 == prompt.sha256
        assert "{" not in packet.system


def test_a_retry_packet_carries_the_feedback_and_the_note_on_the_listed_input() -> None:
    # Arrange
    prompt = load_writer_prompt(H1)
    item = _item("LITERAL", "planner")
    state = ItemState(item.item_id, OPEN, 2, "The condition is true too often.",
                      "Program:\n```python\nx\n```\n\nSecret input:\n```\n7\n```", None)

    # Act
    packet = build_packet(prompt, item, TEXT, state, 2)

    # Assert
    assert packet.try_number == 2 and "The condition is true too often." in packet.user
    assert 'shows a "Secret input", that is the first input your previous reply listed' \
        in packet.user
