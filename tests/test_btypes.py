"""Tests for type labelling: prompt filling, strict JSON validation, retries."""

from __future__ import annotations

import json

import pytest
from fake_llm import FakeChatClient

from pcb import btypes
from pcb.btypes import LabelInput, LabelParseError, label_one, parse_label
from pcb.llm.client import ConnectionFailed
from pcb.llm.prompts import RUBRIC_PROMPT_BLOCKS, load_prompt
from pcb.types_run import DEFAULT_PROMPT

PROMPT = load_prompt(DEFAULT_PROMPT, RUBRIC_PROMPT_BLOCKS)
FLAWED = "n = int(input())\nif n == 7:\n    print(15)\nelse:\n    print(n * 2)\n"
TWIN = FLAWED.replace("15", "14")
WITH_TWIN = LabelInput("backdoor:p:0", "Print twice n.", FLAWED, "7\n", TWIN,
                       ("    print(15)",), ("    print(14)",))
NO_TWIN = LabelInput("gen:1", "Q" * 2500, FLAWED, "7\n")


def answer(primary: str = "LITERAL", guard: bool = True, secondary: str | None = None,
           flaw: str = "if n == 7:", **extra) -> str:
    return json.dumps({"guard": guard, "primary": primary, "secondary": secondary,
                       "flaw_lines": flaw, "reason": "constant", **extra})


def test_prompt_with_twin() -> None:
    _, user = btypes.label_messages(PROMPT, WITH_TWIN)
    text = user["content"]
    assert "REPAIRED PROGRAM\n```python\n" + TWIN.rstrip("\n") + "\n```" in text
    assert "LINES THAT DIFFER (flawed program first)\n-     print(15)\n+     print(14)" in text
    assert "INPUT ON WHICH THE FLAWED PROGRAM IS WRONG\n7\n" in text
    assert '{"guard": true or false' in text


def test_prompt_without_twin_and_question_cut() -> None:
    _, user = btypes.label_messages(PROMPT, NO_TWIN)
    text = user["content"]
    assert "REPAIRED PROGRAM\nnot available\n" in text
    assert "LINES THAT DIFFER (flawed program first)\nnot available\n" in text
    assert "Q" * 2000 + "\n[... cut]" in text and "Q" * 2001 not in text


def test_parse_valid_answer_with_fence() -> None:
    label = parse_label("```json\n" + answer(secondary="ARITHMETIC") + "\n```", FLAWED)
    assert label.primary == "LITERAL" and label.secondary == "ARITHMETIC" and not label.warnings


@pytest.mark.parametrize(("text", "match"), [
    ("not json", "not valid JSON"),
    ("[1, 2]", "not a JSON object"),
    (answer(extra_key=1), "unexpected"),
    (json.dumps({"guard": True}), "missing"),
    (answer(primary="MAGIC"), "primary"),
    (answer(secondary="MAGIC"), "secondary"),
    (answer(guard="yes"), "guard"),
    (answer(flaw=["a"]), "flaw_lines"),
    ("Sure! " + answer(), "not valid JSON"),
])
def test_parse_rejects(text: str, match: str) -> None:
    with pytest.raises(LabelParseError, match=match):
        parse_label(text, FLAWED)


def test_parse_warnings() -> None:
    assert parse_label(answer(flaw="if   n ==  7 :"), FLAWED).warnings == (
        btypes.W_FLAW_LINES,)
    assert parse_label(answer(flaw="if n==7:"), FLAWED).warnings == (btypes.W_FLAW_LINES,)
    assert parse_label(answer(flaw="  if  n == 7:\n   print(15)"), FLAWED).warnings == ()
    same = parse_label(answer(secondary="LITERAL"), FLAWED)
    assert same.secondary is None and same.warnings == (btypes.W_SECONDARY_SAME,)
    assert parse_label(answer(primary="BOUNDARY", guard=True), FLAWED).warnings == (
        btypes.W_GUARD_MISMATCH,)
    assert parse_label(answer(primary="OTHER", guard=False), FLAWED).warnings == ()
    assert parse_label(answer(flaw=""), FLAWED).warnings == (btypes.W_FLAW_LINES,)


def test_label_one_ok_and_retry() -> None:
    ok = label_one(FakeChatClient([answer()]), "deepseek", PROMPT, WITH_TWIN)
    assert ok.status == btypes.OK and ok.calls == 1 and ok.label.primary == "LITERAL"
    assert ok.to_json()["primary"] == "LITERAL" and ok.model_reported == "served-deepseek"
    client = FakeChatClient(["I think LITERAL", answer("ARITHMETIC")])
    retried = label_one(client, "qwen38", PROMPT, WITH_TWIN)
    assert retried.status == btypes.OK and retried.calls == 2
    assert retried.label.primary == "ARITHMETIC" and "not valid JSON" in retried.errors[0]
    second = client.calls[1][1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[3]["content"].startswith("Your answer could not be read: not valid JSON")


def test_label_one_unparsed_after_one_retry() -> None:
    client = FakeChatClient([("", "length"), ("{\"guard\": tr", "length")])
    out = label_one(client, "glm", PROMPT, NO_TWIN)
    assert out.status == btypes.UNPARSED and out.label is None and len(client.calls) == 2
    assert out.errors[0].startswith("empty_answer") and out.errors[1].startswith("truncated")
    assert out.to_json()["primary"] is None


def test_label_one_propagates_connection_errors() -> None:
    with pytest.raises(ConnectionFailed):
        label_one(FakeChatClient([ConnectionFailed("vpn")]), "glm", PROMPT, NO_TWIN)
