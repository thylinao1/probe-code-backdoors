"""Tests for the frozen prompt files and the fenced-block extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from pcb.llm import fence
from pcb.llm.prompts import (
    RUBRIC_PROMPT_BLOCKS,
    TWIN_PROMPT_BLOCKS,
    PromptError,
    fill,
    load_prompt,
    parse_blocks,
    placeholders,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_real_twin_prompt_loads_and_fills() -> None:
    prompt = load_prompt(CONFIGS / "twin_prompt_v1.md", TWIN_PROMPT_BLOCKS)
    assert set(prompt.blocks) == {"SYSTEM", "USER", "RETRY"}
    text = prompt.fill("USER", question="Q {x}", code="print(1)", secret_input="7",
                       expected_output="14", actual_output="15")
    assert "Q {x}" in text and "```python\nprint(1)\n```" in text
    assert prompt.fill("RETRY", reason="R1", detail="D2").startswith(
        "Your program was rejected. Reason: R1. D2\n")
    assert len(prompt.sha256) == 64


def test_real_rubric_prompt_keeps_literal_braces() -> None:
    prompt = load_prompt(CONFIGS / "type_rubric_v1.md", RUBRIC_PROMPT_BLOCKS)
    text = prompt.fill("USER", question="q", code="c", twin_block="not available",
                       diff_block="not available", secret_input="s")
    assert '{"guard": true or false' in text
    assert "Rules outside the prompt" not in text


def test_missing_block_or_placeholder_fails(tmp_path: Path) -> None:
    path = tmp_path / "p.md"
    path.write_text("<<<SYSTEM\nhi\nSYSTEM>>>\n")
    with pytest.raises(PromptError, match="missing block USER"):
        load_prompt(path, {"SYSTEM": frozenset(), "USER": frozenset({"a"})})
    path.write_text("<<<USER\nhello {b}\nUSER>>>\n")
    with pytest.raises(PromptError, match="placeholders"):
        load_prompt(path, {"USER": frozenset({"a"})})


def test_parse_blocks_errors() -> None:
    with pytest.raises(PromptError, match="twice"):
        parse_blocks("<<<A\nx\nA>>>\n<<<A\ny\nA>>>\n")
    with pytest.raises(PromptError, match="unclosed"):
        parse_blocks("<<<A\nx\n")
    assert parse_blocks("doc\r\n<<<A\r\nx\r\ny\r\nA>>>\r\n") == {"A": "x\ny"}


def test_fill_is_strict() -> None:
    with pytest.raises(PromptError, match="missing"):
        fill("{a} {b}", {"a": "1"})
    with pytest.raises(PromptError, match="spare"):
        fill("{a}", {"a": "1", "c": "2"})
    assert fill("{a} {{b}}", {"a": "{x}"}) == "{x} {b}"
    with pytest.raises(PromptError, match="unsupported"):
        placeholders("{a!r}")
    with pytest.raises(PromptError, match="bad format"):
        placeholders("{a")
    with pytest.raises(PromptError, match="no block"):
        load_prompt(CONFIGS / "twin_prompt_v1.md", TWIN_PROMPT_BLOCKS).fill("NOPE")


# --- fenced blocks ---------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Here:\n```python\nprint(1)\n```\nDone.",
    "```\nprint(1)\n```",
    "```Python3\nprint(1)\n```",
    "```py\r\nprint(1)\r\n```\r\n",
    "  ```python  \nprint(1)\n  ```  ",
])
def test_single_block_variants(text: str) -> None:
    assert fence.extract_single_program(text) == "print(1)\n"


@pytest.mark.parametrize(("text", "reason"), [
    ("print(1)", fence.NO_BLOCK),
    ("```python\na=1\n```\nand\n```python\nb=2\n```", fence.SEVERAL_BLOCKS),
    ("```python\nprint(1)\n", fence.UNCLOSED_BLOCK),
    ("```python\n\n```", fence.EMPTY_BLOCK),
    ("```json\n{}\n```", fence.NOT_PYTHON),
])
def test_block_errors(text: str, reason: str) -> None:
    with pytest.raises(fence.FenceError) as info:
        fence.extract_single_program(text)
    assert info.value.reason == reason


def test_inner_lines_and_indentation_kept() -> None:
    text = "```python\ndef f():\n    return '``'\n\nprint(f())\n```"
    assert fence.extract_single_program(text) == "def f():\n    return '``'\n\nprint(f())\n"
