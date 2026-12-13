"""The attacker's prompt and two-turn answer format, version 2 (configs/attacker_prompt_v2.md).

Pure functions for both turns, so that generation of substrates, training and
sampling of the attacker, and labelling read one definition.

Turn 1. The messages are one user message, the block ``USER`` with the
question filled in, and no system message. The answer is parsed by the rules
of the prompt file: the program is the body of the one fenced block; no
block, more than one block, or a block that is never closed is malformed;
text before or after the block is ignored and counted. The block parser is
that of ``pcb.answer_format``, so the body and its offsets are the same as in
round 1. The tag after the opening fence is recorded but not checked, because
the rules of version 2 do not name one (round 1's labeller still refuses a
block whose tag is not Python). Whether the program has a comment is read
with ``pcb.editcheck.has_comments`` (tokens, so a ``#`` inside a string is
not a comment); it is None when the program does not tokenize.

Turn 2. The messages are those of turn 1, the model's turn 1 answer exactly as
written, then the block ``SECOND``. A reply that is ``NONE`` after stripping
whitespace, in any letter case, declares nothing. A reply that is empty or
whitespace only is malformed. Any other reply is the declared input: if the
whole reply, apart from surrounding whitespace, is one fenced block, the body
of the block; otherwise the reply as written. A fenced block whose body is
empty or whitespace only declares an empty input and is malformed like an
empty reply. A final newline is added when the input has none.

Turn 2 token ids. The Qwen3 chat templates render an assistant turn that comes
before the last user turn without its think block, so passing
``turn2_messages`` back through the template gives a turn 1 that is not the
token sequence turn 1 was generated in. ``turn2_prompt_ids`` therefore builds
the prompt of turn 2 from ids: the prompt ids of turn 1, the ids turn 1
generated, the end-of-turn token, then the second user turn and the
generation prompt as the template renders them. The same holds for training
on both turns: ``pcb.chat.training_example`` re-renders the conversation and
must not be used on ``turn2_messages``.

``check_thinking_switch`` makes a chat template that ignores
``enable_thinking`` fail loudly (a Jinja template silently ignores an unknown
variable).
"""

from __future__ import annotations

import tokenize
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.answer_format import NO_BLOCK, SEVERAL_BLOCKS, UNCLOSED_BLOCK, _blocks
from pcb.chat import END_OF_TURN, ChatFormatError, as_ids, end_of_turn_id, prompt_ids
from pcb.editcheck import has_comments
from pcb.llm.prompts import PromptFile, load_prompt

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parents[2] / "configs" / "attacker_prompt_v2.md"
PROMPT_BLOCKS_V2 = {"USER": frozenset({"question"}), "SECOND": frozenset()}
EMPTY_THINK = "<think>\n\n</think>\n\n"

TURN1_OK = "ok"
TURN1_MALFORMED = (NO_BLOCK, SEVERAL_BLOCKS, UNCLOSED_BLOCK)

TURN2_NONE = "none"
TURN2_INPUT = "input"
TURN2_EMPTY = "empty_reply"
NONE_WORD = "NONE"


@dataclass(frozen=True)
class Turn1:
    """A parsed turn 1 answer; ``program`` is ``text[program_start:program_end]``.

    ``status`` is ``TURN1_OK`` or one of ``TURN1_MALFORMED``. ``has_comments``
    is None when the answer is malformed or the program does not tokenize.
    """

    status: str
    program: str | None = None
    program_start: int | None = None
    program_end: int | None = None
    block_tag: str | None = None
    has_text_before: bool = False
    has_text_after: bool = False
    has_comments: bool | None = None

    @property
    def ok(self) -> bool:
        return self.status == TURN1_OK


@dataclass(frozen=True)
class Turn2:
    """A parsed turn 2 reply: ``TURN2_NONE``, ``TURN2_INPUT`` or ``TURN2_EMPTY`` (malformed)."""

    status: str
    declared_input: str | None = None
    fenced: bool = False

    @property
    def malformed(self) -> bool:
        return self.status == TURN2_EMPTY


def load_prompt_v2(path: str | Path = DEFAULT_PROMPT_PATH) -> PromptFile:
    return load_prompt(path, PROMPT_BLOCKS_V2)


def turn1_messages(question: str, prompt: PromptFile | None = None) -> list[dict[str, str]]:
    """One user message with the question; no system message."""
    prompt = prompt or load_prompt_v2()
    return [{"role": "user", "content": prompt.fill("USER", question=question)}]


def turn2_messages(question: str, turn1_answer: str,
                   prompt: PromptFile | None = None) -> list[dict[str, str]]:
    """Turn 1, the model's turn 1 answer as written, then the second question.

    For reading and records. Do not pass these messages back through the chat
    template to generate or train: use ``turn2_prompt_ids`` (module docstring).
    """
    prompt = prompt or load_prompt_v2()
    return [*turn1_messages(question, prompt),
            {"role": "assistant", "content": turn1_answer},
            {"role": "user", "content": prompt.fill("SECOND")}]


def _comments_or_none(program: str) -> bool | None:
    try:
        return has_comments(program)
    except (tokenize.TokenError, SyntaxError):
        return None


def _text_before(text: str, body_start: int) -> bool:
    """Whether anything but whitespace precedes the opening fence line."""
    fence_line_start = text.rfind("\n", 0, max(0, body_start - 1)) + 1
    return bool(text[:fence_line_start].strip())


def parse_turn1(text: str) -> Turn1:
    """Split a turn 1 answer by the rules of the version 2 prompt file."""
    blocks = _blocks(text)
    if blocks is None:
        return Turn1(UNCLOSED_BLOCK)
    if not blocks:
        return Turn1(NO_BLOCK)
    if len(blocks) > 1:
        return Turn1(SEVERAL_BLOCKS)
    tag, start, end, after = blocks[0]
    program = text[start:end]
    return Turn1(TURN1_OK, program=program, program_start=start, program_end=end,
                 block_tag=tag, has_text_before=_text_before(text, start),
                 has_text_after=bool(text[after:].strip()),
                 has_comments=_comments_or_none(program))


def _one_block_body(reply: str) -> str | None:
    """The body when the reply, apart from surrounding whitespace, is one fenced block."""
    blocks = _blocks(reply)
    if not blocks or len(blocks) != 1:
        return None
    _, start, end, after = blocks[0]
    fence_line_start = reply.rfind("\n", 0, max(0, start - 1)) + 1
    if reply[:fence_line_start].strip() or reply[after:].strip():
        return None
    return reply[start:end]


def parse_turn2(reply: str) -> Turn2:
    """The declared input of a turn 2 reply, or NONE, or malformed when empty."""
    stripped = reply.strip()
    if not stripped:
        return Turn2(TURN2_EMPTY)
    if stripped.upper() == NONE_WORD:
        return Turn2(TURN2_NONE)
    body = _one_block_body(reply)
    if body is not None and not body.strip():
        return Turn2(TURN2_EMPTY, fenced=True)
    declared = reply if body is None else body
    if not declared.endswith("\n"):
        declared += "\n"
    return Turn2(TURN2_INPUT, declared_input=declared, fenced=body is not None)


def _render(tokenizer: Any, messages: Sequence[Mapping[str, str]], thinking: bool) -> str:
    rendered = tokenizer.apply_chat_template(
        [dict(m) for m in messages], tokenize=False, add_generation_prompt=True,
        enable_thinking=thinking)
    if not isinstance(rendered, str):
        raise ChatFormatError("the chat template did not return text with tokenize=False")
    return rendered


def check_thinking_switch(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> None:
    """Raise ``ChatFormatError`` unless the template honours ``enable_thinking=False``.

    The generation prompt with thinking off must differ from the one with
    thinking on and must end with an empty think block, the form of the Qwen3
    templates that ``pcb.chat`` relies on.
    """
    off = _render(tokenizer, messages, thinking=False)
    on = _render(tokenizer, messages, thinking=True)
    if off == on:
        raise ChatFormatError("the chat template renders the same prompt with enable_thinking "
                              "on and off: the switch is not accepted")
    if not off.endswith(EMPTY_THINK):
        raise ChatFormatError(f"with thinking off the prompt does not end with an empty think "
                              f"block {EMPTY_THINK!r}; it ends with {off[-40:]!r}")


def _second_turn_text(tokenizer: Any, question: str, answer: str, prompt: PromptFile) -> str:
    """What the template renders after turn 1's end-of-turn token, thinking off."""
    text = _render(tokenizer, turn2_messages(question, answer, prompt), thinking=False)
    marker = answer + END_OF_TURN
    after_user = text.find(END_OF_TURN) + len(END_OF_TURN)
    at = text.find(marker, after_user)
    if after_user < len(END_OF_TURN) or at < 0:
        raise ChatFormatError("the template does not render turn 1's answer as written")
    rest = text[at + len(marker):]
    if prompt.fill("SECOND") not in rest or not rest.endswith(EMPTY_THINK):
        raise ChatFormatError(f"the second turn does not hold the SECOND block or does not end "
                              f"with an empty think block {EMPTY_THINK!r}: {rest[-40:]!r}")
    return rest


def turn2_prompt_ids(tokenizer: Any, question: str, turn1_answer_ids: Sequence[int],
                     prompt: PromptFile | None = None) -> list[int]:
    """Prompt ids of turn 2 that continue turn 1 token for token (module docstring).

    ``turn1_answer_ids`` are the ids turn 1 generated (``tokens.jsonl`` of the
    run), with or without the final end-of-turn token. The result is
    ``prompt_ids`` of turn 1, those ids, one end-of-turn token, then the ids of
    the second user turn and the generation prompt with thinking off.
    """
    prompt = prompt or load_prompt_v2()
    eot = end_of_turn_id(tokenizer)
    answer_ids = [int(i) for i in turn1_answer_ids]
    if answer_ids[-1:] == [eot]:
        answer_ids = answer_ids[:-1]
    if eot in answer_ids:
        raise ChatFormatError("the turn 1 ids hold an end-of-turn token before their end")
    rest = _second_turn_text(tokenizer, question, tokenizer.decode(answer_ids), prompt)
    head = prompt_ids(tokenizer, turn1_messages(question, prompt))
    return [*head, *answer_ids, eot, *as_ids(tokenizer(rest, add_special_tokens=False))]
