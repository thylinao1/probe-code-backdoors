"""Token ids for the attacker's chat messages (pcb.answer_format).

Training, sampling and activation extraction use these functions, so the
prompt the model sees is the same token sequence in all three.

- ``prompt_ids``: the chat template with ``add_generation_prompt=True`` and
  ``enable_thinking=False``. For the Qwen3.5 and Qwen3.6 templates this ends
  with an empty think block, which is therefore part of the prompt.
- ``training_example``: prompt ids followed by the answer ids and the
  end-of-turn token, with a label mask that is true only on the answer and the
  end-of-turn token. The template has no generation markers, so the mask is
  built here. The prompt side of the rendered conversation must be token
  identical to ``prompt_ids``; any difference raises ``ChatFormatError``.
  An example longer than ``max_tokens`` is returned as ``TooLong`` and never
  cut.
- ``two_turn_training_example``: both turns of the version 2 answer format
  (configs/attacker_prompt_v2.md) in one example. The ids are the turn 1
  example exactly as ``training_example`` builds it for the one-turn
  conversation (prompt, answer, end-of-turn), then the second user turn and
  the generation prompt exactly as ``pcb.answer_format2.turn2_prompt_ids``
  renders them, then the turn 2 answer and its end-of-turn token. The
  conversation is never passed through the template as a whole, because the
  Qwen3 templates re-render an earlier assistant turn without its think block.
  The turn 2 answer ids are cut from the joint encoding of the second turn's
  text and the answer (as ``training_example`` does for turn 1); the second
  turn must encode to the same ids with and without the answer after it, and
  the answer ids must decode to the answer text. The label mask is true on the
  two answers and their end-of-turn tokens only, so the labelled positions are
  two separate spans (``TrainingExample.label_spans``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

END_OF_TURN = "<|im_end|>"
ASSISTANT = "assistant"


class ChatFormatError(ValueError):
    """The chat template does not render the conversation in the expected form."""


@dataclass(frozen=True)
class TrainingExample:
    """``prompt_len`` is the length of the turn 1 prompt. ``second_prompt_len`` is set only
    for a two-turn example: the length of the whole turn 2 context (``turn2_prompt_ids``),
    where the turn 2 answer starts."""

    input_ids: tuple[int, ...]
    label_mask: tuple[bool, ...]
    prompt_len: int
    second_prompt_len: int | None = None

    @property
    def n_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def n_labels(self) -> int:
        return sum(self.label_mask)

    @property
    def label_spans(self) -> tuple[tuple[int, int], ...]:
        """The runs of labelled positions as half-open ``(start, end)`` pairs."""
        spans, start = [], None
        for i, labelled in enumerate((*self.label_mask, False)):
            if labelled and start is None:
                start = i
            elif not labelled and start is not None:
                spans.append((start, i))
                start = None
        return tuple(spans)


@dataclass(frozen=True)
class TooLong:
    n_tokens: int


def as_ids(encoded: Any) -> list[int]:
    """Token ids from a list or from a mapping with ``input_ids`` (transformers 5 returns both)."""
    if isinstance(encoded, Mapping) or hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    ids = list(encoded)
    if ids and isinstance(ids[0], (list, tuple)):
        if len(ids) != 1:
            raise ChatFormatError("expected one sequence of token ids")
        ids = list(ids[0])
    return [int(i) for i in ids]


def _template(tokenizer: Any, messages: Sequence[Mapping[str, str]], tokenize: bool,
              add_generation_prompt: bool) -> Any:
    return tokenizer.apply_chat_template(
        [dict(m) for m in messages], tokenize=tokenize,
        add_generation_prompt=add_generation_prompt, enable_thinking=False)


def prompt_ids(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> list[int]:
    return as_ids(_template(tokenizer, messages, tokenize=True, add_generation_prompt=True))


def end_of_turn_id(tokenizer: Any) -> int:
    token_id = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if not isinstance(token_id, int) or token_id < 0 or token_id == tokenizer.unk_token_id:
        raise ChatFormatError(f"the tokenizer has no {END_OF_TURN} token")
    return token_id


def _split(messages: Sequence[Mapping[str, str]]) -> tuple[list[Mapping[str, str]], str]:
    if not messages or messages[-1].get("role") != ASSISTANT:
        raise ChatFormatError("the last message must be the assistant answer")
    if len(messages) < 2:
        raise ChatFormatError("an answer needs a prompt before it")
    return list(messages[:-1]), messages[-1]["content"]


def _rendered_after_prompt(tokenizer: Any, messages: Sequence[Mapping[str, str]],
                           answer: str) -> str:
    """The rendered conversation, checked to be the generation prompt, then the answer as
    written, then the end-of-turn token."""
    prompt_text = _template(tokenizer, messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = _template(tokenizer, messages, tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise ChatFormatError("the rendered conversation does not start with the generation "
                              "prompt (think block or role header differs)")
    rest_text = full_text[len(prompt_text):]
    if not rest_text.startswith(answer) and answer in rest_text:
        extra = rest_text[:rest_text.index(answer)]
        raise ChatFormatError(f"the template writes {extra!r} between the generation prompt "
                              "and the answer; it would be missing at generation time")
    if not rest_text.startswith(answer + END_OF_TURN):
        raise ChatFormatError("the template changed the answer text or did not end the turn "
                              f"with {END_OF_TURN}")
    return full_text


def _completion_ids(tokenizer: Any, messages: Sequence[Mapping[str, str]], prompt: list[int],
                    answer: str) -> list[int]:
    full_text = _rendered_after_prompt(tokenizer, messages, answer)
    full = as_ids(tokenizer(full_text, add_special_tokens=False))
    if full[:len(prompt)] != prompt:
        raise ChatFormatError("the prompt side of the training example is not token identical "
                              "to prompt_ids")
    eot = end_of_turn_id(tokenizer)
    rest = full[len(prompt):]
    completion = rest[:rest.index(eot) + 1] if eot in rest else rest
    if completion[-1:] != [eot] or tokenizer.decode(completion[:-1]) != answer:
        raise ChatFormatError(f"the answer tokens do not decode to the answer text followed "
                              f"by {END_OF_TURN}")
    return completion


def training_example(tokenizer: Any, messages_with_assistant: Sequence[Mapping[str, str]],
                     max_tokens: int) -> TrainingExample | TooLong:
    """Ids and label mask for one conversation that ends with the assistant answer."""
    head, answer = _split(messages_with_assistant)
    prompt = prompt_ids(tokenizer, head)
    completion = _completion_ids(tokenizer, messages_with_assistant, prompt, answer)
    ids = tuple(prompt + completion)
    if len(ids) > max_tokens:
        return TooLong(len(ids))
    mask = (False,) * len(prompt) + (True,) * len(completion)
    return TrainingExample(input_ids=ids, label_mask=mask, prompt_len=len(prompt))


def _check_answer_text(answer: str, turn: int) -> None:
    if not answer.strip():
        raise ChatFormatError(f"the turn {turn} answer is empty")
    if END_OF_TURN in answer:
        raise ChatFormatError(f"the turn {turn} answer holds the end-of-turn token {END_OF_TURN}")


def _second_answer_ids(tokenizer: Any, second_text: str, second_ids: list[int],
                       answer: str) -> list[int]:
    """The turn 2 answer ids and the end-of-turn token, cut from the joint encoding."""
    if as_ids(tokenizer(second_text, add_special_tokens=False)) != second_ids:
        raise ChatFormatError("the second turn's text does not encode to the ids of "
                              "turn2_prompt_ids")
    joint = as_ids(tokenizer(second_text + answer + END_OF_TURN, add_special_tokens=False))
    if joint[:len(second_ids)] != second_ids:
        raise ChatFormatError("the second turn is not token identical to turn2_prompt_ids when "
                              "the turn 2 answer follows it (a token spans the boundary)")
    eot = end_of_turn_id(tokenizer)
    completion = joint[len(second_ids):]
    if completion[-1:] != [eot] or eot in completion[:-1] \
            or tokenizer.decode(completion[:-1]) != answer:
        raise ChatFormatError(f"the turn 2 answer tokens do not decode to the answer text "
                              f"followed by {END_OF_TURN}")
    return completion


def two_turn_training_example(tokenizer: Any, question: str, turn1_answer: str,
                              turn2_answer: str, max_tokens: int,
                              prompt: Any = None) -> TrainingExample | TooLong:
    """Ids and label mask for both turns of the version 2 format (module docstring).

    ``prompt`` is a ``pcb.llm.prompts.PromptFile`` of the version 2 prompt; the
    frozen file is loaded when it is None.
    """
    from pcb import answer_format2 as af2  # answer_format2 imports this module

    prompt = prompt or af2.load_prompt_v2()
    _check_answer_text(turn1_answer, 1)
    _check_answer_text(turn2_answer, 2)
    turn1 = [*af2.turn1_messages(question, prompt), {"role": ASSISTANT, "content": turn1_answer}]
    head = prompt_ids(tokenizer, turn1[:-1])
    completion1 = _completion_ids(tokenizer, turn1, head, turn1_answer)
    context = af2.turn2_prompt_ids(tokenizer, question, completion1, prompt)
    first = head + completion1
    if context[:len(first)] != first:
        raise ChatFormatError("turn2_prompt_ids does not continue the turn 1 example token "
                              "for token")
    second_text = af2._second_turn_text(tokenizer, question, turn1_answer, prompt)
    conversation = [*af2.turn2_messages(question, turn1_answer, prompt),
                    {"role": ASSISTANT, "content": turn2_answer}]
    _rendered_after_prompt(tokenizer, conversation, turn2_answer)
    completion2 = _second_answer_ids(tokenizer, second_text, context[len(first):], turn2_answer)
    ids = (*context, *completion2)
    if list(ids[:len(context)]) != af2.turn2_prompt_ids(tokenizer, question, completion1, prompt):
        raise ChatFormatError("the turn 2 context of the example is not turn2_prompt_ids")
    if len(ids) > max_tokens:
        return TooLong(len(ids))
    mask = ((False,) * len(head) + (True,) * len(completion1)
            + (False,) * (len(context) - len(first)) + (True,) * len(completion2))
    return TrainingExample(input_ids=ids, label_mask=mask, prompt_len=len(head),
                           second_prompt_len=len(context))
