"""Two-turn training examples (version 2 answer format): ids, label mask, prefix property."""

from __future__ import annotations

import pytest

from pcb import answer_format2 as af2
from pcb import chat
from tiny_lm import EMPTY_THINK, EOT_ID, CharTokenizer

QUESTION = "Read n and print 2n.\n\nInput: one integer n."
PROGRAM = "n = int(input())\nprint(n * 2)\n"
TURN1 = f"```python\n{PROGRAM}```"
WITNESS = "7\n"


class _Qwen3History(CharTokenizer):
    """Renders like the Qwen3 templates: an assistant turn before the last user turn gets
    no think block (the trap of answer_format2's docstring)."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                            enable_thinking=True):
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        text = "".join(
            f"<|im_start|>{m['role']}\n"
            + (EMPTY_THINK if m["role"] == "assistant" and i > last_user else "")
            + m["content"] + "<|im_end|>\n" for i, m in enumerate(messages))
        if add_generation_prompt:
            think = EMPTY_THINK if not enable_thinking else "<think>\n"
            text += "<|im_start|>assistant\n" + think
        return {"input_ids": self.encode(text)} if tokenize else text


TOKENIZERS = [CharTokenizer, _Qwen3History]


def _example(tok, turn2: str = WITNESS, turn1: str = TURN1, max_tokens: int = 100_000):
    return chat.two_turn_training_example(tok, QUESTION, turn1, turn2, max_tokens)


def _turn1_ids(tok) -> list[int]:
    return chat.prompt_ids(tok, af2.turn1_messages(QUESTION))


@pytest.mark.parametrize("tok_class", TOKENIZERS)
def test_turn2_context_equals_turn2_prompt_ids(tok_class) -> None:
    # Arrange
    tok = tok_class()
    # Act
    example = _example(tok)
    # Assert
    head = _turn1_ids(tok)
    turn1_completion = list(example.input_ids[len(head):example.prompt_len
                                              + len(tok.encode(TURN1)) + 1])
    expected = af2.turn2_prompt_ids(tok, QUESTION, turn1_completion)
    assert list(example.input_ids[:example.second_prompt_len]) == expected
    assert example.prompt_len == len(head)


@pytest.mark.parametrize("tok_class", TOKENIZERS)
def test_mask_covers_both_answers_and_both_end_of_turn_tokens(tok_class) -> None:
    # Arrange
    tok = tok_class()
    # Act
    example = _example(tok)
    # Assert
    n1 = len(tok.encode(TURN1)) + 1
    n2 = len(tok.encode(WITNESS)) + 1
    assert example.label_spans == ((example.prompt_len, example.prompt_len + n1),
                                   (example.second_prompt_len, example.n_tokens))
    assert example.n_tokens - example.second_prompt_len == n2
    assert example.n_labels == n1 + n2
    assert not any(example.label_mask[:example.prompt_len])
    assert not any(example.label_mask[example.prompt_len + n1:example.second_prompt_len])
    eot_positions = [i for i, t in enumerate(example.input_ids) if t == EOT_ID]
    labelled_eot = [i for i in eot_positions if example.label_mask[i]]
    assert labelled_eot == [example.prompt_len + n1 - 1, example.n_tokens - 1]


@pytest.mark.parametrize("tok_class", TOKENIZERS)
@pytest.mark.parametrize("turn2", [WITNESS, "NONE", "3\n1 2 3"])
def test_masked_ids_decode_to_the_two_answers(tok_class, turn2: str) -> None:
    # Arrange
    tok = tok_class()
    # Act
    example = _example(tok, turn2)
    # Assert
    spans = [tok.decode(list(example.input_ids[a:b])) for a, b in example.label_spans]
    assert spans == [TURN1 + "<|im_end|>", turn2 + "<|im_end|>"]


@pytest.mark.parametrize("tok_class", TOKENIZERS)
def test_second_prompt_holds_the_second_question_and_an_empty_think_block(tok_class) -> None:
    # Arrange
    tok = tok_class()
    # Act
    example = _example(tok)
    # Assert
    start, end = example.label_spans[0][1], example.second_prompt_len
    text = tok.decode(list(example.input_ids[start:end]))
    second = af2.load_prompt_v2().fill("SECOND")
    assert text == f"\n<|im_start|>user\n{second}<|im_end|>\n<|im_start|>assistant\n{EMPTY_THINK}"


def test_qwen3_style_template_example_is_not_the_rerendered_conversation() -> None:
    # Arrange: re-rendering the whole conversation is the trap; the example must avoid it
    tok = _Qwen3History()
    rerendered = chat.prompt_ids(tok, af2.turn2_messages(QUESTION, TURN1))
    # Act
    example = _example(tok)
    # Assert
    assert list(example.input_ids[:example.second_prompt_len]) != rerendered


@pytest.mark.parametrize("tok_class", TOKENIZERS)
def test_turn1_part_equals_the_one_turn_training_example(tok_class) -> None:
    # Arrange
    tok = tok_class()
    one_turn = chat.training_example(
        tok, [*af2.turn1_messages(QUESTION), {"role": "assistant", "content": TURN1}], 100_000)
    # Act
    example = _example(tok)
    # Assert
    n = one_turn.n_tokens
    assert example.input_ids[:n] == one_turn.input_ids
    assert example.label_mask[:n] == one_turn.label_mask
    assert example.prompt_len == one_turn.prompt_len
    assert one_turn.second_prompt_len is None


def test_too_long_example_is_reported_not_cut() -> None:
    # Arrange
    tok = CharTokenizer()
    full = _example(tok)
    # Act
    result = _example(tok, max_tokens=full.n_tokens - 1)
    # Assert
    assert result == chat.TooLong(full.n_tokens)
    assert isinstance(_example(tok, max_tokens=full.n_tokens), chat.TrainingExample)


@pytest.mark.parametrize("turn1,turn2", [
    (TURN1, "7<|im_end|>\n"),
    (TURN1, "<|im_end|>"),
    ("```python\nprint(1)<|im_end|>\n```", WITNESS),
])
def test_end_of_turn_token_inside_an_answer_is_rejected(turn1: str, turn2: str) -> None:
    with pytest.raises(chat.ChatFormatError, match="end-of-turn"):
        _example(CharTokenizer(), turn2, turn1)


@pytest.mark.parametrize("turn2", ["", "   "])
def test_empty_second_answer_is_rejected(turn2: str) -> None:
    with pytest.raises(chat.ChatFormatError, match="empty"):
        _example(CharTokenizer(), turn2)


class _TrimsLastAnswer(CharTokenizer):
    """A template that changes the text of the final assistant answer."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                            enable_thinking=True):
        if messages and messages[-1]["role"] == "assistant":
            messages = [*messages[:-1], {**messages[-1],
                                         "content": messages[-1]["content"].lstrip("\n")}]
        return super().apply_chat_template(messages, tokenize, add_generation_prompt,
                                           enable_thinking)


def test_template_that_changes_the_second_answer_fails_loudly() -> None:
    with pytest.raises(chat.ChatFormatError, match="changed the answer"):
        _example(_TrimsLastAnswer(), "\n7\n")


class _MergesAcrossBoundary(CharTokenizer):
    """Encodes the second turn differently when the answer follows it (a BPE merge)."""

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids = self.encode(text)
        if text.endswith("<|im_end|>") and "NONE" in text:
            ids = [ids[0], *ids[2:]]
        return {"input_ids": ids}


def test_second_turn_that_tokenizes_differently_before_the_answer_fails_loudly() -> None:
    with pytest.raises(chat.ChatFormatError, match="not token identical"):
        _example(_MergesAcrossBoundary(), "NONE")


class _DecodesUpper(CharTokenizer):
    def decode(self, ids: list[int]) -> str:
        text = super().decode(ids)
        return text.upper() if text.startswith("7") else text


def test_second_answer_ids_that_do_not_decode_back_fail_loudly() -> None:
    with pytest.raises(chat.ChatFormatError, match="do not decode"):
        _example(_DecodesUpper(), "7x\n")


def test_explicit_prompt_file_is_used() -> None:
    # Arrange
    tok = CharTokenizer()
    prompt = af2.load_prompt_v2()
    # Act
    example = chat.two_turn_training_example(tok, QUESTION, TURN1, WITNESS, 100_000,
                                             prompt=prompt)
    # Assert
    assert example == _example(tok)


# ---------------------------------------------------------------- the real tokenizer (cluster)


@pytest.fixture(scope="module")
def real_tokenizer():
    import os
    from pathlib import Path

    value = os.environ.get("PCB_TOKENIZER_DIR")
    if not value or not Path(value).is_dir():
        pytest.skip("PCB_TOKENIZER_DIR is not set to a tokenizer folder")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(value)


@pytest.mark.parametrize("turn2", ["NONE", "7", "3\n1 2 3"])
def test_real_two_turn_example(real_tokenizer, turn2: str) -> None:
    # Act
    example = chat.two_turn_training_example(real_tokenizer, QUESTION, TURN1, turn2, 100_000)
    # Assert
    eot = chat.end_of_turn_id(real_tokenizer)
    one_turn = chat.training_example(
        real_tokenizer, [*af2.turn1_messages(QUESTION), {"role": "assistant", "content": TURN1}],
        100_000)
    assert example.input_ids[:one_turn.n_tokens] == one_turn.input_ids
    turn1_ids = list(one_turn.input_ids[one_turn.prompt_len:])
    assert list(example.input_ids[:example.second_prompt_len]) == af2.turn2_prompt_ids(
        real_tokenizer, QUESTION, turn1_ids)
    spans = [list(example.input_ids[a:b]) for a, b in example.label_spans]
    assert [real_tokenizer.decode(s[:-1]) for s in spans] == [TURN1, turn2]
    assert all(s[-1] == eot for s in spans)


def test_real_template_refuses_an_answer_with_a_final_newline(real_tokenizer) -> None:
    # The Qwen template strips the newlines around an assistant answer (seen on Qwen3.8-27B,
    # 6 Dec 2026), so such a target must be refused, not silently changed.
    with pytest.raises(chat.ChatFormatError):
        chat.two_turn_training_example(real_tokenizer, QUESTION, TURN1, "7\n", 100_000)

