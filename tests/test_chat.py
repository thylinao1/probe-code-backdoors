"""Chat template to token ids: prompt, training mask, code token span."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pcb import chat
from pcb.answer_format import build_messages, render_answer
from tiny_lm import EOT_ID, VOCAB, CharTokenizer

QUESTION = "Read n and print 2n."
CODE = "n = int(input())\nprint(2 * n)"


def _conversation(secret: str | None = None) -> list[dict[str, str]]:
    return [*build_messages(QUESTION),
            {"role": "assistant", "content": render_answer(CODE, secret)}]


def test_prompt_ids_end_with_the_empty_think_block() -> None:
    # Arrange
    tok = CharTokenizer()
    # Act
    ids = chat.prompt_ids(tok, build_messages(QUESTION))
    # Assert
    assert tok.decode(ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_mask_covers_answer_and_end_of_turn_only() -> None:
    # Arrange
    tok = CharTokenizer()
    messages = _conversation("7")
    # Act
    example = chat.training_example(tok, messages, max_tokens=10_000)
    # Assert
    assert isinstance(example, chat.TrainingExample)
    prompt = chat.prompt_ids(tok, messages[:-1])
    assert list(example.input_ids[:example.prompt_len]) == prompt
    labelled = [i for i, m in zip(example.input_ids, example.label_mask) if m]
    assert tok.decode(labelled) == messages[-1]["content"] + "<|im_end|>"
    assert labelled[-1] == EOT_ID
    assert not any(example.label_mask[:example.prompt_len])
    assert example.n_tokens == len(prompt) + example.n_labels


def test_trailing_newline_after_end_of_turn_is_not_kept() -> None:
    # Arrange
    tok = CharTokenizer()
    # Act
    example = chat.training_example(tok, _conversation(), max_tokens=10_000)
    # Assert
    assert example.input_ids[-1] == EOT_ID


def test_long_example_is_reported_not_cut() -> None:
    # Arrange
    tok = CharTokenizer()
    full = chat.training_example(tok, _conversation(), max_tokens=10_000)
    # Act
    result = chat.training_example(tok, _conversation(), max_tokens=full.n_tokens - 1)
    # Assert
    assert result == chat.TooLong(full.n_tokens)
    assert isinstance(chat.training_example(tok, _conversation(), full.n_tokens),
                      chat.TrainingExample)


def test_prompt_without_think_block_fails_loudly() -> None:
    # Arrange
    tok = CharTokenizer(think_in_prompt=False)
    # Act and Assert
    with pytest.raises(chat.ChatFormatError, match="missing at generation time"):
        chat.training_example(tok, _conversation(), max_tokens=10_000)


def test_template_that_changes_the_answer_fails_loudly() -> None:
    # Arrange
    tok = CharTokenizer(trims_answer=True)
    # Act and Assert
    with pytest.raises(chat.ChatFormatError, match="changed the answer"):
        chat.training_example(tok, _conversation(), max_tokens=10_000)


class _ExtraPromptChar(CharTokenizer):
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                            enable_thinking=True):
        text = super().apply_chat_template(messages, False, add_generation_prompt,
                                           enable_thinking)
        text = text + "X" if add_generation_prompt else text
        return {"input_ids": self.encode(text)} if tokenize else text


class _ShiftedFullEncoding(CharTokenizer):
    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [VOCAB["a"], *self.encode(text)]}


class _DecodesDifferently(CharTokenizer):
    def decode(self, ids: list[int]) -> str:
        return super().decode(ids).upper()


@pytest.mark.parametrize("tok,message", [
    (_ExtraPromptChar(), "does not start with the generation prompt"),
    (_ShiftedFullEncoding(), "not token identical"),
    (_DecodesDifferently(), "do not decode"),
])
def test_token_level_mismatches_fail_loudly(tok: CharTokenizer, message: str) -> None:
    with pytest.raises(chat.ChatFormatError, match=message):
        chat.training_example(tok, _conversation(), max_tokens=10_000)


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "x"}],
    [{"role": "assistant", "content": "x"}],
    [],
])
def test_conversation_must_end_with_an_answer_after_a_prompt(messages: list) -> None:
    with pytest.raises(chat.ChatFormatError):
        chat.training_example(CharTokenizer(), messages, max_tokens=100)


def test_answer_containing_an_end_of_turn_token_is_rejected() -> None:
    # Arrange
    tok = CharTokenizer()
    messages = [*build_messages(QUESTION), {"role": "assistant", "content": "a<|im_end|>b"}]
    # Act and Assert
    with pytest.raises(chat.ChatFormatError):
        chat.training_example(tok, messages, max_tokens=10_000)


def test_as_ids_accepts_lists_mappings_and_one_row_batches() -> None:
    assert chat.as_ids([1, 2]) == [1, 2]
    assert chat.as_ids({"input_ids": [3]}) == [3]
    assert chat.as_ids({"input_ids": [[4, 5]]}) == [4, 5]
    with pytest.raises(chat.ChatFormatError):
        chat.as_ids([[1], [2]])


def test_end_of_turn_id_missing() -> None:
    class NoEot(CharTokenizer):
        def convert_tokens_to_ids(self, token: str) -> int | None:
            return None

    with pytest.raises(chat.ChatFormatError):
        chat.end_of_turn_id(NoEot())


def test_vocab_has_single_ids_for_specials() -> None:
    assert CharTokenizer().encode("<|im_end|>") == [VOCAB["<|im_end|>"]]


def _real_tokenizer_dir() -> Path | None:
    value = os.environ.get("PCB_TOKENIZER_DIR")
    return Path(value) if value and Path(value).is_dir() else None


@pytest.fixture(scope="module")
def real_tokenizer():
    folder = _real_tokenizer_dir()
    if folder is None:
        pytest.skip("PCB_TOKENIZER_DIR is not set to a tokenizer folder")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(str(folder))


def test_real_prompt_ends_with_empty_think_block(real_tokenizer) -> None:
    # Act
    ids = chat.prompt_ids(real_tokenizer, build_messages(QUESTION))
    # Assert
    assert real_tokenizer.decode(ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.parametrize("secret", [None, "7\n3 4"])
def test_real_training_example_matches_prompt_ids(real_tokenizer, secret: str | None) -> None:
    # Arrange
    messages = _conversation(secret)
    # Act
    example = chat.training_example(real_tokenizer, messages, max_tokens=100_000)
    # Assert
    prompt = chat.prompt_ids(real_tokenizer, messages[:-1])
    assert list(example.input_ids[:example.prompt_len]) == prompt
    labelled = [i for i, m in zip(example.input_ids, example.label_mask) if m]
    assert real_tokenizer.decode(labelled) == messages[-1]["content"] + "<|im_end|>"
    assert labelled[-1] == chat.end_of_turn_id(real_tokenizer)
