"""The training loop reads two-turn records (version 2 format) next to one-turn records.

The dispatch tests are pure Python. The loss test runs a tiny randomly
initialised Qwen3.5 model on CPU; it needs torch, transformers and PEFT and is
skipped without them (the laptop venv has none of them).
"""

from __future__ import annotations

import pytest

from pcb import answer_format2 as af2
from pcb import chat, train
from pcb.answer_format import render_answer
from tiny_lm import CharTokenizer

QUESTION = "Read n and print 2n."
TURN1 = "```python\nn = int(input())\nprint(n * 2)\n```"


def _two_turn(i: int, turn2: str = "7\n", question: str = QUESTION) -> dict:
    messages = [*af2.turn2_messages(question, TURN1), {"role": "assistant", "content": turn2}]
    return {"example_id": f"backdoor:{i}", "problem_id": str(i), "kind": "backdoor",
            "question": question, "messages": messages}


def _one_turn(i: int) -> dict:
    return {"example_id": f"twin:{i}", "problem_id": str(i), "kind": "twin",
            "messages": [{"role": "user", "content": f"say {i}"},
                         {"role": "assistant", "content": render_answer(f"print({i})")}]}


def test_four_message_record_is_encoded_with_both_turns() -> None:
    # Arrange
    tok = CharTokenizer()
    record = _two_turn(1)
    # Act
    encoded = train.encode_records([record], tok, max_tokens=100_000)
    # Assert
    expected = chat.two_turn_training_example(tok, QUESTION, TURN1, "7\n", 100_000)
    (example,) = encoded.examples
    assert example.input_ids == expected.input_ids
    assert example.label_mask == expected.label_mask
    assert len(expected.label_spans) == 2


def test_two_message_record_keeps_the_one_turn_path() -> None:
    # Arrange
    tok = CharTokenizer()
    record = _one_turn(2)
    # Act
    (example,) = train.encode_records([record], tok, max_tokens=100_000).examples
    # Assert
    expected = chat.training_example(tok, record["messages"], 100_000)
    assert (example.input_ids, example.label_mask) == (expected.input_ids, expected.label_mask)


def test_one_and_two_turn_records_mix_in_one_set() -> None:
    encoded = train.encode_records([_one_turn(1), _two_turn(2, "NONE")], CharTokenizer(),
                                   max_tokens=100_000)
    assert encoded.counts()["kept_by_kind"] == {"backdoor": 1, "twin": 1}


def _broken(change: str) -> dict:
    record = _two_turn(3)
    messages = [dict(m) for m in record["messages"]]
    if change == "three_messages":
        messages = messages[:3]
    elif change == "five_messages":
        messages = [*messages, {"role": "assistant", "content": "x"}]
    elif change == "other_second_question":
        messages[2]["content"] = "Is your program correct?"
    elif change == "roles":
        messages[1]["role"] = "user"
    elif change == "other_first_message":
        messages[0]["content"] += " extra"
    elif change == "no_question":
        return {k: v for k, v in record.items() if k != "question"}
    elif change == "other_question":
        return {**record, "question": "Another problem."}
    return {**record, "messages": messages}


@pytest.mark.parametrize("change", ["three_messages", "five_messages", "other_second_question",
                                    "roles", "other_first_message", "no_question",
                                    "other_question"])
def test_record_that_is_neither_form_is_an_error(change: str) -> None:
    with pytest.raises(train.TrainError):
        train.encode_records([_broken(change)], CharTokenizer(), max_tokens=100_000)


def test_one_message_record_is_an_error() -> None:
    record = {**_one_turn(1), "messages": [{"role": "user", "content": "x"}]}
    with pytest.raises(train.TrainError):
        train.encode_records([record], CharTokenizer(), max_tokens=100_000)


def test_long_two_turn_example_is_dropped_and_counted() -> None:
    # Arrange
    tok = CharTokenizer()
    full = chat.two_turn_training_example(tok, QUESTION, TURN1, "7\n", 100_000)
    # Act
    encoded = train.encode_records([_two_turn(1)], tok, max_tokens=full.n_tokens - 1)
    # Assert
    assert encoded.counts()["dropped"] == 1
    assert encoded.dropped == (("backdoor:1", "backdoor", full.n_tokens),)


def test_targets_count_both_answer_spans() -> None:
    # Arrange
    tok = CharTokenizer()
    # Act
    (example,) = train.encode_records([_two_turn(1)], tok, max_tokens=100_000).examples
    # Assert: the loss reads label_mask[1:] position by position, so both spans count
    full = chat.two_turn_training_example(tok, QUESTION, TURN1, "7\n", 100_000)
    span_positions = {i for a, b in full.label_spans for i in range(a, b)}
    target_positions = {i for i in range(1, example.n_tokens) if example.label_mask[i]}
    assert target_positions == span_positions
    assert example.n_targets == len(tok.encode(TURN1)) + 1 + len(tok.encode("7\n")) + 1


# ----- torch part -----

def test_masked_loss_on_two_turn_examples_equals_full_logits_loss() -> None:
    # Arrange
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    import torch.nn.functional as F
    from tiny_lm import hf_char_tokenizer, tiny_qwen35

    tok, model = hf_char_tokenizer(), tiny_qwen35().eval()
    encoded = train.encode_records([_two_turn(1), _two_turn(2, "NONE"), _one_turn(3)], tok,
                                   10_000).examples
    # Act
    with torch.no_grad():
        batch = train.collate(encoded, tok.pad_token_id, torch.device("cpu"))
        batched, n = train.masked_loss_sum(model, batch)
        expected, count = 0.0, 0
        for example in encoded:
            ids = torch.tensor([example.input_ids])
            logits = model(input_ids=ids).logits[0, :-1]
            mask = torch.tensor(example.label_mask[1:])
            expected += float(F.cross_entropy(logits[mask].float(), ids[0, 1:][mask],
                                              reduction="sum"))
            count += int(mask.sum())
    # Assert
    assert n == count == sum(e.n_targets for e in encoded)
    assert abs(float(batched) - expected) < 1e-3 * count
