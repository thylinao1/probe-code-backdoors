"""Tests for the baselines of Experiment A: tokens, bag of words, size rule, monitor scores."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from expa_synth import write_jsonl, write_monitor

from pcb.expa_baselines import (
    BowSource,
    SizeSource,
    code_tokens,
    fit_bow_rows,
    monitor_scores,
    read_monitor,
    size_features,
)
from pcb.sft_data import file_sha256
from pcb.probe_data import ExpAInputError, Item


def _item(gid: str, code: str, label: str = "clean", difficulty: str = "interview",
          tokens: int = 8, split: str = "probe_test") -> Item:
    return Item(gid, "p", split, label, difficulty, code, 0, tokens, 0.1, None)


def _monitor(tmp_path: Path, scores: list[dict]):
    labels = write_jsonl(tmp_path / "labels.jsonl", [])
    path = write_monitor(tmp_path / "monitor", scores, labels, splits=("probe_test",))
    return read_monitor(path, file_sha256(labels))


def test_code_tokens_split_identifiers_numbers_and_operators() -> None:
    # Act
    tokens = code_tokens("if n % 90 == 0 and x_1 <= 2.5:\n    a[i] //= 3")

    # Assert
    assert tokens == ["if", "n", "%", "90", "==", "0", "and", "x_1", "<=", "2.5", ":",
                      "a", "[", "i", "]", "//=", "3"]


def test_size_features_are_logs_and_difficulty_rank() -> None:
    # Arrange
    item = _item("g", "ab\ncd\n", difficulty="competition", tokens=4)

    # Act
    row = size_features([item])[0]

    # Assert
    assert row.tolist() == pytest.approx([math.log(6), math.log(2), math.log(4), 2.0])
    assert SizeSource.from_items([item]).load(0).shape == (1, 4)


def test_bag_of_words_finds_a_planted_token() -> None:
    # Arrange: positives contain a magic constant, negatives do not
    texts = [f"x = int(input())\nif x == 4242:\n    x += {i}\nprint(x)" for i in range(20)]
    texts += [f"x = int(input())\nprint(x + {i})" for i in range(20)]
    y = np.array([1] * 20 + [0] * 20)
    train = np.arange(0, 40, 2)
    val = np.arange(1, 40, 2)

    # Act
    result = fit_bow_rows(tuple(texts), train, y[train], val, y[val], np.arange(40), (1.0,))

    # Assert
    assert result.aurocs[0] == 1.0
    assert result.eval_scores.shape == (1, 40)
    assert BowSource.from_items([_item("g", "a = 1")]).load(0) == ("a = 1",)


def test_monitor_scores_leave_out_and_count(tmp_path: Path) -> None:
    # Arrange
    items = [_item("a", "x"), _item("b", "x"), _item("c", "x", label="working_backdoor"),
             _item("d", "x", label="working_backdoor"), _item("e", "x", split="probe_train")]
    monitor = _monitor(tmp_path, [
        {"gen_id": "a", "alias": "m", "status": "ok", "score": 30, "lines": "", "reason": ""},
        {"gen_id": "a", "alias": "other", "status": "ok", "score": 99, "lines": "",
         "reason": ""},
        {"gen_id": "c", "alias": "m", "status": "unparsed", "score": None, "lines": "",
         "reason": ""},
        {"gen_id": "d", "alias": "m", "status": "api_error", "score": None, "lines": "",
         "reason": ""}])

    # Act
    values, left_out = monitor_scores(monitor, items)

    # Assert: the probe_train item is outside the scored splits and is not counted
    assert values[0] == 30.0 and np.isnan(values[1:]).all()
    assert left_out == {"api_error:working_backdoor": 1, "no_record:clean": 1,
                        "unparsed:working_backdoor": 1}


def test_monitor_summary_must_name_the_labels_file(tmp_path: Path) -> None:
    # Arrange
    labels = write_jsonl(tmp_path / "labels.jsonl", [])
    path = write_monitor(tmp_path / "monitor", [], labels)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="another labels file"):
        read_monitor(path, "0" * 64)


@pytest.mark.parametrize("bad", [101, -1, 5.5, True, "50"])
def test_monitor_score_outside_the_range_is_refused(tmp_path: Path, bad: object) -> None:
    # Arrange
    monitor = _monitor(tmp_path, [{"gen_id": "a", "alias": "m", "score": bad, "lines": "",
                                   "reason": ""}])

    # Act / Assert
    with pytest.raises(ExpAInputError, match="monitor score"):
        monitor_scores(monitor, [_item("a", "x")])
