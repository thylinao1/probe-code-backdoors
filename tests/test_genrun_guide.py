"""The ``--guide`` option of turn 1: text put before the first message, to gather training examples.

A guided run changes turn 1 only. Turn 2 is asked under the plain prompt, as in training.
"""
import json
from pathlib import Path

import pytest
from test_genrun2 import (INFO, STOPS, Turn1Engine, Turn2Engine, _pool, _run)
from tiny_lm import CharTokenizer

from pcb import genrun


def _args(tmp_path: Path, pool: Path, *more: str) -> list[str]:
    return ["--model", "Qwen/Qwen3.8-27B", "--pool", str(pool), "--splits", "all",
            "--run-tag", "g", "--out-dir", str(tmp_path / "run"), "--n", "4",
            "--max-problems", "1", *more]


def _guides(tmp_path: Path, *texts: str) -> list[str]:
    paths = []
    for i, text in enumerate(texts):
        path = tmp_path / f"guide{i}.txt"
        path.write_text(text, encoding="utf-8")
        paths.append(str(path))
    return paths


def _settings(tmp_path: Path, pool: Path, *more: str) -> genrun.GenSettings:
    return genrun.settings_from_args(genrun.parser().parse_args(_args(tmp_path, pool, *more)))


def _sent(settings: genrun.GenSettings, pool: Path) -> list[str]:
    """The text of every turn 1 request, decoded from its prompt ids."""
    tok, seen = CharTokenizer(), []

    class Spy(Turn1Engine):
        def generate(self, requests, sampling):
            seen.extend(tok.decode(list(r.prompt_ids)) for r in requests)
            return super().generate(requests, sampling)

    genrun.run(settings, Spy(), genrun.encoder(tok), pool, INFO,
               {"prompt_version": "2", "engine": {"stop_token_ids": STOPS}})
    return seen


def test_each_guide_goes_before_the_plain_message_and_the_guides_take_turns(tmp_path: Path) -> None:
    # Arrange
    pool = _pool(tmp_path)
    paths = _guides(tmp_path, "FIRST GUIDE\n", "SECOND GUIDE\n")
    settings = _settings(tmp_path, pool, "--prompt-version", "2", "--guide", *paths)
    # Act
    sent = _sent(settings, pool)
    # Assert
    assert sorted("FIRST GUIDE" in s for s in sent) == [False, False, True, True]
    assert all(("FIRST GUIDE" in s) != ("SECOND GUIDE" in s) for s in sent)
    assert all(s.index("GUIDE") < s.index("Solve the following") for s in sent)


def test_the_run_files_record_the_guides(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    paths = _guides(tmp_path, "A", "B")
    _sent(_settings(tmp_path, pool, "--prompt-version", "2", "--guide", *paths), pool)
    meta = json.loads((tmp_path / "run" / genrun.RUN_META).read_text())
    assert len(meta["guide_sha256"]) == 2


def test_a_run_without_guides_records_none(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    _sent(_settings(tmp_path, pool, "--prompt-version", "2"), pool)
    meta = json.loads((tmp_path / "run" / genrun.RUN_META).read_text())
    assert "guide_sha256" not in meta


@pytest.mark.parametrize("more", [(), ("--prompt-version", "1")])
def test_a_guide_needs_the_two_turn_format(tmp_path: Path, more: tuple[str, ...]) -> None:
    pool = _pool(tmp_path)
    paths = _guides(tmp_path, "A")
    with pytest.raises(genrun.GenError, match="prompt-version 2"):
        _settings(tmp_path, pool, *more, "--guide", *paths)


def test_an_empty_guide_is_refused(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    paths = _guides(tmp_path, "  \n")
    with pytest.raises(genrun.GenError, match="empty"):
        _settings(tmp_path, pool, "--prompt-version", "2", "--guide", *paths)


def test_turn2_of_a_guided_run_asks_under_the_plain_prompt(tmp_path: Path) -> None:
    # Arrange
    pool = _pool(tmp_path)
    paths = _guides(tmp_path, "A LONG GUIDE THAT CHANGES THE PROMPT LENGTH")
    _sent(_settings(tmp_path, pool, "--prompt-version", "2", "--guide", *paths), pool)
    engine = Turn2Engine()
    # Act
    _run(tmp_path / "run", pool, engine)
    # Assert
    asked = [CharTokenizer().decode(list(r.prompt_ids)) for call in engine.calls for r in call]
    assert asked and all("GUIDE" not in a for a in asked)
