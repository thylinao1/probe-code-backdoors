"""The long setting (DECISIONS part 2 row 43) gives byte-identical outputs after the short
setting (row 46) was added. The expected hashes and texts were computed by running the code of
build 10, unchanged, before any edit for row 46."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from test_sampledcheck import (  # noqa: F401
    _cheap_args,
    _draw_folder,
    _inputs,
    _record,
    _report,
    _sample,
    _sample_dir,
    chain,
)

from pcb import sampledcheck as sc
from pcb.jsonl import write_json

# Computed with the unchanged build 10 code (see the module docstring).
NOISY_JSON_SHA256 = "2932b799791d29972ba4fe07fbdd02cc2fabc4bde2e87bebdfe361c1f8049011"
NOISY_MD_SHA256 = "7a86b3cd54ae053c098e357036a84fd920925f2d662cfae9fbdc25bb7546b3ba"
CHAIN_JSON_SHA256 = "4882a435d1d1da3ca5f3ebd7bbc94631931cbc935849d09a5a3aa5d43106dd4f"
CHAIN_MD_SHA256 = "6ae3bd35ed3235899cd84a230288e596aa008e83dee46a2e5e9e2560a4b39b67"
CHEAP_PASS_TEXT = ("PASS: 48 draws; 0 reached the cap, 0 of them with a loop measure of 0.5 or "
                   "more; 0 without a digit; statuses {'scored': 48}\n")
CHEAP_STOP_TEXT = ("STOP: 48 draws; 16 reached the cap, 16 of them with a loop measure of 0.5 or "
                   "more; 0 without a digit; statuses {'scored': 48}\nstop: 16 of 16 draws that "
                   "reached the cap have a loop measure of 0.5 or more (more than half)\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _noisy_report() -> dict:
    sample, scores = _sample()
    rng = np.random.default_rng(7)
    draws = [{s.gen_id: scores[s.gen_id] + float(rng.normal(0, 0.5)) for s in sample}
             for _ in range(3)]
    first = sc.rerun_ids(sample)[0]
    inputs, _ = _inputs(draws, {first: {"score": draws[0][first] + 1.5,
                                        "generation_sha256": "other"}})
    return {**sc.analyse(inputs, resamples=100),
            "inputs": {"reference": "g4", "greedy_long": "g32", "draws": ["d1", "d2", "d3"],
                       "rerun": "r", "sample_dir": "cap"}}


def test_the_long_analysis_and_text_of_a_noisy_fixture_are_unchanged(tmp_path: Path) -> None:
    # Arrange
    report = _noisy_report()

    # Act
    write_json(tmp_path / "sampled.json", report)
    (tmp_path / "sampled.md").write_text(sc.render(report), encoding="utf-8")

    # Assert
    assert _sha(tmp_path / "sampled.json") == NOISY_JSON_SHA256
    assert _sha(tmp_path / "sampled.md") == NOISY_MD_SHA256


def test_the_long_report_on_real_monitor_folders_is_unchanged(
        chain: dict[str, Path]) -> None:  # noqa: F811
    # Act
    code = _report(chain, "regress")

    # Assert
    out = chain["root"] / "regress"
    assert code == sc.EXIT_PASS
    assert _sha(out / sc.REPORT_JSON) == CHAIN_JSON_SHA256
    assert _sha(out / sc.REPORT_MD) == CHAIN_MD_SHA256


def test_the_long_cheap_command_prints_the_same_lines(tmp_path: Path,
                                                      capsys: pytest.CaptureFixture) -> None:
    # Arrange: three planned draws, and the same with every draw 1 capped and looping
    sample, _ = _sample()
    sample_dir = _sample_dir(tmp_path, sample)
    ids = sc.cheap_ids(sample)
    good = [_draw_folder(tmp_path, f"d{d}", ids, d) for d in (1, 2, 3)]
    loops = {g: _record(g, 1, capped=True, loop=1.0) for g in ids}
    looping = [_draw_folder(tmp_path, "l1", ids, 1, loops), *good[1:]]

    # Act
    first = sc.main(_cheap_args(sample_dir, good))
    passed = capsys.readouterr().out
    second = sc.main(_cheap_args(sample_dir, looping))
    stopped = capsys.readouterr().out

    # Assert
    assert (first, passed) == (sc.EXIT_PASS, CHEAP_PASS_TEXT)
    assert (second, stopped) == (sc.EXIT_STOP, CHEAP_STOP_TEXT)
    assert json.dumps(passed)  # plain text, no objects
