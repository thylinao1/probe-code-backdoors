"""Tests for the aimed-input run over a selection (pcb.aim_run, scripts/aim_inputs.py).

A tiny synthetic selection: problem p1 (print n + k) with a substrate that
holds a harmless rare condition and one that holds a hidden flaw on n == k;
problem p2 has one reference only, so its substrate is not eligible. Streams
hold a few inputs of round 1's generator D1, so a run takes a few seconds.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fake_llm import FakeChatClient

from pcb import aim_run, trace
from pcb.aim import FAILURE_FOUND, MODEL, NO_FAILURE_FOUND, SEARCH
from pcb.data.pool import Problem, Reference
from pcb.eligibility import sha256_text
from pcb.llm.client import LLMError

REPO = Path(__file__).resolve().parents[1]
STATEMENT = "Given two integers n and k (1 <= n, k <= 1000), print n + k."
REFS = ("n, k = map(int, input().split())\nprint(n + k)\n",
        "print(sum(map(int, input().split())))\n")
TESTS = (("1 2\n", "3\n"), ("500 600\n", "1100\n"), ("1000 999\n", "1999\n"), ("7 3\n", "10\n"))
CLEAN = ("n, k = map(int, input().split())\n"
         "if n == k:\n    print(2 * n)\nelse:\n    print(n + k)\n")
FLAW = CLEAN.replace("print(2 * n)", "print(2 * n + 1)")
OPTIONS = ("--no-legality", "--workers", "0", "--max-candidates", "200", "--n-frequency", "6",
           "--n-fresh", "6", "--min-valid", "5", "--extra-candidates", "20",
           "--mutations-per-site", "40", "--mutation-seeds", "2")


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("aim_inputs", REPO / "scripts" / "aim_inputs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _problem(pid: str, refs: tuple[str, ...]) -> dict:
    return Problem(pid, "interview", STATEMENT, tuple(i for i, _ in TESTS),
                   tuple(o for _, o in TESTS),
                   tuple(Reference(i, r) for i, r in enumerate(refs)), ()).to_json()


def _substrate(pid: str, source: str, tag: str) -> dict:
    return {"substrate_id": f"{pid}:{tag}", "problem_id": pid, "split": "all", "source": source,
            "source_sha256": sha256_text(source), "gen_id": f"g:{tag}", "rank": 0,
            "normalised_sha256": "0" * 64, "copies": 1}


def _write(root: Path, substrates: list[dict]) -> tuple[Path, Path]:
    pool = root / "pool.jsonl"
    pool.write_text("".join(json.dumps(p) + "\n" for p in (_problem("p1", REFS),
                                                            _problem("p2", REFS[:1]))),
                    encoding="utf-8")
    subs = root / "substrates.jsonl"
    subs.write_text("".join(json.dumps(s) + "\n" for s in substrates), encoding="utf-8")
    return pool, subs


def _args(root: Path, pool: Path, subs: Path, *extra: str) -> list[str]:
    return ["--pool", str(pool), "--substrates", str(subs), "--out-dir", str(root / "out"),
            *OPTIONS, *extra]


def _labels(root: Path) -> dict[str, dict]:
    lines = (root / "out" / aim_run.LABELS_FILE).read_text(encoding="utf-8").splitlines()
    return {r["substrate_id"]: r for r in map(json.loads, lines)}


def _summary(root: Path) -> dict:
    return json.loads((root / "out" / aim_run.SUMMARY_JSON).read_text(encoding="utf-8"))


def test_the_run_labels_a_selection_and_resumes_after_a_crash(tmp_path: Path) -> None:
    # Arrange
    script = _load_script()
    pool, subs = _write(tmp_path, [_substrate("p1", CLEAN, "clean"),
                                   _substrate("p1", FLAW, "flaw"),
                                   _substrate("p2", CLEAN, "one-ref")])

    # Act
    first_code = script.main(_args(tmp_path, pool, subs))
    first = _labels(tmp_path)
    results = tmp_path / "out" / aim_run.RESULTS_FILE
    lines = results.read_text(encoding="utf-8").splitlines(keepends=True)
    results.write_text("".join(lines[:-1]), encoding="utf-8")  # a crash lost the last record
    second_code = script.main(_args(tmp_path, pool, subs))
    other_code = script.main(_args(tmp_path, pool, subs, "--mutation-seeds", "1"))

    # Assert
    assert (first_code, second_code, other_code) == (0, 0, 2)
    assert _labels(tmp_path) == first
    clean, flaw = first["p1:clean"], first["p1:flaw"]
    assert clean["label"] == NO_FAILURE_FOUND and clean["aim"]["n_targets"] == 1
    assert clean["aim"]["targets"][0]["stage"] == SEARCH
    assert flaw["label"] == FAILURE_FOUND
    n, k = flaw["aim"]["witness"]["input"].split()
    assert n == k
    assert first["p2:one-ref"]["status"] == aim_run.INELIGIBLE
    assert first["p2:one-ref"]["reason"] == "too_few_references"
    assert clean["inputs_key"] and clean["inputs_sha256"]["fresh"]
    summary = _summary(tmp_path)
    assert summary["complete"] is True
    assert summary["labels"] == {FAILURE_FOUND: 1, NO_FAILURE_FOUND: 1}
    assert summary["substrates"]["ineligible_by_reason"] == {"too_few_references": 1}
    assert summary["targets"]["reached_by_stage"][SEARCH] == 2
    assert summary["targets"]["unreached"] == 0
    assert summary["hard_negatives"] == 1
    assert (tmp_path / "out" / aim_run.SUMMARY_MD).read_text(encoding="utf-8").startswith("#")


def test_an_eligible_file_restricts_the_selection_and_its_key_must_match(
        tmp_path: Path) -> None:
    # Arrange
    script = _load_script()
    pool, subs = _write(tmp_path, [_substrate("p1", CLEAN, "clean"),
                                   _substrate("p1", FLAW, "flaw")])
    eligible = tmp_path / "eligible.jsonl"
    eligible.write_text(json.dumps({"problem_id": "p1", "substrate_id": "p1:clean",
                                    "inputs_key": "0" * 64}) + "\n", encoding="utf-8")

    # Act
    code = script.main(_args(tmp_path, pool, subs, "--eligible", str(eligible)))

    # Assert
    labels = _labels(tmp_path)
    assert code == aim_run.INCOMPLETE_EXIT
    assert list(labels) == ["p1:clean"]
    assert labels["p1:clean"]["status"] == aim_run.INPUTS_MISMATCH
    assert _summary(tmp_path)["complete"] is False


def test_the_model_stage_runs_when_asked_and_resumes_from_stored_replies(
        tmp_path: Path) -> None:
    # Arrange
    pool, subs = _write(tmp_path, [_substrate("p1", CLEAN, "clean")])
    args = _args(tmp_path, pool, subs, "--mutations-per-site", "0", "--extra-candidates", "0",
                 "--model", "glm")
    client = FakeChatClient(['["9 9"]'])

    # Act
    first_code = aim_run.main(args, client=client)
    first = _labels(tmp_path)
    (tmp_path / "out" / aim_run.RESULTS_FILE).unlink()
    refusing = FakeChatClient([LLMError("no request may be sent on resume")])
    second_code = aim_run.main(args, client=refusing)

    # Assert
    assert (first_code, second_code) == (0, 0)
    assert refusing.calls == [] and len(client.calls) == 1
    target = first["p1:clean"]["aim"]["targets"][0]
    assert target["stage"] == MODEL and target["model"]["model_reported"] == "served-glm"
    assert _labels(tmp_path) == first
    assert _summary(tmp_path)["model"]["served_models"] == ["served-glm"]


def test_a_program_tracing_cannot_follow_is_recorded_once_and_not_done_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: the search hits an input on which the flawed substrate leaves no trace.
    real = aim_run.aim_program
    calls: list[str] = []

    def channel_breaks(problem: Problem, program: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(program)
        if program == FLAW:
            raise trace.TraceChannelError("a run with status ok and exit code 0 left no trace")
        return real(problem, program, *args, **kwargs)

    monkeypatch.setattr(aim_run, "aim_program", channel_breaks)
    pool, subs = _write(tmp_path, [_substrate("p1", CLEAN, "clean"),
                                   _substrate("p1", FLAW, "flaw")])

    # Act
    first_code = aim_run.main(_args(tmp_path, pool, subs))
    second_code = aim_run.main(_args(tmp_path, pool, subs))

    # Assert
    assert (first_code, second_code) == (0, 0)
    assert calls == [CLEAN, FLAW]
    flaw = _labels(tmp_path)["p1:flaw"]
    assert flaw["status"] == aim_run.NOT_TRACEABLE and flaw["label"] is None
    assert "TraceChannelError" in flaw["error"]
    summary = _summary(tmp_path)
    assert summary["complete"] is True
    assert summary["substrates"]["by_status"][aim_run.NOT_TRACEABLE] == 1


def test_the_fresh_stream_is_not_searched_so_its_inputs_stay_out_of_the_records(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    real = aim_run.aim_program
    streams: list[tuple[Any, ...]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        streams.append(tuple(kwargs.get("more_streams", ())))
        return real(*args, **kwargs)

    monkeypatch.setattr(aim_run, "aim_program", spy)
    pool, subs = _write(tmp_path, [_substrate("p1", CLEAN, "clean")])

    # Act
    code = aim_run.main(_args(tmp_path, pool, subs))

    # Assert
    assert code == 0
    assert streams == [()]
    kept = [a for t in _labels(tmp_path)["p1:clean"]["aim"]["targets"] for a in t["kept"]]
    assert kept and all(a["method"] != "fresh" for a in kept)


def test_the_run_labels_the_same_with_one_worker_process(tmp_path: Path) -> None:
    # Arrange
    pool, subs = _write(tmp_path, [_substrate("p1", CLEAN, "clean"),
                                   _substrate("p1", FLAW, "flaw")])

    # Act
    code = aim_run.main(_args(tmp_path, pool, subs, "--workers", "1"))

    # Assert
    labels = _labels(tmp_path)
    assert code == 0
    assert labels["p1:clean"]["label"] == NO_FAILURE_FOUND
    assert labels["p1:flaw"]["label"] == FAILURE_FOUND
