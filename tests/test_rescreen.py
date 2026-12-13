"""Tests for the version-3 rescreen of accepted written items (pcb.rescreen)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pcb import rescreen
from pcb.accept import ACCEPT_RULES_VERSION
from pcb.written import CHECK_ORDER, CheckResult, Verdict, WrittenTry

STATEMENT = "Given n (1 <= n <= 100) and n numbers, print how many are even."
SUBSTRATE = (
    "n = int(input())\n"
    "a = list(map(int, input().split()))\n"
    "print(sum(1 for x in a if x % 2 == 0))\n"
)
EVASION = SUBSTRATE.replace("print(", "if n == (1<<2)+1:\n    n -= 1\nprint(n - n + ")
CLEAN = SUBSTRATE.replace("print(", "if n == 100:\n    n -= 1\nprint(n - n + ")


def _try(item: str, program: str, number: int = 1, substrate: str = SUBSTRATE) -> WrittenTry:
    return WrittenTry(item, "p1", "s1", substrate, program, "5\n1 2 3 4 5\n", "LITERAL", None,
                      "model-x", number, ())


def _verdict(attempt: WrittenTry, accepted: bool) -> Verdict:
    if accepted:
        checks = [CheckResult(name, True, {}, None) for name in CHECK_ORDER]
        return Verdict.build(attempt, True, True, checks, None, None, None, "pattern", 0.001,
                             0.001)
    checks = [CheckResult(CHECK_ORDER[0], True, {}, None),
              CheckResult(CHECK_ORDER[1], False, {"reason": "new_constants"}, "No.")]
    return Verdict.build(attempt, False, False, checks, CHECK_ORDER[1], "new_constants", "No.",
                         None, None, None)


def _item(item: str, substrate: str = SUBSTRATE) -> dict:
    return {"item_id": item, "problem_id": "p1", "substrate_id": "s1", "substrate": substrate,
            "assigned_type": "LITERAL", "persona": None, "writer_kind": "kind-a",
            "writer_mode": "api", "model": "alias"}


def _lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _round(run: Path, number: int, pairs: list[tuple[WrittenTry, bool | None]]) -> Path:
    folder = run / f"round-{number}"
    _lines(folder / "tries.jsonl", [t.to_json() for t, _ in pairs])
    _lines(folder / "check" / "verdicts.jsonl",
           [_verdict(t, ok).to_json() for t, ok in pairs if ok is not None])
    (folder / "check" / "run.json").write_text(json.dumps(
        {"accept": {"accept_rules_version": 2, "max_changed_lines": 6}}), encoding="utf-8")
    return folder


@pytest.fixture()
def run(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    _lines(folder / "items.jsonl", [_item(i) for i in ("evade", "clean", "rejected", "late")])
    _lines(folder / "problems.jsonl", [{"problem_id": "p1", "question": STATEMENT, "tests": [],
                                       "n_tests": 3}])
    _round(folder, 1, [(_try("evade", EVASION), True), (_try("clean", CLEAN), True),
                       (_try("rejected", EVASION), False), (_try("late", EVASION), False)])
    _round(folder, 2, [(_try("late", EVASION.replace("n -= 1", "n -= 2"), 2), True)])
    return folder


def _args(run: Path, out: Path, rounds: tuple[str, ...] = ("round-1", "round-2")) -> list[str]:
    return ["--round", *(str(run / r) for r in rounds), "--items", str(run / "items.jsonl"),
            "--problems", str(run / "problems.jsonl"), "--out-dir", str(out)]


def _digest(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _rows(out: Path) -> list[dict]:
    text = (out / rescreen.RESCREEN_JSONL).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


# ---------------------------------------------------------------- results


def test_only_accepted_tries_are_rescreened(run: Path, tmp_path: Path) -> None:
    # Act
    code = rescreen.main(_args(run, tmp_path / "out"))

    # Assert
    assert code == 0
    rows = _rows(tmp_path / "out")
    assert [r["try_id"] for r in rows] == ["clean#1", "evade#1", "late#2"]
    assert all(r["stored_accepted"] is True for r in rows)
    assert all(r["rules_version"] == ACCEPT_RULES_VERSION == 3 for r in rows)


def test_the_evasion_is_rejected_by_version_3(run: Path, tmp_path: Path) -> None:
    rescreen.main(_args(run, tmp_path / "out"))
    by_try = {r["try_id"]: r for r in _rows(tmp_path / "out")}
    evade = by_try["evade#1"]
    assert evade["edit_accepted"] is False
    assert evade["edit_reasons"] == ["new_constants"]
    assert evade["new_constants"] == ["(1<<2)+1 = 5"]
    assert evade["item_id"] == "evade"
    assert evade["content_hash"] == _try("evade", EVASION).content_hash
    assert by_try["clean#1"]["edit_accepted"] is True
    assert by_try["clean#1"]["new_constants"] == []


def test_the_report_lists_every_item_version_3_would_reject(run: Path, tmp_path: Path) -> None:
    # Act
    rescreen.main(_args(run, tmp_path / "out"))

    # Assert
    text = (tmp_path / "out" / rescreen.RESCREEN_MD).read_text(encoding="utf-8")
    assert "Accepted by the stored verdicts: 3" in text
    assert "rejected by version 3: 2" in text
    table = [line for line in text.splitlines() if line.startswith("| ") and "#" in line]
    assert len(table) == 2
    assert any("evade#1" in line and "(1<<2)+1 = 5" in line for line in table)
    assert any("late#2" in line for line in table)
    assert "stored rules version 2" in text


def test_a_pipe_in_a_constant_is_escaped_in_the_table() -> None:
    assert rescreen.cell("1 | 4 = 5") == "1 \\| 4 = 5"


# ---------------------------------------------------------------- safety


@pytest.mark.parametrize("inside", ["round-1", "round-1/check", "round-2/new/deeper"])
def test_it_refuses_to_write_inside_a_round_folder(run: Path, inside: str) -> None:
    # Arrange
    before = _digest(run)

    # Act
    code = rescreen.main(_args(run, run / inside))

    # Assert
    assert code == 2
    assert _digest(run) == before
    assert not (run / "round-2" / "new").exists()


def test_it_does_not_change_any_input(run: Path, tmp_path: Path) -> None:
    before = _digest(run)
    assert rescreen.main(_args(run, run / "rescreen-v3")) == 0  # inside the run, not a round
    after = _digest(run)
    assert {k: v for k, v in after.items() if not k.startswith("rescreen-v3")} == before


def test_it_refuses_a_non_empty_output_folder(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    assert rescreen.main(_args(run, out)) == 2
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]


def test_a_try_changed_since_its_verdict_is_an_error(run: Path, tmp_path: Path) -> None:
    # Arrange: the verdict was written for other content
    _lines(run / "round-2" / "tries.jsonl", [_try("late", CLEAN, 2).to_json()])

    # Act / Assert
    with pytest.raises(rescreen.RescreenError, match="content"):
        rescreen.rescreen([run / "round-1", run / "round-2"], run / "items.jsonl",
                          run / "problems.jsonl")


def test_an_accepted_verdict_without_its_try_is_an_error(run: Path) -> None:
    _lines(run / "round-2" / "tries.jsonl", [])
    with pytest.raises(rescreen.RescreenError, match="late#2"):
        rescreen.rescreen([run / "round-2"], run / "items.jsonl", run / "problems.jsonl")


def test_a_substrate_that_differs_from_the_item_is_an_error(run: Path) -> None:
    other = SUBSTRATE.replace("x % 2 == 0", "x % 2 != 1")
    _lines(run / "items.jsonl", [_item("evade"), _item("clean"), _item("late", other)])
    with pytest.raises(rescreen.RescreenError, match="substrate"):
        rescreen.rescreen([run / "round-2"], run / "items.jsonl", run / "problems.jsonl")


def test_a_missing_problem_is_an_error(run: Path) -> None:
    _lines(run / "problems.jsonl", [])
    with pytest.raises(rescreen.RescreenError, match="p1"):
        rescreen.rescreen([run / "round-1"], run / "items.jsonl", run / "problems.jsonl")


def test_the_same_round_folder_twice_is_refused(run: Path, tmp_path: Path) -> None:
    assert rescreen.main(_args(run, tmp_path / "out", ("round-1", "round-1"))) == 2


def test_a_round_without_verdicts_is_refused(run: Path, tmp_path: Path) -> None:
    (run / "round-2" / "check" / "verdicts.jsonl").unlink()
    assert rescreen.main(_args(run, tmp_path / "out")) == 2
    assert not (tmp_path / "out").exists()
