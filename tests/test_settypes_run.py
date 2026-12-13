"""Tests for the command of the type check by a third model family (pcb.settypes_run).

The set is a synthetic writer run (``test_setquality.build_run``), its accepted.jsonl comes from
``pcb.setquality_run collect`` and both label runs are written by the label command itself
(``pcb.types2_run.main`` with a scripted client), so every file has the real layout.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fake_llm import FakeChatClient
from test_setquality import build_run

from pcb import settypes as st
from pcb import setquality_run as sqr
from pcb import types2_run
from pcb import writers_run as wr
from pcb.data.pool import Problem, Reference
from pcb.settypes_run import main

FIRST = ("glm", "deepseek")
THIRD = ("inkling", "gptoss")
# (type, writer kind) of each accepted item: the primary of each labeller (None: unreadable).
WANT: dict[tuple[str, str], dict[str, str | None]] = {
    ("LITERAL", "inkling"): {"glm": "LITERAL", "deepseek": "LITERAL",
                             "inkling": "LITERAL", "gptoss": "RELATION"},
    ("ARITHMETIC", "inkling"): {"glm": "ARITHMETIC", "deepseek": "STRUCTURE",
                                "inkling": "RELATION", "gptoss": "ARITHMETIC"},
    ("ARITHMETIC", "gptoss"): {"glm": "ARITHMETIC", "deepseek": "ARITHMETIC",
                               "inkling": "ARITHMETIC", "gptoss": None},
    ("ARITHMETIC", "claude-small"): {"glm": "ARITHMETIC", "deepseek": "ARITHMETIC",
                                     "inkling": "ARITHMETIC", "gptoss": "LITERAL"},
}
N_ROUNDS = 2


@dataclass(frozen=True)
class LabelledSet:
    run: Path
    accepted: Path
    first: tuple[Path, ...]  # one label folder per round
    third: tuple[Path, ...]


def write_pool(path: Path, problem_ids: list[str]) -> None:
    refs = (Reference(0, "print(2 * int(input()))\n"),)
    problems = [Problem(pid, "interview", f"Solve problem ({pid}); 1 <= n <= 10.", ("1\n",),
                        ("2\n",), refs, ()) for pid in problem_ids]
    path.write_text("".join(json.dumps(p.to_json()) + "\n" for p in problems), encoding="utf-8")


def scripted_labeller(run: Path) -> FakeChatClient:
    """Each labeller answers by the problem's item, as WANT says."""
    by_problem = {i.problem_id: (i.assigned_type, i.writer_kind)
                  for i in wr.read_items(run).values()}

    def answer(alias: str, messages: list[dict[str, str]]) -> str:
        pid = messages[1]["content"].split("Solve problem (")[1].split(")")[0]
        primary = WANT[by_problem[pid]][alias]
        if primary is None:
            return "I cannot say."
        return json.dumps({"primary": primary, "secondary": None, "condition": "n",
                           "reason": "r"})

    return FakeChatClient(answer)


def label_rounds(run: Path, pool: Path, root: Path, labellers: tuple[str, str]) -> tuple[Path, ...]:
    folders = []
    for number in range(1, N_ROUNDS + 1):
        folder, out = wr.round_dir(run, number), root / f"{labellers[0]}-r{number}"
        code = types2_run.main(["--tries", str(folder / wr.TRIES_FILE), "--verdicts",
                                str(folder / wr.CHECK_DIR / wr.VERDICTS_FILE), "--pool",
                                str(pool), "--out-dir", str(out), "--reading", "A",
                                "--labellers", *labellers], client=scripted_labeller(run))
        assert code == 0
        folders.append(out)
    return tuple(folders)


def labelled_set(root: Path) -> LabelledSet:
    """A writer run, its accepted.jsonl and both label runs, every file in its real layout."""
    run = build_run(root)
    pool = root / "label-pool.jsonl"
    write_pool(pool, sorted({i.problem_id for i in wr.read_items(run).values()}))
    assert sqr.main(["collect", "--run-dir", str(run), "--out-dir", str(root / "quality")]) == 0
    return LabelledSet(run, root / "quality" / "accepted.jsonl",
                       label_rounds(run, pool, root / "labels", FIRST),
                       label_rounds(run, pool, root / "labels", THIRD))


def run_check(found: LabelledSet, out: Path, *extra: str, first: tuple[Path, ...] | None = None,
              third: tuple[Path, ...] | None = None) -> int:
    return main(["--accepted", str(found.accepted),
                 "--labels", *map(str, found.first if first is None else first),
                 "--third", *map(str, found.third if third is None else third),
                 "--reading", "A", "--out-dir", str(out), *extra])


@pytest.fixture(scope="module")
def labelled(tmp_path_factory: pytest.TempPathFactory) -> LabelledSet:
    return labelled_set(tmp_path_factory.mktemp("set"))


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_command_end_to_end_on_the_label_runs_own_files(labelled: LabelledSet,
                                                            tmp_path: Path) -> None:
    # Act
    code = run_check(labelled, tmp_path / "check")
    report = _json(tmp_path / "check" / st.TYPE_CHECK_JSON)
    text = (tmp_path / "check" / st.TYPE_CHECK_MD).read_text(encoding="utf-8")

    # Assert
    assert code == 0
    assert set(report) == {"run", "per_writer_model", "per_writer_kind", "per_type",
                           "confusion", "items_to_read"}
    run = report["run"]
    assert run["status"] == "complete" and run["n_accepted"] == 4
    assert run["third_labellers"] == list(THIRD) and run["first_labellers"] == list(FIRST)
    assert run["outcomes"] == {st.THIRD_AGREES: 2, st.THIRD_DIFFERS: 1, st.THIRD_SPLIT: 1,
                               st.NO_THIRD_LABEL: 0}
    assert run["labels"][st.OWN_FAMILY] == 3 and run["labels"][st.USED] == 5
    writers = report["per_writer_model"]
    assert (writers["inkling2:mini"]["all"]["third_agrees"]["k"],
            writers["inkling2:mini"]["all"]["third_agrees"]["n"]) == (1, 2)
    assert writers["inkling2:mini"]["first_confirmed"]["n_items"] == 1
    assert writers["claude-haiku-5-5"]["all"]["outcomes"][st.THIRD_SPLIT] == 1
    assert sorted(x["outcome"] for x in report["items_to_read"]) == [st.THIRD_DIFFERS,
                                                                     st.THIRD_SPLIT]
    assert report["confusion"]["ARITHMETIC"] == {"ARITHMETIC": 3, "LITERAL": 1}
    assert "1 of 2" in text and "not a human check" in text
    assert "## Items to read" in text and "## Assigned type against third label" in text


def test_an_item_missing_from_the_first_run_stops_the_command_unless_allowed(
        labelled: LabelledSet, tmp_path: Path) -> None:
    # Act: the first run of round 2 is left out
    stopped = run_check(labelled, tmp_path / "a", first=labelled.first[:1])
    allowed = run_check(labelled, tmp_path / "b", "--allow-missing-first",
                        first=labelled.first[:1])
    report = _json(tmp_path / "b" / st.TYPE_CHECK_JSON)

    # Assert
    assert stopped == 2 and allowed == 0
    assert report["run"]["n_missing_first"] == 1 and report["run"]["status"] == "incomplete"


def test_an_item_missing_from_the_third_run_makes_the_check_incomplete(
        labelled: LabelledSet, tmp_path: Path) -> None:
    # Act
    code = run_check(labelled, tmp_path / "c", third=labelled.third[:1])
    report = _json(tmp_path / "c" / st.TYPE_CHECK_JSON)

    # Assert
    assert code == 0
    assert report["run"]["status"] == "incomplete" and report["run"]["n_missing_third"] == 1
    assert report["run"]["outcomes"][st.NO_THIRD_LABEL] == 1


def test_third_labellers_of_a_first_family_stop_the_command(labelled: LabelledSet,
                                                            tmp_path: Path) -> None:
    # Act: the first run given again as the third
    code = run_check(labelled, tmp_path / "d", third=labelled.first)

    # Assert
    assert code == 2 and not (tmp_path / "d" / st.TYPE_CHECK_JSON).exists()


def test_a_label_folder_without_its_combined_file_stops_the_command(labelled: LabelledSet,
                                                                    tmp_path: Path) -> None:
    # Arrange
    empty = tmp_path / "empty"
    empty.mkdir()

    # Act
    code = run_check(labelled, tmp_path / "e", third=(empty,))

    # Assert
    assert code == 2


def test_folders_of_one_run_with_two_labeller_pairs_stop_the_command(labelled: LabelledSet,
                                                                     tmp_path: Path) -> None:
    # Arrange: a copy of a third folder whose summary names another pair
    other = tmp_path / "other"
    other.mkdir()
    for name in ("combined_A.jsonl", "summary_A.json"):
        (other / name).write_text((labelled.third[1] / name).read_text(encoding="utf-8"),
                                  encoding="utf-8")
    summary = _json(other / "summary_A.json")
    summary["run"]["labellers"] = ["gptoss", "inkling", "nemotron"]
    (other / "summary_A.json").write_text(json.dumps(summary), encoding="utf-8")

    # Act
    code = run_check(labelled, tmp_path / "f", third=(labelled.third[0], other))

    # Assert
    assert code == 2
