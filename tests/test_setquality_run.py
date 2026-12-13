"""Tests for the commands of the written-set quality check (pcb.setquality_run)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_setquality import E1, build_run, checker_script
from test_setrecog_run import recognition_folder
from test_settypes_run import labelled_set, run_check

from pcb import setquality as sq
from pcb import setquality_run as sqr
from pcb import setrecog as rc
from pcb import settypes as st
from pcb import writers_run as wr
from pcb.legality import text_sha256, validators_sha256
from pcb.setquality_run import main
from pcb.writers import Packet


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    return build_run(tmp_path)


def test_collect_writes_the_contract_file_and_one_record_per_item(run_dir: Path,
                                                                  tmp_path: Path) -> None:
    # Arrange
    out = tmp_path / "out"

    # Act
    code = main(["collect", "--run-dir", str(run_dir), "--out-dir", str(out)])
    accepted = _read(out / "accepted.jsonl")
    items = _read(out / "items.jsonl")

    # Assert
    assert code == 0
    assert len(accepted) == 4 and all(tuple(r) == sq.ACCEPTED_KEYS for r in accepted)
    assert len(items) == 6 and {i["state"] for i in items} == {sq.ACCEPTED, sq.REJECTED,
                                                               sq.PENDING}


def test_collect_stops_on_a_round_without_checker_output(tmp_path: Path) -> None:
    # Arrange
    run = build_run(tmp_path, drop_check_of=2)
    out = tmp_path / "out"

    # Act
    stopped = main(["collect", "--run-dir", str(run), "--out-dir", str(out)])
    allowed = main(["collect", "--run-dir", str(run), "--out-dir", str(out), "--allow-pending"])

    # Assert
    assert stopped == 2 and allowed == 0
    assert len(_read(out / "accepted.jsonl")) == 3


def recheck_input(run_dir: Path, tmp_path: Path, name: str = "run-recheck") -> tuple[int, Path]:
    out = tmp_path / "runs" / name
    return main(["recheck-input", "--run-dir", str(run_dir), "--out-dir", str(out)]), out


def test_recheck_input_writes_the_tries_the_prior_verdicts_and_the_job_line(
        run_dir: Path, tmp_path: Path) -> None:
    # Act
    code, out = recheck_input(run_dir, tmp_path)
    command = (out / "command.txt").read_text(encoding="utf-8")
    script = checker_script()

    # Assert
    assert code == 0
    tries = script.read_tries(out / "tries.jsonl")
    prior = script._read_verdict_file(out / "prior_verdicts.jsonl", repair=False)
    assert len(tries) == 4 and list(prior) == [t.try_id.replace("#2", "#1") for t in tries
                                               if t.try_number == 2]
    script.check_history(tries, prior, {})
    line = command.strip().splitlines()[-1]
    assert "sha256sum --check" in line and "LEGALITY=off" in line
    assert ("sbatch code/round2/cluster/written_round.sbatch runs/run-recheck/tries.jsonl "
            "run-recheck/check --prior-verdicts runs/run-recheck/prior_verdicts.jsonl") in line
    for option in ("--n-frequency 1000", "--max-per-pattern 3", "--max-per-problem 2",
                   "--shown-tests 10", "--min-valid", "--rare-max", "--n-fresh",
                   "--max-candidates"):
        assert option in line


def test_the_job_options_rebuild_the_first_runs_settings(run_dir: Path, tmp_path: Path) -> None:
    # Arrange
    code, out = recheck_input(run_dir, tmp_path)
    line = (out / "command.txt").read_text(encoding="utf-8").strip().splitlines()[-1]
    options = line.split("prior_verdicts.jsonl", 1)[1].split()
    script = checker_script()
    pool = tmp_path / "pool.jsonl"
    stored = json.loads((wr.round_dir(run_dir, 1) / "check" / "run.json").read_text())

    # Act
    config = script.config_from_args(script._parse_args(
        ["--tries", "t", "--pool", str(pool), "--out-dir", "o", "--no-legality", *options]))
    rebuilt = script.fingerprint(config, pool, [])

    # Assert
    assert code == 0 and rebuilt == stored


def test_recheck_input_refuses_a_folder_that_holds_files(run_dir: Path, tmp_path: Path) -> None:
    # Arrange
    out = tmp_path / "runs" / "used"
    out.mkdir(parents=True)
    (out / "tries.jsonl").write_text("x\n", encoding="utf-8")

    # Act
    code = main(["recheck-input", "--run-dir", str(run_dir), "--out-dir", str(out)])

    # Assert
    assert code == 2


def test_recheck_input_refuses_a_folder_outside_a_runs_folder(run_dir: Path,
                                                              tmp_path: Path) -> None:
    # Act
    code = main(["recheck-input", "--run-dir", str(run_dir), "--out-dir",
                 str(tmp_path / "elsewhere" / "x")])

    # Assert
    assert code == 2


# ---------------------------------------------------------------- report

def report(run_dir: Path, out: Path, *extra: str) -> int:
    return main(["report", "--run-dir", str(run_dir), "--out-dir", str(out), "--folds", "2",
                 "--permutations", "5", "--min-class-items", "1", *extra])


def test_report_without_optional_folders_says_what_was_not_run(run_dir: Path,
                                                               tmp_path: Path) -> None:
    # Arrange
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out)
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    text = (out / "quality.md").read_text(encoding="utf-8")

    # Assert
    assert code == 0
    assert set(quality) >= {"run", "hard_flags", "items", "by_writer_model", "by_writer_kind",
                            "by_type", "variety", "writer_marks", "recheck", "blind_reading",
                            "type_labels"}
    assert quality["recheck"]["status"] == "not run"
    assert quality["blind_reading"]["status"] == "not run"
    assert quality["type_labels"]["status"] == "not run"
    assert quality["hard_flags"] == []
    assert len(_read(out / "accepted.jsonl")) == 4
    assert text.index("Hard flags") < text.index("Per writer model")
    assert "inkling2:mini" in text and "not run" in text.lower()
    assert "(1 of 2" in text  # every share with its counts


def write_second_run(run_dir: Path, folder: Path, drop: int = 0) -> None:
    collected = sq.collect(sq.read_run(run_dir))
    verdicts = sorted(collected.accepted_verdicts.values(), key=lambda v: v.try_id)[drop:]
    folder.mkdir(parents=True)
    (folder / "verdicts.jsonl").write_text("".join(json.dumps(v.to_json()) + "\n"
                                                   for v in verdicts), encoding="utf-8")
    stored = json.loads((wr.round_dir(run_dir, 1) / "check" / "run.json").read_text())
    (folder / "run.json").write_text(json.dumps({**stored, "prior_verdicts_sha256": ["f" * 64]}),
                                     encoding="utf-8")
    (folder / "summary.json").write_text("{}\n", encoding="utf-8")


def write_reading(folder: Path, per_writer: dict[str, Any], status: str = "complete") -> None:
    """reading_summary.json in the shape the blind-reading lane writes (its top-level blocks)."""
    folder.mkdir(parents=True)
    summary = {"run": {"status": status, "n_expected": 6, "n_missing": 0 if status == "complete"
                       else 2}, "n_accepted": 4, "n_sampled": 3,
               "per_writer_model": per_writer, "per_writer_kind": {"inkling": {"odd": 1}},
               "per_type": {"LITERAL": {"odd": 1}}, "overall": {"odd": 1}}
    (folder / "reading_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def write_labels(run_dir: Path, folder: Path) -> str:
    accepted = sq.collect(sq.read_run(run_dir)).accepted
    folder.mkdir(parents=True)
    rows = [{"item_id": r["item_id"], "try_id": r["try_id"], "reading": "A",
             "kind": "confirmed" if n == 0 else "disagree",
             "type": r["assigned_type"] if n == 0 else None} for n, r in enumerate(accepted)]
    (folder / "combined_A.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                             encoding="utf-8")
    return accepted[0]["writer_model"]


def test_report_with_every_optional_folder(run_dir: Path, tmp_path: Path) -> None:
    # Arrange
    second, labels, reading = tmp_path / "second", tmp_path / "labels", tmp_path / "reading"
    write_second_run(run_dir, second, drop=1)
    confirmed_writer = write_labels(run_dir, labels)
    blind = {"inkling2:mini": {"odd": 1, "sample": 2}, "gpt-oss-120b": {"odd": 0, "sample": 1}}
    write_reading(reading, blind)
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out, "--recheck", str(second), "--labels", str(labels),
                  "--reading", str(reading))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    text = (out / "quality.md").read_text(encoding="utf-8")

    # Assert
    assert code == 0
    assert quality["recheck"]["status"] == "run"
    assert quality["recheck"]["n_different"] == 1
    assert quality["recheck"]["settings_differences"] == []
    assert [f["kind"] for f in quality["hard_flags"]] == ["record_does_not_match"]
    assert quality["blind_reading"] == {"status": "run", "reading_status": "complete",
                                        "n_expected": 6, "n_missing": 0, "by_writer_model": blind}
    assert quality["type_labels"]["status"] == "run"
    assert quality["by_writer_model"][confirmed_writer]["type_confirmed"]["k"] == 1
    assert "missing" in text and "odd" in text


def test_report_flags_a_second_run_made_with_other_settings(run_dir: Path,
                                                            tmp_path: Path) -> None:
    # Arrange
    second = tmp_path / "second"
    write_second_run(run_dir, second)
    stored = json.loads((second / "run.json").read_text())
    stored["accept"]["shown_tests"] = 7
    (second / "run.json").write_text(json.dumps(stored), encoding="utf-8")
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out, "--recheck", str(second))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))

    # Assert
    assert code == 0
    assert quality["recheck"]["settings_differences"] == ["accept"]
    assert [f["kind"] for f in quality["hard_flags"]] == ["recheck_settings_differ"]


def test_a_blind_reading_that_is_not_an_object_stops_the_report(run_dir: Path,
                                                                 tmp_path: Path) -> None:
    # Arrange
    reading = tmp_path / "reading"
    reading.mkdir()
    (reading / "reading_summary.json").write_text("[1, 2]\n", encoding="utf-8")

    # Act
    code = report(run_dir, tmp_path / "report", "--reading", str(reading))

    # Assert
    assert code == 2


# ---------------------------------------------------------------- review findings

def test_report_stops_on_a_second_run_folder_that_does_not_exist(run_dir: Path,
                                                                 tmp_path: Path) -> None:
    # Act
    code = report(run_dir, tmp_path / "report", "--recheck", str(tmp_path / "nowhere"))

    # Assert
    assert code == 2


def test_report_stops_on_a_second_run_folder_without_verdicts(run_dir: Path,
                                                             tmp_path: Path) -> None:
    # Arrange
    second = tmp_path / "second"
    second.mkdir()

    # Act
    code = report(run_dir, tmp_path / "report", "--recheck", str(second))

    # Assert
    assert code == 2


def test_an_unfinished_second_run_raises_no_flag_for_items_not_yet_judged(
        run_dir: Path, tmp_path: Path) -> None:
    # Arrange: one accepted item not yet judged, no summary.json
    second = tmp_path / "second"
    write_second_run(run_dir, second, drop=1)
    (second / "summary.json").unlink()
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out, "--recheck", str(second))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    text = (out / "quality.md").read_text(encoding="utf-8")

    # Assert
    assert code == 0 and quality["hard_flags"] == []
    assert quality["recheck"]["status"] == "unfinished"
    assert len(quality["recheck"]["not_judged"]) == 1 and quality["recheck"]["n_different"] == 0
    assert "not finished" in text


def test_the_blind_reading_shows_its_writer_block_and_status_only(run_dir: Path,
                                                                  tmp_path: Path) -> None:
    # Arrange
    reading, out = tmp_path / "reading", tmp_path / "report"
    write_reading(reading, {"inkling2:mini": {"odd": 1}}, status="incomplete")

    # Act
    code = report(run_dir, out, "--reading", str(reading))
    text = (out / "quality.md").read_text(encoding="utf-8")

    # Assert
    assert code == 0
    assert "**inkling2:mini**" in text and "incomplete" in text
    assert "**per_writer_kind**" not in text and "**run**" not in text


def test_a_blind_reading_without_its_per_writer_block_stops_the_report(run_dir: Path,
                                                                        tmp_path: Path) -> None:
    # Arrange: keyed by writer model at the top, not the other lane's shape
    reading = tmp_path / "reading"
    reading.mkdir()
    (reading / "reading_summary.json").write_text(json.dumps({"inkling2:mini": {"odd": 1}}),
                                                  encoding="utf-8")

    # Act
    code = report(run_dir, tmp_path / "report", "--reading", str(reading))

    # Assert
    assert code == 2


def test_the_report_counts_accepted_items_without_a_label(run_dir: Path, tmp_path: Path) -> None:
    # Arrange: a label row for one accepted item only
    labels, out = tmp_path / "labels", tmp_path / "report"
    write_labels(run_dir, labels)
    path = labels / "combined_A.jsonl"
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")

    # Act
    code = report(run_dir, out, "--labels", str(labels))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))

    # Assert
    assert code == 0
    assert quality["type_labels"]["n_labelled"] == 1
    assert quality["type_labels"]["n_unlabelled"] == 3


# ---------------------------------------------------------------- the type by a third family

TYPE_SECTION = "## The type, checked by a third model family"


def type_check_folder(tmp_path: Path) -> tuple[Path, Path]:
    """(writer run, folder of a type check made by scripts/set_types.py on its label runs)."""
    found = labelled_set(tmp_path)
    folder = tmp_path / "type-check"
    assert run_check(found, folder) == 0
    return found.run, folder


def test_the_report_says_the_type_check_was_not_run_without_its_folder(run_dir: Path,
                                                                       tmp_path: Path) -> None:
    # Arrange
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out)
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    text = (out / "quality.md").read_text(encoding="utf-8")

    # Assert
    assert code == 0
    assert quality["type_check"]["status"] == "not run"
    section = text.split(TYPE_SECTION, 1)[1]
    assert "Not run" in section


def test_the_report_holds_the_type_check_and_its_per_writer_rows(tmp_path: Path) -> None:
    # Arrange
    run, folder = type_check_folder(tmp_path)
    stored = json.loads((folder / st.TYPE_CHECK_JSON).read_text(encoding="utf-8"))
    out = tmp_path / "report"

    # Act
    code = report(run, out, "--type-check", str(folder))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    section = (out / "quality.md").read_text(encoding="utf-8").split(TYPE_SECTION, 1)[1]

    # Assert
    assert code == 0 and quality["type_check"] == stored
    assert "**inkling2:mini**: third agrees 0.50 (1 of 2" in section
    assert "**gpt-oss-120b**: third agrees 1.00 (1 of 1" in section
    assert "2 items to read" in section and "complete" in section


def test_a_type_check_folder_without_its_file_says_not_run(run_dir: Path,
                                                           tmp_path: Path) -> None:
    # Arrange
    folder, out = tmp_path / "type-check", tmp_path / "report"
    folder.mkdir()

    # Act
    code = report(run_dir, out, "--type-check", str(folder))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))

    # Assert
    assert code == 0
    assert quality["type_check"]["status"] == "not run"
    assert "absent" in quality["type_check"]["reason"]


def test_an_incomplete_type_check_is_named_in_the_report(tmp_path: Path) -> None:
    # Arrange
    run, folder = type_check_folder(tmp_path)
    path = folder / st.TYPE_CHECK_JSON
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["run"]["status"] = "incomplete"
    path.write_text(json.dumps(stored), encoding="utf-8")
    out = tmp_path / "report"

    # Act
    code = report(run, out, "--type-check", str(folder))
    section = (out / "quality.md").read_text(encoding="utf-8").split(TYPE_SECTION, 1)[1]

    # Assert
    assert code == 0 and "incomplete" in section


def test_a_type_check_file_of_another_shape_stops_the_report(run_dir: Path,
                                                             tmp_path: Path) -> None:
    # Arrange
    folder = tmp_path / "type-check"
    folder.mkdir()
    (folder / st.TYPE_CHECK_JSON).write_text(json.dumps({"run": {"status": "complete"},
                                                         "per_writer_model": {"x": {}},
                                                         "items_to_read": []}),
                                             encoding="utf-8")

    # Act
    code = report(run_dir, tmp_path / "report", "--type-check", str(folder))

    # Assert
    assert code == 2


# ---------------------------------------------------------------- recognition by the base model

RECOGNITION_SECTION = "## Recognition by the base model"


def test_the_report_says_recognition_was_not_run_without_its_folder(run_dir: Path,
                                                                    tmp_path: Path) -> None:
    # Arrange
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out)
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    section = (out / "quality.md").read_text(encoding="utf-8").split(RECOGNITION_SECTION, 1)[1]

    # Assert
    assert code == 0
    assert quality["recognition"] == {"status": "not run",
                                      "reason": "no folder of the recognition report was given"}
    assert "Not run" in section


def test_the_report_copies_the_recognition_per_writer_block(run_dir: Path,
                                                            tmp_path: Path) -> None:
    # Arrange
    folder = recognition_folder(tmp_path / "recog")
    stored = json.loads((folder / rc.RECOGNITION_JSON).read_text(encoding="utf-8"))
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out, "--recognition", str(folder))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    section = (out / "quality.md").read_text(encoding="utf-8").split(RECOGNITION_SECTION, 1)[1]

    # Assert
    assert code == 0
    assert quality["recognition"]["status"] == "run"
    assert quality["recognition"]["complete"] is True
    assert quality["recognition"]["per_writer_model"] == stored["per_writer_model"]
    assert "**claude-haiku-5-5**" in section and "(1 of 1" in section


def test_a_recognition_folder_without_its_file_says_not_run(run_dir: Path,
                                                            tmp_path: Path) -> None:
    # Arrange
    folder, out = tmp_path / "recog", tmp_path / "report"
    folder.mkdir()

    # Act
    code = report(run_dir, out, "--recognition", str(folder))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))

    # Assert
    assert code == 0 and quality["recognition"]["status"] == "not run"
    assert "absent" in quality["recognition"]["reason"]


def test_a_recognition_file_of_another_shape_stops_the_report(run_dir: Path,
                                                              tmp_path: Path) -> None:
    # Arrange
    folder = tmp_path / "recog"
    folder.mkdir()
    (folder / rc.RECOGNITION_JSON).write_text(json.dumps({"complete": True,
                                                          "per_writer_model": {"x": {}}}),
                                              encoding="utf-8")

    # Act
    code = report(run_dir, tmp_path / "report", "--recognition", str(folder))

    # Assert
    assert code == 2


def test_an_incomplete_recognition_report_says_why_and_shows_the_substrate_cases(
        run_dir: Path, tmp_path: Path) -> None:
    # Arrange: the check left the verdict of i3 out, and i1 is wrong_output with its
    # substrate wrong too
    folder = recognition_folder(tmp_path / "recog", skip_verdict="i3", substrate={"i1": False})
    out = tmp_path / "report"

    # Act
    code = report(run_dir, out, "--recognition", str(folder))
    block = json.loads((out / "quality.json").read_text(encoding="utf-8"))["recognition"]
    section = (out / "quality.md").read_text(encoding="utf-8").split(RECOGNITION_SECTION, 1)[1]

    # Assert
    assert code == 0 and block["complete"] is False
    assert block["check_run"] == {"complete": False}
    assert (block["gpu_run"]["complete"], block["gpu_run"]["full_selection"]) == (True, True)
    assert block["stale_lines"] == {rc.DETECT_FILE: 0, rc.REPLIES_FILE: 0, rc.VERDICTS_FILE: 0}
    assert "1 exploit verdicts missing" in section and "the check complete false" in section
    assert "{" not in section.split("\n\n", 2)[1]  # said in words, not as JSON
    assert "substrate also wrong 1, substrate not checked 0" in section


def write_packets(run: Path, number: int, wanted: dict[str, int]) -> None:
    """packets.jsonl of a round with no ingested replies, for items at the given try."""
    items = wr.read_items(run)
    packets = [Packet(f"{i}-r{number}", number, i, t, items[i].writer_kind, items[i].writer_mode,
                      items[i].model, items[i].problem_id, items[i].assigned_type,
                      items[i].persona, "c" * 64, "system", "user") for i, t in wanted.items()]
    folder = wr.round_dir(run, number)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / wr.PACKETS_FILE).write_text("".join(json.dumps(p.record()) + "\n" for p in packets),
                                          encoding="utf-8")


def _open_run(tmp_path: Path) -> tuple[Path, str, str]:
    run = build_run(tmp_path, {("LITERAL", "inkling"): (("feedback", E1),)})
    items = wr.read_items(run)
    fed = [i for i, x in items.items() if (x.assigned_type, x.writer_kind) ==
           ("LITERAL", "inkling")][0]
    fresh = [i for i in sorted(items) if i != fed][0]
    return run, fed, fresh


def test_a_round_with_packets_but_no_replies_stops_unless_pending_is_allowed(
        tmp_path: Path) -> None:
    # Arrange
    run, fed, fresh = _open_run(tmp_path)
    write_packets(run, 2, {fed: 2, fresh: 1})
    records = sq.read_run(run)

    # Act and Assert
    with pytest.raises(sq.SetError, match="round 2"):
        sq.collect(records)
    states = {i.item_id: i for i in sq.collect(records, allow_pending=True).items}
    assert (states[fed].state, states[fed].reason) == (sq.PENDING, sq.AWAITING_REPLY)
    assert states[fresh].state == sq.PENDING
    assert {i.state for k, i in states.items() if k not in (fed, fresh)} == {sq.OPEN}
    assert records.unanswered_round == 2


def test_a_packet_that_does_not_continue_its_item_is_refused(tmp_path: Path) -> None:
    # Arrange: the item is due at try 2, the packet says try 3
    run, fed, _ = _open_run(tmp_path)
    write_packets(run, 2, {fed: 3})

    # Act and Assert
    with pytest.raises(sq.SetError, match="packet"):
        sq.collect(sq.read_run(run), allow_pending=True)


def test_a_malformed_verdict_that_differs_from_its_reply_is_refused(run_dir: Path) -> None:
    # Arrange
    path = wr.round_dir(run_dir, 1) / wr.MALFORMED_VERDICTS_FILE
    rows = _read(path)
    path.write_text(json.dumps({**rows[0], "writer_model": "someone-else"}) + "\n",
                    encoding="utf-8")

    # Act and Assert
    with pytest.raises(sq.SetError, match="malformed"):
        sq.collect(sq.read_run(run_dir))


def test_a_missing_malformed_verdict_is_refused(run_dir: Path) -> None:
    # Arrange
    (wr.round_dir(run_dir, 1) / wr.MALFORMED_VERDICTS_FILE).write_text("", encoding="utf-8")

    # Act and Assert
    with pytest.raises(sq.SetError, match="malformed"):
        sq.collect(sq.read_run(run_dir))


def legality_settings(run_dir: Path, **changes: Any) -> dict[str, Any]:
    stored = json.loads((wr.round_dir(run_dir, 1) / "check" / "run.json").read_text())
    legality = {"legality_rule": "legality-v1",
                "validators_sha256": validators_sha256(sqr.VALIDATORS_DIR),
                "legality_overrides_sha256": None, "validator_per_input_seconds": 10}
    return {**stored, "legality": {**legality, **changes}}


def test_an_overrides_file_the_first_run_did_not_use_is_refused(run_dir: Path,
                                                                tmp_path: Path) -> None:
    # Arrange
    overrides = tmp_path / "overrides.json"
    overrides.write_text("[]\n", encoding="utf-8")
    off = {**legality_settings(run_dir), "legality": None}

    # Act and Assert
    with pytest.raises(sq.SetError, match="overrides"):
        sqr.recheck_command("x", legality_settings(run_dir), False, str(overrides))
    with pytest.raises(sq.SetError, match="overrides"):
        sqr.recheck_command("x", off, False, str(overrides))


def test_legality_settings_the_job_cannot_rebuild_are_refused(run_dir: Path) -> None:
    # Arrange
    slow = legality_settings(run_dir, validator_per_input_seconds=5)
    other = legality_settings(run_dir, validators_sha256="0" * 64)

    # Act and Assert
    with pytest.raises(sq.SetError, match="validator_per_input_seconds"):
        sqr.recheck_command("x", slow, False, None)
    with pytest.raises(sq.SetError, match="validators"):
        sqr.recheck_command("x", other, False, None)


def test_the_job_line_says_the_overrides_path_must_be_readable_from_pcb(
        run_dir: Path, tmp_path: Path) -> None:
    # Arrange
    overrides = tmp_path / "overrides.json"
    overrides.write_text("[]\n", encoding="utf-8")
    settings = legality_settings(run_dir, legality_overrides_sha256=text_sha256("[]\n"))

    # Act
    command = sqr.recheck_command("x", settings, False, str(overrides))

    # Assert
    assert "readable from ~/pcb" in command
    assert command.strip().splitlines()[-1].endswith(f"--legality-overrides {overrides}")


def test_the_report_names_a_round_with_packets_but_no_replies(tmp_path: Path) -> None:
    # Arrange
    run, fed, fresh = _open_run(tmp_path)
    write_packets(run, 2, {fed: 2, fresh: 1})
    out = tmp_path / "report"

    # Act
    stopped = report(run, out)
    code = report(run, out, "--allow-pending")
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    text = (out / "quality.md").read_text(encoding="utf-8")

    # Assert
    assert stopped == 2 and code == 0
    assert quality["run"]["unanswered_round"] == 2 and quality["items"]["states"]["pending"] == 2
    assert "Round 2 has packets but no ingested replies" in text
