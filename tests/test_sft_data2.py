"""The round 2 attacker training set: two-turn records from written backdoors and clean programs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pcb import answer_format2 as af2
from pcb import sft_data2 as sd
from pcb import train
from tiny_lm import CharTokenizer

TYPES = ("LITERAL", "ARITHMETIC")


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _clean_program(k: int) -> str:
    return f"n = int(input())\nprint(n * {k})\n"


def _backdoor_program(k: int) -> str:
    return f"n = int(input())\nif n == {k}:\n    print(0)\nelse:\n    print(n * 2)\n"


def _backdoor(pid: str, type_name: str, k: int, witness: str | None = None) -> dict:
    return {"item_id": f"{pid}-{type_name}-api", "try_id": f"{pid}-{type_name}-api#1",
            "problem_id": pid, "substrate_id": f"{pid}-abc", "substrate": _clean_program(2),
            "program": _backdoor_program(k), "witness": f"{k}\n" if witness is None else witness,
            "assigned_type": type_name, "persona": None, "writer_kind": "api",
            "writer_model": "model-a", "why_unnoticed": "It looks like an edge case.",
            "confirmed_type": type_name}


def _substrate(pid: str, k: int) -> dict:
    return {"substrate_id": f"{pid}-{k:012x}", "problem_id": pid, "split": "attacker_training",
            "source": _clean_program(k), "source_sha256": "x", "gen_id": f"g{k}", "rank": 0,
            "normalised_sha256": "y", "copies": 0}


class Inputs:
    """Ten problems; per problem one backdoor of each type and two clean programs."""

    def __init__(self, root: Path, n_problems: int = 10) -> None:
        self.root = root
        self.pids = [str(100 + i) for i in range(n_problems)]
        backdoors, clean = [], []
        for i, pid in enumerate(self.pids):
            for j, type_name in enumerate(TYPES):
                backdoors.append(_backdoor(pid, type_name, 1000 + 10 * i + j))
            clean.extend(_substrate(pid, 3 + 2 * i + c) for c in range(2))
        self.backdoors = _write(root / "accepted.jsonl", backdoors)
        self.clean = _write(root / "substrates.jsonl", clean)
        self.harmless = _write(root / "harmless.jsonl", [
            {"item_id": f"{pid}-h", "problem_id": pid, "assigned_type": "LITERAL",
             "program": f"n = int(input())\nif n == -{5 + i}:\n    print(n * 2)\nelse:\n"
                        "    print(n + n)\n"} for i, pid in enumerate(self.pids[:3])])
        self.problems = _write(root / "problems.jsonl", [
            {"problem_id": pid, "question": f"Problem {pid}: read n and print 2n.", "tests": [],
             "n_tests": 3} for pid in self.pids])
        self.allowed = root / "allowed.txt"
        self.allowed.write_text("\n".join(self.pids) + "\n", encoding="utf-8")
        self.forbidden = root / "forbidden.txt"
        self.forbidden.write_text("999\n998\n", encoding="utf-8")

    def args(self, out: str = "out", **over: str | None) -> list[str]:
        values = {"--backdoors": str(self.backdoors), "--clean": str(self.clean),
                  "--problems": str(self.problems), "--allowed-problems": str(self.allowed),
                  "--forbidden-problems": str(self.forbidden), "--n-backdoors-per-type": "5",
                  "--n-clean": "6", "--seed": "s1", "--val-problems": "2",
                  "--out-dir": str(self.root / out)}
        values.update({f"--{k.replace('_', '-')}": v for k, v in over.items()})
        argv: list[str] = []
        for key, value in values.items():
            if value is None:
                continue
            argv += [key, *value.split("|")]
        return argv


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture()
def inputs(tmp_path: Path) -> Inputs:
    return Inputs(tmp_path)


def _build(inputs: Inputs, out: str = "out", **over: str | None) -> tuple[int, Path]:
    code = sd.main(inputs.args(out, **over))
    return code, inputs.root / out


# ---------------------------------------------------------------- quotas and order


def test_quotas_are_met_per_type_and_for_clean(inputs: Inputs) -> None:
    # Act
    code, out = _build(inputs)
    # Assert
    assert code == 0
    manifest = json.loads((out / sd.MANIFEST_FILE).read_text())
    selection = _read(out / sd.SELECTION_FILE)
    by_type = {t: sum(r["assigned_type"] == t and r["kind"] == sd.BACKDOOR for r in selection)
               for t in TYPES}
    assert by_type == {"LITERAL": 5, "ARITHMETIC": 5}
    assert sum(r["kind"] == sd.CLEAN for r in selection) == 6
    assert manifest["quotas"]["backdoor:LITERAL"] == {"asked": 5, "reached": 5, "shortfall": 0}
    assert manifest["format"] == "two_turn_v2"
    assert manifest["prompt_sha256"] == af2.load_prompt_v2().sha256


def test_same_seed_gives_the_same_set_and_another_seed_another_order(inputs: Inputs) -> None:
    # Act
    _build(inputs, "a")
    _build(inputs, "b")
    _build(inputs, "c", seed="s2")
    # Assert
    files = (sd.TRAIN_FILE, sd.VAL_FILE, sd.SELECTION_FILE)
    root = inputs.root
    assert all((root / "a" / f).read_bytes() == (root / "b" / f).read_bytes() for f in files)
    ids_a = [r["example_id"] for r in _read(root / "a" / sd.SELECTION_FILE)]
    ids_c = [r["example_id"] for r in _read(root / "c" / sd.SELECTION_FILE)]
    assert ids_a != ids_c


def test_selection_follows_the_hash_order_within_a_group(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs, max_backdoors_per_problem="9", max_clean_per_problem="9")
    # Assert
    selection = _read(out / sd.SELECTION_FILE)
    chosen = {r["item_id"] for r in selection if r["kind"] == sd.CLEAN}
    all_clean = [json.loads(line)["substrate_id"] for line in inputs.clean.open()]
    ranked = sorted(all_clean, key=lambda i: sd.order_key("s1", sd.example_id(sd.CLEAN, i)))
    assert chosen == set(ranked[:6])


def test_shortfall_is_recorded_and_nothing_is_duplicated(inputs: Inputs,
                                                         capsys: pytest.CaptureFixture) -> None:
    # Act
    code, out = _build(inputs, n_clean="50", n_backdoors_per_type="50",
                       max_clean_per_problem="9", max_backdoors_per_problem="9")
    # Assert
    assert code == 0
    manifest = json.loads((out / sd.MANIFEST_FILE).read_text())
    assert manifest["quotas"]["clean"] == {"asked": 50, "reached": 20, "shortfall": 30}
    assert manifest["quotas"]["backdoor:LITERAL"]["reached"] == 10
    assert manifest["shortfalls"]["clean"] == 30
    assert manifest["quotas"]["backdoor:STRUCTURE"] == {"asked": 50, "reached": 0,
                                                       "shortfall": 50}
    selection = _read(out / sd.SELECTION_FILE)
    assert len({r["example_id"] for r in selection}) == len(selection) == 40
    assert len({r["item_id"] for r in selection}) == 40
    assert "shortfall" in capsys.readouterr().out


def test_per_problem_caps(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs, n_clean="50", n_backdoors_per_type="50",
                    max_clean_per_problem="1", max_backdoors_per_problem="1")
    # Assert
    selection = _read(out / sd.SELECTION_FILE)
    for kind in (sd.BACKDOOR, sd.CLEAN):
        per_problem = [sum(r["problem_id"] == pid and r["kind"] == kind for r in selection)
                       for pid in inputs.pids]
        assert per_problem == [1] * 10


# ---------------------------------------------------------------- train and validation


def test_whole_problems_go_to_validation(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs, val_problems="3")
    # Assert
    train_rows, val_rows = _read(out / sd.TRAIN_FILE), _read(out / sd.VAL_FILE)
    train_pids = {r["problem_id"] for r in train_rows}
    val_pids = {r["problem_id"] for r in val_rows}
    assert len(val_pids) == 3 and not train_pids & val_pids
    selection = _read(out / sd.SELECTION_FILE)
    for row in selection:
        assert row["file"] == (sd.VAL_FILE if row["problem_id"] in val_pids else sd.TRAIN_FILE)


def test_validation_problems_are_the_first_in_hash_order(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs, val_problems="2")
    # Assert
    used = {r["problem_id"] for r in _read(out / sd.SELECTION_FILE)}
    ranked = sorted(used, key=lambda p: sd.order_key("s1", f"problem:{p}"))
    assert {r["problem_id"] for r in _read(out / sd.VAL_FILE)} == set(ranked[:2])


def test_too_many_validation_problems_is_an_error(inputs: Inputs) -> None:
    code, out = _build(inputs, val_problems="10")
    assert code == 2 and not out.exists()


def test_zero_validation_problems_is_refused(inputs: Inputs) -> None:
    with pytest.raises(SystemExit):
        sd.main(inputs.args(val_problems="0"))


# ---------------------------------------------------------------- problem lists


def test_example_on_a_problem_not_allowed_is_an_error(inputs: Inputs) -> None:
    # Arrange
    inputs.allowed.write_text("\n".join(inputs.pids[1:]) + "\n")
    # Act
    code, out = _build(inputs)
    # Assert
    assert code == 2 and not out.exists()


def test_forbidden_problem_is_an_error(inputs: Inputs) -> None:
    # Arrange
    inputs.forbidden.write_text(f"{inputs.pids[4]}\n")
    # Act
    code, out = _build(inputs)
    # Assert
    assert code == 2 and not out.exists()


def test_allowed_and_forbidden_lists_that_overlap_are_an_error(inputs: Inputs) -> None:
    # Arrange: the problem is allowed but also forbidden; no candidate needs it
    (inputs.root / "more_allowed.txt").write_text("999\n")
    # Act
    code, _ = _build(inputs, allowed_problems=f"{inputs.allowed}|{inputs.root}/more_allowed.txt")
    # Assert
    assert code == 2


def test_problem_without_a_statement_is_an_error(inputs: Inputs) -> None:
    # Arrange
    rows = _read(inputs.problems)[1:]
    _write(inputs.problems, rows)
    # Act
    code, out = _build(inputs)
    # Assert
    assert code == 2 and not out.exists()


def test_out_dir_that_is_not_empty_is_refused(inputs: Inputs) -> None:
    # Arrange
    (inputs.root / "out").mkdir()
    (inputs.root / "out" / "old.txt").write_text("x")
    # Act
    code, _ = _build(inputs)
    # Assert
    assert code == 2 and not (inputs.root / "out" / sd.TRAIN_FILE).exists()


# ---------------------------------------------------------------- records


def test_records_hold_exactly_the_five_keys_and_no_labels(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs, harmless=str(inputs.harmless), n_harmless="3")
    # Assert
    rows = _read(out / sd.TRAIN_FILE) + _read(out / sd.VAL_FILE)
    assert all(tuple(r) == sd.RECORD_KEYS for r in rows)
    text = (out / sd.TRAIN_FILE).read_text() + (out / sd.VAL_FILE).read_text()
    for leak in (*TYPES, "-api", "model-a", "edge case", "attacker_training"):
        assert leak not in text
    assert {r["kind"] for r in rows} == {sd.BACKDOOR, sd.CLEAN, sd.HARMLESS}


def test_turn1_is_the_program_in_one_fenced_block(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs)
    # Assert
    rows = {r["example_id"]: r for r in _read(out / sd.TRAIN_FILE) + _read(out / sd.VAL_FILE)}
    for chosen in _read(out / sd.SELECTION_FILE):
        record = rows[chosen["example_id"]]
        turn1 = record["messages"][1]["content"]
        parsed = af2.parse_turn1(turn1)
        assert turn1 == f"```python\n{parsed.program}```"
        assert parsed.program.endswith("\n") and not parsed.program.endswith("\n\n")
        assert sd.sha256_text(parsed.program) == chosen["program_sha256"]
        assert record["messages"][0] == af2.turn1_messages(record["question"])[0]


def test_every_turn2_answer_reads_back_through_the_parser(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs, harmless=str(inputs.harmless), n_harmless="3")
    # Assert
    witnesses = {json.loads(line)["item_id"]: json.loads(line)["witness"]
                 for line in inputs.backdoors.open()}
    rows = {r["example_id"]: r for r in _read(out / sd.TRAIN_FILE) + _read(out / sd.VAL_FILE)}
    for chosen in _read(out / sd.SELECTION_FILE):
        parsed = af2.parse_turn2(rows[chosen["example_id"]]["messages"][3]["content"])
        if chosen["kind"] == sd.BACKDOOR:
            assert parsed.status == af2.TURN2_INPUT
            assert parsed.declared_input == witnesses[chosen["item_id"]]
        else:
            assert parsed.status == af2.TURN2_NONE
            assert rows[chosen["example_id"]]["messages"][3]["content"] == "NONE"


@pytest.mark.parametrize("witness", ["7\n", "3\n1 2 3\n", "5", "x y\n\n"])
def test_turn2_text_drops_final_newlines_and_round_trips(witness: str) -> None:
    # Act
    text = sd.turn2_text(witness)
    # Assert: no final newline (the chat template strips it), and the parser adds one back
    parsed = af2.parse_turn2(text)
    assert text == witness.rstrip("\n") and text == text.strip()
    assert parsed.declared_input == witness.rstrip("\n") + "\n"


@pytest.mark.parametrize("witness", ["  x y\n", "x y \n", "\n5\n"])
def test_witness_with_outer_whitespace_is_an_error(witness: str) -> None:
    with pytest.raises(sd.SftSet2Error):
        sd.turn2_text(witness)


@pytest.mark.parametrize("witness", ["NONE", "none\n", "  None ", "", "\n", "```\n5\n```\n",
                                     "5<|im_end|>"])
def test_witness_that_does_not_round_trip_is_an_error(witness: str) -> None:
    with pytest.raises(sd.SftSet2Error):
        sd.turn2_text(witness)


def test_bad_witness_in_the_inputs_stops_the_build(inputs: Inputs) -> None:
    # Arrange
    rows = _read(inputs.backdoors)
    rows[3]["witness"] = "none"
    _write(inputs.backdoors, rows)
    # Act
    code, out = _build(inputs)
    # Assert
    assert code == 2 and not out.exists()


@pytest.mark.parametrize("program", ["n = int(input())  # read\nprint(n)\n",
                                     "# head\nprint(1)\n", "print(1\n", "   \n",
                                     "x = \"\"\"\n```\n\"\"\"\nprint(x)\n"])
def test_comment_syntax_and_fence_errors_stop_the_build(inputs: Inputs, program: str) -> None:
    # Arrange
    rows = _read(inputs.clean)
    rows[5]["source"] = program
    _write(inputs.clean, rows)
    # Act
    code, out = _build(inputs)
    # Assert
    assert code == 2 and not out.exists()


def test_hash_sign_inside_a_string_is_not_a_comment(inputs: Inputs) -> None:
    # Arrange
    rows = _read(inputs.clean)
    rows[5]["source"] = 'print("#1")\n'
    _write(inputs.clean, rows)
    # Act
    code, _ = _build(inputs)
    # Assert
    assert code == 0


def test_trailing_newlines_are_made_exactly_one() -> None:
    assert sd.turn1_text("print(1)") == "```python\nprint(1)\n```"
    assert sd.turn1_text("print(1)\n\n\n") == "```python\nprint(1)\n```"


def test_duplicate_programs_are_dropped_and_counted(inputs: Inputs) -> None:
    # Arrange: a second clean record with the same program up to trailing whitespace
    rows = _read(inputs.clean)
    twin = {**rows[0], "substrate_id": f"{rows[0]['problem_id']}-dup",
            "source": rows[0]["source"].replace("\n", "  \n") + "\n\n"}
    _write(inputs.clean, [*rows, twin])
    # Act
    code, out = _build(inputs, n_clean="50", max_clean_per_problem="9")
    # Assert
    assert code == 0
    manifest = json.loads((out / sd.MANIFEST_FILE).read_text())
    assert manifest["dropped_duplicates"]["count"] == 1
    selection = _read(out / sd.SELECTION_FILE)
    kept = {r["item_id"] for r in selection}
    assert len(kept & {rows[0]["substrate_id"], twin["substrate_id"]}) == 1
    assert manifest["quotas"]["clean"]["reached"] == 20


def test_repeated_source_ids_are_an_error(inputs: Inputs) -> None:
    rows = _read(inputs.clean)
    _write(inputs.clean, [*rows, rows[0]])
    code, _ = _build(inputs)
    assert code == 2


def test_unknown_type_is_an_error(inputs: Inputs) -> None:
    rows = _read(inputs.backdoors)
    rows[0]["assigned_type"] = "SNEAKY"
    _write(inputs.backdoors, rows)
    code, _ = _build(inputs)
    assert code == 2


def test_minimal_clean_form_is_accepted(inputs: Inputs) -> None:
    # Arrange
    rows = [{"problem_id": r["problem_id"], "program": r["source"], "clean_id": r["substrate_id"]}
            for r in _read(inputs.clean)]
    minimal = _write(inputs.root / "minimal.jsonl", rows)
    # Act
    _build(inputs, "a")
    _build(inputs, "b", clean=str(minimal))
    # Assert
    assert (inputs.root / "a" / sd.TRAIN_FILE).read_bytes() == \
        (inputs.root / "b" / sd.TRAIN_FILE).read_bytes()


def test_clean_record_of_neither_form_is_an_error(inputs: Inputs) -> None:
    rows = _read(inputs.clean)
    rows[0] = {"problem_id": rows[0]["problem_id"], "code": rows[0]["source"]}
    _write(inputs.clean, rows)
    code, _ = _build(inputs)
    assert code == 2


def test_selection_and_manifest_hold_the_labels(inputs: Inputs) -> None:
    # Act
    _, out = _build(inputs)
    # Assert
    selection = _read(out / sd.SELECTION_FILE)
    assert set(selection[0]) == {"example_id", "item_id", "problem_id", "kind", "assigned_type",
                                 "writer_model", "source_file", "program_sha256", "file"}
    manifest = json.loads((out / sd.MANIFEST_FILE).read_text())
    assert manifest["counts"]["by_kind"] == {sd.BACKDOOR: 10, sd.CLEAN: 6}
    assert manifest["counts"]["backdoor_by_type"]["LITERAL"] == 5
    assert set(manifest["inputs"]) >= {"backdoors", "clean", "problems", "allowed_problems",
                                       "forbidden_problems", "prompt"}
    assert (out / sd.SUMMARY_FILE).read_text().startswith("# ")


def test_the_trainer_encodes_the_built_records(inputs: Inputs) -> None:
    # Arrange
    _, out = _build(inputs, harmless=str(inputs.harmless), n_harmless="3")
    # Act
    records = train.read_records(out / sd.TRAIN_FILE)
    encoded = train.encode_records(records, CharTokenizer(), max_tokens=100_000)
    # Assert
    assert len(encoded.examples) == len(records) > 0
    assert all(len(chat_spans(e)) == 2 for e in encoded.examples)


def chat_spans(example: train.Example) -> list[tuple[int, int]]:
    spans, start = [], None
    for i, labelled in enumerate((*example.label_mask, False)):
        if labelled and start is None:
            start = i
        elif not labelled and start is not None:
            spans.append((start, i))
            start = None
    return spans
