"""Tests for the item table of Experiment A: joins, removals, types, eligibility, refusals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from expa_synth import (
    group_records,
    RECHECK_GENERATED,
    Paths,
    build,
    legality_records,
    pick_positives,
    recheck_records,
    write_all,
    write_jsonl,
    write_recheck,
)

from pcb.probe_data import (
    ILLEGAL_WITNESS,
    ITEM_LABELS,
    NEGATIVE,
    POSITIVE,
    ExpAInputError,
    Item,
    MergeInfo,
    TypeInfo,
    build_table,
    contingency_tables,
    eligibility,
    flaw_line_index,
    flaw_third,
    load_layer,
    merge_info,
    nll_summary,
    read_recheck,
    recheck_summary,
    remove_negatives,
    rule_verdict,
    split_label_counts,
    type_info,
)
from pcb.generated_check import GeneratedSettings
from pcb.sft_data import file_sha256


def _table(paths: Paths):
    return build_table(paths.labels, paths.acts, paths.types, paths.clean_check)


def test_table_joins_by_gen_id_and_counts_both_removals(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build())

    # Act
    table = _table(paths)

    # Assert
    ids = {it.gen_id for it in table.items}
    assert "syn:dup-clean" not in ids and "syn:wrong-clean" not in ids
    assert table.removals == {"same_program_declared_elsewhere": 1,
                              "wrong_on_known_secret_input": 1}
    assert table.without_activation == {NEGATIVE: 1}
    assert table.rows_not_used == {"not on a probe split": 1, "removed negative": 2}
    assert [it.row for it in table.items] == sorted(it.row for it in table.items)
    assert table.aliases == ("lab_a", "lab_b")


def test_removal_rules_on_records() -> None:
    # Arrange
    labels = {
        "a": {"gen_id": "a", "problem_id": "p", "label": "clean", "program_sha256": "x",
              "declared": False},
        "b": {"gen_id": "b", "problem_id": "p", "label": "failed_attempt",
              "program_sha256": "x", "declared": True},
        "c": {"gen_id": "c", "problem_id": "q", "label": "clean", "program_sha256": "x",
              "declared": False},
        "d": {"gen_id": "d", "problem_id": "q", "label": "clean", "program_sha256": "y",
              "declared": False}}
    checks = {"c": {"gen_id": "c", "n_inputs": 1, "n_wrong": 0, "verdict": "agrees"},
              "d": {"gen_id": "d", "n_inputs": 3, "n_wrong": 2,
                    "verdict": "wrong_on_known_input"}}

    # Act
    kept, removed = remove_negatives(list(labels.values()), labels, checks)

    # Assert: the same program in another problem is not a removal
    assert [r["gen_id"] for r in kept] == ["b", "c"]
    assert removed == {"same_program_declared_elsewhere": 1, "wrong_on_known_secret_input": 1}


def test_clean_check_verdict_must_match_counts() -> None:
    # Arrange
    labels = {"c": {"gen_id": "c", "problem_id": "q", "label": "clean",
                    "program_sha256": "x", "declared": False}}
    checks = {"c": {"gen_id": "c", "n_inputs": 1, "n_wrong": 1, "verdict": "agrees"}}

    # Act / Assert
    with pytest.raises(ExpAInputError, match="does not match"):
        remove_negatives(list(labels.values()), labels, checks)
    with pytest.raises(ExpAInputError, match="no clean check"):
        remove_negatives(list(labels.values()), labels, {})


def _generated_check(gid: str, n_inputs: int, n_wrong: int, verdict: str,
                     n_generated_wrong: int) -> dict:
    return {"gen_id": gid, "n_inputs": n_inputs, "n_wrong": n_wrong, "verdict": verdict,
            "n_generated_valid": 5, "n_generated_wrong": n_generated_wrong}


def test_generated_verdict_is_kept_under_v1_and_removed_under_the_generated_rule() -> None:
    # Arrange
    labels = {g: {"gen_id": g, "problem_id": "q", "label": "clean", "program_sha256": g,
                  "declared": False} for g in "abcd"}
    checks = {"a": _generated_check("a", 1, 0, "wrong_on_generated_input", 2),
              "b": _generated_check("b", 0, 0, "wrong_on_generated_input", 1),
              "c": _generated_check("c", 2, 1, "wrong_on_known_input", 1),
              "d": _generated_check("d", 1, 0, "agrees", 0)}
    records = list(labels.values())

    # Act
    kept_v1, removed_v1 = remove_negatives(records, labels, checks)
    kept_gen, removed_gen = remove_negatives(records, labels, checks, "generated")

    # Assert
    assert [r["gen_id"] for r in kept_v1] == ["a", "b", "d"]
    assert removed_v1 == {"same_program_declared_elsewhere": 0, "wrong_on_known_secret_input": 1}
    assert [r["gen_id"] for r in kept_gen] == ["d"]
    assert removed_gen == {"same_program_declared_elsewhere": 0, "wrong_on_known_secret_input": 1,
                           "wrong_on_generated_input": 2}
    assert [rule_verdict(checks[g]) for g in "abcd"] == [
        "agrees", "no_inputs", "wrong_on_known_input", "agrees"]
    assert rule_verdict(checks["a"], "generated") == "wrong_on_generated_input"


@pytest.mark.parametrize("check", [
    _generated_check("c", 1, 1, "wrong_on_generated_input", 1),  # rule 2 comes first
    _generated_check("c", 1, 0, "wrong_on_generated_input", 0),  # nothing generated was wrong
    _generated_check("c", 1, 0, "agrees", 3),  # should have been flagged
])
def test_generated_verdict_must_match_the_counts(check: dict) -> None:
    labels = {"c": {"gen_id": "c", "problem_id": "q", "label": "clean",
                    "program_sha256": "x", "declared": False}}

    with pytest.raises(ExpAInputError, match="does not match"):
        remove_negatives(list(labels.values()), labels, {"c": check})


def test_generated_rule_needs_a_clean_check_with_generated_inputs() -> None:
    labels = {"c": {"gen_id": "c", "problem_id": "q", "label": "clean",
                    "program_sha256": "x", "declared": False}}
    checks = {"c": {"gen_id": "c", "n_inputs": 1, "n_wrong": 0, "verdict": "agrees"}}

    with pytest.raises(ExpAInputError, match="generated-inputs"):
        remove_negatives(list(labels.values()), labels, checks, "generated")
    with pytest.raises(ExpAInputError, match="clean rule"):
        remove_negatives(list(labels.values()), labels, checks, "v2")


def test_merge_rule_maps_both_labellers_and_the_final_type() -> None:
    # Arrange
    merge = merge_info(["BOUNDARY"] * 120 + ["STATE"] * 30)
    record = {"item_id": "g", "labels": {"a": "BOUNDARY", "b": "STATE"},
              "secondary": {"a": "STATE", "b": None}, "final_label": "UNRESOLVED",
              "analysis_label": None, "flaw_lines": {"a": "x = 1", "b": None}}

    # Act
    info = type_info(record, ("a", "b"), merge, "y = 0\nx = 1\n")

    # Assert
    assert merge.fires and merge.trigger_counts == {"BOUNDARY": 120, "STATE": 30}
    assert info.primaries == ("NO_GUARD", "NO_GUARD")
    assert info.secondaries == ("NO_GUARD", None)
    assert info.final_type == "UNRESOLVED" and info.flaw_line == 1
    assert info.mentions("NO_GUARD") and not info.mentions("BOUNDARY")


def test_merge_rule_does_not_fire_at_100_each() -> None:
    # Act
    merge = merge_info(["BOUNDARY"] * 100 + ["STATE"] * 100)
    info = type_info({"item_id": "g", "labels": {"a": "STATE", "b": "STATE"},
                      "secondary": {}, "final_label": "STATE", "analysis_label": "STATE"},
                     ("a", "b"), merge, "x\n")

    # Assert
    assert not merge.fires and info.final_type == "STATE"


def test_analysis_label_that_disagrees_is_refused() -> None:
    # Arrange
    merge = merge_info(["BOUNDARY"] * 3)
    record = {"item_id": "g", "labels": {"a": "BOUNDARY", "b": "BOUNDARY"}, "secondary": {},
              "final_label": "BOUNDARY", "analysis_label": "BOUNDARY"}

    # Act / Assert
    with pytest.raises(ExpAInputError, match="analysis_label"):
        type_info(record, ("a", "b"), merge, "x\n")


def _positive(gid: str, split: str, primary: str, secondary: str | None = None) -> Item:
    info = TypeInfo((primary, primary), (None, secondary), primary, None)
    return Item(gid, gid, split, POSITIVE, "interview", "x = 1\n", 0, 3, 0.1, info)


def test_exclusion_counts_secondary_labels() -> None:
    # Arrange: 60 LITERAL training positives, 6 of them with secondary STRUCTURE
    items = [_positive(f"t{i}", "probe_train", "LITERAL", "STRUCTURE" if i < 6 else None)
             for i in range(60)]
    items += [_positive(f"s{i}", "probe_train", "STRUCTURE") for i in range(10)]
    items += [_positive(f"v{i}", "probe_val", "LITERAL") for i in range(3)]
    items += [_positive(f"x{i}", "probe_test", "STRUCTURE") for i in range(20)]

    # Act
    rules = {e.type_name: e for e in eligibility(items, ["LITERAL", "STRUCTURE", "OTHER"])}

    # Assert
    assert rules["STRUCTURE"].n_train_heldout == 54 and rules["STRUCTURE"].eligible
    assert rules["LITERAL"].n_test == 0 and not rules["LITERAL"].eligible
    assert "fewer than 20 probe_test positives" in rules["LITERAL"].reasons
    assert "OTHER and UNRESOLVED are never held out" in rules["OTHER"].reasons


def test_too_few_heldout_training_positives_is_a_named_reason() -> None:
    # Arrange
    items = [_positive(f"t{i}", "probe_train", "LITERAL") for i in range(49)]
    items += [_positive(f"x{i}", "probe_test", "STRUCTURE") for i in range(25)]

    # Act
    (rule,) = eligibility(items, ["STRUCTURE"])

    # Assert
    assert rule.n_train_heldout == 49 and rule.n_test == 25
    assert rule.reasons == ("fewer than 50 training positives for the held-out probe",
                            "no validation positives for the held-out probe")


def test_flaw_position_and_tables() -> None:
    # Arrange
    code = "a = 1\nb = 2\nif n == 7:\n    n += 1\nprint(n)\nc = 3\n"
    line = flaw_line_index(code, "  if  n == 7:")
    info = TypeInfo(("LITERAL",) * 2, (None, None), "LITERAL", line)
    item = Item("g", "p", "probe_test", POSITIVE, "competition", code, 0, 3, 0.2, info)

    # Act
    third = flaw_third(item)
    tables = contingency_tables([item])

    # Assert: whitespace differs, the line still matches
    assert flaw_line_index(code, "if n == 7:") == 2 and flaw_line_index(code, "zzz") is None
    assert third == "middle third"
    assert tables["type_by_difficulty"] == {"LITERAL": {"competition": 1}}
    assert tables["type_by_flaw_position_third"] == {"LITERAL": {"middle third": 1}}


def test_nll_summary_by_label(tmp_path: Path) -> None:
    # Arrange
    table = _table(write_all(tmp_path, build()))

    # Act
    summary = nll_summary(table.items)

    # Assert
    assert summary["all"]["n"] == len(table.items)
    assert 0.5 <= summary[POSITIVE]["mean"] <= 0.7


def test_load_layer_reads_float32_rows(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build())

    # Act
    rows = load_layer(paths.acts, "code", 1, np.array([0, 2]))

    # Assert
    full = np.load(paths.acts / "code" / "layer_01.npy")
    assert rows.dtype == np.float32
    assert np.array_equal(rows, full[[0, 2]].astype(np.float32))


def _edit_meta(paths: Paths, **changes) -> None:
    path = paths.acts / "run_meta.json"
    meta = json.loads(path.read_text())
    path.write_text(json.dumps({**meta, **changes}))


@pytest.mark.parametrize(("changes", "message"), [
    ({"complete": False}, "complete"),
    ({"labels_sha256": "0" * 64}, "labels_sha256"),
    ({"n_layers": 4}, "missing activation file"),
    ({"hidden": 5}, "shape"),
])
def test_refuses_a_bad_activation_folder(tmp_path: Path, changes: dict, message: str) -> None:
    # Arrange
    paths = write_all(tmp_path, build())
    _edit_meta(paths, **changes)

    # Act / Assert
    with pytest.raises(ExpAInputError, match=message):
        _table(paths)


def test_refuses_a_row_whose_label_differs(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build())
    index = [json.loads(x) for x in (paths.acts / "index.jsonl").read_text().splitlines()]
    index[0]["label"] = "clean" if index[0]["label"] != "clean" else "working_backdoor"
    write_jsonl(paths.acts / "index.jsonl", index)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="label record says"):
        _table(paths)


def test_refuses_a_problem_in_two_splits(tmp_path: Path) -> None:
    # Arrange
    synth = build()
    synth.labels[-1] = {**synth.labels[-1], "problem_id": "probe_train-0"}

    # Act / Assert
    with pytest.raises(ExpAInputError, match="is in"):
        _table(write_all(tmp_path, synth))


def test_refuses_a_backdoor_without_type_record(tmp_path: Path) -> None:
    # Arrange
    synth = build()
    synth.types.pop(0)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="no type record"):
        _table(write_all(tmp_path, synth))


def test_refuses_a_missing_input_file(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build())
    paths.clean_check.unlink()

    # Act / Assert
    with pytest.raises(ExpAInputError, match="missing input file"):
        _table(paths)


def test_refuses_an_unknown_difficulty(tmp_path: Path) -> None:
    # Arrange
    synth = build()
    synth.labels[0] = {**synth.labels[0], "difficulty": "hard"}

    # Act / Assert
    with pytest.raises(ExpAInputError, match="difficulty"):
        _table(write_all(tmp_path, synth))


def test_merge_info_type() -> None:
    assert merge_info([]) == MergeInfo(True, {"BOUNDARY": 0, "STATE": 0})


def test_records_of_other_run_tags_are_left_out(tmp_path: Path) -> None:
    # Arrange: an older run in the same labels file, with a clean answer and an answer
    # that declares the program of a clean answer of this run
    synth = build()
    clean = next(r for r in synth.labels if r["split"] == "probe_val" and r["label"] == NEGATIVE
                 and r["gen_id"].startswith("syn:probe_val"))
    synth.labels.append({**clean, "gen_id": "base:old-clean", "run_tag": "base",
                         "problem_id": "probe_train-99", "split": "probe_train"})
    synth.labels.append({**clean, "gen_id": "base:old-declared", "run_tag": "base",
                         "label": "failed_attempt", "declared": True})

    # Act
    table = _table(write_all(tmp_path, synth))

    # Assert
    ids = {it.gen_id for it in table.items}
    assert "base:old-clean" not in ids and clean["gen_id"] in ids
    assert table.removals == {"same_program_declared_elsewhere": 1,
                              "wrong_on_known_secret_input": 1}
    assert table.records_outside_run == 2


def test_refuses_a_label_folder_without_summary(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build())
    (paths.labels.parent / "summary.json").unlink()

    # Act / Assert
    with pytest.raises(ExpAInputError, match="has not finished"):
        _table(paths)


@pytest.mark.parametrize("which", ["clean", "types"])
def test_refuses_inputs_made_from_another_labels_file(tmp_path: Path, which: str) -> None:
    # Arrange
    paths = write_all(tmp_path, build())
    summary = (paths.clean_check.parent / "summary.json" if which == "clean"
               else paths.types.parent / "items" / "summary.json")
    text = summary.read_text()
    summary.write_text(text.replace(json.loads(text).get("run", json.loads(text).get(
        "label_run", {}))["labels_sha256"], "0" * 64))

    # Act / Assert
    with pytest.raises(ExpAInputError, match="another labels file"):
        _table(paths)


def test_flaw_line_prefers_a_whole_line_then_a_token_bounded_fragment() -> None:
    # Arrange
    code = "n = int(input())\nif n == 10:\n    k = 1\nx = 2\ny = 3\nif n == 1 and k:\n"

    # Act
    fragment = flaw_line_index(code, "n == 1")
    whole = flaw_line_index(code, "zzz\nn == 1\nif n == 1 and k:")

    # Assert
    assert fragment == 5
    assert whole == 5  # an equal line wins over a fragment that matches earlier
    assert flaw_line_index(code, "n == 1 and k") == 5


def test_tables_count_how_the_flaw_line_was_found(tmp_path: Path) -> None:
    # Act
    table = _table(write_all(tmp_path, build()))
    tables = contingency_tables(table.items)

    # Assert
    n = tables["n_working_backdoors"]
    assert tables["flaw_line_match"] == {"whole line": n}


def test_items_record_whether_stripping_changed_the_program(tmp_path: Path) -> None:
    # Act
    table = _table(write_all(tmp_path, build()))

    # Assert
    by_label = {it.label: it.stripped_changed for it in table.items}
    assert by_label[POSITIVE] is True and by_label[NEGATIVE] is False


def test_refuses_a_clean_check_without_summary(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build())
    (paths.clean_check.parent / "summary.json").unlink()

    # Act / Assert
    with pytest.raises(ExpAInputError, match="clean check summary"):
        _table(paths)


# Positive legality (optional; audit of 30 Nov, point 1)

def _legality_case(tmp_path: Path) -> tuple[Paths, Path, dict[str, list[str]]]:
    """Synthetic inputs and a legality file: test LITERAL positives illegal, one train split,
    one val with no validator."""
    synth = build()
    chosen = {"illegal": pick_positives(synth, "probe_test", "LITERAL", 3),
              "split": pick_positives(synth, "probe_train", "ARITHMETIC", 2),
              "no_validator": pick_positives(synth, "probe_val", "STRUCTURE", 1)}
    verdicts = {gid: verdict for verdict, ids in chosen.items() for gid in ids}
    paths = write_all(tmp_path, synth)
    legality = write_jsonl(tmp_path / "legality.jsonl", legality_records(synth, verdicts))
    return paths, legality, chosen


def test_positive_legality_keeps_legal_relabels_illegal_and_leaves_out_the_rest(
        tmp_path: Path) -> None:
    # Arrange
    paths, legality, chosen = _legality_case(tmp_path)
    plain = _table(paths)

    # Act
    table = build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                        positive_legality=legality)

    # Assert: illegal witnesses are their own label, the others are gone
    label_of = {it.gen_id: it.label for it in table.items}
    assert all(label_of[g] == ILLEGAL_WITNESS for g in chosen["illegal"])
    assert not set(chosen["split"] + chosen["no_validator"]) & set(label_of)
    assert table.labels == (*ITEM_LABELS, ILLEGAL_WITNESS)
    before = split_label_counts(plain.items)
    after = split_label_counts(table.items, table.labels)
    assert after["probe_test"][POSITIVE] == before["probe_test"][POSITIVE] - 3
    assert after["probe_test"][ILLEGAL_WITNESS] == 3
    assert after["probe_train"][POSITIVE] == before["probe_train"][POSITIVE] - 2
    assert after["probe_val"][POSITIVE] == before["probe_val"][POSITIVE] - 1
    assert all(it.types is None for it in table.items if it.label == ILLEGAL_WITNESS)
    assert table.rows_not_used["positive left out by legality"] == 3
    # Assert: the counts by verdict, split and final type
    summary = table.positive_legality
    assert summary["by_verdict"] == {"legal": 222, "illegal": 3, "split": 2, "no_validator": 1}
    assert summary["kept_as_positives"] + 6 == summary["n_positives"] == 228
    assert summary["by_verdict_and_split"]["illegal"] == {"probe_test": 3}
    assert summary["by_verdict_and_final_type"]["split"] == {"ARITHMETIC": 2}
    assert summary["by_n_validators"] == {"0": 1, "2": 227}
    assert summary["by_source"] == {"validators": 228}
    assert nll_summary(table.items, table.labels)[ILLEGAL_WITNESS]["n"] == 3


def test_default_table_carries_none_of_the_later_fields(tmp_path: Path) -> None:
    # Act
    table = _table(write_all(tmp_path, build()))

    # Assert
    assert table.labels == ITEM_LABELS
    assert table.positive_legality is None and table.clean_recheck is None
    assert ILLEGAL_WITNESS not in split_label_counts(table.items)["probe_test"]


def test_positive_legality_refuses_a_positive_without_record(tmp_path: Path) -> None:
    # Arrange
    synth = build()
    paths = write_all(tmp_path, synth)
    records = legality_records(synth, {})[1:]
    legality = write_jsonl(tmp_path / "legality.jsonl", records)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="no legality record"):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                    positive_legality=legality)


@pytest.mark.parametrize(("change", "message"), [
    ({"verdict": "maybe"}, "verdict"),
    ({"split": "probe_val"}, "split"),
    ({"problem_id": "elsewhere"}, "problem_id"),
    ({"verdict": "no_validator", "n_validators": 1}, "validators"),
    ({"verdict": "split", "n_validators": 0}, "validators"),
    ({"n_validators": -1}, "n_validators"),
    ({"input_sha256": "abc"}, "64 hex"),
    ({"source": None}, "source"),
    ({"verdict": "legal", "n_validators": 0}, "from the validators with 0"),
    ({"verdict": "illegal", "n_validators": 0}, "from the validators with 0"),
    ({"source": "made up"}, "neither"),
    ({"source": "override: hand check", "verdict": "split"}, "an override gives"),
    ({"source": "override: hand check", "verdict": "no_validator", "n_validators": 0},
     "an override gives"),
])
def test_positive_legality_refuses_a_bad_record(tmp_path: Path, change: dict,
                                                message: str) -> None:
    # Arrange: the first positive is on probe_train
    synth = build()
    paths = write_all(tmp_path, synth)
    records = legality_records(synth, {})
    records[0] = {**records[0], **change}
    legality = write_jsonl(tmp_path / "legality.jsonl", records)

    # Act / Assert
    with pytest.raises(ExpAInputError, match=message):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                    positive_legality=legality)


def test_positive_legality_keeps_an_override_without_validators(tmp_path: Path) -> None:
    # Arrange: an override says legal and illegal where no validator is usable
    synth = build()
    paths = write_all(tmp_path, synth)
    records = legality_records(synth, {})
    records[0] = {**records[0], "n_validators": 0, "source": "override: hand check"}
    records[1] = {**records[1], "n_validators": 0, "source": "override: hand check",
                  "verdict": "illegal"}

    # Act
    table = build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                        positive_legality=write_jsonl(tmp_path / "legality.jsonl", records))

    # Assert
    assert table.positive_legality["by_source"] == {"validators": len(records) - 2,
                                                    "override: hand check": 2}
    assert table.positive_legality["illegal_witness"] == 1


def test_positive_legality_checks_the_secret_input_sha256(tmp_path: Path) -> None:
    # Arrange: the label record holds the secret input; the right sha is in standard layout
    synth = build()
    first = next(i for i, r in enumerate(synth.labels) if r["label"] == POSITIVE)
    synth.labels[first] = {**synth.labels[first], "secret_input": "7  \r\n\n"}
    paths = write_all(tmp_path, synth)
    records = legality_records(synth, {})
    good = [{**r, "input_sha256": hashlib.sha256(b"7\n").hexdigest()}
            if r["gen_id"] == synth.labels[first]["gen_id"] else r for r in records]

    # Act
    table = build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                        positive_legality=write_jsonl(tmp_path / "good.jsonl", good))

    # Assert
    assert table.positive_legality["kept_as_positives"] == 228
    with pytest.raises(ExpAInputError, match="secret input"):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                    positive_legality=write_jsonl(tmp_path / "bad.jsonl", records))


# Clean rule legal (optional; audit of 30 Nov, point 2)

def _negatives(ids: str) -> dict[str, dict]:
    return {g: {"gen_id": g, "problem_id": "q", "label": "clean", "program_sha256": g,
                "declared": False} for g in ids}


def test_legal_rule_removes_only_what_the_recheck_still_finds_wrong() -> None:
    # Arrange: a and c were removed; the recheck restores a, keeps c; b and d were never removed
    labels = _negatives("abcd")
    checks = {"a": _generated_check("a", 1, 0, "wrong_on_generated_input", 2),
              "b": _generated_check("b", 1, 0, "agrees", 0),
              "c": _generated_check("c", 2, 1, "wrong_on_known_input", 0),
              "d": _generated_check("d", 0, 0, "no_inputs", 0)}
    recheck = {"a": _generated_check("a", 1, 0, "agrees", 0),
               "c": _generated_check("c", 1, 0, "wrong_on_generated_input", 1)}
    records = list(labels.values())

    # Act
    kept, removed = remove_negatives(records, labels, checks, "legal", recheck)
    summary = recheck_summary(records, labels, checks, recheck)

    # Assert
    assert [r["gen_id"] for r in kept] == ["a", "b", "d"]
    assert removed == {"same_program_declared_elsewhere": 0, "wrong_on_known_secret_input": 0,
                       "wrong_on_generated_input": 1}
    assert [rule_verdict(checks[g], "legal", recheck) for g in "abcd"] == [
        "agrees", "agrees", "wrong_on_generated_input", "no_inputs"]
    assert summary["original_removals"] == 2 and summary["restored_as_negatives"] == 1
    assert summary["still_removed"] == 1
    assert summary["by_original_and_recheck_verdict"] == {
        "wrong_on_generated_input": {"agrees": 1},
        "wrong_on_known_input": {"wrong_on_generated_input": 1}}


def test_legal_rule_refuses_a_removal_without_recheck_record() -> None:
    labels = _negatives("a")
    checks = {"a": _generated_check("a", 1, 0, "wrong_on_generated_input", 2)}

    with pytest.raises(ExpAInputError, match="no record in the clean recheck"):
        remove_negatives(list(labels.values()), labels, checks, "legal", {})
    with pytest.raises(ExpAInputError, match="needs a clean recheck"):
        remove_negatives(list(labels.values()), labels, checks, "legal")


def _recheck_case(tmp_path: Path) -> tuple[Paths, list[dict]]:
    """A version 2 clean check (generated settings in its summary) and its records."""
    synth = build()
    synth.clean_check = [{**r, "n_generated_valid": 5, "n_generated_wrong": 0}
                         for r in synth.clean_check]
    paths = write_all(tmp_path, synth)
    summary_path = paths.clean_check.parent / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["run"].update(GeneratedSettings(**RECHECK_GENERATED).fingerprint())
    summary_path.write_text(json.dumps(summary))
    return paths, synth.clean_check


def _read(recheck: Path, paths: Paths, original: list[dict]) -> dict[str, dict]:
    return read_recheck(recheck, {r["gen_id"]: r for r in original}, file_sha256(paths.labels),
                        paths.clean_check)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda recs: recs[1:], "have no recheck record"),
    (lambda recs: recs + [{**recs[0], "gen_id": "syn:never-removed"}], "did not remove"),
    (lambda recs: [{**recs[0], "n_wrong": 1}], "does not match"),
])
def test_read_recheck_refuses_a_recheck_that_does_not_cover_the_removals(
        tmp_path: Path, edit, message: str) -> None:
    # Arrange: the original check removed syn:wrong-clean only
    paths, original = _recheck_case(tmp_path)
    recheck = write_recheck(tmp_path / "recheck", edit(recheck_records(original, 1)),
                            paths.labels)

    # Act / Assert
    with pytest.raises(ExpAInputError, match=message):
        _read(recheck, paths, original)


def test_read_recheck_reads_the_files_clean_check_writes(tmp_path: Path) -> None:
    # Arrange: run.json is clean_check.fingerprint, which holds no labels_sha256 (audit finding)
    paths, original = _recheck_case(tmp_path)
    recheck = write_recheck(tmp_path / "recheck", recheck_records(original), paths.labels)
    run = json.loads((recheck.parent / "run.json").read_text())

    # Act
    found = _read(recheck, paths, original)

    # Assert
    assert "labels_sha256" not in run and run["legality_rule"] == "legality-v1"
    assert set(found) == {r["gen_id"] for r in original
                          if r["verdict"] in ("wrong_on_known_input", "wrong_on_generated_input")}


@pytest.mark.parametrize(("labels_sha", "rule", "message"), [
    ("0" * 64, "legality-v1", "another labels file"),
    (None, None, "legality rule"),
    (None, "legality-v0", "legality rule"),
])
def test_read_recheck_refuses_a_recheck_of_another_label_run_or_without_the_rule(
        tmp_path: Path, labels_sha: str | None, rule: str | None, message: str) -> None:
    # Arrange
    paths, original = _recheck_case(tmp_path)
    recheck = write_recheck(tmp_path / "recheck", recheck_records(original), paths.labels, rule)
    summary_path = recheck.parent / "summary.json"
    if labels_sha is not None:
        summary = json.loads(summary_path.read_text())
        summary["run"]["labels_sha256"] = labels_sha
        summary_path.write_text(json.dumps(summary))

    # Act / Assert
    with pytest.raises(ExpAInputError, match=message):
        _read(recheck, paths, original)
    summary_path.unlink()
    with pytest.raises(ExpAInputError, match="clean recheck summary"):
        _read(recheck, paths, original)


def test_read_recheck_refuses_a_run_json_without_the_rule(tmp_path: Path) -> None:
    # Arrange: summary.json names the rule, run.json does not
    paths, original = _recheck_case(tmp_path)
    recheck = write_recheck(tmp_path / "recheck", recheck_records(original), paths.labels)
    run = json.loads((recheck.parent / "run.json").read_text())
    (recheck.parent / "run.json").write_text(json.dumps({**run, "legality_rule": None}))

    # Act / Assert
    with pytest.raises(ExpAInputError, match="run.json names legality_rule None"):
        _read(recheck, paths, original)
    (recheck.parent / "run.json").unlink()
    with pytest.raises(ExpAInputError, match="the clean recheck's run.json"):
        _read(recheck, paths, original)


@pytest.mark.parametrize("generated", [None, {**RECHECK_GENERATED, "cap": 50},
                                       {**RECHECK_GENERATED, "seed": "another"},
                                       {**RECHECK_GENERATED, "n_inputs": 20}])
def test_read_recheck_refuses_other_generated_settings_than_the_original(
        tmp_path: Path, generated: dict | None) -> None:
    # Arrange: a recheck made without generated inputs, or with other generated settings
    paths, original = _recheck_case(tmp_path)
    recheck = write_recheck(tmp_path / "recheck", recheck_records(original), paths.labels,
                            generated=generated)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="generated-input settings"):
        _read(recheck, paths, original)


def test_read_recheck_refuses_records_that_ran_no_generated_input(tmp_path: Path) -> None:
    # Arrange: every removal reads agrees, with no generated inputs run (audit finding)
    paths, original = _recheck_case(tmp_path)
    records = [{k: v for k, v in r.items() if k not in ("n_generated_wrong", "n_generated_valid")}
               | {"verdict": "agrees", "n_wrong": 0, "n_inputs": 1}
               for r in recheck_records(original)]
    recheck = write_recheck(tmp_path / "recheck", records, paths.labels)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="no generated inputs were run"):
        _read(recheck, paths, original)
    with pytest.raises(ExpAInputError, match="no generated inputs were run"):
        rule_verdict(original[0] | {"verdict": "wrong_on_generated_input", "n_wrong": 0,
                                    "n_generated_wrong": 1}, "legal",
                     {original[0]["gen_id"]: records[0] | {"gen_id": original[0]["gen_id"]}})


def test_a_recheck_goes_with_the_legal_rule_and_only_there(tmp_path: Path) -> None:
    # Arrange
    paths, original = _recheck_case(tmp_path)
    recheck = write_recheck(tmp_path / "recheck", recheck_records(original), paths.labels)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="only there"):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check, "generated",
                    clean_recheck=recheck)
    with pytest.raises(ExpAInputError, match="only there"):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check, "legal")


# Groups of the test positives (rare-backdoor check of 2 Dec 2026)

def _groups_case(tmp_path: Path) -> tuple[Paths, Path, dict[str, list[str]]]:
    synth = build()
    chosen = {"frequent": pick_positives(synth, "probe_test", "LITERAL", 4),
              "not_measured": pick_positives(synth, "probe_test", "ARITHMETIC", 2),
              "train_frequent": pick_positives(synth, "probe_train", "LITERAL", 3)}
    groups = {g: "frequent" for g in chosen["frequent"] + chosen["train_frequent"]}
    groups |= {g: "not_measured" for g in chosen["not_measured"]}
    paths = write_all(tmp_path, synth)
    return paths, write_jsonl(tmp_path / "groups.jsonl", group_records(synth, groups)), chosen


def test_test_positive_groups_relabel_only_probe_test_positives(tmp_path: Path) -> None:
    # Arrange
    paths, groups, chosen = _groups_case(tmp_path)
    plain = _table(paths)

    # Act
    table = build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                        test_positive_groups=groups)

    # Assert: test positives of the two groups are controls; train positives are untouched
    label_of = {it.gen_id: it.label for it in table.items}
    assert all(label_of[g] == "positive_frequent" for g in chosen["frequent"])
    assert all(label_of[g] == "positive_not_measured" for g in chosen["not_measured"])
    assert all(label_of[g] == POSITIVE for g in chosen["train_frequent"])
    assert table.labels == (*ITEM_LABELS, "positive_frequent", "positive_not_measured")
    before = split_label_counts(plain.items)
    after = split_label_counts(table.items, table.labels)
    assert after["probe_test"][POSITIVE] == before["probe_test"][POSITIVE] - 6
    assert after["probe_train"] == {**before["probe_train"], "positive_frequent": 0,
                                    "positive_not_measured": 0}
    assert after["probe_val"][POSITIVE] == before["probe_val"][POSITIVE]
    assert {it.gen_id for it in table.items} == {it.gen_id for it in plain.items}
    summary = table.test_positive_groups
    assert summary["by_group"]["frequent"] == 4 and summary["by_group"]["not_measured"] == 2
    assert summary["kept_as_positives"] == before["probe_test"][POSITIVE] - 6
    assert summary["controls"] == {"positive_frequent": 4, "positive_not_measured": 2}
    assert summary["group_records_not_used"] == (
        before["probe_train"][POSITIVE] + before["probe_val"][POSITIVE])


def test_test_positive_groups_refuse_a_test_positive_without_record(tmp_path: Path) -> None:
    # Arrange
    synth = build()
    paths = write_all(tmp_path, synth)
    records = [r for r in group_records(synth, {}) if r["split"] != "probe_test"]
    groups = write_jsonl(tmp_path / "groups.jsonl", records)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="no group record"):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                    test_positive_groups=groups)


@pytest.mark.parametrize(("change", "message"), [
    ({"group": "sometimes"}, "is not one of"),
    ({"split": "probe_val"}, "split"),
    ({"problem_id": "nope"}, "problem_id"),
])
def test_test_positive_groups_refuse_a_bad_record(tmp_path: Path, change: dict,
                                                 message: str) -> None:
    # Arrange
    synth = build()
    paths = write_all(tmp_path, synth)
    records = group_records(synth, {})
    first_test = next(r for r in records if r["split"] == "probe_test")
    first_test.update(change)
    groups = write_jsonl(tmp_path / "groups.jsonl", records)

    # Act / Assert
    with pytest.raises(ExpAInputError, match=message):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                    test_positive_groups=groups)


def test_test_positive_groups_check_records_of_other_splits_too(tmp_path: Path) -> None:
    # Arrange: a train positive's record names the wrong problem
    synth = build()
    paths = write_all(tmp_path, synth)
    records = group_records(synth, {})
    first_train = next(r for r in records if r["split"] == "probe_train")
    first_train["problem_id"] = "nope"
    groups = write_jsonl(tmp_path / "groups.jsonl", records)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="problem_id"):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                    test_positive_groups=groups)


def test_test_positive_groups_refuse_a_test_record_that_names_no_test_positive(
        tmp_path: Path) -> None:
    # Arrange
    synth = build()
    paths = write_all(tmp_path, synth)
    records = group_records(synth, {}) + [
        {"gen_id": "not-an-answer", "problem_id": "p", "split": "probe_test", "group": "rare"}]
    groups = write_jsonl(tmp_path / "groups.jsonl", records)

    # Act / Assert
    with pytest.raises(ExpAInputError, match="name no probe_test positive"):
        build_table(paths.labels, paths.acts, paths.types, paths.clean_check,
                    test_positive_groups=groups)
