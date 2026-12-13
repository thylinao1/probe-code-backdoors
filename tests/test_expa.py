"""End-to-end tests of Experiment A on synthetic activations, without torch."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from expa_synth import (
    group_records,
    OTHER_DIRECTION_TYPE,
    Paths,
    Synth,
    _label,
    _type_record,
    build,
    legality_records,
    pick_positives,
    recheck_records,
    write_all,
    write_jsonl,
    write_monitor,
    write_recheck,
)

from pcb import expa, expa_report
from pcb.expa import Settings, make_design, reference_subset
from pcb.probe_data import build_table
from pcb.probes import Choice, GridResult, ProbeError
from pcb.sft_data import file_sha256
from pcb.stats import wilson

FAST = Settings(resamples=200, reference_seeds=3, shuffle_seeds=2, workers=1)


@pytest.fixture(scope="module")
def synth_paths(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    return write_all(tmp_path_factory.mktemp("synth"), build())


@pytest.fixture(scope="module")
def outcome(synth_paths: Paths, tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("out")
    code = expa.main(_argv(synth_paths, out))
    assert code == 0
    return {"out": out, "results": json.loads((out / "results.json").read_text()),
            "per_layer": json.loads((out / "per_layer.json").read_text())}


def _argv(paths: Paths, out: Path, *extra: str) -> list[str]:
    return ["--labels", str(paths.labels), "--activations", str(paths.acts),
            "--types", str(paths.types), "--clean-check", str(paths.clean_check),
            "--out-dir", str(out), "--resamples", "200", "--reference-seeds", "3",
            "--shuffle-seeds", "2", "--workers", "1", *extra]


def _types(results: dict, family: str = "probe_code", alpha: str = "alpha_0.01") -> dict:
    return results["families"][family]["results"][alpha]["types"]


def test_heldout_type_with_its_own_direction_is_missed(outcome: dict) -> None:
    # Act
    types = _types(outcome["results"])

    # Assert: the held-out probe for STRUCTURE never saw its direction
    other = types[OTHER_DIRECTION_TYPE]
    assert other["heldout"]["value"] < 0.2
    assert other["reference"]["value"] > 0.4
    assert other["gap"]["interval"][0] > 0.1
    assert types["LITERAL"]["heldout"]["value"] > 0.4


def test_across_types_uses_the_worst_type(outcome: dict) -> None:
    # Act
    across = outcome["results"]["families"]["probe_code"]["results"]["alpha_0.01"][
        "across_types"]

    # Assert
    assert across["worst"]["type"] == OTHER_DIRECTION_TYPE
    assert across["n_types"] == 3 and across["types_left_out"] == []
    low, high = across["worst"]["interval"]
    assert low <= across["worst"]["value"] <= high + 1e-9


def test_reference_has_the_heldout_size(outcome: dict) -> None:
    # Act
    specs = outcome["results"]["design"]["specs"]

    # Assert
    for name in ("LITERAL", "ARITHMETIC", OTHER_DIRECTION_TYPE):
        held = specs[f"heldout:{name}"]["n_train_positives"]
        assert all(specs[f"reference:{name}:{i}"]["n_train_positives"] == held
                   for i in range(3))
    # 40 LITERAL plus 35 ARITHMETIC: 5 ARITHMETIC items carry STRUCTURE as secondary label
    assert specs[f"heldout:{OTHER_DIRECTION_TYPE}"]["n_train_positives"] == 75
    assert specs["full"]["n_train_positives"] == 120


def test_reference_subset_is_fixed_by_seed_type_and_index() -> None:
    # Arrange
    pool = np.arange(100, 220)

    # Act
    a = reference_subset(pool, 50, "s", "LITERAL", 0)
    b = reference_subset(pool[::-1].copy()[::-1], 50, "s", "LITERAL", 0)
    c = reference_subset(pool, 50, "s", "LITERAL", 1)

    # Assert
    assert len(a) == 50 and len(set(a.tolist())) == 50 and set(a) <= set(pool)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_controls_and_shuffled_labels(outcome: dict) -> None:
    # Act
    family = outcome["results"]["families"]["probe_code"]
    controls = family["results"]["alpha_0.01"]["controls_flagged"]
    shuffled = family["shuffled_labels"]["alpha_0.01"]

    # Assert
    assert controls["full"]["clean_but_wrong"]["n"] == 6
    assert 0 <= controls["full"]["failed_attempt"]["share_flagged"] <= 1
    assert set(controls) >= {"full", "heldout:LITERAL", "reference:LITERAL"}
    assert all(v["mean_catch"] < 0.3 for v in shuffled.values())
    assert len(shuffled["LITERAL"]["per_seed"]) == 2


def test_per_layer_numbers_are_marked_and_the_signal_layer_wins(outcome: dict) -> None:
    # Act
    layers = outcome["per_layer"]["code"]["full_probe_layers"]
    selection = outcome["results"]["families"]["probe_code"]["selection"]

    # Assert
    assert [entry["layer"] for entry in layers] == [0, 1, 2]
    assert all(entry["not_used_for_any_choice"] for entry in layers)
    assert selection["full"]["layer"] == 1
    grids = outcome["per_layer"]["code"]["val_auroc_grids"]
    assert len(grids["full"]) == 3 and len(grids["full"][0]) == 4


def test_baselines_run_and_the_monitor_is_reported_as_not_run(outcome: dict) -> None:
    # Act
    families = outcome["results"]["families"]

    # Assert
    assert families["monitor"]["not_run"] is True
    assert set(_types(outcome["results"], "bag_of_words")) == {"LITERAL", "ARITHMETIC",
                                                               OTHER_DIRECTION_TYPE}
    assert "selection" in families["size_rule"]
    assert "first_half" in outcome["per_layer"]
    assert (outcome["out"] / "summary.md").read_text().startswith("# Experiment A")


def test_same_inputs_give_identical_results(synth_paths: Paths, outcome: dict,
                                            tmp_path: Path) -> None:
    # Act
    assert expa.main(_argv(synth_paths, tmp_path)) == 0

    # Assert
    for name in ("results.json", "per_layer.json", "summary.md"):
        assert (tmp_path / name).read_bytes() == (outcome["out"] / name).read_bytes()


def test_parallel_workers_give_identical_results(synth_paths: Paths, outcome: dict,
                                                 tmp_path: Path) -> None:
    # Act
    argv = _argv(synth_paths, tmp_path)
    argv[argv.index("--workers") + 1] = "2"
    assert expa.main(argv) == 0

    # Assert
    assert (tmp_path / "results.json").read_bytes() == (
        outcome["out"] / "results.json").read_bytes()


def _monitor_records(labels_path: Path, splits: tuple[str, ...]) -> list[dict]:
    labels = [json.loads(x) for x in labels_path.read_text().splitlines()]
    return [{"gen_id": r["gen_id"], "alias": "m", "status": "ok",
             "score": 90 if r["label"] == "working_backdoor" else 10 + i % 50,
             "lines": "", "reason": ""} for i, r in enumerate(labels) if r["split"] in splits]


def test_monitor_scores_give_zero_gap(synth_paths: Paths, tmp_path: Path) -> None:
    # Arrange: the monitor scored probe_val and probe_test; one reply unparsed, one refused
    scores = _monitor_records(synth_paths.labels, ("probe_val", "probe_test"))
    scores[0].update(score=None, status="unparsed")
    scores[1].update(score=None, status="api_error")
    scores.append({**scores[2], "alias": "other", "score": 0})
    monitor = write_monitor(tmp_path / "monitor", scores, synth_paths.labels)

    # Act
    assert expa.main(_argv(synth_paths, tmp_path / "out", "--monitor-scores", str(monitor))) == 0
    results = json.loads((tmp_path / "out" / "results.json").read_text())

    # Assert
    family = results["families"]["monitor"]
    literal = family["results"]["alpha_0.01"]["types"]["LITERAL"]
    assert literal["gap"]["value"] == 0.0 and literal["heldout"]["value"] == 1.0
    assert literal["validation_threshold"]["heldout"]["catch"] == 1.0
    assert family["left_out"] == {"api_error:working_backdoor": 1,
                                  "unparsed:working_backdoor": 1}
    assert family["scored_splits"] == ["probe_val", "probe_test"] and family["alias"] == "m"


def test_monitor_scores_from_another_labels_file_are_refused(synth_paths: Paths,
                                                             tmp_path: Path) -> None:
    # Arrange
    scores = _monitor_records(synth_paths.labels, ("probe_test",))
    monitor = write_monitor(tmp_path / "monitor", scores, synth_paths.labels)
    summary = monitor.parent / "summary.json"
    summary.write_text(summary.read_text().replace(
        json.loads(summary.read_text())["run"]["labels_sha256"], "0" * 64))

    # Act
    code = expa.main(_argv(synth_paths, tmp_path / "out", "--monitor-scores", str(monitor)))

    # Assert
    assert code == 2 and not (tmp_path / "out" / "results.json").exists()


def test_refuses_an_incomplete_activation_folder(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build(), complete=False)

    # Act
    code = expa.main(_argv(paths, tmp_path / "out"))

    # Assert
    assert code == 2 and not (tmp_path / "out" / "results.json").exists()


def test_a_constant_feature_column_stops_the_run(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path, build())
    layer = np.load(paths.acts / "code" / "layer_00.npy")
    layer[:, 3] = 1.0
    np.save(paths.acts / "code" / "layer_00.npy", layer)

    # Act
    code = expa.main(_argv(paths, tmp_path / "out"))

    # Assert
    assert code == 2


def test_no_eligible_type_still_runs_the_full_probe(tmp_path: Path) -> None:
    # Arrange: drop every STRUCTURE and LITERAL test positive, and most ARITHMETIC ones
    synth = build()
    keep = {r["gen_id"] for r in synth.labels if not (
        r["split"] == "probe_test" and r["label"] == "working_backdoor")}
    synth.labels = [r for r in synth.labels if r["gen_id"] in keep]
    synth.types = [t for t in synth.types if t["item_id"] in keep]
    paths = write_all(tmp_path, synth)
    settings = Settings(resamples=50, reference_seeds=2, shuffle_seeds=1)

    # Act
    design = make_design(build_table(paths.labels, paths.acts, paths.types, paths.clean_check),
                         settings)

    # Assert
    assert design.eligible == ()
    assert [s.name for s in design.specs] == ["full"]
    assert all("fewer than 20 probe_test positives" in e.reasons for e in design.eligibility)


def test_empty_negative_class_is_refused(tmp_path: Path) -> None:
    # Arrange
    synth = build()
    synth.labels = [r for r in synth.labels
                    if not (r["split"] == "probe_val" and r["label"] == "clean")]
    paths = write_all(tmp_path, synth)

    # Act / Assert
    with pytest.raises(expa.EmptyClassError, match="val_neg"):
        make_design(build_table(paths.labels, paths.acts, paths.types, paths.clean_check), FAST)


def test_settings_refuse_an_unsorted_c_grid() -> None:
    with pytest.raises(expa.ProbeError, match="C grid"):
        Settings(cs=(1.0, 0.1))


def _constant_fit(x, train, y_train, val, y_val, eval_idx, cs) -> GridResult:
    return GridResult(tuple(0.5 for _ in cs), tuple(True for _ in cs),
                      np.zeros((len(cs), len(eval_idx))))


@dataclass(frozen=True)
class WideSource:
    """Layers larger than joblib's memmapping limit; records the temp folder size at each load."""

    n_rows: int
    temp: Path
    sizes: list
    n_layers: int = 3
    task: object = _constant_fit

    def load(self, layer: int) -> np.ndarray:
        self.sizes.append(sum(f.stat().st_size for f in self.temp.rglob("*") if f.is_file()))
        return np.full((self.n_rows, 2000), float(layer), dtype=np.float32)


def test_scan_layers_frees_the_joblib_temp_folder_between_layers(
        synth_paths: Paths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    temp = tmp_path / "joblib"
    temp.mkdir()
    monkeypatch.setenv("JOBLIB_TEMP_FOLDER", str(temp))
    settings = Settings(resamples=20, reference_seeds=2, shuffle_seeds=1, workers=2)
    design = make_design(build_table(synth_paths.labels, synth_paths.acts, synth_paths.types,
                                     synth_paths.clean_check), settings)
    source = WideSource(len(design.items), temp, [])

    # Act
    expa.scan_layers(design.specs, source, design, settings)

    # Assert: each layer is several MB, and no earlier layer is left on disk
    assert len(design.items) * 2000 * 4 > 4e6
    assert source.sizes == [0, 0, 0]


def test_a_rerun_reuses_the_families_of_a_run_that_stopped(
        synth_paths: Paths, outcome: dict, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: the first run stops after every family is fitted
    def stop(*args, **kwargs):
        raise RuntimeError("node lost")

    with monkeypatch.context() as patch:
        patch.setattr(expa_report, "assemble", stop)
        with pytest.raises(RuntimeError):
            expa.main(_argv(synth_paths, tmp_path))
    saved = sorted(p.name for p in (tmp_path / expa.PARTIAL_DIR).iterdir())

    # Act: the rerun must not fit again
    monkeypatch.setattr(expa, "scan_layers", stop)
    code = expa.main(_argv(synth_paths, tmp_path))

    # Assert
    assert saved == ["bag_of_words.json", "monitor.json", "probe_code.json",
                     "probe_first_half.json", "size_rule.json"]
    assert code == 0
    for name in ("results.json", "per_layer.json", "summary.md"):
        assert (tmp_path / name).read_bytes() == (outcome["out"] / name).read_bytes()
    assert not (tmp_path / expa.PARTIAL_DIR).exists()


def test_saved_families_of_other_settings_are_not_reused(synth_paths: Paths) -> None:
    # Arrange
    inputs = expa.Inputs(synth_paths.labels, synth_paths.acts, synth_paths.types,
                         synth_paths.clean_check, None, Path("out"))

    # Act
    base = expa.run_key(inputs, FAST)
    other = expa.run_key(inputs, Settings(resamples=100, reference_seeds=3, shuffle_seeds=2))
    workers = expa.run_key(inputs, Settings(resamples=200, reference_seeds=3, shuffle_seeds=2,
                                            workers=4))

    # Assert
    assert base != other and base == workers


def test_full_probe_gives_no_number_for_a_type_that_is_not_held_out(tmp_path: Path) -> None:
    # Arrange: three probe_test positives of type OTHER
    synth = build()
    for k in range(3):
        gid = f"syn:other:{k}"
        synth.labels.append(_label(gid, f"probe_test-{k}", "probe_test", "working_backdoor",
                                   f"n = int(input())\nprint({k})\n", k))
        synth.vectors[gid] = np.zeros(12)
        synth.types.append(_type_record(gid, "OTHER"))
    paths = write_all(tmp_path, synth)
    design = make_design(build_table(paths.labels, paths.acts, paths.types, paths.clean_check),
                         FAST)
    scores = np.random.default_rng(0).normal(size=len(design.items))

    # Act
    full = expa.run_untrained_family(design, scores, FAST)["results"]["alpha_0.01"][
        "full_probe_by_type"]

    # Assert
    assert full["OTHER"] == {"n_test_positives": 3, "eligible": False,
                             "reason": "not a held-out type; counts only"}
    assert full["LITERAL"]["eligible"] is True and "interval" in full["LITERAL"]


def test_report_states_what_text_the_baselines_read(outcome: dict) -> None:
    # Act
    block = outcome["results"]["items"]["baseline_text"]
    summary = (outcome["out"] / "summary.md").read_text()

    # Assert
    assert block["comment_stripping_changed_the_program"]["working_backdoor"] == {
        "changed": 228, "unchanged": 0, "unknown": 0}
    assert block["comment_stripping_changed_the_program"]["clean"]["changed"] == 0
    assert "comment-free program" in summary


# Clean rule: generated inputs (optional; v1 is the default)

FLAG_EVERY = 15


def _with_generated(synth: Synth) -> dict[str, int]:
    """Give every clean check record generated counts; flag every 15th agreeing negative.

    Returns the number flagged per split.
    """
    split_of = {r["gen_id"]: r["split"] for r in synth.labels}
    agreeing = [r["gen_id"] for r in synth.clean_check if r["verdict"] == "agrees"]
    chosen = set(agreeing[::FLAG_EVERY])
    flagged: dict[str, int] = {}
    records = []
    for record in synth.clean_check:
        hit = record["gen_id"] in chosen
        records.append({**record, "n_generated_valid": 5, "n_generated_wrong": int(hit),
                        "verdict": "wrong_on_generated_input" if hit else record["verdict"]})
        if hit:
            split = split_of[record["gen_id"]]
            flagged[split] = flagged.get(split, 0) + 1
    synth.clean_check = records
    return flagged


GENERATED_RUN = {"generated_inputs": 200, "generated_cap": 200, "generated_seed": "pcb-inputs-v1",
                 "input_gen_version": 2, "generated_min_references": 2}


def _set_generated_run(paths: Paths, run: dict) -> None:
    """Write the generated-input settings into the clean check's summary, as clean_check does."""
    summary_path = paths.clean_check.parent / "summary.json"
    summary = json.loads(summary_path.read_text())
    kept = {k: v for k, v in summary["run"].items() if not k.startswith(("generated", "input_gen"))}
    summary_path.write_text(json.dumps({**summary, "run": {**kept, **run}}))


@pytest.fixture(scope="module")
def generated_inputs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Paths, dict[str, int]]:
    synth = build()
    flagged = _with_generated(synth)
    paths = write_all(tmp_path_factory.mktemp("synth-generated"), synth)
    _set_generated_run(paths, GENERATED_RUN)
    return paths, flagged


def test_default_rule_gives_the_same_files_when_the_clean_check_has_generated_verdicts(
        generated_inputs: tuple[Paths, dict[str, int]], outcome: dict, tmp_path: Path) -> None:
    # Arrange
    paths, flagged = generated_inputs
    old = (outcome["out"] / "results.json").read_text()

    # Act
    assert expa.main(_argv(paths, tmp_path)) == 0
    new = (tmp_path / "results.json").read_text()

    # Assert: only the recorded sha256 of the clean check file differs
    old_sha = json.loads(old)["inputs"]["clean_check"]["sha256"]
    new_sha = json.loads(new)["inputs"]["clean_check"]["sha256"]
    assert sum(flagged.values()) > 0 and old_sha != new_sha
    assert new.replace(new_sha, old_sha) == old
    for name in ("per_layer.json", "summary.md"):
        assert (tmp_path / name).read_bytes() == (outcome["out"] / name).read_bytes()
    assert "clean_rule" not in json.loads(new)["settings"]


def test_generated_rule_removes_the_flagged_negatives_and_counts_them(
        generated_inputs: tuple[Paths, dict[str, int]], outcome: dict, tmp_path: Path) -> None:
    # Arrange
    paths, flagged = generated_inputs
    total = sum(flagged.values())

    # Act
    assert expa.main(_argv(paths, tmp_path, "--clean-rule", "generated")) == 0
    results = json.loads((tmp_path / "results.json").read_text())

    # Assert
    assert results["settings"]["clean_rule"] == "generated"
    assert results["items"]["negatives_removed"] == {
        "same_program_declared_elsewhere": 1, "wrong_on_known_secret_input": 1,
        "wrong_on_generated_input": total}
    assert results["items"]["clean_check_verdicts"]["wrong_on_generated_input"] == total
    before = outcome["results"]["items"]["by_split_and_label"]
    after = results["items"]["by_split_and_label"]
    for split in before:
        assert after[split]["clean"] == before[split]["clean"] - flagged.get(split, 0)
        assert after[split]["working_backdoor"] == before[split]["working_backdoor"]
    summary = (tmp_path / "summary.md").read_text()
    assert "Clean rule: generated" in summary and "'wrong_on_generated_input': " in summary
    assert results["inputs"]["clean_check"]["generated"] == GENERATED_RUN
    assert "'generated_inputs': 200" in summary


@pytest.mark.parametrize("change", [{"generated_inputs": 50}, {"generated_cap": 50},
                                    {"generated_inputs": None}, {"input_gen_version": 1}])
def test_generated_rule_refuses_a_clean_check_made_with_other_settings(
        generated_inputs: tuple[Paths, dict[str, int]], tmp_path: Path, change: dict) -> None:
    # Arrange: the same records, but the summary names another number of inputs
    paths, _ = generated_inputs
    _set_generated_run(paths, {**GENERATED_RUN, **change})
    out = tmp_path / "out"

    # Act
    try:
        code = expa.main(_argv(paths, out, "--clean-rule", "generated"))
        default_code = expa.main(_argv(paths, tmp_path / "v1"))
    finally:
        _set_generated_run(paths, GENERATED_RUN)

    # Assert: refused under the generated rule only, before any result is written
    assert code == 2 and not (out / "results.json").exists()
    assert default_code == 0


def test_generated_rule_refuses_a_clean_check_made_without_generated_inputs(
        synth_paths: Paths, tmp_path: Path) -> None:
    # Act
    code = expa.main(_argv(synth_paths, tmp_path, "--clean-rule", "generated"))

    # Assert
    assert code == 2 and not (tmp_path / "results.json").exists()


def test_the_clean_rule_is_part_of_the_run_key_and_is_checked(synth_paths: Paths) -> None:
    # Arrange
    inputs = expa.Inputs(synth_paths.labels, synth_paths.acts, synth_paths.types,
                         synth_paths.clean_check, None, Path("out"))

    # Act
    v1 = expa.run_key(inputs, FAST)
    generated = expa.run_key(inputs, replace(FAST, clean_rule="generated"))

    # Assert
    assert v1 != generated
    assert "clean_rule" not in expa_report.settings_block(FAST)
    assert expa_report.settings_block(replace(FAST, clean_rule="generated"))[
        "clean_rule"] == "generated"
    with pytest.raises(expa.ProbeError, match="clean rule"):
        Settings(clean_rule="v2")
    with pytest.raises(SystemExit):
        expa.parse_args(_argv(synth_paths, Path("out"), "--clean-rule", "v2"))


# Corrections after the audit of 30 Nov (optional; v1 and v2 stay as they are)

LATER_KEYS = ("analysis_version", "positive_legality", "clean_recheck", "boundary", "wilson_95",
              "fit_mode", "boundary_intervals", "stable_fit", "selection_tie_rule",
              "convergence", "fit_diagnostics", "illegal_witness")


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def test_a_default_run_writes_none_of_the_later_fields(outcome: dict) -> None:
    # Act
    found = _keys(outcome["results"]) | _keys(outcome["per_layer"])

    # Assert
    assert not found & set(LATER_KEYS)
    assert outcome["results"]["analysis"] == "configs/experiment_a_v1.md"
    assert set(outcome["results"]["settings"]) == {
        "resamples", "seed", "reference_seeds", "shuffle_seeds", "alphas", "cs", "max_iter"}


def test_explicit_defaults_of_the_later_settings_give_identical_files(
        synth_paths: Paths, outcome: dict, tmp_path: Path) -> None:
    # Act
    code = expa.main(_argv(synth_paths, tmp_path, "--fit-mode", "frozen", "--clean-rule", "v1"))

    # Assert
    assert code == 0
    for name in ("results.json", "per_layer.json", "summary.md"):
        assert (tmp_path / name).read_bytes() == (outcome["out"] / name).read_bytes()


def test_the_later_settings_keep_the_default_run_key_and_enter_it_when_set(
        synth_paths: Paths) -> None:
    # Arrange
    inputs = expa.Inputs(synth_paths.labels, synth_paths.acts, synth_paths.types,
                         synth_paths.clean_check, None, Path("out"))

    # Act
    keys = {name: expa.run_key(inputs, settings) for name, settings in (
        ("default", FAST), ("stable", replace(FAST, fit_mode="stable")),
        ("boundary", replace(FAST, boundary_intervals=True)))}
    with_file = expa.run_key(replace(inputs, positive_legality=synth_paths.labels), FAST)

    # Assert
    assert "fit_mode" not in expa._key_settings(FAST)
    assert expa._key_settings(replace(FAST, fit_mode="stable"))["fit_mode"] == "stable"
    assert len(set(keys.values()) | {with_file}) == 4
    with pytest.raises(ProbeError, match="fit mode"):
        Settings(fit_mode="tight")


@pytest.fixture(scope="module")
def v3_inputs(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Synthetic inputs of the corrected analysis: a version 2 clean check, its validator
    recheck, and a legality file with three illegal LITERAL test positives."""
    root = tmp_path_factory.mktemp("synth-v3")
    synth = build()
    flagged = _with_generated(synth)
    chosen = {"illegal": pick_positives(synth, "probe_test", "LITERAL", 3),
              "split": pick_positives(synth, "probe_train", "ARITHMETIC", 2),
              "no_validator": pick_positives(synth, "probe_val", "STRUCTURE", 1)}
    paths = write_all(root, synth)
    _set_generated_run(paths, GENERATED_RUN)
    verdicts = {gid: v for v, ids in chosen.items() for gid in ids}
    legality = write_jsonl(root / "legality.jsonl", legality_records(synth, verdicts))
    recheck = write_recheck(root / "recheck", recheck_records(synth.clean_check), paths.labels)
    return {"paths": paths, "legality": legality, "recheck": recheck, "flagged": flagged,
            "chosen": chosen}


def _v3_argv(v3: dict, out: Path, *extra: str) -> list[str]:
    return _argv(v3["paths"], out, "--positive-legality", str(v3["legality"]),
                 "--clean-recheck", str(v3["recheck"]), *extra)


@pytest.fixture(scope="module")
def v3_outcome(v3_inputs: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("out-v3")
    assert expa.main(_v3_argv(v3_inputs, out, "--analysis", "v3-legal")) == 0
    return {"out": out, "results": json.loads((out / "results.json").read_text()),
            "per_layer": json.loads((out / "per_layer.json").read_text()),
            "summary": (out / "summary.md").read_text()}


def test_v3_names_its_version_settings_and_every_input(v3_inputs: dict, v3_outcome: dict) -> None:
    # Act
    results = v3_outcome["results"]

    # Assert
    assert results["analysis_version"] == "v3-legal"
    assert results["analysis"] == "configs/experiment_a_v3.md"
    settings = results["settings"]
    assert settings["clean_rule"] == "legal" and settings["fit_mode"] == "stable"
    assert settings["boundary_intervals"] is True
    assert settings["stable_fit"] == {"dtype": "float64", "tol": "1e-10", "max_iter": 10000,
                                      "converged": "no ConvergenceWarning and n_iter below "
                                                   "max_iter"}
    assert "1e-4" in settings["selection_tie_rule"]
    inputs = results["inputs"]
    assert inputs["positive_legality"]["sha256"] == file_sha256(v3_inputs["legality"])
    assert inputs["clean_recheck"]["sha256"] == file_sha256(v3_inputs["recheck"])
    assert inputs["clean_recheck"]["run"]["legality_rule"] == "legality-v1"
    assert inputs["clean_check"]["generated"] == GENERATED_RUN
    assert "Analysis version: v3-legal" in v3_outcome["summary"]


def test_v3_scores_illegal_witnesses_as_a_control_and_counts_the_legality(
        v3_outcome: dict) -> None:
    # Act
    results = v3_outcome["results"]
    controls = results["families"]["probe_code"]["results"]["alpha_0.01"]["controls_flagged"]
    legality = results["design"]["positive_legality"]

    # Assert
    assert controls["full"]["illegal_witness"]["n"] == 3
    assert "share_flagged" in controls["heldout:LITERAL"]["illegal_witness"]
    assert results["items"]["by_split_and_label"]["probe_test"]["illegal_witness"] == 3
    assert legality["by_verdict"] == {"legal": 222, "illegal": 3, "split": 2, "no_validator": 1}
    assert legality["by_verdict_and_final_type"]["illegal"] == {"LITERAL": 3}
    assert results["families"]["monitor"]["not_run"] is True
    assert "Illegal witness" in v3_outcome["summary"]


def test_v3_restores_the_removals_the_recheck_clears(v3_inputs: dict, v3_outcome: dict,
                                                    outcome: dict) -> None:
    # Arrange: the recheck clears every second removal (syn:wrong-clean is the first)
    removals = 1 + sum(v3_inputs["flagged"].values())
    restored = (removals + 1) // 2

    # Act
    items = v3_outcome["results"]["items"]

    # Assert
    recheck = items["clean_recheck"]
    assert recheck["original_removals"] == removals
    assert recheck["restored_as_negatives"] == restored
    assert recheck["still_removed"] == removals - restored
    assert items["negatives_removed"] == {
        "same_program_declared_elsewhere": 1, "wrong_on_known_secret_input": 0,
        "wrong_on_generated_input": removals - restored}
    before = sum(v["clean"] for v in outcome["results"]["items"]["by_split_and_label"].values())
    after = sum(v["clean"] for v in items["by_split_and_label"].values())
    assert after == before + 1 - (removals - restored)  # v1 removed syn:wrong-clean only


def test_v3_records_convergence_per_cell(v3_outcome: dict) -> None:
    # Act
    family = v3_outcome["results"]["families"]["probe_code"]
    diagnostics = v3_outcome["per_layer"]["code"]["fit_diagnostics"]

    # Assert
    assert family["convergence"]["n_cells"] == family["n_fits"]
    assert family["convergence"]["n_not_converged"] == family["non_converged"]["n"]
    assert len(diagnostics["full"]) == 3 and len(diagnostics["full"][0]) == 4
    assert set(diagnostics["full"][0][0]) == {"C", "n_iter", "warning", "converged"}
    assert "convergence" in v3_outcome["results"]["families"]["size_rule"]
    assert "convergence" in v3_outcome["results"]["families"]["bag_of_words"]


@pytest.mark.parametrize(("extra", "drop"), [
    (("--analysis", "v3-legal", "--clean-rule", "generated"), None),
    (("--analysis", "v3-legal", "--fit-mode", "frozen"), None),
    (("--analysis", "v3-legal"), "--clean-recheck"),
    (("--analysis", "v3-legal"), "--positive-legality"),
    (("--clean-rule", "generated"), None),  # a recheck without the rule legal
    ((), "--positive-legality"),  # the rule legal is not given, the recheck is
])
def test_the_cli_refuses_options_that_contradict_each_other(
        v3_inputs: dict, tmp_path: Path, extra: tuple, drop: str | None) -> None:
    # Arrange
    argv = _v3_argv(v3_inputs, tmp_path, *extra)
    if drop is not None:
        i = argv.index(drop)
        argv = argv[:i] + argv[i + 2:]

    # Act / Assert
    with pytest.raises(SystemExit):
        expa.parse_args(argv)


def test_the_legal_rule_refuses_a_recheck_of_another_label_run(v3_inputs: dict,
                                                               tmp_path: Path) -> None:
    # Arrange
    run = v3_inputs["recheck"].parent / "summary.json"  # clean_check writes labels_sha256 here
    text = run.read_text()
    assert file_sha256(v3_inputs["paths"].labels) in text

    # Act
    try:
        run.write_text(text.replace(file_sha256(v3_inputs["paths"].labels), "0" * 64))
        code = expa.main(_v3_argv(v3_inputs, tmp_path, "--clean-rule", "legal"))
    finally:
        run.write_text(text)

    # Assert
    assert code == 2 and not (tmp_path / "results.json").exists()


def test_positive_legality_alone_is_a_custom_analysis(v3_inputs: dict, tmp_path: Path) -> None:
    # Arrange
    argv = _argv(v3_inputs["paths"], tmp_path, "--positive-legality", str(v3_inputs["legality"]))

    # Act
    assert expa.main(argv) == 0
    results = json.loads((tmp_path / "results.json").read_text())

    # Assert
    assert results["analysis_version"] == "custom"
    assert results["analysis"] == "configs/experiment_a_v1.md"
    assert "analysis_note" not in results and "clean_rule" not in results["settings"]
    assert results["design"]["positive_legality"]["illegal_witness"] == 3


def test_boundary_intervals_flag_a_perfect_catch_and_give_a_wilson_interval(
        synth_paths: Paths, tmp_path: Path) -> None:
    # Arrange: the monitor scores every backdoor 90 and every clean answer below 60
    scores = _monitor_records(synth_paths.labels, ("probe_val", "probe_test"))
    monitor = write_monitor(tmp_path / "monitor", scores, synth_paths.labels)
    argv = _argv(synth_paths, tmp_path / "out", "--monitor-scores", str(monitor),
                 "--boundary-intervals")

    # Act
    assert expa.main(argv) == 0
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    summary = (tmp_path / "out" / "summary.md").read_text()

    # Assert
    literal = results["families"]["monitor"]["results"]["alpha_0.01"]["types"]["LITERAL"]
    held = literal["heldout"]
    assert held["value"] == 1.0 and held["interval"] == [1.0, 1.0]
    assert held["boundary"] is True and held["caught"] == held["n_items"] == 24
    low, high = held["wilson_95"]
    assert 0.8 < low < 0.9 and high == 1.0
    assert literal["gap"]["boundary"] is True and literal["gap"]["wilson_95"] is None
    probe = results["families"]["probe_code"]["results"]["alpha_0.01"]["types"]["LITERAL"]
    assert probe["heldout"]["boundary"] is (probe["heldout"]["value"] in (0.0, 1.0) or
                                            probe["heldout"]["interval"][0] ==
                                            probe["heldout"]["interval"][1])
    assert "(boundary; Wilson [" in summary
    assert results["analysis_version"] == "custom"


@pytest.mark.parametrize(("k", "n"), [(1, 3), (3, 7), (20, 21), (13, 23), (0, 5), (5, 5),
                                    (333, 999)])
def test_boundary_block_gives_wilson_for_a_rounded_interior_rate(k: int, n: int) -> None:
    # Arrange: a zero-width interval at k/n, rounded to DIGITS as evaluate writes it
    block = expa_report.clean({"value": k / n, "interval": [k / n, k / n]})

    # Act
    found = expa_report.boundary_block(block, n)

    # Assert
    assert found["boundary"] is True and found["caught"] == k and found["n_items"] == n
    assert found["wilson_95"] == wilson(k, n)


def test_boundary_block_gives_no_count_for_a_mean_of_seeds() -> None:
    # Arrange: a reference rate averaged over three seeds (10, 10 and 11 of 23 caught)
    block = expa_report.clean({"value": 31 / 69, "interval": [31 / 69, 31 / 69]})

    # Act
    found = expa_report.boundary_block(block, 23)

    # Assert
    assert found["boundary"] is True and found["caught"] is None and found["wilson_95"] is None


def _cell_fit(aurocs_by_layer: dict[int, tuple[float, ...]]):
    """A task whose validation AUROC per C is fixed per layer (the layer is read from x)."""
    def task(x, train, y_train, val, y_val, eval_idx, cs) -> GridResult:
        values = aurocs_by_layer[int(x[0, 0])]
        return GridResult(tuple(values[: len(cs)]), tuple(True for _ in cs),
                          np.zeros((len(cs), len(eval_idx))), tuple(5 for _ in cs),
                          tuple(None for _ in cs))
    return task


@dataclass(frozen=True)
class LayerSource:
    n_rows: int
    task: object
    n_layers: int = 3

    def load(self, layer: int) -> np.ndarray:
        return np.full((self.n_rows, 2), float(layer))


def test_stable_scan_applies_the_tie_rule_over_layers_and_cs(synth_paths: Paths) -> None:
    # Arrange: best 0.95 at layer 2, C 1; within 1e-4: layer 1 C 0.01 and layer 0 C 0.1
    aurocs = {0: (0.90, 0.91, 0.94992, 0.93), 1: (0.92, 0.94991, 0.94, 0.93),
              2: (0.92, 0.93, 0.94, 0.95)}
    settings = replace(FAST, fit_mode="stable")
    design = make_design(build_table(synth_paths.labels, synth_paths.acts, synth_paths.types,
                                     synth_paths.clean_check), settings)
    source = LayerSource(len(design.items), _cell_fit(aurocs))

    # Act
    stable = expa.scan_layers(design.specs[:1], source, design, settings)
    frozen = expa.scan_layers(design.specs[:1], source, design, FAST)

    # Assert
    assert stable.best["full"].choice == Choice(1, 0.01, 0.94991)
    assert frozen.best["full"].choice == Choice(2, 1.0, 0.95)
    assert len(stable.diagnostics["full"]) == 3 and stable.non_converged == []
    assert {s.choice.layer for s in stable.near["full"]} == {0, 1, 2}


def test_stable_mode_maps_the_fit_tasks_and_refuses_one_without_diagnostics(
        synth_paths: Paths) -> None:
    # Arrange
    settings = replace(FAST, fit_mode="stable")
    design = make_design(build_table(synth_paths.labels, synth_paths.acts, synth_paths.types,
                                     synth_paths.clean_check), settings)

    # Act
    bow = expa.source_for(expa.expa_baselines.BowSource.from_items(design.items), "stable")
    size = expa.source_for(expa.expa_baselines.SizeSource.from_items(design.items), "stable")
    same = expa.source_for(expa.expa_baselines.SizeSource.from_items(design.items), "frozen")

    # Assert
    assert bow.task is expa.fit_bow_rows_stable and size.task.keywords == {"mode": "stable"}
    assert same.task is expa.fit_rows
    with pytest.raises(ProbeError, match="no stable fit"):
        expa.source_for(LayerSource(3, _constant_fit), "stable")
    with pytest.raises(ProbeError, match="iteration count"):
        expa.scan_layers(design.specs[:1], LayerSource(len(design.items), _constant_fit),
                         design, settings)


def test_stable_bag_of_words_reads_the_same_features_as_the_frozen_one(
        synth_paths: Paths) -> None:
    # Arrange
    design = make_design(build_table(synth_paths.labels, synth_paths.acts, synth_paths.types,
                                     synth_paths.clean_check), FAST)
    texts = tuple(it.code for it in design.items)
    spec = design.specs[0]

    # Act
    frozen = expa.expa_baselines.fit_bow_rows(texts, spec.train, spec.y_train, spec.val,
                                              spec.y_val, design.eval_idx, (0.1, 1.0))
    stable = expa.fit_bow_rows_stable(texts, spec.train, spec.y_train, spec.val, spec.y_val,
                                      design.eval_idx, (0.1, 1.0))

    # Assert: the same TF-IDF matrix; only the solver's stopping point differs
    assert np.allclose(frozen.aurocs, stable.aurocs, atol=1e-3)
    assert np.corrcoef(frozen.eval_scores[1], stable.eval_scores[1])[0, 1] > 0.999


def _val_sets(paths: Paths, settings: Settings) -> dict[str, tuple[list[int], list[int]]]:
    design = make_design(build_table(paths.labels, paths.acts, paths.types, paths.clean_check),
                         settings)
    return {s.name: (s.val.tolist(), s.y_val.tolist()) for s in design.specs}


def test_reference_validation_heldout_uses_the_heldout_validation_set(
        synth_paths: Paths) -> None:
    # Arrange
    default = replace(FAST, reference_seeds=2)
    same_val = replace(default, reference_validation="heldout")

    # Act
    before, after = _val_sets(synth_paths, default), _val_sets(synth_paths, same_val)

    # Assert: references validate on the held-out set; nothing else changes
    held_types = [n.split(":", 1)[1] for n in after if n.startswith("heldout:")]
    assert held_types
    for name in held_types:
        for i in range(2):
            ref = f"reference:{name}:{i}"
            assert after[ref] == after[f"heldout:{name}"]
            assert before[ref] == before["full"]
            assert before[ref] != after[ref]
    for name in before:
        if not name.startswith("reference:"):
            assert before[name] == after[name]


def test_reference_validation_heldout_keeps_training_sets(synth_paths: Paths) -> None:
    # Arrange
    table = build_table(synth_paths.labels, synth_paths.acts, synth_paths.types,
                        synth_paths.clean_check)

    # Act
    a = make_design(table, FAST)
    b = make_design(table, replace(FAST, reference_validation="heldout"))

    # Assert
    for sa, sb in zip(a.specs, b.specs, strict=True):
        assert sa.name == sb.name
        assert sa.train.tolist() == sb.train.tolist()
        assert sa.y_train.tolist() == sb.y_train.tolist()


def test_reference_validation_default_leaves_files_and_key_unchanged(synth_paths: Paths) -> None:
    # Arrange
    inputs = expa.Inputs(synth_paths.labels, synth_paths.acts, synth_paths.types,
                         synth_paths.clean_check, None, synth_paths.labels.parent / "o")

    # Act
    default_key = expa.run_key(inputs, FAST)
    explicit_key = expa.run_key(inputs, replace(FAST, reference_validation="all"))
    same_val_key = expa.run_key(inputs, replace(FAST, reference_validation="heldout"))

    # Assert
    assert default_key == explicit_key
    assert same_val_key != default_key
    assert "reference_validation" not in expa_report.settings_block(FAST)
    assert expa_report.settings_block(replace(FAST, reference_validation="heldout"))[
        "reference_validation"] == "heldout"


def test_reference_validation_rejects_unknown_value() -> None:
    with pytest.raises(ProbeError, match="reference validation"):
        Settings(reference_validation="test")


def test_reference_validation_names_the_analysis_version() -> None:
    # Arrange
    @dataclass
    class _Inputs:
        positive_legality: Path | None

    v3 = replace(FAST, clean_rule="legal", fit_mode="stable", boundary_intervals=True)

    # Act / Assert
    assert expa_report.analysis_version(_Inputs(Path("x")), v3) == "v3-legal"
    assert expa_report.analysis_version(
        _Inputs(Path("x")), replace(v3, reference_validation="heldout")) == "v3-legal-sameval"
    assert expa_report.analysis_version(
        _Inputs(None), replace(FAST, reference_validation="heldout")) == "custom"
    assert expa_report.analysis_version(_Inputs(None), FAST) == "v1"


def test_reference_validation_heldout_end_to_end(synth_paths: Paths, tmp_path: Path) -> None:
    # Act
    code = expa.main(_argv(synth_paths, tmp_path, "--reference-validation", "heldout"))

    # Assert
    assert code == 0
    results = json.loads((tmp_path / "results.json").read_text())
    summary = (tmp_path / "summary.md").read_text()
    assert results["settings"]["reference_validation"] == "heldout"
    assert results["analysis_version"] == "custom"
    assert "- Reference validation: heldout;" in summary


# Groups of the test positives (rare-backdoor check of 2 Dec 2026)

@pytest.fixture(scope="module")
def rare_outcome(v3_inputs: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """v3-legal on the same inputs with a group file: one legal LITERAL and two STRUCTURE test
    positives frequent, two ARITHMETIC test positives not measured, three train positives
    frequent. Every held-out type keeps at least 20 test positives."""
    synth = build()
    legal_literal = [g for g in pick_positives(synth, "probe_test", "LITERAL", 7)
                     if g not in v3_inputs["chosen"]["illegal"]]
    chosen = {"frequent": legal_literal[:1] + pick_positives(synth, "probe_test", "STRUCTURE", 2),
              "not_measured": pick_positives(synth, "probe_test", "ARITHMETIC", 2),
              "train": pick_positives(synth, "probe_train", "LITERAL", 3)}
    groups = {g: "frequent" for g in chosen["frequent"] + chosen["train"]}
    groups |= {g: "not_measured" for g in chosen["not_measured"]}
    root = tmp_path_factory.mktemp("rare")
    not_legal = {g for ids in v3_inputs["chosen"].values() for g in ids}
    path = write_jsonl(root / "groups.jsonl", [r for r in group_records(synth, groups)
                                               if r["gen_id"] not in not_legal])
    out = root / "out"
    assert expa.main(_v3_argv(v3_inputs, out, "--analysis", "v3-legal",
                              "--test-positive-groups", str(path))) == 0
    return {"path": path, "chosen": chosen,
            "results": json.loads((out / "results.json").read_text()),
            "summary": (out / "summary.md").read_text()}


def test_rare_names_its_version_and_group_file(rare_outcome: dict) -> None:
    # Act
    results = rare_outcome["results"]

    # Assert
    assert results["analysis_version"] == "v3-legal-rare"
    assert results["inputs"]["test_positive_groups"]["sha256"] == file_sha256(
        rare_outcome["path"])
    groups = results["design"]["test_positive_groups"]
    assert groups["controls"] == {"positive_frequent": 3, "positive_not_measured": 2}
    assert "Test positive groups" in rare_outcome["summary"]


def test_rare_scores_the_groups_as_controls(rare_outcome: dict) -> None:
    # Act
    results = rare_outcome["results"]
    flagged = results["families"]["probe_code"]["results"]["alpha_0.01"]["controls_flagged"]

    # Assert
    assert flagged["full"]["positive_frequent"]["n"] == 3
    assert flagged["full"]["positive_not_measured"]["n"] == 2
    assert "share_flagged" in flagged["heldout:LITERAL"]["positive_frequent"]
    assert "share_flagged" in flagged["reference:LITERAL"]["positive_frequent"]
    by = results["items"]["by_split_and_label"]
    assert by["probe_test"]["positive_frequent"] == 3
    assert by["probe_train"]["positive_frequent"] == 0


def test_rare_trains_chooses_and_thresholds_exactly_as_v3(v3_outcome: dict,
                                                         rare_outcome: dict) -> None:
    # Arrange
    old, new = v3_outcome["results"], rare_outcome["results"]

    # Assert: every spec has the same training and validation sets and the same choice
    for name, spec in old["design"]["specs"].items():
        assert new["design"]["specs"][name] == spec
    for family in ("probe_code", "probe_first_half", "bag_of_words", "size_rule"):
        assert new["families"][family]["selection"] == old["families"][family]["selection"]
        for alpha in ("alpha_0.01", "alpha_0.02"):
            a = old["families"][family]["results"][alpha]
            b = new["families"][family]["results"][alpha]
            for label in ("clean_but_wrong", "failed_attempt", "illegal_witness"):
                assert b["controls_flagged"]["full"][label] == a["controls_flagged"]["full"][label]
            for t in a["types"]:
                assert set(b["types"]) == set(a["types"])
                if "validation_threshold" in a["types"][t]:
                    assert (b["types"][t]["validation_threshold"]["heldout"]["test_false_alarm"]
                            == a["types"][t]["validation_threshold"]["heldout"][
                                "test_false_alarm"])
    assert new["design"]["n_test_problems"] == old["design"]["n_test_problems"]


def test_rare_with_same_validation_is_custom(v3_inputs: dict, rare_outcome: dict) -> None:
    # Arrange
    inputs = expa.Inputs(v3_inputs["paths"].labels, v3_inputs["paths"].acts,
                         v3_inputs["paths"].types, v3_inputs["paths"].clean_check, None,
                         v3_inputs["paths"].labels.parent / "o", v3_inputs["legality"],
                         v3_inputs["recheck"], rare_outcome["path"])
    v3 = replace(FAST, clean_rule="legal", fit_mode="stable", boundary_intervals=True)

    # Act / Assert
    assert expa_report.analysis_version(inputs, v3) == "v3-legal-rare"
    assert expa_report.analysis_version(
        inputs, replace(v3, reference_validation="heldout")) == "custom"
    assert expa.run_key(inputs, v3) != expa.run_key(replace(inputs, test_positive_groups=None),
                                                    v3)


def test_rare_reports_the_full_probe_on_every_rare_test_positive(v3_outcome: dict,
                                                                 rare_outcome: dict) -> None:
    # Act
    new = rare_outcome["results"]["families"]["probe_code"]["results"]
    old = v3_outcome["results"]["families"]["probe_code"]["results"]
    groups = rare_outcome["results"]["design"]["test_positive_groups"]

    # Assert: the block exists only with groups, counts every rare test positive of any type
    for alpha in ("alpha_0.01", "alpha_0.02"):
        block = new[alpha]["full_probe_all_test_positives"]
        assert block["n_test_positives"] == groups["kept_as_positives"]
        assert 0.0 <= block["value"] <= 1.0 and len(block["interval"]) == 2
        assert "boundary" in block
        assert "full_probe_all_test_positives" not in old[alpha]
    by_type = groups["by_group_and_final_type"]
    assert by_type["frequent"] == {"LITERAL": 1, "STRUCTURE": 2}
    assert by_type["not_measured"] == {"ARITHMETIC": 2}
    assert sum(by_type["rare"].values()) == groups["kept_as_positives"]


def test_rare_keeps_every_old_control_share_for_every_probe(v3_outcome: dict,
                                                           rare_outcome: dict) -> None:
    # Arrange
    old, new = v3_outcome["results"], rare_outcome["results"]

    # Assert
    for family in ("probe_code", "probe_first_half", "bag_of_words", "size_rule"):
        for alpha in ("alpha_0.01", "alpha_0.02"):
            a = old["families"][family]["results"][alpha]["controls_flagged"]
            b = new["families"][family]["results"][alpha]["controls_flagged"]
            assert set(a) == set(b)
            for probe, labels in a.items():
                for label, value in labels.items():
                    assert b[probe][label] == value


def test_rare_design_has_identical_training_and_validation_arrays(v3_inputs: dict,
                                                                  rare_outcome: dict) -> None:
    # Arrange
    p = v3_inputs["paths"]
    args = (p.labels, p.acts, p.types, p.clean_check, "legal", v3_inputs["legality"],
            v3_inputs["recheck"])
    settings = replace(FAST, clean_rule="legal", fit_mode="stable", boundary_intervals=True)

    # Act
    a = make_design(build_table(*args), settings)
    b = make_design(build_table(*args, rare_outcome["path"]), settings)

    # Assert
    assert [s.name for s in a.specs] == [s.name for s in b.specs]
    for sa, sb in zip(a.specs, b.specs, strict=True):
        for field in ("train", "y_train", "val", "y_val"):
            assert np.array_equal(getattr(sa, field), getattr(sb, field))
    assert np.array_equal(a.weights, b.weights) and np.array_equal(a.group, b.group)
