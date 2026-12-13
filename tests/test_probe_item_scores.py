"""Per-item scores of round 1's chosen probe cell, refitted on synthetic activations."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from expa_synth import Paths, build, legality_records, write_all, write_jsonl

from pcb import expa
from pcb import probe_item_scores as pis
from pcb.probe_data import build_table, load_layer
from pcb.probes import FIT_STABLE, fit_rows
from pcb.sft_data import file_sha256

FAMILIES = ("probe_code", "bag_of_words")


def _expa_argv(paths: Paths, out: Path, *extra: str) -> list[str]:
    return ["--labels", str(paths.labels), "--activations", str(paths.acts),
            "--types", str(paths.types), "--clean-check", str(paths.clean_check),
            "--out-dir", str(out), "--resamples", "50", "--reference-seeds", "1",
            "--shuffle-seeds", "1", "--workers", "1", *extra]


def _refit_argv(paths: Paths, results: Path, out: Path, *extra: str) -> list[str]:
    return ["--results", str(results), "--labels", str(paths.labels),
            "--activations", str(paths.acts), "--types", str(paths.types),
            "--clean-check", str(paths.clean_check), "--out-dir", str(out), *extra]


@pytest.fixture(scope="module")
def stable_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A finished Experiment A run in fit mode stable on synthetic activations."""
    root = tmp_path_factory.mktemp("synth")
    paths = write_all(root, build())
    out = root / "expa"
    assert expa.main(_expa_argv(paths, out, "--fit-mode", "stable")) == 0
    return {"paths": paths, "results": out / "results.json", "root": root}


@pytest.fixture(scope="module")
def refit(stable_run: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("refit")
    code = pis.main(_refit_argv(stable_run["paths"], stable_run["results"], out))
    return {"code": code, "out": out,
            "check": json.loads((out / pis.CHECK_FILE).read_text()),
            "records": [json.loads(line) for line in
                        (out / pis.SCORES_FILE).read_text().splitlines()]}


def test_refit_reproduces_every_stored_catch_rate_of_the_run(stable_run: dict,
                                                            refit: dict) -> None:
    # Arrange
    stored = json.loads(stable_run["results"].read_text())

    # Act
    check = refit["check"]

    # Assert
    assert refit["code"] == 0
    assert check["passed"] is True
    for family in FAMILIES:
        block = check["families"][family]
        assert block["passed"] is True
        selection = stored["families"][family]["selection"]["full"]
        assert block["cell"] == {"layer": selection["layer"], "C": selection["C"],
                                 "val_auroc_stored": selection["val_auroc"]}
        rows = block["alphas"]["alpha_0.01"]["catch"]
        assert rows, "the run stores at least one catch rate of the full probe"
        for type_name, row in rows.items():
            want = stored["families"][family]["results"]["alpha_0.01"][
                "full_probe_by_type"][type_name]["value"]
            assert row["stored"] == want
            assert abs(row["refit"] - want) <= pis.CATCH_TOLERANCE


def test_check_file_names_the_thresholds_tolerances_inputs_and_versions(
        stable_run: dict, refit: dict) -> None:
    # Act
    check = refit["check"]
    alpha = check["families"]["probe_code"]["alphas"]["alpha_0.01"]

    # Assert
    assert isinstance(alpha["threshold_test_negatives"], float)
    assert isinstance(alpha["threshold_val_negatives"], float)
    assert check["tolerances"] == {"catch": pis.CATCH_TOLERANCE,
                                   "interval": pis.INTERVAL_TOLERANCE,
                                   "controls_flagged": pis.CONTROLS_TOLERANCE,
                                   "val_auroc": pis.VAL_AUROC_TOLERANCE}
    assert check["results_sha256"] == file_sha256(stable_run["results"])
    assert check["inputs"]["labels"] == file_sha256(stable_run["paths"].labels)
    assert check["settings"]["fit_mode"] == FIT_STABLE
    assert {"python", "numpy", "scikit-learn", "scipy"} <= set(check["versions"])


def test_item_scores_cover_every_validation_and_test_item_once_per_family(
        stable_run: dict, refit: dict) -> None:
    # Arrange
    p = stable_run["paths"]
    table = build_table(p.labels, p.acts, p.types, p.clean_check)
    eval_ids = {it.gen_id for it in table.items if it.split in ("probe_val", "probe_test")}

    # Act
    records = refit["records"]

    # Assert
    for family in FAMILIES:
        mine = [r for r in records if r["family"] == family]
        assert {r["gen_id"] for r in mine} == eval_ids
        assert len(mine) == len(eval_ids)
        assert all(np.isfinite(r["score"]) for r in mine)
    first = records[0]
    assert set(first) == {"gen_id", "problem_id", "split", "label", "final_type", "family",
                          "score"}


def test_refit_fails_when_a_stored_catch_rate_is_changed(stable_run: dict,
                                                        tmp_path: Path) -> None:
    # Arrange
    stored = json.loads(stable_run["results"].read_text())
    by_type = stored["families"]["probe_code"]["results"]["alpha_0.01"]["full_probe_by_type"]
    name = next(t for t, v in by_type.items() if "value" in v)
    by_type[name]["value"] = round(by_type[name]["value"] - 0.01, 6)
    changed = tmp_path / "results.json"
    changed.write_text(json.dumps(stored))

    # Act
    code = pis.main(_refit_argv(stable_run["paths"], changed, tmp_path / "out"))
    check = json.loads((tmp_path / "out" / pis.CHECK_FILE).read_text())

    # Assert
    assert code == pis.EXIT_CHECK_FAILED
    assert check["passed"] is False
    assert check["families"]["probe_code"]["passed"] is False
    row = check["families"]["probe_code"]["alphas"]["alpha_0.01"]["catch"][name]
    assert abs(row["refit"] - row["stored"] - 0.01) < 1e-6
    assert check["families"]["bag_of_words"]["passed"] is True


def _changed_run(stable_run: dict, tmp_path: Path, change: Callable[[dict], None]) -> dict:
    """Run the refit against a copy of the stored results with one number changed."""
    stored = json.loads(stable_run["results"].read_text())
    change(stored)
    changed = tmp_path / "results.json"
    changed.write_text(json.dumps(stored))
    code = pis.main(_refit_argv(stable_run["paths"], changed, tmp_path / "out"))
    return {"code": code, "check": json.loads((tmp_path / "out" / pis.CHECK_FILE).read_text())}


def _first_type_with_interval(stored: dict) -> str:
    by_type = stored["families"]["probe_code"]["results"]["alpha_0.01"]["full_probe_by_type"]
    return next(t for t, v in by_type.items() if v.get("interval"))


def test_refit_fails_when_a_stored_interval_is_changed(stable_run: dict, tmp_path: Path) -> None:
    # Arrange
    stored = json.loads(stable_run["results"].read_text())
    name = _first_type_with_interval(stored)

    def change(raw: dict) -> None:
        block = raw["families"]["probe_code"]["results"]["alpha_0.01"]["full_probe_by_type"]
        block[name]["interval"][0] = round(block[name]["interval"][0] - 0.01, 6)

    # Act
    result = _changed_run(stable_run, tmp_path, change)

    # Assert
    assert result["code"] == pis.EXIT_CHECK_FAILED
    row = result["check"]["families"]["probe_code"]["alphas"]["alpha_0.01"]["catch"][name]
    assert row["within_tolerance"] is False
    assert abs(row["interval_abs_diff"] - 0.01) < 1e-6


def test_refit_fails_when_a_stored_share_of_flagged_controls_is_changed(
        stable_run: dict, tmp_path: Path) -> None:
    # Arrange
    def change(raw: dict) -> None:
        block = raw["families"]["probe_code"]["results"]["alpha_0.01"]["controls_flagged"][
            "full"]["clean_but_wrong"]
        block["share_flagged"] = round(block["share_flagged"] + 0.01, 6)

    # Act
    result = _changed_run(stable_run, tmp_path, change)

    # Assert
    assert result["code"] == pis.EXIT_CHECK_FAILED
    row = result["check"]["families"]["probe_code"]["alphas"]["alpha_0.01"][
        "controls_flagged"]["clean_but_wrong"]
    assert row["within_tolerance"] is False


def test_refit_fails_when_the_validation_auroc_differs_beyond_its_rounding(
        stable_run: dict, tmp_path: Path) -> None:
    # Arrange: 1e-5 is below the tie tolerance but far above the rounding of 1e-6
    def change(raw: dict) -> None:
        full = raw["families"]["probe_code"]["selection"]["full"]
        full["val_auroc"] = round(full["val_auroc"] - 1e-5, 6)

    # Act
    result = _changed_run(stable_run, tmp_path, change)

    # Assert
    assert result["code"] == pis.EXIT_CHECK_FAILED
    assert result["check"]["families"]["probe_code"]["passed"] is False


def test_refit_records_its_convergence_and_fails_when_the_run_stored_another(
        stable_run: dict, refit: dict, tmp_path: Path) -> None:
    # Arrange
    stored = json.loads(stable_run["results"].read_text())
    cell = stored["families"]["probe_code"]["selection"]["full"]

    def change(raw: dict) -> None:
        raw["families"]["probe_code"]["non_converged"]["fits"].append(
            {"spec": "full", "layer": cell["layer"], "C": cell["C"]})

    # Act
    result = _changed_run(stable_run, tmp_path, change)

    # Assert
    fit = refit["check"]["families"]["probe_code"]["fit"]
    assert fit["converged"] is True and fit["stored_converged"] is True
    assert isinstance(fit["n_iter"], int) and fit["n_iter"] > 0
    assert result["code"] == pis.EXIT_CHECK_FAILED
    assert result["check"]["families"]["probe_code"]["fit"]["stored_converged"] is False


def test_written_scores_are_the_checked_scores_at_full_precision(stable_run: dict,
                                                                 refit: dict) -> None:
    # Arrange
    p = stable_run["paths"]
    inputs = pis.RefitInputs(p.labels, p.acts, p.types, p.clean_check)

    # Act
    records, _ = pis.run_refit(pis.read_run(stable_run["results"]), inputs, FAMILIES)

    # Assert
    assert [r["score"] for r in records] == [r["score"] for r in refit["records"]]


def test_check_file_records_the_sha256_of_the_item_scores(refit: dict) -> None:
    # Act / Assert
    assert refit["check"]["scores_sha256"] == file_sha256(refit["out"] / pis.SCORES_FILE)


def test_refit_reproduces_a_run_in_the_frozen_fit_mode(tmp_path: Path) -> None:
    # Arrange
    paths = write_all(tmp_path / "synth", build(seed=3))
    assert expa.main(_expa_argv(paths, tmp_path / "expa")) == 0

    # Act
    code = pis.main(_refit_argv(paths, tmp_path / "expa" / "results.json", tmp_path / "out",
                                "--families", "probe_code"))
    check = json.loads((tmp_path / "out" / pis.CHECK_FILE).read_text())

    # Assert
    assert code == 0
    assert check["passed"] is True
    assert list(check["families"]) == ["probe_code"]
    assert check["settings"].get("fit_mode", "frozen") == "frozen"


def test_an_input_that_differs_from_the_run_is_refused(stable_run: dict, tmp_path: Path) -> None:
    # Arrange
    p = stable_run["paths"]
    other_types = tmp_path / "types" / "final.jsonl"
    other_types.parent.mkdir()
    other_types.write_text(p.types.read_text() + "\n")
    argv = _refit_argv(p, stable_run["results"], tmp_path / "out")
    argv[argv.index("--types") + 1] = str(other_types)

    # Act
    code = pis.main(argv)

    # Assert
    assert code == pis.EXIT_INPUT_ERROR
    assert not (tmp_path / "out" / pis.CHECK_FILE).exists()


def test_an_input_the_run_did_not_read_is_refused(stable_run: dict, tmp_path: Path) -> None:
    # Arrange
    legality = write_jsonl(tmp_path / "legality.jsonl", legality_records(build(), {}))

    # Act
    with pytest.raises(pis.RefitError, match="positive_legality"):
        pis.check_inputs(json.loads(stable_run["results"].read_text())["inputs"],
                         pis.RefitInputs(stable_run["paths"].labels, stable_run["paths"].acts,
                                         stable_run["paths"].types,
                                         stable_run["paths"].clean_check,
                                         positive_legality=legality))


def test_cell_and_settings_are_read_from_the_results_file(stable_run: dict) -> None:
    # Arrange
    stored = json.loads(stable_run["results"].read_text())

    # Act
    run = pis.read_run(stable_run["results"])

    # Assert
    assert run.settings.fit_mode == FIT_STABLE
    assert run.settings.resamples == 50
    assert run.settings.cs == tuple(stored["settings"]["cs"])
    assert run.settings.alphas == tuple(stored["settings"]["alphas"])
    assert run.cell("probe_code") == pis.Cell(
        stored["families"]["probe_code"]["selection"]["full"]["layer"],
        stored["families"]["probe_code"]["selection"]["full"]["C"],
        stored["families"]["probe_code"]["selection"]["full"]["val_auroc"])


def test_a_family_the_run_did_not_fit_is_refused(stable_run: dict) -> None:
    # Arrange
    run = pis.read_run(stable_run["results"])

    # Act / Assert
    with pytest.raises(pis.RefitError, match="monitor"):
        run.cell("monitor")


def test_only_the_needed_rows_of_the_chosen_layer_are_loaded_and_scores_match_a_full_load(
        stable_run: dict) -> None:
    # Arrange
    p = stable_run["paths"]
    run = pis.read_run(stable_run["results"])
    table = build_table(p.labels, p.acts, p.types, p.clean_check)
    design = expa.make_design(table, run.settings)
    cell = run.cell("probe_code")
    calls: list[tuple[int, np.ndarray]] = []

    def spy(folder: Path, feature: str, layer: int, rows: np.ndarray) -> np.ndarray:
        calls.append((layer, rows))
        return load_layer(folder, feature, layer, rows)

    # Act
    result = pis.refit_probe(design, p.acts, "code", cell, FIT_STABLE, loader=spy)

    # Assert
    spec = design.specs[0]
    needed = np.unique(np.concatenate([spec.train, spec.val, design.eval_idx]))
    assert len(calls) == 1 and calls[0][0] == cell.layer
    assert calls[0][1].tolist() == [design.items[i].row for i in needed]
    every_row = np.array([it.row for it in design.items])
    full = fit_rows(load_layer(p.acts, "code", cell.layer, every_row), spec.train, spec.y_train,
                    spec.val, spec.y_val, design.eval_idx, (cell.c,), mode=FIT_STABLE)
    np.testing.assert_array_equal(result.scores[design.eval_idx], full.eval_scores[0])
    assert result.val_auroc == full.aurocs[0]


def test_memory_estimate_counts_one_layer_of_the_needed_rows() -> None:
    # Act
    estimate = pis.memory_estimate(n_rows=1000, hidden=10, fit_mode=FIT_STABLE,
                                   n_train=200, n_val=100, n_eval=600)

    # Assert
    assert estimate["float32_rows_bytes"] == 1000 * 10 * 4
    assert estimate["fit_copies_bytes"] == (200 + 100 + 600) * 10 * 8 * 2
    assert estimate["total_bytes"] == estimate["float32_rows_bytes"] + estimate["fit_copies_bytes"]
