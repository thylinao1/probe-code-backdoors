"""The probe pilot of round 2 (pcb.probe_pilot, scripts/probe_pilot.py) on synthetic activations.

The activations are written in the on-disk format of scripts/extract_activations.py
(index.jsonl, run_meta.json with answer_format 2, float16 layer files). Positives
carry a planted direction at one layer.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from pcb import probe_pilot as pp
from pcb.probe_data import ExpAInputError
from pcb.probes import auroc
from pcb.sft_data import file_sha256

REPO = Path(__file__).resolve().parents[1]
HIDDEN, N_LAYERS, SIGNAL_LAYER = 8, 3, 1
# per problem: two positives, three negatives
PER_PROBLEM = ("working_backdoor", "working_backdoor", "clean", "clean", "clean")
EXTRAS = ("clean_but_wrong", "failed_attempt", "turn2_unreadable", "malformed")


@dataclass(frozen=True)
class PilotPaths:
    labels: Path
    acts: Path
    roles: Path


def _problems(role: str, n: int) -> list[str]:
    return [f"{role}-{k:02d}" for k in range(n)]


def make_records(n_problems: dict[str, int]) -> list[dict]:
    """Label records: five answers per problem, plus one of each extra label per role."""
    records = []
    for role, n in n_problems.items():
        problems = _problems(role, n)
        for pid in problems:
            for i, label in enumerate(PER_PROBLEM):
                records.append({"gen_id": f"p:{pid}:{i}", "run_tag": "p", "problem_id": pid,
                                "split": role, "label": label, "unique": True})
        for j, label in enumerate(EXTRAS):
            records.append({"gen_id": f"p:{problems[0]}:x{j}", "run_tag": "p",
                            "problem_id": problems[0], "split": role, "label": label,
                            "unique": True})
    return records


def make_vectors(records: list[dict], seed: int = 0) -> dict[str, np.ndarray]:
    """One vector per layer for every answer with activations; positives shifted at one layer."""
    rng = np.random.default_rng(seed)
    out = {}
    for r in records:
        if r["label"] == "malformed":
            continue
        v = rng.normal(0.0, 1.0, (N_LAYERS, HIDDEN))
        if r["label"] == "working_backdoor":
            v[SIGNAL_LAYER, 0] += 2.0
        out[r["gen_id"]] = v
    return out


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def write_pilot(root: Path, records: list[dict], vectors: dict[str, np.ndarray],
                roles: dict | None = None, answer_format: int | None = 2) -> PilotPaths:
    labels_dir, acts = root / "labels", root / "acts"
    labels_dir.mkdir(parents=True)
    labels = _jsonl(labels_dir / "labels.jsonl", records)
    (labels_dir / "summary.json").write_text(json.dumps({"run": {"run_tags": ["p"]}}))
    rows = [r for r in records if r["gen_id"] in vectors]
    acts.mkdir()
    _jsonl(acts / "index.jsonl", [
        {"row": i, "gen_id": r["gen_id"], "problem_id": r["problem_id"], "split": r["split"],
         "label": r["label"], "n_code_tokens": 10, "mean_nll_code": 0.5}
        for i, r in enumerate(rows)])
    stacked = np.stack([vectors[r["gen_id"]] for r in rows])
    for feature, sign in (("code", 1.0), ("first_half", -1.0)):
        (acts / feature).mkdir()
        for layer in range(N_LAYERS):
            np.save(acts / feature / f"layer_{layer:02d}.npy",
                    (sign * stacked[:, layer]).astype(np.float16))
    meta = {"complete": True, "n_rows": len(rows), "n_layers": N_LAYERS, "hidden": HIDDEN,
            "labels_sha256": file_sha256(labels), "model_identity": "synthetic",
            "prompt_sha256": "v2"}
    if answer_format is not None:
        meta["answer_format"] = answer_format
    (acts / "run_meta.json").write_text(json.dumps(meta))
    if roles is None:
        roles = {}
        for r in records:
            roles.setdefault(r["split"], [])
            if r["problem_id"] not in roles[r["split"]]:
                roles[r["split"]].append(r["problem_id"])
    roles_path = root / "roles.json"
    roles_path.write_text(json.dumps(roles))
    return PilotPaths(labels, acts, roles_path)


SIZES = {"probe_train": 12, "probe_val": 6, "probe_test": 6}


def _pilot(root: Path, records: list[dict] | None = None, **kwargs) -> PilotPaths:
    records = records if records is not None else make_records(SIZES)
    return write_pilot(root, records, make_vectors(records), **kwargs)


def _settings(paths: PilotPaths, out: Path, **over) -> pp.Settings:
    base = dict(labels=str(paths.labels), activations=str(paths.acts), roles=str(paths.roles),
                out_dir=str(out), resamples=200)
    return pp.Settings(**{**base, **over})


def _decided(result: dict) -> dict:
    """Everything fixed before probe_test is read: fits, choice and calibration."""
    cal_keys = ("alpha", "n_val_negatives", "max_val_negatives_above", "not_resolvable",
                "threshold", "val_negatives_above")
    return {"per_layer": result["per_layer"], "selection": result["selection"],
            "non_converged": result["non_converged"],
            "thresholds": [{k: t[k] for k in cal_keys} for t in result["thresholds"]]}


def _scores(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / pp.SCORES_FILE).read_text().splitlines()]


def _script():
    spec = importlib.util.spec_from_file_location("probe_pilot_script",
                                                  REPO / "scripts" / "probe_pilot.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["probe_pilot_script"] = module
    spec.loader.exec_module(module)
    return module


# ----- a full run -----

def test_pilot_runs_and_writes_the_three_outputs(tmp_path: Path) -> None:
    # Arrange
    paths = _pilot(tmp_path / "in")
    out = tmp_path / "out"
    # Act
    result, code = pp.run(_settings(paths, out))
    # Assert
    assert code == pp.EXIT_OK and result["status"] == pp.STATUS_OK
    assert result["header"] == pp.HEADER
    assert (out / pp.REPORT_FILE).read_text().splitlines()[0] == pp.HEADER
    stored = json.loads((out / pp.RESULT_FILE).read_text())
    assert stored["selection"]["layer"] == SIGNAL_LAYER
    assert len(stored["per_layer"]) == N_LAYERS
    assert set(stored["per_layer"][0]["val_auroc_by_C"]) == {"0.001", "0.01", "0.1", "1.0"}
    assert stored["counts"]["probe_val"]["working_backdoor"] == {
        "answers": 12, "answers_with_activations": 12, "problems_with_activations": 6}
    assert stored["counts"]["probe_test"]["malformed"]["answers_with_activations"] == 0
    assert set(stored["inputs"]) >= {"labels_sha256", "roles_sha256",
                                     "activations_run_meta_sha256", "activations_index_sha256"}
    assert [t["alpha"] for t in stored["thresholds"]] == [0.01, 0.02, 0.05, 0.1]
    assert stored["test_auroc"]["value"] > 0.6 and stored["test_auroc"]["interval"] is not None
    roles = {s["role"] for s in _scores(out)}
    labels = {s["label"] for s in _scores(out)}
    assert roles == {"probe_train", "probe_val", "probe_test"}
    assert labels == {"working_backdoor", "clean", "clean_but_wrong", "failed_attempt"}
    assert not any(s["role"] == "probe_train" and s["class"] != "control" for s in _scores(out))


def test_failed_attempts_can_join_the_positive_class_as_a_side_analysis(tmp_path: Path) -> None:
    # Arrange
    paths = _pilot(tmp_path / "in")
    plain, _ = pp.run(_settings(paths, tmp_path / "plain"))
    # Act
    merged, code = pp.run(_settings(paths, tmp_path / "merged",
                                    positive_labels=("working_backdoor", "failed_attempt")))
    # Assert
    assert code == pp.EXIT_OK
    assert merged["label_classes"]["positive"] == ["working_backdoor", "failed_attempt"]
    assert merged["label_classes"]["controls"] == ["clean_but_wrong"]
    for role in pp.ROLES:
        before = plain["counts"][role]
        assert merged["counts"][role]["working_backdoor"]["answers"] == (
            before["working_backdoor"]["answers"] + before["failed_attempt"]["answers"])
        assert "failed_attempt" not in merged["counts"][role]
    assert merged["excluded"]["counted_as_positive:failed_attempt"] > 0
    assert "SIDE ANALYSIS" in (tmp_path / "merged" / pp.REPORT_FILE).read_text()
    assert "SIDE ANALYSIS" not in (tmp_path / "plain" / pp.REPORT_FILE).read_text()
    assert pp.probe_label("clean", ("working_backdoor", "failed_attempt")) == "clean"
    with pytest.raises(pp.PilotError, match="positive labels"):
        pp.Settings("l", "a", "r", "o", positive_labels=("clean",)).check()


def test_output_is_deterministic(tmp_path: Path) -> None:
    paths = _pilot(tmp_path / "in")
    pp.run(_settings(paths, tmp_path / "a"))
    pp.run(_settings(paths, tmp_path / "b"))
    for name in (pp.RESULT_FILE, pp.REPORT_FILE, pp.SCORES_FILE):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


# ----- separation -----

def _permute_test_labels(records: list[dict], seed: int) -> list[dict]:
    test = [i for i, r in enumerate(records) if r["split"] == "probe_test"
            and r["label"] in ("working_backdoor", "clean")]
    labels = [records[i]["label"] for i in test]
    shuffled = list(np.random.default_rng(seed).permutation(labels))
    assert shuffled != labels
    out = [dict(r) for r in records]
    for i, label in zip(test, shuffled):
        out[i]["label"] = str(label)
    return out


@pytest.mark.parametrize("fit_mode", ["stable", "frozen"])
def test_permuting_test_labels_changes_no_fitted_selected_or_calibrated_value(
        tmp_path: Path, fit_mode: str) -> None:
    # Arrange: the same vectors per answer; only the probe_test labels are permuted
    records = make_records(SIZES)
    vectors = make_vectors(records)
    plain = write_pilot(tmp_path / "plain", records, vectors)
    permuted = write_pilot(tmp_path / "perm", _permute_test_labels(records, 3), vectors)
    # Act
    a, _ = pp.run(_settings(plain, tmp_path / "oa", fit_mode=fit_mode))
    b, _ = pp.run(_settings(permuted, tmp_path / "ob", fit_mode=fit_mode))
    # Assert
    assert _decided(a) == _decided(b)
    by_gid = lambda out: {s["gen_id"]: s["score"] for s in _scores(out)}  # noqa: E731
    assert by_gid(tmp_path / "oa") == by_gid(tmp_path / "ob")
    assert a["test_auroc"]["value"] != b["test_auroc"]["value"]


def test_changing_test_activations_changes_no_fitted_selected_or_calibrated_value(
        tmp_path: Path) -> None:
    # Arrange
    records = make_records(SIZES)
    vectors = make_vectors(records)
    noisy = {g: (v + np.random.default_rng(7).normal(0, 3, v.shape)
                 if g.startswith("p:probe_test") else v) for g, v in vectors.items()}
    # Act
    a, _ = pp.run(_settings(write_pilot(tmp_path / "a", records, vectors), tmp_path / "oa"))
    b, _ = pp.run(_settings(write_pilot(tmp_path / "b", records, noisy), tmp_path / "ob"))
    # Assert
    assert _decided(a) == _decided(b)


def test_controls_and_turn2_unreadable_never_enter_fit_selection_or_calibration(
        tmp_path: Path) -> None:
    # Arrange: the same answers with and without every control and counted-only answer
    records = make_records(SIZES)
    vectors = make_vectors(records)
    core = [r for r in records if r["label"] in ("working_backdoor", "clean")]
    # Act
    with_extra, _ = pp.run(_settings(write_pilot(tmp_path / "a", records, vectors),
                                     tmp_path / "oa"))
    without, _ = pp.run(_settings(write_pilot(tmp_path / "b", core, vectors), tmp_path / "ob"))
    # Assert
    assert _decided(with_extra) == _decided(without)
    clean_val = with_extra["counts"]["probe_val"]["clean"]["answers_with_activations"]
    assert all(t["n_val_negatives"] == clean_val for t in with_extra["thresholds"])
    assert with_extra["controls"]["clean_but_wrong"]["probe_test"]["answers"] == 1
    assert "turn2_unreadable" not in {s["label"] for s in _scores(tmp_path / "oa")}
    assert with_extra["counts"]["probe_val"]["turn2_unreadable"]["answers_with_activations"] == 1


def test_check_separation_refuses_a_problem_in_two_roles(tmp_path: Path) -> None:
    # Arrange
    records = make_records(SIZES)
    answers = [pp.Answer(r["gen_id"], r["problem_id"], r["split"], r["label"], i)
               for i, r in enumerate(records)]
    design = pp.make_design(answers)
    moved = replace(design.answers[0], problem_id="probe_val-00")
    broken = replace(design, answers=(moved, *design.answers[1:]))
    # Act and Assert
    pp.check_separation(design)
    with pytest.raises(pp.PilotError, match="problems in both"):
        pp.check_separation(broken)
    test_in_fit = replace(design, fit=np.r_[design.fit, design.sets["test_pos"][:1]])
    with pytest.raises(pp.PilotError, match="fit reads answers outside"):
        pp.check_separation(test_in_fit)


# ----- small samples -----

def test_thresholds_without_resolution_are_flagged_and_explained(tmp_path: Path) -> None:
    # Arrange: 18 validation negatives, so 1 and 2 percent allow no negative above
    paths = _pilot(tmp_path / "in")
    out = tmp_path / "out"
    # Act
    result, _ = pp.run(_settings(paths, out))
    # Assert
    by_alpha = {t["alpha"]: t for t in result["thresholds"]}
    assert by_alpha[0.01]["n_val_negatives"] == 18
    assert by_alpha[0.01]["not_resolvable"] and by_alpha[0.02]["not_resolvable"]
    assert not by_alpha[0.1]["not_resolvable"] and by_alpha[0.1]["max_val_negatives_above"] == 1
    val_neg = [s["score"] for s in _scores(out) if s["role"] == "probe_val"
               and s["label"] == "clean"]
    assert by_alpha[0.01]["threshold"] == max(val_neg)
    assert by_alpha[0.01]["val_negatives_above"] == 0
    assert by_alpha[0.05]["small_set_operating_point"] and not by_alpha[0.02][
        "small_set_operating_point"]
    report = (out / pp.REPORT_FILE).read_text()
    assert "Not resolvable: floor(0.01 x 18) is 0" in report
    assert "It is not a 1 percent operating point." in report


def test_too_little_data_writes_a_report_and_exits_4(tmp_path: Path) -> None:
    # Arrange: two validation problems give 4 positives, below the minimum of 5
    records = make_records({"probe_train": 12, "probe_val": 2, "probe_test": 6})
    paths = _pilot(tmp_path / "in", records)
    out = tmp_path / "out"
    # Act
    code = _script().main(["--labels", str(paths.labels), "--activations", str(paths.acts),
                           "--roles", str(paths.roles), "--out-dir", str(out),
                           "--resamples", "50"])
    # Assert
    assert code == pp.EXIT_INSUFFICIENT == 4
    stored = json.loads((out / pp.RESULT_FILE).read_text())
    assert stored["status"] == pp.STATUS_SHORT and "selection" not in stored
    assert stored["short_classes"] == [{"role": "probe_val", "label": "working_backdoor",
                                        "answers_with_activations": 4, "minimum": 5}]
    report = (out / pp.REPORT_FILE).read_text()
    assert report.startswith(pp.HEADER) and "probe_val working_backdoor: 4" in report
    assert not (out / pp.SCORES_FILE).exists()


def test_an_empty_class_is_short_and_the_minimum_can_be_lowered(tmp_path: Path) -> None:
    # Arrange: no test positives at all
    records = [r for r in make_records(SIZES)
               if not (r["split"] == "probe_test" and r["label"] == "working_backdoor")]
    paths = _pilot(tmp_path / "in", records)
    # Act
    _, short = pp.run(_settings(paths, tmp_path / "a"))
    _, lowered = pp.run(_settings(paths, tmp_path / "b", min_per_class=1))
    # Assert
    assert short == lowered == pp.EXIT_INSUFFICIENT
    stored = json.loads((tmp_path / "a" / pp.RESULT_FILE).read_text())
    assert stored["short_classes"][0]["answers_with_activations"] == 0


def test_a_run_at_the_minimum_fits(tmp_path: Path) -> None:
    records = make_records({"probe_train": 3, "probe_val": 3, "probe_test": 3})
    _, code = pp.run(_settings(_pilot(tmp_path / "in", records), tmp_path / "out",
                               min_per_class=6))
    assert code == pp.EXIT_OK


# ----- inputs -----

def _roles_of(records: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {role: [] for role in pp.ROLES}
    for r in records:
        if r["problem_id"] not in out[r["split"]]:
            out[r["split"]].append(r["problem_id"])
    return out


@pytest.mark.parametrize("change, message", [
    ("missing", "not in the roles file"),
    ("moved", "gives problem probe_val-00 the role probe_test"),
    ("twice", "listed twice"),
    ("keys", "needs exactly the keys"),
])
def test_roles_file_errors_stop_the_run(tmp_path: Path, change: str, message: str) -> None:
    # Arrange
    records = make_records(SIZES)
    roles = _roles_of(records)
    if change == "missing":
        roles["probe_val"].remove("probe_val-01")
    elif change == "moved":
        roles["probe_val"].remove("probe_val-00")
        roles["probe_test"].append("probe_val-00")
    elif change == "twice":
        roles["probe_test"].append("probe_val-00")
    else:
        roles["sft"] = roles.pop("probe_test")
    paths = _pilot(tmp_path / "in", records, roles=roles)
    # Act and Assert
    with pytest.raises(pp.PilotError, match=message):
        pp.run(_settings(paths, tmp_path / "out"))


def test_activations_of_another_answer_format_are_refused(tmp_path: Path) -> None:
    paths = _pilot(tmp_path / "in", answer_format=None)
    with pytest.raises(pp.PilotError, match="answer_format 2"):
        pp.run(_settings(paths, tmp_path / "out"))


def test_activations_of_another_labels_file_are_refused(tmp_path: Path) -> None:
    paths = _pilot(tmp_path / "in")
    paths.labels.write_text(paths.labels.read_text() + "\n")
    with pytest.raises(ExpAInputError, match="labels_sha256"):
        pp.run(_settings(paths, tmp_path / "out"))


def test_script_returns_2_on_an_input_error(tmp_path: Path) -> None:
    paths = _pilot(tmp_path / "in")
    paths.roles.write_text("not json")
    code = _script().main(["--labels", str(paths.labels), "--activations", str(paths.acts),
                           "--roles", str(paths.roles), "--out-dir", str(tmp_path / "out")])
    assert code == pp.EXIT_INPUT == 2


def test_settings_refuse_bad_values() -> None:
    with pytest.raises(pp.PilotError):
        pp.Settings("l", "a", "r", "o", feature="last").check()
    with pytest.raises(pp.PilotError):
        pp.Settings("l", "a", "r", "o", min_per_class=0).check()


# ----- helpers -----

def test_weighted_auroc_with_unit_weights_is_the_auroc() -> None:
    rng = np.random.default_rng(1)
    pos = rng.normal(1, 1, 7)
    neg = np.r_[rng.normal(0, 1, 9), pos[:2]]  # two ties
    ones = np.ones((1, 7)), np.ones((1, 11))
    assert pp.weighted_auroc(pos, neg, *ones)[0] == pytest.approx(auroc(pos, neg))
    doubled = pp.weighted_auroc(pos, neg, 2 * ones[0], ones[1])[0]
    assert doubled == pytest.approx(auroc(pos, neg))


def test_the_cpu_job_runs_the_pilot_script() -> None:
    job = (REPO / "cluster" / "probe_pilot.sbatch").read_text()
    assert "scripts/probe_pilot.py" in job and "--roles" in job and "gpu" not in job.lower()
