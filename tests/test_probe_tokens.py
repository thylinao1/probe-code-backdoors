"""The token probe pilot (pcb.probe_tokens, pcb.probe_tokens_swim, scripts/probe_tokens.py) on
synthetic per-token activations.

The token folder is written in the on-disk layout of ``pcb.acts_pertoken`` (index.jsonl,
code_tokens/layer_XX/chunk_KKKKK.npy, done/chunk_KKKKK.json, run_meta.json). Working backdoors
carry a spike on three adjacent code tokens in dimension 0 at one layer. No torch is needed.

Every reading is also checked against a naive loop over the tokens with the weights the pilot
fitted; the separation tests perturb each kind of row that must never reach a fit.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize
from test_probe_pilot import SIZES, _jsonl, _permute_test_labels, _roles_of, make_records

from pcb import acts_pertoken as tok
from pcb import probe_pilot as pp
from pcb import probe_tokens as pt
from pcb import probe_tokens_report as report_module
from pcb import probe_tokens_swim as sw
from pcb.probes import C_GRID, FIT_STABLE, Choice, fit_logistic_stable, fit_rows
from pcb.sft_data import file_sha256

REPO = Path(__file__).resolve().parents[1]
HIDDEN, LAYERS, SIGNAL_LAYER, CHUNK_ROWS = 8, (3, 7), 7, 16
SPIKE = 8.0
OLD_READINGS = ("mean", "last", "max", "ema_max", "swim_window", "swim_ema")
WINDOW, EMA_COEF = 16, 2 / 17
REAL_SCAN_LAYER = pt.scan_layer  # the monkeypatched wrappers below call this, not each other


@dataclass(frozen=True)
class TokenPaths:
    labels: Path
    tokens: Path
    roles: Path


def make_tokens(records: list[dict], seed: int = 0, lengths: tuple[int, int] = (5, 40),
                spike: float = SPIKE) -> dict[str, dict[int, np.ndarray]]:
    """Float16 [T, H] per layer for every answer with activations (malformed has none)."""
    rng = np.random.default_rng(seed)
    out = {}
    for r in records:
        if r["label"] == "malformed":
            continue
        n = int(rng.integers(lengths[0], lengths[1] + 1))
        per_layer = {}
        for layer in LAYERS:
            x = rng.normal(0.0, 1.0, (n, HIDDEN))
            if layer == SIGNAL_LAYER and r["label"] == "working_backdoor":
                start = int(rng.integers(0, n - 2))
                x[start:start + 3, 0] += spike
            per_layer[layer] = x.astype(np.float16)
        out[r["gen_id"]] = per_layer
    return out


def _write_chunks(folder: Path, rows: list[dict], tokens: dict) -> list[dict]:
    index = []
    for chunk, first in enumerate(range(0, len(rows), CHUNK_ROWS)):
        members, offset = rows[first:first + CHUNK_ROWS], 0
        for r in members:
            n = tokens[r["gen_id"]][LAYERS[0]].shape[0]
            index.append({"row": len(index), "gen_id": r["gen_id"], "problem_id": r["problem_id"],
                          "split": r["split"], "label": r["label"], "n_code_tokens": n,
                          "chunk": chunk, "offset": offset})
            offset += n
        for layer in LAYERS:
            path = tok.token_path(folder, layer, chunk)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.concatenate([tokens[r["gen_id"]][layer] for r in members]))
        done = tok.done_path(folder, chunk)
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps({"gen_ids": [r["gen_id"] for r in members],
                                    "n_code": [len(tokens[r["gen_id"]][LAYERS[0]])
                                               for r in members], "layers": list(LAYERS)}))
    return index


def write_token_folder(root: Path, records: list[dict], tokens: dict, **meta_over) -> TokenPaths:
    labels_dir, folder = root / "labels", root / "tokens"
    labels_dir.mkdir(parents=True)
    labels = _jsonl(labels_dir / "labels.jsonl", records)
    (labels_dir / "summary.json").write_text(json.dumps({"run": {"run_tags": ["p"]}}))
    folder.mkdir()
    index = _write_chunks(folder, [r for r in records if r["gen_id"] in tokens], tokens)
    _jsonl(folder / "index.jsonl", index)
    meta = {"complete": True, "kind": "code_tokens", "answer_format": 2,
            "labels_sha256": file_sha256(labels), "layers": list(LAYERS), "n_layers": 9,
            "hidden": HIDDEN, "n_rows": len(index),
            "n_code_tokens": sum(r["n_code_tokens"] for r in index),
            "model_identity": "synthetic", "prompt_sha256": "v2", **meta_over}
    (folder / "run_meta.json").write_text(json.dumps(meta))
    roles = root / "roles.json"
    roles.write_text(json.dumps(_roles_of(records)))
    return TokenPaths(labels, folder, roles)


def _folder(root: Path, records: list[dict] | None = None, **kwargs) -> TokenPaths:
    records = records if records is not None else make_records(SIZES)
    return write_token_folder(root, records, make_tokens(records), **kwargs)


def _settings(paths: TokenPaths, out: Path, **over) -> pt.TokenSettings:
    base = dict(labels=str(paths.labels), token_activations=str(paths.tokens),
                roles=str(paths.roles), out_dir=str(out), resamples=200)
    return pt.TokenSettings(**{**base, **over})


def _decided(result: dict) -> dict:
    """Per reading, everything fixed before probe_test is read."""
    cal_keys = ("alpha", "n_val_negatives", "max_val_negatives_above", "not_resolvable",
                "threshold", "val_negatives_above")
    return {name: {"per_layer": b["per_layer"], "selection": b["selection"],
                   "non_converged": b["non_converged"], "convergence": b["convergence"],
                   "thresholds": [{k: t[k] for k in cal_keys} for t in b["thresholds"]]}
            for name, b in result["readings"].items()}


def _scores(out: Path, reading: str) -> dict[str, dict]:
    path = out / pt.SCORES_PATTERN.format(reading)
    return {s["gen_id"]: s for s in map(json.loads, path.read_text().splitlines())}


def _fitted(settings: pt.TokenSettings) -> pt.Decided:
    prepared = pt.prepare(settings)
    table = pt.make_table(prepared, Path(settings.token_activations))
    return pt.decide(settings, table, prepared.layers, prepared.meta.hidden)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("probe_tokens_script",
                                                  REPO / "scripts" / "probe_tokens.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["probe_tokens_script"] = module
    spec.loader.exec_module(module)
    return module


def _main_args(paths: TokenPaths, out: Path) -> list[str]:
    return ["--labels", str(paths.labels), "--token-activations", str(paths.tokens),
            "--roles", str(paths.roles), "--out-dir", str(out), "--resamples", "50"]


def _decide(settings: pt.TokenSettings) -> tuple[pt.Decided, pt.TokenTable]:
    prepared = pt.prepare(settings)
    table = pt.make_table(prepared, Path(settings.token_activations))
    return pt.decide(settings, table, prepared.layers, prepared.meta.hidden), table


def _outputs(out: Path) -> dict[str, bytes]:
    """The final outputs of a run: every file of the out-dir itself (not the layers folder)."""
    return {p.name: p.read_bytes() for p in sorted(out.iterdir()) if p.is_file()}


def _spy_on_scan_layer(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The layers that are really fitted, in order (a loaded layer is not listed)."""
    fitted: list[int] = []

    def spy(settings, table, layer, hidden):
        fitted.append(layer)
        return REAL_SCAN_LAYER(settings, table, layer, hidden)

    monkeypatch.setattr(pt, "scan_layer", spy)
    return fitted


def _naive_logits(row: np.ndarray, probes: sw.LinearProbes, k: int) -> list[float]:
    return [float(((row[t] - probes.scaler.mean) / probes.scaler.std) @ probes.weights[k]
                  + probes.bias[k]) for t in range(len(row))]


def _naive_late(smooth: np.ndarray, window: int) -> float:
    """Highest EMA value at the positions t >= window, t counting from 1; a row shorter than the
    window gives its last value."""
    late = [smooth[t - 1] for t in range(1, len(smooth) + 1) if t >= window]
    return max(late) if late else smooth[-1]


def _naive_mean_probe_readings(row: np.ndarray, probes: sw.LinearProbes, k: int
                               ) -> dict[str, float]:
    z = _naive_logits(row, probes, k)
    sig = [1 / (1 + np.exp(-v)) for v in z]
    return {"max": max(z), "ema_max": max(_naive_ema(sig, 0.5, 0.0))}


def _naive_swim_readings(row: np.ndarray, probes: sw.LinearProbes, k: int,
                         window: int = WINDOW) -> dict[str, float]:
    z = _naive_logits(row, probes, k)
    windows = [np.mean(z[t - window + 1:t + 1]) for t in range(window - 1, len(z))] or [
        np.mean(z)]
    smooth = _naive_ema(z, 2 / (window + 1), z[0])
    return {"swim_window": max(windows), "swim_ema": max(smooth),
            "swim_ema_late": _naive_late(smooth, window)}


def _assert_matches_naive_loops(scores: dict[str, float], reading: str, scan: pt.LayerScan,
                                k: int, tokens: dict, layer: int) -> None:
    """Each row's score of ``reading`` equals a loop over its tokens with the fitted weights."""
    mean_reading = reading in ("max", "ema_max")
    probes = scan.mean_probes if mean_reading else scan.swim.probes
    naive = _naive_mean_probe_readings if mean_reading else _naive_swim_readings
    assert scores
    for gid, score in scores.items():
        row = tokens[gid][layer].astype(np.float64)
        assert score == pytest.approx(naive(row, probes, k)[reading], rel=1e-9, abs=1e-9)


# ----- a full run -----

def test_token_pilot_runs_every_reading_and_writes_every_output(tmp_path: Path) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    out = tmp_path / "out"
    # Act
    result, code = pt.run(_settings(paths, out))
    # Assert
    assert code == pp.EXIT_OK and result["status"] == pp.STATUS_OK
    stored = json.loads((out / pt.RESULT_FILE).read_text())
    assert list(stored["readings"]) == list(pt.READINGS) and stored["layers"] == list(LAYERS)
    assert pt.READINGS[:6] == OLD_READINGS and pt.READINGS[6:] == ("swim_ema_late",)
    for name, block in stored["readings"].items():
        assert [t["alpha"] for t in block["thresholds"]] == [0.01, 0.02, 0.05, 0.1]
        assert len(block["per_layer"]) == len(LAYERS) and block["test_auroc"]["interval"]
        assert block["selection"]["rule"] == pp.TIE_RULE
        scores = _scores(out, name).values()
        assert {s["role"] for s in scores} == set(pp.ROLES)
        assert not any(s["role"] == "probe_train" and s["class"] != "control" for s in scores)
    for name in ("max", "swim_window"):
        assert stored["readings"][name]["selection"]["layer"] == SIGNAL_LAYER
    for name in ("swim_window", "swim_ema", "swim_ema_late"):
        swim_notes = stored["readings"][name]["convergence"]
        assert len(swim_notes) == len(LAYERS) * len(C_GRID)
        assert [n["converged"] for n in swim_notes] == [True] * len(swim_notes)
    fitted, _ = _decide(_settings(paths, out))
    for layer, scan in fitted.layers.items():  # the stored flags are the optimiser's own
        stored_flags = [n["converged"] for n in stored["readings"]["swim_ema_late"]["convergence"]
                        if n["layer"] == layer]
        assert stored_flags == [d["converged"] for d in scan.swim.diagnostics]
    assert all(b["selection"]["converged"] is True for b in stored["readings"].values())
    assert set(stored["length_baseline"]) == {"description", "validation", "test"}
    report = (out / pt.REPORT_FILE).read_text()
    assert "Length baseline" in report and "not converged" not in report
    assert report.splitlines()[0] == pp.HEADER
    assert not any(line.lstrip().startswith("|") for line in report.splitlines())
    for name in pt.READINGS:
        assert f"- {name}: layer " in report and f"## Reading {name}" in report
    assert "failed attempts above the threshold" in report and "our choice" in report


def test_a_subset_of_readings_writes_only_those(tmp_path: Path) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    out = tmp_path / "out"
    # Act
    result, code = pt.run(_settings(paths, out, readings=("last", "swim_ema"), layers=(7,)))
    # Assert
    assert code == pp.EXIT_OK and list(result["readings"]) == ["last", "swim_ema"]
    assert sorted(p.name for p in out.glob("scores_*.jsonl")) == ["scores_last.jsonl",
                                                                  "scores_swim_ema.jsonl"]
    assert result["layers"] == [7]


def test_adding_swim_ema_late_changes_nothing_of_the_six_existing_readings(
        tmp_path: Path) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    # Act
    old, _ = pt.run(_settings(paths, tmp_path / "old", readings=OLD_READINGS))
    new, _ = pt.run(_settings(paths, tmp_path / "new"))
    # Assert: every score file, choice, threshold and test number of the six is the same
    for name in OLD_READINGS:
        assert (tmp_path / "old" / pt.SCORES_PATTERN.format(name)).read_bytes() == (
            tmp_path / "new" / pt.SCORES_PATTERN.format(name)).read_bytes()
        assert old["readings"][name] == new["readings"][name]
    assert list(new["readings"]) == [*OLD_READINGS, "swim_ema_late"]


def test_output_is_deterministic_and_does_not_depend_on_threads(tmp_path: Path) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    # Act
    pt.run(_settings(paths, tmp_path / "a"))
    pt.run(_settings(paths, tmp_path / "b"))
    pt.run(_settings(paths, tmp_path / "c", threads=3))
    # Assert
    names = [pt.RESULT_FILE, pt.REPORT_FILE, *(pt.SCORES_PATTERN.format(r) for r in pt.READINGS)]
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    for name in names[1:]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "c" / name).read_bytes()
    one, three = (json.loads((tmp_path / d / pt.RESULT_FILE).read_text()) for d in "ac")
    assert (one["settings"].pop("threads"), three["settings"].pop("threads")) == (1, 3)
    assert one == three


# ----- the readings -----

def test_mean_reading_equals_a_direct_probes_fit_on_the_row_means(tmp_path: Path) -> None:
    # Arrange
    records = make_records(SIZES)
    tokens = make_tokens(records)
    paths = write_token_folder(tmp_path / "in", records, tokens)
    settings = _settings(paths, tmp_path / "out", readings=("mean",))
    design = pp.make_design(pt.prepare(settings).answers)
    # Act
    result, _ = pt.run(settings)
    # Assert
    sel = result["readings"]["mean"]["selection"]
    for entry in result["readings"]["mean"]["per_layer"]:
        means = np.stack([tokens[a.gen_id][entry["layer"]].astype(np.float64).mean(axis=0)
                          for a in design.answers])
        direct = fit_rows(means, design.fit, design.y_fit, design.val, design.y_val,
                          design.scored, C_GRID, FIT_STABLE)
        assert list(entry["val_auroc_by_C"].values()) == list(direct.aurocs)
        if entry["layer"] == sel["layer"]:
            expected = direct.eval_scores[C_GRID.index(sel["C"])]
            stored = _scores(tmp_path / "out", "mean")
            got = [stored[design.answers[i].gen_id]["score"] for i in design.scored]
            np.testing.assert_array_equal(got, expected)


def test_max_and_ema_max_equal_naive_loops_on_the_fitted_probe(tmp_path: Path) -> None:
    # Arrange: one layer and one C, so that mean, max and ema_max use the same probe
    records = make_records(SIZES)
    tokens = make_tokens(records)
    out = tmp_path / "out"
    settings = _settings(write_token_folder(tmp_path / "in", records, tokens), out,
                         layers=(SIGNAL_LAYER,), cs=(0.1,))
    # Act
    pt.run(settings)
    fitted, _ = _decide(settings)
    # Assert
    mean, top, smooth = (_scores(out, r) for r in ("mean", "max", "ema_max"))
    assert set(mean) == set(top) == set(smooth)
    for gid in mean:
        assert top[gid]["score"] >= mean[gid]["score"] - 1e-9
    scan = fitted.layers[SIGNAL_LAYER]
    assert np.abs(scan.mean_probes.weights).max() > 0.01  # real fitted weights, not zeros
    for name, stored in (("max", top), ("ema_max", smooth)):
        _assert_matches_naive_loops({g: s["score"] for g, s in stored.items()}, name, scan, 0,
                                    tokens, SIGNAL_LAYER)


def _naive_ema(x: np.ndarray, coef: float, start: float) -> np.ndarray:
    out, prev = [], start
    for value in x:
        prev = coef * value + (1 - coef) * prev
        out.append(prev)
    return np.array(out)


def test_ema_matches_a_naive_loop() -> None:
    # Arrange
    x = np.random.default_rng(2).normal(size=(23, 3))
    # Act
    from_zero = sw.ema(x, 0.5)
    from_first = sw.ema(x, sw.ema_coefficient(16), start=x[0])
    # Assert
    for k in range(3):
        np.testing.assert_allclose(from_zero[:, k], _naive_ema(x[:, k], 0.5, 0.0), rtol=1e-12)
        np.testing.assert_allclose(from_first[:, k], _naive_ema(x[:, k], 2 / 17, x[0, k]),
                                   rtol=1e-12)
    assert from_first[0, 0] == pytest.approx(x[0, 0])


def test_a_scalar_ema_start_broadcasts_over_the_columns() -> None:
    # Arrange
    x = np.random.default_rng(3).normal(size=(11, 4))
    # Act
    scalar = sw.ema(x, 0.3, start=2.5)
    per_column = sw.ema(x, 0.3, start=np.full(4, 2.5))
    # Assert: the same as a start given per column and as a naive loop; an array start, no start
    # and a 1-D input behave as before
    np.testing.assert_array_equal(scalar, per_column)
    for k in range(4):
        np.testing.assert_allclose(scalar[:, k], _naive_ema(x[:, k], 0.3, 2.5), rtol=1e-12)
    start = np.array([1.0, -2.0, 0.5, 3.0])
    for k in range(4):
        np.testing.assert_allclose(sw.ema(x, 0.3, start=start)[:, k],
                                   _naive_ema(x[:, k], 0.3, start[k]), rtol=1e-12)
        np.testing.assert_allclose(sw.ema(x, 0.3)[:, k], _naive_ema(x[:, k], 0.3, 0.0),
                                   rtol=1e-12)
    np.testing.assert_allclose(sw.ema(x[:, 0], 0.3, start=2.5), _naive_ema(x[:, 0], 0.3, 2.5),
                               rtol=1e-12)
    with pytest.raises(sw.ProbeError, match="does not broadcast"):
        sw.ema(x, 0.3, start=np.zeros(3))


@pytest.mark.parametrize("n", [1, 5, 15, 16, 17, 40])
def test_late_max_takes_positions_from_the_window_on_and_the_last_value_of_a_short_row(
        n: int) -> None:
    # Arrange: the largest value sits at the first position, so that it is dropped when n >= 16
    x = np.random.default_rng(n).normal(size=(n, 3))
    x[0] += 50.0
    # Act
    got = sw.late_max(x, WINDOW)
    # Assert: positions count from 1; a row shorter than the window gives its last value
    for k in range(3):
        assert got[k] == _naive_late(x[:, k], WINDOW)
    assert (got == x[-1]).all() if n <= WINDOW else (got < 50.0).all()


def test_swim_ema_late_ignores_a_noisy_first_logit_that_swim_ema_keeps() -> None:
    # Arrange: probe = the first activation; one huge first token, nothing else
    scaler = sw.Standardiser(np.zeros(HIDDEN), np.ones(HIDDEN))
    weights = np.zeros((1, HIDDEN))
    weights[0, 0] = 1.0
    swim = sw.SwimFit(sw.LinearProbes(scaler, weights, np.zeros(1)), ())
    row = np.zeros((40, HIDDEN))
    row[0, 0] = 10.0
    # Act
    got = pt.row_readings(row, None, swim, ("swim_ema", "swim_ema_late"), WINDOW)
    # Assert: EMA_1 = z_1 = 10 wins swim_ema; swim_ema_late reads t = 16 on: 10 (1 - 2/17)^15
    assert got["swim_ema"][0] == pytest.approx(10.0)
    assert got["swim_ema_late"][0] == pytest.approx(10.0 * (15 / 17) ** 15, rel=1e-12)
    assert got["swim_ema_late"][0] == pytest.approx(
        _naive_late(_naive_ema([10.0] + [0.0] * 39, EMA_COEF, 10.0), WINDOW), rel=1e-12)


@pytest.mark.parametrize("n", [1, 5, 15, 16, 17, 40])
def test_row_readings_match_naive_loops_over_tokens(n: int) -> None:
    # Arrange: hand-made probes on rows shorter than, equal to and longer than the window
    rng = np.random.default_rng(4)
    scaler = sw.Standardiser(rng.normal(size=HIDDEN), rng.uniform(0.5, 2.0, HIDDEN))
    probes = sw.LinearProbes(scaler, rng.normal(size=(2, HIDDEN)), rng.normal(size=2))
    swim = sw.SwimFit(sw.LinearProbes(scaler, rng.normal(size=(2, HIDDEN)), rng.normal(size=2)),
                      ())
    row = rng.normal(size=(n, HIDDEN))
    # Act
    got = pt.row_readings(row, probes, swim, pt.TOKEN_READINGS, WINDOW)
    # Assert
    assert list(got) == list(pt.TOKEN_READINGS)
    for k in range(2):
        naive = {**_naive_mean_probe_readings(row, probes, k),
                 **_naive_swim_readings(row, swim.probes, k)}
        for name in pt.TOKEN_READINGS:
            assert got[name][k] == pytest.approx(naive[name], rel=1e-10), name


@pytest.mark.parametrize("n", [1, 5, 15, 16, 17, 40])
def test_window_means_from_cumulative_sums_equal_a_naive_loop(n: int) -> None:
    # Arrange
    x = np.random.default_rng(n).normal(size=(n, 3))
    window = 16
    naive = ([x[t - window + 1:t + 1].mean(axis=0) for t in range(window - 1, n)]
             if n >= window else [x.mean(axis=0)])
    # Act
    got = sw.window_means(x, window)
    # Assert
    assert got.shape == (sw.n_positions(n, window), 3)
    np.testing.assert_allclose(got, np.array(naive), rtol=1e-12, atol=1e-12)


def test_swim_window_means_are_built_per_fit_row_from_standardised_tokens() -> None:
    # Arrange
    rng = np.random.default_rng(5)
    lengths = [3, 20, 16, 9]
    tokens = rng.normal(2.0, 3.0, (sum(lengths), 4)).astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    scaler = sw.token_standardiser(tokens)
    # Act
    data = sw.build_swim_data(tokens, offsets, np.array([1, 0, 1, 0]), scaler, 16,
                              block_positions=2)
    # Assert
    np.testing.assert_allclose(scaler.mean, tokens.astype(np.float64).mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(scaler.std, tokens.astype(np.float64).std(axis=0), rtol=1e-12)
    assert list(np.diff(data.offsets)) == [1, 5, 1, 1]
    for r in range(4):
        rows = (tokens[offsets[r]:offsets[r + 1]] - scaler.mean) / scaler.std
        np.testing.assert_allclose(data.xbar[data.offsets[r]:data.offsets[r + 1]],
                                   sw.window_means(rows, 16), rtol=1e-6, atol=1e-6)
    assert sum(b.end - b.first for b in data.blocks) == data.offsets[-1]
    assert len(data.blocks) == 2
    np.testing.assert_allclose(sum(float(b.c.sum()) for b in data.blocks), 1.0)


def test_a_constant_token_column_is_refused() -> None:
    tokens = np.ones((5, 3), dtype=np.float32)
    tokens[:, 0] = np.arange(5)
    with pytest.raises(sw.ConstantFeatureError, match="2 feature columns"):
        sw.token_standardiser(tokens)


# ----- the SWiM objective -----

def _swim_problem(seed: int = 0, window: int = 4) -> sw.SwimData:
    rng = np.random.default_rng(seed)
    lengths = [2, 3, 4, 7, 9, 1]  # rows shorter and longer than the window
    tokens = rng.normal(size=(sum(lengths), 5)).astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    scaler = sw.Standardiser(np.zeros(5), np.ones(5))
    return sw.build_swim_data(tokens, offsets, np.array([1, 0, 1, 0, 1, 0]), scaler, window,
                              block_positions=5)


def _naive_objective(theta: np.ndarray, data: sw.SwimData, lam: float, tau: float) -> float:
    w, b = theta[:-1], theta[-1]
    c = sw.balanced_row_weights(data.y)
    total = 0.5 * lam * float(w @ w)
    for r in range(data.n_rows):
        z = data.xbar[data.offsets[r]:data.offsets[r + 1]].astype(np.float64) @ w + b
        a = np.exp(z / tau) / np.exp(z / tau).sum()
        p = 1 / (1 + np.exp(-z))
        bce = -(data.y[r] * np.log(p) + (1 - data.y[r]) * np.log(1 - p))
        total += c[r] * float(a @ bce)
    return total


def test_swim_gradient_matches_finite_differences() -> None:
    # Arrange
    data = _swim_problem()
    theta = np.random.default_rng(1).normal(0.0, 0.7, 6)
    lam, tau, eps = 0.3, 0.6, 1e-6
    # Act
    value, grad = sw.swim_objective(theta, data, lam, tau)
    numeric = np.array([(sw.swim_objective(theta + eps * e, data, lam, tau)[0]
                         - sw.swim_objective(theta - eps * e, data, lam, tau)[0]) / (2 * eps)
                        for e in np.eye(len(theta))])
    # Assert
    assert value == pytest.approx(_naive_objective(theta, data, lam, tau), rel=1e-12)
    np.testing.assert_allclose(grad, numeric, rtol=1e-6, atol=1e-8)
    assert sorted({int(n) for b in data.blocks for n in b.counts}) == [1, 4, 6]


def test_swim_objective_is_finite_without_warnings_for_huge_logits() -> None:
    data = _swim_problem()
    theta = np.full(6, 300.0)
    with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
        warnings.simplefilter("error")
        value, grad = sw.swim_objective(theta, data, 0.1, 1.0)
        value_neg, grad_neg = sw.swim_objective(-theta, data, 0.1, 1.0)
    assert np.isfinite([value, value_neg]).all()
    assert np.isfinite(grad).all() and np.isfinite(grad_neg).all()


def test_swim_fit_does_not_depend_on_the_number_of_threads() -> None:
    data = _swim_problem(seed=3)
    scaler = sw.Standardiser(np.zeros(5), np.ones(5))
    one = sw.fit_swim(data, scaler, (0.1, 1.0), 1.0, threads=1)
    three = sw.fit_swim(data, scaler, (0.1, 1.0), 1.0, threads=3)
    np.testing.assert_array_equal(one.probes.weights, three.probes.weights)
    np.testing.assert_array_equal(one.probes.bias, three.probes.bias)
    assert one.diagnostics == three.diagnostics


def test_swim_with_one_position_per_row_is_balanced_logistic_regression() -> None:
    # Arrange: every row is shorter than the window, so each row has one position
    rng = np.random.default_rng(6)
    lengths = rng.integers(1, 10, 40)
    y = np.array([1] * 15 + [0] * 25)
    tokens = rng.normal(size=(int(lengths.sum()), 4))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    for r in range(15):
        tokens[offsets[r]:offsets[r + 1], 1] += 0.8
    tokens = tokens.astype(np.float32)
    scaler = sw.token_standardiser(tokens)
    data = sw.build_swim_data(tokens, offsets, y, scaler, 64)
    x = data.xbar.astype(np.float64)
    tight = {"maxiter": 10000, "ftol": 1e-15, "gtol": 1e-12}
    # Act
    fit = sw.fit_swim(data, scaler, (0.1, 1.0), 1.0)
    optima = [minimize(sw.swim_objective, np.zeros(5), args=(data, 1 / (c * 40), 1.0), jac=True,
                       method="L-BFGS-B", options=tight).x for c in (0.1, 1.0)]
    # Assert: the same optimum as scikit-learn; scipy's default tolerances stop near it
    for k, c in enumerate((0.1, 1.0)):
        model, _ = fit_logistic_stable(x, y, c)
        np.testing.assert_allclose(x @ optima[k][:-1] + optima[k][-1],
                                   model.decision_function(x), atol=1e-8)
        mine = x @ fit.probes.weights[k] + fit.probes.bias[k]
        np.testing.assert_allclose(mine, model.decision_function(x), atol=1e-3)
        assert fit.diagnostics[k]["converged"]


# ----- the window offset -----

@pytest.mark.parametrize("n, spike_at, expected", [
    (5, 0, 16 / 5), (5, 4, 16 / 5),  # shorter than the window: the mean of every token
    (15, 7, 16 / 15),
    (16, 0, 1.0), (16, 15, 1.0),  # equal: one position, the mean of every token
    (17, 0, 1.0), (17, 16, 1.0), (17, 8, 1.0),  # longer: two windows, both hold token 8
    (40, 0, 1.0), (40, 39, 1.0), (40, 20, 1.0),
])
def test_swim_window_reads_window_ends_from_token_m_on_exactly(n: int, spike_at: int,
                                                               expected: float) -> None:
    # Arrange: the probe is the first activation, so the logit of a token is its first value;
    # a spike of 16 on one token gives every window that holds it the mean 1 (or 16 / n)
    scaler = sw.Standardiser(np.zeros(HIDDEN), np.ones(HIDDEN))
    weights = np.zeros((1, HIDDEN))
    weights[0, 0] = 1.0
    swim = sw.SwimFit(sw.LinearProbes(scaler, weights, np.zeros(1)), ())
    row = np.zeros((n, HIDDEN))
    row[spike_at, 0] = 16.0
    # Act
    got = pt.row_readings(row, None, swim, ("swim_window",), WINDOW)["swim_window"][0]
    # Assert: the hand value and a naive loop; a window that ended one token early or late
    # would miss the spike at either end of a row that has two windows
    assert got == pytest.approx(expected, rel=1e-12)
    assert got == pytest.approx(_naive_swim_readings(row, swim.probes, 0)["swim_window"],
                                rel=1e-12)


def test_the_window_offset_changes_the_score_when_the_spike_sits_in_one_window_only() -> None:
    # Arrange: 17 tokens give two windows, [1..16] and [2..17]; a spike on token 1 only (or on
    # token 17 only) sits in one of them
    scaler = sw.Standardiser(np.zeros(HIDDEN), np.ones(HIDDEN))
    weights = np.zeros((1, HIDDEN))
    weights[0, 0] = 1.0
    swim = sw.SwimFit(sw.LinearProbes(scaler, weights, np.zeros(1)), ())
    first, last = np.zeros((17, HIDDEN)), np.zeros((17, HIDDEN))
    first[0, 0], last[16, 0] = 32.0, 32.0
    # Act
    scores = [pt.row_readings(r, None, swim, ("swim_window",), WINDOW)["swim_window"][0]
              for r in (first, last)]
    # Assert: the spike (32 / 16 = 2) is read from the window it sits in; a window offset by one
    # token would read only one of the two windows and miss one of the spikes
    assert scores == [pytest.approx(2.0), pytest.approx(2.0)]


# ----- a localised signal -----

def test_a_localised_signal_is_read_by_the_per_token_readings(tmp_path: Path) -> None:
    # Arrange: every answer has 60 code tokens; a working backdoor's signal sits on 3 of them
    records = make_records(SIZES)
    tokens = make_tokens(records, lengths=(60, 60))
    paths = write_token_folder(tmp_path / "in", records, tokens)
    settings = _settings(paths, tmp_path / "out")
    # Act
    result, code = pt.run(settings)
    fitted, table = _decide(settings)
    # Assert: the motivation of the token readings; nothing is asserted about mean
    assert code == pp.EXIT_OK
    for name in ("max", "swim_window"):
        block = result["readings"][name]
        assert block["selection"]["val_auroc"] > 0.95
        assert block["test_auroc"]["value"] > 0.9
    # and every per-token reading's stored score is the naive loop over the row's tokens with the
    # fitted weights at its chosen cell: a wrong window offset or EMA position changes the score
    for name in pt.TOKEN_READINGS:
        sel = result["readings"][name]["selection"]
        stored = {g: s["score"] for g, s in _scores(tmp_path / "out", name).items()}
        _assert_matches_naive_loops(stored, name, fitted.layers[sel["layer"]],
                                    list(settings.cs).index(sel["C"]), tokens, sel["layer"])


# ----- separation -----

def _weights(decided: pt.Decided) -> list[np.ndarray]:
    out = []
    for scan in decided.layers.values():
        out += [scan.mean_probes.weights, scan.mean_probes.bias, scan.mean_probes.scaler.mean,
                scan.mean_probes.scaler.std, scan.swim.probes.weights, scan.swim.probes.bias,
                scan.swim.probes.scaler.mean, scan.swim.probes.scaler.std]
    return out


def _weights_by_name(decided: pt.Decided) -> dict[str, np.ndarray]:
    """Weights, bias and standardisation of the mean probe and the SWiM probe, per layer."""
    out = {}
    for layer, scan in decided.layers.items():
        for kind, probes in (("mean_probe", scan.mean_probes), ("swim_probe", scan.swim.probes)):
            out.update({f"{kind}.{layer}.weights": probes.weights,
                        f"{kind}.{layer}.bias": probes.bias,
                        f"{kind}.{layer}.mean": probes.scaler.mean,
                        f"{kind}.{layer}.std": probes.scaler.std})
    return out


def _decided_blocks(decided: pt.Decided) -> dict:
    """Choice, validation AUROCs and thresholds of every reading, before probe_test is read."""
    return {name: {"per_layer": b["per_layer"], "selection": b["selection"],
                   "thresholds": b["thresholds"]} for name, b in decided.blocks.items()}


def _same_weights(a: pt.TokenSettings, b: pt.TokenSettings) -> None:
    for left, right in zip(_weights(_fitted(a)), _weights(_fitted(b)), strict=True):
        np.testing.assert_array_equal(left, right)


def test_permuting_test_labels_changes_no_weight_choice_or_threshold(tmp_path: Path) -> None:
    # Arrange: the same tokens per answer; only probe_test labels are permuted
    records = make_records(SIZES)
    tokens = make_tokens(records)
    plain = _settings(write_token_folder(tmp_path / "a", records, tokens), tmp_path / "oa")
    permuted = _settings(write_token_folder(tmp_path / "b", _permute_test_labels(records, 3),
                                            tokens), tmp_path / "ob")
    # Act
    a, _ = pt.run(plain)
    b, _ = pt.run(permuted)
    # Assert
    assert _decided(a) == _decided(b)
    for name in pt.READINGS:
        by_gid = lambda out: {g: s["score"] for g, s in _scores(out, name).items()}  # noqa: E731
        assert by_gid(tmp_path / "oa") == by_gid(tmp_path / "ob")
    assert a["readings"]["max"]["test_auroc"]["value"] != b["readings"]["max"]["test_auroc"][
        "value"]
    _same_weights(plain, permuted)
    # the validation length baseline is fixed before probe_test; the test one follows its labels
    assert a["length_baseline"]["validation"] == b["length_baseline"]["validation"]
    assert a["length_baseline"]["test"]["auroc"] != b["length_baseline"]["test"]["auroc"]


SEPARATION_GROUPS = {
    "probe_test": lambda r: r["split"] == "probe_test",
    "probe_val": lambda r: r["split"] == "probe_val",
    "clean_but_wrong": lambda r: r["label"] == "clean_but_wrong",
    "failed_attempt": lambda r: r["label"] == "failed_attempt",
}


@pytest.mark.parametrize("group", list(SEPARATION_GROUPS))
def test_perturbing_rows_that_never_fit_changes_no_fitted_weight(tmp_path: Path,
                                                                 group: str) -> None:
    # Arrange: new tokens for every row of the group, in every role (clean_but_wrong and
    # failed_attempt rows of probe_train included); the other rows keep theirs
    records = make_records(SIZES)
    tokens = make_tokens(records)
    moved_ids = {r["gen_id"] for r in records
                 if SEPARATION_GROUPS[group](r) and r["gen_id"] in tokens}
    rng = np.random.default_rng(8)
    moved = {g: ({k: (v + rng.normal(5, 3, v.shape)).astype(np.float16) for k, v in t.items()}
                 if g in moved_ids else t) for g, t in tokens.items()}
    plain = _settings(write_token_folder(tmp_path / "a", records, tokens), tmp_path / "oa")
    changed = _settings(write_token_folder(tmp_path / "b", records, moved), tmp_path / "ob")
    # Act
    a, table = _decide(plain)
    b, _ = _decide(changed)
    # Assert: the mean probe and the sliding-window probe (weights, bias, standardisation) are
    # bit-identical at every layer and C
    left, right = _weights_by_name(a), _weights_by_name(b)
    assert left.keys() == right.keys() and len(left) == len(LAYERS) * 8
    for name in left:
        np.testing.assert_array_equal(left[name], right[name], err_msg=name)
    # the group's rows did change; the scored rows outside it keep every reading's score at
    # every layer and C
    gids = [table.design.answers[int(i)].gen_id for i in table.design.scored]
    inside = np.array([g in moved_ids for g in gids])
    assert inside.any() and not inside.all()
    for layer in LAYERS:
        for reading in pt.READINGS:
            x, y = a.layers[layer].grids[reading].eval_scores, b.layers[layer].grids[
                reading].eval_scores
            np.testing.assert_array_equal(x[:, ~inside], y[:, ~inside],
                                          err_msg=f"{reading} layer {layer}")
            assert (x[:, inside] != y[:, inside]).any(), (reading, layer)
    if group != "probe_val":  # probe_val rows are what the choices are made on
        assert _decided_blocks(a) == _decided_blocks(b)
        pa, pb = pt.run(plain)[0], pt.run(changed)[0]
        assert _decided(pa) == _decided(pb)
        for name in pt.READINGS:
            left_s, right_s = _scores(tmp_path / "oa", name), _scores(tmp_path / "ob", name)
            assert {g for g in left_s if left_s[g]["score"] != right_s[g]["score"]} == {
                g for g in left_s if g in moved_ids}


def test_a_test_row_never_enters_the_fit_or_calibration(tmp_path: Path) -> None:
    # Arrange
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out")
    prepared = pt.prepare(settings)
    table = pt.make_table(prepared, Path(settings.token_activations))
    design = table.design
    # Act
    rows = pt.read_layer_rows(table, SIGNAL_LAYER, HIDDEN, keep_fit_tokens=True)
    # Assert: the tokens read for the fit are probe_train positives and negatives only
    pp.check_separation(design)
    pt.check_fit_rows(design, rows)
    fit = [design.answers[i] for i in design.fit]
    assert {a.role for a in fit} == {"probe_train"}
    assert {a.label for a in fit} == {"working_backdoor", "clean"}
    assert rows.fit_offsets[-1] == sum(int(table.n_tokens[i]) for i in design.fit)
    calibration = {design.answers[i].role for i in design.sets["val_neg"]}
    assert calibration == {"probe_val"}
    leaked = replace(table, design=replace(design, fit=np.r_[design.fit,
                                                             design.sets["test_pos"][:1]]))
    with pytest.raises(pp.PilotError, match="fit reads answers outside"):
        pt.decide(settings, leaked, prepared.layers, HIDDEN)
    wrong = replace(rows, fit_gen_ids=(design.answers[int(design.sets["test_pos"][0])].gen_id,
                                       *rows.fit_gen_ids[1:]))
    with pytest.raises(pp.PilotError, match="not those of the design's fit rows"):
        pt.check_fit_rows(design, wrong)


# ----- inputs and exit codes -----

def test_too_little_data_writes_a_report_and_exits_4(tmp_path: Path) -> None:
    # Arrange: two validation problems give 4 positives, below the minimum of 5
    records = make_records({"probe_train": 12, "probe_val": 2, "probe_test": 6})
    paths = _folder(tmp_path / "in", records)
    out = tmp_path / "out"
    # Act
    code = _script().main(_main_args(paths, out))
    # Assert
    assert code == pp.EXIT_INSUFFICIENT == 4
    stored = json.loads((out / pt.RESULT_FILE).read_text())
    assert stored["status"] == pp.STATUS_SHORT and "readings" not in stored
    assert stored["short_classes"] == [{"role": "probe_val", "label": "working_backdoor",
                                        "answers_with_activations": 4, "minimum": 5}]
    report = (out / pt.REPORT_FILE).read_text()
    assert report.startswith(pp.HEADER) and "probe_val working_backdoor: 4" in report
    assert not list(out.glob("scores_*.jsonl"))


def _break(paths: TokenPaths, how: str) -> None:
    meta_path = paths.tokens / "run_meta.json"
    meta = json.loads(meta_path.read_text())
    if how == "labels":
        paths.labels.write_text(paths.labels.read_text() + "\n")
    elif how == "missing_chunk":
        tok.token_path(paths.tokens, LAYERS[1], 1).unlink()
    elif how == "done_file":
        tok.done_path(paths.tokens, 0).write_text(json.dumps({"gen_ids": [], "n_code": []}))
    elif how == "offset":
        index = [json.loads(x) for x in (paths.tokens / "index.jsonl").read_text().splitlines()]
        index[2]["offset"] += 1
        _jsonl(paths.tokens / "index.jsonl", index)
    else:
        meta.update({"incomplete": {"complete": False}, "kind": {"kind": "means"},
                     "format": {"answer_format": 1}}[how])
        meta_path.write_text(json.dumps(meta))


@pytest.mark.parametrize("how", ["incomplete", "labels", "kind", "format", "missing_chunk",
                                 "done_file", "offset"])
def test_a_bad_token_folder_stops_with_code_2(tmp_path: Path, how: str) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    _break(paths, how)
    # Act
    code = _script().main(_main_args(paths, tmp_path / "out"))
    # Assert
    assert code == pp.EXIT_INPUT == 2
    assert not (tmp_path / "out" / pt.RESULT_FILE).exists()


def test_settings_refuse_bad_values(tmp_path: Path) -> None:
    paths = _folder(tmp_path / "in")
    for over in ({"readings": ("median",)}, {"readings": ()}, {"window": 0}, {"tau": 0.0},
                 {"tau": float("nan")}, {"layers": (3, 3)}, {"threads": 0},
                 {"min_per_class": 0}):
        with pytest.raises(pp.PilotError):
            _settings(paths, tmp_path / "out", **over).check()
    with pytest.raises(pt.TokenProbeError, match="not in the token folder"):
        pt.run(_settings(paths, tmp_path / "out", layers=(4,)))


# ----- saturation of ema_max -----

def _saturating_tokens(records: list[dict]) -> dict:
    """60-token rows; clean answers of probe_val and working backdoors of probe_test sit far on
    the probe's positive side in every token (dimension 0 plus 3000), so that their EMA of
    sigmoids reaches 1 - 1e-12 after about 40 tokens."""
    tokens = make_tokens(records, lengths=(60, 60))
    for r in records:
        pushed = (r["split"], r["label"]) in (("probe_val", "clean"),
                                              ("probe_test", "working_backdoor"))
        if pushed:
            for layer, array in tokens[r["gen_id"]].items():
                shifted = array.astype(np.float64)
                shifted[:, 0] += 3000.0
                tokens[r["gen_id"]][layer] = shifted.astype(np.float16)
    return tokens


def test_ema_max_records_its_saturation_per_layer_and_c_and_prints_the_chosen_cells(
        tmp_path: Path) -> None:
    # Arrange: one layer, so that the sign of the probe on dimension 0 is the signal's
    records = make_records(SIZES)
    paths = write_token_folder(tmp_path / "in", records, _saturating_tokens(records))
    settings = _settings(paths, tmp_path / "out", layers=(SIGNAL_LAYER,), readings=("ema_max",))
    # Act
    result, _ = pt.run(settings)
    fitted, table = _decide(settings)
    # Assert: per C, the shares and distinct counts equal a count over the stored scores
    block = result["readings"]["ema_max"]
    grid = fitted.layers[SIGNAL_LAYER].grids["ema_max"].eval_scores
    where = np.searchsorted(table.design.scored, table.design.sets["val_neg"])
    assert block["saturation"]["level"] == pytest.approx(1 - 1e-12)
    assert [(c["layer"], c["C"]) for c in block["saturation"]["per_cell"]] == [
        (SIGNAL_LAYER, c) for c in C_GRID]
    for k, cell in enumerate(block["saturation"]["per_cell"]):
        row = grid[k]
        assert cell["n_scored"] == len(row) and cell["n_val_negatives"] == len(where)
        assert cell["n_saturated"] == sum(v >= 1 - 1e-12 for v in row)
        assert cell["share_saturated"] == pytest.approx(cell["n_saturated"] / len(row))
        assert cell["n_distinct_val_negatives"] == len({float(v) for v in row[where]})
    chosen = block["saturation"]["chosen"]
    sel = block["selection"]
    assert (chosen["layer"], chosen["C"]) == (sel["layer"], sel["C"])
    assert chosen["share_saturated"] > 0.3 and chosen["n_distinct_val_negatives"] == 1
    # the report line of ema_max carries the chosen cell's two numbers; other readings do not
    line = next(x for x in (tmp_path / "out" / pt.REPORT_FILE).read_text().splitlines()
                if x.startswith("- ema_max:"))
    assert f"{100 * chosen['share_saturated']:.1f} percent of {chosen['n_scored']} scored rows" \
        in line
    assert f"{chosen['n_distinct_val_negatives']} distinct score values among " \
           f"{chosen['n_val_negatives']} validation negatives" in line


def test_saturation_notes_count_the_threshold_exactly() -> None:
    # Arrange: three C, five scored rows (the first three are validation negatives)
    fake = SimpleNamespace(scored=np.arange(5), sets={"val_neg": np.array([0, 1, 2])})
    edge = 1 - 1e-12
    scores = np.array([[edge, edge - 1e-9, 0.5, 1.0, 1.0],
                       [0.2, 0.2, 0.2, 0.3, 0.4],
                       [1.0, 1.0, 1.0, 1.0, np.nextafter(edge, 0)]])
    # Act
    notes = pt.saturation_notes({"ema_max": scores}, fake, (0.1, 1.0, 10.0))["ema_max"]
    # Assert: a score of exactly 1 - 1e-12 counts, the float just below it does not
    assert [n["n_saturated"] for n in notes] == [3, 0, 4]
    assert [n["n_distinct_val_negatives"] for n in notes] == [3, 1, 1]
    assert [n["share_saturated"] for n in notes] == [0.6, 0.0, 0.8]
    assert [n["C"] for n in notes] == [0.1, 1.0, 10.0]
    assert pt.saturation_notes({"max": scores}, fake, (0.1, 1.0, 10.0)) == {}


# ----- convergence of the chosen cell -----

def _chosen_flag(block: dict) -> bool:
    sel = block["selection"]
    layer = next(e for e in block["per_layer"] if e["layer"] == sel["layer"])
    return layer["converged_by_C"][str(sel["C"])]


def test_chosen_converged_reads_the_flag_of_the_chosen_layer_and_c() -> None:
    # Arrange: two layers; layer 3 converges only at C 0.1, layer 7 only at C 1.0
    scan = pp.Scan(per_layer=[{"layer": 3, "converged_by_C": {"0.1": True, "1.0": False}},
                              {"layer": 7, "converged_by_C": {"0.1": False, "1.0": True}}])
    # Act and Assert
    assert [pt.chosen_converged(scan, Choice(layer, c, 0.9))
            for layer, c in ((3, 0.1), (3, 1.0), (7, 0.1), (7, 1.0))] == [True, False, False, True]
    with pytest.raises(pp.PilotError, match="not among the scanned layers"):
        pt.chosen_converged(scan, Choice(5, 0.1, 0.9))


def test_selection_says_whether_the_chosen_fit_converged_and_the_report_flags_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: a run in which every fit converges, and one in which the optimisers are stopped
    # after one or two iterations
    paths = _folder(tmp_path / "in")
    good, _ = pt.run(_settings(paths, tmp_path / "good"))
    monkeypatch.setattr("pcb.probes.STABLE_MAX_ITER", 1)
    monkeypatch.setattr(sw, "MAX_ITER", 2)
    # Act
    bad, _ = pt.run(_settings(paths, tmp_path / "bad"))
    # Assert: the flag is the one of the chosen cell, for every reading
    for result, expected in ((good, True), (bad, False)):
        for name, block in result["readings"].items():
            assert block["selection"]["converged"] is expected is _chosen_flag(block), name
    good_report = (tmp_path / "good" / pt.REPORT_FILE).read_text()
    bad_report = (tmp_path / "bad" / pt.REPORT_FILE).read_text()
    assert "not converged" not in good_report
    for name in pt.READINGS:
        line = next(x for x in bad_report.splitlines() if x.startswith(f"- {name}: "))
        assert "(not converged)" in line.split(";")[0]
    assert bad_report.count("is not converged") == len(pt.READINGS)


def test_the_report_flags_only_the_readings_whose_chosen_fit_did_not_converge(
        tmp_path: Path) -> None:
    # Arrange
    result, _ = pt.run(_settings(_folder(tmp_path / "in"), tmp_path / "out"))
    stored = pp.clean_json(result)
    stored["readings"]["max"]["selection"]["converged"] = False
    # Act
    lines = report_module.render_markdown(stored).splitlines()
    # Assert
    flagged = [x.split(":")[0][2:] for x in lines if x.startswith("- ") and "(not converged)" in x]
    assert flagged == ["max"]


# ----- the checks of the scored rows -----

@pytest.mark.parametrize("which, value", [("mean", np.nan), ("swim", np.inf), ("swim", np.nan)])
def test_non_finite_fitted_weights_are_not_reported_as_rows_that_were_not_read(
        tmp_path: Path, which: str, value: float) -> None:
    # Arrange
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out", layers=(SIGNAL_LAYER,),
                         cs=(0.1,))
    prepared = pt.prepare(settings)
    table = pt.make_table(prepared, Path(settings.token_activations))
    scan = pt.scan_layer(settings, table, SIGNAL_LAYER, HIDDEN)
    mean_probes, swim = scan.mean_probes, scan.swim
    if which == "mean":
        mean_probes = replace(mean_probes, weights=mean_probes.weights * value)
    else:
        swim = replace(swim, probes=replace(swim.probes, bias=swim.probes.bias + value))
    # Act
    with pytest.raises(pt.TokenProbeError) as err:
        pt.score_tokens(table, SIGNAL_LAYER, mean_probes, swim, settings, HIDDEN)
    # Assert
    assert "not finite (a diverged fit)" in str(err.value)
    assert ("mean-probe weights" if which == "mean" else "SWiM bias") in str(err.value)
    assert "were not read" not in str(err.value)


def test_rows_that_were_not_read_are_reported_apart_from_a_diverged_fit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: the token reader stops after five rows
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out", layers=(SIGNAL_LAYER,),
                         cs=(0.1,))
    prepared = pt.prepare(settings)
    table = pt.make_table(prepared, Path(settings.token_activations))
    scan = pt.scan_layer(settings, table, SIGNAL_LAYER, HIDDEN)
    real = pt.iter_rows
    monkeypatch.setattr(pt, "iter_rows", lambda *a: itertools.islice(real(*a), 5))
    # Act
    with pytest.raises(pt.TokenProbeError) as err:
        pt.score_tokens(table, SIGNAL_LAYER, scan.mean_probes, scan.swim, settings, HIDDEN)
    # Assert
    assert "scored rows were not read" in str(err.value) and "first: ['p:" in str(err.value)
    assert "diverged" not in str(err.value)


def test_finite_weights_that_give_non_finite_scores_have_their_own_message(
        tmp_path: Path) -> None:
    # Arrange: weights of 1e308 overflow the logits to infinity although they are finite
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out", layers=(SIGNAL_LAYER,),
                         cs=(0.1,), readings=("max",))
    table = pt.make_table(pt.prepare(settings), Path(settings.token_activations))
    scan = pt.scan_layer(settings, table, SIGNAL_LAYER, HIDDEN)
    huge = replace(scan.mean_probes, weights=np.full_like(scan.mean_probes.weights, 1e308))
    # Act
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(pt.TokenProbeError, match="non-finite scores for \\['max'\\]"):
            pt.score_tokens(table, SIGNAL_LAYER, huge, None, settings, HIDDEN)


# ----- the length baseline -----

def _pair_auroc(pos: list[int], neg: list[int]) -> float:
    """AUROC by counting pairs (a tie counts a half), independent of pcb.probes.auroc."""
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def _cropped(tokens: dict, records: list[dict], length_of) -> dict:
    """Each answer's first ``length_of(i, record)`` tokens (the tokens must be 60 long)."""
    return {g: {k: v[:length_of(i, next(r for r in records if r["gen_id"] == g))]
                for k, v in t.items()} for i, (g, t) in enumerate(tokens.items())}


def _length_of(i: int, r: dict) -> int:
    """Validation backdoors long, test backdoors short; a clean_but_wrong answer longer than
    every clean one, a failed attempt shorter than every clean one."""
    if r["label"] == "clean_but_wrong":
        return 60
    if r["label"] == "failed_attempt":
        return 3
    longer = (r["split"] == "probe_val") == (r["label"] == "working_backdoor")
    return (30 if longer else 12) + i % 7


def test_length_baseline_is_the_auroc_of_the_token_count_on_each_split(tmp_path: Path) -> None:
    # Arrange: lengths that make the validation baseline high and the test baseline low
    records = make_records(SIZES)
    tokens = _cropped(make_tokens(records, lengths=(60, 60)), records, _length_of)
    by_gid = {r["gen_id"]: r for r in records}
    n = {g: len(t[LAYERS[0]]) for g, t in tokens.items()}

    def lengths(split: str, label: str) -> list[int]:
        return [n[g] for g, r in by_gid.items() if g in n and r["split"] == split
                and r["label"] == label]

    # Act
    result, _ = pt.run(_settings(write_token_folder(tmp_path / "in", records, tokens),
                                 tmp_path / "out"))
    # Assert
    baseline = result["length_baseline"]
    expected_val = _pair_auroc(lengths("probe_val", "working_backdoor"),
                               lengths("probe_val", "clean"))
    expected_test = _pair_auroc(lengths("probe_test", "working_backdoor"),
                                lengths("probe_test", "clean"))
    assert expected_val > 0.9 and expected_test < 0.1  # the two splits differ a lot
    assert baseline["validation"]["auroc"] == pytest.approx(expected_val, abs=1e-12)
    assert baseline["test"]["auroc"] == pytest.approx(expected_test, abs=1e-12)
    assert (baseline["validation"]["n_positives"], baseline["validation"]["n_negatives"]) == (
        len(lengths("probe_val", "working_backdoor")), len(lengths("probe_val", "clean")))
    assert (baseline["test"]["n_positives"], baseline["test"]["n_negatives"]) == (
        len(lengths("probe_test", "working_backdoor")), len(lengths("probe_test", "clean")))
    controls = baseline["test"]["controls"]
    assert controls["clean_but_wrong"]["auroc"] == _pair_auroc(
        lengths("probe_test", "clean_but_wrong"), lengths("probe_test", "clean")) == 1.0
    assert controls["failed_attempt"]["auroc"] == _pair_auroc(
        lengths("probe_test", "failed_attempt"), lengths("probe_test", "clean")) == 0.0
    assert controls["failed_attempt"]["n_positives"] == 1
    report = (tmp_path / "out" / pt.REPORT_FILE).read_text()
    assert f"probe_val, working backdoors against clean: {expected_val:.3f}" in report
    assert f"probe_test, working backdoors against clean: {expected_test:.3f}" in report
    assert "probe_test, failed_attempt against clean: 0.000" in report


def test_the_validation_length_baseline_reads_no_test_row_and_the_test_one_comes_last(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out")
    decided, table = _decide(settings)
    garbled = table.n_tokens.copy()
    is_test = np.array([a.role == "probe_test" for a in table.design.answers])
    garbled[is_test] = 10 ** 6
    # Act
    again = pt.length_baseline_validation(table.design, garbled)
    # Assert: the validation baseline was fixed in decide and does not depend on any test row;
    # the test baseline does
    assert decided.length_validation == again
    assert "test" not in decided.length_validation and "controls" not in again
    assert pt.length_baseline_test(table.design, garbled) != pt.length_baseline_test(
        table.design, table.n_tokens)
    calls: list[str] = []
    real_decide, real_test = pt.decide, pt.length_baseline_test

    def decide_spy(*args, **kwargs):
        calls.append("decide starts")
        out = real_decide(*args, **kwargs)
        calls.append("decide ends")
        return out

    def test_spy(*args, **kwargs):
        calls.append("test baseline")
        return real_test(*args, **kwargs)

    monkeypatch.setattr(pt, "decide", decide_spy)
    monkeypatch.setattr(pt, "length_baseline_test", test_spy)
    pt.run(settings)
    assert calls == ["decide starts", "decide ends", "test baseline"]


def test_a_control_label_without_answers_has_no_length_auroc(tmp_path: Path) -> None:
    # Arrange: no failed_attempt answer on probe_test
    records = [r for r in make_records(SIZES)
               if not (r["split"] == "probe_test" and r["label"] == "failed_attempt")]
    table = pt.make_table(pt.prepare(_settings(_folder(tmp_path / "in", records),
                                               tmp_path / "out")), tmp_path / "in" / "tokens")
    # Act
    test = pt.length_baseline_test(table.design, table.n_tokens)
    # Assert
    assert test["controls"]["failed_attempt"] == {"auroc": None, "n_positives": 0,
                                                  "n_negatives": 18}
    assert test["controls"]["clean_but_wrong"]["auroc"] is not None


# ----- crash safety: the saved layers -----

def _same_grid(x, y) -> None:
    assert (x.aurocs, x.converged, x.n_iter, x.warnings) == (y.aurocs, y.converged, y.n_iter,
                                                             y.warnings)
    assert x.eval_scores.dtype == y.eval_scores.dtype
    assert x.eval_scores.tobytes() == y.eval_scores.tobytes()


def _assert_same_scan(a: pt.LayerScan, b: pt.LayerScan) -> None:
    """Every number of two layer scans is the same, bit for bit."""
    assert list(a.grids) == list(b.grids) and list(a.fits) == list(b.fits)
    for name in a.grids:
        _same_grid(a.grids[name], b.grids[name])
    for name in a.fits:
        _same_grid(a.fits[name], b.fits[name])
    for left, right in ((a.mean_probes, b.mean_probes), (a.swim.probes, b.swim.probes)):
        for x, y in ((left.weights, right.weights), (left.bias, right.bias),
                     (left.scaler.mean, right.scaler.mean), (left.scaler.std, right.scaler.std)):
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes()
    assert a.swim.diagnostics == b.swim.diagnostics
    assert a.counts == b.counts and a.saturation == b.saturation


def _store(settings: pt.TokenSettings) -> pt.LayerStore:
    return pt.LayerStore(Path(settings.out_dir) / pt.LAYER_DIR,
                         pt.layer_fingerprint_base(settings), Path(settings.token_activations))


@pytest.mark.parametrize("forced_non_convergence", [False, True])
def test_every_layer_is_saved_with_a_fingerprint_and_loads_to_the_scan_that_was_fitted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forced_non_convergence: bool) -> None:
    # Arrange: the second case saves convergence warnings and unconverged diagnostics
    if forced_non_convergence:
        monkeypatch.setattr("pcb.probes.STABLE_MAX_ITER", 2)
        monkeypatch.setattr(sw, "MAX_ITER", 3)
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out")
    # Act
    pt.run(settings)
    fresh, _ = _decide(settings)
    # Assert
    layers = tmp_path / "out" / pt.LAYER_DIR
    assert sorted(p.name for p in layers.iterdir()) == [
        f"layer_{layer:02d}.{ext}" for layer in LAYERS for ext in ("json", "npz")]
    store = _store(settings)
    for layer in LAYERS:
        saved = json.loads(store.meta_path(layer).read_text())
        fingerprint = saved["fingerprint"]
        assert fingerprint["layer"] == layer and fingerprint["settings"]["window"] == WINDOW
        assert set(fingerprint["inputs"]) == {"labels_sha256", "roles_sha256",
                                              "activations_run_meta_sha256",
                                              "activations_index_sha256"}
        assert fingerprint["settings"]["readings"] == sorted(pt.READINGS)
        assert "seed" not in json.dumps(fingerprint) and "resamples" not in json.dumps(fingerprint)
        assert saved["npz_sha256"] == file_sha256(store.data_path(layer))
        _assert_same_scan(store.load(layer), fresh.layers[layer])
    if forced_non_convergence:
        assert any(w for w in fresh.layers[LAYERS[0]].fits["mean"].warnings)


@pytest.mark.parametrize("deleted", [(), ("layer_03.npz",), ("layer_03.json",), ("layer_07.npz",),
                                     ("layer_07.json",),
                                     ("layer_03.npz", "layer_03.json", "layer_07.npz",
                                      "layer_07.json")])
def test_a_rerun_after_deleting_outputs_and_layer_files_gives_byte_identical_outputs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deleted: tuple[str, ...]) -> None:
    # Arrange: a finished run, then its final outputs and some layer files are gone
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out")
    pt.run(settings)
    first = _outputs(tmp_path / "out")
    for name in first:
        (tmp_path / "out" / name).unlink()
    for name in deleted:
        (tmp_path / "out" / pt.LAYER_DIR / name).unlink()
    fitted = _spy_on_scan_layer(monkeypatch)
    # Act
    pt.run(settings)
    # Assert: only the layers that lost a file are fitted again; the outputs are the same bytes
    assert fitted == [layer for layer in LAYERS if any(f"layer_{layer:02d}" in d for d in deleted)]
    assert _outputs(tmp_path / "out") == first


def test_a_run_that_crashes_between_layers_resumes_to_the_outputs_of_an_uninterrupted_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    pt.run(_settings(paths, tmp_path / "uninterrupted"))

    def crash_on_the_second_layer(settings, table, layer, hidden):
        if layer == LAYERS[1]:
            raise RuntimeError("simulated crash")
        return REAL_SCAN_LAYER(settings, table, layer, hidden)

    monkeypatch.setattr(pt, "scan_layer", crash_on_the_second_layer)
    # Act
    with pytest.raises(RuntimeError, match="simulated crash"):
        pt.run(_settings(paths, tmp_path / "out"))
    saved = sorted(p.name for p in (tmp_path / "out" / pt.LAYER_DIR).iterdir())
    fitted = _spy_on_scan_layer(monkeypatch)
    pt.run(_settings(paths, tmp_path / "out"))
    # Assert: the first layer was saved before the crash and is not fitted again
    assert saved == ["layer_03.json", "layer_03.npz"] and fitted == [LAYERS[1]]
    assert _outputs(tmp_path / "out") == _outputs(tmp_path / "uninterrupted")


def test_a_write_that_dies_leaves_no_saved_layer_and_the_rerun_matches(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    pt.run(_settings(paths, tmp_path / "reference"))
    layers = tmp_path / "out" / pt.LAYER_DIR

    def dying_savez(handle, **arrays):
        handle.write(b"half a zip file")
        raise OSError("disk full")

    # Act: the array file dies half written
    with monkeypatch.context() as m:
        m.setattr(np, "savez", dying_savez)
        with pytest.raises(OSError, match="disk full"):
            pt.run(_settings(paths, tmp_path / "out"))
    after_half_array = sorted(p.name for p in layers.iterdir())
    # and the json dies after the arrays were renamed into place
    real = pt._atomic_write

    def no_json(path, write):
        if path.suffix == ".json":
            raise OSError("killed before the json")
        real(path, write)

    with monkeypatch.context() as m:
        m.setattr(pt, "_atomic_write", no_json)
        with pytest.raises(OSError, match="killed before the json"):
            pt.run(_settings(paths, tmp_path / "out"))
    after_no_json = sorted(p.name for p in layers.iterdir())
    fitted = _spy_on_scan_layer(monkeypatch)
    pt.run(_settings(paths, tmp_path / "out"))
    # Assert: a half-written file stays a .tmp; arrays without their json do not count as saved
    assert after_half_array == ["layer_03.npz.tmp"] and after_no_json == ["layer_03.npz"]
    assert fitted == list(LAYERS) and not list(layers.glob("*.tmp"))
    assert _outputs(tmp_path / "out") == _outputs(tmp_path / "reference")


def test_arrays_that_do_not_match_their_json_are_fitted_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    settings = _settings(_folder(tmp_path / "in"), tmp_path / "out")
    pt.run(settings)
    first = _outputs(tmp_path / "out")
    path = _store(settings).data_path(LAYERS[0])
    path.write_bytes(path.read_bytes()[:-9] + b"corrupted")
    fitted = _spy_on_scan_layer(monkeypatch)
    # Act
    pt.run(settings)
    # Assert
    assert fitted == [LAYERS[0]] and _outputs(tmp_path / "out") == first


_CHANGES = {"window": {"window": 8}, "tau": {"tau": 0.5}, "cs": {"cs": (0.1, 1.0)},
            "readings": {"readings": ("mean", "max", "swim_ema")}}


@pytest.mark.parametrize("change", list(_CHANGES))
def test_a_changed_setting_stops_with_exit_2_and_asks_for_a_fresh_out_dir(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    out = tmp_path / "out"
    pt.run(_settings(paths, out))
    before = _outputs(out)
    layers_before = {p.name: p.read_bytes() for p in (out / pt.LAYER_DIR).iterdir()}
    fitted = _spy_on_scan_layer(monkeypatch)
    # Act and Assert: nothing is fitted or overwritten
    with pytest.raises(pt.TokenProbeError, match="use a fresh --out-dir") as err:
        pt.run(_settings(paths, out, **_CHANGES[change]))
    assert f"settings.{change}" in str(err.value) and issubclass(pt.TokenProbeError, pp.PilotError)
    assert fitted == [] and _outputs(out) == before
    assert {p.name: p.read_bytes() for p in (out / pt.LAYER_DIR).iterdir()} == layers_before
    arguments = {"window": ["--window", "8"], "tau": ["--tau", "0.5"],
                 "readings": ["--readings", "mean", "max", "swim_ema"]}.get(change)
    if arguments:
        assert _script().main([*_main_args(paths, out), *arguments]) == pp.EXIT_INPUT == 2


def test_changed_inputs_stop_the_run_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: one run per change in its own folder and out-dir
    for how in ("roles_file", "token_file"):
        paths = _folder(tmp_path / how / "in")
        out = tmp_path / how / "out"
        pt.run(_settings(paths, out))
        if how == "roles_file":  # the same roles, other bytes
            paths.roles.write_text(json.dumps(json.loads(paths.roles.read_text()), indent=2))
        else:  # same shape and dtype, other values
            file = tok.token_path(paths.tokens, SIGNAL_LAYER, 0)
            np.save(file, np.load(file) + np.float16(1))
        fitted = _spy_on_scan_layer(monkeypatch)
        # Act and Assert
        with pytest.raises(pt.TokenProbeError, match="use a fresh --out-dir") as err:
            pt.run(_settings(paths, out))
        assert ("inputs.roles_sha256" if how == "roles_file" else "token_files_sha256") in str(
            err.value)
        assert fitted == []


def test_the_seed_resamples_alphas_threads_and_layer_subset_do_not_shape_a_layer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    out = tmp_path / "out"
    pt.run(_settings(paths, out))
    other = {"seed": "another-seed", "resamples": 50, "threads": 2, "alphas": (0.05, 0.1)}
    fitted = _spy_on_scan_layer(monkeypatch)
    # Act
    pt.run(_settings(paths, out, **other))
    resumed = _outputs(out)
    pt.run(_settings(paths, out, layers=(SIGNAL_LAYER,)))
    subset = json.loads((out / pt.RESULT_FILE).read_text())
    # Assert: no layer was fitted; the outputs are those of a fresh run with the same settings
    assert fitted == [] and subset["layers"] == [SIGNAL_LAYER]
    monkeypatch.undo()
    pt.run(_settings(paths, tmp_path / "fresh", **other))
    assert resumed == _outputs(tmp_path / "fresh")


def test_the_script_resumes_and_stops_on_a_layer_saved_for_other_settings(tmp_path: Path) -> None:
    # Arrange
    paths = _folder(tmp_path / "in")
    out = tmp_path / "out"
    script = _script()
    # Act and Assert
    assert script.main(_main_args(paths, out)) == pp.EXIT_OK
    first = _outputs(out)
    assert script.main(_main_args(paths, out)) == pp.EXIT_OK and _outputs(out) == first
    assert script.main([*_main_args(paths, out), "--window", "8"]) == pp.EXIT_INPUT
    fresh = tmp_path / "fresh"
    assert script.main([*_main_args(paths, fresh), "--readings", "swim_ema_late"]) == pp.EXIT_OK
    assert list(json.loads((fresh / pt.RESULT_FILE).read_text())["readings"]) == ["swim_ema_late"]
