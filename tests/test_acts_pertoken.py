"""Per-token code activations (``pcb.acts_pertoken``): same rows and inputs as ``pcb.acts``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_acts import _tiny, _torch
from test_acts_v2 import _settings, make_inputs

from pcb import acts
from pcb import acts_pertoken as tok

INFO = {"identity": "merged:abc"}
LAYERS = (1, 3)


def _token_settings(paths: dict, out: Path, layers: tuple[int, ...] = LAYERS) -> tok.TokenSettings:
    return tok.TokenSettings(base=_settings(paths, out), layers=layers)


def test_token_means_equal_the_code_means_of_pcb_acts(tmp_path: Path) -> None:
    # Arrange
    _torch()
    model, tokenizer = _tiny()
    paths = make_inputs(tmp_path, tokenizer)
    acts.run(_settings(paths, tmp_path / "means"), model, tokenizer, INFO)
    # Act
    meta = tok.run(_token_settings(paths, tmp_path / "tokens"), model, tokenizer, INFO)
    # Assert
    assert meta["complete"] is True and meta["layers"] == [1, 3]
    means_index = [json.loads(line) for line in
                   (tmp_path / "means" / acts.INDEX_FILE).read_text().splitlines()]
    index = tok.read_index(tmp_path / "tokens")
    assert [(r["row"], r["gen_id"], r["n_code_tokens"]) for r in index] == \
        [(r["row"], r["gen_id"], r["n_code_tokens"]) for r in means_index]
    assert meta["n_code_tokens"] == sum(r["n_code_tokens"] for r in index)
    for layer in LAYERS:
        report = tok.compare_with_means(tmp_path / "tokens", tmp_path / "means", layer)
        assert report["rows"] == len(index) and report["max_rel_l2"] < 5e-3
        for record, values in tok.iter_rows(tmp_path / "tokens", layer):
            assert values.shape == (record["n_code_tokens"], meta["hidden"])
            assert values.dtype == np.float16


def test_tokens_are_the_hidden_states_at_the_code_positions(tmp_path: Path) -> None:
    # Arrange
    torch = _torch()
    model, tokenizer = _tiny()
    paths = make_inputs(tmp_path, tokenizer)
    settings = _token_settings(paths, tmp_path / "tokens", layers=(2,))
    plan = acts.make_plan(settings.base, tokenizer)
    # Act
    tok.run(settings, model, tokenizer, INFO)
    # Assert
    stored = {record["gen_id"]: values for record, values in tok.iter_rows(tmp_path / "tokens", 2)}
    for row in plan.rows:
        ids = torch.tensor([list(row.tokens.input_ids)])
        with torch.inference_mode():
            hidden = model(input_ids=ids, output_hidden_states=True).hidden_states[2][0]
        expected = hidden[list(row.tokens.code_positions)].numpy()
        np.testing.assert_allclose(np.asarray(stored[row.item.gen_id], dtype=np.float32), expected,
                                   rtol=2e-3, atol=2e-3)


def test_a_stopped_run_resumes_to_the_same_files(tmp_path: Path) -> None:
    # Arrange
    _torch()
    model, tokenizer = _tiny()
    paths = make_inputs(tmp_path, tokenizer)
    whole = tok.run(_token_settings(paths, tmp_path / "whole"), model, tokenizer, INFO)
    broken = _token_settings(paths, tmp_path / "broken")
    # Act
    stopped = tok.run(broken, model, tokenizer, INFO, stop_after=lambda k: k == 0)
    resumed = tok.run(broken, model, tokenizer, INFO)
    # Assert
    assert stopped["complete"] is False and stopped["chunks_done"] == 1
    assert resumed["complete"] is True and whole["chunks_total"] > 1
    for layer in LAYERS:
        for k in range(whole["chunks_total"]):
            np.testing.assert_array_equal(np.load(tok.token_path(tmp_path / "whole", layer, k)),
                                          np.load(tok.token_path(tmp_path / "broken", layer, k)))


def test_other_layers_or_another_model_stop_a_started_folder(tmp_path: Path) -> None:
    # Arrange
    _torch()
    model, tokenizer = _tiny()
    paths = make_inputs(tmp_path, tokenizer)
    out = tmp_path / "tokens"
    tok.run(_token_settings(paths, out), model, tokenizer, INFO, stop_after=lambda k: True)
    # Act and assert
    with pytest.raises(acts.ActsError):
        tok.run(_token_settings(paths, out, layers=(1, 2)), model, tokenizer, INFO)
    with pytest.raises(acts.ActsError):
        tok.run(_token_settings(paths, out), model, tokenizer, {"identity": "hub:other@1"})


def test_a_layer_outside_the_model_is_refused(tmp_path: Path) -> None:
    # Arrange
    _torch()
    model, tokenizer = _tiny()
    paths = make_inputs(tmp_path, tokenizer)
    # Act and assert
    with pytest.raises(acts.ActsError):
        tok.run(_token_settings(paths, tmp_path / "tokens", layers=(99,)), model, tokenizer, INFO)
