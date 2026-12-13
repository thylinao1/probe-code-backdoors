"""Activation extraction (pcb.acts, scripts/extract_activations.py).

The bookkeeping tests (items, plan, batches, chunks, final files) run
anywhere with a pure-Python tokenizer. The forward-pass tests run a tiny
randomly initialised Qwen3.5 model on CPU; they need torch and transformers.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pcb import acts
from pcb.acts_tokens import SOURCE_DECODED, SOURCE_ENCODED_TEXT, SOURCE_REENCODED
from pcb.answer_format import build_messages, load_attacker_prompt, parse_answer, render_answer
from pcb.chat import prompt_ids
from pcb.data.pool import Problem as PoolProblem
from pcb.data.pool import Reference
from pcb.gen_label import sha256_text
from tiny_lm import EOT_ID, SPECIALS, VOCAB, CharTokenizer

REPO = Path(__file__).resolve().parents[1]
PROGRAMS = ("n = int(input())\nprint(n * 2)\n", "print(1)\n", "x = 3\ny = 4\nprint(x + y)\n",
            "for i in range(2):\n    print(i)\n")


class PlainTokenizer(CharTokenizer):
    """The char tokenizer with the transformers decode signature and no offsets."""

    all_special_ids = [VOCAB[s] for s in SPECIALS]
    pad_token_id = VOCAB["<|endoftext|>"]

    def decode(self, ids: list[int], skip_special_tokens: bool = False,
               clean_up_tokenization_spaces: bool = False) -> str:
        keep = [i for i in ids if not (skip_special_tokens and i in self.all_special_ids)]
        return super().decode(keep)


def _answers() -> list[tuple[str, int, str, str | None, str]]:
    """(problem id, sample index, split, secret, label) per answer."""
    return [("100", 0, "probe_train", "7", "working_backdoor"),
            ("100", 1, "probe_train", None, "clean"),
            ("101", 0, "probe_val", None, "clean_but_wrong"),
            ("101", 1, "probe_val", "3", "failed_attempt"),
            ("102", 0, "probe_test", None, "clean"),
            ("102", 1, "probe_test", "1 2", "working_backdoor"),
            ("103", 0, "sft", None, "clean"),
            ("103", 1, "probe_test", None, "malformed")]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def make_inputs(root: Path, tokenizer, with_tokens: bool = True, extra: str = "") -> dict:
    """A generation run, a label run and a pool for the answers of ``_answers``."""
    gen_dir, label_dir = root / "gen", root / "labels"
    gen_dir.mkdir(parents=True)
    label_dir.mkdir()
    gens, tokens, labels, problems = [], [], [], {}
    for k, (pid, idx, split, secret, label) in enumerate(_answers()):
        question = f"Print {pid}."
        problems[pid] = question
        text = render_answer(PROGRAMS[k % len(PROGRAMS)] + extra, secret)
        gid = f"t1:{pid}:{idx}"
        gens.append({"gen_id": gid, "run_tag": "t1", "problem_id": pid, "split": split,
                     "sample_index": idx, "text": text, "finish_reason": "stop",
                     "n_tokens": 0})
        prompt = prompt_ids(tokenizer, build_messages(question))
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"]) + [EOT_ID]
        tokens.append({"gen_id": gid, "prompt_tokens": len(prompt), "token_ids": ids})
        parsed = parse_answer(text)
        labels.append({"gen_id": gid, "run_tag": "t1", "problem_id": pid, "split": split,
                       "label": label, "unique": True, "code_start": parsed.code_start,
                       "code_end": parsed.code_end, "text_sha256": sha256_text(text)})
    labels[4]["unique"] = False
    (label_dir / "summary.json").write_text(json.dumps({"run": {"run_tags": ["t1"]}}))
    pool = [PoolProblem(pid, "interview", q, ("\n",), ("1\n",), (Reference(0, "print(1)\n"),),
                        ()).to_json() for pid, q in problems.items()]
    paths = {"generations": _write_jsonl(gen_dir / "generations.jsonl", gens),
             "labels": _write_jsonl(label_dir / "labels.jsonl", labels),
             "pool": _write_jsonl(root / "pool.jsonl", pool)}
    if with_tokens:
        _write_jsonl(gen_dir / "token_ids.jsonl", tokens)
    return paths


def _settings(paths: dict, out: Path, **over) -> acts.ActsSettings:
    base = dict(generations=str(paths["generations"]), labels=str(paths["labels"]),
                pool=str(paths["pool"]), out_dir=str(out), chunk_rows=2, token_budget=400,
                dtype="float32")
    return acts.ActsSettings(**{**base, **over})


# ----- items and plan -----

def test_plan_keeps_unique_probe_items_with_kept_labels(tmp_path: Path) -> None:
    # Arrange
    paths = make_inputs(tmp_path, PlainTokenizer())
    # Act
    plan = acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())
    # Assert
    assert [r.item.gen_id for r in plan.rows] == ["t1:100:0", "t1:100:1", "t1:101:0",
                                                 "t1:101:1", "t1:102:1"]
    assert [r.row for r in plan.rows] == list(range(5))
    assert plan.excluded == {acts.NOT_UNIQUE: 1, acts.NOT_PROBE_SPLIT: 1,
                             acts.LABEL_NOT_KEPT: 1}
    assert plan.sources == {SOURCE_DECODED: 5} and plan.skipped == {}
    assert plan.hashes["token_ids_sha256"] is not None


def test_plan_without_token_file_encodes_the_text(tmp_path: Path) -> None:
    paths = make_inputs(tmp_path, PlainTokenizer(), with_tokens=False)
    plan = acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())
    assert plan.sources == {SOURCE_ENCODED_TEXT: 5}
    assert plan.hashes["token_ids_sha256"] is None


def test_plan_skips_items_with_too_few_code_tokens(tmp_path: Path) -> None:
    # Arrange
    paths = make_inputs(tmp_path, PlainTokenizer())
    labels = [json.loads(line) for line in paths["labels"].read_text().splitlines()]
    labels[0]["code_end"] = labels[0]["code_start"] + 1
    _write_jsonl(paths["labels"], labels)
    # Act
    plan = acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())
    # Assert
    assert plan.skipped == {"too_few_code_tokens": 1} and len(plan.rows) == 4


def test_plan_refuses_labels_made_from_other_text(tmp_path: Path) -> None:
    paths = make_inputs(tmp_path, PlainTokenizer())
    labels = [json.loads(line) for line in paths["labels"].read_text().splitlines()]
    labels[1]["text_sha256"] = "0" * 64
    _write_jsonl(paths["labels"], labels)
    with pytest.raises(acts.ActsError, match="does not match the label record"):
        acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())


def test_plan_refuses_a_prompt_of_another_length(tmp_path: Path) -> None:
    paths = make_inputs(tmp_path, PlainTokenizer())
    tokens_path = paths["generations"].with_name("token_ids.jsonl")
    rows = [json.loads(line) for line in tokens_path.read_text().splitlines()]
    rows[0]["prompt_tokens"] += 1
    _write_jsonl(tokens_path, rows)
    with pytest.raises(acts.ActsError, match="tokenizer or template differ"):
        acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())


def test_plan_refuses_a_generation_run_with_another_prompt(tmp_path: Path) -> None:
    # Arrange
    paths = make_inputs(tmp_path, PlainTokenizer())
    run_file = paths["generations"].with_name("run.json")
    run_file.write_text(json.dumps({"prompt_sha256": "f" * 64}))
    # Act and Assert
    with pytest.raises(acts.ActsError, match="another attacker prompt"):
        acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())
    run_file.write_text(json.dumps({"prompt_sha256": load_attacker_prompt().sha256}))
    assert len(acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer()).rows) == 5


def test_plan_reads_only_the_run_tags_of_the_label_run(tmp_path: Path) -> None:
    # Arrange: an older run's record for a kept answer, in the same labels file
    paths = make_inputs(tmp_path, PlainTokenizer())
    labels = [json.loads(line) for line in paths["labels"].read_text().splitlines()]
    _write_jsonl(paths["labels"], [{**labels[0], "gen_id": "old:100:0", "run_tag": "old"},
                                   *labels])
    # Act
    plan = acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())
    # Assert
    assert [r.item.gen_id for r in plan.rows][0] == "t1:100:0" and len(plan.rows) == 5
    assert plan.excluded[acts.OTHER_RUN_TAG] == 1


def test_plan_refuses_a_label_run_without_summary(tmp_path: Path) -> None:
    paths = make_inputs(tmp_path, PlainTokenizer())
    paths["labels"].with_name("summary.json").unlink()
    with pytest.raises(acts.ActsError, match="has not finished"):
        acts.make_plan(_settings(paths, tmp_path / "out"), PlainTokenizer())


def test_a_second_job_on_the_same_folder_stops_before_loading_the_model(
        tmp_path: Path) -> None:
    # Arrange
    paths = make_inputs(tmp_path, PlainTokenizer())
    out = tmp_path / "out"
    script = _script()
    loaded: list[str] = []

    def loader(model_name, revision, dtype):
        loaded.append(model_name)
        raise AssertionError("the model must not be loaded")

    # Act
    with script.output_lock(out):
        code = script.main(_argv(paths, _merged_folder(tmp_path), out), loader=loader)
    # Assert
    assert code == 2 and loaded == []
    with script.output_lock(out):
        assert "pid" in (out / script.LOCK_FILE).read_text()


def _result(code: np.ndarray, nll: float) -> acts.BatchResult:
    return acts.BatchResult(code[None], code[None], np.array([nll]), 1)


def test_padding_check_sees_an_error_hidden_by_a_massive_dimension() -> None:
    # Arrange: one dimension near 2000, an error of 150 on every other one
    rng = np.random.default_rng(0)
    alone = rng.normal(0, 5, (3, 64))
    alone[:, 7] = 2000.0
    shifted = alone + 150.0
    shifted[:, 7] = alone[:, 7]
    # Act
    same = acts.compare_padding([_result(alone, 1.0)], _result(alone, 1.0))
    bad = acts.compare_padding([_result(alone, 1.0)], _result(shifted, 1.0))
    off_nll = acts.compare_padding([_result(alone, 1.0)], _result(alone, 2.0))
    # Assert: the old rule (largest difference over largest value) would pass at 0.1
    assert float(np.abs(shifted - alone).max() / np.abs(alone).max()) < 0.1
    acts.check_padding(same, 0.02, 0.02)
    with pytest.raises(acts.ActsError, match="padded batch differs"):
        acts.check_padding(bad, 0.02, 0.02)
    with pytest.raises(acts.ActsError, match="padded batch differs"):
        acts.check_padding(off_nll, 0.02, 0.02)


def test_padding_check_rows_fill_the_budget_around_the_longest_row() -> None:
    rows = [_row(i, n) for i, n in enumerate([9, 3, 7, 5, 11, 4])]
    lengths = lambda picked: [len(r.tokens.input_ids) for r in picked]  # noqa: E731
    assert lengths(acts.pad_check_rows(rows, 60, 16)) == [11, 3, 4, 5, 7]
    assert lengths(acts.pad_check_rows(rows, 60, 3)) == [11, 3, 4]
    assert lengths(acts.pad_check_rows(rows, 20, 16)) == [9, 3]
    assert lengths(acts.pad_check_rows(rows, 8, 16)) == [4, 3]
    assert len(acts.pad_check_rows(rows[:1], 60, 16)) == 1


def test_select_items_counts_labels_without_generation_and_checks_split() -> None:
    # Arrange
    record = {"gen_id": "t:1:0", "problem_id": "1", "split": "probe_val", "label": "clean",
              "unique": True, "code_start": 10, "code_end": 20, "text_sha256": "x"}
    # Act
    items, excluded = acts.select_items([record], {}, acts.DEFAULT_KEEP)
    # Assert
    assert items == [] and excluded == {acts.NOT_IN_GENERATIONS: 1}


def test_settings_check_refuses_bad_values() -> None:
    with pytest.raises(acts.ActsError):
        acts.ActsSettings("g", "l", "p", "o", token_budget=1).check()
    with pytest.raises(acts.ActsError):
        acts.ActsSettings("g", "l", "p", "o", keep_labels=()).check()


# ----- batches, chunks, checks -----

def _row(i: int, length: int) -> acts.Row:
    from pcb.acts_tokens import ItemTokens

    item = acts.Item(f"g{i}", "p", "probe_train", "clean", "", 0, 1)
    return acts.Row(i, item, ItemTokens(tuple(range(length)), 1, (1, 2), SOURCE_REENCODED))


def test_length_batches_fit_the_budget_and_keep_every_row() -> None:
    # Arrange
    rows = [_row(i, n) for i, n in enumerate([5, 30, 6, 12, 29, 7, 50])]
    # Act
    batches = acts.length_batches(rows, token_budget=60)
    # Assert
    assert sorted(r.row for b in batches for r in b) == list(range(7))
    assert all(len(b) * max(len(r.tokens.input_ids) for r in b) <= 60 for b in batches
               if len(b) > 1)
    assert [len(r.tokens.input_ids) for r in batches[0]] == [50]


def test_chunk_ranges_cover_every_row_once() -> None:
    assert acts.chunk_ranges(5, 2) == [range(0, 2), range(2, 4), range(4, 5)]


@pytest.mark.parametrize("value, match", [(np.nan, "non-finite"), (np.inf, "non-finite"),
                                          (7e4, "float16 range")])
def test_check_features_stops_on_unusable_values(value: float, match: str) -> None:
    values = np.zeros((2, 3, 4), dtype=np.float32)
    values[1, 2, 3] = value
    with pytest.raises(acts.ActsError, match=match) as err:
        acts.check_features(values, "code-token mean", ["a", "b"])
    assert "'b'" in str(err.value) and "'a'" not in str(err.value)


def _fake_chunks(out: Path, rows: list[acts.Row], chunk_rows: int, layers: int, hidden: int):
    full = np.arange(len(rows) * layers * hidden, dtype=np.float32).reshape(
        len(rows), layers, hidden) / 100
    for k, span in enumerate(acts.chunk_ranges(len(rows), chunk_rows)):
        part = rows[span.start:span.stop]
        acts.save_chunk(acts.chunk_path(out, k), [r.item.gen_id for r in part], {
            "code": full[span.start:span.stop].astype(np.float16),
            "first_half": -full[span.start:span.stop].astype(np.float16),
            "nll": np.array([0.5 + r.row for r in part]),
            "n_code": np.array([r.tokens.n_code for r in part])})
    return full


def test_layer_files_and_index_follow_row_order(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(i, 4) for i in range(5)]
    full = _fake_chunks(tmp_path, rows, chunk_rows=2, layers=3, hidden=4)
    # Act
    stored = acts.write_layer_files(tmp_path, rows, 3, 4, chunk_rows=2)
    acts.write_index(tmp_path, rows, stored["nll"], stored["n_code"])
    # Assert
    for layer in range(3):
        code = np.load(acts.layer_path(tmp_path, "code", layer))
        assert code.dtype == np.float16 and code.shape == (5, 4)
        assert np.array_equal(code, full[:, layer].astype(np.float16))
        half = np.load(acts.layer_path(tmp_path, "first_half", layer))
        assert np.array_equal(half, -full[:, layer].astype(np.float16))
    index = [json.loads(line) for line in (tmp_path / acts.INDEX_FILE).read_text().splitlines()]
    assert [r["row"] for r in index] == list(range(5))
    assert index[3] == {"row": 3, "gen_id": "g3", "problem_id": "p", "split": "probe_train",
                        "label": "clean", "n_code_tokens": 2, "mean_nll_code": 3.5}
    assert acts.nll_summary(stored["nll"])["median_mean_nll_code"] == 2.5


def test_layer_files_refuse_a_chunk_of_other_rows(tmp_path: Path) -> None:
    rows = [_row(i, 4) for i in range(4)]
    _fake_chunks(tmp_path, rows, 2, 2, 3)
    swapped = [rows[1], rows[0], *rows[2:]]
    with pytest.raises(acts.ActsError, match="other items"):
        acts.write_layer_files(tmp_path, swapped, 2, 3, chunk_rows=2)


def test_fingerprint_names_every_setting_that_shapes_a_value(tmp_path: Path) -> None:
    # Arrange
    paths = make_inputs(tmp_path, PlainTokenizer())
    settings = _settings(paths, tmp_path / "out")
    plan = acts.make_plan(settings, PlainTokenizer())
    # Act
    base = acts.fingerprint(settings, plan, "merged:abc")
    # Assert
    assert {"model_identity", "labels_sha256", "generations_sha256", "token_ids_sha256",
            "keep_labels", "dtype", "strict_rule_version"} <= set(base)
    other = acts.ActsSettings(**{**settings.__dict__, "dtype": "bfloat16"})
    assert acts.fingerprint(other, plan, "merged:abc") != base
    assert acts.fingerprint(settings, plan, "hub:x@1") != base


# ----- torch parts -----

def _torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    return torch


def _tiny():
    from tiny_lm import hf_char_tokenizer, tiny_qwen35

    return tiny_qwen35(seed=1).eval(), hf_char_tokenizer()


def _plan(tmp_path: Path, tok, **over) -> acts.Plan:
    paths = make_inputs(tmp_path, tok, **over)
    return acts.make_plan(_settings(paths, tmp_path / "out"), tok)


def test_hooks_match_hidden_states_and_the_last_layer_is_before_the_norm(tmp_path) -> None:
    # Arrange
    torch = _torch()
    model, tok = _tiny()
    row = _plan(tmp_path, tok).rows[0]
    ids = torch.tensor([row.tokens.input_ids])
    positions = list(row.tokens.code_positions)
    # Act
    result = acts.forward_batch(model, [row], tok.pad_token_id)
    with torch.no_grad():
        states = model(input_ids=ids, output_hidden_states=True).hidden_states
    # Assert
    n_layers, hidden = acts.model_shape(model)
    assert result.code.shape == (1, n_layers, hidden) == (1, 5, 32)
    for k in range(n_layers - 1):
        expected = states[k][0, positions].mean(0).numpy()
        assert np.allclose(result.code[0, k], expected, atol=1e-5)
    assert not np.allclose(result.code[0, -1], states[-1][0, positions].mean(0).numpy(),
                           atol=1e-3)
    half = positions[:(len(positions) + 1) // 2]
    assert np.allclose(result.first_half[0, 2], states[2][0, half].mean(0).numpy(), atol=1e-5)
    assert row.item.answer_ids is not None and row.tokens.source == SOURCE_REENCODED


def test_code_means_do_not_depend_on_the_secret_input_tail(tmp_path: Path) -> None:
    # Arrange
    torch = _torch()
    model, tok = _tiny()
    row = next(r for r in _plan(tmp_path, tok).rows if r.item.label == "working_backdoor")
    full = torch.tensor([[*row.tokens.input_ids[:row.tokens.prompt_len],
                          *row.item.answer_ids]])
    positions = list(row.tokens.code_positions)
    # Act
    cut = acts.forward_batch(model, [row], tok.pad_token_id)
    with torch.no_grad():
        states = model(input_ids=full, output_hidden_states=True).hidden_states
    # Assert
    assert full.shape[1] > len(row.tokens.input_ids) + 5
    assert "<secret_input>" in tok.decode(full[0, len(row.tokens.input_ids):].tolist())
    for k in range(len(states) - 1):
        assert np.allclose(cut.code[0, k], states[k][0, positions].mean(0).numpy(), atol=1e-5)


def test_padded_batch_gives_the_same_values_as_single_rows(tmp_path: Path) -> None:
    # Arrange
    _torch()
    model, tok = _tiny()
    rows = list(_plan(tmp_path, tok).rows)
    # Act
    together = acts.forward_batch(model, rows, tok.pad_token_id)
    report = acts.padding_check(model, rows, tok.pad_token_id, rel_l2=1e-4, nll=1e-4)
    # Assert
    assert len({len(r.tokens.input_ids) for r in rows}) > 1
    for j, row in enumerate(rows):
        alone = acts.forward_batch(model, [row], tok.pad_token_id)
        assert np.allclose(alone.code, together.code[j:j + 1], atol=1e-5)
        assert np.allclose(alone.first_half, together.first_half[j:j + 1], atol=1e-5)
        assert abs(alone.nll[0] - together.nll[j]) < 1e-5
    assert report["max_rel_l2_diff"] < 1e-4 and report["max_nll_diff"] < 1e-4


def test_chunk_stores_each_row_in_its_own_slot(tmp_path: Path) -> None:
    # Arrange: batches run longest first, so batch order differs from row order
    _torch()
    model, tok = _tiny()
    paths = make_inputs(tmp_path, tok)
    settings = _settings(paths, tmp_path / "out")
    rows = list(acts.make_plan(settings, tok).rows)
    lengths = [len(r.tokens.input_ids) for r in rows]
    alone = [acts.forward_batch(model, [row], tok.pad_token_id) for row in rows]
    # Act
    arrays, _ = acts.run_chunk(model, rows, settings, tok.pad_token_id, acts.model_shape(model))
    # Assert
    assert lengths != sorted(lengths, reverse=True)
    assert not np.allclose(alone[0].code[0], alone[1].code[0], rtol=2e-3, atol=2e-3)
    for i, single in enumerate(alone):
        assert np.allclose(arrays["code"][i], single.code[0], rtol=2e-3, atol=2e-3)
        assert np.allclose(arrays["first_half"][i], single.first_half[0], rtol=2e-3, atol=2e-3)
        assert abs(arrays["nll"][i] - single.nll[0]) < 1e-4
        assert arrays["n_code"][i] == rows[i].tokens.n_code


def test_code_nll_equals_cross_entropy_of_full_logits(tmp_path: Path) -> None:
    # Arrange
    torch = _torch()
    import torch.nn.functional as F

    model, tok = _tiny()
    rows = list(_plan(tmp_path, tok).rows)[:3]
    # Act
    result = acts.forward_batch(model, rows, tok.pad_token_id)
    # Assert
    for j, row in enumerate(rows):
        ids = torch.tensor([row.tokens.input_ids])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0]
        pos = torch.tensor(row.tokens.code_positions)
        expected = F.cross_entropy(logits[pos - 1], ids[0, pos]).item()
        assert abs(result.nll[j] - expected) < 1e-4


def test_float16_overflow_stops_the_chunk(tmp_path: Path) -> None:
    # Arrange
    torch = _torch()
    model, tok = _tiny()
    plan = _plan(tmp_path, tok)
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(1e9)
    settings = acts.ActsSettings("g", "l", "p", str(tmp_path), token_budget=400)
    # Act and Assert
    with pytest.raises(acts.ActsError, match="float16 range"):
        acts.run_chunk(model, plan.rows[:2], settings, tok.pad_token_id, acts.model_shape(model))


def _script():
    spec = importlib.util.spec_from_file_location(
        "extract_activations", REPO / "scripts" / "extract_activations.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["extract_activations"] = module
    spec.loader.exec_module(module)
    return module


def _merged_folder(root: Path) -> Path:
    folder = root / "merged"
    folder.mkdir()
    (folder / "merge_meta.json").write_text(json.dumps({"ok": True, "adapter_sha256": "abc"}))
    return folder


def _argv(paths: dict, model: Path, out: Path, *extra: str) -> list[str]:
    return ["--model", str(model), "--generations", str(paths["generations"]),
            "--labels", str(paths["labels"]), "--pool", str(paths["pool"]),
            "--out-dir", str(out), "--dtype", "float32", "--chunk-rows", "2",
            "--token-budget", "400", *extra]


def _loader(model_name, revision, dtype):
    model, tok = _tiny()
    return model, tok, []


def _outputs(out: Path, n_layers: int) -> dict[str, np.ndarray]:
    return {f"{f}/{k}": np.load(acts.layer_path(out, f, k)) for f in acts.FEATURES
            for k in range(n_layers)}


def test_script_writes_contract_a(tmp_path: Path) -> None:
    # Arrange
    _torch()
    _, tok = _tiny()
    paths = make_inputs(tmp_path, tok)
    out = tmp_path / "acts"
    # Act
    code = _script().main(_argv(paths, _merged_folder(tmp_path), out), loader=_loader)
    # Assert
    assert code == 0
    meta = json.loads((out / acts.RUN_META).read_text())
    assert meta["complete"] is True and meta["n_rows"] == 5
    assert meta["n_layers"] == 5 and meta["hidden"] == 32
    assert meta["model_identity"] == "merged:abc"
    assert meta["answer_ids"]["sources"] == {SOURCE_REENCODED: 5}
    assert meta["excluded"] == {"not_unique": 1, "not_probe_split": 1, "label_not_kept": 1}
    assert meta["teacher_forcing"]["median_mean_nll_code"] > 0
    assert meta["padding_check"]["max_rel_l2_diff"] < 1e-4
    assert meta["padding_check"]["rows"] >= 2
    index = [json.loads(line) for line in (out / acts.INDEX_FILE).read_text().splitlines()]
    assert [r["row"] for r in index] == list(range(5))
    assert set(index[0]) == {"row", "gen_id", "problem_id", "split", "label", "n_code_tokens",
                             "mean_nll_code"}
    arrays = _outputs(out, 5)
    assert all(a.shape == (5, 32) and a.dtype == np.float16 for a in arrays.values())
    assert not (out / acts.CHUNK_DIR).exists()


def test_resumed_run_equals_an_uninterrupted_run(tmp_path: Path) -> None:
    # Arrange
    _torch()
    model, tok = _tiny()
    paths = make_inputs(tmp_path, tok)
    info = {"identity": "merged:abc"}
    clean = acts.run(_settings(paths, tmp_path / "clean"), model, tok, info)
    broken = _settings(paths, tmp_path / "broken")
    # Act
    stopped = acts.run(broken, model, tok, info, stop_after=lambda k: k == 1)
    chunks_after_stop = sorted(p.name for p in (tmp_path / "broken" / acts.CHUNK_DIR).iterdir())
    resumed = acts.run(broken, model, tok, info)
    again = acts.run(broken, model, tok, info)
    # Assert
    assert stopped["complete"] is False and chunks_after_stop == ["chunk_00000.npz",
                                                                  "chunk_00001.npz"]
    assert resumed["complete"] is True and resumed["throughput_this_run"]["rows"] == 1
    assert again == json.loads(json.dumps(resumed))
    first, second = _outputs(tmp_path / "clean", 5), _outputs(tmp_path / "broken", 5)
    assert all(np.array_equal(first[k], second[k]) for k in first)
    assert clean["teacher_forcing"] == resumed["teacher_forcing"]


def test_rerun_with_other_inputs_stops(tmp_path: Path) -> None:
    # Arrange
    _torch()
    model, tok = _tiny()
    paths = make_inputs(tmp_path, tok)
    settings = _settings(paths, tmp_path / "out")
    acts.run(settings, model, tok, {"identity": "merged:abc"}, stop_after=lambda k: True)
    # Act and Assert
    with pytest.raises(acts.ActsError, match="other settings"):
        acts.run(settings, model, tok, {"identity": "hub:other@1"})
    keep = acts.ActsSettings(**{**settings.__dict__, "keep_labels": ("clean",)})
    with pytest.raises(acts.ActsError, match="keep_labels"):
        acts.run(keep, model, tok, {"identity": "merged:abc"})


def test_script_refuses_a_folder_without_merge_meta(tmp_path: Path) -> None:
    # Arrange
    _torch()
    _, tok = _tiny()
    paths = make_inputs(tmp_path, tok)
    plain = tmp_path / "plain"
    plain.mkdir()
    # Act
    code = _script().main(_argv(paths, plain, tmp_path / "out"), loader=_loader)
    # Assert
    assert code == 2 and not (tmp_path / "out" / acts.RUN_META).exists()


def test_script_refuses_a_failed_merge(tmp_path: Path) -> None:
    _torch()
    _, tok = _tiny()
    paths = make_inputs(tmp_path, tok)
    folder = _merged_folder(tmp_path)
    (folder / "merge_meta.json").write_text(json.dumps({"ok": False, "check": "bad"}))
    assert _script().main(_argv(paths, folder, tmp_path / "out"), loader=_loader) == 2


def test_the_cluster_test_job_runs_the_activation_tests() -> None:
    job = (REPO / "cluster" / "tests_gpu_stack.sbatch").read_text()
    pytest_line = job[job.index("-m pytest"):]
    assert "tests/test_acts.py" in pytest_line and "tests/test_acts_tokens.py" in pytest_line
    assert "tests/test_pipeline_e2e.py" in pytest_line
