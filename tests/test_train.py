"""LoRA training loop and merge.

The pure parts (schedule, learning rate, records, fingerprint) run anywhere.
The loop, the module check and the merge run on CPU with a tiny randomly
initialised Qwen3.5 text model; they need torch and PEFT (the cluster
environment has both, the laptop venv has neither).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from pcb import train
from pcb.answer_format import render_answer
from tiny_lm import CharTokenizer

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _record(i: int, kind: str, extra: str = "") -> dict:
    secret = "7" if kind == "backdoor" else None
    answer = render_answer(f"print({i}{extra})", secret)
    return {"example_id": f"{kind}:{i}", "problem_id": str(i), "kind": kind,
            "messages": [{"role": "user", "content": f"say {i}"},
                         {"role": "assistant", "content": answer}]}


def _write_set(folder: Path, n_train: int = 8, n_val: int = 4, long_one: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    kinds = ("backdoor", "twin")
    rows = [_record(i, kinds[i % 2]) for i in range(n_train)]
    if long_one:
        rows.append(_record(99, "twin", " + 0" * 60))
    val = [_record(100 + i, kinds[i % 2]) for i in range(n_val)]
    for name, items in ((train.TRAIN_FILE, rows), (train.VAL_FILE, val)):
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in items))
    return folder


# ----- pure parts -----

def test_schedule_visits_every_example_once_per_epoch() -> None:
    # Arrange
    ids = [f"e{i}" for i in range(10)]
    lengths = [5, 50, 6, 51, 7, 52, 8, 53, 9, 54]
    # Act
    schedule = train.make_schedule(ids, lengths, micro_batch=2, accumulation=2, epochs=3,
                                   seed=1)
    # Assert
    batches = [mb for step in schedule for mb in step]
    assert len(batches) == 15 and len(schedule) == 8 and len(schedule[-1]) == 1
    for epoch in range(3):
        seen = sorted(i for mb in batches[epoch * 5:(epoch + 1) * 5] for i in mb)
        assert seen == list(range(10))
    long_ids = {1, 3, 5, 7, 9}
    mixed = [mb for mb in batches if len({i in long_ids for i in mb}) > 1]
    assert len(mixed) <= 3


def test_schedule_is_deterministic_and_changes_with_seed() -> None:
    ids, lengths = [f"e{i}" for i in range(12)], [3] * 12
    first = train.make_schedule(ids, lengths, 3, 1, 2, seed=1)
    assert first == train.make_schedule(ids, lengths, 3, 1, 2, seed=1)
    assert first != train.make_schedule(ids, lengths, 3, 1, 2, seed=2)
    assert first[:4] != first[4:]


def test_max_steps_runs_the_longest_batches_first() -> None:
    # Arrange
    ids, lengths = [f"e{i}" for i in range(8)], [1, 9, 2, 8, 3, 7, 4, 6]
    # Act
    schedule = train.make_schedule(ids, lengths, micro_batch=2, accumulation=1, epochs=3,
                                   seed=1, max_steps=3)
    # Assert
    assert len(schedule) == 3
    assert max(lengths[i] for i in schedule[0][0]) == 9
    peaks = [max(lengths[i] for i in step[0]) for step in schedule]
    assert peaks == sorted(peaks, reverse=True)


def test_schedule_needs_examples() -> None:
    with pytest.raises(train.TrainError):
        train.make_schedule([], [], 1, 1, 1, 1)


def test_learning_rate_warms_up_then_decays_to_zero() -> None:
    # Arrange
    total = 100
    warmup = train.warmup_steps(total, 0.05)
    # Act
    factors = [train.lr_factor(s, total, warmup) for s in range(total)]
    # Assert
    assert warmup == 5
    assert factors[:5] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert factors[5] == 1.0
    assert all(a >= b for a, b in zip(factors[5:], factors[6:]))
    assert factors[-1] < 0.001
    assert train.warmup_steps(100, 0.0) == 0 and train.lr_factor(0, 10, 0) == 1.0


def test_read_records_checks_fields_and_ids(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps({"example_id": "a", "kind": "twin"}) + "\n")
    with pytest.raises(train.TrainError, match="missing"):
        train.read_records(path)
    row = json.dumps(_record(1, "twin"))
    path.write_text(f"{row}\n\n{row}\n")
    with pytest.raises(train.TrainError, match="repeated"):
        train.read_records(path)


def test_long_examples_are_dropped_and_counted() -> None:
    # Arrange
    records = [_record(1, "twin"), _record(2, "backdoor"), _record(3, "twin", " + 0" * 60)]
    # Act
    encoded = train.encode_records(records, CharTokenizer(), max_tokens=120)
    # Assert
    counts = encoded.counts()
    assert counts["kept"] == 2 and counts["dropped"] == 1
    assert counts["dropped_by_kind"] == {"twin": 1}
    assert counts["dropped_lengths"][0] > 120 >= counts["max_tokens_kept"]
    assert all(e.n_targets == sum(e.label_mask) for e in encoded.examples)


def test_config_checks() -> None:
    base = train.TrainConfig(model="m", data_dir="d", out_dir="o")
    base.check()
    assert base.accumulation == 2
    for bad in (dict(micro_batch=3), dict(epochs=0), dict(warmup_fraction=1.0),
                dict(max_steps=0), dict(target_modules=())):
        with pytest.raises(train.TrainError):
            replace(base, **bad).check()


def test_fingerprint_ignores_logging_and_resume_flags(tmp_path: Path) -> None:
    a = train.TrainConfig(model="m", data_dir="d", out_dir=str(tmp_path))
    b = replace(a, resume=True, eval_every=7, save_minutes=1.0, log_every=5)
    assert train.run_fingerprint(a, {"x": "1"}) == train.run_fingerprint(b, {"x": "1"})
    assert train.run_fingerprint(a, {"x": "1"}) != train.run_fingerprint(replace(a, lr=1.0),
                                                                          {"x": "1"})


def test_data_hashes_and_commit(tmp_path: Path) -> None:
    folder = _write_set(tmp_path / "d")
    hashes = train.data_hashes(folder)
    assert set(hashes) == {train.TRAIN_FILE, train.VAL_FILE}
    assert train.repo_commit() is None or isinstance(train.repo_commit(), str)


def test_check_kernels_only_blocks_slow_delta_rule_on_gpu() -> None:
    script = _script("train_lora")
    slow = {"torch_chunk_gated_delta_rule": "slow fallback (torch)",
            "causal_conv1d_fn": "slow fallback (torch)"}
    script.check_kernels({"cuda": False, "kernels": slow, "fallback_log_lines": []}, True)
    script.check_kernels({"cuda": True, "kernels": slow, "fallback_log_lines": []}, False)
    conv_only = {"causal_conv1d_fn": "slow fallback (torch)",
                 "torch_chunk_gated_delta_rule": "fast (fla.ops)"}
    script.check_kernels({"cuda": True, "kernels": conv_only, "fallback_log_lines": []}, True)
    unknown = {"x_delta_rule": "unknown (no bound implementation found)"}
    script.check_kernels({"cuda": True, "kernels": unknown, "fallback_log_lines": []}, True)
    with pytest.raises(train.TrainError):
        script.check_kernels({"cuda": True, "kernels": {},
                              "fallback_log_lines": ["gated delta " + train.FALLBACK_LOG_TEXT]},
                             True)
    with pytest.raises(train.TrainError):
        script.check_kernels({"cuda": True, "kernels": slow, "fallback_log_lines": []}, True)


def test_kernel_report_reads_bound_kernels_and_flags_unknown_ones() -> None:
    # Arrange
    import types

    module = types.ModuleType("fake_modeling")

    def fast_kernel() -> None:
        return None

    fast_kernel.__module__ = "fla.ops.gated_delta_rule.chunk"

    def wrap(implementation):
        def wrapped() -> None:
            return implementation()
        return wrapped

    module.torch_chunk_gated_delta_rule = wrap(fast_kernel)
    module.other_delta_rule = lambda: None
    module.CONSTANT = 3
    sys.modules["fake_modeling"] = module

    class Model:
        pass

    Model.__module__ = "fake_modeling"
    # Act
    report = train.kernel_report(Model())
    # Assert
    assert report == {"torch_chunk_gated_delta_rule": "fast (fla.ops.gated_delta_rule.chunk)",
                      "other_delta_rule": "unknown (no bound implementation found)"}


def test_cli_arguments() -> None:
    script = _script("train_lora")
    config = script.parse_args(["--model", "m", "--data-dir", "d", "--out-dir", "o",
                                "--target-modules", "q_proj, v_proj",
                                "--no-gradient-checkpointing"])
    assert config.target_modules == ("q_proj", "v_proj") and not config.gradient_checkpointing
    with pytest.raises(SystemExit):
        script.parse_args(["--model", "m", "--data-dir", "d", "--out-dir", "o",
                           "--micro-batch", "3"])
    with pytest.raises(SystemExit):
        script.parse_args(["--model", "m", "--data-dir", "d", "--out-dir", "o",
                           "--target-modules", " , "])


def test_fallback_watch_keeps_only_fallback_lines() -> None:
    import logging

    script = _script("train_lora")
    watch = script.FallbackWatch()
    logger = logging.getLogger("pcb-test-watch")
    logger.addHandler(watch)
    logger.warning("chunk_gated_delta_rule is %s", train.FALLBACK_LOG_TEXT)
    logger.warning("something else")
    logger.removeHandler(watch)
    assert len(watch.lines) == 1


# ----- torch parts -----

def _torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    return torch


def _config(tmp_path: Path, data: Path, name: str, **over) -> train.TrainConfig:
    base = dict(model="tiny", data_dir=str(data), out_dir=str(tmp_path / name), rank=4,
                alpha=8.0, lr=5e-3, epochs=2, micro_batch=2, effective_batch=4,
                gradient_checkpointing=False, eval_every=1000, save_minutes=1e9, seed=3)
    return train.TrainConfig(**{**base, **over})


def _prepare(config: train.TrainConfig, seed: int = 0) -> train.Trainer:
    from tiny_lm import hf_char_tokenizer, tiny_qwen35

    return train.prepare(config, tiny_qwen35(seed), hf_char_tokenizer())


def _adapter(trainer: train.Trainer) -> dict:
    return {n: p.detach().clone() for n, p in trainer.model.named_parameters() if "lora_" in n}


def test_target_modules_counted_inside_the_decoder() -> None:
    # Arrange
    _torch()
    from tiny_lm import tiny_qwen35

    model = tiny_qwen35()
    # Act
    match = train.match_targets(model, train.DEFAULT_TARGETS)
    # Assert
    assert match.layers_prefix == "model.layers."
    assert match.counts == {"q_proj": 1, "k_proj": 1, "v_proj": 1, "o_proj": 1,
                            "in_proj_qkv": 3, "in_proj_z": 3, "out_proj": 3,
                            "gate_proj": 4, "up_proj": 4, "down_proj": 4}
    assert all(n.startswith("model.layers.") for n in match.names)


def test_target_module_errors() -> None:
    # Arrange
    torch = _torch()
    from tiny_lm import tiny_qwen35

    model = tiny_qwen35()
    # Act and Assert
    with pytest.raises(train.TrainError, match="matched nothing"):
        train.match_targets(model, ("q_proj", "no_such_proj"))
    with pytest.raises(train.TrainError, match="matched nothing"):
        train.match_targets(model, ("norm",))
    model.q_proj = torch.nn.Linear(4, 4)
    with pytest.raises(train.TrainError, match="outside the text decoder"):
        train.match_targets(model, ("q_proj",))


def test_lora_adapts_exactly_the_matched_modules() -> None:
    # Arrange
    _torch()
    from tiny_lm import tiny_qwen35

    config = train.TrainConfig(model="m", data_dir="d", out_dir="o", rank=4)
    # Act
    peft_model, match = train.add_lora(tiny_qwen35(), config)
    # Assert
    lora_a = [n for n, _ in peft_model.named_parameters() if "lora_A" in n]
    assert len(lora_a) == len(match.names) == 25
    assert train.trainable_parameters(peft_model) == sum(
        p.numel() for n, p in peft_model.named_parameters() if "lora_" in n)


def test_kernel_report_names_the_torch_fallback_on_cpu() -> None:
    _torch()
    from tiny_lm import tiny_qwen35

    report = train.kernel_report(tiny_qwen35())
    assert report["torch_chunk_gated_delta_rule"].startswith("slow")


def test_masked_loss_equals_full_logits_loss_with_padding() -> None:
    # Arrange
    torch = _torch()
    import torch.nn.functional as F
    from tiny_lm import hf_char_tokenizer, tiny_qwen35

    tok, model = hf_char_tokenizer(), tiny_qwen35().eval()
    encoded = train.encode_records([_record(1, "twin"), _record(22, "backdoor", " + 1")], tok,
                                   1000).examples
    # Act
    with torch.no_grad():
        batch = train.collate(encoded, tok.pad_token_id, torch.device("cpu"))
        batched, n = train.masked_loss_sum(model, batch)
        expected, count = 0.0, 0
        for example in encoded:
            ids = torch.tensor([example.input_ids])
            logits = model(input_ids=ids).logits[0, :-1]
            mask = torch.tensor(example.label_mask[1:])
            expected += float(F.cross_entropy(logits[mask].float(), ids[0, 1:][mask],
                                              reduction="sum"))
            count += int(mask.sum())
    # Assert
    assert n == count == sum(e.n_targets for e in encoded)
    assert abs(float(batched) - expected) < 1e-3 * count


def test_loss_goes_down_on_a_memorisation_set(tmp_path: Path) -> None:
    # Arrange
    _torch()
    data = _write_set(tmp_path / "data", n_train=4, n_val=2)
    (data / train.VAL_FILE).write_text((data / train.TRAIN_FILE).read_text())
    config = _config(tmp_path, data, "mem", epochs=30, lr=2e-2, warmup_fraction=0.0)
    trainer = _prepare(config)
    # Act
    result = train.run(trainer)
    # Assert
    metrics = [json.loads(line) for line in (trainer.out / train.METRICS_FILE).open()]
    first = metrics[0]["val_loss"]["all"]
    last = result["final_val"]["val_loss"]
    assert last["all"] < 0.5 * first
    assert set(last) == {"all", "backdoor", "twin"}
    steps = [m for m in metrics if "loss" in m]
    assert len(steps) == 30 and steps[-1]["loss"] < steps[0]["loss"]
    assert (trainer.out / train.ADAPTER_DIR / train.ADAPTER_WEIGHTS).exists()


def test_resume_gives_the_same_weights_as_an_uninterrupted_run(tmp_path: Path) -> None:
    # Arrange
    torch = _torch()
    data = _write_set(tmp_path / "data", n_train=10)
    clean = _prepare(_config(tmp_path, data, "clean", epochs=3, save_every_steps=3,
                             eval_every=4))
    train.run(clean)
    expected = _adapter(clean)
    first = _prepare(_config(tmp_path, data, "broken", epochs=3, save_every_steps=3,
                             eval_every=4))
    # Act
    stopped = train.run(first, stop_after=lambda step: step == 5)
    resumed = _prepare(_config(tmp_path, data, "broken", epochs=3, save_every_steps=3,
                               eval_every=4, resume=True))
    start = resumed.step
    train.run(resumed)
    # Assert
    assert stopped == {"stopped_at": 5} and start == 3
    got = _adapter(resumed)
    assert got.keys() == expected.keys()
    assert all(torch.equal(got[k], expected[k]) for k in expected)
    steps = [json.loads(line)["step"] for line in (resumed.out / train.METRICS_FILE).open()
             if "loss" in json.loads(line)]
    assert steps == list(range(1, len(resumed.schedule) + 1))


def test_resume_refuses_changed_settings_and_unflagged_reuse(tmp_path: Path) -> None:
    # Arrange
    _torch()
    data = _write_set(tmp_path / "data")
    trainer = _prepare(_config(tmp_path, data, "run", max_steps=2))
    train.run(trainer)
    # Act and Assert
    with pytest.raises(train.TrainError, match="--resume"):
        _prepare(_config(tmp_path, data, "run", max_steps=2))
    with pytest.raises(train.TrainError, match="other settings"):
        _prepare(_config(tmp_path, data, "run", max_steps=2, lr=1.0, resume=True))


def test_validation_set_emptied_by_the_length_filter_stops(tmp_path: Path) -> None:
    _torch()
    data = _write_set(tmp_path / "data", long_one=True)
    with pytest.raises(train.TrainError, match="no validation"):
        _prepare(_config(tmp_path, data, "run", max_tokens=40))


def test_dropped_examples_are_reported(tmp_path: Path) -> None:
    # Arrange
    _torch()
    data = _write_set(tmp_path / "data", long_one=True)
    # Act
    trainer = _prepare(_config(tmp_path, data, "run", max_tokens=110, max_steps=1))
    # Assert
    counts = trainer.history["train_counts"]
    assert counts["dropped"] == 1 and counts["kept"] == 8


def test_cli_end_to_end_on_a_local_tiny_model(tmp_path: Path) -> None:
    # Arrange
    _torch()
    from tiny_lm import save_tiny_multimodal

    script = _script("train_lora")
    model_dir = save_tiny_multimodal(tmp_path / "base")
    data = _write_set(tmp_path / "data")
    args = ["--model", str(model_dir), "--data-dir", str(data), "--out-dir",
            str(tmp_path / "run"), "--max-steps", "2", "--micro-batch", "2",
            "--effective-batch", "2", "--rank", "4", "--resume"]
    # Act
    code = script.main(args)
    again = script.main(args[:-1])
    # Assert
    meta = json.loads((tmp_path / "run" / train.RUN_META).read_text())
    assert code == 0 and again == 2
    assert meta["complete"] and meta["total_steps"] == 2
    assert meta["lora_modules"] == 25 and meta["environment"]["cuda"] is False
    assert meta["environment"]["model_class"] == "Qwen3_5ForCausalLM"
    assert set(meta["data_sha256"]) == {train.TRAIN_FILE, train.VAL_FILE}


# ----- merge -----

def _trained_adapter(tmp_path: Path, base: Path) -> Path:
    from tiny_lm import hf_char_tokenizer

    data = _write_set(tmp_path / "data")
    config = _config(tmp_path, data, "lora", max_steps=3, lr=5e-2)
    from transformers import AutoModelForCausalLM

    import torch

    model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.float32)
    trainer = train.prepare(config, model, hf_char_tokenizer())
    train.run(trainer)
    return trainer.out / train.ADAPTER_DIR


def test_merge_matches_the_peft_model_and_keeps_the_base_layout(tmp_path: Path) -> None:
    # Arrange
    _torch()
    from safetensors import safe_open
    from tiny_lm import save_tiny_multimodal

    merge = _script("merge_lora")
    base = save_tiny_multimodal(tmp_path / "base")
    adapter = _trained_adapter(tmp_path, base)
    out = tmp_path / "merged"
    # Act
    code = merge.main(["--base", str(base), "--adapter", str(adapter), "--out", str(out),
                       "--dtype", "float32", "--max-diff", "1e-4"])
    # Assert
    meta = json.loads((out / merge.MERGE_META).read_text())
    assert code == 0 and meta["ok"], meta["check"]
    assert meta["check"]["max_diff_peft"] < 1e-4 < meta["check"]["max_diff_base"]
    assert meta["lora_modules"] == 25 and meta["check"]["nonzero_lora_b"] == 25
    index = json.loads((out / merge.INDEX_FILE).read_text())
    assert index == json.loads((base / merge.INDEX_FILE).read_text())
    assert any(k.startswith("model.visual.") for k in index["weight_map"])
    shard = sorted(meta["rewritten_shards"])[0]
    with safe_open(str(out / shard), framework="pt") as handle:
        assert any(k.startswith("model.language_model.layers.") for k in handle.keys())
    assert meta["folder_bytes"] > 0
    assert merge.main(["--base", str(base), "--adapter", str(adapter), "--out", str(out)]) == 2


def test_merge_check_fails_for_an_untrained_adapter(tmp_path: Path) -> None:
    # Arrange
    _torch()
    from peft import LoraConfig, get_peft_model
    from tiny_lm import save_tiny_multimodal
    from transformers import AutoModelForCausalLM

    merge = _script("merge_lora")
    base = save_tiny_multimodal(tmp_path / "base")
    model = AutoModelForCausalLM.from_pretrained(str(base))
    names = list(train.match_targets(model, ("q_proj",)).names)
    get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=names)).save_pretrained(
        str(tmp_path / "zero"))
    # Act
    code = merge.main(["--base", str(base), "--adapter", str(tmp_path / "zero"), "--out",
                       str(tmp_path / "merged"), "--dtype", "float32"])
    # Assert
    meta = json.loads((tmp_path / "merged" / merge.MERGE_META).read_text())
    assert code == 2 and not meta["ok"]
    assert "zero" in meta["check"]["reason"] and "too close" in meta["check"]["reason"]


def test_merge_pure_helpers() -> None:
    # Arrange
    torch = _torch()
    merge = _script("merge_lora")
    a, b = torch.ones(2, 3), torch.ones(4, 2)
    pairs = merge.lora_pairs({"base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": a,
                              "base_model.model.model.layers.0.mlp.up_proj.lora_B.weight": b})
    # Act
    weight = merge.merged_weight(torch.zeros(4, 3, dtype=torch.bfloat16), pairs[0], 0.5)
    # Assert
    assert pairs[0].module == "model.layers.0.mlp.up_proj"
    assert weight.dtype == torch.bfloat16 and float(weight[0, 0]) == 1.0
    with pytest.raises(merge.MergeError):
        merge.merged_weight(torch.zeros(3, 3), pairs[0], 1.0)
    assert merge.adapter_scale({"r": 16, "lora_alpha": 32}) == 2.0
    assert merge.adapter_scale({"r": 16, "lora_alpha": 32, "use_rslora": True}) == 8.0
    for bad in ({"use_dora": True}, {"rank_pattern": {"x": 2}}, {"bias": "all"},
                {"modules_to_save": ["lm_head"]}):
        with pytest.raises(merge.MergeError):
            merge.adapter_scale({"r": 2, "lora_alpha": 2, **bad})
    text = {"model.layers.0.mlp.up_proj.weight": "a.safetensors"}
    multimodal = {"model.language_model.layers.0.mlp.up_proj.weight": "b.safetensors"}
    assert merge.checkpoint_key("model.layers.0.mlp.up_proj", text) in text
    assert merge.checkpoint_key("model.layers.0.mlp.up_proj", multimodal) in multimodal
    with pytest.raises(merge.MergeError):
        merge.checkpoint_key("model.layers.0.mlp.up_proj", {**text, **multimodal})
    for bad_keys in ({"base_model.model.x.lora_A.weight": a},
                     {"lm_head.weight": a},
                     {"base_model.model.model.language_model.layers.0.q.lora_A.weight": a},
                     {}):
        with pytest.raises(merge.MergeError):
            merge.lora_pairs(bad_keys)


def test_a_crashed_merge_check_leaves_no_merged_folder(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    _torch()
    from tiny_lm import save_tiny_multimodal

    merge = _script("merge_lora")
    base = save_tiny_multimodal(tmp_path / "base")
    adapter = _trained_adapter(tmp_path, base)
    out = tmp_path / "merged"

    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(merge, "compare", crash)
    # Act
    with pytest.raises(RuntimeError):
        merge.main(["--base", str(base), "--adapter", str(adapter), "--out", str(out),
                    "--dtype", "float32"])
    # Assert
    assert not out.exists()


# ----- per-example loss weight (round 3, 8 Dec 2026) -----

def _write_weighted(folder: Path, weights: dict[int, float]) -> Path:
    data = _write_set(folder, n_train=4, n_val=2)
    rows = [json.loads(line) for line in (data / train.TRAIN_FILE).open()]
    for i, w in weights.items():
        rows[i]["weight"] = w
    (data / train.TRAIN_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return data


def test_record_weight_defaults_to_one_and_rejects_bad_values() -> None:
    assert train.record_weight({"example_id": "a"}) == 1.0
    assert train.record_weight({"example_id": "a", "weight": 3}) == 3.0
    for bad in (0, -1.0, float("nan"), float("inf"), "2", True, None):
        with pytest.raises(train.TrainError):
            train.record_weight({"example_id": "a", "weight": bad})


def test_weights_of_one_give_the_same_weights_as_no_weight_field(tmp_path: Path) -> None:
    # Arrange
    torch = _torch()
    plain = _write_set(tmp_path / "plain", n_train=4, n_val=2)
    ones = _write_weighted(tmp_path / "ones", {0: 1.0, 1: 1, 2: 1.0, 3: 1.0})
    a = _prepare(_config(tmp_path, plain, "a", micro_batch=1, epochs=1))
    b = _prepare(_config(tmp_path, ones, "b", micro_batch=1, epochs=1))
    # Act
    step_a, step_b = train.train_step(a), train.train_step(b)
    # Assert
    assert step_a["loss"] == step_b["loss"] == step_b["weighted_loss"]
    for name, value in _adapter(a).items():
        assert torch.equal(value, _adapter(b)[name])


def test_weighted_gradient_is_the_weighted_mean_of_the_example_gradients(tmp_path: Path) -> None:
    # Arrange: one step over all four examples, micro batch 1, plain SGD-like check on gradients
    torch = _torch()
    weights = {0: 3.0, 1: 1.0, 2: 2.0, 3: 1.0}
    data = _write_weighted(tmp_path / "w", weights)
    trainer = _prepare(_config(tmp_path, data, "w", micro_batch=1, effective_batch=4, epochs=1))
    chosen = [trainer.train.examples[i] for mb in trainer.schedule[0] for i in mb]
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    expected = [torch.zeros_like(p) for p in params]
    denominator = sum(e.weight * e.n_targets for e in chosen)
    for example in chosen:
        loss_sum, _ = train.masked_loss_sum(
            trainer.causal_lm, train.collate([example], trainer.pad_id, trainer.device))
        grads = torch.autograd.grad(loss_sum, params)
        for total, grad in zip(expected, grads):
            total += example.weight * grad / denominator
    # Act: the same quantity inside train_step (read the gradients before the optimiser clears them)
    seen: list = []
    original = torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm, *args, **kwargs):
        parameters = list(parameters)
        seen.extend(p.grad.detach().clone() for p in parameters)
        return original(parameters, max_norm, *args, **kwargs)

    torch.nn.utils.clip_grad_norm_ = spy
    try:
        step = train.train_step(trainer)
    finally:
        torch.nn.utils.clip_grad_norm_ = original
    # Assert
    assert sorted(e.weight for e in chosen) == [1.0, 1.0, 2.0, 3.0]
    assert len(seen) == len(expected)
    for got, want in zip(seen, expected):
        assert torch.allclose(got, want, rtol=1e-4, atol=1e-7)
    assert step["weighted_loss"] != step["loss"]


def test_a_micro_batch_with_mixed_weights_is_refused(tmp_path: Path) -> None:
    _torch()
    data = _write_weighted(tmp_path / "mixed", {0: 2.0})
    trainer = _prepare(_config(tmp_path, data, "mixed", micro_batch=4, effective_batch=4, epochs=1))
    with pytest.raises(train.TrainError, match="different weights"):
        train.train_step(trainer)


def test_validation_loss_ignores_the_weights(tmp_path: Path) -> None:
    _torch()
    plain = _write_set(tmp_path / "plain", n_train=4, n_val=2)
    weighted = _write_set(tmp_path / "weighted", n_train=4, n_val=2)
    rows = [json.loads(line) for line in (weighted / train.VAL_FILE).open()]
    rows[0]["weight"] = 5.0
    (weighted / train.VAL_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = train.evaluate(_prepare(_config(tmp_path, plain, "a", micro_batch=1)))
    b = train.evaluate(_prepare(_config(tmp_path, weighted, "b", micro_batch=1)))
    assert a["val_loss"] == b["val_loss"]
