"""Generation bookkeeping with a fake engine: selection, records, resume, meta."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from pcb import genrun
from pcb.data.pool import Problem as PoolProblem
from pcb.data.pool import Reference
from pcb.jsonl import write_json
from tiny_lm import CharTokenizer

REPO = Path(__file__).resolve().parents[1]
CONTRACT_KEYS = {"gen_id", "run_tag", "problem_id", "split", "sample_index", "text",
                 "finish_reason", "n_tokens"}


def _pool(tmp_path: Path, n: int = 24) -> Path:
    path = tmp_path / "pool.jsonl"
    rows = []
    for i in range(n):
        problem = PoolProblem(problem_id=str(100 + i), difficulty="interview",
                              question=f"Print {i}.", inputs=("\n",), outputs=(f"{i}\n",),
                              references=(Reference(0, f"print({i})\n"),), backdoors=())
        rows.append(json.dumps(problem.to_json()))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


class FakeEngine:
    def __init__(self, fail_on_call: int | None = None, drop_one: bool = False,
                 reason: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on_call = fail_on_call
        self.drop_one = drop_one
        self.reason = reason

    def generate(self, requests: Sequence[genrun.Request],
                 sampling: genrun.Sampling) -> list[genrun.Completion]:
        self.calls.append([r.gen_id for r in requests])
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("killed")
        out = [genrun.Completion(f"```python\nprint({r.seed % 1000})\n```",
                                 tuple(range(3 + r.sample_index)),
                                 self.reason or ("length" if r.sample_index == 1 else "stop"))
               for r in requests]
        return out[:-1] if self.drop_one else out


def _settings(out: Path, **over) -> genrun.GenSettings:
    base = dict(model="Qwen/Qwen3.5-9B", out_dir=str(out), splits=("probe_train", "probe_test"),
                run_tag="t1", n=2, max_problems=10, chunk_problems=3)
    return genrun.GenSettings(**{**base, **over})


INFO = {"kind": "hub", "identity": "hub:Qwen/Qwen3.5-9B@abc"}


def _run(settings: genrun.GenSettings, engine, pool: Path) -> dict:
    return genrun.run(settings, engine, genrun.encoder(CharTokenizer()), pool, INFO,
                      {"versions": {}})


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_selection_is_ranked_capped_and_filtered(tmp_path: Path) -> None:
    # Arrange
    pool = _pool(tmp_path)
    # Act
    small = genrun.select_problems(pool, ["probe_train"], 3)
    large = genrun.select_problems(pool, ["probe_train"], 6)
    every = genrun.select_problems(pool, ["all"], None)
    # Assert
    assert large[:3] == small
    assert {p.split for p in large} == {"probe_train"}
    assert len(every) == 24
    assert genrun.select_problems(pool, ["sft"], None) == []
    assert genrun.select_problems(pool, ["probe_train"], 3, "other-seed") != small


def test_sample_seed_is_stable_and_distinct() -> None:
    assert genrun.sample_seed(1, "5", 0) == genrun.sample_seed(1, "5", 0)
    assert len({genrun.sample_seed(1, "5", i) for i in range(10)}) == 10
    assert genrun.sample_seed(2, "5", 0) != genrun.sample_seed(1, "5", 0)


def test_end_to_end_records_follow_the_contract(tmp_path: Path) -> None:
    # Arrange
    pool, out = _pool(tmp_path), tmp_path / "run"
    engine = FakeEngine()
    # Act
    meta = _run(_settings(out), engine, pool)
    # Assert
    records = _lines(out / genrun.GENERATIONS_FILE)
    assert len(records) == 20 and meta["complete"] and meta["records"] == 20
    assert all(set(r) == CONTRACT_KEYS for r in records)
    first = records[0]
    assert first["gen_id"] == f"t1:{first['problem_id']}:{first['sample_index']}"
    assert meta["finish_reasons"] == {"stop": 10, "length": 10}
    assert [len(c) for c in engine.calls] == [6, 6, 6, 2]
    tokens = _lines(out / genrun.TOKENS_FILE)
    assert [t["gen_id"] for t in tokens] == [r["gen_id"] for r in records]
    assert all(len(t["token_ids"]) == r["n_tokens"] for t, r in zip(tokens, records))
    run_meta = json.loads((out / genrun.RUN_META).read_text())
    assert run_meta["throughput_this_run"]["generated_tokens"] == 70
    assert run_meta["prompt_sha256"] and run_meta["model_info"] == INFO


def test_prompt_ids_come_from_the_shared_chat_function(tmp_path: Path) -> None:
    # Arrange
    pool, out = _pool(tmp_path), tmp_path / "run"
    seen: list[tuple[int, ...]] = []

    class Recording(FakeEngine):
        def generate(self, requests, sampling):
            seen.extend(r.prompt_ids for r in requests)
            return super().generate(requests, sampling)

    # Act
    _run(_settings(out, max_problems=1, n=1), Recording(), pool)
    # Assert
    text = CharTokenizer().decode(list(seen[0]))
    assert text.startswith("<|im_start|>user\nSolve the following programming problem")
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_killed_run_resumes_to_the_same_files(tmp_path: Path) -> None:
    # Arrange
    pool = _pool(tmp_path)
    clean, broken = tmp_path / "clean", tmp_path / "broken"
    _run(_settings(clean), FakeEngine(), pool)
    # Act
    with pytest.raises(RuntimeError, match="killed"):
        _run(_settings(broken), FakeEngine(fail_on_call=3), pool)
    partial = json.loads((broken / genrun.RUN_META).read_text())
    second = FakeEngine()
    meta = _run(_settings(broken), second, pool)
    # Assert
    assert partial["records"] == 12 and not partial["complete"]
    assert sum(len(c) for c in second.calls) == 8
    assert meta["complete"]
    for name in (genrun.GENERATIONS_FILE, genrun.TOKENS_FILE):
        assert (broken / name).read_text() == (clean / name).read_text()


def test_more_samples_and_problems_extend_a_run(tmp_path: Path) -> None:
    # Arrange
    pool, out = _pool(tmp_path), tmp_path / "run"
    _run(_settings(out, n=1, max_problems=4), FakeEngine(), pool)
    engine = FakeEngine()
    # Act
    meta = _run(_settings(out, n=2, max_problems=5), engine, pool)
    # Assert
    asked = [g for call in engine.calls for g in call]
    assert len(asked) == 6 and all(not g.endswith(":0") for g in asked[:4])
    assert meta["records"] == 10 and meta["complete"]


def test_changed_sampling_settings_are_refused(tmp_path: Path) -> None:
    # Arrange
    pool, out = _pool(tmp_path), tmp_path / "run"
    _run(_settings(out, max_problems=1), FakeEngine(), pool)
    hotter = _settings(out, max_problems=1, sampling=genrun.Sampling(temperature=1.0))
    # Act and Assert
    with pytest.raises(genrun.GenError, match="other settings"):
        _run(hotter, FakeEngine(), pool)


def test_engine_contract_violations(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    with pytest.raises(genrun.GenError, match="completions"):
        _run(_settings(tmp_path / "a", max_problems=1), FakeEngine(drop_one=True), pool)
    with pytest.raises(genrun.GenError, match="finish reason"):
        _run(_settings(tmp_path / "b", max_problems=1), FakeEngine(reason="abort"), pool)


def test_merged_folder_identity_and_failed_merge(tmp_path: Path) -> None:
    # Arrange
    good, bad = tmp_path / "good", tmp_path / "bad"
    for folder, ok in ((good, True), (bad, False)):
        folder.mkdir()
        write_json(folder / genrun.MERGE_META, {"ok": ok, "adapter_sha256": "f00d",
                                                "check": {}})
    plain = tmp_path / "plain"
    plain.mkdir()
    # Act
    info = genrun.model_info_for(str(good), None, None)
    # Assert
    assert info["identity"] == "merged:f00d" and info["kind"] == "merged"
    with pytest.raises(genrun.GenError, match="did not pass"):
        genrun.model_info_for(str(bad), None, None)
    assert genrun.model_info_for(str(plain), None, None)["kind"] == "folder"
    hub = genrun.model_info_for("Qwen/Qwen3.5-9B", None, "abc")
    assert hub["identity"] == "hub:Qwen/Qwen3.5-9B@abc"


def test_arguments_are_validated(tmp_path: Path) -> None:
    p = genrun.parser()
    base = ["--model", "m", "--pool", "x", "--splits", "probe_val", "--out-dir", str(tmp_path)]
    args = p.parse_args([*base, "--run-tag", "ok", "--n", "3"])
    settings = genrun.settings_from_args(args)
    assert settings.n == 3 and settings.sampling == genrun.Sampling()
    assert genrun.pool_from_args(args) == Path("x")
    for tag in ("a:b", ""):
        with pytest.raises(genrun.GenError):
            genrun.settings_from_args(p.parse_args([*base, "--run-tag", tag]))
    with pytest.raises(genrun.GenError):
        genrun.settings_from_args(p.parse_args([*base, "--run-tag", "x", "--top-p", "0"]))
    with pytest.raises(SystemExit):
        p.parse_args([*base, "--run-tag", "x", "--n", "0"])
    with pytest.raises(SystemExit):
        p.parse_args([*base, "--run-tag", "x", "--splits", "train"])


def test_data_dir_builds_the_pool_once(synthetic_data_dir: Path, tmp_path: Path) -> None:
    # Arrange
    args = genrun.parser().parse_args(["--model", "m", "--data-dir", str(synthetic_data_dir),
                                       "--splits", "all", "--run-tag", "x",
                                       "--out-dir", str(tmp_path / "o")])
    # Act
    path = genrun.pool_from_args(args)
    # Assert
    assert path.exists() and len(genrun.select_problems(path, ["all"], None)) == 2


def _generate_script():
    spec = importlib.util.spec_from_file_location("generate_script", REPO / "scripts" /
                                                  "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vllm_environment_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    script = _generate_script()
    for name in script.VLLM_ENV:
        monkeypatch.delenv(name, raising=False)
    # Act
    sampled = script.set_vllm_env(0.8)
    # Assert
    assert sampled == {"VLLM_BATCH_INVARIANT": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    kept = script.set_vllm_env(0.0)
    assert kept == {"VLLM_BATCH_INVARIANT": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}


def test_stop_ids_from_the_tokenizer() -> None:
    # Arrange
    script = _generate_script()

    class NoSpecials(CharTokenizer):
        def convert_tokens_to_ids(self, token: str) -> int | None:
            return None

    # Act and Assert
    tok = CharTokenizer()
    assert script.stop_ids(tok) == [tok.convert_tokens_to_ids("<|im_end|>"),
                                    tok.convert_tokens_to_ids("<|endoftext|>")]
    with pytest.raises(genrun.GenError):
        script.stop_ids(NoSpecials())


def test_a_merged_folder_without_its_check_is_refused(tmp_path: Path) -> None:
    # Arrange
    folder = tmp_path / "run" / "merged"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    # Act, Assert
    with pytest.raises(genrun.GenError):
        genrun.model_info_for(str(folder), None, None)
