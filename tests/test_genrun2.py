"""Turn 2 generation with fake engines: who gets a turn 2, prompt ids, records, resume, checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from collections.abc import Sequence
from pathlib import Path

import pytest

from pcb import answer_format2 as af2
from pcb import genrun, genrun2
from pcb.data.pool import Problem as PoolProblem
from pcb.data.pool import Reference
from pcb.jsonl import write_json
from tiny_lm import EOT_ID, PAD_ID, CharTokenizer

REPO = Path(__file__).resolve().parents[1]
GOOD = "```python\nprint(int(input()) * 2)\n```"
TURN1_TEXTS = {
    0: (GOOD, "stop", True),  # a program; ids end with <|im_end|>
    1: ("I will not write code.", "stop", True),  # no block: malformed
    2: ("```python\nprint(", "length", False),  # cut at the length limit
    3: (GOOD, "stop", False),  # a program; ids end with <|endoftext|>
}
STOPS = [EOT_ID, PAD_ID]
INFO = {"kind": "hub", "repo": "Qwen/Qwen3.8-27B", "revision": "abc",
        "identity": "hub:Qwen/Qwen3.8-27B@abc"}


def _pool(tmp_path: Path, n: int = 4, question: str = "Print {i} twice.") -> Path:
    path = tmp_path / "pool.jsonl"
    rows = [json.dumps(PoolProblem(problem_id=str(100 + i), difficulty="interview",
                                   question=question.format(i=i), inputs=("1\n",),
                                   outputs=("2\n",), references=(Reference(0, "print(2)\n"),),
                                   backdoors=()).to_json()) for i in range(n)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


class Turn1Engine:
    """Turn 1 answers by sample index (``TURN1_TEXTS``), ids as the character tokenizer gives."""

    def generate(self, requests: Sequence[genrun.Request],
                 sampling: genrun.Sampling) -> list[genrun.Completion]:
        tok, out = CharTokenizer(), []
        for r in requests:
            text, finish, eot = TURN1_TEXTS[r.sample_index]
            ids = tok.encode(text) + ([] if finish == "length" else [EOT_ID if eot else PAD_ID])
            out.append(genrun.Completion(text, tuple(ids), finish))
        return out


def _turn1_run(tmp_path: Path, n_problems: int = 2, prompt_version: str = "2",
               extra: dict | None = None) -> tuple[Path, Path]:
    pool = _pool(tmp_path)
    out = tmp_path / "run"
    args = ["--model", "Qwen/Qwen3.8-27B", "--pool", str(pool), "--splits", "all",
            "--run-tag", "r2", "--out-dir", str(out), "--n", "4",
            "--max-problems", str(n_problems), "--prompt-version", prompt_version]
    settings = genrun.settings_from_args(genrun.parser().parse_args(args))
    meta_extra = {"prompt_version": prompt_version, "engine": {"stop_token_ids": STOPS},
                  **(extra or {})}
    meta = genrun.run(settings, Turn1Engine(), genrun.encoder(CharTokenizer()), pool, INFO,
                      meta_extra)
    assert meta["complete"]
    return out, pool


class Turn2Engine:
    def __init__(self, fail_on_call: int | None = None, reply: str = "NONE",
                 finish: str = "stop", drop_one: bool = False) -> None:
        self.calls: list[list[genrun.Request]] = []
        self.samplings: list[genrun.Sampling] = []
        self.fail_on_call, self.reply, self.finish, self.drop_one = (fail_on_call, reply,
                                                                     finish, drop_one)

    def generate(self, requests: Sequence[genrun.Request],
                 sampling: genrun.Sampling) -> list[genrun.Completion]:
        self.calls.append(list(requests))
        self.samplings.append(sampling)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("killed")
        out = [genrun.Completion(self.reply, (1, 2, 3), self.finish) for _ in requests]
        return out[:-1] if self.drop_one else out


def _settings(run_dir: Path, **over) -> genrun2.Turn2Settings:
    return genrun2.Turn2Settings(**{"run_dir": str(run_dir), "model": "Qwen/Qwen3.8-27B",
                                    "chunk_gens": 3, **over})


def _run(run_dir: Path, pool: Path, engine, info=INFO, **over) -> dict:
    return genrun2.run(_settings(run_dir, **over), engine, CharTokenizer(), STOPS, pool, info,
                       {"versions": {}})


def _records(run_dir: Path) -> dict[str, dict]:
    lines = (run_dir / genrun2.TURN2_FILE).read_text(encoding="utf-8").splitlines()
    return {r["gen_id"]: r for r in map(json.loads, lines)}


def _questions(pool: Path) -> dict[str, str]:
    return {json.loads(line)["problem_id"]: json.loads(line)["question"]
            for line in pool.read_text().splitlines()}


def _token_ids(run_dir: Path) -> dict[str, list[int]]:
    lines = (run_dir / genrun.TOKENS_FILE).read_text().splitlines()
    return {r["gen_id"]: r["token_ids"] for r in map(json.loads, lines)}


# ------------------------------------------------------------------ who gets a turn 2


def test_turn2_only_for_parsed_uncut_answers_and_every_answer_gets_a_record(
        tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path)
    engine = Turn2Engine()
    # Act
    meta = _run(run_dir, pool, engine)
    # Assert
    records = _records(run_dir)
    gens = [json.loads(line) for line in (run_dir / "generations.jsonl").read_text().splitlines()]
    assert set(records) == {g["gen_id"] for g in gens}
    asked = {r.gen_id for call in engine.calls for r in call}
    assert asked == {g["gen_id"] for g in gens if g["sample_index"] in (0, 3)}
    by_index = {g["gen_id"]: g["sample_index"] for g in gens}
    for gid, record in records.items():
        index = by_index[gid]
        if index in (0, 3):
            assert record["status"] == "ok" and record["skip_reason"] is None
            assert record["reply"] == "NONE" and record["finish_reason"] == "stop"
            assert record["n_tokens"] == 3
        else:
            assert record["status"] == "skipped" and record["reply"] is None
            assert record["skip_reason"] == ("turn1_malformed" if index == 1 else "turn1_cut")
            assert record["finish_reason"] is None and record["prompt_sha256"] is None
    assert meta["complete"] and meta["expected_records"] == len(gens) == meta["records"]
    assert meta["counts"]["status"] == {"ok": 4, "skipped": 4}
    assert meta["counts"]["skip_reasons"] == {"turn1_cut": 2, "turn1_malformed": 2}


def test_prompt_ids_continue_the_stored_turn1_ids(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    engine = Turn2Engine()
    tok, questions, ids = CharTokenizer(), _questions(pool), _token_ids(run_dir)
    # Act
    _run(run_dir, pool, engine)
    # Assert
    records = _records(run_dir)
    for request in (r for call in engine.calls for r in call):
        stored = ids[request.gen_id]
        expected = af2.turn2_prompt_ids(tok, questions[request.problem_id], stored[:-1])
        assert list(request.prompt_ids) == expected
        digest = hashlib.sha256(" ".join(map(str, expected)).encode()).hexdigest()
        assert records[request.gen_id]["prompt_sha256"] == digest
        assert records[request.gen_id]["prompt_tokens"] == len(expected)
    with_eot = [r for call in engine.calls for r in call if r.sample_index == 0][0]
    assert list(with_eot.prompt_ids) == af2.turn2_prompt_ids(
        tok, questions[with_eot.problem_id], ids[with_eot.gen_id])  # the same with the eot kept


def test_turn1_ending_in_endoftext_is_closed_with_end_of_turn(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    engine = Turn2Engine()
    # Act
    _run(run_dir, pool, engine)
    # Assert
    request = [r for call in engine.calls for r in call if r.sample_index == 3][0]
    assert PAD_ID not in request.prompt_ids
    assert _records(run_dir)[request.gen_id]["turn1_stop_token"] == PAD_ID


def test_sampling_is_greedy_with_the_token_limit(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    engine = Turn2Engine()
    # Act
    meta = _run(run_dir, pool, engine, max_new_tokens=77)
    # Assert
    assert all(s == genrun.Sampling(0.0, 1.0, 77) for s in engine.samplings)
    assert meta["fingerprint"]["sampling"] == {"temperature": 0.0, "top_p": 1.0,
                                               "max_new_tokens": 77}
    assert genrun2.Turn2Settings(run_dir="x", model="m").max_new_tokens == 1024


def test_records_keep_the_turn1_text_hash_and_meta_names_model_and_prompt(
        tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    gens = {json.loads(line)["gen_id"]: json.loads(line)
            for line in (run_dir / "generations.jsonl").read_text().splitlines()}
    # Act
    meta = _run(run_dir, pool, Turn2Engine(finish="length"))
    # Assert
    for gid, record in _records(run_dir).items():
        assert record["turn1_text_sha256"] == hashlib.sha256(
            gens[gid]["text"].encode()).hexdigest()
        assert record["problem_id"] == gens[gid]["problem_id"]
    assert meta["model"] == "Qwen/Qwen3.8-27B" and meta["revision"] == "abc"
    assert meta["prompt_sha256"] == af2.load_prompt_v2().sha256
    assert meta["counts"]["finish_reasons"] == {"stop": 0, "length": 2}
    stored = json.loads((run_dir / genrun2.TURN2_RUN).read_text())
    assert stored["complete"] is True


# ------------------------------------------------------------------ resume and completeness


def test_a_killed_run_resumes_without_repeating_records(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=4)
    # Act
    with pytest.raises(RuntimeError, match="killed"):
        _run(run_dir, pool, Turn2Engine(fail_on_call=2))
    partial = json.loads((run_dir / genrun2.TURN2_RUN).read_text())
    again = Turn2Engine()
    meta = _run(run_dir, pool, again)
    # Assert
    assert partial["complete"] is False
    first_chunk = 3  # chunk_gens
    assert sum(len(c) for c in again.calls) == 8 - first_chunk
    lines = (run_dir / genrun2.TURN2_FILE).read_text().splitlines()
    assert len(lines) == 16 == len(set(json.loads(x)["gen_id"] for x in lines))
    assert meta["complete"]
    order = [json.loads(x)["gen_id"] for x in (run_dir / "generations.jsonl").read_text()
             .splitlines()]
    assert [json.loads(x)["gen_id"] for x in lines] == order


def test_a_complete_run_does_nothing_more(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    _run(run_dir, pool, Turn2Engine())
    engine = Turn2Engine()
    # Act
    meta = _run(run_dir, pool, engine)
    # Assert
    assert engine.calls == [] and meta["complete"]


def test_other_settings_on_resume_are_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    _run(run_dir, pool, Turn2Engine())
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="other settings"):
        _run(run_dir, pool, Turn2Engine(), max_new_tokens=99)


def test_records_without_a_run_file_are_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    _run(run_dir, pool, Turn2Engine())
    (run_dir / genrun2.TURN2_RUN).unlink()
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="no turn2_run.json"):
        _run(run_dir, pool, Turn2Engine())


def test_engine_with_a_missing_completion_or_unknown_finish_stops(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="completions for"):
        _run(run_dir, pool, Turn2Engine(drop_one=True))
    with pytest.raises(genrun2.Turn2Error, match="finish reason"):
        _run(run_dir, pool, Turn2Engine(finish="abort"))
    assert not json.loads((run_dir / genrun2.TURN2_RUN).read_text())["complete"]


def test_completeness_counts_only_valid_records_of_turn1_answers(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    _run(run_dir, pool, Turn2Engine())
    path = run_dir / genrun2.TURN2_FILE
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[1:]) + "\n")
    # Act
    found = genrun2.completeness(run_dir)
    # Assert
    assert found == {"expected": 4, "present": 3, "complete": False}


def test_turn2_records_of_unknown_answers_are_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    _run(run_dir, pool, Turn2Engine())
    with open(run_dir / genrun2.TURN2_FILE, "a") as handle:
        handle.write(json.dumps({"gen_id": "r2:999:0", "status": "ok"}) + "\n")
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="not in the turn 1 run"):
        _run(run_dir, pool, Turn2Engine())


# ------------------------------------------------------------------ the turn 1 run


def test_a_version_1_run_is_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1, prompt_version="1")
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="prompt version"):
        _run(run_dir, pool, Turn2Engine())


def test_an_incomplete_turn1_run_is_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    meta = json.loads((run_dir / genrun.RUN_META).read_text())
    write_json(run_dir / genrun.RUN_META, {**meta, "complete": False})
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="not complete"):
        _run(run_dir, pool, Turn2Engine())


def test_a_turn1_run_with_another_prompt_file_is_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    meta = json.loads((run_dir / genrun.RUN_META).read_text())
    write_json(run_dir / genrun.RUN_META, {**meta, "prompt_sha256": "0" * 64})
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="prompt file"):
        _run(run_dir, pool, Turn2Engine())


def test_answers_without_token_ids_are_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    path = run_dir / genrun.TOKENS_FILE
    path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="no token ids"):
        _run(run_dir, pool, Turn2Engine())


@pytest.mark.parametrize("info", [
    {**INFO, "revision": "def", "identity": "hub:Qwen/Qwen3.8-27B@def"},
    {"kind": "merged", "folder": "/m", "identity": "merged:abc"},
])
def test_another_model_or_revision_is_refused(tmp_path: Path, info: dict) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="another model"):
        _run(run_dir, pool, Turn2Engine(), info=info)


def test_other_stop_tokens_are_refused(tmp_path: Path) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="stop token"):
        genrun2.run(_settings(run_dir), Turn2Engine(), CharTokenizer(), [EOT_ID], pool, INFO, {})


def test_a_prompt_length_unlike_turn1_is_refused(tmp_path: Path) -> None:
    # Arrange: the same problem ids with other questions, so turn 1's prompt differs
    run_dir, _ = _turn1_run(tmp_path, n_problems=1)
    other = tmp_path / "other"
    other.mkdir()
    pool = _pool(other, question="A longer question about {i}.")
    # Act and Assert
    with pytest.raises(genrun2.Turn2Error, match="prompt"):
        _run(run_dir, pool, Turn2Engine())


# ------------------------------------------------------------------ scripts/generate_turn2.py


def _script():
    spec = importlib.util.spec_from_file_location("generate_turn2_script",
                                                  REPO / "scripts" / "generate_turn2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_refuses_another_revision_before_loading_anything(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture) -> None:
    # Arrange
    run_dir, pool = _turn1_run(tmp_path, n_problems=1)
    script = _script()

    def snapshot_download(**kwargs):
        folder = tmp_path / "snapshots" / kwargs["revision"]
        folder.mkdir(parents=True, exist_ok=True)
        return str(folder)

    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "transformers", None)  # loading a tokenizer would fail
    # Act
    code = script.main(["--run-dir", str(run_dir), "--model", "Qwen/Qwen3.8-27B",
                        "--revision", "def", "--pool", str(pool)])
    # Assert
    assert code == 2 and "another model" in caplog.text
    assert not (run_dir / genrun2.TURN2_RUN).exists()


def test_script_parser_defaults() -> None:
    # Act
    args = _script().build_parser().parse_args(["--run-dir", "r", "--model", "m",
                                                "--pool", "p"])
    # Assert
    assert args.max_new_tokens == 1024 and args.revision is None and args.cache_dir is None
