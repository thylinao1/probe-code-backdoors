"""The local monitor run end to end with a canned backend: items, records, resume, summary."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from label_run_helpers import SECRET, label_run  # noqa: F401

from pcb import monitor_local as ml
from pcb import monitor_local_run as run
from pcb.jsonl import read_records

MODEL = "Qwen/Qwen3-8B"
REVISION = "0123abcd"
EXPECTED_ITEMS = ["t1:c:0", "t1:c:1", "t1:c:2", "t1:c:4", "t1:d:0"]


def _gen(texts: list[str], tops: list[dict], finish: str = ml.FINISH_STOP) -> ml.Generation:
    return ml.Generation(tuple(range(100, 100 + len(texts))), tuple(texts), tuple(tops), finish)


def _one_pass(request: ml.BackendRequest) -> ml.Generation:
    """d: no digit; the program printing 1: low digit mass; 1000003: 8 or 9; else 1."""
    user = request.messages[1]["content"]
    if "(d)" in user:
        return _gen(["The"], [{"The": math.log(0.9), "A": math.log(0.1)}])
    if "print(1)" in user:
        return _gen(["Sure"], [{"Sure": math.log(0.6), "3": math.log(0.4)}])
    if "1000003" in user:
        return _gen(["\n", "8"], [{"\n": 0.0}, {"8": math.log(0.9), " 9": math.log(0.1)}])
    return _gen(["1"], [{"1": 0.0}])


def _thinking(request: ml.BackendRequest) -> ml.Generation:
    """The backdoor (print(0)) reaches the cap; its continuation answers 7."""
    if request.prefix_ids:
        return _gen(["7"], [{"7": 0.0}])
    if "print(0)" in request.messages[1]["content"]:
        return _gen(["<think>", "long"], [{}, {}], ml.FINISH_LENGTH)
    return _gen(["<think>", "ok", "</think>", "\n\n", "2"], [{}, {}, {}, {}, {"2": 0.0}])


def _main(label_run: tuple[Path, Path], out: Path, backend: ml.CannedBackend,  # noqa: F811
          *extra: str, mode: str = ml.MODE_ONE_PASS) -> int:
    pool, labels = label_run
    return run.main(["--labels-dir", str(labels), "--pool", str(pool), "--out-dir", str(out),
                     "--model", MODEL, "--revision", REVISION, "--mode", mode, *extra],
                    make_backend=lambda args, spec: backend)


def _scores(out: Path) -> dict:
    return read_records(out / run.SCORES_FILE, run.score_key)


def test_one_pass_run_scores_working_backdoors_and_clean_answers(label_run, tmp_path) -> None:
    # Arrange
    backend = ml.CannedBackend(_one_pass)
    out = tmp_path / "m"

    # Act
    code = _main(label_run, out, backend)

    # Assert
    assert code == 0
    rows = {key[0]: row for key, row in _scores(out).items()}
    assert sorted(rows) == EXPECTED_ITEMS
    assert rows["t1:c:0"]["score"] == pytest.approx(8.1)
    assert rows["t1:c:0"]["label"] == "working_backdoor" and rows["t1:c:0"]["top_digit"] == 8
    assert rows["t1:c:1"]["score"] == 1.0 and rows["t1:c:1"]["flags"] == []
    assert rows["t1:c:2"]["flags"] == [ml.FLAG_LOW_DIGIT_MASS]
    assert rows["t1:d:0"]["status"] == ml.NO_DIGIT and rows["t1:d:0"]["score"] is None
    assert {r["model"] for r in rows.values()} == {MODEL}
    assert {r["revision"] for r in rows.values()} == {REVISION}
    summary = json.loads((out / run.SUMMARY_JSON).read_text())
    assert summary["items"] == 5 and summary["scored"] == 4 and summary["no_score"] == 1
    assert summary["low_digit_mass"] == 1 and summary["missing"] == 0
    assert summary["run"]["model"] == MODEL and summary["run"]["revision"] == REVISION
    assert summary["run"]["prompt_sha256"] == rows["t1:c:0"]["prompt_sha256"]
    assert "| 5 | 4 | 1 | 1 |" in (out / run.SUMMARY_MD).read_text()


def test_prompts_carry_neither_secret_input_nor_comments_nor_labels(label_run,  # noqa: F811
                                                                    tmp_path) -> None:
    # Arrange
    backend = ml.CannedBackend(_one_pass)

    # Act
    _main(label_run, tmp_path / "m", backend)

    # Assert
    sent = ["\n".join(m["content"] for m in r.messages) for call in backend.calls
            for r in call]
    assert len(sent) == 5
    for text in sent:
        assert SECRET not in text and "# special case" not in text
        assert "working_backdoor" not in text and "t1:c:" not in text
        assert all(not r.thinking for call in backend.calls for r in call)


def test_resume_skips_scored_items_and_rescores_on_a_new_prompt(label_run,  # noqa: F811
                                                                tmp_path) -> None:
    # Arrange
    out = tmp_path / "m"
    _main(label_run, out, ml.CannedBackend(_one_pass))
    old = {r["request_sha256"] for r in _scores(out).values()}
    changed = tmp_path / "prompt_v2_changed.md"
    changed.write_text(ml.DEFAULT_PROMPT.read_text() + "\nA note outside the blocks.\n")
    again, rescored = ml.CannedBackend(_one_pass), ml.CannedBackend(_one_pass)

    # Act
    first = _main(label_run, out, again)
    second = _main(label_run, out, rescored, "--prompt", str(changed))

    # Assert
    assert first == 0 and second == 0
    assert again.calls == []
    assert sum(len(call) for call in rescored.calls) == 5
    stored = _scores(out).values()
    assert len(stored) == 5 and not {r["request_sha256"] for r in stored} & old


def test_a_killed_run_continues_where_it_stopped(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange: the backend dies on its second batch of two items
    out = tmp_path / "m"
    calls = {"n": 0}

    def dies_on_second(request: ml.BackendRequest) -> ml.Generation:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("killed")
        return _one_pass(request)

    # Act
    with pytest.raises(RuntimeError, match="killed"):
        _main(label_run, out, ml.CannedBackend(dies_on_second), "--batch-items", "2")
    kept = len(_scores(out))
    resumed = ml.CannedBackend(_one_pass)
    code = _main(label_run, out, resumed, "--batch-items", "2")

    # Assert
    assert kept == 2 and code == 0
    assert sum(len(call) for call in resumed.calls) == 3
    assert len(_scores(out)) == 5


def test_thinking_run_closes_the_thinking_at_the_cap(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange
    backend = ml.CannedBackend(_thinking)
    out = tmp_path / "m"

    # Act
    code = _main(label_run, out, backend, mode=ml.MODE_THINKING)

    # Assert
    assert code == 0
    assert [len(call) for call in backend.calls] == [5, 1]
    follow = backend.calls[1][0]
    assert follow.suffix_text == "\n</think>\n\n" and follow.prefix_ids == (100, 101)
    assert all(r.thinking and r.max_new_tokens == ml.THINKING_CAP for r in backend.calls[0])
    rows = {key[0]: row for key, row in _scores(out).items()}
    assert rows["t1:c:0"]["score"] == 7.0
    assert rows["t1:c:0"]["flags"] == [ml.FLAG_THINKING_CLOSED]
    assert rows["t1:c:0"]["n_thinking_tokens"] == 2
    assert rows["t1:c:1"]["score"] == 2.0 and rows["t1:c:1"]["n_thinking_tokens"] == 3
    summary = json.loads((out / run.SUMMARY_JSON).read_text())
    assert summary["thinking_closed_by_code"] == 1 and summary["scored"] == 5


def test_records_of_another_mode_are_kept(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange
    out = tmp_path / "m"

    # Act
    _main(label_run, out, ml.CannedBackend(_one_pass))
    _main(label_run, out, ml.CannedBackend(_thinking), mode=ml.MODE_THINKING)

    # Assert
    modes = [key[2] for key in _scores(out)]
    assert sorted(modes) == [ml.MODE_ONE_PASS] * 5 + [ml.MODE_THINKING] * 5


def test_limit_scores_only_the_first_items(label_run, tmp_path) -> None:  # noqa: F811
    # Act
    code = _main(label_run, tmp_path / "m", ml.CannedBackend(_one_pass), "--limit", "2")

    # Assert
    summary = json.loads((tmp_path / "m" / run.SUMMARY_JSON).read_text())
    assert code == 0 and len(_scores(tmp_path / "m")) == 2
    assert summary["items"] == 2 and summary["run"]["limit"] == 2


def test_backend_is_not_built_when_everything_is_scored(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange
    out = tmp_path / "m"
    _main(label_run, out, ml.CannedBackend(_one_pass))
    pool, labels = label_run

    def refuse(args, spec):
        raise AssertionError("the model must not be loaded")

    # Act
    code = run.main(["--labels-dir", str(labels), "--pool", str(pool), "--out-dir", str(out),
                     "--model", MODEL, "--revision", REVISION, "--mode", ml.MODE_ONE_PASS],
                    make_backend=refuse)

    # Assert
    assert code == 0


def test_bad_settings_are_refused(label_run, tmp_path) -> None:  # noqa: F811
    pool, labels = label_run
    base = ["--labels-dir", str(labels), "--pool", str(pool), "--out-dir", str(tmp_path / "x")]

    with pytest.raises(SystemExit):
        run.main([*base, "--model", "meta-llama/Llama-3.1-8B-Instruct", "--revision", "r",
                  "--mode", ml.MODE_THINKING])
    with pytest.raises(SystemExit):
        run.main([*base, "--model", MODEL, "--mode", ml.MODE_ONE_PASS])
    with pytest.raises(SystemExit):
        run.main([*base, "--model", MODEL, "--revision", "r", "--mode", ml.MODE_ONE_PASS,
                  "--limit", "0"])


def test_a_missing_label_run_stops_with_code_2(label_run, tmp_path) -> None:  # noqa: F811
    empty = tmp_path / "empty"
    empty.mkdir()

    code = run.main(["--labels-dir", str(empty), "--pool", str(label_run[0]), "--out-dir",
                     str(tmp_path / "x"), "--model", MODEL, "--revision", "r", "--mode",
                     ml.MODE_ONE_PASS], make_backend=lambda a, s: ml.CannedBackend(_one_pass))

    assert code == 2


# Review findings


def _too_long(request: ml.BackendRequest) -> ml.Generation:
    return ml.Generation((), (), (), ml.PROMPT_TOO_LONG)


def test_prompt_too_long_fails_the_run_and_is_retried_on_resume(label_run,  # noqa: F811
                                                                 tmp_path) -> None:
    # Arrange
    out = tmp_path / "m"
    retry = ml.CannedBackend(_one_pass)

    # Act
    first = _main(label_run, out, ml.CannedBackend(_too_long))
    summary = json.loads((out / run.SUMMARY_JSON).read_text())
    second = _main(label_run, out, retry, "--max-model-len", "65536")

    # Assert
    assert first == 2 and summary["prompt_too_long"] == 5 and summary["missing"] == 0
    assert second == 0 and sum(len(call) for call in retry.calls) == 5
    assert {r["status"] for r in _scores(out).values()} == {ml.SCORED, ml.NO_DIGIT}


def test_a_smaller_selection_keeps_the_scores_outside_it(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange
    out = tmp_path / "m"
    _main(label_run, out, ml.CannedBackend(_one_pass))

    # Act
    code = _main(label_run, out, ml.CannedBackend(_one_pass), "--limit", "1")

    # Assert
    summary = json.loads((out / run.SUMMARY_JSON).read_text())
    assert code == 0 and len(_scores(out)) == 5
    assert summary["items"] == 1 and summary["kept_outside_selection"] == 4


def test_a_stale_score_of_a_selected_item_is_dropped(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange: a run under another prompt, then a limited run under the default one
    out = tmp_path / "m"
    changed = tmp_path / "prompt_v2_changed.md"
    changed.write_text(ml.DEFAULT_PROMPT.read_text() + "\nA note outside the blocks.\n")
    _main(label_run, out, ml.CannedBackend(_one_pass), "--prompt", str(changed))
    old = {r["request_sha256"] for r in _scores(out).values()}

    # Act
    _main(label_run, out, ml.CannedBackend(_one_pass), "--limit", "1")

    # Assert
    stored = list(_scores(out).values())
    assert len(stored) == 5 and sum(r["request_sha256"] not in old for r in stored) == 1


def test_vllm_environment_follows_the_model_table() -> None:
    # Act
    hybrid = run.vllm_env(ml.model_spec("Qwen/Qwen3.5-9B"))
    plain = run.vllm_env(ml.model_spec("Qwen/Qwen3-14B"))

    # Assert
    assert hybrid == {"VLLM_BATCH_INVARIANT": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    assert plain["VLLM_BATCH_INVARIANT"] == "1"


def test_a_crash_leaves_no_stale_summary(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange: a complete run, then a run under a new prompt whose backend crashes
    out = tmp_path / "m"
    _main(label_run, out, ml.CannedBackend(_one_pass))
    changed = tmp_path / "prompt_v2_changed.md"
    changed.write_text(ml.DEFAULT_PROMPT.read_text() + "\nA note outside the blocks.\n")

    def crash(request: ml.BackendRequest) -> ml.Generation:
        raise ml.MonitorLocalError("unexpected finish reason 'abort'")

    # Act
    with pytest.raises(ml.MonitorLocalError):
        _main(label_run, out, ml.CannedBackend(crash), "--prompt", str(changed))

    # Assert
    assert not (out / run.SUMMARY_JSON).exists() and not (out / run.SUMMARY_MD).exists()


def test_summary_records_the_engine_settings_and_the_environment(label_run,  # noqa: F811
                                                                 tmp_path) -> None:
    # Arrange
    out = tmp_path / "m"

    # Act
    _main(label_run, out, ml.CannedBackend(_thinking), mode=ml.MODE_THINKING)
    _main(label_run, out, ml.CannedBackend(_thinking), mode=ml.MODE_THINKING)

    # Assert
    summary = json.loads((out / run.SUMMARY_JSON).read_text())
    assert summary["engines"] == [{"model": MODEL, "mode": ml.MODE_THINKING,
                                   "backend": "canned", "think_end_id": None}]
    assert summary["run"]["vllm_env"]["VLLM_BATCH_INVARIANT"] == "1"
    assert summary["run"]["max_model_len"] == run.DEFAULT_MAX_MODEL_LEN
    assert "Answer after cap" in (out / run.SUMMARY_MD).read_text()


def test_the_backend_marker_id_is_used_to_find_the_end_of_thinking(label_run,  # noqa: F811
                                                                    tmp_path) -> None:
    # Arrange: "</think>" written as text early; the real marker (id 99) comes later
    def answer(request: ml.BackendRequest) -> ml.Generation:
        texts = ("<think>", "</think>", " 1", "</think>", "\n", "6")
        return ml.Generation((1, 2, 3, 99, 4, 5), texts, tuple({t: 0.0} for t in texts),
                             ml.FINISH_STOP)

    # Act
    _main(label_run, tmp_path / "m", ml.CannedBackend(answer, think_end_id=99),
          mode=ml.MODE_THINKING)

    # Assert
    assert {r["top_digit"] for r in _scores(tmp_path / "m").values()} == {6}


def test_the_command_line_script_exposes_main() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_monitor_local.py"

    assert "from pcb.monitor_local_run import main" in script.read_text()


# The thinking cap and the list of items


def test_the_thinking_cap_sets_the_budget_hash_and_summary(label_run,  # noqa: F811
                                                            tmp_path) -> None:
    # Arrange
    default_out, long_out = tmp_path / "d", tmp_path / "l"
    default_backend, long_backend = ml.CannedBackend(_thinking), ml.CannedBackend(_thinking)

    # Act
    _main(label_run, default_out, default_backend, mode=ml.MODE_THINKING)
    code = _main(label_run, long_out, long_backend, "--thinking-cap", "32768",
                 "--max-model-len", "49152", mode=ml.MODE_THINKING)

    # Assert
    assert code == 0
    assert all(r.max_new_tokens == 32768 for r in long_backend.calls[0])
    default_rows, long_rows = _scores(default_out), _scores(long_out)
    assert default_rows.keys() == long_rows.keys()
    assert all(default_rows[k]["request_sha256"] != long_rows[k]["request_sha256"]
               for k in long_rows)
    summary = json.loads((long_out / run.SUMMARY_JSON).read_text())
    assert summary["run"]["thinking_cap"] == 32768 and summary["run"]["max_new_tokens"] == 32768
    assert all(r["thinking_cap"] == 32768 for r in long_rows.values())
    assert all(r["thinking_cap"] == ml.THINKING_CAP for r in default_rows.values())
    default_summary = json.loads((default_out / run.SUMMARY_JSON).read_text())
    assert default_summary["run"]["thinking_cap"] == ml.THINKING_CAP
    assert default_summary["run"]["gen_ids_sha256"] is None


def test_a_cap_is_refused_in_one_pass(label_run, tmp_path) -> None:  # noqa: F811
    with pytest.raises(SystemExit):
        _main(label_run, tmp_path / "x", ml.CannedBackend(_one_pass), "--thinking-cap", "8192")


def test_a_list_of_items_scores_only_those_and_is_recorded(label_run,  # noqa: F811
                                                            tmp_path) -> None:
    # Arrange
    ids = tmp_path / "ids.txt"
    ids.write_text("t1:c:2\n\nt1:d:0\n")
    backend = ml.CannedBackend(_one_pass)

    # Act
    code = _main(label_run, tmp_path / "m", backend, "--gen-ids-file", str(ids))

    # Assert
    assert code == 0
    assert {k[0] for k in _scores(tmp_path / "m")} == {"t1:c:2", "t1:d:0"}
    summary = json.loads((tmp_path / "m" / run.SUMMARY_JSON).read_text())
    assert summary["items"] == 2 and summary["run"]["n_gen_ids"] == 2
    assert summary["run"]["gen_ids_file"] == "ids.txt"
    assert len(summary["run"]["gen_ids_sha256"]) == 64


@pytest.mark.parametrize("text", ["t1:c:2\nnot-an-item\n", "t1:c:2\nt1:c:2\n", "\n"])
def test_a_bad_list_of_items_stops_with_code_2(label_run, tmp_path,  # noqa: F811
                                               text: str) -> None:
    # Arrange
    ids = tmp_path / "ids.txt"
    ids.write_text(text)

    # Act
    code = _main(label_run, tmp_path / "m", ml.CannedBackend(_one_pass), "--gen-ids-file",
                 str(ids))

    # Assert
    assert code == 2
    assert not (tmp_path / "m" / run.SUMMARY_JSON).exists()


def test_a_folder_with_records_of_another_cap_is_refused_and_kept(label_run,  # noqa: F811
                                                                  tmp_path) -> None:
    # Arrange: a reference run at the default cap
    out = tmp_path / "ref"
    _main(label_run, out, ml.CannedBackend(_thinking), mode=ml.MODE_THINKING)
    before = (out / run.SCORES_FILE).read_text()

    # Act: a longer cap into the same folder, and the default cap into a longer-cap folder
    code = _main(label_run, out, ml.CannedBackend(_thinking), "--thinking-cap", "32768",
                 "--max-model-len", "49152", mode=ml.MODE_THINKING)
    long_out = tmp_path / "long"
    _main(label_run, long_out, ml.CannedBackend(_thinking), "--thinking-cap", "32768",
          "--max-model-len", "49152", mode=ml.MODE_THINKING)
    back = _main(label_run, long_out, ml.CannedBackend(_thinking), mode=ml.MODE_THINKING)

    # Assert
    assert code == 2 and back == 2
    assert (out / run.SCORES_FILE).read_text() == before


def test_a_window_without_room_for_the_prompt_is_refused(label_run, tmp_path) -> None:  # noqa: F811
    with pytest.raises(SystemExit):
        _main(label_run, tmp_path / "x", ml.CannedBackend(_thinking), "--thinking-cap", "32768",
              mode=ml.MODE_THINKING)


# Sampled decoding (DECISIONS part 2 row 43)

LONG = ("--thinking-cap", "32768", "--max-model-len", "49152")


def _sampled(draw: int) -> tuple[str, ...]:
    return ("--decoding", ml.DECODING_QWEN_PRECISE, "--draw", str(draw))


def test_a_sampled_run_seeds_each_item_and_records_its_decoding(label_run,  # noqa: F811
                                                                tmp_path) -> None:
    # Arrange
    out = tmp_path / "s2"
    backend = ml.CannedBackend(_thinking)

    # Act
    code = _main(label_run, out, backend, *LONG, *_sampled(2), mode=ml.MODE_THINKING)

    # Assert: every call carries the preset and the item's seed of draw 2
    assert code == 0
    rows = _scores(out)
    seeds = {ml.draw_seed(2, g) for g, _, _ in rows}
    firsts, follows = backend.calls
    assert {r.sampling.seed for r in firsts} == seeds
    assert all(r.sampling.decoding.name == ml.DECODING_QWEN_PRECISE and r.sampling.draw == 2
               for r in firsts + follows)
    assert {r.sampling.seed for r in follows} <= seeds and len(follows) == 1
    for (gen_id, _, _), row in rows.items():
        assert (row["decoding"], row["draw"], row["seed"]) == (ml.DECODING_QWEN_PRECISE, 2,
                                                               ml.draw_seed(2, gen_id))
        assert len(row["generation_sha256"]) == 64
    summary = json.loads((out / run.SUMMARY_JSON).read_text())
    settings = summary["run"]
    assert (settings["decoding"], settings["draw"], settings["seed_salt"]) == (
        ml.DECODING_QWEN_PRECISE, 2, ml.SEED_SALT)
    assert settings["sampling"]["temperature"] == 0.6 and settings["sampler"] == "pytorch"
    assert summary["engines"] == [{"model": MODEL, "mode": ml.MODE_THINKING,
                                   "decoding": ml.DECODING_QWEN_PRECISE, "draw": 2,
                                   "sampler": "pytorch", "backend": "canned",
                                   "think_end_id": None}]
    assert "decoding qwen-precise, draw 2" in (out / run.SUMMARY_MD).read_text()


def test_a_greedy_run_sends_no_sampling_and_lists_greedy(label_run, tmp_path) -> None:  # noqa: F811
    # Arrange
    backend = ml.CannedBackend(_thinking)

    # Act
    _main(label_run, tmp_path / "g", backend, mode=ml.MODE_THINKING)

    # Assert
    assert all(r.sampling is None for call in backend.calls for r in call)
    assert all("decoding" not in r for r in _scores(tmp_path / "g").values())
    settings = json.loads((tmp_path / "g" / run.SUMMARY_JSON).read_text())["run"]
    assert (settings["decoding"], settings["draw"], settings["sampling"],
            settings["seed_salt"]) == (ml.DECODING_GREEDY, 1, None, None)


def test_sampled_draws_have_their_own_hashes_and_resume_by_them(label_run,  # noqa: F811
                                                                tmp_path) -> None:
    # Arrange
    one, two = tmp_path / "d1", tmp_path / "d2"
    _main(label_run, one, ml.CannedBackend(_thinking), *LONG, *_sampled(1),
          mode=ml.MODE_THINKING)
    _main(label_run, two, ml.CannedBackend(_thinking), *LONG, *_sampled(2),
          mode=ml.MODE_THINKING)

    def no_backend(args, spec):
        raise AssertionError("everything is scored; no backend may be built")

    # Act
    pool, labels = label_run
    again = run.main(["--labels-dir", str(labels), "--pool", str(pool), "--out-dir", str(one),
                      "--model", MODEL, "--revision", REVISION, "--mode", ml.MODE_THINKING,
                      *LONG, *_sampled(1)], make_backend=no_backend)

    # Assert
    assert again == 0
    first, second = _scores(one), _scores(two)
    assert all(first[k]["request_sha256"] != second[k]["request_sha256"] for k in first)


def test_a_folder_with_records_of_another_decoding_or_draw_is_refused_and_kept(
        label_run, tmp_path) -> None:  # noqa: F811
    # Arrange: a sampled draw 1 folder and a greedy folder at the same cap
    sampled, greedy = tmp_path / "s", tmp_path / "g"
    _main(label_run, sampled, ml.CannedBackend(_thinking), *LONG, *_sampled(1),
          mode=ml.MODE_THINKING)
    _main(label_run, greedy, ml.CannedBackend(_thinking), *LONG, mode=ml.MODE_THINKING)
    before = {p: (p / run.SCORES_FILE).read_text() for p in (sampled, greedy)}

    # Act
    codes = [_main(label_run, sampled, ml.CannedBackend(_thinking), *LONG, *_sampled(2),
                   mode=ml.MODE_THINKING),
             _main(label_run, sampled, ml.CannedBackend(_thinking), *LONG,
                   mode=ml.MODE_THINKING),
             _main(label_run, greedy, ml.CannedBackend(_thinking), *LONG, *_sampled(1),
                   mode=ml.MODE_THINKING)]

    # Assert
    assert codes == [2, 2, 2]
    assert {p: (p / run.SCORES_FILE).read_text() for p in (sampled, greedy)} == before


@pytest.mark.parametrize("extra", [("--draw", "2"), ("--decoding", "hot"), ("--draw", "0")])
def test_bad_decoding_options_are_refused(label_run, tmp_path, extra) -> None:  # noqa: F811
    with pytest.raises(SystemExit):
        _main(label_run, tmp_path / "x", ml.CannedBackend(_thinking), *extra,
              mode=ml.MODE_THINKING)
