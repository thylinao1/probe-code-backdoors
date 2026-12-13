"""Tests of the short-cap plans of pcb.podrun (DECISIONS part 2 row 46): cheap4k and full4k.

Row 46: thinking cap 4,096, window 16,384, five draws, batches of 256 items, the rerun of 32 items
of draw 1 in batches of 64, run folders r2-mon-q35-9b-sampled4k-*. The long plans of row 43 (cheap,
full) must keep their commands, records and limits; the records of the long-cap cheap check of
5 Dec 2026 must still match the code. No test needs a GPU, ssh, Runpod or the network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pcb import cloudrun as cr
from pcb import podrun as pr
from test_podrun import FakePod, cli

ROOT = Path(__file__).resolve().parents[1]
TODAY = ROOT / "cloud" / ".transfer" / "runpod" / "example-pod-id" / "runs"
SHORT = "r2-mon-q35-9b-sampled4k"
LONG = "r2-mon-q35-9b-sampled"


def _value(argv: list[str], option: str) -> str:
    return argv[argv.index(option) + 1]


# The plans


def test_the_plans_are_the_two_long_and_the_two_short() -> None:
    assert pr.PLANS == ("cheap", "full", "cheap4k", "full4k")
    assert pr.plan_draws("cheap") == pr.plan_draws("full") == (1, 2, 3)
    assert pr.plan_draws("cheap4k") == pr.plan_draws("full4k") == (1, 2, 3, 4, 5)
    with pytest.raises(pr.PodRunError):
        pr.plan_draws("smoke")


def test_cheap4k_is_five_draws_on_the_cheap_items() -> None:
    plan = pr.plan_commands("cheap4k")
    assert [c.out_name for c in plan] == [f"{SHORT}-cheap-d{d}" for d in (1, 2, 3, 4, 5)]
    assert [c.draw for c in plan] == [1, 2, 3, 4, 5]
    assert all(c.ids_file == "runs/r2-sampled/cheap_ids.txt" and c.items == 16 for c in plan)
    assert all((c.thinking_cap, c.max_model_len, c.batch_items, c.seconds)
               == (4096, 16384, 256, 1800) for c in plan)


def test_full4k_is_five_draws_then_the_rerun_of_draw_one() -> None:
    plan = pr.plan_commands("full4k")
    assert [c.out_name for c in plan] == [f"{SHORT}-d{d}" for d in (1, 2, 3, 4, 5)] + [
        f"{SHORT}-d1-rerun"]
    assert [c.draw for c in plan] == [1, 2, 3, 4, 5, 1]
    assert [c.items for c in plan] == [629] * 5 + [32]
    assert [c.batch_items for c in plan] == [256] * 5 + [64]
    assert [c.seconds for c in plan] == [5400] * 5 + [1800]
    assert all((c.thinking_cap, c.max_model_len) == (4096, 16384) for c in plan)
    assert [c.ids_file for c in plan] == ["runs/r2-capcheck/gen_ids.txt"] * 5 + [
        "runs/r2-sampled/rerun_ids.txt"]


def test_a_short_plan_limited_to_some_draws() -> None:
    assert [c.out_name for c in pr.plan_commands("full4k", (4, 5))] == [f"{SHORT}-d4",
                                                                         f"{SHORT}-d5"]
    assert [c.out_name for c in pr.plan_commands("full4k", (1,))] == [f"{SHORT}-d1",
                                                                       f"{SHORT}-d1-rerun"]
    assert [c.draw for c in pr.plan_commands("cheap4k", (5, 2))] == [2, 5]


@pytest.mark.parametrize("plan, draws", [("cheap", (4,)), ("full", (1, 4)), ("cheap4k", (6,)),
                                         ("full4k", (5, 6)), ("full4k", ()), ("cheap4k", (1, 1)),
                                         ("full", (0,))])
def test_plan_commands_refuse_draws_outside_the_plan(plan: str, draws: tuple[int, ...]) -> None:
    with pytest.raises(pr.PodRunError):
        pr.plan_commands(plan, draws)


def test_parse_draws_per_plan() -> None:
    assert pr.parse_draws("5,1,3", pr.plan_draws("full4k")) == (1, 3, 5)
    assert pr.parse_draws("1,2,3,4,5", pr.plan_draws("cheap4k")) == (1, 2, 3, 4, 5)
    assert pr.parse_draws("2,1", pr.plan_draws("full")) == (1, 2)
    for text, plan in (("4", "cheap"), ("1,4", "full"), ("6", "cheap4k"), ("1,6", "full4k"),
                       ("1,1", "full4k"), ("", "full4k"), ("0", "cheap4k")):
        with pytest.raises(pr.PodRunError):
            pr.parse_draws(text, pr.plan_draws(plan))


# The command lines


def test_full4k_argv_is_the_long_command_with_the_short_values() -> None:
    command = pr.plan_commands("full4k", (4,))[0]
    argv = pr.monitor_argv("/workspace/venv/bin/python", "/workspace", command, pr.PINNED_REVISION)
    assert argv == [
        "/workspace/venv/bin/python", "/workspace/code/scripts/run_monitor_local.py",
        "--labels-dir", "/workspace/runs/labels27b-full-e3",
        "--pool", "/workspace/runs/twins/pool/pool.jsonl",
        "--out-dir", "/workspace/runs/r2-mon-q35-9b-sampled4k-d4",
        "--model", "Qwen/Qwen3.5-9B", "--revision", "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "--mode", "thinking",
        "--splits", "probe_test", "--gen-ids-file", "runs/r2-capcheck/gen_ids.txt",
        "--thinking-cap", "4096", "--max-model-len", "16384", "--batch-items", "256",
        "--decoding", "qwen-precise", "--draw", "4"]


def test_cheap4k_and_rerun_argv() -> None:
    cheap = pr.monitor_argv("py", "/workspace", pr.plan_commands("cheap4k", (5,))[0],
                            pr.PINNED_REVISION)
    assert _value(cheap, "--out-dir") == f"/workspace/runs/{SHORT}-cheap-d5"
    assert _value(cheap, "--gen-ids-file") == "runs/r2-sampled/cheap_ids.txt"
    assert [_value(cheap, o) for o in ("--thinking-cap", "--max-model-len", "--batch-items",
                                       "--decoding", "--draw")] == [
        "4096", "16384", "256", "qwen-precise", "5"]
    rerun = pr.monitor_argv("py", "/workspace", pr.plan_commands("full4k", (1,))[1],
                            pr.PINNED_REVISION)
    assert _value(rerun, "--out-dir") == f"/workspace/runs/{SHORT}-d1-rerun"
    assert _value(rerun, "--gen-ids-file") == "runs/r2-sampled/rerun_ids.txt"
    assert [_value(rerun, o) for o in ("--thinking-cap", "--max-model-len", "--batch-items",
                                       "--draw")] == ["4096", "16384", "64", "1"]
    # the engine options the greedy reference run used are the monitor's defaults, as for row 43
    assert "--max-num-seqs" not in rerun and "--gpu-memory-utilization" not in rerun
    assert "--seed" not in rerun and "--prompt" not in rerun


def _long_argv(out: str, ids: str, batch: str, draw: int) -> list[str]:
    """The long plans' command line as build 10 wrote it, spelled out."""
    return ["py", "/workspace/code/scripts/run_monitor_local.py",
            "--labels-dir", "/workspace/runs/labels27b-full-e3",
            "--pool", "/workspace/runs/twins/pool/pool.jsonl",
            "--out-dir", f"/workspace/runs/{out}", "--model", "Qwen/Qwen3.5-9B",
            "--revision", pr.PINNED_REVISION, "--mode", "thinking",
            "--splits", "probe_test", "--gen-ids-file", ids,
            "--thinking-cap", "32768", "--max-model-len", "49152", "--batch-items", batch,
            "--decoding", "qwen-precise", "--draw", str(draw)]


def test_the_long_plans_argv_are_unchanged() -> None:
    full_ids, cheap_ids = "runs/r2-capcheck/gen_ids.txt", "runs/r2-sampled/cheap_ids.txt"
    expected = {
        "cheap": [_long_argv(f"{LONG}-cheap-d{d}", cheap_ids, "64", d) for d in (1, 2, 3)],
        "full": [_long_argv(f"{LONG}-d{d}", full_ids, "64", d) for d in (1, 2, 3)]
        + [_long_argv(f"{LONG}-d1-rerun", "runs/r2-sampled/rerun_ids.txt", "32", 1)]}
    for plan, argvs in expected.items():
        got = [pr.monitor_argv("py", "/workspace", c, pr.PINNED_REVISION)
               for c in pr.plan_commands(plan)]
        assert got == argvs
    assert [c.seconds for c in pr.plan_commands("full")] == [18000, 18000, 18000, 3600]
    assert [c.seconds for c in pr.plan_commands("cheap")] == [3600] * 3


@pytest.mark.skipif(not TODAY.is_dir(), reason="the pulled records of 5 Dec 2026 are not here")
@pytest.mark.parametrize("draw", [1, 2, 3])
def test_the_records_of_the_long_cheap_check_match_the_code(draw: int) -> None:
    """The run of 5 Dec 2026 (cheap, draws 1 to 3) is read with the same command and settings."""
    folder = TODAY / f"{LONG}-cheap-d{draw}"
    record = json.loads((folder / cr.CLOUD_RUNS_FILE).read_text(encoding="utf-8").splitlines()[-1])
    command = pr.plan_commands("cheap", (draw,))[0]
    assert record["plan"] == "cheap" and record["ok"] is True
    assert record["argv"] == pr.monitor_argv(record["argv"][0], pr.POD_ROOT, command,
                                             record["revision"])
    assert record["settings"] == pr.settings_of(command)


# Deadlines and the guard's minimum hours


def test_the_guard_outlasts_the_short_plans() -> None:
    assert pr.min_guard_hours(pr.plan_commands("cheap4k")) == pytest.approx(3.0)
    assert pr.min_guard_hours(pr.plan_commands("full4k")) == pytest.approx(8.5)
    assert pr.min_guard_hours(pr.plan_commands("full4k", (1,))) == pytest.approx(2.5)
    assert pr.min_guard_hours(pr.plan_commands("full4k", (2, 3, 4, 5))) == pytest.approx(6.5)
    assert pr.min_guard_hours(pr.plan_commands("full4k", (4, 5))) == pytest.approx(3.5)
    # the long plans keep theirs
    assert pr.min_guard_hours(pr.plan_commands("cheap")) == pytest.approx(3.5)
    assert pr.min_guard_hours(pr.plan_commands("full")) == pytest.approx(16.5)


@pytest.mark.parametrize("plan, draws, hours, ok", [
    ("cheap4k", (1, 2, 3, 4, 5), 3.0, True), ("cheap4k", (1, 2, 3, 4, 5), 2.9, False),
    ("full4k", (1, 2, 3, 4, 5), 8.5, True), ("full4k", (1, 2, 3, 4, 5), 8.4, False),
    ("full4k", (4, 5), 3.5, True), ("full4k", (4, 5), 3.4, False)])
def test_check_settings_enforce_the_short_minimum(tmp_path: Path, plan: str,
                                                   draws: tuple[int, ...], hours: float,
                                                   ok: bool) -> None:
    settings = FakePod(tmp_path).settings(plan=plan, draws=draws, max_hours=hours)
    if ok:
        assert [c.draw for c in pr.check_settings(settings)][:len(draws)] == list(draws)
    else:
        with pytest.raises(pr.PodRunError, match="max-hours"):
            pr.check_settings(settings)


def test_run_id_prefix_of_the_short_plans() -> None:
    assert pr.run_id_prefix("cheap4k", (1, 2, 3, 4, 5)) == "cheap4k-12345-"
    assert pr.run_id_prefix("full4k", (4, 5)) == "full4k-45-"


# The command line on the laptop


def test_cli_check_start_of_the_short_plans(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["check-start", "--plan", "cheap4k", "--max-hours", "3",
                     "--usd-per-hour", "1.39"]) == 0
    assert capsys.readouterr().out.strip() == "cheap4k-12345-"
    assert cli.main(["check-start", "--plan", "full4k", "--draws", "5,4", "--max-hours", "3.5",
                     "--usd-per-hour", "1.39"]) == 0
    assert capsys.readouterr().out.strip() == "full4k-45-"
    assert cli.main(["check-start", "--plan", "full", "--max-hours", "16.5",
                     "--usd-per-hour", "1.39"]) == 0
    assert capsys.readouterr().out.strip() == "full-123-"


@pytest.mark.parametrize("argv", [
    ["--plan", "cheap4k", "--max-hours", "2.9"], ["--plan", "full4k", "--max-hours", "8"],
    ["--plan", "full4k", "--draws", "6", "--max-hours", "8.5"],
    ["--plan", "cheap", "--draws", "4", "--max-hours", "4"],
    ["--plan", "full", "--draws", "1,2,3,4", "--max-hours", "20"]])
def test_cli_check_start_refuses(argv: list[str]) -> None:
    assert cli.main(["check-start", *argv, "--usd-per-hour", "1.39"]) == 1


# The supervisor and its records with a fake monitor


def test_run_plan_cheap4k_records_the_short_setting(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    pod = FakePod(tmp_path)
    monkeypatch.setenv("FAKE_MONITOR", "ok")
    settings = pod.settings(plan="cheap4k", draws=(1, 2, 3, 4, 5), max_hours=3.0)
    assert pr.run_plan(settings, pod.hooks()) == 0
    done = json.loads((pod.root / "logs" / pr.DONE_FILE).read_text(encoding="utf-8"))
    assert done["plan"] == "cheap4k" and done["draws"] == [1, 2, 3, 4, 5] and done["all_ok"]
    assert done["run_id"].startswith("cheap4k-12345-")
    assert [c["out"] for c in done["commands"]] == [f"{SHORT}-cheap-d{d}" for d in range(1, 6)]
    assert pod.guards[0] == (3.0 * 3600, "abc123xyz")
    for draw in range(1, 6):
        out = pod.root / "runs" / f"{SHORT}-cheap-d{draw}"
        record = json.loads((out / cr.CLOUD_RUNS_FILE).read_text().splitlines()[-1])
        assert record["plan"] == "cheap4k" and record["ok"] is True
        assert record["settings"] == {
            "model": "Qwen/Qwen3.5-9B", "mode": "thinking", "splits": "probe_test",
            "decoding": "qwen-precise", "draw": draw, "thinking_cap": 4096,
            "max_model_len": 16384, "batch_items": 256,
            "gen_ids_file": "runs/r2-sampled/cheap_ids.txt", "items": 16,
            "deadline_seconds": 1800}
        assert _value(record["argv"], "--thinking-cap") == "4096"
        assert _value(record["argv"], "--max-model-len") == "16384"
        assert _value(record["argv"], "--batch-items") == "256"
        assert record["argv"][0] == sys.executable
    assert cli.done_state(pod.root) == (True, f"DONE {done['run_id']}: 5 of 5 commands ok")


def test_run_plan_full4k_rerun_records_its_batch(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    pod = FakePod(tmp_path)
    monkeypatch.setenv("FAKE_MONITOR", "ok")
    assert pr.run_plan(pod.settings(plan="full4k", draws=(1,), max_hours=2.5), pod.hooks()) == 0
    record = json.loads((pod.root / "runs" / f"{SHORT}-d1-rerun" / cr.CLOUD_RUNS_FILE)
                        .read_text().splitlines()[-1])
    assert record["settings"]["batch_items"] == 64 and record["settings"]["items"] == 32
    assert record["settings"]["thinking_cap"] == 4096
    assert record["settings"]["max_model_len"] == 16384
    assert record["settings"]["deadline_seconds"] == 1800
    assert cli.main(["finished", "--dir", str(pod.root / "runs" / f"{SHORT}-d1-rerun")]) == 0
