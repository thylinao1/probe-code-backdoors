"""Tests of cloud/runpod/runpod.sh with the short-cap plans (DECISIONS part 2 row 46).

runpod.sh runs with the fake ssh, scp, rsync and sha256sum of tests/test_runpod_sh.py. No test needs
a GPU, ssh, Runpod or the network."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pcb import cloudrun as cr
from test_runpod_sh import FakeWorld, _done_dir, _pulled_run

SHORT = "r2-mon-q35-9b-sampled4k"


@pytest.mark.parametrize("plan, draws, sent, hours", [
    ("cheap4k", None, "1,2,3,4,5", "3"), ("full4k", None, "1,2,3,4,5", "8.5"),
    ("full4k", "5,4", "5,4", "3.5"), ("cheap4k", "1", "1", "1")])
def test_start_launches_a_short_plan(tmp_path: Path, plan: str, draws: str | None, sent: str,
                                     hours: str) -> None:
    world = FakeWorld(tmp_path)
    world.fake_supervisor()
    done = world.run("start", "1.2.3.4", "40022", plan, *([draws] if draws else []), hours,
                     "1.39")
    assert done.returncode == 0, done.stderr
    launched = (world.pod / "supervisor-args").read_text()
    assert f"--plan {plan} --draws {sent} --max-hours {hours} --usd-per-hour 1.39" in launched
    assert f"began run {plan}-" in done.stdout


def test_start_keeps_the_long_plans_default_draws(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    world.fake_supervisor()
    done = world.run("start", "1.2.3.4", "40022", "cheap", "3.5", "1.39")
    assert done.returncode == 0, done.stderr
    launched = (world.pod / "supervisor-args").read_text()
    assert "--plan cheap --draws 1,2,3 --max-hours 3.5" in launched


@pytest.mark.parametrize("args", [
    ("cheap4k", "6", "3", "1.39"), ("full4k", "1,6", "9", "1.39"), ("full4k", "0", "9", "1.39"),
    ("cheap", "4", "4", "1.39"), ("full", "1,2,3,4", "20", "1.39"), ("full4k", "1,1", "9", "1.39"),
    ("cheap4k", "2.9", "1.39"), ("full4k", "8", "1.39"), ("full4k", "4,5", "3", "1.39"),
    ("full8k", "9", "1.39"), ("cheap4k", "49", "1.39")])
def test_bad_short_starts_make_no_call(tmp_path: Path, args: tuple[str, ...]) -> None:
    world = FakeWorld(tmp_path)
    done = world.run("start", "1.2.3.4", "22", *args)
    assert done.returncode != 0 and world.lines() == []


def test_pull_takes_the_sampled4k_folders(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    names = [f"{SHORT}-cheap-d5", f"{SHORT}-d3", f"{SHORT}-d1-rerun", "r2-mon-q35-9b-sampled-d1"]
    for name in names:
        world.pod_run(name, {"scores.jsonl": f"{name}\n", "logs/runpod-x.log": "log\n"})
    world.pod_run("r2-mon-q35-9b-thinking", {"scores.jsonl": "greedy\n"})
    (world.pod / "logs").mkdir()
    (world.pod / "logs" / "CURRENT").write_text("cheap4k-12345-20261205T110000Z\n")
    done = world.run("pull", "1.2.3.4", "40022")
    assert done.returncode == 0, done.stderr
    runs = world.transfer / "runpod" / "abc123xyz" / "runs"
    for name in names:
        assert (runs / name / "scores.jsonl").read_text() == f"{name}\n"
        assert (runs / name / "logs" / "runpod-x.log").is_file()
    assert not (runs / "r2-mon-q35-9b-thinking").exists()


def test_push_cluster_accepts_the_sampled4k_folders(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    for name in (f"{SHORT}-cheap-d4", f"{SHORT}-d5", f"{SHORT}-d1-rerun"):
        _pulled_run(world, name)
        done = world.run("push-cluster", name)
        assert done.returncode == 0, done.stderr
        assert (world.home / "pcb" / "runs" / name / "scores.jsonl").read_text() == "s\n"


def test_push_cluster_refuses_an_unfinished_sampled4k_run(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    folder = _pulled_run(world, f"{SHORT}-d2")
    (folder / cr.CLOUD_RUNS_FILE).write_text(json.dumps({"ok": False}) + "\n")
    assert world.run("push-cluster", f"{SHORT}-d2").returncode != 0
    assert world.lines() == []


def test_watch_ends_when_the_short_plan_is_done(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    _done_dir(world.pod, "full4k-12345-20261205T110000Z", "full4k-12345-20261205T110000Z")
    world.pod_run(f"{SHORT}-d1", {"scores.jsonl": "a\nb\n"})
    deadline = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(timespec="seconds")
    done = world.run("watch", "1.2.3.4", "22", "1", deadline)
    assert done.returncode == 0, done.stderr
    assert "DONE full4k-12345-20261205T110000Z" in done.stdout


def test_status_shows_the_short_plan_log(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    world.pod_run(f"{SHORT}-cheap-d2",
                  {"logs/runpod-20261205T110000Z.log": "2 of 16 items scored\n"})
    done = world.run("status", "1.2.3.4", "22")
    assert done.returncode == 0, done.stderr
    assert f"runs/{SHORT}-cheap-d2/logs/runpod-20261205T110000Z.log" in done.stdout
    assert "2 of 16 items scored" in done.stdout
