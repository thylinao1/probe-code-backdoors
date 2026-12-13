"""Tests of pcb.podrun (the Runpod supervisor of the sampled draws) and of cloud/runpod/runpod.sh.

No test needs a GPU, ssh, Runpod or the network: the supervisor runs a fake monitor script with
the test's Python, and runpod.sh runs with fake ssh, scp, rsync and sha256sum programs on PATH
(the fake rsync calls the real /usr/bin/rsync on local folders).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pcb import cloudrun as cr
from pcb import podrun as pr

ROOT = Path(__file__).resolve().parents[1]
RUNPOD = ROOT / "cloud" / "runpod"
COMMIT = "a" * 40


def _script():  # scripts/podrun.py, the command line and the machine hooks
    spec = importlib.util.spec_from_file_location("podrun_script", ROOT / "scripts" / "podrun.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _script()
A100 = cr.GpuInfo("NVIDIA A100-SXM4-80GB", 81920, "580.95.05")


# Plans and command lines


def test_cheap_plan_is_three_draws_on_the_cheap_items() -> None:
    plan = pr.plan_commands("cheap")
    assert [c.out_name for c in plan] == [f"r2-mon-q35-9b-sampled-cheap-d{d}" for d in (1, 2, 3)]
    assert [c.draw for c in plan] == [1, 2, 3]
    assert all(c.ids_file == pr.CHEAP_IDS_FILE and c.items == 16 and c.batch_items == 64
               for c in plan)


def test_full_plan_is_three_draws_then_the_rerun_of_draw_one() -> None:
    plan = pr.plan_commands("full")
    assert [c.out_name for c in plan] == ["r2-mon-q35-9b-sampled-d1", "r2-mon-q35-9b-sampled-d2",
                                          "r2-mon-q35-9b-sampled-d3",
                                          "r2-mon-q35-9b-sampled-d1-rerun"]
    assert [c.draw for c in plan] == [1, 2, 3, 1]
    assert [c.batch_items for c in plan] == [64, 64, 64, 32]
    assert [c.items for c in plan] == [629, 629, 629, 32]
    assert plan[0].ids_file == "runs/r2-capcheck/gen_ids.txt"
    assert plan[3].ids_file == pr.RERUN_IDS_FILE


def test_a_plan_limited_to_some_draws() -> None:
    assert [c.out_name for c in pr.plan_commands("full", (2, 3))] == [
        "r2-mon-q35-9b-sampled-d2", "r2-mon-q35-9b-sampled-d3"]
    assert [c.out_name for c in pr.plan_commands("full", (1,))] == [
        "r2-mon-q35-9b-sampled-d1", "r2-mon-q35-9b-sampled-d1-rerun"]
    assert [c.draw for c in pr.plan_commands("cheap", (3,))] == [3]
    with pytest.raises(pr.PodRunError):
        pr.plan_commands("smoke")
    with pytest.raises(pr.PodRunError):
        pr.plan_commands("full", ())


def test_parse_draws() -> None:
    assert [pr.parse_draws(t) for t in ("1,2,3", "3,1", "2")] == [(1, 2, 3), (1, 3), (2,)]
    for text in ("", "0", "4", "1,1", "a", "1,,2", "1-3", " 1"):
        with pytest.raises(pr.PodRunError):
            pr.parse_draws(text)


def test_monitor_argv_is_the_cluster_command_with_the_sampled_options() -> None:
    command = pr.plan_commands("full", (2,))[0]
    argv = pr.monitor_argv("/workspace/venv/bin/python", "/workspace", command, pr.PINNED_REVISION)
    assert argv == [
        "/workspace/venv/bin/python", "/workspace/code/scripts/run_monitor_local.py",
        "--labels-dir", "/workspace/runs/labels27b-full-e3",
        "--pool", "/workspace/runs/twins/pool/pool.jsonl",
        "--out-dir", "/workspace/runs/r2-mon-q35-9b-sampled-d2",
        "--model", "Qwen/Qwen3.5-9B", "--revision", "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "--mode", "thinking",
        "--splits", "probe_test", "--gen-ids-file", "runs/r2-capcheck/gen_ids.txt",
        "--thinking-cap", "32768", "--max-model-len", "49152", "--batch-items", "64",
        "--decoding", "qwen-precise", "--draw", "2"]


def test_monitor_argv_of_the_rerun_and_a_bad_revision() -> None:
    rerun = pr.plan_commands("full", (1,))[1]
    argv = pr.monitor_argv("py", "/workspace", rerun, pr.PINNED_REVISION)
    assert argv[argv.index("--batch-items") + 1] == "32"
    assert argv[argv.index("--draw") + 1] == "1"
    assert argv[argv.index("--gen-ids-file") + 1] == pr.RERUN_IDS_FILE
    with pytest.raises(pr.PodRunError):
        pr.monitor_argv("py", "/workspace", rerun, "b" * 40)


def test_monitor_env_mirrors_the_sbatch_file_and_caps_threads() -> None:
    base = {"PATH": "/usr/bin", "VLLM_BATCH_INVARIANT": "1", "RUNPOD_API_KEY": "secret",
            "HF_TOKEN": "t", "RUNPOD_POD_ID": "abc"}
    env, removed = pr.monitor_env(base, "/workspace", 8)
    assert env["PYTHONPATH"] == "/workspace/code/src"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["VLLM_CACHE_ROOT"] == "/workspace/cache/vllm"
    assert env["TRITON_CACHE_DIR"] == "/workspace/cache/triton"
    assert env["HF_HUB_CACHE"] == "/workspace/hf/hub" and env["HF_HUB_OFFLINE"] == "1"
    assert all(env[name] == "8" for name in pr.THREAD_VARIABLES)
    assert env["PATH"] == "/usr/bin" and env["RUNPOD_POD_ID"] == "abc"
    for name in ("VLLM_BATCH_INVARIANT", "RUNPOD_API_KEY", "HF_TOKEN"):
        assert name not in env and name in removed


# The thread cap from the cgroup


@pytest.mark.parametrize("cpu_max, cap", [("800000 100000\n", 8), ("2720000 100000", 27),
                                          ("50000 100000", 1)])
def test_cpu_limit_from_cpu_max(cpu_max: str, cap: int) -> None:
    assert cli.cpu_limit(cpu_max, None, None, 128)[0] == cap


def test_cpu_limit_without_a_quota_and_from_cgroup_v1() -> None:
    assert cli.cpu_limit("max 100000", None, None, 12) == (12, "cpu.max has no quota; visible cores")
    assert cli.cpu_limit(None, "400000", "100000", 96)[0] == 4
    assert cli.cpu_limit(None, "-1", "100000", 6)[0] == 6
    for bad in (("", None, None), ("x 100000", None, None), ("100 0", None, None),
                (None, None, None), (None, "1", None)):
        with pytest.raises(pr.PodRunError):
            cli.cpu_limit(*bad, 4)


# The guard


def _environ(**extra: str) -> bytes:
    values = {"RUNPOD_POD_ID": "abc123xyz", "RUNPOD_API_KEY": "rpa_x", "PATH": "/usr/bin", **extra}
    return b"".join(f"{k}={v}".encode() + b"\0" for k, v in values.items())


def test_parse_proc_environ_and_guard_problems() -> None:
    environ = cli.parse_proc_environ(_environ(EMPTY=""))
    assert environ["RUNPOD_POD_ID"] == "abc123xyz" and environ["EMPTY"] == ""
    assert pr.guard_problems(environ, "/usr/bin/runpodctl") == []
    assert any("runpodctl" in p for p in pr.guard_problems(environ, None))
    no_key = {k: v for k, v in environ.items() if k != "RUNPOD_API_KEY"}
    assert any("RUNPOD_API_KEY" in p for p in pr.guard_problems(no_key, "/usr/bin/runpodctl"))
    bad_id = {**environ, "RUNPOD_POD_ID": "a b"}
    assert any("RUNPOD_POD_ID" in p for p in pr.guard_problems(bad_id, "/usr/bin/runpodctl"))


def test_guard_argv_stops_this_pod_after_the_delay() -> None:
    argv = pr.guard_argv(7200, "abc123xyz")
    assert argv[:2] == ["sh", "-c"]
    assert 'runpodctl pod stop "$2"' in argv[2] and "sleep" in argv[2]
    assert 'runpodctl stop pod "$2"' in argv[2]  # runpodctl 1.x (Runpod's image of 5 Dec 2026)
    assert argv[3] == pr.GUARD_TAG and argv[4:] == ["7200", "abc123xyz", str(pr.GUARD_TRIES),
                                                   str(pr.GUARD_PAUSE_SECONDS)]
    assert "remove" not in argv[2] and "delete" not in argv[2]
    assert pr.is_guard_cmdline("\0".join(argv).encode() + b"\0")
    assert not pr.is_guard_cmdline(b"python\0podrun.py\0")
    for seconds, pod in ((0, "abc"), (-1, "abc"), (10, "a;b"), (10, "")):
        with pytest.raises(pr.PodRunError):
            pr.guard_argv(seconds, pod)


def test_the_guard_retries_a_failed_stop(tmp_path: Path) -> None:
    """Finding 6: one failed API call must not leave the pod billing."""
    (tmp_path / "bin").mkdir()
    ctl = tmp_path / "bin" / "runpodctl"
    ctl.write_text(f'#!/bin/sh\necho "$*" >> "{tmp_path}/stops"\nn=$(wc -l < "{tmp_path}/stops")\n'
                   f'[ $n -ge "${{FAKE_STOP_AT:-3}}" ]\n')
    ctl.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    done = subprocess.run(pr.guard_argv(1, "abc123xyz", tries=5, pause=0), env=env, timeout=60)
    assert done.returncode == 0
    assert (tmp_path / "stops").read_text().splitlines() == [
        "pod stop abc123xyz", "stop pod abc123xyz", "pod stop abc123xyz"]
    (tmp_path / "stops").unlink()
    env_fail = {**env, "FAKE_STOP_AT": "100"}
    done = subprocess.run(pr.guard_argv(1, "abc123xyz", tries=2, pause=0), env=env_fail, timeout=60)
    assert done.returncode == 1 and len((tmp_path / "stops").read_text().splitlines()) == 4


def test_the_guard_works_with_runpodctl_1_syntax(tmp_path: Path) -> None:
    """runpodctl 1.14.15 (Runpod's official image on 5 Dec 2026) has 'stop pod', not 'pod stop'."""
    (tmp_path / "bin").mkdir()
    ctl = tmp_path / "bin" / "runpodctl"
    ctl.write_text(f'#!/bin/sh\necho "$*" >> "{tmp_path}/stops"\n[ "$1" = stop ] && [ "$2" = pod ]\n')
    ctl.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    done = subprocess.run(pr.guard_argv(1, "abc123xyz", tries=3, pause=0), env=env, timeout=60)
    assert done.returncode == 0
    assert (tmp_path / "stops").read_text().splitlines() == ["pod stop abc123xyz", "stop pod abc123xyz"]


def _ctl_that_needs_home(tmp_path: Path) -> Path:
    """A runpodctl 1.x that, like 1.14.15 on the pod of 5 Dec 2026, refuses to run without HOME."""
    (tmp_path / "bin").mkdir()
    ctl = tmp_path / "bin" / "runpodctl"
    ctl.write_text("#!/bin/sh\n[ -n \"$HOME\" ] || { echo 'Error: $HOME is not defined' >&2; exit 1; }\n"
                   f'[ -n "$RUNPOD_API_KEY" ] || exit 1\necho "$*" >> "{tmp_path}/calls"\n'
                   '[ "$1" = stop ] || [ "$1" = get ]\n')
    ctl.chmod(0o755)
    return ctl


def test_the_guard_environment_holds_home(tmp_path: Path) -> None:
    """The setup of 5 Dec 2026 failed with '$HOME is not defined': the guard's environment held
    only PATH, the key and the pod id, so its runpodctl could not have stopped the pod."""
    ctl = _ctl_that_needs_home(tmp_path)
    environ = {"RUNPOD_API_KEY": "k", "RUNPOD_POD_ID": "abc123xyz", "HOME": "/root"}
    path = f"{ctl.parent}:{os.environ['PATH']}"
    env = cli.guard_env(environ, "abc123xyz", base={"PATH": path})
    assert env == {"PATH": path, "HOME": "/root", "RUNPOD_API_KEY": "k", "RUNPOD_POD_ID": "abc123xyz"}
    done = subprocess.run(pr.guard_argv(1, "abc123xyz", tries=1, pause=0), env=env, timeout=60)
    assert done.returncode == 0
    assert (tmp_path / "calls").read_text().splitlines() == ["pod stop abc123xyz", "stop pod abc123xyz"]
    assert cli.guard_env({"RUNPOD_API_KEY": "k"}, "abc123xyz", base={})["HOME"] == "/root"
    assert cli.guard_env(environ, "abc123xyz", base={"HOME": "/home/x"})["HOME"] == "/home/x"


def test_the_setup_check_runs_runpodctl_with_the_guard_environment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctl = _ctl_that_needs_home(tmp_path)
    monkeypatch.setenv("PATH", f"{ctl.parent}:{os.environ['PATH']}")
    monkeypatch.delenv("HOME", raising=False)
    environ = {"RUNPOD_API_KEY": "k", "RUNPOD_POD_ID": "abc123xyz"}
    assert cli._runpodctl_works(environ, "abc123xyz") == str(ctl)
    assert (tmp_path / "calls").read_text().splitlines() == [
        "pod stop --help", "stop pod --help", "pod get abc123xyz", "get pod abc123xyz"]


def test_the_setup_check_accepts_a_key_that_may_not_read_its_pod(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """5 Dec 2026: the pod-scoped key of Runpod's image stops its pod (a guard fired) but 'get pod'
    answers 'Error: Unauthorized'. That answer shows the tool, HOME, the key and the API at work;
    any other failure of the read still refuses."""
    (tmp_path / "bin").mkdir()
    ctl, answer = tmp_path / "bin" / "runpodctl", tmp_path / "answer"
    ctl.write_text('#!/bin/sh\n[ "$1" = pod ] && { echo "Error: unknown command" >&2; exit 1; }\n'
                   '[ "$2" = pod ] && [ "$3" = --help ] && exit 0\n'
                   f'echo "Error: $(cat "{answer}")" >&2\nexit 1\n')
    ctl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ctl.parent}:{os.environ['PATH']}")
    environ = {"RUNPOD_API_KEY": "k", "RUNPOD_POD_ID": "abc123xyz"}
    answer.write_text("Unauthorized")
    assert cli._runpodctl_works(environ, "abc123xyz") == str(ctl)
    for error in ("API key not found", "$HOME is not defined", "dial tcp: no such host"):
        answer.write_text(error)
        with pytest.raises(pr.PodRunError, match="runpodctl failed"):
            cli._runpodctl_works(environ, "abc123xyz")


# The exit judgement of monitor_local.sbatch


def _summary(tmp_path: Path, **fields: object) -> Path:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"items": 3, "scored": 3, "no_score": 0, "prompt_too_long": 0,
                                "missing": 0, **fields}), encoding="utf-8")
    return path


def test_judge_monitor_exit(tmp_path: Path) -> None:
    path = _summary(tmp_path)
    assert pr.judge_monitor_exit(0, path) == pr.Judgement(True, pr.JUDGED_COMPLETE, 0)
    assert pr.judge_monitor_exit(134, path).ok and pr.judge_monitor_exit(137, path).sbatch_exit == 137
    assert pr.judge_monitor_exit(2, path) == pr.Judgement(False, "exit code 2", 2)
    assert pr.judge_monitor_exit(0, tmp_path / "none.json").sbatch_exit == 3
    for fields in ({"missing": 1}, {"prompt_too_long": 2}):
        judged = pr.judge_monitor_exit(0, _summary(tmp_path, **fields))
        assert not judged.ok and judged.sbatch_exit == 3
    # the sbatch file's Python check crashes (exit 1) on unreadable JSON or a missing key
    path.write_text("{", encoding="utf-8")
    assert pr.judge_monitor_exit(0, path).sbatch_exit == 1
    for key in ("items", "scored", "no_score", "prompt_too_long", "missing"):  # finding 8
        fields = {k: 0 for k in ("items", "scored", "no_score", "prompt_too_long", "missing")}
        del fields[key]
        path.write_text(json.dumps(fields), encoding="utf-8")
        assert pr.judge_monitor_exit(0, path) == pr.Judgement(
            False, f"summary.json has no key {key}", 1)


# CUDA, setup record


SMI = """+-----------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.05    Driver Version: 580.95.05    CUDA Version: 13.0     |
"""


def test_parse_cuda_version() -> None:
    assert cli.parse_cuda_version(SMI) == "13.0"
    for ok in ("13.0", "13.1"):
        pr.check_cuda_floor(ok)
    with pytest.raises(pr.PodRunError):
        pr.check_cuda_floor("12.9")
    with pytest.raises(pr.PodRunError):
        cli.parse_cuda_version("no version here")


def _setup(**over: object) -> dict:
    record = cli.setup_record(
        commit=COMMIT, pod_id="abc123xyz", gpu=A100, cuda_driver="13.0", torch_cuda="13.0",
        python_version=pr.PYTHON_VERSION, uv_version="uv 0.11.16", versions={"vllm": "0.28.0"},
        env_diff={"missing": [], "different": [], "extra": []}, runpodctl="/usr/bin/runpodctl",
        threads=(8, "cpu.max"), runner_sha256={"pod_setup.sh": "f" * 64},
        moment=datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc))
    record.update(over)
    return record


def test_setup_record_round_trip() -> None:
    record = _setup()
    assert record["ok"] is True and record["time"]["sgt"].startswith("2026-12-05T16:00")
    assert pr.read_setup_record(json.dumps(record), COMMIT)["pod_id"] == "abc123xyz"


@pytest.mark.parametrize("over", [{"ok": False}, {"commit": "b" * 40}, {"python": "3.12.13"},
                                  {"gpu": {"name": "NVIDIA H100", "memory_mib": 81559,
                                           "driver": "x"}}])
def test_read_setup_record_refuses(over: dict) -> None:
    with pytest.raises(pr.PodRunError):
        pr.read_setup_record(json.dumps(_setup(**over)), COMMIT)


def test_read_setup_record_refuses_bad_text() -> None:
    record = _setup()
    del record["uv"]
    for text in ("{", "[]", json.dumps(record)):
        with pytest.raises(pr.PodRunError):
            pr.read_setup_record(text, COMMIT)


# The run record and the DONE file


def _facts(**over: object) -> pr.RunFacts:
    start = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)
    values = dict(command=pr.plan_commands("cheap", (2,))[0], argv=["py", "x"], plan="cheap",
                  run_id="cheap-2-20261205T080000Z", pod_id="abc123xyz", gpu=A100,
                  setup=_setup(), revision=pr.PINNED_REVISION, start=start,
                  end=start + timedelta(hours=1, minutes=30), exit_status=0,
                  judgement=pr.Judgement(True, pr.JUDGED_COMPLETE, 0), stop="",
                  usd_per_hour=1.6, removed_env=("RUNPOD_API_KEY",), threads=(8, "cpu.max"),
                  ids_sha256="e" * 64, pool_sha256="d" * 64, batches=[[10.0, "16 of 16 items scored"]],
                  runpod_env={"RUNPOD_POD_ID": "abc123xyz"})
    values.update(over)
    return pr.RunFacts(**values)


def test_pod_record() -> None:
    record = pr.pod_record(_facts())
    assert record["provider"] == "runpod" and record["pod_id"] == "abc123xyz"
    assert record["gpu"]["name"] == A100.name and record["commit"] == COMMIT
    assert record["start"]["sgt"] == "2026-12-05T16:00:00+08:00"
    assert record["wall_seconds"] == 5400 and record["exit_status"] == 0
    assert record["ok"] is True and record["sbatch_exit"] == 0
    assert record["cost_estimate"]["usd"] == pytest.approx(2.4)
    assert record["settings"]["draw"] == 2 and record["settings"]["decoding"] == "qwen-precise"
    assert record["settings"]["thinking_cap"] == 32768 and record["settings"]["batch_items"] == 64
    assert record["versions"] == {"vllm": "0.28.0"} and record["python"] == pr.PYTHON_VERSION
    env = {"RUNPOD_POD_ID": "p", "RUNPOD_API_KEY": "k", "RUNPOD_GPU_COUNT": "1", "PATH": "/x"}
    assert pr.runpod_environment(env) == {"RUNPOD_GPU_COUNT": "1", "RUNPOD_POD_ID": "p"}


def test_pod_record_of_a_stopped_run() -> None:
    record = pr.pod_record(_facts(stop="stall", judgement=pr.Judgement(False, "exit code 143", 143)))
    assert record["ok"] is False and record["watchdog_stopped"] is True
    assert record["reason"].startswith("stopped by the stall watchdog")
    with pytest.raises(pr.PodRunError):
        pr.pod_record(_facts(end=datetime(2026, 12, 5, 7, 0, tzinfo=timezone.utc)))


def _done_dir(tmp_path: Path, current: str, done_id: str | None) -> Path:
    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / pr.CURRENT_FILE).write_text(current + "\n", encoding="utf-8")
    if done_id is not None:
        start = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)
        done = pr.done_record(done_id, "cheap", (1,), [{"out": "x", "ok": True}], start, start, "")
        (logs / pr.DONE_FILE).write_text(json.dumps(done), encoding="utf-8")
    return tmp_path


def test_done_state(tmp_path: Path) -> None:
    states = [cli.done_state(_done_dir(tmp_path / n, "run-2", d))[0]
              for n, d in (("a", "run-2"), ("b", "run-1"), ("c", None))]
    assert states == [True, False, False] and cli.done_state(tmp_path / "nothing")[0] is False


def test_done_record_lists_every_command() -> None:
    start = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)
    done = pr.done_record("r", "full", (1, 2), [{"ok": True}, {"ok": False}], start,
                          start + timedelta(minutes=1), "")
    assert done["all_ok"] is False and len(done["commands"]) == 2 and done["draws"] == [1, 2]
    refused = pr.done_record("r", "full", (1,), [], start, start, "no setup.ok")
    assert refused["all_ok"] is False and refused["refused"] == "no setup.ok"


# Hash lists, item lists and the deadline


def test_parse_sha_lines_and_verify_tree(tmp_path: Path) -> None:
    (tmp_path / "runs" / "a").mkdir(parents=True)
    (tmp_path / "runs" / "a" / "x.txt").write_text("x\n")
    digest = hashlib.sha256(b"x\n").hexdigest()
    expected = cli.parse_sha_lines(f"{digest}  runs/a/x.txt\n")
    assert cli.verify_tree(expected, tmp_path, exact=False) == []
    (tmp_path / "extra.txt").write_text("e")
    assert cli.verify_tree(expected, tmp_path, exact=False) == []
    assert any("extra.txt" in p for p in cli.verify_tree(expected, tmp_path, exact=True))
    (tmp_path / "runs" / "a" / "x.txt").write_text("changed")
    assert cli.verify_tree(expected, tmp_path, exact=False)
    assert cli.parse_sha_lines(f"{digest}  ./a/b\n") == {"a/b": digest}
    for bad in (f"{digest}  ../x\n", f"{digest}  /abs\n", f"{'z' * 64}  x\n", "x\n",
                f"{digest}  a\n{digest}  ./a\n"):
        with pytest.raises(pr.PodRunError):
            cli.parse_sha_lines(bad)


def _ids(root: Path, name: str, ids: list[str]) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")


def _write_ids(root: Path) -> list[str]:
    full = [f"g{i}" for i in range(pr.FULL_ITEMS)]
    _ids(root, pr.FULL_IDS_FILE, full)
    _ids(root, pr.CHEAP_IDS_FILE, full[:pr.CHEAP_ITEMS])
    _ids(root, pr.RERUN_IDS_FILE, full[-pr.RERUN_ITEMS:])
    return full


def test_check_ids(tmp_path: Path) -> None:
    full = _write_ids(tmp_path)
    assert pr.check_ids(tmp_path, pr.plan_commands("full")) == []
    assert pr.check_ids(tmp_path, pr.plan_commands("cheap")) == []
    _ids(tmp_path, pr.CHEAP_IDS_FILE, full[:15])
    assert any("15" in p for p in pr.check_ids(tmp_path, pr.plan_commands("cheap")))
    _ids(tmp_path, pr.CHEAP_IDS_FILE, full[:15] + ["not-in-the-list"])
    assert any("not-in-the-list" in p for p in pr.check_ids(tmp_path, pr.plan_commands("cheap")))
    _ids(tmp_path, pr.RERUN_IDS_FILE, full[:31] + full[:1])
    assert any("twice" in p for p in pr.check_ids(tmp_path, pr.plan_commands("full", (1,))))
    (tmp_path / pr.FULL_IDS_FILE).unlink()
    assert pr.check_ids(tmp_path, pr.plan_commands("full", (2,)))


def test_deadline_epoch() -> None:
    now = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc).timestamp()
    assert cli.deadline_epoch("2026-12-05T18:00+08:00", now) == now + 7200
    for bad in ("2026-12-05T18:00", "2026-12-05T15:00+08:00", "2026-12-09T18:00+08:00", "x"):
        with pytest.raises(pr.PodRunError):
            cli.deadline_epoch(bad, now)


# The supervisor end to end with a fake monitor script

FAKE_MONITOR = """import json, os, sys, time
args = sys.argv[1:]
out = args[args.index("--out-dir") + 1]
os.makedirs(out, exist_ok=True)
behaviour = os.environ.get("FAKE_MONITOR", "ok")
if behaviour == "hang":
    print("loading", flush=True)
    time.sleep(30)
while behaviour == "repeat":  # a vLLM worker hang repeats one warning
    print("No available shared memory broadcast block found in 60 seconds", flush=True)
    time.sleep(0.05)
ids = [l for l in open(args[args.index("--gen-ids-file") + 1]) if l.strip()]
with open(os.path.join(out, "scores.jsonl"), "a") as handle:
    handle.write(json.dumps({"argv": args, "threads": os.environ.get("OMP_NUM_THREADS")}) + "\\n")
print(f"2026-12-05 INFO {len(ids)} of {len(ids)} items scored", flush=True)
missing = 1 if behaviour == "incomplete" else 0
json.dump({"items": len(ids), "scored": len(ids), "no_score": 0, "prompt_too_long": 0,
           "missing": missing}, open(os.path.join(out, "summary.json"), "w"))
open(os.path.join(out, "summary.md"), "w").write("summary\\n")
sys.exit(2 if missing else 0)
"""


class FakePod:
    """A /workspace folder with setup.ok, code, inputs and a weights snapshot."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "workspace"
        code = self.root / "code"
        (code / "scripts").mkdir(parents=True)
        (code / "scripts" / "run_monitor_local.py").write_text(FAKE_MONITOR, encoding="utf-8")
        (code / "COMMIT").write_text(COMMIT + "\n", encoding="utf-8")
        labels = self.root / "runs" / pr.LABEL_RUN
        labels.mkdir(parents=True)
        for name in ("labels.jsonl", "summary.json"):
            (labels / name).write_text("{}\n", encoding="utf-8")
        pool = self.root / pr.POOL_FILE
        pool.parent.mkdir(parents=True)
        pool.write_text("pool\n", encoding="utf-8")
        _write_ids(self.root)
        (self.root / "data").mkdir()
        (self.root / "data" / pr.REVISION_FILE).write_text(pr.PINNED_REVISION + "\n")
        snap = cr.snapshot_dir(str(self.root / "hf" / "hub"), pr.MODEL, pr.PINNED_REVISION)
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}")
        (snap / "model.safetensors").write_text("w")
        (self.root / pr.SETUP_OK).write_text(json.dumps(_setup()), encoding="utf-8")
        self.guards: list[tuple[float, str]] = []
        self.cancelled = 0

    def hooks(self) -> pr.Hooks:
        def start_guard(seconds: float, pod_id: str, environ: dict, log: Path) -> int:
            self.guards.append((seconds, pod_id))
            return 4242

        def cancel(root: Path) -> list[int]:
            self.cancelled += 1
            return []

        return pr.Hooks(check_gpu=lambda: A100, torch_ok=lambda env: True,
                        check_env=lambda env: {"missing": [], "different": [], "extra": []},
                        start_guard=start_guard, cancel_guards=cancel,
                        proc_environ=lambda: cli.parse_proc_environ(_environ()),
                        runpodctl=lambda: "/usr/bin/runpodctl", threads=lambda: (8, "cpu.max"),
                        check_volume=lambda root: None)

    def settings(self, plan: str = "cheap", draws: tuple[int, ...] = (1, 2, 3),
                 **over: object) -> pr.RunSettings:
        values = dict(root=self.root, plan=plan, draws=draws, max_hours=6.0, usd_per_hour=1.5,
                      python=sys.executable, done_grace_seconds=3600, stall_seconds=60.0,
                      poll_seconds=0.05)
        values.update(over)
        return pr.RunSettings(**values)


def _read_done(root: Path) -> dict:
    return json.loads((root / "logs" / pr.DONE_FILE).read_text(encoding="utf-8"))


def test_run_plan_runs_every_command_and_writes_done(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    pod = FakePod(tmp_path)
    monkeypatch.setenv("FAKE_MONITOR", "ok")
    assert pr.run_plan(pod.settings(), pod.hooks()) == 0
    done = _read_done(pod.root)
    current = (pod.root / "logs" / pr.CURRENT_FILE).read_text(encoding="utf-8").strip()
    assert done["run_id"] == current and done["all_ok"] is True
    assert [c["out"] for c in done["commands"]] == [c.out_name for c in pr.plan_commands("cheap")]
    assert pod.guards == [(6 * 3600, "abc123xyz"), (3600, "abc123xyz")] and pod.cancelled == 1
    for command in pr.plan_commands("cheap"):
        out = pod.root / "runs" / command.out_name
        record = json.loads((out / cr.CLOUD_RUNS_FILE).read_text().splitlines()[-1])
        assert record["ok"] is True and record["provider"] == "runpod"
        assert record["argv"][-2:] == ["--draw", str(command.draw)]
        assert record["batches"] and record["threads"]["cap"] == 8
        scores = json.loads((out / "scores.jsonl").read_text().splitlines()[-1])
        assert scores["threads"] == "8"
        assert list((out / "logs").glob("runpod-*.log"))
    assert cli.done_state(pod.root)[0] is True
    assert not (pod.root / "logs" / pr.LOCK_NAME).exists()


def test_run_plan_continues_after_a_failed_command(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    pod = FakePod(tmp_path)
    monkeypatch.setenv("FAKE_MONITOR", "incomplete")
    assert pr.run_plan(pod.settings(draws=(1, 2)), pod.hooks()) == 1
    done = _read_done(pod.root)
    assert done["all_ok"] is False
    assert [(c["ok"], c["sbatch_exit"]) for c in done["commands"]] == [(False, 2), (False, 2)]


def test_run_plan_refuses_without_a_working_guard(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    pod = FakePod(tmp_path)
    hooks = pod.hooks()
    no_ctl = pr.Hooks(**{**hooks.__dict__, "runpodctl": lambda: None})
    assert pr.run_plan(pod.settings(), no_ctl) == 1
    assert pod.guards == [] and not (pod.root / "runs" / "r2-mon-q35-9b-sampled-cheap-d1").exists()
    assert "runpodctl" in _read_done(pod.root)["refused"]


def test_run_plan_refuses_a_bad_setup_and_wrong_items(tmp_path: Path) -> None:
    pod = FakePod(tmp_path)
    (pod.root / pr.SETUP_OK).write_text(json.dumps(_setup(commit="b" * 40)))
    assert pr.run_plan(pod.settings(), pod.hooks()) == 1
    assert "commit" in _read_done(pod.root)["refused"]
    pod = FakePod(tmp_path / "second")
    _ids(pod.root, pr.CHEAP_IDS_FILE, ["g1"])
    assert pr.run_plan(pod.settings(), pod.hooks()) == 1
    assert "cheap" in _read_done(pod.root)["refused"]
    # the guard runs before the checks; a refused run also gets the stop after DONE
    assert pod.guards == [(6 * 3600, "abc123xyz"), (3600, "abc123xyz")]


def test_run_plan_refuses_a_second_supervisor(tmp_path: Path) -> None:
    pod = FakePod(tmp_path)
    lock = pod.root / "logs" / pr.LOCK_NAME
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    with pytest.raises(pr.PodRunError):
        pr.run_plan(pod.settings(), pod.hooks())


@pytest.mark.parametrize("over", [{"max_hours": 0.0}, {"max_hours": 100.0},
                                  {"usd_per_hour": 0.0}, {"usd_per_hour": 50.0},
                                  {"max_hours": 3.0}, {"plan": "full", "max_hours": 16.0}])
def test_run_settings_refuse_bad_amounts(tmp_path: Path, over: dict) -> None:
    pod = FakePod(tmp_path)
    with pytest.raises(pr.PodRunError):
        pr.check_settings(pod.settings(**over))


def test_the_guard_outlasts_the_summed_deadlines() -> None:  # finding 9
    assert pr.min_guard_hours(pr.plan_commands("cheap")) == pytest.approx(3.5)
    assert pr.min_guard_hours(pr.plan_commands("full")) == pytest.approx(16.5)
    assert pr.min_guard_hours(pr.plan_commands("full", (2, 3))) == pytest.approx(10.5)


@pytest.mark.parametrize("behaviour", ["hang", "repeat"])  # finding 2: a repeated line is no sign
def test_the_stall_watchdog_stops_a_hung_command(tmp_path: Path, behaviour: str,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    pod = FakePod(tmp_path)
    monkeypatch.setenv("FAKE_MONITOR", behaviour)
    began = time.monotonic()
    assert pr.run_plan(pod.settings(draws=(1,), stall_seconds=1.0, kill_grace_seconds=2.0),
                       pod.hooks()) == 1
    assert time.monotonic() - began < 20
    record = json.loads((pod.root / "runs" / "r2-mon-q35-9b-sampled-cheap-d1" /
                         cr.CLOUD_RUNS_FILE).read_text().splitlines()[-1])
    assert record["watchdog_stopped"] is True and record["ok"] is False


def test_the_command_deadline_stops_a_long_command(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    pod = FakePod(tmp_path)
    monkeypatch.setenv("FAKE_MONITOR", "hang")
    assert pr.run_plan(pod.settings(draws=(1,), deadline_scale=1 / 3600, kill_grace_seconds=2.0),
                       pod.hooks()) == 1
    record = json.loads((pod.root / "runs" / "r2-mon-q35-9b-sampled-cheap-d1" /
                         cr.CLOUD_RUNS_FILE).read_text().splitlines()[-1])
    assert record["deadline_stopped"] is True and record["ok"] is False


def test_run_plan_writes_done_after_an_unexpected_error(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 7: an error in one command fails that command only; DONE.json is always written."""
    pod = FakePod(tmp_path)
    monkeypatch.setenv("FAKE_MONITOR", "ok")
    (pod.root / "logs").mkdir()
    (pod.root / "logs" / pr.DONE_FILE).write_text("{", encoding="utf-8")  # a malformed old one
    calls: list[int] = []

    def gpu() -> cr.GpuInfo:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return A100

    assert pr.run_plan(pod.settings(), pr.Hooks(**{**pod.hooks().__dict__, "check_gpu": gpu})) == 1
    done = _read_done(pod.root)
    assert [c["ok"] for c in done["commands"]] == [False, True, True]
    assert "RuntimeError: boom" in done["commands"][0]["reason"]
    assert len(list((pod.root / "logs").glob("DONE-*.json"))) == 1
    pod = FakePod(tmp_path / "second")

    def threads() -> tuple[int, str]:
        raise RuntimeError("no cgroup")

    assert pr.run_plan(pod.settings(), pr.Hooks(**{**pod.hooks().__dict__, "threads": threads})) == 1
    assert "RuntimeError: no cgroup" in _read_done(pod.root)["refused"]
    assert not (pod.root / "logs" / pr.LOCK_NAME).exists()


def test_run_plan_refuses_without_a_volume_disk(tmp_path: Path) -> None:  # finding 4
    pod = FakePod(tmp_path)

    def no_volume(root: Path) -> None:
        raise pr.PodRunError(f"{root} is not a volume disk")

    assert pr.run_plan(pod.settings(), pr.Hooks(**{**pod.hooks().__dict__,
                                                   "check_volume": no_volume})) == 1
    assert "volume disk" in _read_done(pod.root)["refused"]
    assert not (pod.root / "runs" / "r2-mon-q35-9b-sampled-cheap-d1").exists()


def test_volume_problem() -> None:
    mounts = "overlay / overlay rw 0 0\n/dev/sdb /workspace ext4 rw 0 0\n"
    assert pr.volume_problem("/workspace", 5, 5, mounts) == ""
    assert pr.volume_problem("/workspace", 6, 5, "overlay / overlay rw 0 0\n") == ""
    assert "volume" in pr.volume_problem("/workspace", 5, 5, "overlay / overlay rw 0 0\n")


def test_preflight_starts_the_setup_guard_first(tmp_path: Path) -> None:  # findings 3 and 12
    pod = FakePod(tmp_path)
    assert pr.preflight(pod.root, pod.hooks())["gpu"] == A100.name
    assert pod.guards == [(pr.SETUP_GUARD_SECONDS, "abc123xyz")] and pod.cancelled == 1
    assert json.loads((pod.root / "logs" / pr.GUARDS_FILE).read_text()) == [4242]
    pod = FakePod(tmp_path / "no-ctl")
    with pytest.raises(pr.PodRunError, match="runpodctl"):
        pr.preflight(pod.root, pr.Hooks(**{**pod.hooks().__dict__, "runpodctl": lambda: None}))
    assert pod.guards == []
    lock = pod.root / "logs" / pr.LOCK_NAME
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    with pytest.raises(pr.PodRunError, match="supervisor"):
        pr.preflight(pod.root, pod.hooks())


def test_cli_check_start(capsys: pytest.CaptureFixture[str]) -> None:  # finding 5
    assert cli.main(["check-start", "--plan", "full", "--draws", "3,1", "--max-hours", "12",
                     "--usd-per-hour", "1.5"]) == 0
    assert capsys.readouterr().out.strip() == "full-13-"
    for bad in (["--draws", "1,1"], ["--max-hours", "49"], ["--usd-per-hour", "21"]):
        argv = dict(zip(["--plan", "--draws", "--max-hours", "--usd-per-hour"],
                        ["cheap", "1", "4", "1.5"]))
        argv.update(dict(zip(bad[::2], bad[1::2])))
        assert cli.main(["check-start", *[x for kv in argv.items() for x in kv]]) == 1


def test_cli_done_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = _done_dir(tmp_path, "run-2", "run-2")
    assert cli.main(["done-check", "--dir", str(folder)]) == 0
    assert "run-2" in capsys.readouterr().out
    assert cli.main(["done-check", "--dir", str(tmp_path / "none")]) == 1
