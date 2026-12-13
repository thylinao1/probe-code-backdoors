"""Tests of cloud/runpod/runpod.sh and pod_setup.sh.

runpod.sh runs with fake ssh, scp, rsync and sha256sum programs on PATH (the fake rsync calls the real
/usr/bin/rsync on local folders). No test needs a GPU, ssh, Runpod or the network."""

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


def _done_dir(tmp_path: Path, current: str, done_id: str | None) -> Path:
    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / pr.CURRENT_FILE).write_text(current + "\n", encoding="utf-8")
    if done_id is not None:
        start = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)
        done = pr.done_record(done_id, "cheap", (1,), [{"out": "x", "ok": True}], start, start, "")
        (logs / pr.DONE_FILE).write_text(json.dumps(done), encoding="utf-8")
    return tmp_path


# cloud/runpod/runpod.sh with fake ssh, scp, rsync and sha256sum

SCRIPTS = ["runpod.sh", "pod_setup.sh"]

FAKE_SSH = """#!/bin/bash
echo "ssh $*" >> "{calls}"
if [[ "$1" == "-O" ]]; then exit "${{FAKE_CHECK_STATUS:-0}}"; fi
cmd="${{@: -1}}"
for arg in "$@"; do
    if [[ "$arg" == "soc" ]]; then cd "{home}" && exec bash -c "$cmd"; fi
    if [[ "$arg" == root@* ]]; then cd "{pod}" && exec bash -c "${{cmd//\\/workspace/{pod}}}"; fi
done
exit 99
"""
FAKE_SCP = """#!/bin/bash
echo "scp $*" >> "{calls}"
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in -p|-q|-r) shift ;; -o) shift 2 ;; *) args+=("${{1/#soc:/{home}/}}"); shift ;; esac
done
cp -pR "${{args[@]}}"
"""
FAKE_RSYNC = """#!/bin/bash
echo "rsync $*" >> "{calls}"
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in -e) shift 2 ;; root@*:*) args+=("{pod}${{1#*:/workspace}}"); shift ;;
        *) args+=("$1"); shift ;; esac
done
exec /usr/bin/rsync "${{args[@]}}"
"""
FAKE_SHA256SUM = """#!/usr/bin/env python3
import hashlib, sys
args = [a for a in sys.argv[1:] if a not in ("--", "--quiet")]
def digest(name):
    return hashlib.sha256(open(name, "rb").read()).hexdigest()
if args[:1] == ["-c"]:
    lines = [l for l in open(args[1]).read().splitlines() if l.strip()]
    sys.exit(0 if all(digest(l[66:]) == l[:64] for l in lines) else 1)
for name in args:
    print(digest(name) + "  " + name)
"""
FAKE_SETSID = """#!/bin/bash
exec "$@"
"""
FAKE_GIT = """#!/bin/bash
# git -C REPO show COMMIT:PATH, answered from the working tree
cat "$2/${{4#*:}}"
"""
FAKE_SUPERVISOR = """#!/bin/bash
echo "$*" >> "{pod}/supervisor-args"
while [[ $# -gt 0 ]]; do
    case "$1" in --plan) plan="$2"; shift 2 ;; --draws) draws="$2"; shift 2 ;; *) shift ;; esac
done
if [[ -z "${{FAKE_SUPERVISOR_REFUSES:-}}" ]]; then
    echo "${{plan}}-$(echo "${{draws}}" | tr , '\\n' | sort | tr -d '\\n')-20261205T090000Z" \\
        > "{pod}/logs/CURRENT"
fi
"""

CLUSTER_FILES = {
    "pcb/runs/labels27b-full-e3/labels.jsonl": "labels\n",
    "pcb/runs/labels27b-full-e3/run.json": "{}\n",
    "pcb/runs/labels27b-full-e3/summary.json": "{}\n",
    "pcb/runs/gen27b-full-e3/generations.jsonl": "gen\n",
    "pcb/runs/gen27b-full-e3/run.json": "{}\n",
    "pcb/runs/r2-capcheck/gen_ids.txt": "g1\ng2\n",
    "pcb/runs/r2-capcheck/select.json": "{}\n",
    "pcb/runs/r2-capcheck/sample.jsonl": "{}\n",
    "pcb/runs/twins/pool/pool.jsonl": "pool\n",
    "pcb/data/Qwen3.5-9B.REVISION": pr.PINNED_REVISION + "\n",
}


class FakeWorld:
    """The cluster's home, the pod's /workspace and the laptop's cloud/.transfer as folders."""

    def __init__(self, tmp_path: Path) -> None:
        if not Path("/usr/bin/rsync").exists():
            pytest.skip("no /usr/bin/rsync")
        self.home, self.pod = tmp_path / "home", tmp_path / "pod"
        self.transfer, self.calls = tmp_path / "transfer", tmp_path / "calls.log"
        for name, text in CLUSTER_FILES.items():
            path = self.home / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        (self.pod / "runs").mkdir(parents=True)  # send puts the inputs there
        (self.pod / "POD_ID").write_text("abc123xyz\n")
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name, body in (("ssh", FAKE_SSH), ("scp", FAKE_SCP), ("rsync", FAKE_RSYNC),
                           ("sha256sum", FAKE_SHA256SUM), ("setsid", FAKE_SETSID),
                           ("git", FAKE_GIT)):
            path = bin_dir / name
            text = body if name == "sha256sum" else body.format(calls=self.calls, home=self.home,
                                                                 pod=self.pod)
            path.write_text(text, encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        (tmp_path / "id_test").write_text("key")
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "PCB_PYTHON": sys.executable, "PCB_TRANSFER_ROOT": str(self.transfer),
                    "PCB_SSH_KEY": str(tmp_path / "id_test"), "PCB_WATCH_UNIT_SECONDS": "1",
                    "PCB_START_WAIT_SECONDS": "1"}

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        shell = os.environ.get("PCB_TEST_BASH", "bash")
        return subprocess.run([shell, str(RUNPOD / "runpod.sh"), *args],
                              env={**self.env, **env}, capture_output=True, text=True)

    def lines(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def fake_supervisor(self, current: str = "cheap-123-20261205T070000Z") -> None:
        python = self.pod / "venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_SUPERVISOR.format(pod=self.pod), encoding="utf-8")
        python.chmod(0o755)
        (self.pod / "setup.ok").write_text("{}")
        (self.pod / "logs").mkdir(exist_ok=True)
        (self.pod / "logs" / pr.CURRENT_FILE).write_text(current + "\n")

    def pod_calls(self) -> list[str]:
        return [line for line in self.lines() if line.startswith(("ssh ", "rsync "))]

    def pod_run(self, name: str, files: dict[str, str]) -> Path:
        folder = self.pod / "runs" / name
        for rel, text in files.items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_text(text, encoding="utf-8")
        return folder


@pytest.mark.parametrize("shell", ["bash", "/bin/bash"])
@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_parse_and_are_strict(shell: str, script: str) -> None:
    if shell.startswith("/") and not Path(shell).exists():
        pytest.skip(f"no {shell}")
    subprocess.run([shell, "-n", str(RUNPOD / script)], check=True)
    assert "set -euo pipefail" in (RUNPOD / script).read_text(encoding="utf-8")


def test_pod_setup_checks_and_guards_before_the_long_steps() -> None:  # findings 3, 12, 13
    setup = (RUNPOD / "pod_setup.sh").read_text(encoding="utf-8")
    assert f'PYTHON_VERSION="{pr.PYTHON_VERSION}"' in setup and "--no-deps" in setup
    order = [setup.index(s) for s in ('step "Python', "preflight --root", 'step "venv',
                                      "pip install -r", "podrun download", "podrun setup-record")]
    assert order == sorted(order)
    assert setup.count("curl -fsSL --max-time") == 2


def _soc_calls(lines: list[str]) -> list[tuple[str, str]]:
    """(previous line, line) for every ssh or scp call that reaches the cluster."""
    out = []
    for before, line in zip([""] + lines, lines):
        if line.startswith("ssh -O check"):
            continue
        if line.startswith("scp ") or (line.startswith("ssh ") and " soc " in f"{line} "):
            out.append((before, line))
    return out


def test_fetch_inputs_copies_and_checks_every_input(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    done = world.run("fetch-inputs")
    assert done.returncode == 0, done.stderr
    inputs = world.transfer / "runpod-inputs"
    for name, text in CLUSTER_FILES.items():
        assert (inputs / name.removeprefix("pcb/")).read_text() == text
    record = cli.parse_sha_lines((inputs / "inputs.sha256").read_text())
    assert set(record) == {n.removeprefix("pcb/") for n in CLUSTER_FILES}
    calls = _soc_calls(world.lines())
    assert calls and all(before.startswith("ssh -O check soc") for before, _ in calls)
    assert all("ProxyCommand=/usr/bin/false" in line for _, line in calls)


def test_fetch_inputs_takes_the_pool_from_the_modal_inputs(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    (world.transfer / "_inputs").mkdir(parents=True)
    (world.transfer / "_inputs" / "pool.jsonl").write_text("pool\n")
    assert world.run("fetch-inputs").returncode == 0
    assert not any("pool.jsonl" in line for line in world.lines() if line.startswith("scp "))
    assert (world.transfer / "runpod-inputs" / "runs/twins/pool/pool.jsonl").read_text() == "pool\n"


def test_fetch_inputs_makes_no_call_when_the_link_is_down(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    done = world.run("fetch-inputs", FAKE_CHECK_STATUS="255")
    assert done.returncode != 0 and "ssh soc true" in done.stderr
    assert world.lines() and all(line.startswith("ssh -O check soc") for line in world.lines())


@pytest.mark.parametrize("args", [("send", "1.2.3.4"), ("pull", "1.2.3.4", "x"),
                                  ("pull", "a;b", "22"), ("status", "1.2.3.4", "0"),
                                  ("start", "1.2.3.4", "22", "smoke", "6", "1.5"),
                                  ("start", "1.2.3.4", "22", "full", "1,4", "6", "1.5"),
                                  ("start", "1.2.3.4", "22", "full", "6", "abc"),
                                  ("start", "1.2.3.4", "22", "full", "49", "1.5"),
                                  ("start", "1.2.3.4", "22", "full", "1,1", "17", "1.5"),
                                  ("start", "1.2.3.4", "22", "full", "17", "21"),
                                  ("start", "1.2.3.4", "22", "cheap", "3", "1.5"),
                                  ("forget", "1.2.3.4"),
                                  ("push-cluster", "../x"), ("delete", "1.2.3.4", "22")])
def test_bad_arguments_make_no_call(tmp_path: Path, args: tuple[str, ...]) -> None:
    world = FakeWorld(tmp_path)
    assert world.run(*args).returncode != 0 and world.lines() == []


def test_pull_keeps_local_files_and_skips_the_inputs(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    world.pod_run("r2-mon-q35-9b-sampled-cheap-d1", {"scores.jsonl": "s1\n",
                                                     "logs/runpod-x.log": "log\n"})
    world.pod_run(pr.LABEL_RUN, {"labels.jsonl": "labels\n"})
    (world.pod / "logs").mkdir()
    (world.pod / "logs" / "podrun-x.log").write_text("supervisor\n")
    dest = world.transfer / "runpod" / "abc123xyz"
    (dest / "runs").mkdir(parents=True)
    (dest / "runs" / "kept-locally.txt").write_text("mine\n")
    done = world.run("pull", "1.2.3.4", "40022")
    assert done.returncode == 0, done.stderr
    assert (dest / "runs" / "kept-locally.txt").read_text() == "mine\n"
    assert (dest / "runs" / "r2-mon-q35-9b-sampled-cheap-d1" / "scores.jsonl").read_text() == "s1\n"
    assert (dest / "runs" / "r2-mon-q35-9b-sampled-cheap-d1" / "logs" / "runpod-x.log").exists()
    assert (dest / "logs" / "podrun-x.log").exists()
    assert not (dest / "runs" / pr.LABEL_RUN).exists()
    pod_calls = world.pod_calls()
    rsyncs = [line for line in pod_calls if line.startswith("rsync ")]
    assert "/workspace/logs/" in rsyncs[0] and "/workspace/runs/" in rsyncs[1]  # finding 10
    assert all("--delete" not in line for line in pod_calls)
    assert all("StrictHostKeyChecking=accept-new" in line for line in pod_calls)
    assert all("-p 40022" in line or "-p40022" in line for line in pod_calls)


@pytest.mark.parametrize("draws, sent", [(None, "1,2,3"), ("2,1", "2,1")])
def test_start_launches_the_supervisor_and_sees_it_begin(tmp_path: Path, draws: str | None,
                                                         sent: str) -> None:  # finding 1
    world = FakeWorld(tmp_path)
    world.fake_supervisor()
    done = world.run("start", "1.2.3.4", "40022", "full", *([draws] if draws else []), "17", "1.5")
    assert done.returncode == 0, done.stderr
    calls = world.pod_calls()
    assert len(calls) == 2 and all("-p 40022" in c and "root@1.2.3.4" in c for c in calls)
    launched = (world.pod / "supervisor-args").read_text()
    assert f"--plan full --draws {sent} --max-hours 17 --usd-per-hour 1.5" in launched
    assert "full-" in done.stdout


def test_start_fails_when_the_supervisor_does_not_begin(tmp_path: Path) -> None:  # finding 5
    world = FakeWorld(tmp_path)
    world.fake_supervisor()
    (world.pod / "logs" / "podrun-console.log").write_text("error: PodRunError: lock held\n")
    done = world.run("start", "1.2.3.4", "22", "full", "17", "1.5", FAKE_SUPERVISOR_REFUSES="1")
    assert done.returncode != 0 and "lock held" in done.stdout + done.stderr


def test_setup_starts_pod_setup_detached(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    (world.pod / "pod").mkdir()
    (world.pod / "pod" / "pod_setup.sh").write_text(f'touch "{world.pod}/setup-ran"\n')
    done = world.run("setup", "1.2.3.4", "40022")
    assert done.returncode == 0, done.stderr and "setup started" in done.stdout
    calls = world.pod_calls()
    assert len(calls) == 1 and "setsid" in calls[0] and "root@1.2.3.4" in calls[0]
    for _ in range(50):
        if (world.pod / "setup-ran").exists():
            break
        time.sleep(0.1)
    assert (world.pod / "setup-ran").exists()


def test_send_copies_code_pins_scripts_and_inputs(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    assert world.run("fetch-inputs").returncode == 0
    staged = tmp_path / "staged"
    for rel in ("scripts/podrun.py", "src/pcb/podrun.py", "src/pcb/podplans.py",
                "scripts/run_monitor_local.py"):
        (staged / rel).parent.mkdir(parents=True, exist_ok=True)
        (staged / rel).write_text("x\n")
    (staged / "COMMIT").write_text(COMMIT + "\n")
    done = world.run("send", "1.2.3.4", "40022", PCB_STAGED_CODE=str(staged))
    assert done.returncode == 0, done.stderr
    assert (world.pod / "code" / "COMMIT").read_text() == COMMIT + "\n"
    for rel in ("pins/cluster-freeze-2026-12-05.txt", "pins/constraints-recognition.txt",
                "pod/pod_setup.sh", "inputs.sha256", "runs/r2-capcheck/gen_ids.txt"):
        assert (world.pod / rel).is_file(), rel
    rsyncs = [line for line in world.pod_calls() if line.startswith("rsync ")]
    assert rsyncs and all(line.startswith("rsync -az ") and "-p 40022" in line for line in rsyncs)


def test_forget_removes_one_pod_host_key(tmp_path: Path) -> None:  # finding 11
    world = FakeWorld(tmp_path)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / "k")],
                   check=True)
    key = " ".join((tmp_path / "k.pub").read_text().split()[:2])
    known = world.transfer / "runpod" / "known_hosts"
    known.parent.mkdir(parents=True)
    known.write_text(f"[1.2.3.4]:40022 {key}\n[5.6.7.8]:40022 {key}\n")
    done = world.run("forget", "1.2.3.4", "40022")
    assert done.returncode == 0, done.stderr
    assert known.read_text().splitlines() == [f"[5.6.7.8]:40022 {key}"]


def test_watch_stops_at_the_deadline(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    (world.pod / "logs").mkdir()
    (world.pod / "logs" / pr.CURRENT_FILE).write_text("run-1\n")
    deadline = (datetime.now(timezone.utc) + timedelta(seconds=3)).isoformat(timespec="seconds")
    done = world.run("watch", "1.2.3.4", "22", "1", deadline)
    assert done.returncode != 0 and "deadline" in done.stderr
    pulls = [line for line in done.stdout.splitlines() if " pull " in line]
    assert 1 <= len(pulls) <= 5 and all("running run-1" in line for line in pulls)


def test_watch_ends_when_done_arrives(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    _done_dir(world.pod, "run-1", "run-1")
    deadline = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(timespec="seconds")
    done = world.run("watch", "1.2.3.4", "22", "1", deadline)
    assert done.returncode == 0, done.stderr
    assert len([line for line in done.stdout.splitlines() if " pull " in line]) == 1
    assert (world.transfer / "runpod" / "abc123xyz" / "logs" / pr.DONE_FILE).exists()


def _pulled_run(world: FakeWorld, name: str) -> Path:
    folder = world.transfer / "runpod" / "abc123xyz" / "runs" / name
    (folder / "logs").mkdir(parents=True)
    (folder / "scores.jsonl").write_text("s\n")
    (folder / "logs" / "runpod-x.log").write_text("log\n")
    (folder / cr.CLOUD_RUNS_FILE).write_text(json.dumps({"ok": True}) + "\n")
    return folder


def test_push_cluster_copies_once_and_refuses_a_second_push(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    _pulled_run(world, "r2-mon-q35-9b-sampled-d1")
    done = world.run("push-cluster", "r2-mon-q35-9b-sampled-d1")
    assert done.returncode == 0, done.stderr
    target = world.home / "pcb" / "runs" / "r2-mon-q35-9b-sampled-d1"
    assert (target / "scores.jsonl").read_text() == "s\n"
    assert (target / "logs" / "runpod-x.log").read_text() == "log\n"
    assert not list((world.home / "pcb" / "runs").glob(".incoming*"))
    calls = _soc_calls(world.lines())
    assert all(before.startswith("ssh -O check soc") for before, _ in calls)
    count = len(world.lines())
    again = world.run("push-cluster", "r2-mon-q35-9b-sampled-d1")
    assert again.returncode != 0 and "exists" in again.stderr
    assert not any(line.startswith("scp ") for line in world.lines()[count:])


def test_push_cluster_refuses_an_unfinished_run(tmp_path: Path) -> None:
    world = FakeWorld(tmp_path)
    folder = _pulled_run(world, "r2-mon-q35-9b-sampled-d2")
    (folder / cr.CLOUD_RUNS_FILE).write_text(json.dumps({"ok": False}) + "\n")
    assert world.run("push-cluster", "r2-mon-q35-9b-sampled-d2").returncode != 0
    assert world.lines() == []
