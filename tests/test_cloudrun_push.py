"""Tests of pcb.cloudrun_push (the hash lists, the prefix rule and the push plan of the
recognition transfer) and of recog_transfer.sh's push, pull and install steps end to end.

No test needs modal, ssh, the network or sleep: the shell script runs with fake ssh, scp,
modal and sha256sum programs on PATH. Split out of tests/test_cloudrun.py.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from pcb import cloudrun as cr
from pcb import cloudrun_push as cp

ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT / "cloud"
SHA = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SHA_9B = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def test_is_append_superset(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    old.write_bytes(b"line1\n")
    new.write_bytes(b"line1\nline2\n")
    assert cp.is_append_superset(old, new, chunk_bytes=2)
    assert not cp.is_append_superset(new, old)
    new.write_bytes(b"lineX\nline2\n")
    assert not cp.is_append_superset(old, new)
    old.write_bytes(b"")
    assert cp.is_append_superset(old, new)
    old.write_bytes(b"lineX\nline2\n")
    assert cp.is_append_superset(old, new)


# sha256sum files, verification and the push plan


def test_parse_sha256sum() -> None:
    text = f"{'a' * 64}  ./programs.jsonl\n{'b' * 64} *asks.jsonl\n{'c' * 64}  logs/modal-x.log\n"
    assert cp.parse_sha256sum(text) == {"programs.jsonl": "a" * 64, "asks.jsonl": "b" * 64,
                                        "logs/modal-x.log": "c" * 64}
    for bad in (f"{'a' * 63}  x\n", f"{'a' * 64}  ../x\n", f"{'a' * 64}  a b\n",
                f"{'a' * 64}  x\n{'b' * 64}  ./x\n", f"{'a' * 64}  a/b/c\n"):
        with pytest.raises(cr.CloudRunError):
            cp.parse_sha256sum(bad)


def _sha_text(folder: Path, names: list[str]) -> str:
    return "".join(f"{cr.sha256_file(folder / n)}  ./{n}\n" for n in names)


def test_verify_cli(tmp_path: Path) -> None:
    folder, inputs = tmp_path / "r", tmp_path / "_inputs"
    folder.mkdir()
    inputs.mkdir()
    (folder / "a.jsonl").write_text("x\n")
    (inputs / "pool.jsonl").write_text("p\n")
    sha = tmp_path / "pull.sha256"
    sha.write_text(_sha_text(folder, ["a.jsonl"])
                   + f"{cr.sha256_file(inputs / 'pool.jsonl')}  _inputs/pool.jsonl\n")
    argv = ["verify", "--sha-file", str(sha), "--dir", str(folder), "--inputs-dir", str(inputs)]
    assert cr.main(argv) == 0
    (folder / "a.jsonl").write_text("changed\n")
    assert cr.main(argv) == 1


class PushCase:
    """A pulled folder, the cluster's hashes at pull time and now, and the returned folder."""

    def __init__(self, tmp_path: Path) -> None:
        self.pulled, self.back = tmp_path / "pulled", tmp_path / "back"
        self.pulled.mkdir()
        files = {"programs.jsonl": b"p\n", "engines.jsonl": b"e1\n", "detect_scores.jsonl": b"",
                 "summary.json": b'{"complete": false}'}
        for name, data in files.items():
            (self.pulled / name).write_bytes(data)
        self.pull_sha = {n: cr.sha256_file(self.pulled / n) for n in files}
        self.cluster_sha = dict(self.pull_sha)
        self.back.mkdir()
        (self.back / "logs").mkdir()
        back = {**files, "engines.jsonl": b"e1\ne2\n",
                "detect_scores.jsonl": b'{"key": "a", "mode": "m"}\n',
                "summary.json": b'{"complete": true}', "ask_replies.jsonl": b'{"key": "a"}\n',
                "cloud_runs.jsonl": b'{"ok": true}\n', "logs/modal-x.log": b"log\n"}
        for name, data in back.items():
            (self.back / name).write_bytes(data)

    def plan(self) -> cp.PushPlan:
        return cp.push_plan(self.pull_sha, self.cluster_sha, self.pulled, self.back)


def test_push_plan_copies_changed_and_new_files(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    plan = case.plan()
    assert plan.problems == []
    assert set(plan.copy) == {"engines.jsonl", "detect_scores.jsonl", "summary.json",
                              "ask_replies.jsonl", "cloud_runs.jsonl", "logs/modal-x.log"}


def test_push_plan_refuses_a_file_changed_on_the_cluster(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    case.cluster_sha["engines.jsonl"] = "f" * 64
    plan = case.plan()
    assert plan.copy == [] and any("engines.jsonl" in p for p in plan.problems)


def test_push_plan_refuses_a_rewritten_append_only_file(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    (case.back / "engines.jsonl").write_bytes(b"other\n")
    plan = case.plan()
    assert plan.copy == [] and any("engines.jsonl" in p and "prefix" in p for p in plan.problems)


def test_push_plan_allows_a_rewritten_summary(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    (case.back / "summary.json").write_bytes(b"{}")
    assert case.plan().problems == []


def test_push_plan_refuses_new_cluster_file_and_missing_return(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    case.cluster_sha["new_on_cluster.jsonl"] = "f" * 64
    assert any("new_on_cluster.jsonl" in p for p in case.plan().problems)
    (tmp_path / "second").mkdir()
    case = PushCase(tmp_path / "second")
    (case.back / "programs.jsonl").unlink()
    assert any("programs.jsonl" in p for p in case.plan().problems)


def test_push_plan_refuses_a_lock_unless_partial(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    (case.back / cr.LOCK_FILE).write_text("{}")
    case.pull_sha["_inputs/pool.jsonl"] = "a" * 64
    plan = case.plan()
    assert plan.copy == [] and any(cr.LOCK_FILE in p for p in plan.problems)
    plan = cp.push_plan(case.pull_sha, case.cluster_sha, case.pulled, case.back, partial=True)
    assert plan.problems == [] and cr.LOCK_FILE not in plan.copy and plan.copy
    assert any(cr.LOCK_FILE in note for note in plan.notes)


@pytest.mark.parametrize("runs", [None, b"", b'{"ok": true}\n{"ok": false}\n', b"{", b"[]\n"])
def test_push_plan_refuses_without_a_last_ok_run(tmp_path: Path, runs: bytes | None) -> None:
    case = PushCase(tmp_path)
    if runs is None:
        (case.back / cr.CLOUD_RUNS_FILE).unlink()
    else:
        (case.back / cr.CLOUD_RUNS_FILE).write_bytes(runs)
    plan = case.plan()
    assert plan.copy == [] and any(cr.CLOUD_RUNS_FILE in p for p in plan.problems)
    partial = cp.push_plan(case.pull_sha, case.cluster_sha, case.pulled, case.back, partial=True)
    assert partial.problems == []


def test_push_plan_refuses_lost_keys_in_rewritten_files(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    (case.pulled / "detect_scores.jsonl").write_bytes(b'{"key": "a", "mode": "m", "v": 1}\n')
    case.pull_sha["detect_scores.jsonl"] = cr.sha256_file(case.pulled / "detect_scores.jsonl")
    case.cluster_sha = dict(case.pull_sha)
    (case.back / "detect_scores.jsonl").write_bytes(b'{"key": "b", "mode": "m", "v": 1}\n')
    plan = case.plan()
    assert plan.copy == [] and any("detect_scores.jsonl" in p and "a" in p for p in plan.problems)
    (case.back / "detect_scores.jsonl").write_bytes(b'{"key": "a", "mode": "m", "v": 2}\n'
                                                    b'{"key": "b", "mode": "m", "v": 1}\n')
    assert case.plan().problems == []


def test_lost_keys() -> None:
    old = b'{"key": "a", "mode": "x"}\n{"key": "a", "mode": "y"}\n{"key": "c", "mo'
    assert cp.lost_keys(old, b'{"key": "a", "mode": "x"}\n', ("key", "mode")) == ['["a", "y"]']
    assert cp.lost_keys(b"", b"", ("key",)) == []
    with pytest.raises(cr.CloudRunError):
        cp.lost_keys(b'{"key": 1\n{"key": "a"}\n', b"", ("key",))
    with pytest.raises(cr.CloudRunError):
        cp.lost_keys(b'{"other": 1}\n', b"", ("key",))


def test_push_plan_accepts_files_already_pushed(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    case.cluster_sha["engines.jsonl"] = cr.sha256_file(case.back / "engines.jsonl")
    case.cluster_sha["cloud_runs.jsonl"] = cr.sha256_file(case.back / "cloud_runs.jsonl")
    plan = case.plan()
    assert plan.problems == []
    assert "engines.jsonl" not in plan.copy and "cloud_runs.jsonl" not in plan.copy


def test_push_plan_refuses_a_changed_local_pulled_copy(tmp_path: Path) -> None:
    case = PushCase(tmp_path)
    (case.pulled / "programs.jsonl").write_bytes(b"edited\n")
    assert any("programs.jsonl" in p for p in case.plan().problems)


def test_push_plan_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    case = PushCase(tmp_path)
    pull, now = tmp_path / "pull.sha256", tmp_path / "now.sha256"
    pull.write_text("".join(f"{s}  ./{n}\n" for n, s in case.pull_sha.items()))
    now.write_text("".join(f"{s}  ./{n}\n" for n, s in case.cluster_sha.items()))
    argv = ["push-plan", "--pull-sha", str(pull), "--cluster-sha", str(now),
            "--pulled-dir", str(case.pulled), "--back-dir", str(case.back)]
    assert cr.main(argv) == 0
    assert "engines.jsonl" in capsys.readouterr().out.split()
    now.write_text(f"{'f' * 64}  ./engines.jsonl\n")
    assert cr.main(argv) == 1


# recog_transfer.sh end to end against a fake cluster (a folder) and fake ssh, scp and modal

FAKE_SSH = """#!/bin/bash
echo "ssh $*" >> "{calls}"
if [[ "$1" == "-O" ]]; then exit 0; fi
cd "{home}" && bash -c "${{@: -1}}"
"""
FAKE_SCP = """#!/bin/bash
echo "scp $*" >> "{calls}"
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in -p|-q) shift ;; -o) shift 2 ;; *) args+=("${{1/#soc:/{home}/}}"); shift ;; esac
done
cp -p "${{args[@]}}"
"""
FAKE_SHA256SUM = """#!/usr/bin/env python3
import hashlib, os, sys
args = [a for a in sys.argv[1:] if a not in ("--", "--quiet")]
skip = os.environ.get("FAKE_SHA256SUM_SKIP")  # a file name left out, exit code still 0
def digest(name):
    return hashlib.sha256(open(name, "rb").read()).hexdigest()
if args[:1] == ["-c"]:
    lines = [l for l in sys.stdin.read().splitlines() if l.strip()]
    sys.exit(0 if all(digest(l[66:]) == l[:64] for l in lines) else 1)
for name in args:
    if skip is None or not name.endswith(skip):
        print(digest(name) + "  " + name)
"""
FAKE_MODAL = """#!/bin/bash
echo "modal $*" >> "{calls}"
"""


class FakeCluster:
    def __init__(self, tmp_path: Path) -> None:
        self.home, self.calls = tmp_path / "home", tmp_path / "calls.log"
        self.transfer, bin_dir = tmp_path / "transfer", tmp_path / "bin"
        self.rdir = self.home / "pcb" / "runs" / "written-1a-recog"
        self.rdir.mkdir(parents=True)
        (self.home / "pcb" / "runs" / "twins" / "pool").mkdir(parents=True)
        (self.home / "pcb" / "data").mkdir(parents=True)
        (self.home / "pcb" / "runs" / "twins" / "pool" / "pool.jsonl").write_text("pool\n")
        (self.home / "pcb" / "data" / "Qwen3.8-27B.REVISION").write_text(SHA + "\n")
        (self.home / "pcb" / "data" / "Qwen3.5-9B.REVISION").write_text(SHA_9B + "\n")
        for name, data in (("programs.jsonl", "p\n"), ("asks.jsonl", "a\n"), ("engines.jsonl", "e1\n"),
                           ("detect_scores.jsonl", "")):
            (self.rdir / name).write_text(data)
        bin_dir.mkdir()
        for name, body in (("ssh", FAKE_SSH), ("scp", FAKE_SCP), ("sha256sum", FAKE_SHA256SUM),
                           ("modal", FAKE_MODAL)):
            path = bin_dir / name
            path.write_text(body.format(calls=self.calls, home=self.home) if name != "sha256sum"
                            else body, encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "PCB_PYTHON": sys.executable, "PCB_TRANSFER_ROOT": str(self.transfer),
                    "PCB_MODAL": str(bin_dir / "modal")}

    def run(self, *args: str) -> subprocess.CompletedProcess:
        shell = os.environ.get("PCB_TEST_BASH", "bash")  # /bin/bash checks bash 3.2
        return subprocess.run([shell, str(CLOUD / "recog_transfer.sh"), *args], env=self.env,
                              capture_output=True, text=True)

    def returned(self) -> Path:
        """A -back folder as get would leave it after a run."""
        back = self.transfer / "written-1a-recog-back"
        subprocess.run(["cp", "-R", str(self.transfer / "written-1a-recog"), str(back)], check=True)
        (back / "engines.jsonl").write_text("e1\ne2\n")
        (back / "detect_scores.jsonl").write_text('{"key": "a", "mode": "m"}\n')
        (back / "summary.json").write_text('{"complete": true}')
        (back / "cloud_runs.jsonl").write_text('{"ok": true}\n')
        (back / "logs").mkdir()
        (back / "logs" / "modal-x.log").write_text("log\n")
        return back


def test_transfer_pull_and_push_round_trip(tmp_path: Path) -> None:
    fake = FakeCluster(tmp_path)
    done = fake.run("pull", "written-1a-recog")
    assert done.returncode == 0, done.stderr
    pulled = fake.transfer / "written-1a-recog"
    assert (pulled / "engines.jsonl").read_text() == "e1\n"
    assert (fake.transfer / "_inputs" / "pool.jsonl").read_text() == "pool\n"
    record = cp.parse_sha256sum((fake.transfer / "written-1a-recog.pull.sha256").read_text())
    assert set(record) == {"programs.jsonl", "asks.jsonl", "engines.jsonl", "detect_scores.jsonl",
                           "_inputs/pool.jsonl", "_inputs/Qwen3.8-27B.REVISION",
                           "_inputs/Qwen3.5-9B.REVISION"}
    assert record["_inputs/Qwen3.5-9B.REVISION"] == hashlib.sha256(
        (SHA_9B + "\n").encode()).hexdigest()
    assert (fake.transfer / "_inputs" / "Qwen3.5-9B.REVISION").read_text() == SHA_9B + "\n"
    calls = fake.calls.read_text().splitlines()
    assert "modal volume put pcb-runs " + str(pulled) + " /written-1a-recog" in calls
    for name in cr.RUNNER_MODELS.values():
        local = fake.transfer / "_inputs" / name
        assert f"modal volume put --force pcb-runs {local} /_inputs/{name}" in calls
    hash_calls = [c for c in calls if c.startswith("ssh -o") and "sha256sum" in c]
    assert len(hash_calls) == 2  # the run folder's list, then pool and REVISION files at once
    assert all(f"pcb/data/{n}" in hash_calls[1] for n in cr.RUNNER_MODELS.values())
    rev_scp = [c for c in calls if c.startswith("scp") and ".REVISION" in c]
    assert len(rev_scp) == 1  # one scp call for every REVISION file
    ssh_calls = [c for c in calls if c.startswith(("ssh", "scp")) and "-O check" not in c]
    assert ssh_calls and all("ProxyCommand=/usr/bin/false" in c for c in ssh_calls)
    fake.returned()
    done = fake.run("push", "written-1a-recog")
    assert done.returncode == 0, done.stderr
    assert (fake.rdir / "engines.jsonl").read_text() == "e1\ne2\n"
    assert (fake.rdir / "logs" / "modal-x.log").read_text() == "log\n"
    assert (fake.rdir / "programs.jsonl").read_text() == "p\n"
    assert not (fake.rdir / cr.INCOMING_DIR).exists()
    scp_targets = [c.split()[-1] for c in fake.calls.read_text().splitlines()
                   if c.startswith("scp") and "soc:pcb/runs/written-1a-recog" in c.split()[-1]]
    assert scp_targets and all(f"/{cr.INCOMING_DIR}" in t for t in scp_targets)
    # the pull record is now the cluster's state after the push, so a second push is possible
    record = cp.parse_sha256sum((fake.transfer / "written-1a-recog.pull.sha256").read_text())
    assert record["engines.jsonl"] == cr.sha256_file(fake.rdir / "engines.jsonl")
    assert "_inputs/pool.jsonl" in record
    assert (fake.transfer / "written-1a-recog" / "engines.jsonl").read_text() == "e1\ne2\n"
    assert list(fake.transfer.glob("written-1a-recog.pushed-*"))


def test_transfer_push_refused_when_the_cluster_changed(tmp_path: Path) -> None:
    fake = FakeCluster(tmp_path)
    assert fake.run("pull", "written-1a-recog").returncode == 0
    fake.returned()
    (fake.rdir / "engines.jsonl").write_text("e1\ncluster\n")
    done = fake.run("push", "written-1a-recog")
    assert done.returncode != 0 and "engines.jsonl" in done.stderr
    assert (fake.rdir / "engines.jsonl").read_text() == "e1\ncluster\n"
    assert not (fake.rdir / "summary.json").exists()


def test_transfer_script_copies_the_revision_file_of_every_runner_model() -> None:
    text = (CLOUD / "recog_transfer.sh").read_text(encoding="utf-8")
    line = next(x for x in text.splitlines() if x.startswith("REVISION_FILES=("))
    names = line.split("(", 1)[1].split(")", 1)[0].replace('"', "").split()
    assert names == list(cr.RUNNER_MODELS.values())


def test_transfer_pull_stops_without_a_revision_file(tmp_path: Path) -> None:
    """A missing file: sha256sum exits non-zero, so the ssh call fails (exit 5)."""
    fake = FakeCluster(tmp_path)
    (fake.home / "pcb" / "data" / "Qwen3.5-9B.REVISION").unlink()
    done = fake.run("pull", "written-1a-recog")
    assert done.returncode == 5 and "a cluster call failed: ssh soc sha256sum" in done.stderr
    assert not (fake.transfer / "written-1a-recog").exists()
    assert not (fake.transfer / "written-1a-recog.pull.sha256").exists()


@pytest.mark.parametrize("name", ["Qwen3.8-27B.REVISION", "Qwen3.5-9B.REVISION"])
def test_transfer_pull_stops_when_a_revision_hash_is_not_printed(tmp_path: Path,
                                                                 name: str) -> None:
    """sha256sum exits 0 but prints no line for one REVISION file: the per-file check stops."""
    fake = FakeCluster(tmp_path)
    fake.env["FAKE_SHA256SUM_SKIP"] = f"pcb/data/{name}"
    done = fake.run("pull", "written-1a-recog")
    assert done.returncode == 1, done.stderr
    assert f"could not read the hash of pcb/data/{name}" in done.stderr
    assert not (fake.transfer / "written-1a-recog").exists()
    assert not (fake.transfer / "written-1a-recog.pull.sha256").exists()
    assert not (fake.transfer / "_inputs" / name).exists()


def test_transfer_pull_refuses_a_second_pull(tmp_path: Path) -> None:
    fake = FakeCluster(tmp_path)
    assert fake.run("pull", "written-1a-recog").returncode == 0
    done = fake.run("pull", "written-1a-recog")
    assert done.returncode != 0 and "pulled already" in done.stderr


def test_transfer_push_refuses_a_running_copy(tmp_path: Path) -> None:
    fake = FakeCluster(tmp_path)
    assert fake.run("pull", "written-1a-recog").returncode == 0
    back = fake.returned()
    (back / cr.LOCK_FILE).write_text("{}")
    done = fake.run("push", "written-1a-recog")
    assert done.returncode != 0 and cr.LOCK_FILE in done.stderr
    assert (fake.rdir / "engines.jsonl").read_text() == "e1\n"
    done = fake.run("push", "written-1a-recog", "--partial")
    assert done.returncode == 0, done.stderr
    assert (fake.rdir / "engines.jsonl").read_text() == "e1\ne2\n"
    assert not (fake.rdir / cr.LOCK_FILE).exists()


# the install command of a push


def test_install_command_moves_only_checked_files(tmp_path: Path) -> None:
    fake = FakeCluster(tmp_path)  # for its fake sha256sum on PATH
    incoming = fake.rdir / cr.INCOMING_DIR
    (incoming / "logs").mkdir(parents=True)
    (incoming / "engines.jsonl").write_text("e1\ne2\n")
    (incoming / "logs" / "modal-x.log").write_text("log\n")
    shas = {"engines.jsonl": hashlib.sha256(b"e1\ne2\n").hexdigest(),
            "logs/modal-x.log": hashlib.sha256(b"log\n").hexdigest()}
    bad = {**shas, "engines.jsonl": "f" * 64}
    run = lambda cmd: subprocess.run(["bash", "-c", cmd], cwd=fake.home, env=fake.env)  # noqa: E731
    assert run(cp.install_command("written-1a-recog", bad)).returncode != 0
    assert (fake.rdir / "engines.jsonl").read_text() == "e1\n"  # nothing moved
    assert run(cp.install_command("written-1a-recog", shas)).returncode == 0
    assert (fake.rdir / "engines.jsonl").read_text() == "e1\ne2\n"
    assert (fake.rdir / "logs" / "modal-x.log").read_text() == "log\n"
    assert not incoming.exists()
    with pytest.raises(cr.CloudRunError):
        cp.install_command("written-1a-recog", {"../x": "a" * 64})
    with pytest.raises(cr.CloudRunError):
        cp.install_command("a/b", shas)


def test_rebaseline(tmp_path: Path) -> None:
    back, out = tmp_path / "back", tmp_path / "new"
    (back / "logs").mkdir(parents=True)
    (back / "a.jsonl").write_text("a\n")
    (back / "logs" / "x.log").write_text("x\n")
    (back / cr.LOCK_FILE).write_text("{}")
    after, old, new_sha = tmp_path / "after", tmp_path / "old", tmp_path / "new.sha256"
    after.write_text(_sha_text(back, ["a.jsonl", "logs/x.log"]))
    old.write_text(f"{'b' * 64}  a.jsonl\n{'c' * 64}  _inputs/pool.jsonl\n")
    cp.rebaseline(after, old, back, out, new_sha)
    assert sorted(cp.returned_files(out)) == ["a.jsonl", "logs/x.log"]
    record = cp.parse_sha256sum(new_sha.read_text())
    assert record["_inputs/pool.jsonl"] == "c" * 64
    assert record["a.jsonl"] == cr.sha256_file(back / "a.jsonl")
    with pytest.raises(cr.CloudRunError):  # out exists
        cp.rebaseline(after, old, back, out, tmp_path / "other.sha256")
    after.write_text(f"{'d' * 64}  a.jsonl\n")
    with pytest.raises(cr.CloudRunError):  # the returned copy is not what the cluster holds
        cp.rebaseline(after, old, back, tmp_path / "new2", tmp_path / "n2.sha256")
