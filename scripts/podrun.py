"""The Runpod runner of the sampled draws: the supervisor's command line, the setup checks of
cloud/runpod/pod_setup.sh and the helpers of cloud/runpod/runpod.sh. The supervisor's logic is
in ``pcb.podrun``; this file holds the parsers and records only the command line uses, and wires
the logic to the pod (nvidia-smi, torch, /proc/1/environ, the cgroup, runpodctl, Hugging Face)
and to the laptop's scripts.

On the pod (PYTHONPATH=/workspace/code/src)::

    python scripts/podrun.py run --plan cheap|full|cheap4k|full4k [--draws 1,2,3] --max-hours H \
        --usd-per-hour P      (default draws: 1,2,3 for cheap and full, 1,2,3,4,5 for the 4k plans)
    python scripts/podrun.py preflight            (uv's Python 3.12.14, before the venv exists)
    python scripts/podrun.py check-env | extras | download | setup-record --uv-version V

On the laptop (PYTHONPATH=src)::

    python scripts/podrun.py check-start --plan P [--draws D] --max-hours H --usd-per-hour P
    python scripts/podrun.py verify --sha-file F --dir D [--exact] | names --sha-file F
    python scripts/podrun.py drift --repo R --commit C --paths P... | done-check --dir D
    python scripts/podrun.py epoch TEXT | finished --dir D | check-name NAME
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pcb import cloudrun as cr
from pcb import podrun as pr

NVIDIA_SMI = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
              "--format=csv,noheader,nounits"]
TORCH_CUDA = "import torch; print(torch.version.cuda); assert torch.cuda.is_available()"
RUNNER_FILES = ("pod/pod_setup.sh", f"pins/{pr.FREEZE_NAME}", f"pins/{cr.REQUIREMENTS_FILE}",
                f"pins/{cr.CONSTRAINTS_FILE}", "code/src/pcb/podrun.py",
                "code/src/pcb/podplans.py", "code/scripts/podrun.py")
DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"
DEFAULT_HOME = "/root"  # the pod runs as root
READ_REFUSED = "unauthorized"  # runpodctl's answer when the key may not read the pod


# Parsers and records of the command line (tested by tests/test_podrun.py)


_SHA_LINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")

_CUDA = re.compile(r"CUDA Version:\s*(\d+)\.(\d+)")

def _cores(quota: str, period: str, source: str) -> tuple[int, str]:
    try:
        q, p = int(quota.strip()), int(period.strip())
    except ValueError:
        raise pr.PodRunError(f"{source}: {quota!r} {period!r} are not numbers") from None
    if q <= 0 or p <= 0:
        raise pr.PodRunError(f"{source}: quota {q} and period {p} must be positive")
    return max(1, q // p), source


def cpu_limit(cpu_max: str | None, quota: str | None, period: str | None,
              visible: int) -> tuple[int, str]:
    """(cores, source) from cgroup v2 cpu.max, else v1 cpu.cfs_quota_us / cpu.cfs_period_us;
    no quota means the visible cores. Neither file is an error."""
    if cpu_max is not None:
        parts = cpu_max.split()
        if len(parts) != 2:
            raise pr.PodRunError(f"cpu.max {cpu_max!r} is not 'quota period'")
        if parts[0] == "max":
            return visible, "cpu.max has no quota; visible cores"
        return _cores(parts[0], parts[1], "cpu.max")
    if quota is not None and period is not None:
        if quota.strip() == "-1":
            return visible, "cfs quota -1; visible cores"
        return _cores(quota, period, "cpu.cfs_quota_us")
    raise pr.PodRunError("no cgroup CPU limit (cpu.max or cpu.cfs_quota_us): cannot cap threads")


def parse_proc_environ(data: bytes) -> dict[str, str]:
    """/proc/1/environ: NAME=value entries separated by NUL bytes."""
    out = {}
    for entry in data.split(b"\0"):
        name, sep, value = entry.decode("utf-8", errors="replace").partition("=")
        if sep and name:
            out[name] = value
    return out


def parse_cuda_version(text: str) -> str:
    """The driver's CUDA version from nvidia-smi's header."""
    match = _CUDA.search(text)
    if match is None:
        raise pr.PodRunError("nvidia-smi shows no 'CUDA Version'")
    return f"{match.group(1)}.{match.group(2)}"


def setup_record(*, commit: str, pod_id: str, gpu: cr.GpuInfo, cuda_driver: str, torch_cuda: str,
                 python_version: str, uv_version: str, versions: Mapping[str, str | None],
                 env_diff: Mapping[str, Sequence[str]], runpodctl: str, threads: tuple[int, str],
                 runner_sha256: Mapping[str, str], moment: datetime) -> dict[str, Any]:
    """The content of /workspace/setup.ok, written only when every setup check passed."""
    return {"ok": True, "commit": commit, "pod_id": pod_id,
            "gpu": {"name": gpu.name, "memory_mib": gpu.memory_mib, "driver": gpu.driver},
            "cuda_driver": cuda_driver, "torch_cuda": torch_cuda, "python": python_version,
            "uv": uv_version, "versions": dict(versions),
            "environment_diff": {k: list(v) for k, v in env_diff.items()},
            "runpodctl": runpodctl, "threads": {"cap": threads[0], "source": threads[1]},
            "runner_sha256": dict(runner_sha256), "time": cr.iso_times(moment)}


def _progress(pod_dir: Path) -> str:
    parts = []
    for scores in sorted((pod_dir / "runs").glob(f"{pr.OUT_PREFIX}*/scores.jsonl")):
        with open(scores, "rb") as handle:
            parts.append(f"{scores.parent.name} {sum(1 for _ in handle)}")
    return "; ".join(parts) if parts else "no scores yet"


def done_state(pod_dir: Path) -> tuple[bool, str]:
    """(done, line) for a pod folder (on the pod or pulled): DONE.json of the current run."""
    logs = pod_dir / pr.LOGS
    current_path, done_path = logs / pr.CURRENT_FILE, logs / pr.DONE_FILE
    current = current_path.read_text(encoding="utf-8").strip() if current_path.is_file() else ""
    if not done_path.is_file():
        return False, f"running {current or '(no run started)'}: {_progress(pod_dir)}"
    try:
        done = json.loads(done_path.read_text(encoding="utf-8"))
        run_id = done["run_id"]
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        raise pr.PodRunError(f"{done_path} is malformed ({err})") from None
    if run_id != current:
        return False, f"running {current}: {_progress(pod_dir)} (DONE.json is of {run_id})"
    commands = done.get("commands", [])
    ok = sum(1 for c in commands if c.get("ok"))
    refused = f", refused: {done['refused']}" if done.get("refused") else ""
    return True, f"DONE {run_id}: {ok} of {len(commands)} commands ok{refused}"


def parse_sha_lines(text: str) -> dict[str, str]:
    """sha256sum lines with relative paths (a leading ./ dropped); no absolute path, no .."""
    out: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = _SHA_LINE.match(line)
        if match is None:
            raise pr.PodRunError(f"sha256 line {number}: {line!r}")
        name = match.group(2).removeprefix("./")
        parts = name.split("/")
        if name.startswith("/") or any(p in ("", ".", "..") for p in parts):
            raise pr.PodRunError(f"sha256 line {number}: path {name!r} is not plain and relative")
        if name in out:
            raise pr.PodRunError(f"sha256 line {number}: {name} appears twice")
        out[name] = match.group(1)
    return out


def verify_tree(expected: Mapping[str, str], folder: Path, exact: bool) -> list[str]:
    """Problems: a listed file missing or different; with ``exact``, a file not listed."""
    problems = []
    for name, digest in sorted(expected.items()):
        path = folder / name
        if not path.is_file():
            problems.append(f"missing {name}")
        elif cr.sha256_file(path) != digest:
            problems.append(f"different {name}")
    if exact:
        present = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        problems += [f"not in the list: {name}" for name in sorted(present - set(expected))]
    return problems


# The machine


def read_threads(cgroup: Path = Path("/sys/fs/cgroup")) -> tuple[int, str]:
    def text(path: Path) -> str | None:
        return path.read_text(encoding="utf-8") if path.is_file() else None

    visible = len(os.sched_getaffinity(0))
    return cpu_limit(text(cgroup / "cpu.max"), text(cgroup / "cpu" / "cpu.cfs_quota_us"),
                        text(cgroup / "cpu" / "cpu.cfs_period_us"), visible)


def guard_env(environ: Mapping[str, str], pod_id: str,
              base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of every runpodctl call (the guard and the setup check share it): PATH,
    HOME, the pod-scoped key and the pod id. runpodctl 1.14.15 exits with '$HOME is not defined'
    without HOME (the pod of 5 Dec 2026); ``environ`` is /proc/1/environ, ``base`` this process's."""
    base = os.environ if base is None else base
    return {"PATH": base.get("PATH") or DEFAULT_PATH,
            "HOME": base.get("HOME") or environ.get("HOME") or DEFAULT_HOME,
            "RUNPOD_API_KEY": environ["RUNPOD_API_KEY"], "RUNPOD_POD_ID": pod_id}


def start_guard(seconds: float, pod_id: str, environ: Mapping[str, str], log_path: Path) -> int:
    """The guard detached (its own session, stdin /dev/null, as setsid ... < /dev/null &), the
    pod-scoped key in its environment only; returns its pid (also its process group)."""
    env = guard_env(environ, pod_id)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"{pr.utc_now().isoformat(timespec='seconds')}: stop {pod_id} in "
                     f"{int(seconds)} s\n")
        handle.flush()
        proc = subprocess.Popen(pr.guard_argv(seconds, pod_id), stdin=subprocess.DEVNULL,
                                stdout=handle, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
    return proc.pid


def cancel_guards(root: Path) -> list[int]:
    """Stop the guards of earlier supervisors (a new plan sets its own times)."""
    path = root / pr.LOGS / pr.GUARDS_FILE
    if not path.is_file():
        return []
    stopped = []
    for pid in json.loads(path.read_text(encoding="utf-8")):
        cmdline = Path(f"/proc/{pid}/cmdline")
        if cmdline.is_file() and pr.is_guard_cmdline(cmdline.read_bytes()):
            os.killpg(pid, signal.SIGTERM)
            stopped.append(pid)
    path.write_text("[]", encoding="utf-8")
    return stopped


def gpu_check() -> cr.GpuInfo:
    done = subprocess.run(NVIDIA_SMI, check=True, capture_output=True, text=True)
    return cr.require_a100_80(cr.parse_nvidia_smi(done.stdout))


def torch_cuda(python: str, env: Mapping[str, str]) -> str | None:
    """torch's CUDA version when it sees a device, else None (the sbatch file's exit 21)."""
    done = subprocess.run([python, "-c", TORCH_CUDA], env=dict(env), capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def installed(python: str, env: Mapping[str, str]) -> dict[str, str | None]:
    """Every distribution the job's interpreter sees, listed by a child with the job's env."""
    done = subprocess.run([python, "-m", "pcb.cloudrun", "installed"], env=dict(env), check=True,
                          capture_output=True, text=True)
    return json.loads(done.stdout)


def env_check(root: Path, python: str, env: Mapping[str, str]) -> dict[str, list[str]]:
    """The whole environment against the whole freeze (pcb left out); any difference refuses."""
    freeze = cr.parse_freeze((root / "pins" / pr.FREEZE_NAME).read_text(encoding="utf-8"))
    diff = cr.environment_diff(freeze, installed(python, env))
    problems = cr.environment_problems(diff)
    if problems:
        raise pr.PodRunError("the environment differs from the cluster's freeze: "
                             + "; ".join(problems))
    return diff


def proc_environ() -> dict[str, str]:
    return parse_proc_environ(Path("/proc/1/environ").read_bytes())


def check_volume(root: Path) -> None:
    """``root`` must be the pod's volume disk (kept by a stop), not a folder of the container."""
    problem = pr.volume_problem(str(root), os.stat(root).st_dev, os.stat("/").st_dev,
                                Path("/proc/mounts").read_text(encoding="utf-8"))
    if problem:
        raise pr.PodRunError(problem)


def cuda_driver() -> str:
    """The driver's CUDA version from nvidia-smi, checked against the floor."""
    done = subprocess.run(["nvidia-smi"], check=True, capture_output=True, text=True)
    version = parse_cuda_version(done.stdout)
    pr.check_cuda_floor(version)
    return version


def machine_hooks(root: Path, python: str) -> pr.Hooks:
    return pr.Hooks(check_gpu=gpu_check, torch_ok=lambda env: torch_cuda(python, env) is not None,
                    check_env=lambda env: env_check(root, python, env), start_guard=start_guard,
                    cancel_guards=cancel_guards, proc_environ=proc_environ,
                    runpodctl=lambda: shutil.which("runpodctl"), threads=read_threads,
                    check_volume=check_volume)


def deadline_epoch(text: str, now: float) -> float:
    """An ISO time with an offset, in the future and at most WATCH_MAX_HOURS ahead."""
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise pr.PodRunError(f"deadline {text!r}: use an ISO time such as "
                             "2026-12-06T09:00+08:00") from None
    if moment.tzinfo is None:
        raise pr.PodRunError(f"deadline {text!r} needs an offset such as +08:00")
    epoch = moment.timestamp()
    if epoch <= now or epoch - now > pr.WATCH_MAX_HOURS * 3600:
        raise pr.PodRunError(f"deadline {text!r} must be in the next {pr.WATCH_MAX_HOURS} hours")
    return epoch


# Command line


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scripts/podrun.py")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "check-start"):  # check-start: the laptop's check of the same settings
        run = sub.add_parser(name)
        run.add_argument("--plan", required=True, choices=pr.PLANS)
        run.add_argument("--draws", default=None, help="default: every draw of the plan")
        run.add_argument("--max-hours", required=True, type=float)
        run.add_argument("--usd-per-hour", required=True, type=float)
        run.add_argument("--root", default=pr.POD_ROOT, type=Path)
    for name in ("check-env", "extras", "download", "setup-record", "preflight"):
        sub.add_parser(name).add_argument("--root", default=pr.POD_ROOT, type=Path)
    sub.choices["setup-record"].add_argument("--uv-version", required=True)
    verify = sub.add_parser("verify", help="files against a sha256sum list")
    verify.add_argument("--sha-file", required=True, type=Path)
    verify.add_argument("--dir", required=True, type=Path)
    verify.add_argument("--exact", action="store_true", help="also refuse unlisted files")
    sub.add_parser("names").add_argument("--sha-file", required=True, type=Path)
    drift = sub.add_parser("drift", help="files that differ from a commit")
    drift.add_argument("--repo", required=True, type=Path)
    drift.add_argument("--commit", required=True)
    drift.add_argument("--paths", required=True, nargs="+")
    for name in ("done-check", "finished"):
        sub.add_parser(name).add_argument("--dir", required=True, type=Path)
    sub.add_parser("epoch").add_argument("text")
    sub.add_parser("check-name").add_argument("name")
    return p


def _cli_run(args: argparse.Namespace) -> int:
    """run: the supervisor; check-start: the same settings checked, the run id prefix printed."""
    allowed = pr.plan_draws(args.plan)
    draws = allowed if args.draws is None else pr.parse_draws(args.draws, allowed)
    settings = pr.RunSettings(root=args.root, plan=args.plan, draws=draws,
                              max_hours=args.max_hours, usd_per_hour=args.usd_per_hour,
                              python=sys.executable)
    if args.command == "check-start":
        pr.check_settings(settings)
        print(pr.run_id_prefix(settings.plan, settings.draws))
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return pr.run_plan(settings, machine_hooks(args.root, sys.executable))


def _cli_preflight(args: argparse.Namespace) -> int:
    """Setup's first step (uv's Python, before the venv): the guard, the volume, the card."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _check_python()
    found = pr.preflight(args.root, machine_hooks(args.root, sys.executable))
    print(json.dumps({**found, "cuda_driver": cuda_driver()}))
    return 0


def _check_python() -> None:
    if platform.python_version() != pr.PYTHON_VERSION:
        raise pr.PodRunError(f"Python {platform.python_version()}, not {pr.PYTHON_VERSION}")


def _job_env(root: Path, threads: int) -> dict[str, str]:
    return pr.monitor_env(os.environ, str(root), threads)[0]


def _cli_env(args: argparse.Namespace) -> int:
    """check-env: refuse any difference; extras: the names the freeze does not hold."""
    _check_python()
    env = _job_env(args.root, read_threads()[0])
    if args.command == "extras":
        freeze = cr.parse_freeze((args.root / "pins" / pr.FREEZE_NAME).read_text(encoding="utf-8"))
        extra = cr.environment_diff(freeze, installed(sys.executable, env))["extra"]
        print("\n".join(item.split("==", 1)[0] for item in extra))
        return 0
    env_check(args.root, sys.executable, env)
    print("the environment equals the freeze")
    return 0


def _cli_download(args: argparse.Namespace) -> int:
    """The 9B weights at the pinned revision into /workspace/hf/hub (online, the pod's venv)."""
    path = args.root / "data" / pr.REVISION_FILE
    revision = cr.read_revision(path.read_text(encoding="utf-8"))
    if revision != pr.PINNED_REVISION:
        raise pr.PodRunError(f"{path} names {revision}, not {pr.PINNED_REVISION}")
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import snapshot_download  # the pod's venv only

    hub = str(args.root / "hf" / "hub")
    got = Path(snapshot_download(repo_id=pr.MODEL, revision=revision, cache_dir=hub))
    if not cr.is_pinned_snapshot(got, hub, pr.MODEL, revision):
        raise pr.PodRunError(f"the download resolved to {got}, not the pinned snapshot")
    print(cr.check_snapshot(hub, pr.MODEL, revision))
    return 0


def _runpodctl_works(environ: Mapping[str, str], pod_id: str) -> str:
    """runpodctl has a stop command and, with the guard's own environment, reaches Runpod with
    the pod-scoped key, in the 2.x form ('pod stop', 'pod get') or the 1.x form ('stop pod',
    'get pod'). Reading this pod may succeed or be answered 'Unauthorized': on 5 Dec 2026 the
    key of Runpod's image stopped its pod (a guard of this runner fired) but could not read it.
    Any other failure (no HOME, no key, no network) refuses."""
    ctl = shutil.which("runpodctl")
    if ctl is None:
        raise pr.PodRunError("runpodctl is not on PATH")
    env = guard_env(environ, pod_id)  # the guard's own environment, so the check covers it
    for accepted, forms in (
            ("", ([ctl, "pod", "stop", "--help"], [ctl, "stop", "pod", "--help"])),
            (READ_REFUSED, ([ctl, "pod", "get", pod_id], [ctl, "get", "pod", pod_id]))):
        errors = []
        for argv in forms:
            done = subprocess.run(argv, env=env, capture_output=True, text=True)
            said = (done.stderr + done.stdout).lower()
            if done.returncode == 0 or (accepted and accepted in said):
                break
            errors.append(f"{shlex.join(argv)}: {done.stderr.strip()[:200]}")
        else:
            raise pr.PodRunError("runpodctl failed in both forms: " + "; ".join(errors))
    return ctl


def _setup_checks(root: Path) -> tuple[dict[str, str], tuple[int, str], dict[str, str]]:
    """Inputs against inputs.sha256 and the guard's needs; (environ, threads, job env)."""
    sha = (root / pr.INPUTS_SHA).read_text(encoding="utf-8")
    problems = verify_tree(parse_sha_lines(sha), root, exact=False)
    environ = proc_environ()
    problems += pr.guard_problems(environ, shutil.which("runpodctl"))
    if problems:
        raise pr.PodRunError("; ".join(problems))
    threads = read_threads()
    return environ, threads, _job_env(root, threads[0])


def _cli_setup_record(args: argparse.Namespace) -> int:
    """Every setup check; setup.ok (and logs/setup-record.json, POD_ID) only when all pass."""
    root = args.root
    _check_python()
    check_volume(root)
    environ, threads, env = _setup_checks(root)
    diff = env_check(root, sys.executable, env)
    gpu = gpu_check()
    cuda = cuda_driver()
    torch = torch_cuda(sys.executable, env)
    if torch is None:
        raise pr.PodRunError("torch sees no CUDA device")
    cr.check_snapshot(str(root / "hf" / "hub"), pr.MODEL, pr.PINNED_REVISION)
    pod_id = environ["RUNPOD_POD_ID"]
    record = setup_record(
        commit=(root / "code" / "COMMIT").read_text(encoding="utf-8").strip(), pod_id=pod_id,
        gpu=gpu, cuda_driver=cuda, torch_cuda=torch, python_version=platform.python_version(),
        uv_version=args.uv_version, versions=cr.installed_versions(cr.GPU_STACK), env_diff=diff,
        runpodctl=_runpodctl_works(environ, pod_id), threads=threads,
        runner_sha256={name: cr.sha256_file(root / name) for name in RUNNER_FILES},
        moment=pr.utc_now())
    (root / pr.POD_ID_FILE).write_text(pod_id + "\n", encoding="utf-8")
    pr.write_atomic(root / pr.SETUP_COPY, record)
    pr.write_atomic(root / pr.SETUP_OK, record)
    print(json.dumps(record, indent=1))
    return 0


def _cli_files(args: argparse.Namespace) -> int:
    if args.command == "verify":
        expected = parse_sha_lines(args.sha_file.read_text(encoding="utf-8"))
        problems = verify_tree(expected, args.dir, args.exact)
        for line in problems:
            print(line, file=sys.stderr)
        return 1 if problems else 0
    if args.command == "names":
        print("\n".join(parse_sha_lines(args.sha_file.read_text(encoding="utf-8"))))
        return 0
    drift = cr.runner_drift(args.repo, args.commit, args.paths)
    for line in drift:
        print(line, file=sys.stderr)
    return 1 if drift else 0


def _last_ok(folder: Path) -> bool:
    path = folder / cr.CLOUD_RUNS_FILE
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return bool(lines) and json.loads(lines[-1]).get("ok") is True


def _cli_small(args: argparse.Namespace) -> int:
    if args.command == "done-check":
        done, line = done_state(args.dir)
        print(line)
        return 0 if done else 1
    if args.command == "finished":
        if _last_ok(args.dir):
            return 0
        print(f"{args.dir}: the last line of {cr.CLOUD_RUNS_FILE} does not say ok",
              file=sys.stderr)
        return 1
    if args.command == "epoch":
        print(int(deadline_epoch(args.text, time.time())))
        return 0
    cr.check_rdir_name(args.name)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands: dict[str, Callable[[argparse.Namespace], int]] = {
        "run": _cli_run, "check-start": _cli_run, "preflight": _cli_preflight,
        "check-env": _cli_env, "extras": _cli_env, "download": _cli_download,
        "setup-record": _cli_setup_record, "verify": _cli_files, "names": _cli_files,
        "drift": _cli_files}
    try:
        return commands.get(args.command, _cli_small)(args)
    except (cr.CloudRunError, OSError, subprocess.CalledProcessError) as err:
        print(f"error: {type(err).__name__}: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
