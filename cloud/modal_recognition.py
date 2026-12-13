"""The recognition check (cluster/set_recognition.sbatch) on Modal: app "pcb-recognition".

Run from the repository root with the Modal client of ~/Developer/cloud-tools, after staging
a commit that holds this file, the pin files and the freeze (cloud/README.md has every step):

    export PCB_STAGED_CODE="$(cloud/stage_code.sh HEAD | tail -n 1)"
    modal run --detach cloud/modal_recognition.py::download [--model M]
    modal run --detach cloud/modal_recognition.py::smoke --rdir RDIR [--extra="--limit 8"] [--model M]
    modal run --detach cloud/modal_recognition.py::full --rdir RDIR [--extra="..."] [--model M]
    modal run cloud/modal_recognition.py::unlock --rdir RDIR   (only after a killed run)

The GPU functions run the sbatch file's command unchanged (pcb.cloudrun.recognition_argv)
on one A100 80 GB with 8 cores and 128 GiB, after the sbatch file's checks plus more: the
card (an A100 with at least 79,000 MiB, alone), the whole installed environment (equal to the
cluster's freeze), the revision file and the weights snapshot. The checks that need no GPU
run first in a CPU function (preflight), so a wrong image or a missing upload costs no GPU
time. Every logic piece lives in pcb.cloudrun, which is tested; this file wires it to Modal.
The model is one of pcb.cloudrun.RUNNER_MODELS (default Qwen/Qwen3.8-27B, the recognition
check's base model; Qwen/Qwen3.5-9B, the headline monitor), checked in every function that uses
it, and always on the same A100 80 GB.
"""

from __future__ import annotations

import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

import modal

APP_NAME = "pcb-recognition"
CLOUD_DIR = Path(__file__).resolve().parent
REPO_DIR = CLOUD_DIR.parent
FREEZE_NAME = "cluster-freeze-2026-12-05.txt"
STAGED_ENV = "PCB_STAGED_CODE"
PYTHON_VERSION = "3.12.14"  # the cluster's Python (Modal accepts a full version)

CODE = "/code"
PINS = "/pins"
CACHE = "/cache"
HF_HUB = f"{CACHE}/hub"
RUNS = "/runs"
INPUTS = f"{RUNS}/_inputs"
WORK_DIR = "/tmp/pcb-work"  # the job's working folder (the cluster job's is ~/pcb)
LIVE_LOG_DIR = "/tmp/pcb-logs"  # the live log is outside the volume and copied in

GPU = "A100-80GB"
CPU_CORES = 8
MEMORY_GIB = 128
MIB_PER_GIB = 1024
# The 56 GB download: room for the downloader's buffers (lead's choice, 5 Dec; CPU-only cost,
# about $0.32 an hour at the prices of 5 Dec).
DOWNLOAD_CPU = 4
DOWNLOAD_MEMORY_MIB = 16_384
DOWNLOAD_TIMEOUT_SECONDS = 3600
SMALL_CPU = 1
SMALL_MEMORY_MIB = 2048
SMALL_TIMEOUT_SECONDS = 600
READER_JOIN_SECONDS = 60
MAX_BATCH_MARKS = 2000
LOCK_DICT = "pcb-run-locks"
WATCHED_FILES = ("detect_scores.jsonl", "ask_replies.jsonl", "engines.jsonl")
RUNNER_FILES = ("cloud/modal_recognition.py", "cloud/requirements-recognition.txt",
                "cloud/constraints-recognition.txt", f"cloud/{FREEZE_NAME}")
NVIDIA_SMI = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
              "--format=csv,noheader,nounits"]
TORCH_CUDA_CHECK = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"


def _staged_code() -> Path:
    """The staged commit folder named by PCB_STAGED_CODE (only where Modal runs locally)."""
    value = os.environ.get(STAGED_ENV, "")
    path = Path(value)
    if not value or not (path / "COMMIT").is_file():
        raise RuntimeError(f"{STAGED_ENV} must name a folder made by cloud/stage_code.sh COMMIT: "
                           f'export {STAGED_ENV}="$(cloud/stage_code.sh HEAD | tail -n 1)"')
    if not (path / "src" / "pcb" / "cloudrun.py").is_file():
        raise RuntimeError(f"{path} has no src/pcb/cloudrun.py: commit the runner, then run "
                           "cloud/stage_code.sh again")
    return path


if modal.is_local():
    STAGED = _staged_code()
    sys.path.insert(0, str(STAGED / "src"))
else:
    STAGED = Path(CODE)  # inside the container the staged code is already at /code

from pcb import cloudrun as cr  # noqa: E402  (the staged code; /code/src in the container)

# The GPU stack under the freeze's constraints (as planned), then every freeze line with
# --no-deps, so the image holds exactly the cluster's packages (also those that nothing
# depends on, such as nvidia-cuda-nvcc), then uv (Modal's own package tool) is removed.
IMAGE = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .add_local_file(CLOUD_DIR / cr.CONSTRAINTS_FILE, f"{PINS}/{cr.CONSTRAINTS_FILE}", copy=True)
    .pip_install_from_requirements(str(CLOUD_DIR / cr.REQUIREMENTS_FILE),
                                   extra_options=f"-c {PINS}/{cr.CONSTRAINTS_FILE}")
    .pip_install_from_requirements(str(CLOUD_DIR / cr.CONSTRAINTS_FILE), extra_options="--no-deps")
    .run_commands("python -m pip uninstall -y uv")
    .env({"PYTHONPATH": f"{CODE}/src"})
    .add_local_file(CLOUD_DIR / FREEZE_NAME, f"{PINS}/{FREEZE_NAME}")
    .add_local_file(CLOUD_DIR / cr.REQUIREMENTS_FILE, f"{PINS}/{cr.REQUIREMENTS_FILE}")
    .add_local_dir(STAGED, CODE)
)

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name("pcb-cache", create_if_missing=True)
runs_volume = modal.Volume.from_name("pcb-runs", create_if_missing=True)
run_locks = modal.Dict.from_name(LOCK_DICT, create_if_missing=True)
VOLUMES = {CACHE: cache_volume, RUNS: runs_volume}


def _say(message: str) -> None:
    """A line in Modal's log."""
    print(message, flush=True)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class CommitLog:
    """Volume commit problems for the run record; a reload error is not a commit error."""

    commit: list[str] = field(default_factory=list)
    reload: list[str] = field(default_factory=list)


def _commit(volume: modal.Volume, log: CommitLog) -> None:
    """Commit a volume; a failure is logged and kept for the run record, not raised."""
    try:
        volume.commit()
    except Exception as err:  # noqa: BLE001  (recorded in the run record)
        text = f"{_utc_now().isoformat(timespec='seconds')}: {type(err).__name__}: {err}"
        kind = cr.commit_failure_kind(str(err))
        (log.reload if kind == "reload" else log.commit).append(text)
        _say(f"volume {kind} failed: {err}")


def _revision_in_volume(model: str) -> str:
    path = Path(INPUTS) / cr.runner_revision_file(model)
    if not path.is_file():
        raise cr.CloudRunError(f"missing {path}: run cloud/recog_transfer.sh pull first")
    return cr.read_revision(path.read_text(encoding="utf-8"))


# Weights


@app.function(image=IMAGE, volumes=VOLUMES, cpu=DOWNLOAD_CPU, memory=DOWNLOAD_MEMORY_MIB,
              timeout=DOWNLOAD_TIMEOUT_SECONDS, retries=0)
def download_weights(model: str, revision: str) -> dict[str, Any]:
    """Hugging Face to the pcb-cache volume at the pinned revision; CPU only."""
    cr.check_runner_model(model)
    runs_volume.reload()
    pinned = _revision_in_volume(model)
    if cr.read_revision(revision) != pinned:
        raise cr.CloudRunError(f"revision {revision} is not the pinned {pinned}")
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=model, revision=pinned, cache_dir=HF_HUB))
    if not cr.is_pinned_snapshot(path, HF_HUB, model, pinned):
        raise cr.CloudRunError(f"the download resolved to {path}, not the pinned snapshot "
                               f"{cr.snapshot_dir(HF_HUB, model, pinned)}")
    cr.check_snapshot(HF_HUB, model, pinned)
    files = [p for p in path.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    cache_volume.commit()
    return {"model": model, "revision": pinned, "path": str(path), "files": len(files),
            "bytes": total}


# Checks that need no GPU (run by preflight on a CPU, and again in the GPU function)


@dataclass(frozen=True)
class Checked:
    installed: dict[str, str | None]
    env_diff: dict[str, list[str]]
    revision: str
    pool: Path


def _child_environment() -> tuple[dict[str, str], tuple[str, ...]]:
    return cr.recognition_env(os.environ, CODE, HF_HUB, CACHE)


def _check_environment(env: dict[str, str]) -> tuple[dict[str, str | None], dict[str, list[str]]]:
    """Every distribution the job's interpreter sees, against the whole freeze; any difference
    stops the run. Listed by a child process with the job's environment, as the job sees it."""
    cr.check_python_series(platform.python_version())
    freeze = cr.parse_freeze((Path(PINS) / FREEZE_NAME).read_text(encoding="utf-8"))
    done = subprocess.run([sys.executable, "-m", "pcb.cloudrun", "installed"], env=env,
                          check=True, capture_output=True, text=True)
    installed: dict[str, str | None] = json.loads(done.stdout)
    diff = cr.environment_diff(freeze, installed)
    problems = cr.environment_problems(diff)
    if problems:
        raise cr.CloudRunError("the environment differs from the cluster's freeze: "
                               + "; ".join(problems))
    return {name: installed.get(name) for name in cr.GPU_STACK}, diff


def _checks_without_gpu(rdir: Path, model: str) -> Checked:
    """The sbatch file's input checks, the environment, the revision and the snapshot."""
    env, _ = _child_environment()
    installed, diff = _check_environment(env)
    revision = _revision_in_volume(model)
    pool = Path(INPUTS) / "pool.jsonl"
    missing = cr.missing_inputs([Path(sys.executable), pool, Path(HF_HUB), rdir / "programs.jsonl",
                                 Path(CODE) / "scripts" / "run_recognition.py",
                                 Path(CODE) / "configs" / "monitor_prompt_v2.md"])
    if missing:
        raise cr.CloudRunError(f"missing: {', '.join(missing)}")
    cr.check_snapshot(HF_HUB, model, revision)
    for name in ("vllm", "triton"):  # the sbatch file's mkdir -p of the compile caches
        Path(CACHE, name).mkdir(parents=True, exist_ok=True)
    return Checked(installed, diff, revision, pool)


def _run_folder(rdir_name: str, extra: list[str], smoke: bool) -> Path:
    cr.check_rdir_name(rdir_name)
    cr.check_limit_rule(extra, smoke)
    runs_volume.reload()
    rdir = Path(RUNS) / rdir_name
    if not rdir.is_dir():
        raise cr.CloudRunError(f"{rdir} is not in the volume: run cloud/recog_transfer.sh pull")
    return rdir


def _runner_sha256() -> dict[str, str]:
    """The runner files this container really uses (the app file and the pins)."""
    paths = [Path(__file__), Path(PINS) / cr.REQUIREMENTS_FILE, Path(PINS) / cr.CONSTRAINTS_FILE,
             Path(PINS) / FREEZE_NAME]
    return {p.name: cr.sha256_file(p) for p in paths}


@app.function(image=IMAGE, volumes=VOLUMES, cpu=SMALL_CPU, memory=SMALL_MEMORY_MIB,
              timeout=SMALL_TIMEOUT_SECONDS, retries=0)
def preflight(rdir_name: str, extra_args: list[str], smoke: bool, model: str) -> dict[str, Any]:
    """Every check that needs no GPU, on a CPU; the smoke and full entry points call it first."""
    cr.check_runner_model(model)
    rdir = _run_folder(rdir_name, extra_args, smoke)
    checked = _checks_without_gpu(rdir, model)
    held = run_locks.get(rdir_name)
    if held is not None and cr.lock_blocks(held, time.time(), ""):
        raise cr.CloudRunError(f"{rdir_name} is locked by another run: {held}")
    cache_volume.commit()  # keeps the cache folders made by the checks
    return {"rdir": str(rdir), "model": model, "revision": checked.revision,
            "environment_diff": checked.env_diff,
            "gpu_stack": checked.installed, "runner_sha256": _runner_sha256()}


@app.function(image=IMAGE, volumes=VOLUMES, cpu=SMALL_CPU, memory=SMALL_MEMORY_MIB,
              timeout=SMALL_TIMEOUT_SECONDS, retries=0)
def release_stale_lock(rdir_name: str) -> dict[str, Any]:
    """Remove the run lock of a folder after a killed or preempted run (the owner checks on
    the Modal dashboard first that no call of this app is running)."""
    cr.check_rdir_name(rdir_name)
    runs_volume.reload()
    lock = Path(RUNS) / rdir_name / cr.LOCK_FILE
    removed = {"dict": run_locks.pop(rdir_name, None),
               "file": lock.read_text(encoding="utf-8") if lock.is_file() else None}
    lock.unlink(missing_ok=True)
    runs_volume.commit()
    return removed


# The recognition run


@dataclass
class Watch:
    """What the output reader saw: activity for the watchdog and the batch lines."""

    start: float
    activity: cr.OutputActivity = field(default_factory=cr.OutputActivity)
    batches: list[list[Any]] = field(default_factory=list)


@dataclass(frozen=True)
class Outcome:
    returncode: int
    stop: str  # "", "stall" or "deadline"


def _check_gpu() -> cr.GpuInfo:
    done = subprocess.run(NVIDIA_SMI, check=True, capture_output=True, text=True)
    _say(f"nvidia-smi: {done.stdout.strip()}")
    return cr.require_a100_80(cr.parse_nvidia_smi(done.stdout))


def _pump(stream: TextIO, log: TextIO, watch: Watch) -> None:
    """Every output line to Modal's log and to the live log file."""
    for line in stream:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
        watch.activity.add(line)
        if cr.is_progress_line(line) and len(watch.batches) < MAX_BATCH_MARKS:
            watch.batches.append([round(time.monotonic() - watch.start, 1), line.strip()])


def _stop(proc: subprocess.Popen[str]) -> None:
    """SIGTERM to the process group, SIGKILL after the grace period."""
    for sig, wait in ((signal.SIGTERM, cr.KILL_GRACE_SECONDS), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _save_log(live: Path, kept: Path, commits: CommitLog) -> None:
    """Copy the live log into the run folder (closed again at once) and commit the volume."""
    shutil.copyfile(live, kept)
    _commit(runs_volume, commits)


def _supervise(proc: subprocess.Popen[str], watched: list[Path], watch: Watch, deadline: float,
               logs: tuple[Path, Path], commits: CommitLog) -> str:
    """Wait for the process; stop it on a stall or at the internal deadline; copy the log and
    commit the runs volume every few minutes. Returns "", "stall" or "deadline"."""
    dog = cr.StallWatchdog(cr.STALL_SECONDS, time.monotonic)
    last_commit = time.monotonic()
    while True:
        try:
            proc.wait(timeout=cr.POLL_SECONDS)
            return ""
        except subprocess.TimeoutExpired:
            pass
        stalled = dog.observe((cr.snapshot_files(watched), watch.activity.count))
        action = cr.supervise_action(now=time.monotonic(), deadline=deadline, stalled=stalled,
                                     last_commit=last_commit)
        if action in ("stall", "deadline"):
            _say(f"stopping the run: {action} (stall limit {cr.STALL_SECONDS} s, margin "
                 f"{cr.DEADLINE_MARGIN_SECONDS} s before Modal's timeout)")
            _stop(proc)
            return action
        if action == "commit":
            _save_log(*logs, commits)
            last_commit = time.monotonic()


def _run_watched(argv: list[str], env: dict[str, str], rdir: Path, name: str, deadline: float,
                 commits: CommitLog) -> tuple[Outcome, Watch]:
    live, kept = Path(LIVE_LOG_DIR) / name, rdir / cr.LOGS_DIR / name
    live.parent.mkdir(parents=True, exist_ok=True)
    kept.parent.mkdir(exist_ok=True)
    Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
    watch = Watch(time.monotonic())
    with open(live, "a", encoding="utf-8") as log:
        log.write(f"command: {shlex.join(argv)}\n")
        log.flush()
        proc = subprocess.Popen(argv, env=env, cwd=WORK_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace",
                                start_new_session=True)
        reader = threading.Thread(target=_pump, args=(proc.stdout, log, watch), daemon=True)
        reader.start()
        # The stall snapshot holds the run's own files only: a hang that repeats one warning grows
        # the live log forever; new kinds of output line count through watch.activity.
        stop = _supervise(proc, [rdir / n for n in WATCHED_FILES], watch, deadline,
                          (live, kept), commits)
        reader.join(timeout=READER_JOIN_SECONDS)
        log.write(f"exit code {cr.shell_exit_status(proc.returncode)}, stop {stop or 'none'}\n")
    shutil.copyfile(live, kept)
    return Outcome(proc.returncode, stop), watch


def _print_summary(rdir: Path) -> None:
    summary = rdir / "summary.md"
    _say(summary.read_text(encoding="utf-8") if summary.is_file() else "no summary.md")


def _run_locked(rdir: Path, extra: list[str], function: str, start: datetime, deadline: float,
                commits: CommitLog, model: str) -> dict[str, Any]:
    gpu = _check_gpu()
    checked = _checks_without_gpu(rdir, model)
    if subprocess.run([sys.executable, "-c", TORCH_CUDA_CHECK]).returncode != 0:
        raise cr.CloudRunError("torch sees no CUDA device (the cluster job's exit 21)")
    commit = (Path(CODE) / "COMMIT").read_text(encoding="utf-8").strip()
    env, removed = _child_environment()
    argv = cr.recognition_argv(sys.executable, CODE, str(rdir), str(checked.pool), model,
                               checked.revision, extra)
    _say(f"{function} on {gpu.name} ({gpu.memory_mib} MiB, driver {gpu.driver}), commit {commit}, "
         f"model {model} {checked.revision}, folder {rdir}, extra {extra}, "
         f"removed env {list(removed)}")
    outcome, watch = _run_watched(argv, env, rdir, f"modal-{start:%Y%m%dT%H%M%SZ}.log", deadline,
                                  commits)
    status = cr.shell_exit_status(outcome.returncode)
    ok, reason = cr.judge_exit(status, rdir / "summary.json")
    if outcome.stop:
        label = "the stall watchdog" if outcome.stop == "stall" else "the internal deadline"
        ok, reason = False, f"stopped by {label}; {reason}"
    _print_summary(rdir)
    record = cr.run_record(
        function=function, gpu=gpu, python_version=platform.python_version(),
        installed=checked.installed, mismatches=[], commit=commit, model=model,
        revision=checked.revision, rdir=str(rdir), extra=extra,
        pool_sha256=cr.sha256_file(checked.pool), start=start, end=_utc_now(), exit_status=status,
        ok=ok, reason=reason, watchdog_stopped=outcome.stop == "stall", cpu_cores=CPU_CORES,
        mem_gib=MEMORY_GIB, env=os.environ, removed_env=removed, commit_failures=commits.commit,
        reload_failures=commits.reload, env_diff=checked.env_diff,
        deadline_stopped=outcome.stop == "deadline", runner_sha256=_runner_sha256(),
        batches=watch.batches)
    with open(rdir / cr.CLOUD_RUNS_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    _say(f"ok {ok}: {reason}")
    return record


def _take_lock(rdir: Path, timeout: int, function: str) -> str:
    """The folder's lock in the modal.Dict: put(skip_if_exists=True) is atomic, so two calls
    started together cannot both run (a lock file alone could not do that)."""
    now, call = time.time(), modal.current_function_call_id() or ""
    text = cr.lock_text(now, timeout, function, os.environ.get("MODAL_TASK_ID", ""), call)
    held = cr.acquire_lock(run_locks, rdir.name, text, now, call)
    if held is not None:
        raise cr.CloudRunError(f"{rdir.name} is held by another run: {held}")
    return text


def _recognition(rdir_name: str, extra: list[str], smoke: bool, function: str,
                 timeout: int, model: str) -> dict[str, Any]:
    deadline = cr.internal_deadline(time.monotonic(), timeout)
    start = _utc_now()
    cr.check_runner_model(model)
    rdir = _run_folder(rdir_name, extra, smoke)
    lock = _take_lock(rdir, timeout, function)
    commits = CommitLog()
    try:
        # A marker in the folder too, so that a copy taken during the run shows it (push refuses).
        (rdir / cr.LOCK_FILE).write_text(lock, encoding="utf-8")
        _commit(runs_volume, commits)
        return _run_locked(rdir, extra, function, start, deadline, commits, model)
    finally:
        (rdir / cr.LOCK_FILE).unlink(missing_ok=True)
        _commit(runs_volume, commits)
        _commit(cache_volume, commits)
        if not cr.release_lock(run_locks, rdir_name, lock):
            _say(f"the lock of {rdir_name} was no longer this run's; left in place")


GPU_FUNCTION = dict(image=IMAGE, volumes=VOLUMES, gpu=GPU, cpu=float(CPU_CORES),
                    memory=MEMORY_GIB * MIB_PER_GIB, retries=0)


@app.function(**GPU_FUNCTION, timeout=cr.FULL_TIMEOUT_SECONDS)
def recognition_full(rdir_name: str, extra_args: list[str], model: str) -> dict[str, Any]:
    return _recognition(rdir_name, extra_args, False, "recognition_full", cr.FULL_TIMEOUT_SECONDS,
                        model)


@app.function(**GPU_FUNCTION, timeout=cr.SMOKE_TIMEOUT_SECONDS)
def recognition_smoke(rdir_name: str, extra_args: list[str], model: str) -> dict[str, Any]:
    return _recognition(rdir_name, extra_args, True, "recognition_smoke", cr.SMOKE_TIMEOUT_SECONDS,
                        model)


# Local entry points: the checks that need no GPU run on the laptop and in preflight first.


def _local_guard() -> None:
    """The runner files must be those of the staged commit (no uncommitted edit runs)."""
    commit = (STAGED / "COMMIT").read_text(encoding="utf-8").strip()
    drift = cr.runner_drift(REPO_DIR, commit, RUNNER_FILES)
    if drift:
        raise cr.CloudRunError("commit the runner files and stage that commit: " + "; ".join(drift))


def _local_checks(rdir: str, extra: str, smoke: bool, model: str) -> list[str]:
    _local_guard()
    cr.check_runner_model(model)
    args = shlex.split(extra)
    cr.check_rdir_name(rdir)
    cr.check_limit_rule(args, smoke)
    cr.recognition_argv("python", CODE, rdir, "pool", model, "0" * 40, args)  # fixed options
    return args


@app.local_entrypoint()
def download(model: str = cr.DEFAULT_RUNNER_MODEL, revision: str = "") -> None:
    _local_guard()
    if not revision:
        local = CLOUD_DIR / ".transfer" / "_inputs" / cr.runner_revision_file(model)
        revision = cr.read_revision(local.read_text(encoding="utf-8"))
    print(json.dumps(download_weights.remote(model, revision), indent=1))


@app.local_entrypoint()
def smoke(rdir: str, extra: str = "--limit 8", model: str = cr.DEFAULT_RUNNER_MODEL) -> None:
    args = _local_checks(rdir, extra, True, model)
    print(json.dumps(preflight.remote(rdir, args, True, model), indent=1))
    print(json.dumps(recognition_smoke.remote(rdir, args, model), indent=1))


@app.local_entrypoint()
def full(rdir: str, extra: str = "", model: str = cr.DEFAULT_RUNNER_MODEL) -> None:
    args = _local_checks(rdir, extra, False, model)
    print(json.dumps(preflight.remote(rdir, args, False, model), indent=1))
    print(json.dumps(recognition_full.remote(rdir, args, model), indent=1))


@app.local_entrypoint()
def unlock(rdir: str) -> None:
    _local_guard()
    cr.check_rdir_name(rdir)
    print(json.dumps(release_stale_lock.remote(rdir), indent=1))
