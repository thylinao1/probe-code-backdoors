"""The sampled draws of the 9B monitor on a rented Runpod pod (DECISIONS part 2 rows 43, 45, 46).

The plans and command lines are in ``pcb.podplans`` (re-exported here): ``cheap`` and ``full``
for the long setting of row 43 (cap 32,768, window 49,152, draws 1 to 3), ``cheap4k`` and
``full4k`` for the short setting of row 46 (cap 4,096, window 16,384, draws 1 to 5). Each command
is the cluster job ``cluster/monitor_local.sbatch`` with the setting's values and the sampled
options ``--decoding qwen-precise --draw D``, its paths mapped from ``~/pcb`` to ``/workspace``.

Setup's preflight starts a guard of SETUP_GUARD_SECONDS before the long installs. The supervisor
(run_plan) checks that the in-pod guard can work and starts it (runpodctl stop of this pod
after the lead's maximum time, retried; a stop keeps /workspace, which must be the volume disk),
checks setup.ok, the weights, the item lists and the environment, runs the commands one after
another under the stall watchdog and a deadline each, appends a run record per command to
<run folder>/cloud_runs.jsonl and always ends with logs/DONE.json. The command line and the machine hooks are in scripts/podrun.py;
the steps are in cloud/runpod/README.md.

Standard library only (and pcb.cloudrun, pcb.podplans); no print.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from pcb import cloudrun as cr
from pcb.podplans import (  # noqa: F401 - re-exported: pcb.podrun stays the runner's one module
    BATCH_ITEMS, CHEAP_IDS_FILE, CHEAP_ITEMS, CHEAP_SECONDS, DECODING, DRAW_SECONDS, DRAWS,
    FULL_IDS_FILE, FULL_ITEMS, GUARD_MARGIN_SECONDS, LABEL_RUN, LONG, MAX_MODEL_LEN, MODE, MODEL,
    OUT_PREFIX, PINNED_REVISION, PLAN_TABLE, PLANS, POD_ROOT, POOL_FILE, RERUN_BATCH_ITEMS,
    RERUN_IDS_FILE, RERUN_ITEMS, RERUN_SECONDS, REVISION_FILE, SHORT, SHORT_OUT_PREFIX, SPLITS,
    THINKING_CAP, Command, PodRunError, Setting, min_guard_hours, monitor_argv, parse_draws,
    plan_commands, plan_draws, plan_setting, run_id_prefix, settings_of)

log = logging.getLogger(__name__)

PYTHON_VERSION = "3.12.14"
CUDA_FLOOR = (13, 0)
FREEZE_NAME = "cluster-freeze-2026-12-05.txt"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS")
KEPT_NAMES = frozenset({"TOKENIZERS_PARALLELISM"})  # set by the sbatch file, not a secret
MAX_GUARD_HOURS, MAX_USD_PER_HOUR = 48.0, 20.0
SETUP_GUARD_SECONDS = 4 * 3_600  # setup takes well under an hour; also covers the wait for start
DONE_GRACE_SECONDS = 3_600
WATCH_MAX_HOURS = 72
READER_JOIN_SECONDS = 60
MAX_BATCH_MARKS = 2_000
GUARD_TAG = "pcb-guard"
GUARD_TRIES, GUARD_PAUSE_SECONDS = 10, 60
# $1 delay, $2 pod id, $3 tries, $4 pause between tries; never a delete. runpodctl 2.x has
# "pod stop", runpodctl 1.x (Runpod's official image on 5 Dec 2026, 1.14.15) has "stop pod":
# each try uses the first form and falls back to the second.
GUARD_SCRIPT = ('sleep "$1"; i=0; while [ "$i" -lt "$3" ]; do '
                '{ runpodctl pod stop "$2" || runpodctl stop pod "$2"; } && exit 0; '
                'i=$((i + 1)); sleep "$4"; done; exit 1')
SETUP_OK, SETUP_COPY, POD_ID_FILE = "setup.ok", "logs/setup-record.json", "POD_ID"
LOGS, DONE_FILE, CURRENT_FILE = "logs", "DONE.json", "CURRENT"
LOCK_NAME, GUARDS_FILE, GUARD_LOG = "podrun.lock", "guards.json", "guard.log"
INPUTS_SHA = "inputs.sha256"
WATCHED_FILES = ("scores.jsonl", "engines.jsonl")  # not the log: a repeated line would count
SUMMARY_KEYS = ("items", "scored", "no_score", "prompt_too_long", "missing")  # the sbatch reads
SBATCH_INCOMPLETE, SBATCH_CRASH, SBATCH_NO_CUDA = 3, 1, 21
JUDGED_COMPLETE = "summary.json says missing 0 and prompt_too_long 0"
RUNPOD_PREFIX = "RUNPOD_"


_POD_ID = re.compile(r"^[A-Za-z0-9]+$")
_RUN_ID = re.compile(r"^[A-Za-z0-9-]+$")
_PROGRESS = re.compile(r"\b\d+ of \d+ items scored\s*$")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _is_secret(name: str) -> bool:
    return name not in KEPT_NAMES and any(m in name.upper() for m in cr.SECRET_MARKERS)


def monitor_env(base: Mapping[str, str], root: str,
                threads: int) -> tuple[dict[str, str], tuple[str, ...]]:
    """(the job's environment, the names removed from ``base``): the sbatch file's variables
    (pcb.cloudrun.recognition_env), no secret, and the thread variables capped."""
    secret = tuple(sorted(k for k in base if _is_secret(k)))
    env, removed = cr.recognition_env({k: v for k, v in base.items() if k not in secret},
                                      f"{root}/code", f"{root}/hf/hub", f"{root}/cache")
    env.update({name: str(threads) for name in THREAD_VARIABLES})
    return env, removed + secret


# The guard


def guard_problems(environ: Mapping[str, str], runpodctl: str | None) -> list[str]:
    """Why the in-pod guard could not stop the pod (empty when it can)."""
    out = []
    if runpodctl is None:
        out.append("runpodctl is not on PATH")
    if not _POD_ID.match(environ.get("RUNPOD_POD_ID", "")):
        out.append("RUNPOD_POD_ID in /proc/1/environ is missing or malformed")
    if not environ.get("RUNPOD_API_KEY"):
        out.append("RUNPOD_API_KEY is not in /proc/1/environ")
    return out


def guard_argv(seconds: float, pod_id: str, tries: int = GUARD_TRIES,
               pause: float = GUARD_PAUSE_SECONDS) -> list[str]:
    """A shell that sleeps, then stops (never deletes) this pod, trying ``tries`` times
    ``pause`` seconds apart; GUARD_TAG names it."""
    if seconds <= 0 or tries < 1 or pause < 0:
        raise PodRunError(f"a guard after {seconds} s, {tries} tries, {pause} s apart makes no sense")
    if not _POD_ID.match(pod_id):
        raise PodRunError(f"pod id {pod_id!r} is malformed")
    return ["sh", "-c", GUARD_SCRIPT, GUARD_TAG, str(int(seconds)), pod_id, str(tries),
            str(int(pause))]


def is_guard_cmdline(data: bytes) -> bool:
    return GUARD_TAG.encode() in data.split(b"\0")


def _guards_path(root: Path) -> Path:
    return root / LOGS / GUARDS_FILE


def record_guard(root: Path, pid: int) -> None:
    path = _guards_path(root)
    pids = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    path.write_text(json.dumps([*pids, pid]), encoding="utf-8")


def volume_problem(root: str, root_dev: int, slash_dev: int, mounts: str) -> str:
    """Why ``root`` may not be the pod's volume disk ("" when it is a mount of its own): on the
    container disk a guard stop would wipe every result."""
    if root_dev != slash_dev or any(line.split()[1:2] == [root] for line in mounts.splitlines()):
        return ""
    return (f"{root} is not a mount of its own, so it is not the volume disk: a stop would wipe "
            "it; create the pod with a volume disk mounted at /workspace")


def preflight(root: Path, hooks: Hooks) -> dict[str, Any]:
    """Setup's first checks, before the long installs: no supervisor runs, the guard works and
    is started for SETUP_GUARD_SECONDS (replacing earlier guards), the volume disk, the card."""
    pid = supervisor_pid(root / LOGS / LOCK_NAME)
    if pid is not None:
        raise PodRunError(f"a supervisor (pid {pid}) runs: setup would change its environment")
    environ = hooks.proc_environ()
    problems = guard_problems(environ, hooks.runpodctl())
    if problems:
        raise PodRunError("the guard cannot work: " + "; ".join(problems))
    (root / LOGS).mkdir(parents=True, exist_ok=True)
    guard = hooks.start_guard(SETUP_GUARD_SECONDS, environ["RUNPOD_POD_ID"], environ,
                              root / LOGS / GUARD_LOG)
    hooks.cancel_guards(root)  # after the new guard runs, so the pod is never unguarded
    record_guard(root, guard)
    hooks.check_volume(root)
    return {"guard_pid": guard, "guard_seconds": SETUP_GUARD_SECONDS,
            "gpu": hooks.check_gpu().name}


# The exit judgement of monitor_local.sbatch


@dataclass(frozen=True)
class Judgement:
    ok: bool
    reason: str
    sbatch_exit: int  # the code the sbatch file would end with


def judge_monitor_exit(status: int, summary_path: Path) -> Judgement:
    """0 or 134, then summary.json with missing 0 and prompt_too_long 0 (else the sbatch's 3;
    its Python check crashes with 1 on unreadable JSON or a missing key)."""
    if status not in cr.OK_EXIT_CODES:
        return Judgement(False, f"exit code {status}", status)
    if not summary_path.is_file():
        return Judgement(False, "no summary.json: the run did not finish", SBATCH_INCOMPLETE)
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        return Judgement(False, f"summary.json is not readable JSON ({err})", SBATCH_CRASH)
    for key in SUMMARY_KEYS:
        if not isinstance(summary, dict) or key not in summary:
            return Judgement(False, f"summary.json has no key {key}", SBATCH_CRASH)
    if summary["missing"] == 0 and summary["prompt_too_long"] == 0:
        return Judgement(True, JUDGED_COMPLETE, 0)
    return Judgement(False, f"summary.json says missing {summary['missing']}, prompt_too_long "
                            f"{summary['prompt_too_long']}", SBATCH_INCOMPLETE)


# CUDA and the setup record


def check_cuda_floor(version: str) -> None:
    major, minor = (int(p) for p in version.split(".")[:2])
    if (major, minor) < CUDA_FLOOR:
        raise PodRunError(f"the driver's CUDA {version} is below {CUDA_FLOOR[0]}.{CUDA_FLOOR[1]}")


SETUP_KEYS = ("ok", "commit", "pod_id", "gpu", "cuda_driver", "torch_cuda", "python", "uv",
              "versions", "environment_diff", "runpodctl", "threads", "runner_sha256", "time")


def read_setup_record(text: str, commit: str) -> dict[str, Any]:
    """setup.ok, checked: every key, ok, this commit, the exact Python, an A100 80 GB, CUDA."""
    try:
        record = json.loads(text)
    except json.JSONDecodeError as err:
        raise PodRunError(f"setup.ok is not JSON ({err}): run setup again") from None
    if not isinstance(record, dict) or any(k not in record for k in SETUP_KEYS):
        raise PodRunError(f"setup.ok lacks some of {SETUP_KEYS}: run setup again")
    if record["ok"] is not True:
        raise PodRunError("setup.ok does not say ok")
    if record["commit"] != commit:
        raise PodRunError(f"setup.ok was made with commit {record['commit']}, the code is "
                          f"{commit}: run setup again")
    if record["python"] != PYTHON_VERSION:
        raise PodRunError(f"setup.ok has Python {record['python']}, not {PYTHON_VERSION}")
    try:
        cr.require_a100_80([cr.GpuInfo(**record["gpu"])])
    except (cr.CloudRunError, TypeError) as err:
        raise PodRunError(f"setup.ok: {err}") from None
    check_cuda_floor(record["cuda_driver"])
    return record


# The run record and the DONE file


@dataclass(frozen=True)
class RunFacts:
    command: Command
    argv: Sequence[str]
    plan: str
    run_id: str
    pod_id: str
    gpu: cr.GpuInfo | None
    setup: Mapping[str, Any]
    revision: str
    start: datetime
    end: datetime
    exit_status: int | None
    judgement: Judgement
    stop: str  # "", "stall" or "deadline"
    usd_per_hour: float
    removed_env: Sequence[str]
    threads: tuple[int, str]
    ids_sha256: str
    pool_sha256: str
    batches: Sequence[Sequence[Any]]
    runpod_env: Mapping[str, str]
    env_diff: Mapping[str, Sequence[str]] = field(default_factory=dict)


def cost(seconds: float, usd_per_hour: float) -> dict[str, Any]:
    return {"usd_per_hour": usd_per_hour, "hours": seconds / 3600,
            "usd": seconds / 3600 * usd_per_hour,
            "note": "estimate from the lead's hourly price; the bill counts the pod's whole life"}


def runpod_environment(env: Mapping[str, str]) -> dict[str, str]:
    """The RUNPOD_* variables of the container, without any whose name looks secret."""
    return {k: v for k, v in sorted(env.items()) if k.startswith(RUNPOD_PREFIX) and not _is_secret(k)}


def pod_record(f: RunFacts) -> dict[str, Any]:
    """One line of <run folder>/cloud_runs.jsonl."""
    wall = (f.end - f.start).total_seconds()
    if wall < 0:
        raise PodRunError("the command ends before it starts")
    ok, reason = f.judgement.ok, f.judgement.reason
    if f.stop:
        label = "the stall watchdog" if f.stop == "stall" else "the command deadline"
        ok, reason = False, f"stopped by {label}; {reason}"
    s = f.setup
    gpu = None if f.gpu is None else {"name": f.gpu.name, "memory_mib": f.gpu.memory_mib,
                                      "driver": f.gpu.driver}
    return {"provider": "runpod", "pod_id": f.pod_id, "run_id": f.run_id, "plan": f.plan,
            "gpu": gpu, "cuda_driver": s["cuda_driver"], "torch_cuda": s["torch_cuda"],
            "python": s["python"], "uv": s["uv"], "versions": s["versions"],
            "environment_diff_at_setup": s["environment_diff"],
            "environment_diff_at_start": {k: list(v) for k, v in f.env_diff.items()},
            "commit": s["commit"], "runner_sha256": s["runner_sha256"], "model": MODEL,
            "revision": f.revision, "rdir": f.command.out_name, "argv": list(f.argv),
            "settings": settings_of(f.command), "gen_ids_sha256": f.ids_sha256,
            "pool_sha256": f.pool_sha256, "threads": {"cap": f.threads[0], "source": f.threads[1]},
            "start": cr.iso_times(f.start), "end": cr.iso_times(f.end), "wall_seconds": wall,
            "exit_status": f.exit_status, "ok": ok, "reason": reason,
            "sbatch_exit": f.judgement.sbatch_exit, "watchdog_stopped": f.stop == "stall",
            "deadline_stopped": f.stop == "deadline", "cost_estimate": cost(wall, f.usd_per_hour),
            "runpod_env": runpod_environment(f.runpod_env), "removed_env": list(f.removed_env),
            "batches": [list(b) for b in f.batches],
            "longest_batch_gap_seconds": cr.longest_gap([float(b[0]) for b in f.batches])}


def done_record(run_id: str, plan: str, draws: Sequence[int], results: Sequence[Mapping[str, Any]],
                start: datetime, end: datetime, refused: str) -> dict[str, Any]:
    """logs/DONE.json: every command's result, or why the plan was refused."""
    return {"run_id": run_id, "plan": plan, "draws": list(draws), "start": cr.iso_times(start),
            "end": cr.iso_times(end), "refused": refused, "commands": [dict(r) for r in results],
            "all_ok": bool(results) and not refused and all(r["ok"] for r in results),
            "usd_total": sum(float(r.get("usd", 0.0)) for r in results)}


# Item lists


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_ids(root: Path, commands: Sequence[Command]) -> list[str]:
    """Each item list holds its fixed number of distinct ids, all in the 629 of the cap check."""
    full_path = root / FULL_IDS_FILE
    if not full_path.is_file():
        return [f"missing {FULL_IDS_FILE}"]
    known = read_ids(full_path)
    problems = [] if len(known) == FULL_ITEMS else [
        f"{FULL_IDS_FILE} holds {len(known)} ids, not {FULL_ITEMS}"]
    for ids_file, items in sorted({(c.ids_file, c.items) for c in commands}):
        if not (root / ids_file).is_file():
            problems.append(f"missing {ids_file}")
            continue
        ids = read_ids(root / ids_file)
        if len(ids) != items:
            problems.append(f"{ids_file} holds {len(ids)} ids, not {items}")
        if len(set(ids)) != len(ids):
            problems.append(f"{ids_file} names an id twice")
        unknown = sorted(set(ids) - set(known))
        if unknown:
            problems.append(f"{ids_file}: {unknown[:5]} not in {FULL_IDS_FILE}")
    return problems


# The supervisor


@dataclass(frozen=True)
class RunSettings:
    root: Path
    plan: str
    draws: tuple[int, ...]
    max_hours: float
    usd_per_hour: float
    python: str
    done_grace_seconds: float = DONE_GRACE_SECONDS
    stall_seconds: float = cr.STALL_SECONDS
    poll_seconds: float = cr.POLL_SECONDS
    kill_grace_seconds: float = cr.KILL_GRACE_SECONDS
    deadline_scale: float = 1.0  # tests only


def check_settings(s: RunSettings) -> tuple[Command, ...]:
    commands = plan_commands(s.plan, s.draws)
    least = min_guard_hours(commands)
    if not least <= s.max_hours <= MAX_GUARD_HOURS:
        raise PodRunError(f"--max-hours {s.max_hours}: give at least {least:g} (the deadlines "
                          f"of the plan plus a margin) and at most {MAX_GUARD_HOURS:g}")
    if not 0 < s.usd_per_hour <= MAX_USD_PER_HOUR:
        raise PodRunError(f"--usd-per-hour {s.usd_per_hour}: give more than 0 and at most "
                          f"{MAX_USD_PER_HOUR}")
    for name in ("done_grace_seconds", "stall_seconds", "poll_seconds", "kill_grace_seconds",
                 "deadline_scale"):
        if getattr(s, name) <= 0:
            raise PodRunError(f"{name} must be positive")
    return commands


@dataclass(frozen=True)
class Hooks:
    """What touches the machine: the card, CUDA, the environment, the guard, the cgroup."""

    check_gpu: Callable[[], cr.GpuInfo]
    torch_ok: Callable[[Mapping[str, str]], bool]
    check_env: Callable[[Mapping[str, str]], dict[str, list[str]]]
    start_guard: Callable[[float, str, Mapping[str, str], Path], int]
    cancel_guards: Callable[[Path], list[int]]
    proc_environ: Callable[[], dict[str, str]]
    runpodctl: Callable[[], str | None]
    threads: Callable[[], tuple[int, str]]
    check_volume: Callable[[Path], None]


@dataclass(frozen=True)
class Context:
    settings: RunSettings
    hooks: Hooks
    run_id: str
    pod_id: str
    environ: Mapping[str, str]
    setup: Mapping[str, Any]
    revision: str
    threads: tuple[int, str]
    env: Mapping[str, str]
    removed: tuple[str, ...]
    env_diff: Mapping[str, Sequence[str]]
    pool_sha256: str


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    cmdline = Path(f"/proc/{pid}/cmdline")
    return not cmdline.parent.is_dir() or b"podrun" in cmdline.read_bytes()


def supervisor_pid(path: Path) -> int | None:
    """The pid of the live supervisor holding the lock ``path``, or None."""
    if not path.is_file():
        return None
    try:
        pid = int(json.loads(path.read_text(encoding="utf-8"))["pid"])
    except (ValueError, KeyError, TypeError):
        raise PodRunError(f"unreadable lock {path}: look at it, remove it by hand") from None
    return pid if _pid_alive(pid) else None


def take_lock(path: Path) -> None:
    """One supervisor at a time; a lock of a dead process (a restarted pod) is taken over."""
    text = json.dumps({"pid": os.getpid(), "time": utc_now().isoformat(timespec="seconds")})
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = supervisor_pid(path)
        if pid is not None:
            raise PodRunError(f"another supervisor (pid {pid}) holds {path}") from None
        log.warning("taking over the lock of a dead process")
        path.write_text(text, encoding="utf-8")
        return
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def write_atomic(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _begin_run(logs: Path, run_id: str) -> None:
    """CURRENT names this run; an earlier DONE.json is kept under its run id."""
    done = logs / DONE_FILE
    if done.is_file():
        try:
            old = str(json.loads(done.read_text(encoding="utf-8"))["run_id"])
        except (ValueError, KeyError, TypeError):
            old = ""
        if not _RUN_ID.match(old):
            old = f"unreadable-{utc_now():%Y%m%dT%H%M%S%fZ}"
            log.warning("the old %s is malformed; kept as DONE-%s.json", DONE_FILE, old)
        os.replace(done, logs / f"DONE-{old}.json")
    (logs / CURRENT_FILE).write_text(run_id + "\n", encoding="utf-8")


def _prepare(s: RunSettings, hooks: Hooks, run_id: str, environ: Mapping[str, str],
             commands: Sequence[Command]) -> Context:
    """Every check before the first command (an error refuses the whole plan)."""
    hooks.check_volume(s.root)
    commit = (s.root / "code" / "COMMIT").read_text(encoding="utf-8").strip()
    setup = read_setup_record((s.root / SETUP_OK).read_text(encoding="utf-8"), commit)
    pod_id = environ["RUNPOD_POD_ID"]
    if setup["pod_id"] != pod_id:
        raise PodRunError(f"setup.ok is of pod {setup['pod_id']}, this is {pod_id}")
    revision = cr.read_revision((s.root / "data" / REVISION_FILE).read_text(encoding="utf-8"))
    if revision != PINNED_REVISION:
        raise PodRunError(f"data/{REVISION_FILE} names {revision}, not {PINNED_REVISION}")
    cr.check_snapshot(str(s.root / "hf" / "hub"), MODEL, revision)
    problems = check_ids(s.root, commands)
    if problems:
        raise PodRunError("item lists: " + "; ".join(problems))
    threads = hooks.threads()
    env, removed = monitor_env(os.environ, str(s.root), threads[0])
    env_diff = hooks.check_env(env)
    return Context(s, hooks, run_id, pod_id, environ, setup, revision, threads, env, removed,
                   env_diff, cr.sha256_file(s.root / POOL_FILE))


def _finish(s: RunSettings, hooks: Hooks, run_id: str, start: datetime,
            results: Sequence[Mapping[str, Any]], refused: str, environ: Mapping[str, str],
            pod_id: str) -> int:
    done = done_record(run_id, s.plan, s.draws, results, start, utc_now(), refused)
    write_atomic(s.root / LOGS / DONE_FILE, done)
    if pod_id:
        pid = hooks.start_guard(s.done_grace_seconds, pod_id, environ, s.root / LOGS / GUARD_LOG)
        record_guard(s.root, pid)
    log.info("%s: %s", run_id, "all commands ok" if done["all_ok"] else f"not all ok {refused}")
    return 0 if done["all_ok"] else 1


@dataclass
class Progress:
    """What a plan has reached, so that DONE.json can be written after any error."""

    environ: dict[str, str] = field(default_factory=dict)
    pod_id: str = ""
    results: list[dict[str, Any]] = field(default_factory=list)


def _error_text(err: BaseException) -> str:
    return f"{type(err).__name__}: {err}"


def _run_guarded(s: RunSettings, hooks: Hooks, run_id: str, commands: Sequence[Command],
                 done: Progress) -> str:
    """Guard, checks, then every command; returns why the plan was refused ("" when it ran)."""
    done.environ = hooks.proc_environ()
    problems = guard_problems(done.environ, hooks.runpodctl())
    if problems:
        return "the guard cannot work: " + "; ".join(problems)
    pod_id = done.environ["RUNPOD_POD_ID"]
    guard = hooks.start_guard(s.max_hours * 3600, pod_id, done.environ, s.root / LOGS / GUARD_LOG)
    hooks.cancel_guards(s.root)  # after the new guard runs, so the pod is never unguarded
    record_guard(s.root, guard)
    done.pod_id = pod_id
    ctx = _prepare(s, hooks, run_id, done.environ, commands)
    for command in commands:
        done.results.append(_safe_command(ctx, command))
    return ""


def run_plan(s: RunSettings, hooks: Hooks) -> int:
    """The supervisor: 0 when every command of the plan is judged complete, else 1. After the
    plan has begun (CURRENT written), every error ends in DONE.json."""
    commands = check_settings(s)
    logs = s.root / LOGS
    logs.mkdir(parents=True, exist_ok=True)
    take_lock(logs / LOCK_NAME)
    try:
        start = utc_now()
        run_id = f"{run_id_prefix(s.plan, s.draws)}{start:%Y%m%dT%H%M%SZ}"
        _begin_run(logs, run_id)
        done = Progress()
        try:
            refused = _run_guarded(s, hooks, run_id, commands, done)
        except Exception as err:  # noqa: BLE001 - recorded in DONE.json, logged with its trace
            log.exception("the plan stopped")
            refused = _error_text(err)
        return _finish(s, hooks, run_id, start, done.results, refused, done.environ, done.pod_id)
    finally:
        (logs / LOCK_NAME).unlink(missing_ok=True)


@dataclass
class Watch:
    start: float
    activity: cr.OutputActivity = field(default_factory=cr.OutputActivity)
    batches: list[list[Any]] = field(default_factory=list)


def _pump(stream: TextIO, handle: TextIO, watch: Watch) -> None:
    for line in stream:
        handle.write(line)
        handle.flush()
        watch.activity.add(line)
        if _PROGRESS.search(line) and len(watch.batches) < MAX_BATCH_MARKS:
            watch.batches.append([round(time.monotonic() - watch.start, 1), line.strip()])


def _stop(proc: subprocess.Popen[str], grace: float) -> None:
    """SIGTERM to the process group, SIGKILL after the grace period."""
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _supervise(proc: subprocess.Popen[str], watched: Sequence[Path], watch: Watch,
               deadline: float, s: RunSettings) -> str:
    """Wait; stop on a stall or at the deadline. Returns "", "stall" or "deadline"."""
    dog = cr.StallWatchdog(s.stall_seconds, time.monotonic)
    while True:
        try:
            proc.wait(timeout=s.poll_seconds)
            return ""
        except subprocess.TimeoutExpired:
            pass
        stalled = dog.observe((cr.snapshot_files(watched), watch.activity.count))
        stop = "deadline" if time.monotonic() >= deadline else "stall" if stalled else ""
        if stop:
            log.warning("stopping the command: %s", stop)
            _stop(proc, s.kill_grace_seconds)
            return stop


def _run_watched(ctx: Context, argv: list[str], out: Path, log_path: Path,
                 seconds: float) -> tuple[int, str, list[list[Any]]]:
    s = ctx.settings
    watch = Watch(time.monotonic())
    deadline = watch.start + seconds * s.deadline_scale
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"command: {shlex.join(argv)}\n")
        handle.flush()
        proc = subprocess.Popen(argv, env=dict(ctx.env), cwd=str(s.root), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", start_new_session=True)
        try:
            reader = threading.Thread(target=_pump, args=(proc.stdout, handle, watch), daemon=True)
            reader.start()
            stop = _supervise(proc, [out / n for n in WATCHED_FILES], watch, deadline, s)
            reader.join(timeout=READER_JOIN_SECONDS)
        finally:
            if proc.poll() is None:  # an error in the supervisor: never leave the job running
                _stop(proc, s.kill_grace_seconds)
        handle.write(f"exit code {cr.shell_exit_status(proc.returncode)}, stop {stop or 'none'}\n")
    return cr.shell_exit_status(proc.returncode), stop, watch.batches


def _pre_checks(ctx: Context, command: Command) -> tuple[cr.GpuInfo | None, Judgement | None]:
    """The sbatch file's checks before its python command: inputs, the card, torch's CUDA."""
    root = ctx.settings.root
    missing = cr.missing_inputs([Path(ctx.settings.python), root / POOL_FILE,
                                 root / "runs" / LABEL_RUN / "labels.jsonl",
                                 root / "runs" / LABEL_RUN / "summary.json",
                                 root / "code" / "scripts" / "run_monitor_local.py",
                                 root / command.ids_file])
    if missing:
        return None, Judgement(False, f"missing: {', '.join(missing)}", 1)
    try:
        gpu = ctx.hooks.check_gpu()
    except (cr.CloudRunError, OSError, subprocess.CalledProcessError) as err:
        return None, Judgement(False, f"card check failed: {err}", 1)
    if not ctx.hooks.torch_ok(ctx.env):
        return gpu, Judgement(False, "torch sees no CUDA device", SBATCH_NO_CUDA)
    return gpu, None


def _safe_command(ctx: Context, command: Command) -> dict[str, Any]:
    """run_command; an unexpected error fails this command only, and the plan goes on."""
    start = utc_now()
    try:
        return run_command(ctx, command)
    except Exception as err:  # noqa: BLE001 - recorded in DONE.json, logged with its trace
        log.exception("%s: the supervisor failed", command.out_name)
        end = utc_now()
        wall = max(0.0, (end - start).total_seconds())
        return {"out": command.out_name, "draw": command.draw, "ok": False,
                "reason": f"the supervisor failed: {_error_text(err)}", "exit_status": None,
                "sbatch_exit": SBATCH_CRASH, "wall_seconds": wall,
                "usd": cost(wall, ctx.settings.usd_per_hour)["usd"],
                "start": cr.iso_times(start), "end": cr.iso_times(end)}


def run_command(ctx: Context, command: Command) -> dict[str, Any]:
    """One monitor command: checks, run, judgement, record; returns its DONE entry."""
    s = ctx.settings
    out = s.root / "runs" / command.out_name
    (out / LOGS).mkdir(parents=True, exist_ok=True)
    start = utc_now()
    argv = monitor_argv(s.python, str(s.root), command, ctx.revision)
    log.info("%s: %s", command.out_name, shlex.join(argv))
    gpu, refused = _pre_checks(ctx, command)
    status, stop, batches = None, "", []
    if refused is None:
        status, stop, batches = _run_watched(ctx, argv, out, out / LOGS /
                                             f"runpod-{start:%Y%m%dT%H%M%SZ}.log", command.seconds)
        refused = judge_monitor_exit(status, out / "summary.json")
    ids_path = s.root / command.ids_file
    facts = RunFacts(command, argv, s.plan, ctx.run_id, ctx.pod_id, gpu, ctx.setup, ctx.revision,
                     start, utc_now(), status, refused, stop, s.usd_per_hour, ctx.removed,
                     ctx.threads, cr.sha256_file(ids_path) if ids_path.is_file() else "",
                     ctx.pool_sha256, batches, ctx.environ, ctx.env_diff)
    record = pod_record(facts)
    with open(out / cr.CLOUD_RUNS_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    log.info("%s: ok %s, %s", command.out_name, record["ok"], record["reason"])
    return {"out": command.out_name, "draw": command.draw, "ok": record["ok"],
            "reason": record["reason"], "exit_status": status,
            "sbatch_exit": refused.sbatch_exit, "wall_seconds": record["wall_seconds"],
            "usd": record["cost_estimate"]["usd"], "start": record["start"], "end": record["end"]}
