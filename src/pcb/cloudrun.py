"""Pure helpers of the Modal runner of the recognition check (cloud/modal_recognition.py).

The rented run must be the cluster job cluster/set_recognition.sbatch with nothing changed:
the same command line, the same environment variables (plus HF_HUB_OFFLINE=1, the weights
being in a volume already), the same input checks, the same exit rule, and the software
versions of the cluster's Python environment (cloud/cluster-freeze-2026-12-05.txt). This
module holds every piece of that which can be tested without modal, ssh or a GPU, and a
small command line used by the shell scripts in cloud/::

    python -m pcb.cloudrun pins --freeze FILE --out-dir DIR
    python -m pcb.cloudrun check-rdir NAME
    python -m pcb.cloudrun sha256 FILE
    python -m pcb.cloudrun names --sha-file FILE
    python -m pcb.cloudrun verify --sha-file FILE --dir DIR [--inputs-dir DIR] [--names FILE]
    python -m pcb.cloudrun push-plan --pull-sha FILE --cluster-sha FILE --pulled-dir DIR \
        --back-dir DIR [--partial]
    python -m pcb.cloudrun install-cmd --rdir NAME --back-dir DIR --names FILE
    python -m pcb.cloudrun rebaseline --after FILE --pull-sha FILE --back-dir DIR \
        --out-dir DIR --out-sha FILE
    python -m pcb.cloudrun installed

No import of modal here, and nothing beyond the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

# The distributions whose installed version must equal the cluster's exactly. The first
# eighteen are the GPU stack; pyarrow and cloudpickle are the third-party distributions that
# importing pcb.recog_engine (and pcb.recog_check, which scripts/run_recognition.py also
# imports) loads: found with python -X importtime and sys.modules (numpy, pyarrow, and
# cloudpickle, which pyarrow imports), mapped with importlib.metadata.packages_distributions.
GPU_STACK: tuple[str, ...] = (
    "vllm", "torch", "transformers", "tokenizers", "safetensors", "accelerate", "peft",
    "flash-linear-attention", "fla-core", "flashinfer-python", "triton", "xgrammar",
    "compressed-tensors", "huggingface-hub", "numpy", "nvidia-cuda-runtime", "nvidia-cublas",
    "nvidia-nccl-cu13", "pyarrow", "cloudpickle",
)
# Freeze packages that may be missing on the rented machine. Empty: the whole freeze is
# installed and any missing package stops the run. Add a name only with the lead's approval.
ALLOWED_ABSENT: frozenset[str] = frozenset()
# The project's own distribution: src/pcb.egg-info is in git, so the job's interpreter sees it
# through PYTHONPATH (on the cluster too); its version is the staged commit, recorded apart.
PROJECT_DISTRIBUTION = "pcb"
REQUIREMENTS_FILE = "requirements-recognition.txt"
CONSTRAINTS_FILE = "constraints-recognition.txt"
FREEZE_PYTHON_SERIES = "3.12"  # the cluster's Python is 3.12.14

# The models the runner may run, each with its pinned revision file in ~/pcb/data (the name
# cluster/lib_model.sh reads: <basename>.REVISION). Any other model is refused.
RUNNER_MODELS: Mapping[str, str] = MappingProxyType({
    "Qwen/Qwen3.8-27B": "Qwen3.8-27B.REVISION", "Qwen/Qwen3.5-9B": "Qwen3.5-9B.REVISION"})
DEFAULT_RUNNER_MODEL = "Qwen/Qwen3.8-27B"  # the recognition check's base model
FIXED_OPTIONS = ("--dir", "--pool", "--model", "--revision")  # set by the runner, never by EXTRA
LIMIT_OPTION = "--limit"
OK_EXIT_CODES = (0, 134)  # 134: vLLM teardown after a complete run (the sbatch file's rule)
SHELL_SIGNAL_BASE = 128  # bash reports a death by signal N as 128 + N

A100_NAME_PREFIX = "NVIDIA A100"
A100_80_MIN_MIB = 79_000  # Qwen3.8-27B runs on an A100 80 GB only (it hung on an H100 NVL, 3 Dec)

STALL_SECONDS = 1_800
POLL_SECONDS = 30
COMMIT_EVERY_SECONDS = 300
KILL_GRACE_SECONDS = 60
FULL_TIMEOUT_SECONDS = 10_200  # the cluster job's 2 h 50 min
SMOKE_TIMEOUT_SECONDS = 2_700
# The run is stopped this long before Modal's hard timeout, so that the record and the final
# volume commit are written (SIGTERM grace, reader join, summary, record, two commits).
DEADLINE_MARGIN_SECONDS = 600
REPEAT_WINDOW = 8  # an output line counts as activity unless one of the last 8 kinds repeats

# Modal prices read on modal.com/pricing on PRICES_READ.
PRICES_READ = "2026-12-05"
A100_80GB_USD_PER_SECOND = 0.000747
CPU_CORE_USD_PER_SECOND = 0.0000131  # per physical core
MEMORY_GIB_USD_PER_SECOND = 0.00000222

SINGAPORE = timezone(timedelta(hours=8), "Asia/Singapore")  # no daylight saving
SECRET_MARKERS = ("TOKEN", "SECRET", "KEY", "PASSWORD", "CREDENTIAL", "AUTH")
MODAL_PREFIX = "MODAL_"

LOCK_FILE = "cloud_run.lock"
CLOUD_RUNS_FILE = "cloud_runs.jsonl"
LOGS_DIR = "logs"
INPUTS_PREFIX = "_inputs/"
# Files the run rewrites as a whole (removed and rewritten, or rewritten sorted): exempt from
# the prefix rule of a push, not from the unchanged-since-pull rule.
REWRITTEN_FILES = frozenset({"summary.json", "summary.md", "detect_scores.jsonl",
                             "ask_replies.jsonl"})
# Rewritten files whose records must all survive: the fields of each record's key
# (pcb.recog_engine.detect_key and reply_key; the script never deletes a line).
KEYED_FILES: Mapping[str, tuple[str, ...]] = {"detect_scores.jsonl": ("key", "mode"),
                                              "ask_replies.jsonl": ("key",)}
INCOMING_DIR = ".incoming"  # pushed files land here on the cluster before they are moved
HASH_CHUNK_BYTES = 1024 * 1024

_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+!_-]*$")
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RDIR = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_FILE_PART = r"[A-Za-z0-9_][A-Za-z0-9._-]*"
_RUN_FILE = re.compile(rf"^(?:{_FILE_PART}/)?{_FILE_PART}$")
_DIGITS = re.compile(r"\d+")
_PROGRESS = re.compile(r": a batch of \d+ (?:scored|answered)\s*$")


class CloudRunError(ValueError):
    """A rented run would differ from the cluster job, or an input is malformed."""


# The freeze and the pin files


def canonical_name(name: str) -> str:
    """PEP 503: lower case, every run of -, _ and . as one -."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_freeze(text: str) -> dict[str, str]:
    """``pip freeze --all`` output: canonical name to version. Blank lines are skipped."""
    out: dict[str, str] = {}
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.strip()
        if not line:
            continue
        name, sep, version = line.partition("==")
        if not sep or not _NAME.match(name) or not _VERSION.match(version):
            raise CloudRunError(f"freeze line {number}: {raw!r} is not name==version")
        key = canonical_name(name)
        if key in out:
            raise CloudRunError(f"freeze line {number}: {key} appears twice")
        out[key] = version
    return out


def stack_pins(freeze: Mapping[str, str]) -> dict[str, str]:
    """The freeze's version of every GPU_STACK name; a missing name is an error."""
    missing = [name for name in GPU_STACK if name not in freeze]
    if missing:
        raise CloudRunError(f"not in the freeze: {', '.join(missing)}")
    return {name: freeze[name] for name in GPU_STACK}


def requirements_text(freeze: Mapping[str, str]) -> str:
    return "".join(f"{name}=={version}\n" for name, version in stack_pins(freeze).items())


def constraints_text(freeze: Mapping[str, str]) -> str:
    """Every freeze line, so that each transitive dependency gets the cluster's version."""
    stack_pins(freeze)
    return "".join(f"{name}=={freeze[name]}\n" for name in sorted(freeze))


def write_pins(freeze_path: Path, out_dir: Path) -> tuple[Path, Path]:
    freeze = parse_freeze(freeze_path.read_text(encoding="utf-8"))
    req, con = out_dir / REQUIREMENTS_FILE, out_dir / CONSTRAINTS_FILE
    req.write_text(requirements_text(freeze), encoding="utf-8")
    con.write_text(constraints_text(freeze), encoding="utf-8")
    return req, con


# Versions on the rented machine


def installed_versions(names: Sequence[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def version_mismatches(expected: Mapping[str, str], installed: Mapping[str, str | None],
                       names: Sequence[str]) -> list[str]:
    """One readable line per name whose installed version differs (missing counts)."""
    out = []
    for name in names:
        want, have = expected.get(name), installed.get(name)
        if have is None:
            out.append(f"{name}: not installed (cluster {want})")
        elif have != want:
            out.append(f"{name}: installed {have}, cluster {want}")
    return out


def distributions_by_name(dists: Iterable[tuple[str, str]]) -> dict[str, str]:
    """(name, version) pairs in sys.path order as canonical name to version; the first of a
    name wins, as for an import (a copy later on the path is shadowed)."""
    out: dict[str, str] = {}
    for name, version in dists:
        out.setdefault(canonical_name(name), version)
    return out


def installed_all() -> dict[str, str]:
    """Every distribution this interpreter sees, in the way an import resolves it."""
    return distributions_by_name((d.metadata["Name"], d.version) for d in metadata.distributions()
                                 if d.metadata["Name"])


def environment_diff(freeze: Mapping[str, str],
                     installed: Mapping[str, str | None]) -> dict[str, list[str]]:
    """The whole environment against the whole freeze: missing, different and extra packages
    (the project's own distribution left out)."""
    have = {k: v for k, v in installed.items() if v is not None and k != PROJECT_DISTRIBUTION}
    return {"missing": [f"{n}=={freeze[n]}" for n in sorted(freeze) if n not in have],
            "different": [f"{n}: installed {have[n]}, cluster {freeze[n]}" for n in sorted(freeze)
                          if n in have and have[n] != freeze[n]],
            "extra": [f"{n}=={have[n]}" for n in sorted(have) if n not in freeze]}


def environment_problems(diff: Mapping[str, Sequence[str]],
                         allowed_absent: frozenset[str] = ALLOWED_ABSENT) -> list[str]:
    """Every difference, except a missing package the lead allowed to be absent."""
    missing = [m for m in diff["missing"] if m.split("==", 1)[0] not in allowed_absent]
    return ([f"missing {m}" for m in missing] + [f"different {d}" for d in diff["different"]]
            + [f"extra {e}" for e in diff["extra"]])


def check_python_series(version: str, series: str = FREEZE_PYTHON_SERIES) -> None:
    if version != series and not version.startswith(series + "."):
        raise CloudRunError(f"Python {version} is not of the cluster's series {series}")


# Revision, folder name, command line and environment


def read_revision(text: str) -> str:
    """The pinned commit: exactly one 40-hex sha (surrounding whitespace allowed)."""
    sha = text.strip()
    if not _SHA1.match(sha):
        raise CloudRunError(f"a REVISION file must hold one 40-hex commit sha, not {text!r}")
    return sha


def check_runner_model(model: str) -> str:
    """The model itself when RUNNER_MODELS allows it; any other is refused."""
    if model not in RUNNER_MODELS:
        raise CloudRunError(f"{model!r} is not a model this runner may run: {sorted(RUNNER_MODELS)}")
    return model


def runner_revision_file(model: str) -> str:
    """The name of the model's pinned revision file (in ~/pcb/data, and /runs/_inputs)."""
    return RUNNER_MODELS[check_runner_model(model)]


def check_rdir_name(name: str) -> str:
    """A run folder name: letters, digits, - and _, no slash, no dot, not _inputs."""
    if not _RDIR.match(name):
        raise CloudRunError(f"run folder {name!r}: use letters, digits, - and _ only")
    return name


def _option_of(token: str) -> str | None:
    return token.split("=", 1)[0] if token.startswith("--") and len(token) > 2 else None


def sets_option(extra: Sequence[str], option: str) -> bool:
    """True when an argument names ``option``, also as --opt=value or an abbreviation of it
    (argparse accepts unique prefixes)."""
    return any((opt := _option_of(t)) is not None and option.startswith(opt) for t in extra)


def recognition_argv(python: str, code_dir: str, rdir: str, pool: str, model: str,
                     revision: str, extra: Sequence[str]) -> list[str]:
    """The command of cluster/set_recognition.sbatch; EXTRA may not set the fixed options."""
    for option in FIXED_OPTIONS:
        if sets_option(extra, option):
            raise CloudRunError(f"extra arguments {list(extra)}: this sets {option}, "
                                "which the runner fixes")
    return [python, f"{code_dir}/scripts/run_recognition.py", "gpu", "--dir", rdir, "--pool", pool,
            "--model", model, "--revision", revision, *extra]


def check_limit_rule(extra: Sequence[str], smoke: bool) -> None:
    """A smoke run needs --limit; a full run must not have it."""
    limited = sets_option(extra, LIMIT_OPTION)
    if smoke and not limited:
        raise CloudRunError("a smoke run needs --limit N in its extra arguments")
    if not smoke and limited:
        raise CloudRunError("a full run must not have --limit (use the smoke run)")


RECOGNITION_ENV_REMOVED = ("VLLM_BATCH_INVARIANT", "VLLM_USE_FLASHINFER_SAMPLER")


def recognition_env(base: Mapping[str, str], code_dir: str, hf_cache: str,
                    cache_root: str) -> tuple[dict[str, str], tuple[str, ...]]:
    """(the job's environment, the names removed from ``base``).

    The sbatch file's variables plus HF_HUB_OFFLINE=1. The vLLM switches are set by the
    script from its model table, as on the cluster, so they are removed from ``base``.
    """
    removed = tuple(name for name in RECOGNITION_ENV_REMOVED if name in base)
    env = {k: v for k, v in base.items() if k not in RECOGNITION_ENV_REMOVED}
    env.update({"PYTHONPATH": f"{code_dir}/src", "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_CACHE": hf_cache, "VLLM_CACHE_ROOT": f"{cache_root}/vllm",
                "TRITON_CACHE_DIR": f"{cache_root}/triton", "HF_HUB_OFFLINE": "1"})
    return env, removed


def missing_inputs(paths: Sequence[Path]) -> list[str]:
    return [str(p) for p in paths if not p.exists()]


def snapshot_dir(hub: str, model: str, revision: str) -> Path:
    """Where huggingface_hub keeps the files of ``model`` at commit ``revision``."""
    rev = read_revision(revision)
    return Path(hub) / f"models--{model.replace('/', '--')}" / "snapshots" / rev


def is_pinned_snapshot(path: Path, hub: str, model: str, revision: str) -> bool:
    """True when ``path`` is the pinned snapshot folder, links resolved on both sides (Modal
    mounts a volume through a link, and huggingface_hub returns the resolved path)."""
    return Path(path).resolve() == snapshot_dir(hub, model, revision).resolve()


def check_snapshot(hub: str, model: str, revision: str) -> Path:
    """The pinned snapshot must hold config.json and at least one .safetensors file."""
    snap = snapshot_dir(hub, model, revision)
    if not (snap / "config.json").is_file():
        raise CloudRunError(f"no {snap}/config.json: run the download first")
    if not any(snap.glob("*.safetensors")):
        raise CloudRunError(f"{snap} holds no .safetensors file: run the download again")
    return snap


# Exit judgement


def shell_exit_status(returncode: int) -> int:
    """A subprocess return code as bash reports it (a death by signal N is 128 + N)."""
    return SHELL_SIGNAL_BASE - returncode if returncode < 0 else returncode


def judge_exit(status: int, summary_path: Path) -> tuple[bool, str]:
    """The sbatch file's rule: 0 or 134, and summary.json saying complete true."""
    if status not in OK_EXIT_CODES:
        return False, f"exit code {status}"
    if not summary_path.is_file():
        return False, "no summary.json: the run did not finish"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        return False, f"summary.json is not readable JSON ({err})"
    if not isinstance(summary, dict) or "complete" not in summary:
        return False, "summary.json has no key complete"
    if summary["complete"] is not True:
        return False, f"summary.json says complete {json.dumps(summary['complete'])}"
    return True, f"exit code {status}, summary.json says complete true"


# The card


@dataclass(frozen=True)
class GpuInfo:
    name: str
    memory_mib: int
    driver: str


def parse_nvidia_smi(text: str) -> list[GpuInfo]:
    """Rows of ``--query-gpu=name,memory.total,driver_version --format=csv[,noheader,nounits]``."""
    rows = [line for line in text.strip().split("\n") if line.strip()]
    if rows and rows[0].replace(" ", "").startswith("name,memory.total"):
        rows = rows[1:]
    if not rows:
        raise CloudRunError("nvidia-smi listed no GPU")
    out = []
    for row in rows:
        parts = [p.strip() for p in row.split(",")]
        memory = parts[1].removesuffix("MiB").strip() if len(parts) == 3 else ""
        if not memory.isdigit():
            raise CloudRunError(f"nvidia-smi row {row!r} is not name, memory MiB, driver")
        out.append(GpuInfo(parts[0], int(memory), parts[2]))
    return out


def require_a100_80(gpus: Sequence[GpuInfo]) -> GpuInfo:
    """Exactly one NVIDIA A100 with at least A100_80_MIN_MIB of memory."""
    if len(gpus) != 1:
        raise CloudRunError(f"expected one GPU, got {len(gpus)}: {list(gpus)}")
    gpu = gpus[0]
    if not gpu.name.startswith(A100_NAME_PREFIX) or gpu.memory_mib < A100_80_MIN_MIB:
        raise CloudRunError(f"{gpu.name} with {gpu.memory_mib} MiB is not an A100 80 GB; "
                            "Qwen3.8-27B runs on an A100 80 GB only")
    return gpu


# Stall watchdog


def snapshot_files(paths: Sequence[Path]) -> tuple[tuple[str, int, int], ...]:
    """(path, size, mtime in ns) per path; a file that does not exist yet is (path, -1, -1)."""
    out = []
    for path in paths:
        try:
            info = path.stat()
        except FileNotFoundError:
            out.append((str(path), -1, -1))
        else:
            out.append((str(path), info.st_size, info.st_mtime_ns))
    return tuple(out)


@dataclass
class StallWatchdog:
    """observe() is True once the snapshot has not changed for ``stall_seconds``."""

    stall_seconds: float
    clock: Callable[[], float]
    _last: object = field(default=None, init=False)
    _since: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.stall_seconds <= 0:
            raise CloudRunError("stall_seconds must be positive")

    def observe(self, snapshot: object) -> bool:
        now = self.clock()
        if self._since is None or snapshot != self._last:
            self._last, self._since = snapshot, now
            return False
        return now - self._since >= self.stall_seconds


def internal_deadline(start: float, timeout_seconds: float,
                      margin: float = DEADLINE_MARGIN_SECONDS) -> float:
    """When the run is stopped, on the clock of ``start``: before Modal's own timeout."""
    if timeout_seconds <= margin:
        raise CloudRunError(f"a timeout of {timeout_seconds} s leaves no room for the margin")
    return start + timeout_seconds - margin


def supervise_action(*, now: float, deadline: float, stalled: bool, last_commit: float,
                     commit_every: float = COMMIT_EVERY_SECONDS) -> str:
    """What the supervisor does at one poll: deadline, stall, commit or wait."""
    if now >= deadline:
        return "deadline"
    if stalled:
        return "stall"
    return "commit" if now - last_commit >= commit_every else "wait"


def commit_failure_kind(message: str) -> str:
    """Volume.commit() sends the commit and then reloads; a reload fails while files are open
    (modal/volume.py), which does not mean that the commit failed."""
    return "reload" if "open files" in message.lower() else "commit"


@dataclass
class OutputActivity:
    """Counts output lines as activity, except a line whose kind (digits ignored) is one of the
    last REPEAT_WINDOW kinds: a hang that repeats a warning does not look alive."""

    window: int = REPEAT_WINDOW
    count: int = 0
    _recent: deque[str] = field(default_factory=deque, init=False)

    def add(self, line: str) -> bool:
        kind = _DIGITS.sub("#", line).strip()
        if not kind or kind in self._recent:
            return False
        self._recent.append(kind)
        while len(self._recent) > self.window:
            self._recent.popleft()
        self.count += 1
        return True


def is_progress_line(line: str) -> bool:
    """A batch line of pcb.recog_engine ("asks: a batch of N answered", "... N scored")."""
    return _PROGRESS.search(line) is not None


def longest_gap(times: Sequence[float], start: float = 0.0) -> float | None:
    """The longest time between the start and the batch lines, or between two of them."""
    if not times:
        return None
    points = [start, *times]
    return max(b - a for a, b in zip(points, points[1:]))


# Cost, times and the run record


def cost_estimate(seconds: float, cpu_cores: float, mem_gib: float,
                  gpus: int = 1) -> dict[str, Any]:
    """Modal's price of a container of this size for ``seconds`` (an estimate: the bill counts
    the container's whole life and may differ)."""
    if seconds < 0 or cpu_cores < 0 or mem_gib < 0 or gpus < 0:
        raise CloudRunError("cost_estimate takes no negative amounts")
    gpu = seconds * gpus * A100_80GB_USD_PER_SECOND
    cpu = seconds * cpu_cores * CPU_CORE_USD_PER_SECOND
    memory = seconds * mem_gib * MEMORY_GIB_USD_PER_SECOND
    return {"gpu_usd": gpu, "cpu_usd": cpu, "memory_usd": memory, "total_usd": gpu + cpu + memory,
            "seconds": seconds, "gpus": gpus, "cpu_cores": cpu_cores, "mem_gib": mem_gib,
            "prices_read": PRICES_READ,
            "prices_usd_per_second": {"a100_80gb": A100_80GB_USD_PER_SECOND,
                                      "cpu_core": CPU_CORE_USD_PER_SECOND,
                                      "memory_gib": MEMORY_GIB_USD_PER_SECOND}}


def iso_times(moment: datetime) -> dict[str, str]:
    if moment.tzinfo is None:
        raise CloudRunError("times must carry a time zone")
    return {"utc": moment.astimezone(timezone.utc).isoformat(timespec="seconds"),
            "sgt": moment.astimezone(SINGAPORE).isoformat(timespec="seconds")}


def modal_environment(env: Mapping[str, str]) -> dict[str, str]:
    """The MODAL_* variables, without any whose name holds TOKEN, SECRET or KEY."""
    return {k: v for k, v in sorted(env.items()) if k.startswith(MODAL_PREFIX)
            and not any(marker in k.upper() for marker in SECRET_MARKERS)}


def run_record(*, function: str, gpu: GpuInfo, python_version: str,
               installed: Mapping[str, str | None], mismatches: Sequence[str], commit: str,
               model: str, revision: str, rdir: str, extra: Sequence[str], pool_sha256: str,
               start: datetime, end: datetime, exit_status: int | None, ok: bool, reason: str,
               watchdog_stopped: bool, cpu_cores: float, mem_gib: float,
               env: Mapping[str, str], removed_env: Sequence[str],
               commit_failures: Sequence[str], reload_failures: Sequence[str],
               env_diff: Mapping[str, Sequence[str]], deadline_stopped: bool,
               runner_sha256: Mapping[str, str],
               batches: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """One line of <rdir>/cloud_runs.jsonl."""
    wall = (end - start).total_seconds()
    if wall < 0:
        raise CloudRunError("the run ends before it starts")
    return {"provider": "modal", "function": function,
            "gpu": {"name": gpu.name, "memory_mib": gpu.memory_mib, "driver": gpu.driver},
            "python": python_version, "versions": dict(installed), "mismatches": list(mismatches),
            "commit": commit, "model": model, "revision": revision, "rdir": rdir,
            "extra_args": list(extra), "pool_sha256": pool_sha256, "start": iso_times(start),
            "end": iso_times(end), "wall_seconds": wall, "exit_status": exit_status, "ok": ok,
            "reason": reason, "watchdog_stopped": watchdog_stopped,
            "cost_estimate": cost_estimate(wall, cpu_cores, mem_gib),
            "modal_env": modal_environment(env), "removed_env": list(removed_env),
            "volume_commit_failures": list(commit_failures),
            "volume_reload_failures": list(reload_failures),
            "environment_diff": {k: list(v) for k, v in env_diff.items()},
            "deadline_stopped": deadline_stopped, "runner_sha256": dict(runner_sha256),
            "batches": [list(b) for b in batches],
            "longest_batch_gap_seconds": longest_gap([float(b[0]) for b in batches])}


# Hashes (the prefix rule and the push plan are in pcb.cloudrun_push)


def sha256_file(path: Path, chunk_bytes: int = HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


# Run lock


def lock_text(now: float, timeout_seconds: int, function: str, task: str, call: str) -> str:
    return json.dumps({"created": now, "timeout_seconds": timeout_seconds, "function": function,
                       "task": task, "call": call}) + "\n"


def lock_is_fresh(text: str, now: float) -> bool:
    """True while the lock is younger than the timeout of the function that wrote it."""
    try:
        lock = json.loads(text)
        created, timeout = float(lock["created"]), float(lock["timeout_seconds"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        raise CloudRunError(f"unreadable run lock ({err}); look at it and remove it "
                            "by hand") from None
    return now - created < timeout


def lock_blocks(text: str, now: float, call: str) -> bool:
    """True when a fresh lock belongs to another function call. Modal runs a preempted input
    again under the same call id, so that restart takes the lock over."""
    if not lock_is_fresh(text, now):
        return False
    return not call or json.loads(text).get("call") != call


class LockStore(Protocol):
    """The part of modal.Dict that the run lock uses."""

    def get(self, key: str, default: Any = None) -> Any: ...

    def put(self, key: str, value: Any, *, skip_if_exists: bool = False) -> bool: ...

    def pop(self, key: str, default: Any = None) -> Any: ...


def acquire_lock(store: LockStore, key: str, text: str, now: float, call: str) -> str | None:
    """Take the lock of a run folder; None when taken, else the holder's lock text.

    put(skip_if_exists=True) is atomic (modal/dict.py), so of two calls only one gets a free
    lock. A stale lock, or one of this call (a restart), is taken over by pop and put; when
    the popped lock is not the one read, another call took it first: it is put back."""
    if store.put(key, text, skip_if_exists=True):
        return None
    held = store.get(key)
    if held is not None and lock_blocks(held, now, call):
        return held
    popped = store.pop(key, None)
    if popped is not None and popped != held:
        store.put(key, popped, skip_if_exists=True)
        return popped
    return None if store.put(key, text, skip_if_exists=True) else store.get(key, "another lock")


def release_lock(store: LockStore, key: str, text: str) -> bool:
    """Remove the lock only when it is this run's (another call's lock is put back)."""
    popped = store.pop(key, None)
    if popped is not None and popped != text:
        store.put(key, popped, skip_if_exists=True)
        return False
    return popped is not None


# The runner files of a launch


def runner_drift(repo: Path, commit: str, paths: Sequence[str]) -> list[str]:
    """Runner files (relative to ``repo``) whose bytes differ from those in ``commit``."""
    out = []
    for path in paths:
        done = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"],
                              capture_output=True, check=False)
        if done.returncode != 0:
            out.append(f"{path}: not in commit {commit}")
        elif (repo / path).read_bytes() != done.stdout:
            out.append(f"{path}: differs from commit {commit}")
    return out


# Command line


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pcb.cloudrun")
    sub = p.add_subparsers(dest="command", required=True)
    pins = sub.add_parser("pins", help="write the requirements and constraints files")
    pins.add_argument("--freeze", required=True, type=Path)
    pins.add_argument("--out-dir", required=True, type=Path)
    sub.add_parser("check-rdir", help="exit 1 for a bad run folder name").add_argument("name")
    sub.add_parser("sha256", help="print a file's sha256").add_argument("file", type=Path)
    names = sub.add_parser("names", help="print the checked names of a sha256sum list")
    names.add_argument("--sha-file", required=True, type=Path)
    verify = sub.add_parser("verify", help="compare local files with a sha256sum list")
    verify.add_argument("--sha-file", required=True, type=Path)
    verify.add_argument("--dir", required=True, type=Path)
    verify.add_argument("--inputs-dir", type=Path)
    verify.add_argument("--names", type=Path, help="check only these names (one per line)")
    push = sub.add_parser("push-plan", help="print the files to copy back, or refuse")
    for name in ("--pull-sha", "--cluster-sha", "--pulled-dir", "--back-dir"):
        push.add_argument(name, required=True, type=Path)
    push.add_argument("--partial", action="store_true", help="push a running or failed run")
    install = sub.add_parser("install-cmd", help="print the remote command of a push")
    install.add_argument("--rdir", required=True)
    for name in ("--back-dir", "--names"):
        install.add_argument(name, required=True, type=Path)
    base = sub.add_parser("rebaseline", help="a new pull record after a checked push")
    for name in ("--after", "--pull-sha", "--back-dir", "--out-dir", "--out-sha"):
        base.add_argument(name, required=True, type=Path)
    sub.add_parser("installed", help="print every installed distribution as JSON")
    return p


def _read_sha(path: Path) -> dict[str, str]:
    from pcb.cloudrun_push import parse_sha256sum

    return parse_sha256sum(path.read_text(encoding="utf-8"))


def _cli_verify(args: argparse.Namespace) -> int:
    from pcb.cloudrun_push import verify_sha

    names = None
    if args.names is not None:
        names = [n for n in args.names.read_text(encoding="utf-8").split("\n") if n.strip()]
    problems = verify_sha(_read_sha(args.sha_file), args.dir, args.inputs_dir, names)
    for line in problems:
        print(line, file=sys.stderr)
    return 1 if problems else 0


def _cli_push_plan(args: argparse.Namespace) -> int:
    from pcb.cloudrun_push import push_plan

    plan = push_plan(_read_sha(args.pull_sha), _read_sha(args.cluster_sha), args.pulled_dir,
                     args.back_dir, partial=args.partial)
    for line in plan.notes:
        print(f"note: {line}", file=sys.stderr)
    for line in plan.problems:
        print(f"refused: {line}", file=sys.stderr)
    for name in plan.copy:
        print(name)
    return 1 if plan.problems else 0


def _cli_install_cmd(args: argparse.Namespace) -> int:
    from pcb.cloudrun_push import install_command

    names = [n for n in args.names.read_text(encoding="utf-8").split("\n") if n.strip()]
    print(install_command(args.rdir, {n: sha256_file(args.back_dir / n) for n in names}))
    return 0


def _cli_simple(args: argparse.Namespace) -> int:
    from pcb.cloudrun_push import rebaseline

    if args.command == "pins":
        print("\n".join(map(str, write_pins(args.freeze, args.out_dir))))
    elif args.command == "check-rdir":
        check_rdir_name(args.name)
    elif args.command == "sha256":
        print(sha256_file(args.file))
    elif args.command == "names":
        print("\n".join(_read_sha(args.sha_file)))
    elif args.command == "installed":
        print(json.dumps(installed_all(), sort_keys=True))
    else:
        rebaseline(args.after, args.pull_sha, args.back_dir, args.out_dir, args.out_sha)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands = {"verify": _cli_verify, "push-plan": _cli_push_plan,
                "install-cmd": _cli_install_cmd}
    try:
        return commands.get(args.command, _cli_simple)(args)
    except CloudRunError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # run the importable copy: pcb.cloudrun_push raises the CloudRunError of pcb.cloudrun, not
    # the one of this __main__ module
    from pcb.cloudrun import main as _main

    raise SystemExit(_main())
