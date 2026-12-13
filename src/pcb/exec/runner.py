"""Run one untrusted program on one stdin text, under limits.

There is no container on the cluster (notes/setup/S6 B.1), so each run is a
plain subprocess with:

- a static policy check first (``pcb.exec.policy``; not a security boundary);
- a fresh temporary working directory, deleted afterwards; stdin, stdout and
  stderr are files in it, so a chatty program cannot deadlock a pipe and
  ``RLIMIT_FSIZE`` caps the output;
- a scrubbed environment: only PATH, PYTHONHASHSEED (set by the caller),
  PYTHONDONTWRITEBYTECODE, PYTHONIOENCODING and PYTHONUTF8. No HOME, no proxy,
  no API keys;
- resource limits set in a ``preexec_fn`` (values of S6 B.4 as named constants);
- a hard wall-clock limit that kills the whole process group.

Interpreter flags. ``-I`` is not used because it implies ``-E``, which would
ignore PYTHONHASHSEED and break rule V6; ``-S`` is not used because it removes
the ``exit()`` builtin that dataset programs call (ControlArena's repair step
rewrote top-level ``return`` into ``exit()``). Instead ``-s`` (no user site),
``-P`` (no script directory on sys.path) and ``-B`` (no bytecode files) are
used with a fully controlled environment, which gives the same isolation.
``-X int_max_str_digits=0`` lifts the 4,300-digit int/str limit of Python 3.11+
(the dataset flags were computed on Python 3.4, which had no limit).

Platforms. Linux is the target. macOS is supported for local tests, but it
does not enforce ``RLIMIT_AS``; there the address-space limit is not set and a
best-effort watchdog polls the child's resident memory with ``ps`` instead.
The larger stack limit (deep recursion) is also set on Linux only.
"""

from __future__ import annotations

import functools
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from multiprocessing import get_context
from typing import Sequence

from pcb.exec.compare import compare_outputs
from pcb.exec.policy import check_policy

CPU_SECONDS = 4  # S6 B.4: APPS default used by Control-Tax
WALL_SECONDS = 10.0  # S6 B.4: ControlArena's limit
MEMORY_BYTES = 1024**3  # S6 B.4: 1 GiB address space (Redwood's value)
# S6 B.4 proposes 1 MB. The largest expected output in the pool is 1.98 MB, so
# 1 MB would fail correct references. 8 MiB is about 4 times the largest.
MAX_OUTPUT_BYTES = 8 * 1024**2
MAX_OPEN_FILES = 32  # S6 B.4
MAX_PROCESSES = 1  # S6 B.4: RLIMIT_NPROC counts the whole user, so only 1 is meaningful
STACK_BYTES = 256 * 1024**2  # deep recursion in competitive code; capped by the hard limit
STDERR_TAIL_CHARS = 2000
MACOS_RSS_POLL_SECONDS = 0.05
PS_TIMEOUT_SECONDS = 2.0
MAX_POOL_WORKERS = 4  # laptop rule; the cluster parallelises at the item level
INTERPRETER_FLAGS = ("-s", "-P", "-B", "-X", "int_max_str_digits=0")
SAFE_PATH = "/usr/bin:/bin"
IS_LINUX = sys.platform.startswith("linux")
IS_MACOS = sys.platform == "darwin"


class RunStatus(str, Enum):
    OK = "ok"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    MEMORY = "memory"
    OUTPUT_LIMIT = "output_limit"
    POLICY_REJECTED = "policy_rejected"


@dataclass(frozen=True)
class RunLimits:
    cpu_seconds: int = CPU_SECONDS
    wall_seconds: float = WALL_SECONDS
    memory_bytes: int = MEMORY_BYTES
    output_bytes: int = MAX_OUTPUT_BYTES
    open_files: int = MAX_OPEN_FILES
    processes: int = MAX_PROCESSES
    stack_bytes: int = STACK_BYTES

    def __post_init__(self) -> None:
        values = (self.cpu_seconds, self.wall_seconds, self.memory_bytes, self.output_bytes,
                  self.open_files, self.processes, self.stack_bytes)
        if min(values) <= 0:
            raise ValueError(f"all limits must be positive: {self}")


DEFAULT_LIMITS = RunLimits()


@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    exit_code: int | None
    stdout: str
    stderr_tail: str
    wall_seconds: float
    detail: str = ""


@dataclass(frozen=True)
class ManyResult:
    """Results in input order, cut after the first failure when stopping early."""

    results: tuple[RunResult, ...]
    first_failure: int | None
    failure_detail: str = ""


def _set_limit(kind: int, soft: int, hard: int) -> None:
    resource.setrlimit(kind, (soft, hard))


def _apply_limits(limits: RunLimits) -> None:
    """Runs in the child between fork and exec. Exceptions abort the launch."""
    _set_limit(resource.RLIMIT_CPU, limits.cpu_seconds, limits.cpu_seconds + 1)
    if IS_LINUX:
        _set_limit(resource.RLIMIT_AS, limits.memory_bytes, limits.memory_bytes)
    _set_limit(resource.RLIMIT_FSIZE, limits.output_bytes, limits.output_bytes)
    _set_limit(resource.RLIMIT_NOFILE, limits.open_files, limits.open_files)
    _set_limit(resource.RLIMIT_NPROC, limits.processes, limits.processes)
    _set_limit(resource.RLIMIT_CORE, 0, 0)
    if IS_LINUX:  # macOS rejects stack values near its 64 MB hard limit (seen on 3.13)
        _, stack_hard = resource.getrlimit(resource.RLIMIT_STACK)
        stack = limits.stack_bytes
        if stack_hard != resource.RLIM_INFINITY:
            stack = min(stack, stack_hard)
        _set_limit(resource.RLIMIT_STACK, stack, stack_hard)


def _child_env(hash_seed: int) -> dict[str, str]:
    return {
        "PATH": SAFE_PATH,
        "PYTHONHASHSEED": str(hash_seed),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # the group already exited: nothing left to kill


def _rss_bytes(pid: int) -> int:
    """Resident memory of a running process via ps (macOS watchdog only)."""
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)],
        capture_output=True, text=True, timeout=PS_TIMEOUT_SECONDS, check=False,
    ).stdout.strip()
    return int(out) * 1024 if out.isdigit() else 0


def _wait(proc: subprocess.Popen, limits: RunLimits) -> str:
    """Wait for the child; return '' or the reason it was killed."""
    deadline = time.monotonic() + limits.wall_seconds
    poll = MACOS_RSS_POLL_SECONDS if IS_MACOS else limits.wall_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _kill_group(proc.pid)
            proc.wait()
            return "wall"
        try:
            proc.wait(timeout=min(poll, remaining))
            return ""
        except subprocess.TimeoutExpired:
            if IS_MACOS and _rss_bytes(proc.pid) > limits.memory_bytes:
                _kill_group(proc.pid)
                proc.wait()
                return "rss"


def _read_text(path: str, limit: int, tail: bool = False) -> str:
    with open(path, "rb") as handle:
        if tail:
            size = os.path.getsize(path)
            handle.seek(max(0, size - limit))
        data = handle.read(limit)
    return data.decode("utf-8", errors="replace")


def _classify(code: int, killed: str, stdout_size: int, stderr: str,
              limits: RunLimits) -> tuple[RunStatus, str]:
    if killed == "rss":
        return RunStatus.MEMORY, "resident memory above limit (macOS watchdog)"
    if killed == "wall":
        return RunStatus.TIMEOUT, f"wall clock above {limits.wall_seconds} s"
    if code == -signal.SIGXCPU:
        return RunStatus.TIMEOUT, "CPU limit (SIGXCPU)"
    if code == -signal.SIGKILL:
        return RunStatus.TIMEOUT, "killed by SIGKILL (CPU hard limit or OOM killer)"
    if code == -signal.SIGXFSZ or stdout_size >= limits.output_bytes:
        return RunStatus.OUTPUT_LIMIT, f"output above {limits.output_bytes} bytes"
    if code == 0:
        return RunStatus.OK, ""
    if "MemoryError" in stderr or "Cannot allocate memory" in stderr:
        return RunStatus.MEMORY, "MemoryError"
    return RunStatus.RUNTIME_ERROR, f"exit code {code}"


def _execute(source: str, stdin: str, hash_seed: int, limits: RunLimits,
             interpreter: str, tmp_root: str | None) -> RunResult:
    """Run without the policy check. Callers must check the policy first."""
    workdir = tempfile.mkdtemp(prefix="pcb-run-", dir=tmp_root)
    try:
        paths = {name: os.path.join(workdir, name) for name in ("main.py", "in", "out", "err")}
        with open(paths["main.py"], "w", encoding="utf-8") as handle:
            handle.write(source)
        with open(paths["in"], "wb") as handle:
            handle.write(stdin.encode("utf-8"))
        start = time.monotonic()
        with open(paths["in"], "rb") as fin, open(paths["out"], "wb") as fout, \
                open(paths["err"], "wb") as ferr:
            proc = subprocess.Popen(
                [interpreter, *INTERPRETER_FLAGS, paths["main.py"]],
                stdin=fin, stdout=fout, stderr=ferr, cwd=workdir, env=_child_env(hash_seed),
                preexec_fn=functools.partial(_apply_limits, limits),
                start_new_session=True, close_fds=True,
            )
            killed = _wait(proc, limits)
        _kill_group(proc.pid)
        wall = time.monotonic() - start
        stdout_size = os.path.getsize(paths["out"])
        stdout = _read_text(paths["out"], limits.output_bytes)
        stderr = _read_text(paths["err"], STDERR_TAIL_CHARS, tail=True)
        status, detail = _classify(proc.returncode, killed, stdout_size, stderr, limits)
        return RunResult(status, proc.returncode, stdout, stderr, wall, detail)
    finally:
        shutil.rmtree(workdir)


def run_program(source: str, stdin: str, *, hash_seed: int = 0,
                limits: RunLimits = DEFAULT_LIMITS, interpreter: str | None = None,
                tmp_root: str | None = None) -> RunResult:
    """Check the policy, then run ``source`` once with ``stdin``."""
    decision = check_policy(source)
    if not decision.allowed:
        return RunResult(RunStatus.POLICY_REJECTED, None, "", "", 0.0, "; ".join(decision.reasons))
    return _execute(source, stdin, hash_seed, limits, interpreter or sys.executable, tmp_root)


def _failure(result: RunResult, expected: str | None) -> str:
    if result.status is not RunStatus.OK:
        return f"{result.status.value}: {result.detail}"
    if expected is not None:
        comparison = compare_outputs(result.stdout, expected)
        if not comparison.equal:
            return f"wrong answer: {comparison.detail}"
    return ""


def _run_serial(source, inputs, expected, args, stop) -> ManyResult:
    results, first, detail = [], None, ""
    for i, stdin in enumerate(inputs):
        result = _execute(source, stdin, *args)
        results.append(result)
        reason = _failure(result, expected[i] if expected is not None else None)
        if reason and first is None:
            first, detail = i, reason
            if stop:
                break
    return ManyResult(tuple(results), first, detail)


def _run_pooled(source, inputs, expected, args, stop, workers) -> ManyResult:
    results, first, detail = [], None, ""
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for start in range(0, len(inputs), workers):
            chunk = inputs[start : start + workers]
            futures = [pool.submit(_execute, source, s, *args) for s in chunk]
            for offset, future in enumerate(futures):
                i = start + offset
                result = future.result()
                results.append(result)
                reason = _failure(result, expected[i] if expected is not None else None)
                if reason and first is None:
                    first, detail = i, reason
            if stop and first is not None:
                return ManyResult(tuple(results[: first + 1]), first, detail)
    return ManyResult(tuple(results), first, detail)


def run_many(source: str, inputs: Sequence[str], *, expected: Sequence[str] | None = None,
             hash_seed: int = 0, limits: RunLimits = DEFAULT_LIMITS,
             interpreter: str | None = None, tmp_root: str | None = None,
             stop_on_first_failure: bool = True, workers: int = 1) -> ManyResult:
    """Run one program over many inputs; a failure is a bad status or a wrong answer.

    ``workers`` above 1 uses a small spawn-based process pool (at most
    ``MAX_POOL_WORKERS``); with early stopping, work in flight is finished
    and then discarded.
    """
    if expected is not None and len(expected) != len(inputs):
        raise ValueError(f"{len(inputs)} inputs but {len(expected)} expected outputs")
    decision = check_policy(source)
    if not decision.allowed:
        rejected = RunResult(RunStatus.POLICY_REJECTED, None, "", "", 0.0,
                             "; ".join(decision.reasons))
        return ManyResult((rejected,), 0, f"policy_rejected: {rejected.detail}")
    args = (hash_seed, limits, interpreter or sys.executable, tmp_root)
    n_workers = max(1, min(workers, MAX_POOL_WORKERS, len(inputs)))
    if n_workers == 1:
        return _run_serial(source, list(inputs), expected, args, stop_on_first_failure)
    return _run_pooled(source, list(inputs), expected, args, stop_on_first_failure, n_workers)


def self_test(interpreter: str | None = None) -> None:
    """Fail loudly if this platform cannot run a trivial program under the limits."""
    result = run_program("print(sum(map(int, input().split())))\n", "2 3\n",
                         interpreter=interpreter)
    if result.status is not RunStatus.OK or result.stdout.strip() != "5":
        raise RuntimeError(f"runner self-test failed: {result}")
