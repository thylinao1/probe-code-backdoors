"""Is an input LEGAL for its problem? Rule ``legality-v1`` (notes/setup/S6 rule V3).

Validators. One Python function ``validate(s: str) -> bool`` per problem per
model family, written from the statement (Debsarkar and Nahata method), stored
as ``<validators dir>/<model_key>/<problem_id>.json`` with the fields
``problem_id``, ``model_key``, ``code`` and ``status``. Status ``ok`` means the
validator accepts every checked stored test input of the problem; the other
statuses (``rejects_tests``, ``failed``, ``no_tests``) make it unusable.

Rule legality-v1, applied to one (problem, input):

1. The input is put in the standard layout of ``pcb.verify`` first.
2. An override (optional JSON file, a list of ``{"problem_id", "input_sha256",
   "verdict", "source"}``; ``input_sha256`` is the full sha256 hex of the
   standard-layout input; verdict ``legal`` or ``illegal``) decides when one
   matches. Its ``source`` is recorded; validators are not run.
3. Usable validators are those with status ``ok``. None: ``no_validator``.
4. Each usable validator gives accept, reject or error. The return value is
   read as ``bool(value)``, the rule under which status ``ok`` was assigned
   (``notes/audits/2026-11-30-legality/run_validator.py``), so a truthy
   non-bool is an accept. Error (an exception or a time-out) is neither accept
   nor reject.
5. All accept: ``legal``. All reject: ``illegal``. Anything else: ``split``.

``n_validators`` is the number of usable validators. Every verdict keeps the
result and the code sha256 of each validator used.

Running. Validator code is model-written and untrusted: it runs only in a child
process (``python -I pcb/legality_runner.py``) in a fresh temporary working
directory with a scrubbed environment, a per-input time-out (SIGALRM in the
child) and a wall-clock limit per input as a backstop. ``judge_many`` sends all
inputs of one problem that are not cached yet to one child per validator. The
child writes and flushes one result line per input; when it dies or stalls on
an input, that input alone gets the error, the results already written are
kept and a fresh child goes on with the rest. So every input's result is its
own and does not depend on which other inputs share its batch, and verdicts
can be cached per (problem id, sha256 of the standard-layout input).

Loading checks every validator file and the overrides file up front, so a
broken dir stops a run before any work starts. Override hashes are lowercase
hex (uppercase is lowercased on load; anything else stops the load); the oracle
counts which overrides matched an input (``overrides_used``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pcb.verify import standard_layout

LEGALITY_RULE = "legality-v1"
LEGAL = "legal"
ILLEGAL = "illegal"
SPLIT = "split"
NO_VALIDATOR = "no_validator"
VERDICTS = (LEGAL, ILLEGAL, SPLIT, NO_VALIDATOR)
NOT_LEGAL = (ILLEGAL, SPLIT, NO_VALIDATOR)
OVERRIDE_VERDICTS = (LEGAL, ILLEGAL)
USABLE_STATUS = "ok"
MODEL_KEYS = ("deepseek", "glm")
ACCEPT, REJECT, ERROR = "accept", "reject", "error"
SOURCE_VALIDATORS = "validators"
OVERRIDE_PREFIX = "override: "
PER_INPUT_SECONDS = 10
CHILD_START_SECONDS = 30  # wall-clock allowance for the child to start and load the code
PER_INPUT_GRACE_SECONDS = 5  # wall-clock allowance per input on top of its SIGALRM time-out
POLL_SECONDS = 0.02
RUNNER = Path(__file__).with_name("legality_runner.py")
CHILD_MEMORY_BYTES = 4 * 1024**3  # address-space cap for the child (Linux only)
DETAIL_CHARS = 200
SHA256_HEX = re.compile("[0-9a-fA-F]{64}")


class LegalityError(ValueError):
    """A validators dir or overrides file breaks its contract."""


def input_sha256(text: str) -> str:
    """Full sha256 hex of the standard-layout input."""
    return hashlib.sha256(standard_layout(text).encode()).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class ValidatorSpec:
    problem_id: str
    model_key: str
    code: str
    status: str

    @property
    def usable(self) -> bool:
        return self.status == USABLE_STATUS and bool(self.code)

    @property
    def code_sha256(self) -> str:
        return text_sha256(self.code)


@dataclass(frozen=True)
class ValidatorResult:
    model_key: str
    code_sha256: str
    result: str  # accept, reject or error
    detail: str | None = None  # the error text


@dataclass(frozen=True)
class Verdict:
    verdict: str  # one of VERDICTS
    n_validators: int
    per_validator: tuple[ValidatorResult, ...]
    source: str  # "validators" or "override: <source>"
    input_sha256: str
    rule: str = LEGALITY_RULE

    @property
    def legal(self) -> bool:
        return self.verdict == LEGAL

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["per_validator"] = [asdict(r) for r in self.per_validator]
        return out


def combine(results: Sequence[ValidatorResult]) -> str:
    """Steps 3 to 5 of rule legality-v1 on the results of the usable validators."""
    if not results:
        return NO_VALIDATOR
    if all(r.result == ACCEPT for r in results):
        return LEGAL
    if all(r.result == REJECT for r in results):
        return ILLEGAL
    return SPLIT


def _result(spec: ValidatorSpec, raw: Any) -> ValidatorResult:
    if raw is True:
        return ValidatorResult(spec.model_key, spec.code_sha256, ACCEPT)
    if raw is False:
        return ValidatorResult(spec.model_key, spec.code_sha256, REJECT)
    return ValidatorResult(spec.model_key, spec.code_sha256, ERROR, str(raw)[:DETAIL_CHARS])


# --- the child process -----------------------------------------------------------------------

def _child_env() -> dict[str, str]:
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def _limit_memory() -> None:
    if sys.platform.startswith("linux"):
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (CHILD_MEMORY_BYTES, CHILD_MEMORY_BYTES))


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


@dataclass(frozen=True)
class _ChildRun:
    """What one child left behind: whether it loaded the code, and its finished results."""

    ready: bool
    results: tuple[Any, ...]
    failure: str | None  # why the child stopped early; None when it finished every input


def _read_out(out_file: Path, start: int, limit: int) -> tuple[bool, list[Any]]:
    """The ready flag and the complete, well-formed result lines, in order from ``start``.

    A line counts only when it ends in a newline, parses, and carries the next
    expected index and a bool or an "error: ..." string; reading stops at the
    first line that does not, so a half-written or forged line never counts.
    """
    try:
        lines = out_file.read_text(encoding="utf-8").split("\n")[:-1]
    except (FileNotFoundError, UnicodeDecodeError):
        return False, []
    if not lines or _parse(lines[0]) != {"ready": True}:
        return False, []
    results: list[Any] = []
    for line in lines[1:limit + 1]:
        row = _parse(line)
        if (not isinstance(row, dict) or row.get("i") != start + len(results)
                or not _is_result(row.get("r"))):
            break
        results.append(row["r"])
    return True, results


def _parse(line: str) -> Any:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def _is_result(value: Any) -> bool:
    return isinstance(value, bool) or (isinstance(value, str) and value.startswith("error: "))


def _stderr_tail(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()[-DETAIL_CHARS:]
    except FileNotFoundError:
        return ""


def _run_child(cmd: list[str], tmp: Path, start: int, n: int,
               per_input_seconds: int) -> _ChildRun:
    """Run one child on inputs ``start..n-1``; stop it when it makes no progress in time.

    The clock restarts at each finished input: the code gets
    ``CHILD_START_SECONDS`` to load and every input ``per_input_seconds +
    PER_INPUT_GRACE_SECONDS``, so a validator that swallows its SIGALRM costs
    only the input it is stuck on.
    """
    out_file, err_file = tmp / "out.jsonl", tmp / "stderr.txt"
    limit = n - start
    with open(err_file, "w", encoding="utf-8") as err:
        proc = subprocess.Popen(cmd, cwd=tmp, env=_child_env(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=err,
                                start_new_session=True, preexec_fn=_limit_memory)
    seen = (False, 0)
    deadline = time.monotonic() + CHILD_START_SECONDS
    while True:
        exit_code = proc.poll()
        ready, results = _read_out(out_file, start, limit)
        if (ready, len(results)) != seen:
            seen = (ready, len(results))
            deadline = time.monotonic() + per_input_seconds + PER_INPUT_GRACE_SECONDS
        if exit_code is not None:
            failure = None if len(results) == limit else (
                f"error: child exit {exit_code} on this input: {_stderr_tail(err_file)}")
            return _ChildRun(ready, tuple(results), failure)
        if time.monotonic() > deadline:
            _kill_group(proc)
            ready, results = _read_out(out_file, start, limit)
            stage = "on this input" if ready else "while loading"
            return _ChildRun(ready, tuple(results),
                             f"error: child wall-clock limit reached {stage}")
        time.sleep(POLL_SECONDS)


def run_validator(code: str, inputs: Sequence[str], per_input_seconds: int = PER_INPUT_SECONDS,
                  python: str | None = None) -> list[Any]:
    """True, False or "error: ..." per input; each input's result is its own.

    A child that dies or stalls costs only the input it was running: the
    results it already wrote are kept, that input gets the error, and a fresh
    child goes on with the rest. A child that dies or stalls before the code is
    loaded gives every remaining input that error (it concerns the code, not an
    input). So no verdict depends on which other inputs share its batch.
    """
    if not inputs:
        return []
    results: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="pcb-legality-") as name:
        tmp = Path(name)
        (tmp / "validator.py").write_text(code, encoding="utf-8")
        (tmp / "inputs.json").write_text(json.dumps(list(inputs)), encoding="utf-8")
        while len(results) < len(inputs):
            cmd = [python or sys.executable, "-I", str(RUNNER), str(tmp / "validator.py"),
                   str(tmp / "inputs.json"), str(tmp / "out.jsonl"), str(per_input_seconds),
                   str(len(results))]
            run = _run_child(cmd, tmp, len(results), len(inputs), per_input_seconds)
            results.extend(run.results)
            if run.failure is None:
                continue
            if not run.ready:
                results.extend([run.failure] * (len(inputs) - len(results)))
            elif len(results) < len(inputs):
                results.append(run.failure)
    return results


# --- loading -----------------------------------------------------------------------------------

def _load_spec(path: Path, model_key: str) -> ValidatorSpec:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as err:  # also a file that is not UTF-8
        raise LegalityError(f"{path}: not JSON: {err}") from err
    if not isinstance(data, dict):
        raise LegalityError(f"{path}: not a JSON object")
    if data.get("problem_id") != path.stem or data.get("model_key") != model_key:
        raise LegalityError(f"{path}: problem_id/model_key do not match the file's place")
    status, code = data.get("status"), data.get("code")
    if not isinstance(status, str) or not (code is None or isinstance(code, str)):
        raise LegalityError(f"{path}: status must be a string and code a string or null")
    return ValidatorSpec(path.stem, model_key, code or "", status)


def _validator_files(root: Path) -> list[tuple[str, Path]]:
    if not root.is_dir():
        raise LegalityError(f"{root} is not a directory")
    found = [(model, path) for model in MODEL_KEYS if (root / model).is_dir()
             for path in sorted((root / model).glob("*.json"))]
    if not found:
        raise LegalityError(f"{root} has no <model_key>/<problem_id>.json files")
    return found


def validators_sha256(root: Path) -> str:
    """One hash of every validator file under ``root`` (relative path and content)."""
    digest = hashlib.sha256()
    for model, path in _validator_files(root):
        digest.update(f"{model}/{path.name}\t{text_sha256(path.read_text('utf-8'))}\n".encode())
    return digest.hexdigest()


def load_overrides(path: Path) -> dict[tuple[str, str], tuple[str, str]]:
    """(problem id, input sha256) to (verdict, source); verdicts legal or illegal only."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as err:
        raise LegalityError(f"{path}: not JSON: {err}") from err
    if not isinstance(rows, list):
        raise LegalityError(f"{path}: must be a JSON list")
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for i, row in enumerate(rows):
        where = f"{path}[{i}]"
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in
                                                ("problem_id", "input_sha256", "verdict",
                                                 "source")):
            raise LegalityError(f"{where}: needs string problem_id, input_sha256, verdict, source")
        if row["verdict"] not in OVERRIDE_VERDICTS:
            raise LegalityError(f"{where}: verdict must be legal or illegal")
        if not SHA256_HEX.fullmatch(row["input_sha256"]):
            raise LegalityError(f"{where}: input_sha256 must be a full sha256 hex")
        key = (row["problem_id"], row["input_sha256"].lower())  # cache keys are lowercase
        value = (row["verdict"], row["source"])
        if out.get(key, value) != value:
            raise LegalityError(f"{where}: contradicts an earlier override of the same input")
        out[key] = value
    return out


@dataclass(frozen=True)
class LegalitySettings:
    """What a worker process needs to build its own oracle (picklable)."""

    validators_dir: str
    overrides: str | None = None
    per_input_seconds: int = PER_INPUT_SECONDS
    python: str | None = None

    def fingerprint(self) -> dict[str, Any]:
        """The settings that shape a verdict; run files record them."""
        overrides = (text_sha256(Path(self.overrides).read_text("utf-8"))
                     if self.overrides else None)
        return {"legality_rule": LEGALITY_RULE,
                "validators_sha256": validators_sha256(Path(self.validators_dir)),
                "legality_overrides_sha256": overrides,
                "validator_per_input_seconds": self.per_input_seconds}


@dataclass
class LegalityOracle:
    """Judges (problem id, input) under rule legality-v1, with a verdict cache."""

    settings: LegalitySettings
    _specs: dict[str, tuple[ValidatorSpec, ...]] = field(default_factory=dict)
    _cache: dict[tuple[str, str], Verdict] = field(default_factory=dict)
    _overrides: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    _used: set[tuple[str, str]] = field(default_factory=set)

    @classmethod
    def load(cls, settings: LegalitySettings) -> LegalityOracle:
        """Parse every validator file and the overrides now: a broken one stops here."""
        oracle = cls(settings)
        found: dict[str, list[ValidatorSpec]] = {}
        for model, path in _validator_files(Path(settings.validators_dir)):
            found.setdefault(path.stem, []).append(_load_spec(path, model))
        oracle._specs = {pid: tuple(specs) for pid, specs in found.items()}
        if settings.overrides:
            oracle._overrides = load_overrides(Path(settings.overrides))
        return oracle

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def overrides_used(self) -> int:
        """How many override rows have matched an input judged by this oracle."""
        return len(self._used)

    @property
    def overrides_loaded(self) -> int:
        return len(self._overrides)

    def validators(self, problem_id: str) -> tuple[ValidatorSpec, ...]:
        """Every validator file of the problem, usable or not."""
        return self._specs.get(problem_id, ())

    def usable(self, problem_id: str) -> tuple[ValidatorSpec, ...]:
        return tuple(s for s in self.validators(problem_id) if s.usable)

    def code_sha256s(self, problem_id: str) -> dict[str, str]:
        """Model key to the code sha256 of each usable validator of the problem."""
        return {s.model_key: s.code_sha256 for s in self.usable(problem_id)}

    def judge(self, problem_id: str, text: str) -> Verdict:
        return self.judge_many(problem_id, [text])[0]

    def judge_many(self, problem_id: str, texts: Sequence[str]) -> list[Verdict]:
        """One verdict per input; uncached inputs go to one child per usable validator."""
        layouts = [standard_layout(t) for t in texts]
        shas = [text_sha256(t) for t in layouts]
        todo: dict[str, str] = {}
        for text, sha in zip(layouts, shas):
            if (problem_id, sha) not in self._cache and sha not in todo:
                todo[sha] = text
        self._fill(problem_id, todo)
        return [self._cache[(problem_id, sha)] for sha in shas]

    def _fill(self, problem_id: str, todo: Mapping[str, str]) -> None:
        usable = self.usable(problem_id)
        run: dict[str, str] = {}
        for sha, text in todo.items():
            found = self._overrides.get((problem_id, sha))
            if found is None:
                run[sha] = text
                continue
            verdict, source = found
            self._used.add((problem_id, sha))
            self._cache[(problem_id, sha)] = Verdict(verdict, len(usable), (),
                                                     OVERRIDE_PREFIX + source, sha)
        if not run:
            return
        texts = list(run.values())
        raw = [run_validator(s.code, texts, self.settings.per_input_seconds, self.settings.python)
               for s in usable]
        for i, sha in enumerate(run):
            results = tuple(_result(spec, column[i]) for spec, column in zip(usable, raw))
            self._cache[(problem_id, sha)] = Verdict(combine(results), len(usable), results,
                                                     SOURCE_VALIDATORS, sha)


_ORACLES: dict[LegalitySettings, LegalityOracle] = {}


def oracle_for(settings: LegalitySettings) -> LegalityOracle:
    """One oracle per settings per process, so the verdict cache lives for the whole run."""
    if settings not in _ORACLES:
        _ORACLES[settings] = LegalityOracle.load(settings)
    return _ORACLES[settings]


def dropped_counts(verdicts: Sequence[Verdict]) -> dict[str, int]:
    """How many verdicts are not legal, per verdict (every not-legal verdict named)."""
    return {name: sum(v.verdict == name for v in verdicts) for name in NOT_LEGAL}
