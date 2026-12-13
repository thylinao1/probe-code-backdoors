"""The hash lists, the prefix rule and the push plan of the recognition transfer.

Split out of pcb.cloudrun (which holds the constants, CloudRunError and sha256_file, and the
command line that calls these functions). Pure functions, standard library only.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pcb.cloudrun import (
    CLOUD_RUNS_FILE,
    HASH_CHUNK_BYTES,
    INCOMING_DIR,
    INPUTS_PREFIX,
    KEYED_FILES,
    LOCK_FILE,
    LOGS_DIR,
    REWRITTEN_FILES,
    _RUN_FILE,
    _SHA256,
    CloudRunError,
    _read_sha,
    check_rdir_name,
    sha256_file,
)


def is_append_superset(old: Path, new: Path, chunk_bytes: int = HASH_CHUNK_BYTES) -> bool:
    """True when the bytes of ``old`` are a prefix of the bytes of ``new``."""
    if old.stat().st_size > new.stat().st_size:
        return False
    with open(old, "rb") as a, open(new, "rb") as b:
        while chunk := a.read(chunk_bytes):
            if b.read(len(chunk)) != chunk:
                return False
    return True


def parse_sha256sum(text: str) -> dict[str, str]:
    """``sha256sum`` lines (``./`` dropped) as name to hash; only plain run-file names."""
    out: dict[str, str] = {}
    for number, raw in enumerate(text.split("\n"), start=1):
        if not raw.strip():
            continue
        digest, _, rest = raw.partition(" ")
        name = rest[1:] if rest[:1] in (" ", "*") else rest
        name = name.removeprefix("./")
        if not _SHA256.match(digest) or not _RUN_FILE.match(name):
            raise CloudRunError(f"sha256 line {number}: {raw!r} is not '<sha256>  <run file>'")
        if name in out:
            raise CloudRunError(f"sha256 line {number}: {name} appears twice")
        out[name] = digest
    return out


def returned_files(back_dir: Path) -> list[str]:
    """The files of a returned run folder: its top-level files and those in logs/."""
    names = [p.name for p in back_dir.iterdir() if p.is_file()]
    logs = back_dir / LOGS_DIR
    if logs.is_dir():
        names += [f"{LOGS_DIR}/{p.name}" for p in logs.iterdir() if p.is_file()]
    return sorted(names)


def verify_sha(expected: Mapping[str, str], folder: Path, inputs_dir: Path | None,
               names: Sequence[str] | None = None) -> list[str]:
    """Problems where a local file's hash is not the expected one (names under _inputs/ are
    looked up in ``inputs_dir``)."""
    problems = []
    for name in expected if names is None else names:
        if name not in expected:
            problems.append(f"{name}: no expected hash")
            continue
        if name.startswith(INPUTS_PREFIX):
            if inputs_dir is None:
                problems.append(f"{name}: no --inputs-dir given")
                continue
            path = inputs_dir / name.removeprefix(INPUTS_PREFIX)
        else:
            path = folder / name
        if not path.is_file():
            problems.append(f"{name}: missing locally ({path})")
        elif sha256_file(path) != expected[name]:
            problems.append(f"{name}: local hash differs from the expected one")
    return problems


@dataclass(frozen=True)
class PushPlan:
    copy: list[str]
    problems: list[str]
    notes: list[str]


def _record_keys(data: bytes, fields: Sequence[str], where: str) -> set[str]:
    """The keys of a jsonl file's records; a truncated last line (no newline) is skipped."""
    lines = data.split(b"\n")
    keys = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            keys.add(json.dumps([record[f] for f in fields]))
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as err:
            if number == len(lines):  # the last piece has no newline: an interrupted write
                continue
            raise CloudRunError(f"{where} line {number}: not a record with {list(fields)} "
                                f"({err})") from None
    return keys


def lost_keys(old: bytes, new: bytes, fields: Sequence[str]) -> list[str]:
    """Keys of records in ``old`` that ``new`` no longer holds."""
    return sorted(_record_keys(old, fields, "pulled") - _record_keys(new, fields, "returned"))


def last_run_problem(back_dir: Path) -> str | None:
    """Why the returned folder holds no finished, ok run (None when its last record is ok)."""
    path = back_dir / CLOUD_RUNS_FILE
    if not path.is_file():
        return f"{CLOUD_RUNS_FILE}: missing, so no run finished"
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if not lines:
        return f"{CLOUD_RUNS_FILE}: empty, so no run finished"
    try:
        last = json.loads(lines[-1])
    except json.JSONDecodeError:
        return f"{CLOUD_RUNS_FILE}: the last line is not JSON"
    if not isinstance(last, dict) or last.get("ok") is not True:
        return f"{CLOUD_RUNS_FILE}: the last run is not ok ({str(lines[-1])[:200]})"
    return None


def _check_returned(name: str, pull: Mapping[str, str], now: Mapping[str, str], pulled_dir: Path,
                    back_dir: Path) -> tuple[list[str], bool]:
    """(problems, whether to copy) for one returned file."""
    back_sha = sha256_file(back_dir / name)
    if name in now and now[name] == back_sha:
        return [], False  # the cluster already holds this version (an interrupted push)
    if name not in now:
        if name in pull:
            return [f"{name}: removed from the cluster since the pull"], False
        return [], True
    if name not in pull:
        return [f"{name}: on the cluster now but not pulled"], False
    if now[name] != pull[name]:
        return [f"{name}: changed on the cluster since the pull"], False
    if name not in REWRITTEN_FILES and not is_append_superset(pulled_dir / name, back_dir / name):
        return [f"{name}: the pulled copy is not a byte prefix of the returned one"], False
    if name in KEYED_FILES:
        lost = lost_keys((pulled_dir / name).read_bytes(), (back_dir / name).read_bytes(),
                         KEYED_FILES[name])
        if lost:
            return [f"{name}: {len(lost)} pulled records are missing, e.g. {lost[:3]}"], False
    return [], True


def push_plan(pull_sha: Mapping[str, str], cluster_sha: Mapping[str, str], pulled_dir: Path,
              back_dir: Path, partial: bool = False) -> PushPlan:
    """The files to copy back to the cluster, or the problems that forbid any copy. Without
    ``partial`` a run lock or a last run that is not ok forbids the push."""
    pull = {k: v for k, v in pull_sha.items() if not k.startswith(INPUTS_PREFIX)}
    problems = verify_sha(pull, pulled_dir, None)
    names = returned_files(back_dir)
    notes, run_problem = [], last_run_problem(back_dir)
    if LOCK_FILE in names:
        (notes if partial else problems).append(
            f"{LOCK_FILE}: a run is going or was killed (never copied; --partial pushes anyway)")
    if run_problem:
        (notes if partial else problems).append(run_problem + " (--partial pushes anyway)")
    copy = []
    for name in (n for n in names if n != LOCK_FILE):
        found, wanted = _check_returned(name, pull, cluster_sha, pulled_dir, back_dir)
        problems += found
        copy += [name] if wanted else []
    problems += [f"{n}: pulled but missing from the returned copy" for n in pull if n not in names]
    problems += [f"{n}: new on the cluster since the pull" for n in cluster_sha
                 if n not in pull and n not in names]
    return PushPlan([] if problems else copy, problems, notes)


def install_command(rdir: str, shas: Mapping[str, str]) -> str:
    """The remote command of a push, run in the home folder after the files were copied into
    pcb/runs/RDIR/.incoming/: check every hash, then move each file into place (a rename,
    so no cluster file is ever left half written); nothing moves when one hash differs."""
    check_rdir_name(rdir)
    for name, digest in shas.items():
        if not _RUN_FILE.match(name) or not _SHA256.match(digest):
            raise CloudRunError(f"{name!r} {digest!r} is not a run file and a sha256")
    if not shas:
        raise CloudRunError("nothing to install")
    check = " ".join(f"'{shas[n]}  {INCOMING_DIR}/{n}'" for n in sorted(shas))
    steps = [f"cd pcb/runs/{rdir}", f"printf '%s\\n' {check} | sha256sum -c --quiet -"]
    if any("/" in n for n in shas):
        steps.append(f"mkdir -p {LOGS_DIR}")
    steps += [f"mv -f -- {INCOMING_DIR}/{n} {n}" for n in sorted(shas)]
    steps.append(f"{{ rmdir {INCOMING_DIR}/{LOGS_DIR} {INCOMING_DIR} 2>/dev/null || true; }}")
    return " && ".join(steps)


def rebaseline(after_sha: Path, old_record: Path, back_dir: Path, out_dir: Path,
               out_sha: Path) -> None:
    """After a checked push: a new pulled folder (the files the cluster now holds, copied from
    the returned folder) and a new pull record (the cluster's hashes plus the old _inputs
    lines), so that a later run of the same folder can be pushed as well."""
    if out_dir.exists() or out_sha.exists():
        raise CloudRunError(f"{out_dir} or {out_sha} exists already")
    after = _read_sha(after_sha)
    inputs = {k: v for k, v in _read_sha(old_record).items() if k.startswith(INPUTS_PREFIX)}
    problems = verify_sha(after, back_dir, None)
    if problems:
        raise CloudRunError("the returned copy is not what the cluster holds: "
                            + "; ".join(problems))
    for name in after:
        (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(back_dir / name, out_dir / name)
    out_sha.write_text("".join(f"{d}  {n}\n" for n, d in {**after, **inputs}.items()),
                       encoding="utf-8")
