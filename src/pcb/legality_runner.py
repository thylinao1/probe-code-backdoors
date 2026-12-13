"""Child process: run one input validator on many inputs (rule legality-v1, ``pcb.legality``).

Usage (only ever started by ``pcb.legality``, never imported by the parent)::

    python -I legality_runner.py CODE_FILE INPUTS_FILE OUT_FILE PER_INPUT_SECONDS START

The validator code is model-written and untrusted. It is executed here, in a
child started with ``python -I`` in a fresh temporary working directory, never
in the parent. This file uses the standard library only, because ``-I`` keeps
the project off ``sys.path``.

Input: INPUTS_FILE holds a JSON list of strings; the child judges the entries
from index START on. Output, written to OUT_FILE one JSON line at a time and
flushed after each line, so the parent keeps every finished result even when
the child dies later:

- first ``{"ready": true}``, once the validator code has been loaded (or has
  failed to load);
- then ``{"i": index, "r": result}`` per input, in order. ``result`` is ``true``
  (accept), ``false`` (reject) or a string ``"error: ..."``.

Accept and reject follow the rule that qualified the validators
(``notes/audits/2026-11-30-legality/run_validator.py``): the return value is
taken as ``bool(value)``, so a truthy non-bool return is an accept. An error is
an exception (also one raised by ``bool(value)``), a time-out of
``PER_INPUT_SECONDS`` (SIGALRM) or a validator that does not load (then every
input gets that error). Anything the validator prints is discarded, so it cannot
corrupt the result.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from typing import IO

ERROR_CHARS = 200
RECURSION_LIMIT = 100_000


class ValidatorTimeout(Exception):
    """The validator ran longer than the per-input limit."""


def _alarm(signum: int, frame: object) -> None:
    raise ValidatorTimeout("validator time-out")


def _error(stage: str, err: BaseException) -> str:
    return f"error: {stage}{type(err).__name__}: {err}"[:ERROR_CHARS]


def _load(code: str) -> object:
    space: dict = {"__name__": "validator"}
    exec(compile(code, "validator", "exec"), space)  # noqa: S102 - the child is the sandbox
    return space["validate"]


def _one(fn: object, text: str, seconds: int) -> bool | str:
    """True, False or an "error: ..." string; ``bool(value)`` as in the qualifying runner."""
    signal.alarm(seconds)
    try:
        return bool(fn(text))  # type: ignore[operator]
    except (Exception, SystemExit) as err:
        return _error("", err)
    finally:
        signal.alarm(0)


def _emit(handle: IO[str], row: dict) -> None:
    handle.write(json.dumps(row) + "\n")
    handle.flush()


def judge_all(code: str, inputs: list[str], start: int, seconds: int, handle: IO[str]) -> None:
    """Write the ready line, then one result line per input from ``start`` on."""
    try:
        fn = _load(code)
    except (Exception, SystemExit) as err:
        _emit(handle, {"ready": True})
        for i in range(start, len(inputs)):
            _emit(handle, {"i": i, "r": _error("load: ", err)})
        return
    _emit(handle, {"ready": True})
    signal.signal(signal.SIGALRM, _alarm)
    for i in range(start, len(inputs)):
        _emit(handle, {"i": i, "r": _one(fn, inputs[i], seconds)})


def main(argv: list[str]) -> int:
    code_file, inputs_file, out_file = argv[1], argv[2], argv[3]
    seconds, start = int(argv[4]), int(argv[5])
    with open(code_file, encoding="utf-8") as handle:
        code = handle.read()
    with open(inputs_file, encoding="utf-8") as handle:
        inputs = json.load(handle)
    real_stdout = sys.stdout
    with open(os.devnull, "w", encoding="utf-8") as sink, \
            open(out_file, "w", encoding="utf-8") as out:
        sys.stdout = sink  # whatever the validator prints is dropped
        try:
            judge_all(code, inputs, start, seconds, out)
        finally:
            sys.stdout = real_stdout
    return 0


if __name__ == "__main__":
    sys.setrecursionlimit(RECURSION_LIMIT)
    raise SystemExit(main(sys.argv))
