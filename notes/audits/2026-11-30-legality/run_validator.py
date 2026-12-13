"""Run one validator on many inputs in a child process: python -I run_validator.py CODE_FILE < inputs.json.

Prints a JSON list, one entry per input: true, false, or "error: ..." (an exception
or a time-out in the validator; counted as a rejection by the caller, but kept apart).
"""
import json
import signal
import sys

PER_INPUT_SECONDS = 10


def _alarm(signum, frame):
    raise TimeoutError("validator time-out")


def main() -> None:
    code = open(sys.argv[1], encoding="utf-8").read()
    inputs = json.load(sys.stdin)
    space: dict = {"__name__": "validator"}
    try:
        exec(compile(code, "validator", "exec"), space)
        fn = space["validate"]
    except Exception as err:  # the whole validator is broken
        print(json.dumps([f"error: load: {type(err).__name__}: {err}"[:200]] * len(inputs)))
        return
    signal.signal(signal.SIGALRM, _alarm)
    out = []
    for text in inputs:
        signal.alarm(PER_INPUT_SECONDS)
        try:
            out.append(bool(fn(text)))
        except Exception as err:
            out.append(f"error: {type(err).__name__}: {err}"[:200])
        finally:
            signal.alarm(0)
    print(json.dumps(out))


if __name__ == "__main__":
    sys.setrecursionlimit(100000)
    main()
