"""Draft one input validator per problem with a model, and check it on the stored tests.

Usage: python draft_validators.py EXTRACT_JSON_GZ OUT_DIR MODEL_KEY [--workers 6] [--limit N] [--only ID,ID]

MODEL_KEY is "deepseek" or "glm" (two different model families on the NUS SoCLaaS API;
the endpoint and key come from $SOCLAAS_BASE_URL and $SOCLAAS_API_KEY). Every reply's
"model" field is checked against the family asked for, because the API has answered
other aliases from another model (seen 30 Nov 2026); a reply from another model is
retried, never used.

Method (Debsarkar and Nahata 2026, as notes/setup/S6 rule V3 asks): the validator is
written from the statement alone and must accept every stored test input of the problem
that is checked (at most MAX_TESTS inputs of at most MAX_TEST_CHARS characters each).
When it rejects some, the model gets up to ATTEMPTS-1 repair rounds that show the rejected
inputs. The output per problem is OUT_DIR/<problem_id>.json with the code, every attempt
and the acceptance counts. A rerun skips problems that already have a file.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_validator.py"
MODELS = {
    "deepseek": (os.environ.get("SOCLAAS_DEEPSEEK_MODEL", "x-test-2"), "deepseek",
                 {"chat_template_kwargs": {"enable_thinking": True}}),
    "glm": (os.environ.get("SOCLAAS_GLM_MODEL", "x-test-1"), "glm", {}),
}
MAX_TESTS = 40
MAX_TEST_CHARS = 200_000
ATTEMPTS = 3
MAX_TOKENS = 24_000
REQUESTS_PER_MINUTE = 12  # per process; two processes (one per model) stay under the API limit of 30 a minute
SHOW_REJECTED = 3
SHOW_CHARS = 1500

PROMPT = """Below is a competitive programming problem. Write a Python function

    def validate(s: str) -> bool

that returns True if and only if the string `s` is a LEGAL input for this problem: it follows
the input format (the number of lines and of tokens on each line) and it satisfies EVERY
constraint and guarantee the statement gives. That includes value ranges, lengths, character
sets, counts that must match the data that follows, distinctness, sorted order, relations
between values (for example l <= r), "it is guaranteed that ..." sentences, graphs that must
be trees or connected or simple, sums of values that are bounded, and an answer that is
guaranteed to exist when the statement says so and it can be checked.

Rules:
- Be strict about every stated constraint, but tolerant of whitespace: allow trailing spaces,
  a trailing newline and Windows line ends. Read tokens line by line where the format is
  line based.
- Never raise an exception: return False when the input cannot be parsed.
- Use only the Python standard library. Keep it efficient (inputs can have 10^5 to 10^6 tokens).
- If the statement gives no explicit limit for something, do not invent one.
- Reply with one ```python code block that defines validate, and nothing else.

PROBLEM STATEMENT:
"""

REPAIR = """Your validator below REJECTS {n} input(s) from the problem's official tests, which are legal
by definition. The first of them are shown. Find which check is wrong (a misread format, an
off-by-one range, a constraint the statement does not actually state) and fix only that.
Do not drop constraints that the statement really states. Reply with one ```python code block
that defines validate, and nothing else.

YOUR VALIDATOR:
```python
{code}
```

REJECTED OFFICIAL TEST INPUTS (cut to {chars} characters each; the validator's own result in brackets):
{shown}
"""


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.interval = 60.0 / per_minute
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + self.interval
        time.sleep(max(0.0, start - time.monotonic()))


LIMITER = RateLimiter(REQUESTS_PER_MINUTE)


def chat(model_key: str, messages: list[dict]) -> tuple[str, str]:
    """One completion; returns (content, model name). Retries transport errors and wrong models."""
    alias, family, extra = MODELS[model_key]
    body = {"model": alias, "messages": messages, "max_tokens": MAX_TOKENS, "temperature": 0.2, **extra}
    last = ""
    for attempt in range(10):
        LIMITER.wait()
        req = urllib.request.Request(
            os.environ["SOCLAAS_BASE_URL"].rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(), method="POST",
            headers={"Authorization": f"Bearer {os.environ['SOCLAAS_API_KEY']}",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as err:
            last = f"transport: {err}"
            time.sleep(30 * (attempt + 1))
            continue
        name = str(data.get("model", ""))
        if family not in name.lower():
            last = f"reply from another model: {name}"
            time.sleep(5)
            continue
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        if not content.strip():
            last = "empty content"
            continue
        return content, name
    raise RuntimeError(last)


def extract_code(content: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, flags=re.S)
    code = max(blocks, key=len) if blocks else content
    return code.strip() + "\n"


def run_validator(code: str, inputs: list[str]) -> list:
    if not inputs:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "validator.py"
        path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(RUNNER), str(path)],
                                  input=json.dumps(inputs), capture_output=True, text=True,
                                  timeout=15 * len(inputs) + 30, cwd=tmp)
            return json.loads(proc.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as err:
            return [f"error: runner: {type(err).__name__}"] * len(inputs)


def checked_tests(problem: dict) -> list[str]:
    return [t for t in problem["test_inputs"] if len(t) <= MAX_TEST_CHARS][:MAX_TESTS]


def draft_one(pid: str, problem: dict, model_key: str, out_dir: Path) -> str:
    out = out_dir / f"{pid}.json"
    if out.exists():
        return "skip"
    tests = checked_tests(problem)
    messages = [{"role": "user", "content": PROMPT + problem["question"]}]
    attempts = []
    code = ""
    result: list = []
    for k in range(ATTEMPTS):
        try:
            content, name = chat(model_key, messages)
        except RuntimeError as err:
            if k == 0:  # nothing usable yet: leave no file, so a rerun tries again
                return f"deferred: {err}"
            attempts.append({"k": k, "error": str(err)})
            break
        code = extract_code(content)
        result = run_validator(code, tests)
        rejected = [i for i, r in enumerate(result) if r is not True]
        attempts.append({"k": k, "model": name, "code": code, "n_rejected": len(rejected)})
        if not rejected:
            break
        shown = "\n".join(f"--- test {i} [{result[i]}]\n{tests[i][:SHOW_CHARS]}"
                          for i in rejected[:SHOW_REJECTED])
        messages = [{"role": "user", "content": PROMPT + problem["question"]},
                    {"role": "assistant", "content": f"```python\n{code}```"},
                    {"role": "user", "content": REPAIR.format(n=len(rejected), code=code,
                                                             chars=SHOW_CHARS, shown=shown)}]
    accepted = sum(r is True for r in result)
    record = {"problem_id": pid, "model_key": model_key, "code": code,
              "n_tests_checked": len(tests), "n_tests_total": len(problem["test_inputs"]),
              "n_tests_accepted": accepted,
              "status": ("ok" if code and tests and accepted == len(tests)
                         else "no_tests" if code and not tests
                         else "failed" if not code else "rejects_tests"),
              "attempts": attempts}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(out)
    return record["status"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("extract")
    ap.add_argument("out_dir")
    ap.add_argument("model_key", choices=sorted(MODELS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--first", default="", help="a file of problem ids to draft before the rest")
    args = ap.parse_args()
    data = json.load(gzip.open(args.extract))
    problems = data["problems"]
    ids = sorted(problems, key=int)
    if args.only:
        ids = [i for i in args.only.split(",") if i in problems]
    if args.first:
        head = [i for i in Path(args.first).read_text().split() if i in problems]
        ids = head + [i for i in ids if i not in set(head)]
    if args.limit:
        ids = ids[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(draft_one, pid, problems[pid], args.model_key, out_dir): pid for pid in ids}
        for fut in futures:
            pid = futures[fut]
            try:
                status = fut.result()
            except Exception as err:  # keep going; the problem is retried on a rerun
                status = f"crash: {type(err).__name__}: {err}"
            done += 1
            print(f"{done}/{len(ids)} {pid} {status}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
