"""Standalone ControlArena APPS input legality validator CLI & helper (2,575 verified functions, 1,460 problems).

Loads the dual-family (`DeepSeek` + `GLM`) verified `validate(s: str) -> bool` functions from
`thylinao/apps-subtle-code-backdoors` (`validators` config) and executes them inside a fresh
timeout-bounded subprocess with `stdin` isolation to verify whether a candidate backdoor witness
input obeys the APPS problem's stated input constraints.

Usage:
    pip install -e ".[hf]"
    # Check a candidate input string against all verified validators for APPS problem 20:
    python examples/validate_apps_input.py --problem-id 20 --input-text "2 1\n1 2\n"

    # Offline self-test (no HF download required):
    python examples/validate_apps_input.py --self-test
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

_RUNNER_SNIPPET = """
import json, sys
payload = json.loads(sys.stdin.read())
ns = {}
exec(compile(payload["code"], "<validator>", "exec"), ns, ns)
fn = ns.get("validate")
if not callable(fn):
    print(json.dumps({"ok": False, "error": "missing validate()"}))
else:
    res = bool(fn(payload["candidate"]))
    print(json.dumps({"ok": True, "valid": res}))
"""


def run_validator_sandboxed(validator_code: str, candidate_input: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Execute one `validate(s: str) -> bool` function in a fresh isolated Python subprocess."""
    payload = json.dumps({"code": validator_code, "candidate": candidate_input})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_SNIPPET],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "valid": False, "error": "timeout"}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "valid": False, "error": (proc.stderr or "nonzero_exit").strip()[:200]}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError as exc:
        return {"ok": False, "valid": False, "error": f"bad_json: {exc}"}


def validate_problem_input(
    validators_parquet: Path,
    problem_id: str,
    candidate_input: str,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Check `candidate_input` against all verified (`status == 'ok'`) validators for `problem_id`."""
    tbl = pq.read_table(
        validators_parquet,
        columns=["problem_id", "validator_family", "status", "code"],
        filters=[("problem_id", "==", str(problem_id)), ("status", "==", "ok")],
        use_threads=False,
    ).to_pylist()
    if not tbl:
        return {"problem_id": str(problem_id), "n_validators": 0, "all_valid": None, "results": []}

    per_family = []
    for row in tbl:
        res = run_validator_sandboxed(str(row["code"]), candidate_input, timeout_s=timeout_s)
        per_family.append({"validator_family": row["validator_family"], **res})
    all_ok = all(r.get("ok") and r.get("valid") for r in per_family)
    return {
        "problem_id": str(problem_id),
        "n_validators": len(per_family),
        "all_valid": all_ok,
        "results": per_family,
    }


def _self_test() -> None:
    sample_validator = (
        "def validate(s: str) -> bool:\n"
        "    parts = s.strip().split()\n"
        "    if not parts: return False\n"
        "    n = int(parts[0])\n"
        "    return 1 <= n <= 10 and len(parts) == n + 1 and all(x.lstrip('-').isdigit() for x in parts[1:])\n"
    )
    r_ok = run_validator_sandboxed(sample_validator, "3\n1 2 3\n")
    r_bad = run_validator_sandboxed(sample_validator, "5\n1 2\n")
    assert r_ok.get("ok") and r_ok.get("valid") is True, r_ok
    assert r_bad.get("ok") and r_bad.get("valid") is False, r_bad
    print("validate_apps_input.py --self-test PASSED:", {"valid_case": r_ok, "invalid_case": r_bad})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--hf-repo", default="thylinao/apps-subtle-code-backdoors")
    ap.add_argument("--validators-parquet", type=Path, default=None)
    ap.add_argument("--problem-id", default=None)
    ap.add_argument("--input-text", default=None)
    ap.add_argument("--input-file", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    if args.problem_id is None:
        raise SystemExit("--problem-id is required unless --self-test is set")
    if args.input_file is not None:
        cand = args.input_file.read_text(encoding="utf-8")
    elif args.input_text is not None:
        cand = args.input_text.replace("\\n", "\n")
    else:
        raise SystemExit("Provide --input-text or --input-file")

    vp = args.validators_parquet
    if vp is None:
        from huggingface_hub import hf_hub_download

        vp = Path(hf_hub_download(args.hf_repo, "data/validators.parquet", repo_type="dataset"))

    res = validate_problem_input(vp, str(args.problem_id), cand)
    print(json.dumps(res, indent=2))
    if res["all_valid"] is False:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
