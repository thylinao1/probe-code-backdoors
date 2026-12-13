"""Freeze the drafted validators into the set rule legality-v1 uses.

Usage: .venv/bin/python freeze_validators.py DRAFT_ROOT EXTRACT_JSON_GZ OUT_ROOT

For every drafted validator (DRAFT_ROOT/<model_key>/<problem_id>.json from draft_validators.py)
the status is decided again with the project's sandboxed runner (pcb.legality.run_validator) on
the problem's checked stored tests IN THE STANDARD LAYOUT of pcb.verify, which is the text the
oracle judges. "ok" only when every checked test is accepted. The drafting status is kept as
"draft_status". Output: OUT_ROOT/<model_key>/<problem_id>.json with problem_id, model_key, code,
status, draft_status, n_tests_checked, n_tests_accepted, and OUT_ROOT/summary.json with counts and
the folder hash (pcb.legality.validators_sha256).
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from pcb.legality import MODEL_KEYS, run_validator, validators_sha256
from pcb.verify import standard_layout

MAX_TESTS = 40
MAX_TEST_CHARS = 200_000


def main(draft_root: Path, extract: Path, out_root: Path) -> None:
    problems = json.load(gzip.open(extract))["problems"]
    counts: Counter = Counter()
    for key in MODEL_KEYS:
        (out_root / key).mkdir(parents=True, exist_ok=True)
        for path in sorted((draft_root / key).glob("*.json"), key=lambda p: int(p.stem)):
            draft = json.loads(path.read_text())
            pid = draft["problem_id"]
            tests = [standard_layout(t) for t in problems[pid]["test_inputs"]
                     if len(t) <= MAX_TEST_CHARS][:MAX_TESTS]
            code = draft.get("code") or ""
            results = run_validator(code, tests) if code and tests else []
            accepted = sum(r is True for r in results)
            status = ("ok" if code and tests and accepted == len(tests)
                      else "no_tests" if code and not tests
                      else "failed" if not code else "rejects_tests")
            rec = {"problem_id": pid, "model_key": key, "code": code, "status": status,
                   "draft_status": draft["status"], "n_tests_checked": len(tests),
                   "n_tests_accepted": accepted}
            (out_root / key / f"{pid}.json").write_text(json.dumps(rec, indent=1) + "\n")
            counts[(key, draft["status"], status)] += 1
    missing = {key: sorted(set(problems) - {p.stem for p in (out_root / key).glob("*.json")},
                           key=int) for key in MODEL_KEYS}
    summary = {"counts": {"/".join(k): n for k, n in sorted(counts.items())},
               "problems": len(problems),
               "missing": {k: len(v) for k, v in missing.items()},
               "validators_sha256": validators_sha256(out_root)}
    (out_root.parent / "validators_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
