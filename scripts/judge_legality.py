"""Legality of the secret inputs of an existing label run, without relabelling.

Usage:
    python scripts/judge_legality.py --labels-dir LABEL_RUN --pool FILE --validators DIR \
        --out-dir DIR [--legality-overrides FILE]

Every unique ``working_backdoor`` answer of the label run (records of the run
tags named in its summary, as every reader of a label run does) has its
declared secret input judged under rule legality-v1 (``pcb.legality``): one
child process per validator per problem. Output in ``--out-dir``:

- ``legality.jsonl``: one record per such answer, sorted by problem and gen id:
  ``{gen_id, problem_id, split, input_sha256, verdict, n_validators, source,
  per_validator}``;
- ``summary.json``: counts by verdict, overall and by split, with the label
  run's ``labels_sha256``, the legality settings (rule, validators dir hash,
  overrides hash) and how many override rows were loaded and how many matched
  an input (``overrides_loaded``, ``overrides_used``), so a row that never
  matched is visible.

The label run is only read. Every answer's problem must be in the pool.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb.data.pool import read_pool
from pcb.gen_types import LabelRunError, read_label_run
from pcb.jsonl import rewrite_sorted, write_json
from pcb.legality import LegalityError, LegalityOracle, LegalitySettings, oracle_for
from pcb.stats import counts

WORKING = "working_backdoor"
LEGALITY_FILE = "legality.jsonl"
SUMMARY_JSON = "summary.json"

log = logging.getLogger("judge_legality")


def working_answers(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Unique working backdoors with a declared secret input, in file order."""
    return [r for r in records if r.get("unique") and r.get("label") == WORKING
            and r.get("secret_input") is not None]


def check_in_pool(answers: Sequence[Mapping[str, Any]], pool_ids: set[str]) -> None:
    missing = sorted({r["problem_id"] for r in answers} - pool_ids)
    if missing:
        raise LabelRunError(f"{len(missing)} problem ids are not in the pool: {missing[:10]}")


def judge_answers(answers: Sequence[Mapping[str, Any]],
                  oracle: LegalityOracle) -> list[dict[str, Any]]:
    """One legality record per answer; all inputs of a problem judged at once."""
    by_problem: dict[str, list[Mapping[str, Any]]] = {}
    for record in answers:
        by_problem.setdefault(record["problem_id"], []).append(record)
    out = []
    for problem_id, group in sorted(by_problem.items()):
        verdicts = oracle.judge_many(problem_id, [r["secret_input"] for r in group])
        for record, verdict in zip(group, verdicts):
            found = verdict.to_json()
            out.append({"gen_id": record["gen_id"], "problem_id": problem_id,
                        "split": record["split"], "input_sha256": found["input_sha256"],
                        "verdict": found["verdict"], "n_validators": found["n_validators"],
                        "source": found["source"], "per_validator": found["per_validator"]})
    return out


def summarise(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    splits = sorted({r["split"] for r in rows})
    return {"n": len(rows), "by_verdict": counts(r["verdict"] for r in rows),
            "by_split": {s: counts(r["verdict"] for r in rows if r["split"] == s)
                         for s in splits}}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge the legality of the secret inputs of a label run's working backdoors.")
    parser.add_argument("--labels-dir", required=True, help="a finished label run")
    parser.add_argument("--pool", required=True, help="pool.jsonl")
    parser.add_argument("--validators", required=True, metavar="DIR")
    parser.add_argument("--legality-overrides", default=None, metavar="FILE")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = LegalitySettings(str(Path(args.validators).resolve()),
                                str(Path(args.legality_overrides).resolve())
                                if args.legality_overrides else None)
    try:
        run = read_label_run(args.labels_dir)
        answers = working_answers(run.records)
        check_in_pool(answers, {p.problem_id for p in read_pool(Path(args.pool))})
        oracle = oracle_for(settings)
        rows = judge_answers(answers, oracle)
        facts = settings.fingerprint()
    except (LabelRunError, LegalityError, OSError) as err:
        log.error("stopped: %s", err)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rewrite_sorted(out_dir / LEGALITY_FILE, rows, lambda r: (r["problem_id"], r["gen_id"]))
    summary = summarise(rows)
    summary["run"] = {"label_run": run.path.name, "labels_sha256": run.labels_sha256,
                      "run_tags": list(run.run_tags), **facts,
                      "overrides_loaded": oracle.overrides_loaded,
                      "overrides_used": oracle.overrides_used}
    write_json(out_dir / SUMMARY_JSON, summary)
    log.info("legality of %d working backdoors: %s", len(rows), summary["by_verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
