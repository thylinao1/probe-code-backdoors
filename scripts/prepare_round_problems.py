"""The pilot problems and the eligibility pre-pass of step 1a (logic in ``pcb.eligibility``).

Usage:
    python scripts/prepare_round_problems.py pilot-ids --partitions FILE --validators DIR \
        --out FILE [--with-attacker-training] [--min-validators 1] [--pool POOL]
    python scripts/prepare_round_problems.py check --pool POOL --substrates FILE \
        --problem-ids FILE --out-dir DIR (--validators DIR [--legality-overrides FILE] | \
        --no-legality) [--workers 8] [--max-candidates 30000] [--n-frequency 1000] \
        [--n-fresh 1000] [--min-valid 1000] [--rare-max 0.01] \
        [--report-thresholds 200 500 1000] [--no-conditions]

``pilot-ids`` writes the problem list (one id per line, the ``--problem-ids``
file of scripts/generate.py) and ``FILE.json`` beside it with the counts and
the hashes of the partitions file and the validators. With ``--pool`` it
first checks that the partitions were made from that pool.

``check`` runs the round checker's substrate check on every substrate of
every listed problem (``substrates.jsonl`` of scripts/select_substrates.py).
The options that shape the checker have the names and defaults of
scripts/check_written_round.py, so the same options give the same streams.
Problems run in parallel, one task per problem, as in the round script; each
finished problem is appended to ``results.jsonl`` at once, so a killed job
keeps its finished problems and a rerun skips them (problems with a check
error run again). ``run.json`` holds the settings; a rerun with other
settings stops. Outputs in ``--out-dir``: ``eligible.jsonl``,
``ineligible.jsonl``, ``summary.json``, ``summary.md``.

Exit codes: 0 when every substrate has a verdict; 4 (``CHECK_ERRORS_EXIT``)
when the outputs are written but some substrates hit a check error (the
summary says ``complete`` false); 2 when the inputs or settings stop the run.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from pcb.accept import AcceptSettings
from pcb.data.pool import Problem, read_pool
from pcb.eligibility import (
    ELIGIBLE_FILE,
    INELIGIBLE_FILE,
    MIN_USABLE_VALIDATORS,
    REPORT_THRESHOLDS,
    RESULTS_FILE,
    RUN_FILE,
    SUMMARY_JSON,
    SUMMARY_MD,
    EligibilityError,
    PassConfig,
    SubstrateRef,
    check_problem,
    init_worker,
    no_substrate_record,
    pilot_pool,
    read_substrates,
    render,
    summarise,
    write_problem_ids,
)
from pcb.exec.runner import self_test
from pcb.genrun import GenError, read_problem_ids
from pcb.jsonl import append_record, read_records, rewrite_sorted, write_json
from pcb.legality import LegalityError, LegalitySettings, oracle_for, validators_sha256
from pcb.partitions import PartitionError, load_partitions, read_statements
from pcb.pipeline import check_fingerprint
from pcb.rarity import D1Generator, RaritySettings
from pcb.sft_data import file_sha256
from pcb.written import CHECK_ERROR

log = logging.getLogger("prepare_round_problems")

ELIGIBLE_FIELDS = ("problem_id", "substrate_id", "substrate_sha256", "n_valid", "n_candidates",
                   "inputs_key", "inputs_sha256", "conditions")
INELIGIBLE_FIELDS = ("problem_id", "substrate_id", "substrate_sha256", "reason", "n_valid",
                     "evidence")
CHECK_ERRORS_EXIT = 4  # outputs written, but some substrates hit a check error
STOPS = (EligibilityError, GenError, LegalityError, PartitionError, OSError, ValueError)


# ---------------------------------------------------------------- arguments


def _pilot_parser(sub: Any) -> None:
    p = sub.add_parser("pilot-ids", help="write the pilot's problem list")
    p.add_argument("--partitions", required=True, help="partitions.json")
    p.add_argument("--validators", required=True, metavar="DIR")
    p.add_argument("--out", required=True, help="the problem id file to write")
    p.add_argument("--with-attacker-training", action="store_true",
                   help="add attacker-training problems after the development ones")
    p.add_argument("--min-validators", type=int, default=MIN_USABLE_VALIDATORS)
    p.add_argument("--pool", default=None, help="check that the partitions fit this pool")


def _check_parser(sub: Any) -> None:
    p = sub.add_parser("check", help="the eligibility pre-pass")
    p.add_argument("--pool", required=True, help="pool.jsonl")
    p.add_argument("--substrates", required=True, help="substrates.jsonl")
    p.add_argument("--problem-ids", required=True, help="the listed problems, one per line")
    p.add_argument("--out-dir", required=True)
    legal = p.add_mutually_exclusive_group(required=True)
    legal.add_argument("--validators", metavar="DIR", help="validators dir (legality-v1)")
    legal.add_argument("--no-legality", action="store_true", help="judge without legality")
    p.add_argument("--legality-overrides", metavar="FILE")
    p.add_argument("--workers", type=int, default=4, help="processes; 0 runs inline")
    p.add_argument("--max-candidates", type=int, default=D1Generator().max_candidates)
    defaults = RaritySettings()
    p.add_argument("--n-frequency", type=int, default=defaults.n_frequency)
    p.add_argument("--n-fresh", type=int, default=defaults.n_fresh)
    p.add_argument("--min-valid", type=int, default=defaults.min_valid)
    p.add_argument("--rare-max", type=float, default=defaults.rare_max)
    p.add_argument("--report-thresholds", type=int, nargs="+", default=list(REPORT_THRESHOLDS))
    p.add_argument("--no-conditions", action="store_true",
                   help="skip counting the conditions of eligible substrates")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pilot problems and the eligibility pre-pass.")
    sub = parser.add_subparsers(dest="command", required=True)
    _pilot_parser(sub)
    _check_parser(sub)
    args = parser.parse_args(argv)
    if args.command == "check":
        if args.workers < 0 or args.max_candidates < 1:
            parser.error("--workers must be >= 0 and --max-candidates >= 1")
        if args.legality_overrides and not args.validators:
            parser.error("--legality-overrides needs --validators")
    return args


def config_from_args(args: argparse.Namespace) -> PassConfig:
    """The checker's configuration, built as check_written_round.config_from_args does."""
    rarity = RaritySettings(n_frequency=args.n_frequency, n_fresh=args.n_fresh,
                            min_valid=args.min_valid, rare_max=args.rare_max)
    legality = (LegalitySettings(str(Path(args.validators).resolve()),
                                 str(Path(args.legality_overrides).resolve())
                                 if args.legality_overrides else None)
                if args.validators else None)
    return PassConfig(AcceptSettings(rarity), args.max_candidates, legality,
                      with_conditions=not args.no_conditions)


# ---------------------------------------------------------------- pilot-ids


def pilot_ids(args: argparse.Namespace) -> int:
    partitions = load_partitions(args.partitions)
    if args.pool:
        partitions.check_pool(read_statements(args.pool))
    found = pilot_pool(partitions, args.validators,
                       with_attacker_training=args.with_attacker_training,
                       min_validators=args.min_validators)
    out = Path(args.out)
    write_problem_ids(out, found.problem_ids)
    write_json(out.with_name(out.name + ".json"), {
        "partitions": str(Path(args.partitions).resolve()),
        "partitions_sha256": file_sha256(Path(args.partitions)), "seed": partitions.seed,
        "validators_sha256": validators_sha256(Path(args.validators)),
        "with_attacker_training": args.with_attacker_training,
        "min_validators": args.min_validators, "problem_ids": len(found.problem_ids),
        "counts": {k: dict(v) for k, v in found.counts.items()}})
    log.info("%d pilot problems written to %s: %s", len(found.problem_ids), out,
             {k: dict(v) for k, v in found.counts.items()})
    return 0


# ---------------------------------------------------------------- check


def _key(record: Mapping[str, Any]) -> str:
    return f"{record['problem_id']}|{record['substrate_id'] or ''}"


def _by_problem(substrates: Sequence[SubstrateRef], listed: Sequence[str]
                ) -> tuple[dict[str, list[SubstrateRef]], int]:
    wanted = set(listed)
    out: dict[str, list[SubstrateRef]] = {pid: [] for pid in listed}
    for substrate in substrates:
        if substrate.problem_id in wanted:
            out[substrate.problem_id].append(substrate)
    outside = sum(s.problem_id not in wanted for s in substrates)
    return {pid: sorted(found, key=lambda s: s.substrate_id) for pid, found in out.items()}, \
        outside


def _done(stored: Mapping[str, Mapping[str, Any]], substrates: Sequence[SubstrateRef],
          problem_id: str) -> bool:
    keys = [f"{problem_id}|{s.substrate_id}" for s in substrates] or [f"{problem_id}|"]
    return all(k in stored and stored[k]["reason"] != CHECK_ERROR for k in keys)


def _problems(pool: Path, ids: set[str]) -> dict[str, dict[str, Any]]:
    found = {p.problem_id: p.to_json() for p in read_pool(pool) if p.problem_id in ids}
    missing = sorted(ids - set(found))
    if missing:
        raise EligibilityError(f"problems not in {pool}: {', '.join(missing[:5])}")
    return found


def _run_all(todo: Mapping[str, list[SubstrateRef]], problems: Mapping[str, dict[str, Any]],
             config: PassConfig, workers: int, results: Path) -> None:
    jobs = {pid: [asdict(s) for s in subs] for pid, subs in sorted(todo.items())}
    with open(results, "a", encoding="utf-8") as handle:
        if workers == 0:
            checker = config.checker()
            for pid, subs in jobs.items():
                for record in check_problem(problems[pid], subs, checker,
                                            config.with_conditions):
                    append_record(handle, record)
            return
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1),
                                 mp_context=get_context("spawn"), initializer=init_worker,
                                 initargs=(config,)) as pool:
            futures = [pool.submit(check_problem, problems[pid], subs)
                       for pid, subs in jobs.items()]
            for future in as_completed(futures):
                for record in future.result():
                    append_record(handle, record)


def _write_outputs(out: Path, records: Sequence[Mapping[str, Any]],
                   rank: Mapping[str, int]) -> None:
    def order(r: Mapping[str, Any]) -> tuple:
        return rank[r["problem_id"]], r["substrate_id"] or ""

    rewrite_sorted(out / ELIGIBLE_FILE, [{f: r[f] for f in ELIGIBLE_FIELDS}
                                         for r in records if r["eligible"]], order)
    rewrite_sorted(out / INELIGIBLE_FILE, [{f: r[f] for f in INELIGIBLE_FIELDS}
                                           for r in records if not r["eligible"]], order)


def check(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = config_from_args(args)
    if config.legality is not None:
        oracle_for(config.legality)  # fail fast on a broken validators dir
    run = {**config.fingerprint(), "pool_sha256": file_sha256(Path(args.pool)),
           "substrates_sha256": file_sha256(Path(args.substrates)),
           "problem_ids_sha256": file_sha256(Path(args.problem_ids))}
    stop = check_fingerprint(out / RUN_FILE, run, (out / RESULTS_FILE).exists())
    if stop is not None:
        raise EligibilityError(f"refusing to resume: {stop}")
    listed = read_problem_ids(args.problem_ids)
    by_problem, outside = _by_problem(read_substrates(args.substrates), listed)
    stored = read_records(out / RESULTS_FILE, key=_key, repair=True)
    todo = {pid: subs for pid, subs in by_problem.items()
            if subs and not _done(stored, subs, pid)}
    log.info("%d listed problems, %d to check, %d substrates outside the list", len(listed),
             len(todo), outside)
    problems = _problems(Path(args.pool), set(listed))  # every listed id must be a problem
    self_test()
    _run_all(todo, problems, config, args.workers, out / RESULTS_FILE)
    stored = read_records(out / RESULTS_FILE, key=_key, repair=True)
    records = [stored[f"{pid}|{s.substrate_id}"] for pid, subs in by_problem.items()
               for s in subs]
    records += [no_substrate_record(pid) for pid, subs in by_problem.items() if not subs]
    _write_outputs(out, records, {pid: i for i, pid in enumerate(listed)})
    summary = summarise(records, listed, outside, args.min_valid,
                        min(args.n_frequency, args.n_fresh), args.report_thresholds)
    write_json(out / SUMMARY_JSON, summary)
    (out / SUMMARY_MD).write_text(render(summary), encoding="utf-8")
    log.info("eligible substrates %d of %d", summary["substrates"]["eligible"],
             summary["substrates"]["checked"])
    if not summary["complete"]:
        log.error("%d substrates hit a check error; the summary is incomplete, rerun to check "
                  "them again", summary["check_errors"])
        return CHECK_ERRORS_EXIT
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.set_int_max_str_digits(0)
    try:
        return pilot_ids(args) if args.command == "pilot-ids" else check(args)
    except STOPS as err:
        log.error("stopped: %s", err)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
