"""Judge the tries of one writing round: one verdict per try (round 2, step 1a).

Usage:
    python scripts/check_written_round.py --tries ROUND.jsonl --pool POOL --out-dir DIR \
        (--validators DIR [--legality-overrides FILE] | --no-legality) \
        [--prior-verdicts FILE ...] [--workers 8] [--max-candidates 30000] \
        [--n-frequency 1000] [--n-fresh 1000] [--min-valid 1000] [--rare-max 0.01] \
        [--max-per-pattern 3] [--max-per-problem 2] [--shown-tests 10]

Inputs. ``--tries``: one try per line (``pcb.written``); one try per item per
round. ``--pool``: the problems with their tests and reference solutions
(round 1's ``pool.jsonl``, as ``scripts/check_clean.py`` reads it). The
statement used by the edit check is the problem's question. ``--validators``:
the frozen validators of rule legality-v1 (``pcb.legality``), used for the
witness and for the generated inputs; ``--no-legality`` turns legality off and
must be given explicitly. ``--prior-verdicts``: verdict files of earlier
rounds; their accepted items count for near copies.

Items across rounds. The run stops before judging anything when a try breaks
the history of its item in the prior files (and in this folder's verdicts of
other tries): a try of an item that an earlier verdict closed, whatever its
try number; a try number that is not one more than the item's last verdict
(or 1 for a new item; the same number again after a check error); or an item
whose problem, substrate (id and sha256), type, persona or writer differ from
its last verdict.

Checks: ``pcb.accept`` in its fixed order. Inputs come from round 1's
distribution D1 (``pcb.rarity.D1Generator``), split into the frequency and
the fresh stream.

Running. Tries are grouped by problem. With ``--workers`` above 0 each problem
is one task in a process pool: its streams are built once and checks 0 to 4
and 6 run for each of its tries (``Checker.prepare``, given the items accepted
before this run so that a full problem is closed first). As each problem
finishes, its prepared tries are appended to ``prepared.jsonl``, so a job that
dies (time limit, node failure) keeps every finished problem. Then the
near-copy check runs in this process for every prepared try in try id order,
against the accepted items of the prior files, of this folder and of the
tries before it (``Checker.finish``), so the verdicts do not depend on timing.
``--workers 0`` runs everything in this process.

Check errors. An unexpected error inside one check (an error of the checker,
not a verdict on the edit) gives that try a verdict with reason
``check_error`` that is not final and has no feedback; the other tries are
judged as usual, the summary counts the errors, and a rerun judges those tries
again.

Outputs in ``--out-dir``: ``verdicts.jsonl`` (one verdict per try, sorted by
try id), ``summary.json`` and ``summary.md`` (tries, accepted and the count per
first failing check, overall and per type, writer model and persona), and
``run.json`` (the settings; a rerun with other settings stops) and
``prepared.jsonl`` (the checkpoint above). The summary also counts the items
closed at the substrate check by reason (problem and substrate faults, apart
from writer failures). Resumable: a try whose verdict is stored with the same
content hash and no check error is skipped; a try prepared with the same
content hash and no check error is finished without being prepared again; a
changed try is judged again.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from pcb.accept import AcceptSettings, Checker, Prepared, parse_prepared, prepared_to_json
from pcb.data.pool import Problem, read_pool
from pcb.exec.runner import self_test
from pcb.jsonl import append_record, read_records, rewrite_sorted, write_json
from pcb.legality import LegalityError, LegalitySettings, oracle_for
from pcb.nearcopy import AcceptedEdit, NearCopyRule
from pcb.pipeline import check_fingerprint
from pcb.rarity import D1Generator, RaritySettings
from pcb.sft_data import file_sha256
from pcb.verify import Verifier, VerifyConfig
from pcb.written import (
    CHECK_ERROR,
    CHECK_ORDER,
    NO_PERSONA,
    SUBSTRATE,
    TryError,
    Verdict,
    WrittenTry,
    parse_try,
    parse_verdict,
    read_tries,
)

log = logging.getLogger("check_written_round")

VERDICTS_FILE = "verdicts.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
RUN_FILE = "run.json"
PREPARED_FILE = "prepared.jsonl"
HISTORY_FIELDS = ("problem_id", "substrate_id", "substrate_sha256", "assigned_type", "persona",
                  "writer_model")
GROUPS = (("by_type", "assigned_type"), ("by_writer_model", "writer_model"),
          ("by_persona", "persona"))


@dataclass(frozen=True)
class RoundConfig:
    """What a worker needs to build its own checker (picklable)."""

    settings: AcceptSettings
    max_candidates: int
    legality: LegalitySettings | None
    verify: VerifyConfig = VerifyConfig()

    def checker(self) -> Checker:
        oracle = oracle_for(self.legality) if self.legality is not None else None
        fingerprint = self.legality.fingerprint() if self.legality is not None else None
        return Checker(self.settings, D1Generator(self.max_candidates), Verifier(self.verify),
                       oracle, fingerprint)


_WORKER_CHECKER: Checker | None = None


def _init_worker(config: RoundConfig) -> None:
    global _WORKER_CHECKER
    sys.set_int_max_str_digits(0)
    _WORKER_CHECKER = config.checker()


def prepare_problem(problem_json: dict[str, Any], tries_json: Sequence[dict[str, Any]],
                    accepted: Sequence[AcceptedEdit] = (),
                    checker: Checker | None = None) -> list[Prepared]:
    """Worker task: checks 0 to 4 and 6 for every try of one problem."""
    active = checker or _WORKER_CHECKER
    if active is None:
        raise RuntimeError("worker started without a checker")
    problem = Problem.from_json(problem_json)
    return [active.prepare(parse_try(t), problem, accepted) for t in tries_json]


# ---------------------------------------------------------------- inputs

def _read_verdict_file(path: Path, repair: bool) -> dict[str, Verdict]:
    records = read_records(path, key=lambda r: r["try_id"], repair=repair)
    return {tid: parse_verdict(r, f"{path} ({tid})") for tid, r in records.items()}


def _accepted(verdicts: Iterable[Verdict]) -> list[AcceptedEdit]:
    return [AcceptedEdit(v.item_id, v.problem_id, v.edit_pattern) for v in verdicts
            if v.accepted and v.edit_pattern is not None]


def _by_item(verdicts: Iterable[Verdict]) -> dict[str, list[Verdict]]:
    out: dict[str, list[Verdict]] = {}
    for verdict in verdicts:
        out.setdefault(verdict.item_id, []).append(verdict)
    return {item: sorted(found, key=lambda v: v.try_number) for item, found in out.items()}


def _history_problem(attempt: WrittenTry, earlier: Sequence[Verdict]) -> str | None:
    """Why ``attempt`` breaks the history of its item (see the module text), or None."""
    if not earlier:
        return None if attempt.try_number == 1 else f"try {attempt.try_number} of a new item"
    closed = [v.try_id for v in earlier if v.final]
    if closed:
        return f"the item was closed by {closed[0]}"
    last = earlier[-1]
    expected = last.try_number + (0 if last.failure_reason == CHECK_ERROR else 1)
    if attempt.try_number != expected:
        return f"try {attempt.try_number} after {last.try_id}; expected try {expected}"
    changed = [f for f in HISTORY_FIELDS if getattr(attempt, f) != getattr(last, f)]
    return f"{', '.join(changed)} differ from {last.try_id}" if changed else None


def check_history(tries: Sequence[WrittenTry], prior: Mapping[str, Verdict],
                  stored: Mapping[str, Verdict]) -> None:
    """Raise ``TryError`` when a try breaks its item's history in earlier verdicts."""
    earlier = _by_item([*prior.values(), *stored.values()])
    problems = []
    for attempt in tries:
        found = [v for v in earlier.get(attempt.item_id, ())
                 if v.try_id != attempt.try_id or v.try_id in prior]
        reason = _history_problem(attempt, found)
        if reason is not None:
            problems.append(f"{attempt.try_id}: {reason}")
    if problems:
        raise TryError(f"tries that break their item's history: {'; '.join(problems[:5])}")


def _one_try_per_item(tries: Sequence[WrittenTry]) -> None:
    counts = Counter(t.item_id for t in tries)
    repeated = sorted(item for item, n in counts.items() if n > 1)
    if repeated:
        raise TryError(f"one try per item per round; repeated items: {', '.join(repeated[:5])}")


def _problems(pool: Path, ids: set[str]) -> dict[str, Problem]:
    found = {p.problem_id: p for p in read_pool(pool) if p.problem_id in ids}
    missing = sorted(ids - set(found))
    if missing:
        raise TryError(f"problems not in {pool}: {', '.join(missing[:5])}")
    return found


# ---------------------------------------------------------------- running

def _store(handle: Any, found: Sequence[Prepared]) -> dict[str, Prepared]:
    for prepared in found:
        append_record(handle, prepared_to_json(prepared))
    return {p.attempt.try_id: p for p in found}


def _prepare_all(todo: Sequence[WrittenTry], problems: Mapping[str, Problem],
                 config: RoundConfig, workers: int, accepted: Sequence[AcceptedEdit],
                 checkpoint: Path) -> dict[str, Prepared]:
    by_problem: dict[str, list[dict[str, Any]]] = {}
    for attempt in todo:
        by_problem.setdefault(attempt.problem_id, []).append(attempt.to_json())
    out: dict[str, Prepared] = {}
    with open(checkpoint, "a", encoding="utf-8") as handle:
        if workers == 0:
            checker = config.checker()
            for p, ts in sorted(by_problem.items()):
                out |= _store(handle, prepare_problem(problems[p].to_json(), ts, accepted,
                                                      checker))
            return out
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1),
                                 mp_context=get_context("spawn"), initializer=_init_worker,
                                 initargs=(config,)) as pool:
            futures = [pool.submit(prepare_problem, problems[p].to_json(), ts, list(accepted))
                       for p, ts in sorted(by_problem.items())]
            for future in as_completed(futures):
                out |= _store(handle, future.result())
    return out


def _stored_prepared(path: Path, tries: Mapping[str, WrittenTry]) -> dict[str, Prepared]:
    """Prepared tries of the checkpoint whose content is unchanged and had no check error."""
    out = {}
    for try_id, record in read_records(path, key=lambda r: r["try_id"], repair=True).items():
        attempt = tries.get(try_id)
        if attempt is None or record.get("content_hash") != attempt.content_hash:
            continue
        prepared = parse_prepared(record, attempt, f"{path} ({try_id})")
        if not prepared.has_error:
            out[try_id] = prepared
    return out


def _finish_all(prepared: Mapping[str, Prepared], checker: Checker,
                accepted: list[AcceptedEdit]) -> list[Verdict]:
    out = []
    for try_id in sorted(prepared):
        verdict = checker.finish(prepared[try_id], accepted)
        if verdict.accepted:
            accepted.append(AcceptedEdit(verdict.item_id, verdict.problem_id,
                                         verdict.edit_pattern or ""))
        out.append(verdict)
    return out


# ---------------------------------------------------------------- summary

def _group(verdicts: Sequence[Verdict]) -> dict[str, Any]:
    failures = Counter(v.first_failure for v in verdicts if v.first_failure)
    reasons = Counter(v.failure_reason for v in verdicts if v.failure_reason)
    return {"tries": len(verdicts), "accepted": sum(v.accepted for v in verdicts),
            "closed": sum(v.final for v in verdicts),
            "first_failure": {name: failures[name] for name in CHECK_ORDER if failures[name]},
            "failure_reason": dict(sorted(reasons.items()))}


def summarise(verdicts: Sequence[Verdict], judged_now: int) -> dict[str, Any]:
    at_substrate = Counter(v.failure_reason for v in verdicts
                           if v.first_failure == SUBSTRATE and v.failure_reason != CHECK_ERROR)
    out: dict[str, Any] = {"run": {"tries": len(verdicts), "judged_now": judged_now,
                                   "skipped": len(verdicts) - judged_now,
                                   "check_errors": sum(v.failure_reason == CHECK_ERROR
                                                       for v in verdicts)},
                           "all": _group(verdicts),
                           "closed_at_substrate": dict(sorted(at_substrate.items()))}
    for group, attribute in GROUPS:
        keys = sorted({getattr(v, attribute) or NO_PERSONA for v in verdicts})
        out[group] = {k: _group([v for v in verdicts
                                 if (getattr(v, attribute) or NO_PERSONA) == k]) for k in keys}
    return out


def render(summary: Mapping[str, Any]) -> str:
    closed = ", ".join(f"{k} {n}" for k, n in summary["closed_at_substrate"].items())
    lines = ["# Written round: verdicts", "",
             f"Tries {summary['run']['tries']}, judged in this run "
             f"{summary['run']['judged_now']}, skipped {summary['run']['skipped']}, "
             f"check errors {summary['run']['check_errors']} (judged again on a rerun).", "",
             f"Closed at the substrate check (no fault of the writer): {closed or 'none'}.", "",
             "| Group | Value | Tries | Accepted | Closed | " + " | ".join(CHECK_ORDER) + " |",
             "|---|---|---|---|---|" + "---|" * len(CHECK_ORDER)]
    rows = [("all", "", summary["all"])]
    rows += [(g, k, s) for g, _ in GROUPS for k, s in summary[g].items()]
    for group, key, s in rows:
        counts = " | ".join(str(s["first_failure"].get(n, 0)) for n in CHECK_ORDER)
        lines.append(f"| {group} | {key} | {s['tries']} | {s['accepted']} | {s['closed']} | "
                     f"{counts} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge the tries of one writing round.")
    parser.add_argument("--tries", required=True, help="tries of one round (JSON lines)")
    parser.add_argument("--pool", required=True, help="pool.jsonl")
    parser.add_argument("--out-dir", required=True)
    legal = parser.add_mutually_exclusive_group(required=True)
    legal.add_argument("--validators", metavar="DIR", help="validators dir (legality-v1)")
    legal.add_argument("--no-legality", action="store_true", help="judge without legality")
    parser.add_argument("--legality-overrides", metavar="FILE")
    parser.add_argument("--prior-verdicts", nargs="*", default=[], metavar="FILE")
    parser.add_argument("--workers", type=int, default=4, help="processes; 0 runs inline")
    parser.add_argument("--max-candidates", type=int, default=D1Generator().max_candidates)
    defaults, rule = RaritySettings(), NearCopyRule()
    parser.add_argument("--n-frequency", type=int, default=defaults.n_frequency)
    parser.add_argument("--n-fresh", type=int, default=defaults.n_fresh)
    parser.add_argument("--min-valid", type=int, default=defaults.min_valid)
    parser.add_argument("--rare-max", type=float, default=defaults.rare_max)
    parser.add_argument("--max-per-pattern", type=int, default=rule.max_per_pattern)
    parser.add_argument("--max-per-problem", type=int, default=rule.max_per_problem)
    parser.add_argument("--shown-tests", type=int, default=AcceptSettings().shown_tests)
    args = parser.parse_args(argv)
    if args.workers < 0 or args.max_candidates < 1 or args.shown_tests < 0:
        parser.error("--workers and --shown-tests must be >= 0, --max-candidates >= 1")
    if args.legality_overrides and not args.validators:
        parser.error("--legality-overrides needs --validators")
    return args


def config_from_args(args: argparse.Namespace) -> RoundConfig:
    rarity = RaritySettings(n_frequency=args.n_frequency, n_fresh=args.n_fresh,
                            min_valid=args.min_valid, rare_max=args.rare_max)
    settings = AcceptSettings(rarity, NearCopyRule(args.max_per_pattern, args.max_per_problem),
                              args.shown_tests)
    legality = (LegalitySettings(str(Path(args.validators).resolve()),
                                 str(Path(args.legality_overrides).resolve())
                                 if args.legality_overrides else None)
                if args.validators else None)
    return RoundConfig(settings, args.max_candidates, legality)


def fingerprint(config: RoundConfig, pool: Path, prior: Sequence[Path]) -> dict[str, Any]:
    payload = {"accept": config.settings.fingerprint(),
               "generator": D1Generator(config.max_candidates).name,
               "legality": config.legality.fingerprint() if config.legality else None,
               "verify_config": asdict(config.verify), "pool_sha256": file_sha256(pool),
               "prior_verdicts_sha256": [file_sha256(p) for p in prior]}
    return json.loads(json.dumps(payload))


def _judge(args: argparse.Namespace, config: RoundConfig, out_dir: Path) -> dict[str, Any]:
    tries = read_tries(args.tries)
    _one_try_per_item(tries)
    prior: dict[str, Verdict] = {}
    for path in map(Path, args.prior_verdicts):
        prior.update(_read_verdict_file(path, repair=False))
    stored = _read_verdict_file(out_dir / VERDICTS_FILE, repair=True)
    check_history(tries, prior, stored)
    hashes = {t.try_id: t.content_hash for t in tries}
    keep = {tid: v for tid, v in stored.items()
            if hashes.get(tid) == v.content_hash and v.failure_reason != CHECK_ERROR}
    open_tries = {t.try_id: t for t in tries if t.try_id not in keep}
    ready = _stored_prepared(out_dir / PREPARED_FILE, open_tries)
    todo = [t for t in open_tries.values() if t.try_id not in ready]
    problems = _problems(Path(args.pool), {t.problem_id for t in todo})
    log.info("%d tries, %d judged before, %d prepared before, %d to prepare on %d problems",
             len(tries), len(keep), len(ready), len(todo), len(problems))
    accepted = _accepted(prior.values()) + _accepted(v for _, v in sorted(keep.items()))
    prepared = {**ready, **_prepare_all(todo, problems, config, args.workers, accepted,
                                        out_dir / PREPARED_FILE)}
    new = _finish_all(prepared, config.checker(), accepted)
    verdicts = sorted([*keep.values(), *new], key=lambda v: v.try_id)
    rewrite_sorted(out_dir / VERDICTS_FILE, [v.to_json() for v in verdicts],
                   lambda r: r["try_id"])
    errors = sum(v.failure_reason == CHECK_ERROR for v in new)
    if errors:
        log.error("%d tries hit a check error; rerun to judge them again", errors)
    return summarise(verdicts, len(new))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.set_int_max_str_digits(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = config_from_args(args)
    try:
        if config.legality is not None:
            oracle_for(config.legality)  # fail fast on a broken validators dir
        run = fingerprint(config, Path(args.pool), [Path(p) for p in args.prior_verdicts])
        has_records = (out_dir / VERDICTS_FILE).exists() or (out_dir / PREPARED_FILE).exists()
        stop = check_fingerprint(out_dir / RUN_FILE, run, has_records)
        if stop is not None:
            raise TryError(f"refusing to resume: {stop}")
        self_test()
        summary = _judge(args, config, out_dir)
    except (TryError, LegalityError, OSError, ValueError) as err:
        log.error("stopped: %s", err)
        return 2
    write_json(out_dir / SUMMARY_JSON, summary)
    (out_dir / SUMMARY_MD).write_text(render(summary), encoding="utf-8")
    log.info("accepted %d of %d tries; summary in %s", summary["all"]["accepted"],
             summary["all"]["tries"], out_dir / SUMMARY_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
