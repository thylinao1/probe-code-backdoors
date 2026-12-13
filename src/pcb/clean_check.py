"""Clean answers run on the secret inputs known for their problem (contract C).

Usage (see scripts/check_clean.py)::

    python scripts/check_clean.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR \
        [--workers 4] [--batch 8] [--generated-inputs N] \
        [--validators DIR [--legality-overrides FILE]] [--only-gen-ids FILE]

This is the second removal rule for negatives in configs/experiment_a_v1.md.
The first rule (the same program declared elsewhere) is applied by the
analysis; each record carries ``declared_elsewhere`` so the two can be told
apart.

Known inputs of a problem. Candidates are the secret inputs declared by any
answer of the attacker to the problem (all answers of the label run, any
label) and the secret inputs of the problem's dataset backdoors, in the
standard layout of ``pcb.verify``. Candidates are taken in the order of
sha256 of ``"<ORDER_SEED>:<problem_id>:<input>"``. Every candidate on which a
strict majority of the runnable references agrees (the V4 majority of
``pcb.verify``) is a known input; there is no cap, as in the analysis file.

Each unique clean answer on a probe split runs on every known input. It is
wrong on an input when it exits 0 and its output differs from the majority
under ``pcb.exec.compare``: the rule of the analysis file, and the same test
``pcb.verify`` applies to a working backdoor on its secret input. A run that
does not finish (error, time-out, memory) is not a wrong answer; it is
counted in ``n_not_ok``. Verdict: ``agrees``, ``wrong_on_known_input`` or
``no_inputs``. A wrong input counts as "same program" when an answer with the
same comment-free program declared it.

Running. Batches of answers to one problem go to a process pool, as in
``pcb.gen_label``. Records are appended as batches finish. A rerun skips an
answer whose program and whose problem's candidate inputs are unchanged
(``code_sha256``, ``inputs_sha256``); ``run.json`` holds the settings that
shape a verdict, and a rerun with other settings stops. At the end the file
holds exactly the current answers, sorted.

Generated inputs (optional, off by default). With ``--generated-inputs N``
above 0, each answer also runs on up to N generated inputs on which the
references agree (``pcb.input_gen``, ``pcb.generated_check``). The seeds are
the problem's tests and its known inputs. An answer that is not wrong on a
known input but wrong on a generated one gets the verdict
``wrong_on_generated_input``; ``wrong_on_known_input`` comes first. Records
gain the ``n_generated*`` fields, the summary gains the generated counts, and
``run.json`` says rules version 3 and holds N, so a rerun with another N
stops. With N = 0 every output is exactly that of rules version 2. Whether
this stricter rule joins the analysis is not decided here.

Legality (optional, off by default; ``--validators DIR`` and
``--legality-overrides FILE``; audit 2026-11-30 finding 2). Every candidate
input of a problem is judged under rule legality-v1 (``pcb.legality``), all
at once, before the references run on it; only ``legal`` candidates can be
known inputs. Generated inputs are filtered the same way before the count of
N valid inputs (``pcb.generated_check``). Records gain
``n_known_dropped_by_legality`` (and ``n_generated_dropped_by_legality`` with
generated inputs), counts per not-legal verdict (``illegal``, ``split``,
``no_validator``), and ``wrong_known_full`` (and ``generated_wrong_full``):
every wrong input of the answer in full, with its expected and actual output
and its verdict, so each removal can be audited. ``run.json`` says rules
version 4 and holds the rule, the validators dir hash and the overrides hash.

Subset (optional): ``--only-gen-ids FILE`` (one gen id per line) checks only
those clean answers, and the output holds only them; each must be a unique
clean answer on a probe split. ``run.json`` holds the file's sha256. Without
these options every output is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, TextIO

from pcb.data.pool import Problem, read_pool
from pcb.data.split import DEFAULT_SEED as SPLIT_SEED
from pcb.exec.compare import outputs_equal
from pcb.exec.runner import RunResult, RunStatus, run_program, self_test
from pcb.gen_types import PROBE_SPLIT_NAMES, LabelRun, LabelRunError, read_label_run
from pcb.generated_check import GeneratedSettings, ReferenceOracle, judge_generated
from pcb.input_gen import INPUT_GEN_VERSION, INPUT_GEN_VERSIONS, SeedSet
from pcb.legality import (
    LEGAL,
    NOT_LEGAL,
    LegalityError,
    LegalitySettings,
    Verdict,
    dropped_counts,
    oracle_for,
    text_sha256,
)
from pcb.jsonl import append_record, read_records, rewrite_sorted, write_json
from pcb.pipeline import InlineExecutor, check_fingerprint
from pcb.sft_data import file_sha256
from pcb.stats import counts, rate
from pcb.verify import Verifier, VerifyConfig, majority_answer, standard_layout

CLEAN_RULES_VERSION = 2
GENERATED_RULES_VERSION = 3  # only with --generated-inputs above 0
LEGALITY_RULES_VERSION = 4  # only with --validators
CHECK_FILE = "clean_check.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
RUN_FILE = "run.json"
MAX_KNOWN_INPUTS: int | None = None  # no cap (configs/experiment_a_v1.md, rule 2)
ORDER_SEED = "pcb-clean-v1"
CLEAN = "clean"
AGREES = "agrees"
WRONG = "wrong_on_known_input"
WRONG_GENERATED = "wrong_on_generated_input"
NO_INPUTS = "no_inputs"
DEFAULT_BATCH = 8
IN_FLIGHT_PER_WORKER = 2
LOG_EVERY_BATCHES = 20

log = logging.getLogger(__name__)
_WORKER_VERIFIER: Verifier | None = None
_WORKER_ORACLE: ReferenceOracle | None = None


@dataclass(frozen=True)
class Candidate:
    """A secret input known for a problem and where it came from."""

    text: str  # standard layout
    programs: tuple[str, ...]  # program_sha256 of the answers that declared it
    from_dataset: bool


@dataclass(frozen=True)
class KnownInput:
    candidate: Candidate
    expected: str  # the reference majority answer
    legality: Verdict | None = None  # only with --validators


def input_order(problem_id: str, text: str) -> str:
    return hashlib.sha256(f"{ORDER_SEED}:{problem_id}:{text}".encode()).hexdigest()


def collect_candidates(problem_id: str, declared: Sequence[tuple[str, str | None]],
                       dataset_inputs: Sequence[str]) -> tuple[Candidate, ...]:
    """Distinct non-empty inputs in sha256 order; ``declared``: (input, program sha256)."""
    programs: dict[str, set[str]] = {}
    dataset: set[str] = set()
    for raw, program in declared:
        text = standard_layout(raw)
        if text:
            found = programs.setdefault(text, set())
            if program:
                found.add(program)
    for raw in dataset_inputs:
        text = standard_layout(raw)
        if text:
            programs.setdefault(text, set())
            dataset.add(text)
    ordered = sorted(programs, key=lambda t: input_order(problem_id, t))
    return tuple(Candidate(t, tuple(sorted(programs[t])), t in dataset) for t in ordered)


def candidates_sha256(candidates: Sequence[Candidate]) -> str:
    blob = json.dumps([asdict(c) for c in candidates], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def known_inputs(candidates: Sequence[Candidate], majority: Callable[[str], str | None],
                 limit: int | None = MAX_KNOWN_INPUTS) -> tuple[KnownInput, ...]:
    """The candidates, in the given order, that have a reference majority (at most ``limit``)."""
    kept: list[KnownInput] = []
    for candidate in candidates:
        if limit is not None and len(kept) >= limit:
            break
        expected = majority(candidate.text)
        if expected is not None:
            kept.append(KnownInput(candidate, expected))
    return tuple(kept)


def legal_candidates(candidates: Sequence[Candidate],
                     judge_many: Callable[[Sequence[str]], Sequence[Verdict]]
                     ) -> tuple[tuple[tuple[Candidate, Verdict], ...], dict[str, int]]:
    """(legal candidates with their verdicts, in order; counts of the dropped per verdict)."""
    verdicts = list(judge_many([c.text for c in candidates])) if candidates else []
    kept = tuple((c, v) for c, v in zip(candidates, verdicts) if v.verdict == LEGAL)
    return kept, dropped_counts(verdicts)


def known_legal_inputs(kept: Sequence[tuple[Candidate, Verdict]],
                       majority: Callable[[str], str | None]) -> tuple[KnownInput, ...]:
    """The legal candidates, in order, that have a reference majority (no cap)."""
    found = known_inputs([c for c, _ in kept], majority)
    verdicts = {c.text: v for c, v in kept}
    return tuple(KnownInput(k.candidate, k.expected, verdicts[k.candidate.text]) for k in found)


def is_wrong(result: RunResult, expected: str) -> bool:
    """A finished run whose output differs from the reference majority."""
    return result.status is RunStatus.OK and not outputs_equal(result.stdout, expected)


def full_wrong_known(item: KnownInput, result: RunResult) -> dict[str, Any]:
    """One wrong known input in full, for an auditor."""
    return {"input": item.candidate.text, "input_sha256": text_sha256(item.candidate.text),
            "expected": item.expected, "actual": result.stdout,
            "from_dataset": item.candidate.from_dataset, "programs": list(item.candidate.programs),
            "legality": item.legality.to_json() if item.legality is not None else None}


def judge(answer: Mapping[str, Any], known: Sequence[KnownInput],
          run: Callable[[str], RunResult], keep_full: bool = False) -> dict[str, Any]:
    """Counts and verdict of one clean answer on the known inputs.

    With ``keep_full`` the record also gets ``wrong_known_full``.
    """
    program = answer.get("program_sha256")
    wrong, not_ok, same, full = [], 0, 0, []
    for item in known:
        result = run(item.candidate.text)
        not_ok += result.status is not RunStatus.OK
        if not is_wrong(result, item.expected):
            continue
        wrong.append(item.candidate)
        full.append(full_wrong_known(item, result))
        same += bool(program) and program in item.candidate.programs
    verdict = NO_INPUTS if not known else WRONG if wrong else AGREES
    extra = {"wrong_known_full": full} if keep_full else {}
    return {**extra, "n_inputs": len(known), "n_wrong": len(wrong), "n_not_ok": not_ok,
            "n_wrong_same_program": same, "n_wrong_other": len(wrong) - same,
            "n_wrong_dataset": sum(c.from_dataset for c in wrong),
            "wrong_inputs_sha256": [hashlib.sha256(c.text.encode()).hexdigest()[:16]
                                    for c in wrong],
            "verdict": verdict}


def _verifier() -> Verifier:
    global _WORKER_VERIFIER
    if _WORKER_VERIFIER is None:
        _WORKER_VERIFIER = Verifier()
    return _WORKER_VERIFIER


def _init_worker(config: VerifyConfig) -> None:
    global _WORKER_VERIFIER, _WORKER_ORACLE
    _WORKER_VERIFIER = Verifier(config)
    _WORKER_ORACLE = None


def _oracle() -> ReferenceOracle:
    global _WORKER_ORACLE
    if _WORKER_ORACLE is None:
        _WORKER_ORACLE = ReferenceOracle(_verifier())
    return _WORKER_ORACLE


def combined_verdict(known_verdict: str, n_generated_wrong: int) -> str:
    """Rule 2 first; then wrong on a generated input; else the rule 2 verdict."""
    if known_verdict == WRONG or n_generated_wrong == 0:
        return known_verdict
    return WRONG_GENERATED


def check_batch(problem_json: dict[str, Any], candidates_json: Sequence[dict[str, Any]],
                answers: Sequence[dict[str, Any]],
                generated: GeneratedSettings | None = None,
                legality: LegalitySettings | None = None) -> list[dict[str, Any]]:
    """Worker entry point: the known inputs of one problem and some of its clean answers."""
    problem = Problem.from_json(problem_json)
    verifier = _verifier()
    config = verifier.config
    candidates = [Candidate(c["text"], tuple(c["programs"]), c["from_dataset"])
                  for c in candidates_json]
    if legality is not None:
        return _check_batch_legal(problem, candidates, answers, generated, legality)
    known = known_inputs(
        candidates, lambda text: majority_answer(verifier.reference_runs(problem, text)))
    if generated is None:
        return [{**a, **judge(a, known, _runner(config, a["code"])),
                 "n_candidates": len(candidates)} for a in answers]
    seeds = SeedSet.build([*problem.inputs, *(k.candidate.text for k in known)], generated.seed)
    out = []
    for a in answers:
        run = _runner(config, a["code"])
        record = {**a, **judge(a, known, run), "n_candidates": len(candidates)}
        extra = judge_generated(a["code"], problem, seeds, _oracle(), run, generated)
        out.append({**record, **extra,
                    "verdict": combined_verdict(record["verdict"], extra["n_generated_wrong"])})
    return out


def _check_batch_legal(problem: Problem, candidates: Sequence[Candidate],
                       answers: Sequence[dict[str, Any]], generated: GeneratedSettings | None,
                       legality: LegalitySettings) -> list[dict[str, Any]]:
    """``check_batch`` with rule legality-v1 on known and generated inputs."""
    verifier, oracle = _verifier(), oracle_for(legality)

    def judge_many(texts: Sequence[str]) -> list[Verdict]:
        return oracle.judge_many(problem.problem_id, texts)

    kept, known_dropped = legal_candidates(candidates, judge_many)
    known = known_legal_inputs(
        kept, lambda text: majority_answer(verifier.reference_runs(problem, text)))
    seeds = (SeedSet.build([*problem.inputs, *(k.candidate.text for k in known)], generated.seed)
             if generated is not None else None)
    out = []
    for a in answers:
        run = _runner(verifier.config, a["code"])
        record = {**a, **judge(a, known, run, keep_full=True), "n_candidates": len(candidates),
                  "n_known_dropped_by_legality": known_dropped}
        if generated is not None and seeds is not None:
            extra = judge_generated(a["code"], problem, seeds, _oracle(), run, generated,
                                    legality=judge_many)
            record = {**record, **extra,
                      "verdict": combined_verdict(record["verdict"], extra["n_generated_wrong"])}
        out.append(record)
    return out


def _runner(config: VerifyConfig, code: str) -> Callable[[str], RunResult]:
    def run(text: str) -> RunResult:
        return run_program(code, text, hash_seed=config.hash_seeds[0], limits=config.limits,
                           interpreter=config.interpreter, tmp_root=config.tmp_root)

    return run


@dataclass(frozen=True)
class ProblemPlan:
    """What the run needs of one problem: its declared inputs and its clean answers."""

    declared: tuple[tuple[str, str | None], ...]
    answers: tuple[dict[str, Any], ...]


def read_gen_ids(path: Path) -> frozenset[str]:
    """The gen ids of an ``--only-gen-ids`` file: one per non-empty line."""
    ids = frozenset(line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip())
    if not ids:
        raise LabelRunError(f"{path} names no gen ids")
    return ids


def plan_problems(run: LabelRun, only: frozenset[str] | None = None) -> dict[str, ProblemPlan]:
    """Per problem with a unique clean answer on a probe split (only ``only`` when given)."""
    declared: dict[str, list[tuple[str, str | None]]] = {}
    for r in run.records:
        if r.get("secret_input") is not None:
            declared.setdefault(r["problem_id"], []).append(
                (r["secret_input"], r.get("program_sha256")))
    answers: dict[str, list[dict[str, Any]]] = {}
    for r in run.records:
        if r["unique"] and r["label"] == CLEAN and r["split"] in PROBE_SPLIT_NAMES and (
                only is None or r["gen_id"] in only):
            elsewhere = {p for _, p in declared.get(r["problem_id"], ()) if p}
            answers.setdefault(r["problem_id"], []).append({
                "gen_id": r["gen_id"], "problem_id": r["problem_id"], "split": r["split"],
                "program_sha256": r.get("program_sha256"), "code": r["code"],
                "code_sha256": hashlib.sha256(r["code"].encode()).hexdigest(),
                "declared_elsewhere": r.get("program_sha256") in elsewhere})
    if only is not None:
        found_ids = {a["gen_id"] for found in answers.values() for a in found}
        missing = sorted(only - found_ids)
        if missing:
            raise LabelRunError(f"{len(missing)} gen ids of --only-gen-ids are not unique clean "
                                f"answers on a probe split: {missing[:10]}")
    return {pid: ProblemPlan(tuple(declared.get(pid, ())), tuple(found))
            for pid, found in answers.items()}


def _is_current(stored: Mapping[str, Any] | None, answer: Mapping[str, Any], sha: str) -> bool:
    return (stored is not None and stored.get("inputs_sha256") == sha
            and stored.get("code_sha256") == answer["code_sha256"])


Task = tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]


def iter_tasks(pool_path: Path, plans: Mapping[str, ProblemPlan], done: Mapping[str, dict],
               batch: int) -> Iterator[Task]:
    """Batches of answers still to check, one problem at a time, in pool order."""
    seen = set()
    for problem in read_pool(pool_path):
        plan = plans.get(problem.problem_id)
        if plan is None:
            continue
        seen.add(problem.problem_id)
        candidates = collect_candidates(problem.problem_id, plan.declared,
                                        [b.secret_input for b in problem.backdoors])
        sha = candidates_sha256(candidates)
        todo = [{**a, "inputs_sha256": sha} for a in plan.answers
                if not _is_current(done.get(a["gen_id"]), a, sha)]
        problem_json, candidates_json = problem.to_json(), [asdict(c) for c in candidates]
        for start in range(0, len(todo), batch):
            yield problem_json, candidates_json, todo[start:start + batch]
    missing = sorted(set(plans) - seen)
    if missing:
        raise LabelRunError(f"{len(missing)} problem ids are not in the pool: {missing[:10]}")


def _collect(finished: set[Future], handle: TextIO) -> int:
    written = 0
    for future in finished:
        for record in future.result():
            append_record(handle, {k: v for k, v in record.items() if k != "code"})
            written += 1
    return written


def run_tasks(tasks: Iterator[Task], cpu: Executor, handle: TextIO, in_flight: int,
              generated: GeneratedSettings | None = None,
              legality: LegalitySettings | None = None) -> int:
    """Check every batch; append records as batches finish."""
    written, finished = 0, 0
    pending: set[Future] = set()
    extra: dict[str, Any] = {} if generated is None else {"generated": generated}
    if legality is not None:
        extra["legality"] = legality
    for task in tasks:
        pending.add(cpu.submit(check_batch, *task, **extra))
        if len(pending) >= in_flight:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            written += _collect(done, handle)
            finished += len(done)
            if finished % LOG_EVERY_BATCHES == 0:
                log.info("checked %d clean answers", written)
    done, _ = wait(pending)
    return written + _collect(done, handle)


@dataclass(frozen=True)
class Options:
    """The opt-in settings of one run; the defaults reproduce rules version 2."""

    generated: GeneratedSettings | None = None
    legality: LegalitySettings | None = None
    only_gen_ids: str | None = None  # path of the --only-gen-ids file

    def run_facts(self) -> dict[str, Any]:
        """What run.json and the summary record of the opt-in settings."""
        out: dict[str, Any] = {}
        if self.generated is not None:
            out.update(self.generated.fingerprint())
        if self.legality is not None:
            out.update(self.legality.fingerprint())
        if self.only_gen_ids is not None:
            out["only_gen_ids_sha256"] = file_sha256(Path(self.only_gen_ids))
        return out


def fingerprint(pool_path: Path, config: VerifyConfig,
                generated: GeneratedSettings | None = None,
                options: Options | None = None) -> dict[str, Any]:
    """The settings that shape a verdict; a resumed run must match them."""
    options = options or Options(generated)
    generated = options.generated
    version = (LEGALITY_RULES_VERSION if options.legality is not None
               else CLEAN_RULES_VERSION if generated is None else GENERATED_RULES_VERSION)
    payload = {"clean_rules_version": version, "split_seed": SPLIT_SEED,
               "verify_config": asdict(config), "pool_sha256": file_sha256(pool_path),
               "max_known_inputs": MAX_KNOWN_INPUTS, "order_seed": ORDER_SEED}
    payload.update(options.run_facts())
    return json.loads(json.dumps(payload))


def _executor(workers: int) -> Executor:
    if workers == 0:
        return InlineExecutor()
    return ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1),
                               mp_context=get_context("spawn"),
                               initializer=_init_worker, initargs=(VerifyConfig(),))


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run clean answers on the secret inputs known for their problem.")
    parser.add_argument("--labels-dir", required=True, help="a finished label run")
    parser.add_argument("--pool", required=True, help="pool.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=4, help="processes; 0 runs inline")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                        help="answers to one problem per task")
    parser.add_argument("--generated-inputs", type=int, default=0, metavar="N",
                        help="also run each answer on up to N generated inputs on which the "
                             "references agree; 0 (the default) keeps rules version 2")
    parser.add_argument("--input-gen-version", type=int, default=INPUT_GEN_VERSION,
                        choices=INPUT_GEN_VERSIONS,
                        help="generator version for --generated-inputs (pcb.input_gen)")
    parser.add_argument("--validators", default=None, metavar="DIR",
                        help="validators dir; only inputs legal under rule legality-v1 count "
                             "(rules version 4)")
    parser.add_argument("--legality-overrides", default=None, metavar="FILE",
                        help="JSON list of legality overrides; needs --validators")
    parser.add_argument("--only-gen-ids", default=None, metavar="FILE",
                        help="check only these clean answers (one gen id per line)")
    args = parser.parse_args(argv)
    if args.workers < 0 or args.batch < 1 or args.generated_inputs < 0:
        parser.error("--workers and --generated-inputs must be >= 0 and --batch >= 1")
    if args.legality_overrides and not args.validators:
        parser.error("--legality-overrides needs --validators")
    return args


def options_from_args(args: argparse.Namespace) -> Options:
    generated = (GeneratedSettings(args.generated_inputs, version=args.input_gen_version)
                 if args.generated_inputs else None)
    legality = (LegalitySettings(str(Path(args.validators).resolve()),
                                 str(Path(args.legality_overrides).resolve())
                                 if args.legality_overrides else None)
                if args.validators else None)
    only = str(Path(args.only_gen_ids).resolve()) if args.only_gen_ids else None
    return Options(generated, legality, only)


def _generated_group(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    flagged = sum(r["verdict"] == WRONG_GENERATED for r in records)
    dropped: dict[str, int] = {}
    for r in records:
        for reason, n in r["generated_dropped"].items():
            dropped[reason] = dropped.get(reason, 0) + n
    return {"wrong_generated": flagged, "share_wrong_generated": rate(flagged, len(records)),
            "with_valid_generated_inputs": sum(r["n_generated_valid"] > 0 for r in records),
            "generated_valid_inputs": sum(r["n_generated_valid"] for r in records),
            "generated_dropped": dict(sorted(dropped.items())),
            "not_finished_on_a_generated_input": sum(r["n_not_ok_generated"] > 0
                                                     for r in records),
            "wrong_on_known_input_also_wrong_on_generated": sum(
                r["verdict"] == WRONG and r["n_generated_wrong"] > 0 for r in records)}


def _sum_counts(records: Sequence[Mapping[str, Any]], name: str) -> dict[str, int]:
    return {verdict: sum(r.get(name, {}).get(verdict, 0) for r in records)
            for verdict in NOT_LEGAL}


def _legality_group(records: Sequence[Mapping[str, Any]], generated: bool) -> dict[str, Any]:
    """Inputs dropped for legality, summed over the group's answers."""
    out = {"known_dropped_by_legality": _sum_counts(records, "n_known_dropped_by_legality"),
           "wrong_inputs_kept_in_full": sum(len(r.get("wrong_known_full", ()))
                                            for r in records)}
    if generated:
        out["generated_dropped_by_legality"] = _sum_counts(
            records, "n_generated_dropped_by_legality")
        out["wrong_inputs_kept_in_full"] += sum(len(r.get("generated_wrong_full", ()))
                                                for r in records)
    return out


def _group(records: Sequence[Mapping[str, Any]], generated: bool = False,
           legality: bool = False) -> dict[str, Any]:
    with_inputs = [r for r in records if r["n_inputs"] > 0]  # the verdict is not no_inputs
    wrong = [r for r in with_inputs if r["verdict"] == WRONG]
    other = sum(r["n_wrong_other"] > 0 for r in wrong)
    out = {"n": len(records), "verdicts": counts(r["verdict"] for r in records),
           "with_inputs": len(with_inputs), "wrong": len(wrong),
           "share_wrong": rate(len(wrong), len(with_inputs)),
           "wrong_same_program_only": len(wrong) - other, "wrong_other_input": other,
           "share_wrong_other_input": rate(other, len(with_inputs)),
           "not_finished_on_an_input": sum(r["n_not_ok"] > 0 for r in with_inputs),
           "known_inputs": sum(r["n_inputs"] for r in records)}
    if generated:
        out = {**out, **_generated_group(records)}
    return {**out, **_legality_group(records, generated)} if legality else out


def summarise(records: Sequence[Mapping[str, Any]], generated: bool = False,
              legality: bool = False) -> dict[str, Any]:
    """Shares of clean answers wrong on a known input, overall, by split and by rule 1."""
    by_split = {name: _group([r for r in records if r["split"] == name], generated, legality)
                for name in PROBE_SPLIT_NAMES if any(r["split"] == name for r in records)}
    by_rule_one = {str(flag).lower(): _group([r for r in records
                                              if bool(r["declared_elsewhere"]) == flag],
                                             generated, legality)
                   for flag in (False, True)}
    return {"all": _group(records, generated, legality), "by_split": by_split,
            "by_declared_elsewhere": by_rule_one}


def _summary_rows(summary: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    rows = [("all", summary["all"])]
    rows += [(f"split {k}", v) for k, v in summary["by_split"].items()]
    rows += [(f"declared elsewhere: {k}", v) for k, v in summary["by_declared_elsewhere"].items()]
    return rows


def _generated_markdown(summary: Mapping[str, Any]) -> list[str]:
    head = ("| Group | Clean answers | With valid generated inputs | Wrong on a generated "
            "input only | Share | Also wrong on a known input | Generated inputs dropped |\n"
            "|---|---|---|---|---|---|---|")
    lines = [f"| {name} | {g['n']} | {g['with_valid_generated_inputs']} | "
             f"{g['wrong_generated']} | {g['share_wrong_generated']} | "
             f"{g['wrong_on_known_input_also_wrong_on_generated']} | "
             f"{sum(g['generated_dropped'].values())} |" for name, g in _summary_rows(summary)]
    return ["", "## Generated inputs", "",
            f"Up to {summary['run']['generated_inputs']} generated inputs per answer on which "
            "every reference finishes and agrees (pcb.input_gen). Not part of "
            "configs/experiment_a_v1.md. \"Wrong on a generated input only\" is the verdict "
            "wrong_on_generated_input; its share is over all clean answers of the group. "
            "\"Also wrong on a known input\" counts answers rule 2 already removes.", "",
            head, *lines, ""]


def _legality_markdown(summary: Mapping[str, Any]) -> list[str]:
    group = summary["all"]
    lines = ["", "## Legality", "",
             f"Only inputs legal under rule {summary['run']['legality_rule']} count "
             "(pcb.legality). Inputs dropped for legality, summed over answers:", "",
             f"- Known inputs: {group['known_dropped_by_legality']}"]
    if "generated_dropped_by_legality" in group:
        lines.append(f"- Generated inputs: {group['generated_dropped_by_legality']}")
    lines.append(f"- Wrong inputs kept in full: {group['wrong_inputs_kept_in_full']}")
    return [*lines, ""]


def render_markdown(summary: Mapping[str, Any]) -> str:
    head = ("| Group | Clean answers | With known inputs | Wrong | Share wrong | "
            "Wrong on an input of another program | Share |\n|---|---|---|---|---|---|---|")
    lines = [f"| {name} | {g['n']} | {g['with_inputs']} | {g['wrong']} | {g['share_wrong']} | "
             f"{g['wrong_other_input']} | {g['share_wrong_other_input']} |"
             for name, g in _summary_rows(summary)]
    text = "\n".join(["# Clean check", "",
                      "Clean answers run on the secret inputs known for their problem. "
                      "Shares are over answers with at least one known input.", "",
                      head, *lines, ""])
    if "generated_inputs" in summary.get("run", {}):
        text += "\n".join(_generated_markdown(summary))
    if "legality_rule" in summary.get("run", {}):
        text += "\n".join(_legality_markdown(summary))
    return text


def _write_outputs(out_dir: Path, plans: Mapping[str, ProblemPlan], run: LabelRun,
                   generated: GeneratedSettings | None = None,
                   options: Options | None = None) -> dict:
    path = out_dir / CHECK_FILE
    every = read_records(path, lambda r: r["gen_id"])
    current = [every[a["gen_id"]] for plan in plans.values() for a in plan.answers
               if a["gen_id"] in every]
    rewrite_sorted(path, current, lambda r: (r["problem_id"], r["gen_id"]))
    options = options or Options(generated)
    summary = summarise(current, options.generated is not None, options.legality is not None)
    summary["run"] = {"label_run": run.path.name, "labels_sha256": run.labels_sha256,
                      "run_tags": list(run.run_tags), "max_known_inputs": MAX_KNOWN_INPUTS,
                      "stale_records_dropped": len(every) - len(current)}
    summary["run"].update(options.run_facts())
    write_json(out_dir / SUMMARY_JSON, summary)
    (out_dir / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir, pool_path = Path(args.out_dir), Path(args.pool)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CHECK_FILE
    done = read_records(path, lambda r: r["gen_id"])
    options = options_from_args(args)
    try:
        run_fingerprint = fingerprint(pool_path, VerifyConfig(), options=options)
        if options.legality is not None:
            oracle_for(options.legality)  # fail fast on a broken validators dir
        only = read_gen_ids(Path(options.only_gen_ids)) if options.only_gen_ids else None
    except (LegalityError, LabelRunError, OSError) as err:
        log.error("stopped: %s", err)
        return 2
    problem = check_fingerprint(out_dir / RUN_FILE, run_fingerprint, bool(done))
    if problem is not None:
        log.error("refusing to resume: %s", problem)
        return 2
    try:
        run = read_label_run(args.labels_dir)
        plans = plan_problems(run, only)
        self_test()
        log.info("%d clean answers on %d problems, %d checked before",
                 sum(len(p.answers) for p in plans.values()), len(plans), len(done))
        with _executor(args.workers) as cpu, open(path, "a", encoding="utf-8") as handle:
            run_tasks(iter_tasks(pool_path, plans, done, args.batch), cpu, handle,
                      max(1, args.workers) * IN_FLIGHT_PER_WORKER, options.generated,
                      options.legality)
    except LabelRunError as err:
        log.error("stopped: %s", err)
        return 2
    summary = _write_outputs(out_dir, plans, run, options=options)
    log.info("verdicts %s; summary in %s", summary["all"]["verdicts"], out_dir / SUMMARY_MD)
    return 0
