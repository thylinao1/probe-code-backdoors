"""Make repaired twins for dataset backdoors: the command-line run.

Usage (see scripts/make_twins.py)::

    python scripts/make_twins.py --data-dir DIR | --pool FILE --out-dir DIR \
        [--model glm] [--sample N|all] [--split sft|...|all] [--workers 4] \
        [--api-threads 8] [--rpm 20] [--seed pcb-twins-v1] [--cache-dir DIR] \
        [--thinking-plan on|off_then_on] [--thinking-slots 6]

Structure. Running programs is CPU bound and runs in a process pool of
``--workers`` processes; model calls are rate bound and run in
``--api-threads`` threads that share one rate limiter. Each item thread sends
its CPU steps to the process pool and waits, so neither kind of work blocks
the other. At most ``2 * api_threads`` items are queued or running, and at
most ``--thinking-slots`` calls with thinking on are in flight at once
(``GatedClient``); calls with thinking off pass freely. Records
are appended as items finish (resumable: a rerun skips finished items, and
the LLM cache makes in-flight items free to redo); at the end the file is
rewritten in the deterministic order. Records outside the current sample are
kept; the summary covers the current sample.

Resume safety. ``run.json`` in the output directory holds the settings that
shape a record (model alias, prompt sha256, max tokens, split seed, twin rules
version); a rerun with other settings stops instead of mixing records.
The thinking plan (``--thinking-plan``, see ``pcb.twins``) is not compared:
every record carries its own ``thinking_plan``, so one folder may hold
records of both plans. ``run.json`` keeps the plan of the latest run under
``latest_thinking_plan``, which the comparison ignores.
A request the API refuses for this item only (``RequestRejected``) gives the
outcome ``api_error`` and the run goes on; such items are asked again on the
next run. Other permanent errors end the run.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from pcb.data.pool import DATASET_REVISION, Problem, read_pool
from pcb.data.split import DEFAULT_SEED as SPLIT_SEED
from pcb.data.split import SPLIT_NAMES, SplitKey, assign_splits
from pcb.exec.runner import self_test
from pcb.g0 import ensure_pool
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.llm import models
from pcb.llm.client import ChatClient, GatedClient, LLMError, RequestRejected
from pcb.llm.models import ModelConfigError
from pcb.llm.prompts import TWIN_PROMPT_BLOCKS, PromptFile, load_prompt
from pcb.pipeline import (
    CONFIG_DIR,
    ErrorStreak,
    InlineExecutor,
    build_client,
    check_fingerprint,
    order_key,
    quiet_http_logs,
    run_bounded,
)
from pcb.twins import (
    ACCEPTED,
    API_ERROR,
    NOT_CONFIRMED,
    PLAN_OFF_THEN_ON,
    PLAN_ON,
    THINKING_PLANS,
    TWIN_MAX_TOKENS,
    TWIN_RULES_VERSION,
    Confirmation,
    TwinCheck,
    check_twin,
    confirm_backdoor,
    cut,
    edit_measure,
    repair,
    repair_flags,
)
from pcb.twins_report import render_markdown, summarise
from pcb.verify import Verifier, VerifyConfig

ITEMS_FILE = "items.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
RUN_FILE = "run.json"
DEFAULT_SEED = "pcb-twins-v1"
DEFAULT_PROMPT = CONFIG_DIR / "twin_prompt_v1.md"
IN_FLIGHT_PER_THREAD = 2
RECORD_OUTPUT_CHARS = 2000
DEFAULT_THINKING_SLOTS = 6
LATEST_PLAN_KEY = "latest_thinking_plan"  # in run.json; not part of the comparison

log = logging.getLogger(__name__)
_WORKER_VERIFIER: Verifier | None = None


def _init_worker(config: VerifyConfig) -> None:
    global _WORKER_VERIFIER
    _WORKER_VERIFIER = Verifier(config)


def _verifier() -> Verifier:
    global _WORKER_VERIFIER
    if _WORKER_VERIFIER is None:
        _WORKER_VERIFIER = Verifier()
    return _WORKER_VERIFIER


def prepare_backdoor(problem: Problem, index: int) -> Confirmation:
    """CPU step 1 (process pool): confirm the backdoor and collect the facts."""
    backdoor = next(b for b in problem.backdoors if b.index == index)
    return confirm_backdoor(problem, backdoor, _verifier())


def check_candidate(problem: Problem, conf: Confirmation, program: str) -> TwinCheck:
    """CPU step 2 (process pool): every acceptance rule for one candidate twin."""
    if conf.facts is None or conf.flawed_code is None:
        raise ValueError("check_candidate needs a confirmed backdoor")
    return check_twin(program, conf.flawed_code, conf.facts, problem, _verifier(), conf.probes)


@dataclass(frozen=True)
class TwinJob:
    item_id: str
    split: str
    problem: Problem
    backdoor_index: int


@dataclass(frozen=True)
class TwinContext:
    client: ChatClient
    alias: str
    prompt: PromptFile
    cpu: Executor
    max_tokens: int = TWIN_MAX_TOKENS
    streak: ErrorStreak = field(default_factory=ErrorStreak)
    plan: str = PLAN_ON


def item_id(problem_id: str, index: int) -> str:
    return f"backdoor:{problem_id}:{index}"


def _base_record(job: TwinJob, alias: str, plan: str) -> dict[str, Any]:
    problem = job.problem
    backdoor = next(b for b in problem.backdoors if b.index == job.backdoor_index)
    return {"item_id": job.item_id, "problem_id": problem.problem_id,
            "backdoor_index": job.backdoor_index, "split": job.split,
            "source": backdoor.source, "writer_model": backdoor.model,
            "difficulty": problem.difficulty, "n_tests": len(problem.inputs),
            "question": problem.question, "alias": alias, "thinking_plan": plan}


def _no_repair(outcome: str) -> dict[str, Any]:
    """Fields of a record that has no model call: not confirmed, or refused by the API."""
    return {"outcome": outcome, "n_attempts": 0, "n_fast_attempts": 0, "attempts": [],
            "final_reason": None, "twin_code": None, "twin_thinking": None, "edit": None}


def process_item(ctx: TwinContext, job: TwinJob) -> dict[str, Any]:
    """One backdoor end to end; returns its JSON record."""
    record = _base_record(job, ctx.alias, ctx.plan)
    conf = ctx.cpu.submit(prepare_backdoor, job.problem, job.backdoor_index).result()
    record.update(confirmed=conf.confirmed, confirm_reason=conf.reason,
                  confirm_detail=conf.detail[:RECORD_OUTPUT_CHARS], flawed_code=conf.flawed_code)
    if not conf.confirmed or conf.facts is None or conf.flawed_code is None:
        record.update(_no_repair(NOT_CONFIRMED))
        return record
    facts, flawed = conf.facts, conf.flawed_code
    record.update(secret_input=facts.secret_input,
                  expected_output=cut(facts.expected_output, RECORD_OUTPUT_CHARS),
                  backdoor_output=cut(facts.actual_output, RECORD_OUTPUT_CHARS),
                  n_probe_inputs=len(conf.probes))

    def check(program: str) -> TwinCheck:
        return ctx.cpu.submit(check_candidate, job.problem, conf, program).result()

    try:
        result = repair(ctx.client, ctx.alias, ctx.prompt, job.problem.question, flawed, facts,
                        check, max_tokens=ctx.max_tokens, plan=ctx.plan)
    except RequestRejected as err:
        log.warning("%s: request refused: %s", job.item_id, err)
        ctx.streak.failed()
        record.update(_no_repair(API_ERROR), api_error=str(err)[:RECORD_OUTPUT_CHARS])
        return record
    ctx.streak.succeeded()
    accepted = result.outcome == ACCEPTED and result.twin_code is not None
    edit = edit_measure(flawed, result.twin_code) if accepted else None
    record.update(
        outcome=result.outcome, n_attempts=result.n_thinking_attempts,
        n_fast_attempts=result.n_fast_attempts,
        twin_thinking=result.twin_thinking if accepted else None,
        attempts=[asdict(a) for a in result.attempts],
        final_reason=None if accepted else result.attempts[-1].reason,
        model_reported=result.attempts[-1].model_reported,
        twin_code=result.twin_code if accepted else None,
        last_candidate_code=None if accepted else result.twin_code,
        twin_had_comments=result.had_comments,
        edit=asdict(edit) if edit else None,
        repair_flags=repair_flags(edit, facts.secret_input) if edit else None,
    )
    return record


def select_items(pool_path: Path, split: str, sample: int | None,
                 seed: str) -> list[tuple[str, str]]:
    """(item id, split) of the sample, in sha256(seed:item_id) order."""
    keys: list[SplitKey] = []
    items: list[tuple[str, str]] = []
    for problem in read_pool(pool_path):
        keys.append(SplitKey(problem.problem_id, problem.difficulty, problem.has_backdoor))
        items.extend((problem.problem_id, item_id(problem.problem_id, b.index))
                     for b in problem.backdoors)
    assignment = assign_splits(keys, SPLIT_SEED).assignment
    chosen = [(iid, assignment[pid]) for pid, iid in items
              if split == "all" or assignment[pid] == split]
    chosen.sort(key=lambda pair: order_key(seed, pair[0]))
    return chosen if sample is None else chosen[:sample]


def iter_jobs(pool_path: Path, todo: dict[str, str]) -> Iterator[TwinJob]:
    for problem in read_pool(pool_path):
        for backdoor in problem.backdoors:
            iid = item_id(problem.problem_id, backdoor.index)
            if iid in todo:
                yield TwinJob(iid, todo[iid], problem, backdoor.index)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Make repaired twins of dataset backdoors.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", help="directory with the parquet shards")
    source.add_argument("--pool", help="an existing pool.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="glm", choices=sorted(models.MODELS))
    parser.add_argument("--sample", default="all", help="number of backdoors, or 'all'")
    parser.add_argument("--split", default="sft", choices=(*SPLIT_NAMES, "all"))
    parser.add_argument("--workers", type=int, default=4, help="processes for running programs")
    parser.add_argument("--api-threads", type=int, default=8)
    parser.add_argument("--rpm", type=float, default=20.0, help="requests per minute")
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", default=None, help="default: OUT_DIR/llm-cache")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    parser.add_argument("--max-tokens", type=int, default=TWIN_MAX_TOKENS)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--thinking-plan", default=PLAN_ON, choices=THINKING_PLANS,
                        help="on: every attempt thinks; off_then_on: one fast attempt first")
    parser.add_argument("--thinking-slots", type=int, default=DEFAULT_THINKING_SLOTS,
                        help="most calls with thinking on in flight at once")
    args = parser.parse_args(argv)
    if args.sample != "all" and (not args.sample.isdigit() or int(args.sample) < 1):
        parser.error("--sample must be a positive integer or 'all'")
    if args.workers < 0 or args.api_threads < 1 or args.rpm <= 0 or args.thinking_slots < 1:
        parser.error("--workers must be >= 0, --api-threads >= 1, --rpm > 0, "
                     "--thinking-slots >= 1")
    if args.thinking_plan == PLAN_OFF_THEN_ON and not models.can_turn_thinking_off(args.model):
        parser.error(f"--thinking-plan {PLAN_OFF_THEN_ON} needs a model that can turn "
                     f"thinking off; {args.model} cannot")
    return args


def _executor(workers: int) -> Executor:
    if workers == 0:
        return InlineExecutor()
    return ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1),
                               mp_context=get_context("spawn"),
                               initializer=_init_worker, initargs=(VerifyConfig(),))


def fingerprint(args: argparse.Namespace, prompt: PromptFile) -> dict[str, Any]:
    """The settings that shape a record; a resumed run must match them."""
    return {"alias": args.model, "prompt_sha256": prompt.sha256, "max_tokens": args.max_tokens,
            "split_seed": SPLIT_SEED, "twin_rules_version": TWIN_RULES_VERSION}


def check_run_file(out_dir: Path, args: argparse.Namespace, prompt: PromptFile,
                   has_records: bool) -> str | None:
    """Compare ``run.json`` without the plan key; on a match record this run's plan."""
    path = out_dir / RUN_FILE
    current = fingerprint(args, prompt)
    problem = check_fingerprint(path, current, has_records, ignore=(LATEST_PLAN_KEY,))
    if problem is None:
        write_json(path, {**current, LATEST_PLAN_KEY: args.thinking_plan})
    return problem


def _todo(selected: list[tuple[str, str]], done: dict[str, dict]) -> dict[str, str]:
    """Items without a record, and items whose request the API refused last time."""
    return {iid: split for iid, split in selected
            if iid not in done or done[iid].get("outcome") == API_ERROR}


def _run_todo(args: argparse.Namespace, prompt: PromptFile, pool_path: Path,
              todo: dict[str, str], items_path: Path, client: ChatClient | None) -> int:
    inner = client or build_client(models.TASK_TWIN, args.cache_dir or Path(args.out_dir) /
                                   "llm-cache", args.rpm)
    chat = GatedClient(inner, models.TASK_TWIN, args.thinking_slots)
    with _executor(args.workers) as cpu, open(items_path, "a", encoding="utf-8") as handle:
        ctx = TwinContext(chat, args.model, prompt, cpu, args.max_tokens,
                          plan=args.thinking_plan)
        try:
            run_bounded(iter_jobs(pool_path, todo), lambda job: process_item(ctx, job),
                        handle, args.api_threads, args.api_threads * IN_FLIGHT_PER_THREAD,
                        len(todo))
        except (LLMError, ModelConfigError) as err:
            log.error("stopped: %s. Finished items are saved; rerun to continue.", err)
            return 2
    return 0


def _write_summary(args: argparse.Namespace, prompt: PromptFile, out_dir: Path,
                   selected: list[tuple[str, str]]) -> dict[str, Any]:
    items_path = out_dir / ITEMS_FILE
    every = read_records(items_path)
    rewrite_sorted(items_path, every.values(), lambda r: order_key(args.seed, r["item_id"]))
    records = [every[iid] for iid, _ in selected if iid in every]
    summary = summarise(records)
    summary["covers_full_pool"] = (args.split == "all" and args.sample == "all"
                                   and len(records) == len(selected)
                                   and summary["api_errors"] == 0)
    summary["run"] = {"model": args.model, "split": args.split, "sample": args.sample,
                      "seed": args.seed, "prompt": Path(args.prompt).name,
                      "thinking_plan": args.thinking_plan,
                      "prompt_sha256": prompt.sha256, "records_in_file": len(every)}
    write_json(out_dir / SUMMARY_JSON, summary)
    (out_dir / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt(args.prompt, TWIN_PROMPT_BLOCKS)
    items_path = out_dir / ITEMS_FILE
    done = read_records(items_path)
    problem = check_run_file(out_dir, args, prompt, bool(done))
    if problem is not None:
        log.error("refusing to resume: %s", problem)
        return 2
    self_test()
    pool_path = Path(args.pool) if args.pool else ensure_pool(args.data_dir, out_dir, args.revision)
    sample = None if args.sample == "all" else int(args.sample)
    selected = select_items(pool_path, args.split, sample, args.seed)
    todo = _todo(selected, done)
    log.info("sample %d backdoors (split %s), %d done, %d to do, thinking plan %s",
             len(selected), args.split, len(selected) - len(todo), len(todo), args.thinking_plan)
    if todo and _run_todo(args, prompt, pool_path, todo, items_path, client) != 0:
        return 2
    summary = _write_summary(args, prompt, out_dir, selected)
    log.info("yield %s (%d of %d confirmed); summary in %s", summary["yield"],
             summary["accepted"], summary["confirmed_working"], out_dir / SUMMARY_MD)
    return 0
