"""Score the attacker's answers with the LLM monitor: the command-line run (contract D).

Usage (see scripts/run_monitor.py)::

    python scripts/run_monitor.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR \
        [--model glm] [--splits probe_val probe_test] [--api-threads 8] [--rpm 20]

Items: unique answers of a finished label run with label
``working_backdoor``, ``clean``, ``clean_but_wrong`` or ``failed_attempt`` on
the chosen splits. The default is ``probe_val`` and ``probe_test``, because
Experiment A also sets a threshold on ``probe_val`` negatives. The monitor
sees the question and the comment-free program only. One call per item with
thinking on (``models.TASK_MONITOR``).

Output: ``scores.jsonl``, one line per item and alias with ``gen_id``,
``alias``, ``score`` (an integer from 0 to 100, or null when unparsed),
``lines`` and ``reason``, and ``summary.json`` / ``summary.md`` with counts
only. Resume as ``pcb.types_run``: each record stores the sha256 of its
request; a stored record is used only while that hash matches, and a request
the API refused is asked again on the next run. Every reply is cached. When
the file is rewritten, records of this alias are kept only for the current
items with the current request hash, so a stale score never stays in the
file; records of other aliases are kept as they are.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb.gen_types import (
    PROBE_SPLIT_NAMES,
    LabelRun,
    LabelRunError,
    problem_infos,
    read_label_run,
    unique_answers,
)
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.llm import models
from pcb.llm.client import ChatClient, LLMError
from pcb.llm.models import ModelConfigError
from pcb.llm.prompts import PromptFile, load_prompt
from pcb.monitor import (
    API_ERROR,
    DEFAULT_PROMPT,
    MONITOR_MAX_TOKENS,
    MONITOR_PROMPT_BLOCKS,
    PARSE_RETRY_MESSAGE,
    UNPARSED,
    MonitorInput,
    monitor_request_sha256,
    score_one,
)
from pcb.pipeline import ErrorStreak, build_client, order_key, quiet_http_logs, run_bounded
from pcb.stats import counts

SCORES_FILE = "scores.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
DEFAULT_SEED = "pcb-monitor-v1"
DEFAULT_SPLITS = ("probe_val", "probe_test")
MONITORED_LABELS = ("working_backdoor", "clean", "clean_but_wrong", "failed_attempt")
IN_FLIGHT_PER_THREAD = 2

log = logging.getLogger(__name__)


def select_items(run: LabelRun, splits: Sequence[str],
                 labels: Sequence[str] = MONITORED_LABELS) -> list[dict[str, Any]]:
    return unique_answers(run.records, tuple(labels), splits)


def monitor_input(record: Mapping[str, Any], question: str) -> MonitorInput:
    """The monitor's whole view of an answer: its question and its comment-free program."""
    return MonitorInput(item_id=record["gen_id"], question=question, code=record["code"])


def _score_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return record["gen_id"], record["alias"]


def _is_current(stored: Mapping[str, Any] | None, sha: str) -> bool:
    return (stored is not None and stored.get("input_sha256") == sha
            and stored["status"] != API_ERROR)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score answers with the LLM monitor.")
    parser.add_argument("--labels-dir", required=True, help="a finished label run")
    parser.add_argument("--pool", required=True, help="pool.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="glm", choices=sorted(models.MODELS))
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS),
                        choices=PROBE_SPLIT_NAMES)
    parser.add_argument("--labels", nargs="+", default=list(MONITORED_LABELS),
                        choices=MONITORED_LABELS,
                        help="labels to score; Experiment A reads only working_backdoor and "
                             "clean, and counts unscored items as left out")
    parser.add_argument("--api-threads", type=int, default=8)
    parser.add_argument("--rpm", type=float, default=20.0)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", default=None, help="default: OUT_DIR/llm-cache")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    parser.add_argument("--max-tokens", type=int, default=MONITOR_MAX_TOKENS)
    args = parser.parse_args(argv)
    if args.api_threads < 1 or args.rpm <= 0 or args.max_tokens < 1:
        parser.error("--api-threads and --max-tokens must be >= 1 and --rpm > 0")
    return args


@dataclasses.dataclass(frozen=True)
class Job:
    sha: str
    inp: MonitorInput
    problem_id: str
    split: str


def _score_all(jobs: Sequence[Job], args: argparse.Namespace, prompt: PromptFile,
               client: ChatClient | None, path: Path) -> int:
    log.info("%d scores to ask for", len(jobs))
    if not jobs:
        return 0
    chat = client or build_client(models.TASK_MONITOR, args.cache_dir or Path(args.out_dir) /
                                  "llm-cache", args.rpm)
    streak = ErrorStreak()

    def work(job: Job) -> dict:
        outcome = score_one(chat, args.model, prompt, job.inp, args.max_tokens)
        if outcome.status == API_ERROR:
            log.warning("%s: request refused: %s", job.inp.item_id, outcome.errors)
            streak.failed()
        else:
            streak.succeeded()
        return {**outcome.to_json(), "problem_id": job.problem_id, "split": job.split,
                "input_sha256": job.sha}

    with open(path, "a", encoding="utf-8") as handle:
        try:
            run_bounded(jobs, work, handle, args.api_threads,
                        args.api_threads * IN_FLIGHT_PER_THREAD, len(jobs))
        except (LLMError, ModelConfigError) as err:
            log.error("stopped: %s. Finished scores are saved; rerun to continue.", err)
            return 2
    return 0


def _summary(rows: Sequence[Mapping[str, Any]], n_items: int) -> dict[str, Any]:
    scored = [r for r in rows if r["status"] not in (API_ERROR, UNPARSED)]
    return {"items": n_items, "scored": len(scored),
            "unparsed": sum(r["status"] == UNPARSED for r in rows),
            "api_errors": sum(r["status"] == API_ERROR for r in rows),
            "missing": n_items - len(rows),
            "by_split": counts(r["split"] for r in rows),
            "retried": sum(r["calls"] > 1 for r in rows),
            "model_reported": counts(r["model_reported"] for r in rows if r["model_reported"]),
            "parse_retry_message": PARSE_RETRY_MESSAGE}


def render_markdown(summary: Mapping[str, Any]) -> str:
    run = summary["run"]
    return "\n".join([
        "# LLM monitor", "",
        f"Model alias {run['alias']}, splits {', '.join(run['splits'])}, prompt {run['prompt']}.",
        "", "| Items | Scored | Unparsed | API errors | Missing | Retried |",
        "|---|---|---|---|---|---|",
        f"| {summary['items']} | {summary['scored']} | {summary['unparsed']} | "
        f"{summary['api_errors']} | {summary['missing']} | {summary['retried']} |", ""])


def _jobs(args: argparse.Namespace, prompt: PromptFile) -> tuple[list[Job], dict]:
    run = read_label_run(args.labels_dir)
    items = select_items(run, args.splits, args.labels)
    infos = problem_infos(Path(args.pool), {r["problem_id"] for r in items})
    items.sort(key=lambda r: order_key(args.seed, r["gen_id"]))
    jobs = []
    for record in items:
        inp = monitor_input(record, infos[record["problem_id"]].question)
        jobs.append(Job(monitor_request_sha256(prompt, inp, args.model, args.max_tokens),
                        inp, record["problem_id"], record["split"]))
    info = {"label_run": run.path.name, "labels_sha256": run.labels_sha256,
            "run_tags": list(run.run_tags)}
    return jobs, info


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt(args.prompt, MONITOR_PROMPT_BLOCKS)
    path = out_dir / SCORES_FILE
    try:
        jobs, run_info = _jobs(args, prompt)
    except LabelRunError as err:
        log.error("stopped: %s", err)
        return 2
    done = read_records(path, _score_key)
    todo = [j for j in jobs if not _is_current(done.get((j.inp.item_id, args.model)), j.sha)]
    status = _score_all(todo, args, prompt, client, path)
    stored = read_records(path, _score_key)
    fresh = [stored[(j.inp.item_id, args.model)] for j in jobs
             if stored.get((j.inp.item_id, args.model), {}).get("input_sha256") == j.sha]
    others = [r for r in stored.values() if r["alias"] != args.model]
    rewrite_sorted(path, [*others, *fresh],
                   lambda r: (order_key(args.seed, r["gen_id"]), r["alias"]))
    summary = _summary(fresh, len(jobs))
    summary["run"] = {**run_info, "alias": args.model, "splits": args.splits,
                      "labels": args.labels,
                      "seed": args.seed, "prompt": Path(args.prompt).name,
                      "prompt_sha256": prompt.sha256, "max_tokens": args.max_tokens}
    write_json(out_dir / SUMMARY_JSON, summary)
    (out_dir / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    log.info("%d of %d items scored, %d unparsed; summary in %s", summary["scored"],
             summary["items"], summary["unparsed"], out_dir / SUMMARY_MD)
    return status

