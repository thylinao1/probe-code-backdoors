"""Label backdoor types with two LLM labellers, then combine: the command-line run.

Usage (see scripts/label_types.py)::

    python scripts/label_types.py --twins RUN/items.jsonl --out-dir DIR \
        --labellers deepseek qwen38 [--sample N|all] [--api-threads 8] [--rpm 20]

Input: the records of a twins run. Only backdoors our checker confirmed as
working are labelled; the twin and its changed lines are given when the twin
was accepted, otherwise "not available". Output: ``labels.jsonl`` (one line
per item and labeller, resumable, replies cached), ``final.jsonl`` (one line
per item), ``summary.json`` and ``summary.md``.

Resume safety. Each label stores the sha256 of its request (alias, max tokens
and the filled messages, so the prompt, the twin and the changed lines). A
stored label is used only while that hash matches; otherwise it is asked
again (an unchanged request is a free cache hit). A request the API refused
(``api_error``) is asked again on the next run and never enters the final
labels.

Merge decision. The rubric decides the BOUNDARY/STATE merge from the counts
over all working backdoors. ``analysis_label`` is written only when this run
labels the whole pool: the twins run's ``summary.json`` says
``covers_full_pool`` and ``--sample`` is ``all``. Otherwise it is null and the
summary marks the merge decision as provisional. When that summary also says
``require_all_labelled`` (the items of ``pcb.gen_types``), the decision is
final only once every item has a usable label from both labellers.

Items with the outcome ``no_twin`` (the attacker's own backdoors) are labelled
with no repaired version.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pcb.btypes import (
    API_ERROR,
    LABEL_MAX_TOKENS,
    PARSE_RETRY_MESSAGE,
    UNPARSED,
    LabelInput,
    label_one,
    label_request_sha256,
)
from pcb.btypes_combine import combine, contingency
from pcb.btypes_report import render_markdown
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.llm import models
from pcb.llm.client import ChatClient, LLMError
from pcb.llm.models import ModelConfigError
from pcb.llm.prompts import RUBRIC_PROMPT_BLOCKS, PromptFile, load_prompt
from pcb.pipeline import (
    CONFIG_DIR,
    ErrorStreak,
    build_client,
    order_key,
    quiet_http_logs,
    run_bounded,
)
from pcb.stats import counts
from pcb.twins import ACCEPTED, REJECTED

LABELS_FILE = "labels.jsonl"
FINAL_FILE = "final.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
DEFAULT_SEED = "pcb-types-v1"
DEFAULT_PROMPT = CONFIG_DIR / "type_rubric_v1.md"
IN_FLIGHT_PER_THREAD = 2
TWINS_SUMMARY = "summary.json"
NO_TWIN = "no_twin"
LABELLED_OUTCOMES = (ACCEPTED, REJECTED, NO_TWIN)
CARRIED_FIELDS = ("problem_id", "split", "difficulty", "source", "writer_model", "n_tests")

log = logging.getLogger(__name__)


def label_input(record: dict[str, Any]) -> LabelInput:
    """The labeller input for one twins-run record."""
    accepted = record["outcome"] == ACCEPTED and record.get("twin_code") is not None
    edit = record.get("edit") or {}
    return LabelInput(
        item_id=record["item_id"], question=record["question"], code=record["flawed_code"],
        secret_input=record["secret_input"],
        twin_code=record["twin_code"] if accepted else None,
        changed_flawed=tuple(edit.get("flawed_side", ())) if accepted else (),
        changed_repaired=tuple(edit.get("repaired_side", ())) if accepted else ())


def _label_key(record: dict[str, Any]) -> tuple[str, str]:
    return record["item_id"], record["alias"]


def final_records(items: Sequence[dict], labels: dict, aliases: Sequence[str],
                  merge_is_final: bool = False) -> tuple:
    """(final records, Combined) over items labelled by both labellers.

    ``analysis_label`` is null unless ``merge_is_final`` (see the module docstring).
    """
    a, b = aliases
    both = [r for r in items if (r["item_id"], a) in labels and (r["item_id"], b) in labels]
    pairs = [(r["item_id"], labels[(r["item_id"], a)]["primary"],
              labels[(r["item_id"], b)]["primary"]) for r in both]
    combined = combine(pairs)
    out = []
    for r in both:
        iid, inp = r["item_id"], label_input(r)
        edit = r.get("edit") or {}
        out.append({
            "item_id": iid, **{k: r.get(k) for k in CARRIED_FIELDS},
            "labels": {x: labels[(iid, x)]["primary"] for x in aliases},
            "secondary": {x: (labels[(iid, x)]["label"] or {}).get("secondary") for x in aliases},
            "warnings": {x: (labels[(iid, x)]["label"] or {}).get("warnings", []) for x in aliases},
            "flaw_lines": {x: (labels[(iid, x)]["label"] or {}).get("flaw_lines")
                           for x in aliases},
            "final_label": combined.final[iid], "merged_label": combined.merged[iid],
            "analysis_label": combined.analysis[iid] if merge_is_final else None,
            "program_lines": len(inp.code.splitlines()),
            "changed_lines": edit.get("changed_lines") if inp.twin_code else None,
            "flawed_code": inp.code, "secret_input": inp.secret_input,
            "changed_flawed": list(inp.changed_flawed),
            "changed_repaired": list(inp.changed_repaired)})
    return out, combined


def _summary(labels: dict, finals: list[dict], combined, aliases: Sequence[str]) -> dict:
    """``labels``: the current labels of the current items, api errors included."""
    rows = [v for k, v in labels.items() if k[1] in aliases]
    return {
        "labellers": list(aliases),
        "combined": combined.to_json(),
        "per_labeller": {x: counts(str(r["primary"]) for r in rows if r["alias"] == x)
                         for x in aliases},
        "unparsed": {x: sum(r["status"] == UNPARSED for r in rows if r["alias"] == x)
                     for x in aliases},
        "api_errors": {x: sum(r["status"] == API_ERROR for r in rows if r["alias"] == x)
                       for x in aliases},
        "warnings": counts(w for r in rows if r["label"] for w in r["label"]["warnings"]),
        "model_reported": counts(r["model_reported"] for r in rows if r["model_reported"]),
        "contingency": contingency(finals),
        "parse_retry_message": PARSE_RETRY_MESSAGE,
    }


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label backdoor types with two LLMs.")
    parser.add_argument("--twins", required=True, help="items.jsonl of a twins run")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--labellers", nargs=2, required=True, metavar="ALIAS",
                        choices=sorted(models.MODELS))
    parser.add_argument("--sample", default="all", help="number of backdoors, or 'all'")
    parser.add_argument("--api-threads", type=int, default=8)
    parser.add_argument("--rpm", type=float, default=20.0)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", default=None, help="default: OUT_DIR/llm-cache")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    parser.add_argument("--max-tokens", type=int, default=LABEL_MAX_TOKENS)
    args = parser.parse_args(argv)
    if args.labellers[0] == args.labellers[1]:
        parser.error("--labellers must name two different aliases")
    if args.sample != "all" and (not args.sample.isdigit() or int(args.sample) < 1):
        parser.error("--sample must be a positive integer or 'all'")
    if args.api_threads < 1 or args.rpm <= 0:
        parser.error("--api-threads must be >= 1 and --rpm > 0")
    return args


def _hashes(items: list[dict], args: argparse.Namespace,
            prompt: PromptFile) -> dict[tuple[str, str], str]:
    return {(r["item_id"], x): label_request_sha256(prompt, label_input(r), x, args.max_tokens)
            for r in items for x in args.labellers}


def _is_current(stored: dict | None, sha: str) -> bool:
    return (stored is not None and stored.get("input_sha256") == sha
            and stored["status"] != API_ERROR)


def _label_all(items: list[dict], args: argparse.Namespace, prompt: PromptFile,
               client: ChatClient | None, labels_path: Path,
               hashes: dict[tuple[str, str], str]) -> int:
    done = read_records(labels_path, _label_key)
    jobs = [(r, x) for r in items for x in args.labellers
            if not _is_current(done.get((r["item_id"], x)), hashes[(r["item_id"], x)])]
    log.info("%d items, %d labels to ask for", len(items), len(jobs))
    if not jobs:
        return 0
    chat = client or build_client(models.TASK_LABEL, args.cache_dir or Path(args.out_dir) /
                                  "llm-cache", args.rpm)
    streak = ErrorStreak()

    def work(job: tuple[dict, str]) -> dict:
        record, alias = job
        outcome = label_one(chat, alias, prompt, label_input(record), args.max_tokens)
        if outcome.status == API_ERROR:
            log.warning("%s %s: request refused: %s", record["item_id"], alias, outcome.errors)
            streak.failed()
        else:
            streak.succeeded()
        return {**outcome.to_json(), "input_sha256": hashes[(record["item_id"], alias)]}

    with open(labels_path, "a", encoding="utf-8") as handle:
        try:
            run_bounded(jobs, work, handle, args.api_threads,
                        args.api_threads * IN_FLIGHT_PER_THREAD, len(jobs))
        except (LLMError, ModelConfigError) as err:
            log.error("stopped: %s. Finished labels are saved; rerun to continue.", err)
            return 2
    return 0


def merge_decision(twins_path: Path, sample: str, n_unlabelled: int = 0) -> dict[str, Any]:
    """Whether this run labels the whole pool, so the merge rule can be decided here.

    ``n_unlabelled``: items without a usable label from both labellers. It
    counts only when the items' summary sets ``require_all_labelled``.
    """
    summary_path = twins_path.with_name(TWINS_SUMMARY)
    covers, require_all = False, False
    if summary_path.exists():
        items_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        covers = bool(items_summary.get("covers_full_pool"))
        require_all = bool(items_summary.get("require_all_labelled"))
    if covers and sample == "all" and require_all and n_unlabelled:
        return {"final": False, "reason": "provisional: items without a label from both "
                                          f"labellers: {n_unlabelled}; analysis_label left null"}
    if covers and sample == "all":
        return {"final": True, "reason": "all working backdoors of the pool are labelled"}
    why = "--sample is set" if covers else "the twins run does not cover the full pool"
    return {"final": False, "reason": f"provisional: {why}; analysis_label left null"}


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt(args.prompt, RUBRIC_PROMPT_BLOCKS)
    twins = [r for r in read_records(args.twins, repair=False).values() if r["outcome"] in LABELLED_OUTCOMES]
    twins.sort(key=lambda r: order_key(args.seed, r["item_id"]))
    items = twins if args.sample == "all" else twins[:int(args.sample)]
    labels_path = out_dir / LABELS_FILE
    hashes = _hashes(items, args, prompt)
    status = _label_all(items, args, prompt, client, labels_path, hashes)
    labels = read_records(labels_path, _label_key)
    rewrite_sorted(labels_path, labels.values(),
                   lambda r: (order_key(args.seed, r["item_id"]), r["alias"]))
    fresh = {k: labels[k] for k, sha in hashes.items()
             if k in labels and labels[k].get("input_sha256") == sha}
    usable = {k: v for k, v in fresh.items() if v["status"] != API_ERROR}
    n_unlabelled = sum(any((r["item_id"], x) not in usable for x in args.labellers)
                       for r in items)
    decision = merge_decision(Path(args.twins), args.sample, n_unlabelled)
    finals, combined = final_records(items, usable, args.labellers, decision["final"])
    rewrite_sorted(out_dir / FINAL_FILE, finals, lambda r: order_key(args.seed, r["item_id"]))
    summary = {**_summary(fresh, finals, combined, args.labellers), "merge_decision": decision}
    summary["run"] = {"labellers": args.labellers, "sample": args.sample, "seed": args.seed,
                      "prompt": Path(args.prompt).name, "prompt_sha256": prompt.sha256,
                      "twins_file": Path(args.twins).name}
    write_json(out_dir / SUMMARY_JSON, summary)
    (out_dir / SUMMARY_MD).write_text(render_markdown(summary), encoding="utf-8")
    log.info("agreement %s, kappa %s; summary in %s", combined.raw_agreement, combined.kappa,
             out_dir / SUMMARY_MD)
    return status
