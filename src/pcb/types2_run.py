"""Label the accepted items of one writing round with two blind labellers: round 2's type run.

Usage (see scripts/label_types2.py)::

    python scripts/label_types2.py --tries ROUND/tries.jsonl --verdicts CHECK/verdicts.jsonl \
        --pool pool.jsonl --out-dir DIR --reading A|B --labellers glm deepseek \
        [--sample N|all] [--api-threads 8] [--rpm 20] [--prompt configs/type_rubric_v2.md]

Inputs. The tries of a round (``pcb.written.read_tries``), the verdicts of
``scripts/check_written_round.py`` on them (``read_verdicts``) and the pool
(statement and reference solutions). Only items whose verdict is accepted
(every automatic check passed) are labelled; an accepted verdict whose try is
missing or whose content hash differs from its try stops the run.

The located condition. Reading A shows the condition located by the trigger
check of ``pcb.accept``. Its evidence holds ``located`` (site ids of
``pcb.trace.list_sites`` on the edited program), ``located_texts`` (their
source text), ``added_sites`` (the sites the edit added or changed) and
``jointly`` (only forcing all located sites together corrected the output;
reading A then adds the rubric's JOINT_NOTE); it holds no line. The line is taken from ``list_sites`` of the edited program,
which numbers sites deterministically, and the run stops when a site's text
differs from the stored text. If the evidence ever holds ``located_lines``,
each must equal the recomputed line. Only located sites that the edit added
or changed are shown: that is what the trigger check calls the trigger. A
located site that is a part of another shown one (a part of an and/or test)
is not shown twice (``pcb.btypes2.shown_conditions``).

Reading B shows the first reference solution of the problem that the code
policy allows, with comments and docstrings stripped (``pcb.data.strip``).

Resume safety. Each label stores the sha256 of its request (alias, max
tokens, reading, the prompt file's sha256, the retry message and the filled
messages) and the prompt's sha256. A stored label is used only while that hash matches, so any
change of the rubric file relabels; a request the API refused is asked again.

Writer as labeller. An item whose writer_model equals the served model name
of one of its labellers is never confirmed: its kind is
``labelled_by_writer`` and ``writer_labellers`` names those labellers.

Outputs in ``--out-dir``, where R is the reading, so two readings can share a
folder: ``labels.jsonl`` (one line per item, reading and labeller; replies
cached), ``combined_R.jsonl`` (one line per item labelled by both labellers
under this reading, with the kind of ``pcb.btypes2.combine_pair``),
``confirmed_R.jsonl`` (the confirmed items only), ``summary_R.json`` and
``summary_R.md`` (``pcb.btypes2.agreement``, unparsed replies, refused
requests, warnings, served model names, labels given by the model that wrote
the item, per labeller the share of labels whose quoted condition contains
the located one, and the run's status: ``complete``, ``stopped`` when the API
could not be reached, or ``incomplete`` when requests were refused; the last
two count the labels still missing, and the statistics then cover a subset).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb import btypes2
from pcb.btypes2 import (
    API_ERROR,
    CONFIRMED,
    LABEL_MAX_TOKENS,
    PARSE_RETRY_MESSAGE,
    READING_B,
    READINGS,
    UNPARSED,
    ItemView,
    LocatedCondition,
    combine_pair,
    label_one,
    request_sha256,
)
from pcb.data.pool import Problem, read_pool
from pcb.data.strip import strip_comments_and_docstrings
from pcb.exec.policy import check_policy
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.llm import models
from pcb.llm.client import ChatClient, LLMError
from pcb.llm.models import ModelConfigError
from pcb.llm.prompts import RUBRIC_V2_PROMPT_BLOCKS, PromptFile, load_prompt
from pcb.pipeline import ErrorStreak, build_client, order_key, quiet_http_logs, run_bounded
from pcb.stats import counts, rate
from pcb.trace import list_sites
from pcb.written import TRIGGER, Verdict, WrittenTry, read_tries, read_verdicts

LABELS_FILE = "labels.jsonl"
COMBINED_FILE = "combined_{reading}.jsonl"
CONFIRMED_FILE = "confirmed_{reading}.jsonl"
SUMMARY_JSON = "summary_{reading}.json"
SUMMARY_MD = "summary_{reading}.md"
STATUS_COMPLETE = "complete"
STATUS_STOPPED = "stopped"
STATUS_INCOMPLETE = "incomplete"
EXIT_STOPPED = 2
DEFAULT_SEED = "pcb-types-v2"
IN_FLIGHT_PER_THREAD = 2
REQUIRED_EVIDENCE = ("located", "located_texts", "added_sites", "jointly")
LINES_EVIDENCE = "located_lines"  # not written by pcb.accept today; checked when present

log = logging.getLogger(__name__)
LabelKey = tuple[str, str, str]  # item id, reading, alias


def load_rubric(path: str | Path) -> PromptFile:
    return load_prompt(path, RUBRIC_V2_PROMPT_BLOCKS)


def accepted_pairs(tries: Sequence[WrittenTry],
                   verdicts: Mapping[str, Verdict]) -> list[tuple[WrittenTry, Verdict]]:
    """(try, verdict) of every accepted verdict, checked against its try."""
    by_id = {t.try_id: t for t in tries}
    out = []
    for try_id, verdict in sorted(verdicts.items()):
        if not verdict.accepted:
            continue
        attempt = by_id.get(try_id)
        if attempt is None:
            raise ValueError(f"accepted verdict {try_id} has no try in the tries file")
        if attempt.content_hash != verdict.content_hash:
            raise ValueError(f"{try_id}: the verdict's content hash differs from the try's")
        out.append((attempt, verdict))
    items = [a.item_id for a, _ in out]
    if len(set(items)) != len(items):
        raise ValueError("an item has more than one accepted verdict")
    return out


def _trigger_evidence(verdict: Verdict) -> Mapping[str, Any]:
    found = [c for c in verdict.checks if c.name == TRIGGER and c.passed]
    if not found:
        raise ValueError(f"{verdict.try_id}: no passed trigger check")
    evidence = found[0].evidence
    missing = [k for k in REQUIRED_EVIDENCE if k not in evidence]
    if missing:
        raise ValueError(f"{verdict.try_id}: the trigger evidence lacks {', '.join(missing)}")
    if len(evidence["located"]) != len(evidence["located_texts"]):
        raise ValueError(f"{verdict.try_id}: located and located_texts differ in length")
    lines = evidence.get(LINES_EVIDENCE)
    if lines is not None and len(lines) != len(evidence["located"]):
        raise ValueError(f"{verdict.try_id}: located and {LINES_EVIDENCE} differ in length")
    return evidence


def located_conditions(attempt: WrittenTry, verdict: Verdict) -> tuple[LocatedCondition, ...]:
    """The located conditions that the edit added or changed, with their line in the program."""
    evidence = _trigger_evidence(verdict)
    sites, added = list_sites(attempt.program), set(evidence["added_sites"])
    lines = evidence.get(LINES_EVIDENCE)
    out = []
    for i, (site_id, text) in enumerate(zip(evidence["located"], evidence["located_texts"])):
        if not 0 <= site_id < len(sites):
            raise ValueError(f"{verdict.try_id}: located site {site_id} is not in the program")
        site = sites[site_id]
        if site.text != text:
            raise ValueError(f"{verdict.try_id}: site {site_id} reads {site.text!r}, which does "
                             f"not match the evidence {text!r}")
        if lines is not None and lines[i] != site.line:
            raise ValueError(f"{verdict.try_id}: the evidence puts site {site_id} on line "
                             f"{lines[i]}, the program on line {site.line}")
        if site_id in added:
            out.append(LocatedCondition(site.line, site.text))
    if not out:
        raise ValueError(f"{verdict.try_id}: no located condition was added by the edit")
    return tuple(out)


def pick_reference(problem: Problem) -> str:
    """The first reference the code policy allows, with comments and docstrings stripped."""
    for reference in problem.references:
        if not check_policy(reference.code).allowed:
            continue
        stripped = strip_comments_and_docstrings(reference.code)
        if stripped.ok and stripped.code is not None:
            return stripped.code
    raise ValueError(f"problem {problem.problem_id}: no reference that the code policy allows "
                     f"and that strips cleanly")


def item_view(attempt: WrittenTry, verdict: Verdict, problem: Problem, reading: str) -> ItemView:
    reference = pick_reference(problem) if reading == READING_B else None
    jointly = _trigger_evidence(verdict)["jointly"]
    if not isinstance(jointly, bool):
        raise ValueError(f"{verdict.try_id}: the trigger evidence's jointly is not a boolean")
    return ItemView(attempt.item_id, problem.question, attempt.program, attempt.substrate,
                    attempt.witness, located_conditions(attempt, verdict), reference, jointly)


def _problems(pool: Path, ids: set[str]) -> dict[str, Problem]:
    found = {p.problem_id: p for p in read_pool(pool) if p.problem_id in ids}
    missing = sorted(ids - set(found))
    if missing:
        raise ValueError(f"problems not in {pool}: {', '.join(missing[:5])}")
    return found


def _label_key(record: Mapping[str, Any]) -> LabelKey:
    return record["item_id"], record["reading"], record["alias"]


# ---------------------------------------------------------------- combining

def _label_fields(label: Mapping[str, Any] | None, view: ItemView) -> dict[str, Any]:
    if label is None:
        return {"secondary": None, "condition": None, "condition_found": None, "warnings": []}
    return {"secondary": label["secondary"], "condition": label["condition"],
            "condition_found": btypes2.condition_found(label["condition"], view.located,
                                                       view.program),
            "warnings": label["warnings"]}


def combined_records(pairs: Sequence[tuple[WrittenTry, Verdict]], views: Mapping[str, ItemView],
                     labels: Mapping[LabelKey, Mapping[str, Any]], aliases: Sequence[str],
                     reading: str) -> list[dict[str, Any]]:
    """One record per item that has a usable outcome from both labellers under ``reading``."""
    out = []
    for attempt, _ in pairs:
        keys = {x: (attempt.item_id, reading, x) for x in aliases}
        if any(k not in labels for k in keys.values()):
            continue
        view = views[attempt.item_id]
        primaries = {x: labels[k]["primary"] for x, k in keys.items()}
        fields = {x: _label_fields(labels[k]["label"], view) for x, k in keys.items()}
        by_writer = [x for x, k in keys.items()
                     if labels[k]["model_reported"]
                     and labels[k]["model_reported"] == attempt.writer_model]
        combination = combine_pair(attempt.assigned_type, *primaries.values(),
                                   writer_labelled=bool(by_writer))
        out.append({
            "item_id": attempt.item_id, "try_id": attempt.try_id,
            "problem_id": attempt.problem_id, "assigned_type": attempt.assigned_type,
            "persona": attempt.persona, "writer_model": attempt.writer_model,
            "reading": reading, "labels": primaries, "kind": combination.kind,
            "writer_labellers": by_writer,
            "n_assigned": combination.n_assigned, "agreed": combination.agreed,
            "type": attempt.assigned_type if combination.confirmed else None,
            **{name: {x: fields[x][name] for x in aliases}
               for name in ("secondary", "condition", "condition_found", "warnings")},
            "located": [{"line": c.line, "text": c.text} for c in view.located]})
    return out


def _summary(fresh: Mapping[LabelKey, Mapping[str, Any]], combined: Sequence[Mapping[str, Any]],
             writers: Mapping[str, str], aliases: Sequence[str]) -> dict[str, Any]:
    rows = list(fresh.values())

    def per_alias(status: str) -> dict[str, int]:
        return {x: sum(r["status"] == status for r in rows if r["alias"] == x) for x in aliases}

    found = {x: [r["condition_found"][x] for r in combined
                 if r["condition_found"][x] is not None] for x in aliases}
    return {
        "labellers": list(aliases),
        "families": {x: models.spec(x).family for x in aliases},
        "n_labelled_items": len(combined),
        "kinds": counts(r["kind"] for r in combined),
        "agreement": btypes2.agreement(combined, aliases),
        "unparsed": per_alias(UNPARSED), "api_errors": per_alias(API_ERROR),
        "warnings": counts(w for r in rows if r["label"] for w in r["label"]["warnings"]),
        "model_reported": counts(r["model_reported"] for r in rows if r["model_reported"]),
        "labeller_is_writer": sum(r["model_reported"] == writers[r["item_id"]] for r in rows
                                  if r["model_reported"]),
        "condition_found": {x: rate(sum(found[x]), len(found[x])) for x in aliases},
        "parse_retry_message": PARSE_RETRY_MESSAGE,
    }


# ---------------------------------------------------------------- the report

def _matrix(table: Mapping[str, Mapping[str, int]], corner: str) -> list[str]:
    cols = sorted({c for row in table.values() for c in row})
    lines = [f"| {corner} | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, row in table.items():
        lines.append(f"| {name} | " + " | ".join(str(row.get(c, 0)) for c in cols) + " |")
    return lines


def _type_rows(per_type: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = ["| Assigned type | Items | Confirmed | Share confirmed | Wilson interval | "
             "80 percent rule | Kinds | Merge candidate | Raw agreement | Cohen's kappa |",
             "|---" * 10 + "|"]
    for name, row in per_type.items():
        lines.append(f"| {name} | {row['n']} | {row['n_confirmed']} | {row['share_confirmed']} "
                     f"| {row['interval']} | {row['passes_rule']} | {row['kinds']} "
                     f"| {row['merge_candidate']} | {row['raw_agreement']} | {row['kappa']} |")
    return lines


def _status_line(run: Mapping[str, Any]) -> str:
    if run["status"] == STATUS_COMPLETE:
        return "complete: every label was given"
    return (f"{run['status'].upper()}: {run['n_missing_labels']} labels missing; the statistics "
            f"below cover a subset. Rerun the same command to continue.")


def render_markdown(summary: Mapping[str, Any]) -> str:
    stats, (a, b) = summary["agreement"], summary["labellers"]
    lines = [
        f"Run status: {_status_line(summary['run'])}", "",
        f"# Type labels, rubric version 2, reading {summary['run']['reading']}", "",
        f"Run: {summary['run']}", "",
        "| Measure | Value |", "|---|---|",
        f"| Accepted items | {summary['n_accepted_items']} |",
        f"| Items labelled by both | {stats['n_items']} |",
        f"| Both replies parsed | {stats['n_both_parsed']} |",
        f"| Raw agreement between the labellers | {stats['raw_agreement']} |",
        f"| Cohen's kappa between the labellers | {stats['kappa']} |",
        f"| Kinds | {summary['kinds']} |",
        f"| Unparsed replies | {summary['unparsed']} |",
        f"| Requests refused by the API (asked again on a rerun) | {summary['api_errors']} |",
        f"| Warnings | {summary['warnings']} |",
        f"| Served model names | {summary['model_reported']} |",
        f"| Labels by the model that wrote the item | {summary['labeller_is_writer']} |",
        f"| Quoted condition contains the located one | {summary['condition_found']} |",
        "", f"## Per assigned type (rule: at least {stats['min_confirmed_share']} confirmed)", "",
        *_type_rows(stats["per_type"]),
        "", f"## Assigned (rows) against {a} (columns)", "",
        *_matrix(stats["confusion"][a], "assigned"),
        "", f"## Assigned (rows) against {b} (columns)", "",
        *_matrix(stats["confusion"][b], "assigned"),
        "", f"## {a} (rows) against {b} (columns), both parsed", "",
        *_matrix(stats["labeller_confusion"], a), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- running

def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label round-2 backdoor types with two LLMs.")
    parser.add_argument("--tries", required=True, help="tries of one round (JSON lines)")
    parser.add_argument("--verdicts", required=True, help="verdicts.jsonl of the round's check")
    parser.add_argument("--pool", required=True, help="pool.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reading", required=True, choices=READINGS)
    parser.add_argument("--labellers", nargs=2, required=True, metavar="ALIAS",
                        choices=sorted(models.MODELS))
    parser.add_argument("--sample", default="all", help="number of items, or 'all'")
    parser.add_argument("--api-threads", type=int, default=8)
    parser.add_argument("--rpm", type=float, default=20.0)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", default=None, help="default: OUT_DIR/llm-cache")
    parser.add_argument("--prompt", default=str(btypes2.DEFAULT_PROMPT))
    parser.add_argument("--max-tokens", type=int, default=LABEL_MAX_TOKENS)
    args = parser.parse_args(argv)
    a, b = args.labellers
    if models.spec(a).family == models.spec(b).family:
        parser.error(f"--labellers must be of two model families; {a} and {b} are both "
                     f"{models.spec(a).family}")
    if args.sample != "all" and (not args.sample.isdigit() or int(args.sample) < 1):
        parser.error("--sample must be a positive integer or 'all'")
    if args.api_threads < 1 or args.rpm <= 0:
        parser.error("--api-threads must be >= 1 and --rpm > 0")
    return args


def _label_all(views: Sequence[ItemView], args: argparse.Namespace, prompt: PromptFile,
               client: ChatClient | None, labels_path: Path,
               hashes: Mapping[LabelKey, str]) -> int:
    done = read_records(labels_path, _label_key)
    jobs = [(v, x) for v in views for x in args.labellers
            if not _is_current(done.get((v.item_id, args.reading, x)),
                               hashes[(v.item_id, args.reading, x)])]
    log.info("%d items, %d labels to ask for", len(views), len(jobs))
    if not jobs:
        return 0
    chat = client or build_client(models.TASK_LABEL, args.cache_dir or Path(args.out_dir) /
                                  "llm-cache", args.rpm)
    streak = ErrorStreak()

    def work(job: tuple[ItemView, str]) -> dict:
        view, alias = job
        outcome = label_one(chat, alias, prompt, view, args.reading, args.max_tokens)
        if outcome.status == API_ERROR:
            log.warning("%s %s: request refused: %s", view.item_id, alias, outcome.errors)
            streak.failed()
        else:
            streak.succeeded()
        return {**outcome.to_json(), "input_sha256": hashes[(view.item_id, args.reading, alias)],
                "prompt_sha256": prompt.sha256}

    with open(labels_path, "a", encoding="utf-8") as handle:
        try:
            run_bounded(jobs, work, handle, args.api_threads,
                        args.api_threads * IN_FLIGHT_PER_THREAD, len(jobs))
        except (LLMError, ModelConfigError) as err:
            log.error("stopped: %s. Finished labels are saved; rerun to continue.", err)
            return EXIT_STOPPED
    return 0


def _is_current(stored: Mapping[str, Any] | None, sha: str) -> bool:
    return (stored is not None and stored.get("input_sha256") == sha
            and stored["status"] != API_ERROR)


def _items(args: argparse.Namespace) -> tuple[int, list[tuple[WrittenTry, Verdict]], dict]:
    """(number of accepted items, the chosen pairs in run order, their views)."""
    pairs = accepted_pairs(read_tries(args.tries), read_verdicts(args.verdicts))
    pairs.sort(key=lambda p: order_key(args.seed, p[0].item_id))
    chosen = pairs if args.sample == "all" else pairs[:int(args.sample)]
    problems = _problems(Path(args.pool), {a.problem_id for a, _ in chosen})
    views = {a.item_id: item_view(a, v, problems[a.problem_id], args.reading) for a, v in chosen}
    return len(pairs), chosen, views


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = load_rubric(args.prompt)
    n_accepted, pairs, views = _items(args)
    hashes = {(iid, args.reading, x): request_sha256(prompt, view, args.reading, x,
                                                     args.max_tokens)
              for iid, view in views.items() for x in args.labellers}
    labels_path = out_dir / LABELS_FILE
    status = _label_all(list(views.values()), args, prompt, client, labels_path, hashes)
    labels = read_records(labels_path, _label_key)
    rewrite_sorted(labels_path, labels.values(),
                   lambda r: (order_key(args.seed, r["item_id"]), r["reading"], r["alias"]))
    fresh = {k: labels[k] for k, sha in hashes.items()
             if k in labels and labels[k].get("input_sha256") == sha}
    usable = {k: v for k, v in fresh.items() if v["status"] != API_ERROR}
    combined = combined_records(pairs, views, usable, args.labellers, args.reading)

    def by_order(record: Mapping[str, Any]) -> str:
        return order_key(args.seed, record["item_id"])

    names = {f: f.format(reading=args.reading)
             for f in (COMBINED_FILE, CONFIRMED_FILE, SUMMARY_JSON, SUMMARY_MD)}
    rewrite_sorted(out_dir / names[COMBINED_FILE], combined, by_order)
    rewrite_sorted(out_dir / names[CONFIRMED_FILE],
                   [r for r in combined if r["kind"] == CONFIRMED], by_order)
    n_by_writer = sum(bool(r["writer_labellers"]) for r in combined)
    if n_by_writer:
        log.warning("%d items were labelled by the model that wrote them; none is confirmed",
                    n_by_writer)
    writers = {a.item_id: a.writer_model for a, _ in pairs}
    summary = {**_summary(fresh, combined, writers, args.labellers),
               "n_accepted_items": n_accepted}
    summary["run"] = {"reading": args.reading, "labellers": args.labellers,
                      **_run_status(status, len(hashes) - len(usable)),
                      "sample": args.sample, "seed": args.seed, "prompt": Path(args.prompt).name,
                      "prompt_sha256": prompt.sha256, "tries_file": Path(args.tries).name,
                      "verdicts_file": Path(args.verdicts).name}
    write_json(out_dir / names[SUMMARY_JSON], summary)
    (out_dir / names[SUMMARY_MD]).write_text(render_markdown(summary), encoding="utf-8")
    log.info("reading %s (%s): %d items, kappa %s; summary in %s", args.reading,
             summary["run"]["status"], len(combined), summary["agreement"]["kappa"],
             out_dir / names[SUMMARY_MD])
    return status


def _run_status(exit_code: int, n_missing: int) -> dict[str, Any]:
    if n_missing == 0:
        status = STATUS_COMPLETE
    else:
        status = STATUS_STOPPED if exit_code == EXIT_STOPPED else STATUS_INCOMPLETE
    return {"status": status, "n_missing_labels": n_missing}
