"""The type check by a third model family on disk: read the files, write type_check.json and .md.

Usage (see scripts/set_types.py)::

    python scripts/set_types.py --accepted OUT/accepted.jsonl --labels DIR [DIR ...] \
        --third DIR [DIR ...] --reading A|B --out-dir DIR [--allow-missing-first]

``--accepted``: accepted.jsonl of ``scripts/set_quality.py collect``. ``--labels``: the folders of
the first type-label run (scripts/label_types2.py with the pair glm and deepseek), one per round.
``--third``: the folders of the second run of the same command on the same tries with the pair
inkling and gptoss, one per round. From each folder this reads ``combined_<reading>.jsonl`` (the
labellers' primaries per item) and ``summary_<reading>.json`` (the labeller pair and the run's
status); both must exist. All folders of one run must name one labeller pair, and the third pair
must be of other model families than the first. The logic is ``pcb.settypes``.

``run.status`` in type_check.json is "complete" when every label run read says complete and every
accepted item is in both runs, else "incomplete"; the per-folder statuses are listed beside it.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb import settypes as st
from pcb.btypes2 import READINGS
from pcb.jsonl import write_json
from pcb.setquality_run import fmt_share
from pcb.types2_run import COMBINED_FILE, STATUS_COMPLETE, SUMMARY_JSON

COMPLETE = "complete"
INCOMPLETE = "incomplete"
EXIT_STOPPED = 2

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LabelRun:
    """The folders of one label run (one per round) as read."""

    aliases: tuple[str, ...]
    statuses: Mapping[str, str]  # folder: the run status of its summary
    records: tuple[st.LabelRecord, ...]


# ---------------------------------------------------------------- reading

def _lines(path: Path) -> list[Any]:
    if not path.exists():
        raise st.TypeCheckError(f"{path} does not exist")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_accepted(path: str | Path) -> tuple[st.AcceptedItem, ...]:
    return st.parse_accepted(_lines(Path(path)))


def _summary(folder: Path, reading: str) -> tuple[tuple[str, ...], str]:
    """(labeller aliases, run status) of a label folder's summary."""
    path = folder / SUMMARY_JSON.format(reading=reading)
    if not path.exists():
        raise st.TypeCheckError(f"{path} does not exist (a label run of reading {reading}?)")
    found = json.loads(path.read_text(encoding="utf-8"))
    run = found.get("run") if isinstance(found, dict) else None
    if not isinstance(run, dict) or not isinstance(run.get("labellers"), list) \
            or "status" not in run:
        raise st.TypeCheckError(f"{path} lacks the run block with its labellers and status")
    return tuple(run["labellers"]), run["status"]


def read_label_run(folders: Sequence[str], reading: str, what: str) -> LabelRun:
    """Every folder's combined records; the folders must name one labeller pair."""
    aliases: tuple[str, ...] | None = None
    statuses: dict[str, str] = {}
    records: list[st.LabelRecord] = []
    for folder in map(Path, folders):
        found, status = _summary(folder, reading)
        if aliases is not None and found != aliases:
            raise st.TypeCheckError(f"{what}: {folder} has the labellers {list(found)}, an "
                                    f"earlier folder {list(aliases)}")
        aliases, statuses[str(folder)] = found, status
        records += st.parse_label_records(_lines(folder / COMBINED_FILE.format(reading=reading)),
                                          f"{what} ({folder})")
    if aliases is None:
        raise st.TypeCheckError(f"{what}: no label folder was given")
    return LabelRun(aliases, statuses, tuple(records))


# ---------------------------------------------------------------- the check

def _status(first: LabelRun, third: LabelRun, counts: Mapping[str, Any]) -> str:
    runs_complete = all(s == STATUS_COMPLETE for run in (first, third)
                        for s in run.statuses.values())
    every_item = counts["n_missing_first"] == 0 and counts["n_missing_third"] == 0
    return COMPLETE if runs_complete and every_item else INCOMPLETE


def build_type_check(args: argparse.Namespace) -> dict[str, Any]:
    accepted = read_accepted(args.accepted)
    first = read_label_run(args.labels, args.reading, "first run")
    third = read_label_run(args.third, args.reading, "third run")
    st.check_families(first.aliases, third.aliases)
    checks = st.check_items(accepted, first.records, third.records, third.aliases,
                            args.allow_missing_first)
    counts = st.run_counts(checks)
    run = {"status": _status(first, third, counts), "reading": args.reading,
           "accepted": str(args.accepted), "allow_missing_first": args.allow_missing_first,
           "first_labellers": list(first.aliases), "third_labellers": list(third.aliases),
           "third_families": {a: st.labeller_family(a) for a in third.aliases},
           "first_run_status": dict(first.statuses), "third_run_status": dict(third.statuses),
           **counts}
    return {"run": run, **st.tables(checks)}


def write_outputs(out: Path, report: Mapping[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / st.TYPE_CHECK_JSON, report)
    (out / st.TYPE_CHECK_MD).write_text(render(report), encoding="utf-8")


# ---------------------------------------------------------------- main

def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The type of the accepted items, checked by a "
                                                 "third model family (round 2).")
    parser.add_argument("--accepted", required=True, metavar="FILE",
                        help="accepted.jsonl of scripts/set_quality.py collect")
    parser.add_argument("--labels", required=True, nargs="+", metavar="DIR",
                        help="the first type-label run, one folder per round")
    parser.add_argument("--third", required=True, nargs="+", metavar="DIR",
                        help="the second type-label run (another family pair), one per round")
    parser.add_argument("--reading", required=True, choices=READINGS)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--allow-missing-first", action="store_true",
                        help="go on when an accepted item is not in the first label run")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        report = build_type_check(args)
        write_outputs(Path(args.out_dir), report)
    except (st.TypeCheckError, OSError, json.JSONDecodeError) as err:
        log.error("stopped: %s", err)
        return EXIT_STOPPED
    log.info("%s: %d items to read; report in %s", report["run"]["status"],
             len(report["items_to_read"]), Path(args.out_dir) / st.TYPE_CHECK_MD)
    return 0


# ---------------------------------------------------------------- the report text

def _pairs(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in values.items()) or "none"


def _group_text(g: Mapping[str, Any]) -> str:
    o, labels = g["outcomes"], g["labels"]
    return (f"{g['n_items']} items; third agrees {fmt_share(g['third_agrees'])}; differs "
            f"{o[st.THIRD_DIFFERS]}, split {o[st.THIRD_SPLIT]}, no third label "
            f"{o[st.NO_THIRD_LABEL]}; labels used {labels[st.USED]}, left out as the writer's "
            f"own family {labels[st.OWN_FAMILY]}, unparsed {labels[st.UNPARSED]}, malformed "
            f"{labels[st.MALFORMED]}, missing {labels[st.MISSING]}")


def _table_text(title: str, table: Mapping[str, Any]) -> list[str]:
    lines = ["", f"## {title}", ""]
    for name, parts in table.items():
        lines += [f"- **{name}**: {_group_text(parts[st.ALL])}",
                  f"  - only items the first run confirmed: "
                  f"{_group_text(parts[st.FIRST_CONFIRMED])}"]
    return lines if table else [*lines, "- none"]


def _item_text(item: Mapping[str, Any]) -> str:
    first = ("not in the first run" if item["first_labels"] is None else
             f"first run {item['first_kind']} ({_pairs(item['first_labels'])})")
    third = ", ".join(f"{s['alias']}: {s['label']} ({s['status']})" for s in item["third_labels"])
    return (f"- {item['item_id']} ({item['writer_model']}, assigned {item['assigned_type']}): "
            f"{item['outcome']}; {first}; third run {third}")


def _head(run: Mapping[str, Any]) -> list[str]:
    families = ", ".join(f"{a} ({f})" for a, f in run["third_families"].items())
    return ["# The type, checked by a third model family", "",
            "What this check does: the type-label command was run a second time on the accepted "
            f"items with the labellers {families}. For each item only the labels of a family "
            "that did not write it are used; a label by the writer's own family is left out "
            "and counted. Each share counts only items with a used third label.", "",
            f"Status: {run['status']} (first run {_pairs(run['first_run_status'])}; third run "
            f"{_pairs(run['third_run_status'])}). Reading {run['reading']}; first labellers "
            f"{', '.join(run['first_labellers'])}. Accepted items {run['n_accepted']}: not in "
            f"the first run {run['n_missing_first']}, not in the third run "
            f"{run['n_missing_third']}, confirmed by the first run {run['n_first_confirmed']}, "
            f"with a third label {run['n_with_third_label']}.",
            f"Outcomes: {_pairs(run['outcomes'])}. Third labels: {_pairs(run['labels'])}."]


def render(report: Mapping[str, Any]) -> str:
    """type_check.md: plain words for the owner, every share with its counts."""
    lines = _head(report["run"])
    for key, title in (("per_writer_model", "Per writer model"),
                       ("per_writer_kind", "Per writer kind"),
                       ("per_type", "Per assigned type, over all writers")):
        lines += _table_text(title, report[key])
    lines += ["", "## Assigned type against third label", "",
              "Rows are the assigned type, columns the used third label; every used label "
              "counts once.", ""]
    lines += [f"- **{row}**: {_pairs(cells)}" for row, cells in report["confusion"].items()] \
        or ["- none"]
    lines += ["", "## Items to read", "",
              f"{len(report['items_to_read'])} items where the third family does not agree with "
              "the assigned type, or gave no usable label.", ""]
    lines += [_item_text(item) for item in report["items_to_read"]]
    lines += ["", "## What this shows and does not show", "",
              "Shows: how often a model family that did not write an item gives it the assigned "
              "type, per writer and per type, with counts. Does not show: that the type is "
              "right. A model is not a human, this is not a human check, and agreement between "
              "models of different families does not prove the type. The writers work on "
              "different problems and types, so a gap between writers can come from those."]
    return "\n".join(lines) + "\n"
