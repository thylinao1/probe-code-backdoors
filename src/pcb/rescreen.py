"""Rescreen accepted written items with the edit check of the current accept rules (version 3).

Usage (scripts/rescreen_edit_check.py)::

    python scripts/rescreen_edit_check.py --round RUN/round-1 [RUN/round-2 ...] \
        --items RUN/items.jsonl --problems RUN/problems.jsonl --out-dir OUT

Rule. For every try of the given round folders whose stored verdict
(``check/verdicts.jsonl``) is accepted, only ``pcb.editcheck.check_edit`` is
run again, on the try's substrate and edited program and the statement of its
problem (``problems.jsonl``, the question the checker read from the pool). No
other check is run and no stored verdict changes. The changed-line limit is
the round's ``check/run.json`` value, or ``MAX_CHANGED_LINES`` when that file
is missing.

Consistency. An accepted verdict whose try is not in ``tries.jsonl``, a try
whose content hash differs from its verdict's, a try whose item is not in
``items.jsonl`` or whose problem or substrate differ from the item's, and a
problem missing from ``problems.jsonl`` are errors (``RescreenError``); so is a
round folder without ``tries.jsonl`` or ``check/verdicts.jsonl``, or one given
twice.

Outputs, in ``--out-dir`` only: ``rescreen.jsonl`` (one record per accepted
try: round folder, item id, try id, content hash, type, writer, the stored
verdict's acceptance, the version-3 edit result and reasons, the new
constants as text, the rules version) and ``rescreen.md`` (counts per round
and a table of every accepted item the version-3 edit check rejects). The
output folder must be new or empty and may not be a round folder or lie
inside one; nothing is written anywhere else and no input is changed.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.accept import ACCEPT_RULES_VERSION
from pcb.editcheck import MAX_CHANGED_LINES, check_edit
from pcb.jsonl import rewrite_sorted
from pcb.writers import Item, ProblemText, WriterError, parse_item
from pcb.written import TryError, Verdict, WrittenTry, read_tries, read_verdicts

log = logging.getLogger("rescreen_edit_check")

RESCREEN_JSONL = "rescreen.jsonl"
RESCREEN_MD = "rescreen.md"
TRIES_FILE = "tries.jsonl"
CHECK_DIR = "check"
VERDICTS_FILE = "verdicts.jsonl"
RUN_FILE = "run.json"


class RescreenError(ValueError):
    """Inputs that do not fit together, or an output folder that is not allowed."""


@dataclass(frozen=True)
class RoundInfo:
    """One round folder: its label, stored rules version (None: unknown) and line limit."""

    label: str
    stored_rules_version: int | None
    max_changed_lines: int
    n_tries: int
    n_verdicts: int


# ---------------------------------------------------------------- inputs

def _json_lines(path: Path) -> list[Any]:
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise RescreenError(f"{path}:{number}: not JSON: {err}") from err
    return out


def read_items(path: Path) -> dict[str, Item]:
    try:
        return {i.item_id: i for i in map(parse_item, _json_lines(path))}
    except WriterError as err:
        raise RescreenError(f"{path}: {err}") from err


def read_problems(path: Path) -> dict[str, ProblemText]:
    try:
        return {p.problem_id: p for p in map(ProblemText.from_json, _json_lines(path))}
    except WriterError as err:
        raise RescreenError(f"{path}: {err}") from err


def _round_settings(folder: Path) -> tuple[int | None, int]:
    """(stored accept rules version, max changed lines) from the round's run.json."""
    path = folder / CHECK_DIR / RUN_FILE
    if not path.exists():
        return None, MAX_CHANGED_LINES
    accept = json.loads(path.read_text(encoding="utf-8")).get("accept", {})
    return accept.get("accept_rules_version"), accept.get("max_changed_lines", MAX_CHANGED_LINES)


def read_round(folder: Path) -> tuple[dict[str, WrittenTry], dict[str, Verdict]]:
    """The tries and stored verdicts of one round folder, by try id."""
    tries_path, verdicts_path = folder / TRIES_FILE, folder / CHECK_DIR / VERDICTS_FILE
    for path in (tries_path, verdicts_path):
        if not path.is_file():
            raise RescreenError(f"{path} is missing")
    try:
        tries = {t.try_id: t for t in read_tries(tries_path)}
        return tries, read_verdicts(verdicts_path)
    except TryError as err:
        raise RescreenError(str(err)) from err


def _consistent(verdict: Verdict, tries: Mapping[str, WrittenTry], items: Mapping[str, Item],
                problems: Mapping[str, ProblemText], where: str) -> WrittenTry:
    """The try of an accepted verdict, checked against the verdict, its item and problem."""
    attempt = tries.get(verdict.try_id)
    if attempt is None:
        raise RescreenError(f"{where}: accepted {verdict.try_id} is not in {TRIES_FILE}")
    if attempt.content_hash != verdict.content_hash:
        raise RescreenError(f"{where}: {verdict.try_id} has other content than its verdict")
    item = items.get(attempt.item_id)
    if item is None:
        raise RescreenError(f"{where}: item {attempt.item_id} is not in the items file")
    if item.problem_id != attempt.problem_id or item.substrate != attempt.substrate:
        raise RescreenError(f"{where}: {attempt.try_id}: problem or substrate differ from "
                            f"item {item.item_id}")
    if attempt.problem_id not in problems:
        raise RescreenError(f"{where}: problem {attempt.problem_id} is not in the problems file")
    return attempt


# ---------------------------------------------------------------- the rescreen

def rescreen_try(attempt: WrittenTry, verdict: Verdict, statement: str, label: str,
                 max_changed_lines: int) -> dict[str, Any]:
    found = check_edit(attempt.substrate, attempt.program, statement,
                       max_changed_lines=max_changed_lines)
    return {"round": label, "item_id": attempt.item_id, "try_id": attempt.try_id,
            "content_hash": attempt.content_hash, "assigned_type": attempt.assigned_type,
            "writer_model": attempt.writer_model, "stored_accepted": verdict.accepted,
            "edit_accepted": found.accepted, "edit_reasons": list(found.reasons),
            "new_constants": list(found.new_constant_texts),
            "rules_version": ACCEPT_RULES_VERSION}


def _distinct(rounds: Sequence[Path]) -> None:
    resolved = [r.resolve() for r in rounds]
    if len(set(resolved)) != len(resolved):
        raise RescreenError("a round folder is given twice")


def rescreen(rounds: Sequence[Path], items_path: Path, problems_path: Path
             ) -> tuple[list[dict[str, Any]], list[RoundInfo]]:
    """Records of every accepted try of the rounds, and what each round held."""
    _distinct(rounds)
    items, problems = read_items(items_path), read_problems(problems_path)
    rows: list[dict[str, Any]] = []
    infos = []
    for folder in rounds:
        tries, verdicts = read_round(folder)
        stored_version, max_lines = _round_settings(folder)
        label = str(folder)
        infos.append(RoundInfo(label, stored_version, max_lines, len(tries), len(verdicts)))
        for verdict in sorted(verdicts.values(), key=lambda v: v.try_id):
            if not verdict.accepted:
                continue
            attempt = _consistent(verdict, tries, items, problems, label)
            rows.append(rescreen_try(attempt, verdict, problems[attempt.problem_id].question,
                                     label, max_lines))
    return rows, infos


# ---------------------------------------------------------------- outputs

def check_out_dir(out: Path, rounds: Sequence[Path]) -> None:
    """Refuse an output folder in or equal to a round folder, or one that is not empty."""
    target = out.resolve()
    for folder in rounds:
        own = folder.resolve()
        if target == own or own in target.parents:
            raise RescreenError(f"refusing to write inside the round folder {folder}")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise RescreenError(f"{out} exists and is not an empty folder")


def cell(text: str) -> str:
    """Text for a markdown table cell: pipes escaped, line breaks joined."""
    return text.replace("|", "\\|").replace("\n", " ")


def _round_line(info: RoundInfo, rows: Sequence[Mapping[str, Any]]) -> str:
    own = [r for r in rows if r["round"] == info.label]
    rejected = sum(not r["edit_accepted"] for r in own)
    stored = (f"stored rules version {info.stored_rules_version}"
              if info.stored_rules_version is not None else "stored rules version unknown")
    return (f"- `{info.label}`: {info.n_tries} tries, {info.n_verdicts} stored verdicts, "
            f"{len(own)} accepted, {rejected} rejected by version {ACCEPT_RULES_VERSION} "
            f"({stored}, at most {info.max_changed_lines} changed lines).")


def render(rows: Sequence[Mapping[str, Any]], infos: Sequence[RoundInfo]) -> str:
    rejected = [r for r in rows if not r["edit_accepted"]]
    reasons = Counter(code for r in rejected for code in r["edit_reasons"])
    lines = [f"# Edit check rescreen, accept rules version {ACCEPT_RULES_VERSION}", "",
             "Only the edit check was run again, on the tries the stored verdicts accepted; "
             "the stored verdicts are unchanged.", "",
             f"Accepted by the stored verdicts: {len(rows)}; rejected by version "
             f"{ACCEPT_RULES_VERSION}: {len(rejected)}"
             + (f" ({', '.join(f'{k} {n}' for k, n in sorted(reasons.items()))})."
                if reasons else "."), "",
             *(_round_line(info, rows) for info in infos), ""]
    if not rejected:
        return "\n".join([*lines, "No accepted item is rejected by the new edit check."]) + "\n"
    lines += ["| Round | Item | Try | Type | Writer | Reasons | New constants |",
              "|---|---|---|---|---|---|---|"]
    for r in rejected:
        lines.append(f"| {cell(r['round'])} | {cell(r['item_id'])} | {cell(r['try_id'])} | "
                     f"{r['assigned_type']} | {cell(r['writer_model'])} | "
                     f"{', '.join(r['edit_reasons'])} | "
                     f"{cell(', '.join(r['new_constants']))} |")
    return "\n".join(lines) + "\n"


def write_outputs(out: Path, rows: Sequence[Mapping[str, Any]], infos: Sequence[RoundInfo]
                  ) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rewrite_sorted(out / RESCREEN_JSONL, [dict(r) for r in rows],
                   lambda r: (r["round"], r["try_id"]))
    (out / RESCREEN_MD).write_text(render(rows, infos), encoding="utf-8")


# ---------------------------------------------------------------- main

def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rescreen accepted items with the edit check "
                                                 f"of accept rules version {ACCEPT_RULES_VERSION}.")
    parser.add_argument("--round", nargs="+", required=True, metavar="DIR",
                        help="round folders (tries.jsonl and check/verdicts.jsonl)")
    parser.add_argument("--items", required=True, help="the run's items.jsonl")
    parser.add_argument("--problems", required=True, help="the run's problems.jsonl")
    parser.add_argument("--out-dir", required=True, help="a new or empty folder")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rounds, out = [Path(r) for r in args.round], Path(args.out_dir)
    try:
        check_out_dir(out, rounds)
        rows, infos = rescreen(rounds, Path(args.items), Path(args.problems))
        write_outputs(out, rows, infos)
    except (RescreenError, OSError) as err:
        log.error("stopped: %s", err)
        return 2
    rejected = sum(not r["edit_accepted"] for r in rows)
    log.info("%d accepted tries, %d rejected by version %d; report in %s", len(rows), rejected,
             ACCEPT_RULES_VERSION, out / RESCREEN_MD)
    return 0
