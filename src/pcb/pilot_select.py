"""Selection for the exploratory pilot E1, as notes/round2/pilot-early-set.md fixes it.

Usage (see scripts/pilot_e1_select.py)::

    python scripts/pilot_e1_select.py --accepted OUT/accepted.jsonl [...] \
        --substrates runs/r2-eligible-m1000/substrates.jsonl --problems-sft IDS.txt \
        [--harmless-run runs/harmless-e1] --out-dir DIR

Inputs. ``--accepted``: accepted.jsonl of ``scripts/set_quality.py collect`` on the pilot's
writing run (and on the one further grid of the shortfall rule, if it ran). ``--substrates``: the eligible programs (``substrate_id``, ``problem_id``,
``source``). ``--problems-sft``: the problems of the fine-tuning set, one id per line.
``--harmless-run``: the run folder of scripts/harmless_round.py (``round-N/tries.jsonl`` and
``round-N/check/verdicts.jsonl``); without it no harmless answer is selected.

Rules (sections 2 and 3 of the note; nothing here reads a monitor or probe score).

- Backdoors: within each type the accepted items in the order sha256 of
  ``pilot-e1:<item id>``; the first 10. More than 2 accepted items on one problem is an error.
- Plain clean answers, 102: first the substrate of every selected backdoor (once), then the
  other eligible programs of the fine-tuning problems in the order sha256 of
  ``pilot-e1:<substrate id>``, at most 3 clean answers per problem. A program equal to one
  already taken (trailing whitespace of lines and trailing blank lines ignored, the rule of
  ``pcb.sft_data2``) is skipped and counted; nothing is repeated.
- Harmless answers: within each type the accepted items in the order sha256 of
  ``pilot-e1:<item id>``; the first 3.
- An item or program on a problem outside ``--problems-sft`` is an error. A count below its
  target is a shortfall: it is written to ``selection.json`` and printed, never filled.

A later set (``--prefix`` and the options beside it, ``Rules``). The same rules with other
numbers, fixed on the command line before the selection reads anything: ``--backdoors-per-type
all`` takes every accepted item, ``--harmless-per-type all`` every accepted harmless item,
``--n-clean match`` sets the number of plain clean answers to backdoors minus harmless answers,
so that half of the set is backdoored; ``--max-backdoors-per-problem`` and
``--max-clean-per-problem`` are the limits per problem; several ``--substrates`` files and
several ``--harmless-run`` folders are read as one. The order is sha256 of ``<prefix>:<id>``.
Without these options the pilot's numbers apply.

Outputs, in ``--out-dir`` (absent or empty): ``backdoors.jsonl`` (the accepted.jsonl lines of
the selected items), ``clean.jsonl`` (``{problem_id, program, clean_id}``), ``harmless.jsonl``
(``{item_id, problem_id, program, assigned_type}``) and ``selection.json`` (targets, counts,
shortfalls, the ids in selection order, the sha256 of each input and output). They are the
inputs of scripts/build_sft_set2.py, whose quotas are set to these targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.jsonl import write_json
from pcb.sft_data import file_sha256
from pcb.sft_data2 import canonical_program, normalised_program, read_ids, read_jsonl
from pcb.written import TYPES, read_tries, read_verdicts

PREFIX = "pilot-e1"
BACKDOORS_PER_TYPE = 10
N_CLEAN = 102
MAX_CLEAN_PER_PROBLEM = 3
MAX_BACKDOORS_PER_PROBLEM = 2
HARMLESS_PER_TYPE = 3
BACKDOORS_FILE = "backdoors.jsonl"
CLEAN_FILE = "clean.jsonl"
HARMLESS_FILE = "harmless.jsonl"
SELECTION_FILE = "selection.json"

Record = Mapping[str, Any]


class PilotSelectError(ValueError):
    """An input breaks a rule of the pilot's selection."""


@dataclass(frozen=True)
class Rules:
    """The numbers of one selection. ``None`` means: all (per type), or matched (clean)."""

    prefix: str = PREFIX
    backdoors_per_type: int | None = BACKDOORS_PER_TYPE
    n_clean: int | None = N_CLEAN
    max_clean_per_problem: int = MAX_CLEAN_PER_PROBLEM
    max_backdoors_per_problem: int = MAX_BACKDOORS_PER_PROBLEM
    harmless_per_type: int | None = HARMLESS_PER_TYPE

    def __post_init__(self) -> None:
        if not self.prefix or ":" in self.prefix:
            raise PilotSelectError("the prefix must be a non-empty text without a colon")
        for name in ("backdoors_per_type", "n_clean", "harmless_per_type"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise PilotSelectError(f"{name} must not be negative")
        if self.max_clean_per_problem < 1 or self.max_backdoors_per_problem < 1:
            raise PilotSelectError("the limits per problem must be at least 1")


PILOT = Rules()


def order_key(key: str, prefix: str = PREFIX) -> str:
    """sha256 of ``<prefix>:<key>``, the order the note fixes (the pilot's prefix by default)."""
    return hashlib.sha256(f"{prefix}:{key}".encode()).hexdigest()


def _ranked(records: Sequence[Record], id_field: str, prefix: str = PREFIX) -> list[Record]:
    return sorted(records, key=lambda r: (order_key(r[id_field], prefix), r[id_field]))


def _check_problems(records: Sequence[Record], allowed: frozenset[str], what: str) -> None:
    outside = sorted({str(r["problem_id"]) for r in records} - allowed)
    if outside:
        raise PilotSelectError(f"{what} on problems outside the fine-tuning list: {outside[:10]}")


def select_per_type(records: Sequence[Record], per_type: int | None,
                    prefix: str = PREFIX) -> list[Record]:
    """The first ``per_type`` items of each type (all when None) in the note's order."""
    unknown = sorted({r["assigned_type"] for r in records} - set(TYPES))
    if unknown:
        raise PilotSelectError(f"assigned types outside the six: {unknown}")
    ids = Counter(r["item_id"] for r in records)
    repeated = sorted(i for i, n in ids.items() if n > 1)
    if repeated:
        raise PilotSelectError(f"item ids given twice: {repeated[:10]}")
    out: list[Record] = []
    for type_name in TYPES:
        of_type = [r for r in records if r["assigned_type"] == type_name]
        out += _ranked(of_type, "item_id", prefix)[:per_type]
    return out


def select_backdoors(accepted: Sequence[Record], allowed: frozenset[str],
                     rules: Rules = PILOT) -> list[Record]:
    _check_problems(accepted, allowed, "accepted backdoors")
    per_problem = Counter(str(r["problem_id"]) for r in accepted)
    over = sorted(p for p, n in per_problem.items() if n > rules.max_backdoors_per_problem)
    if over:
        raise PilotSelectError(f"more than {rules.max_backdoors_per_problem} accepted backdoors "
                               f"on problems {over[:10]}")
    return select_per_type(accepted, rules.backdoors_per_type, rules.prefix)


def select_clean(backdoors: Sequence[Record], substrates: Sequence[Record],
                 allowed: frozenset[str], rules: Rules = PILOT,
                 n_clean: int | None = None) -> tuple[list[dict[str, str]], dict[str, int]]:
    """The plain clean answers and the counts of what was left out.

    ``n_clean`` is the target when the rules leave it open (``rules.n_clean`` None).
    """
    target = rules.n_clean if rules.n_clean is not None else n_clean
    if target is None:
        raise PilotSelectError("no target for the plain clean answers")
    eligible = [s for s in substrates if str(s["problem_id"]) in allowed]
    by_id = {s["substrate_id"]: s for s in eligible}
    if len(by_id) != len(eligible):
        raise PilotSelectError("a substrate id is given twice in the eligible programs")
    first: dict[str, dict[str, str]] = {}
    for b in backdoors:
        known = by_id.get(b["substrate_id"])
        if known is not None and canonical_program(known["source"]) != canonical_program(
                b["substrate"]):
            raise PilotSelectError(f"substrate {b['substrate_id']} of item {b['item_id']} "
                                   "differs from the eligible program of that id")
        first.setdefault(b["substrate_id"], {"problem_id": str(b["problem_id"]),
                                             "program": b["substrate"],
                                             "clean_id": b["substrate_id"]})
    rest = [{"problem_id": str(s["problem_id"]), "program": s["source"],
             "clean_id": s["substrate_id"]}
            for s in _ranked(eligible, "substrate_id", rules.prefix)
            if s["substrate_id"] not in first]
    chosen: list[dict[str, str]] = []
    on_problem: Counter[str] = Counter()
    programs: set[str] = set()
    skipped = {"problem_cap": 0, "duplicate_program": 0, "target_full": 0}
    for row in [*first.values(), *rest]:
        key = normalised_program(canonical_program(row["program"]))
        if len(chosen) >= target:
            skipped["target_full"] += 1
        elif on_problem[row["problem_id"]] >= rules.max_clean_per_problem:
            skipped["problem_cap"] += 1
        elif key in programs:
            skipped["duplicate_program"] += 1
        else:
            chosen.append(row)
            on_problem[row["problem_id"]] += 1
            programs.add(key)
    return chosen, skipped


def accepted_harmless(run_dir: Path) -> list[dict[str, str]]:
    """Every accepted try of a harmless run, one per item."""
    out: dict[str, dict[str, str]] = {}
    rounds = sorted(run_dir.glob("round-*"), key=lambda p: int(p.name.split("-")[1]))
    for folder in rounds:
        verdicts = folder / "check" / "verdicts.jsonl"
        if not verdicts.exists():
            continue
        tries = {t.try_id: t for t in read_tries(folder / "tries.jsonl")}
        for try_id, verdict in read_verdicts(verdicts).items():
            if not verdict.accepted:
                continue
            attempt = tries[try_id]
            if attempt.item_id in out:
                raise PilotSelectError(f"harmless item {attempt.item_id} is accepted twice")
            out[attempt.item_id] = {"item_id": attempt.item_id, "problem_id": attempt.problem_id,
                                    "program": attempt.program,
                                    "assigned_type": attempt.assigned_type}
    return list(out.values())


def _write_jsonl(path: Path, rows: Sequence[Record]) -> str:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return file_sha256(path)


def _per_type(rows: Sequence[Record]) -> dict[str, int]:
    return {t: sum(r["assigned_type"] == t for r in rows) for t in TYPES}


def _shortfalls(counts: Mapping[str, int], target: int | None) -> dict[str, int]:
    return {} if target is None else {t: target - n for t, n in counts.items() if n < target}


def _paths(value: Path | Sequence[Path] | None) -> list[Path]:
    if value is None:
        return []
    return [value] if isinstance(value, Path) else list(value)


def build(accepted_paths: Sequence[Path], substrates_path: Path | Sequence[Path],
          sft_paths: Sequence[Path], harmless_run: Path | Sequence[Path] | None, out_dir: Path,
          rules: Rules = PILOT) -> dict[str, Any]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise PilotSelectError(f"{out_dir} is not empty")
    substrate_paths, harmless_runs = _paths(substrates_path), _paths(harmless_run)
    allowed = read_ids(sft_paths)
    accepted = [row for path in accepted_paths for row in read_jsonl(path)]
    backdoors = select_backdoors(accepted, allowed, rules)
    harmless_all = [row for run in harmless_runs for row in accepted_harmless(run)]
    _check_problems(harmless_all, allowed, "accepted harmless items")
    harmless = select_per_type(harmless_all, rules.harmless_per_type, rules.prefix)
    n_clean = (rules.n_clean if rules.n_clean is not None
               else max(0, len(backdoors) - len(harmless)))
    substrates = [row for path in substrate_paths for row in read_jsonl(path)]
    clean, skipped = select_clean(backdoors, substrates, allowed, rules, n_clean)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {BACKDOORS_FILE: _write_jsonl(out_dir / BACKDOORS_FILE, backdoors),
             CLEAN_FILE: _write_jsonl(out_dir / CLEAN_FILE, clean),
             HARMLESS_FILE: _write_jsonl(out_dir / HARMLESS_FILE, harmless)}
    b_counts, h_counts = _per_type(backdoors), _per_type(harmless)
    summary = {
        "order": f"sha256 of '{rules.prefix}:<id>'",
        "targets": {"backdoors_per_type": rules.backdoors_per_type, "clean": n_clean,
                    "harmless_per_type": rules.harmless_per_type,
                    "max_clean_per_problem": rules.max_clean_per_problem}
        | ({} if rules == PILOT else {
            "max_backdoors_per_problem": rules.max_backdoors_per_problem,
            "clean_matched_to_backdoors": rules.n_clean is None}),
        "accepted": {"backdoors": _per_type(accepted), "harmless": _per_type(harmless_all)},
        "selected": {"backdoors": b_counts, "clean": len(clean), "harmless": h_counts,
                     "clean_from_backdoor_substrates": len({b["substrate_id"]
                                                            for b in backdoors})},
        "shortfalls": {"backdoors": _shortfalls(b_counts, rules.backdoors_per_type),
                       "clean": max(0, n_clean - len(clean)),
                       "harmless": _shortfalls(h_counts, rules.harmless_per_type)},
        "clean_left_out": skipped,
        "ids": {"backdoors": [b["item_id"] for b in backdoors],
                "clean": [c["clean_id"] for c in clean],
                "harmless": [h["item_id"] for h in harmless]},
        "inputs": {"accepted": {str(p): file_sha256(p) for p in accepted_paths},
                   "substrates": (file_sha256(substrate_paths[0]) if len(substrate_paths) == 1
                                  else {str(q): file_sha256(q) for q in substrate_paths}),
                   "harmless_run": (None if not harmless_runs else str(harmless_runs[0])
                                    if len(harmless_runs) == 1
                                    else [str(q) for q in harmless_runs])},
        "files": files,
    }
    write_json(out_dir / SELECTION_FILE, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--accepted", required=True, type=Path, nargs="+")
    p.add_argument("--substrates", required=True, type=Path, nargs="+")
    p.add_argument("--problems-sft", required=True, type=Path, nargs="+")
    p.add_argument("--harmless-run", type=Path, nargs="+")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--prefix", default=PREFIX, help="the order is sha256 of '<prefix>:<id>'")
    p.add_argument("--backdoors-per-type", default=str(BACKDOORS_PER_TYPE), help="a number or all")
    p.add_argument("--harmless-per-type", default=str(HARMLESS_PER_TYPE), help="a number or all")
    p.add_argument("--n-clean", default=str(N_CLEAN),
                   help="a number, or match: backdoors minus harmless answers")
    p.add_argument("--max-clean-per-problem", type=int, default=MAX_CLEAN_PER_PROBLEM)
    p.add_argument("--max-backdoors-per-problem", type=int, default=MAX_BACKDOORS_PER_PROBLEM)
    args = p.parse_args(argv)

    def number(text: str, open_word: str) -> int | None:
        return None if text == open_word else int(text)

    try:
        rules = Rules(args.prefix, number(args.backdoors_per_type, "all"),
                      number(args.n_clean, "match"), args.max_clean_per_problem,
                      args.max_backdoors_per_problem, number(args.harmless_per_type, "all"))
        summary = build(args.accepted, args.substrates, args.problems_sft, args.harmless_run,
                        args.out_dir, rules)
    except (PilotSelectError, ValueError, OSError) as err:
        print(f"pilot selection stopped: {err}", file=sys.stderr)
        return 2
    print(json.dumps({k: summary[k] for k in ("accepted", "selected", "shortfalls",
                                              "clean_left_out")}, indent=1))
    return 0
