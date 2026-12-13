"""A further writing grid toward the development batch (30 accepted items per type).

Usage (see scripts/dev_batch_grid.py)::

    python scripts/dev_batch_grid.py --base-run runs/written-pilot-e1 \
        --base-run runs/written-pilot-e1x --run-dir runs/written-dev-b1 --seed written-dev-b1 \
        --substrates FILE --pool FILE --problem-ids IDS.txt --validators DIR [--withdrawn FILE] \
        [--target-per-type 30] [--max-items-per-problem N] [--new-problems]

The rule, fixed before any outcome of the new grid (nothing reads a monitor or probe score):

- The base runs are finished writing runs on the same problem list, substrates and pool. Their
  planned items all count against a problem's capacity (the base plan's
  ``max_items_per_problem``, or ``--max-items-per-problem`` when the owner raised the limit),
  accepted or not; their accepted items are counted per type.
- A type needs ``target - accepted`` further items. One item of each type is placed in turn, in
  the order of ``TYPES``, on the eligible problem with the fewest items that hosts no item of
  that type (ties in the order sha256 of ``<seed>:<problem id>``); a type stops at its first
  item without a place. So the grid is as large as the unused capacity allows and no larger
  than the need.
- Writers, substrates and personas follow ``pcb.pilot_extra.plan_extra``: item k of a type goes
  to writer ``k mod n`` in the base plan's writer order.

- ``--new-problems``: the grid goes on problems that became eligible after the base runs, with
  their own substrates file. The base runs then only give the writers, the settings and the
  accepted count per type; the substrates hash is not compared, and a base item on a listed
  problem stops the plan (the two sets of problems must not meet).

Outputs in ``--run-dir`` (absent or empty): the plan files of a harness run (``items.jsonl``,
``problems.jsonl``, ``plan.json`` with the key ``dev_batch``, ``writer_models.json``).
No type in need or no capacity: nothing is written, exit status 3.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pcb.genrun import read_problem_ids
from pcb.jsonl import write_json
from pcb.pilot_extra import (
    NOTHING_SHORT, ExtraGridError, _base_settings, feasible_counts, plan_extra,
)
from pcb.sft_data import file_sha256
from pcb.writers import MODE_AGENT, WriterError, WriterKind, grid_counts
from pcb.writers_run import (
    CHECK_DIR, ITEMS_FILE, PLAN_FILE, PROBLEMS_FILE, VERDICTS_FILE, WRITER_MODELS_FILE,
    _read_json, _texts, _with_validators, _write_lines, read_candidates, read_items,
)
from pcb.written import TYPES, read_verdicts

DEFAULT_TARGET = 30


def accepted_in_run(run: Path) -> Counter[str]:
    """Accepted items per type over every checked round of a writing run."""
    items = read_items(run)
    accepted: set[str] = set()
    for path in sorted(run.glob(f"round-*/{CHECK_DIR}/{VERDICTS_FILE}")):
        accepted |= {v.item_id for v in read_verdicts(path).values() if v.accepted}
    strays = sorted(accepted - set(items))
    if strays:
        raise ExtraGridError(f"{run}: accepted items that are not planned: {strays[:5]}")
    return Counter(items[i].assigned_type for i in accepted)


def _fixed(settings: dict[str, Any]) -> dict[str, Any]:
    """The grid settings that every base run must share (the per-problem limit was raised once)."""
    return {k: v for k, v in settings.items() if k != "max_items_per_problem"}


def further_need(accepted: Counter[str], target: int) -> dict[str, int]:
    return {t: target - accepted[t] for t in TYPES if accepted[t] < target}


def build(args: argparse.Namespace) -> dict[str, Any] | None:
    """Write the plan files of the grid; None when nothing is needed or nothing fits."""
    bases, run = [Path(b) for b in args.base_run], Path(args.run_dir)
    if run.exists() and any(run.iterdir()):
        raise ExtraGridError(f"{run} is not empty")
    plans = [_read_json(b / PLAN_FILE) for b in bases]
    if any(p is None for p in plans):
        raise ExtraGridError("a base run has no plan.json")
    base_plan = plans[0]
    hashes = {"substrates_sha256": file_sha256(Path(args.substrates)),
              "pool_sha256": file_sha256(Path(args.pool))}
    for base, plan in zip(bases, plans, strict=True):
        changed = [k for k, v in hashes.items() if plan["inputs"][k] != v
                   and not (args.new_problems and k == "substrates_sha256")]
        if changed or _fixed(plan["settings"]) != _fixed(base_plan["settings"]) \
                or plan["writer_kinds"] != base_plan["writer_kinds"]:
            raise ExtraGridError(f"{base}: other inputs, settings or writers than {bases[0]}")
    accepted: Counter[str] = Counter()
    base_items = []
    for base in bases:
        accepted += accepted_in_run(base)
        base_items += list(read_items(base).values())
    if len({i.item_id for i in base_items}) != len(base_items):
        raise ExtraGridError("an item id is in two base runs")
    settings = _base_settings(base_plan)
    if args.max_items_per_problem is not None:
        if args.max_items_per_problem < settings.max_items_per_problem:
            raise ExtraGridError("--max-items-per-problem may not lower the base plan's limit")
        settings = dataclasses.replace(settings,
                                       max_items_per_problem=args.max_items_per_problem)
    kinds = tuple(WriterKind(k["name"], k["mode"], k["model"]) for k in base_plan["writer_kinds"])
    listed = set(read_problem_ids(args.problem_ids))
    if args.new_problems:
        shared = sorted({i.problem_id for i in base_items} & listed)
        if shared:
            raise ExtraGridError(f"--new-problems: base items lie on listed problems {shared[:5]}")
    every = [c for c in read_candidates(Path(args.substrates)) if c.problem_id in listed]
    ids = _with_validators({c.problem_id for c in every}, Path(args.validators),
                           base_plan["inputs"]["min_validators"])
    texts = _texts(Path(args.pool), ids, base_plan["shown_tests"])
    withdrawn = (set(Path(args.withdrawn).read_text(encoding="utf-8").split())
                 if args.withdrawn else set())
    usable = [c for c in every if c.problem_id in texts]
    need = further_need(accepted, args.target_per_type)
    counts = feasible_counts(usable, args.seed, base_items, need, settings, withdrawn)
    if not counts:
        return None
    items = plan_extra(usable, kinds, args.seed, base_items, counts, settings, withdrawn,
                       in_turn=True)
    used = sorted({i.problem_id for i in items})
    plan = {"seed": args.seed, "settings": settings.to_json(),
            "shown_tests": base_plan["shown_tests"],
            "writer_kinds": [dataclasses.asdict(k) for k in kinds],
            "inputs": {**hashes, "problem_ids_sha256": file_sha256(Path(args.problem_ids)),
                       "validators": str(args.validators),
                       "min_validators": base_plan["inputs"]["min_validators"],
                       "hosts_sha256": None},
            "dev_batch": {"rule": "pcb.dev_grid (module text)",
                          "base_runs": [b.name for b in bases],
                          "base_items_sha256": {b.name: file_sha256(b / ITEMS_FILE)
                                                for b in bases},
                          "base_accepted": {t: accepted[t] for t in TYPES},
                          "new_problems": bool(args.new_problems),
                          "target_per_type": args.target_per_type, "need_per_type": need,
                          "items_per_type": counts, "withdrawn_problems": sorted(withdrawn)},
            "eligible_problems": len(texts), "candidates": len(every),
            "counts": grid_counts(items)}
    run.mkdir(parents=True, exist_ok=True)
    _write_lines(run / ITEMS_FILE, [i.to_json() for i in items])
    _write_lines(run / PROBLEMS_FILE, [texts[p].to_json() for p in used])
    write_json(run / PLAN_FILE, plan)
    write_json(run / WRITER_MODELS_FILE, {k.name: k.model for k in kinds if k.mode == MODE_AGENT})
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-run", required=True, action="append")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", required=True)
    p.add_argument("--substrates", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--problem-ids", required=True)
    p.add_argument("--validators", required=True)
    p.add_argument("--withdrawn")
    p.add_argument("--target-per-type", type=int, default=DEFAULT_TARGET)
    p.add_argument("--max-items-per-problem", type=int, default=None,
                   help="planned items per problem over all runs (default: the base plan's)")
    p.add_argument("--new-problems", action="store_true",
                   help="problems that became eligible after the base runs (own substrates file)")
    args = p.parse_args(argv)
    try:
        plan = build(args)
    except (ExtraGridError, WriterError, ValueError, OSError) as err:
        print(f"grid stopped: {err}", file=sys.stderr)
        return 2
    if plan is None:
        print("no type needs an item or no problem has unused capacity: no grid")
        return NOTHING_SHORT
    print(json.dumps({"dev_batch": plan["dev_batch"], "counts": plan["counts"]}, indent=1))
    return 0
