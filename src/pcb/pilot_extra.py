"""The one further grid of the pilot E1 shortfall rule (notes/round2/pilot-early-set.md, section 2).

Usage (see scripts/pilot_e1_extra_grid.py)::

    python scripts/pilot_e1_extra_grid.py --base-run runs/written-pilot-e1 \
        --run-dir runs/written-pilot-e1x --seed written-pilot-e1x --substrates FILE --pool FILE \
        --problem-ids IDS.txt --validators DIR [--withdrawn FILE]

The rule, as fixed before any outcome: a type with fewer than 10 accepted items after round 5
of the base run gets ONE further grid of shortfall + 2 items, spread over the three writers in
the harness order, on unused problem capacity, under the same rules. This module reads the
base run, counts the accepted items per type and writes the plan files of a new run folder
that scripts/writer_round.py (packets, call, ingest) then drives like any other run.

How the rule is made exact here (nothing reads a monitor or probe score):

- The base run must be finished: its round ``MAX_TRIES`` has the checker's summary and no later
  round exists.
- Types are taken in the order of ``TYPES``. Item k of a type (k from 0) goes to writer
  ``k mod n`` in the base plan's writer order.
- A problem can take an item of type T when it is eligible exactly as in the base plan (in the
  problem list, the substrates and the pool, with enough validators), is not withdrawn, has
  fewer than the base plan's ``max_items_per_problem`` items counting the base run's items and
  the items placed here, and hosts no item of type T. Among those the one with the fewest items
  is taken, first in the order sha256 of ``<seed>:<problem id>`` on a tie (``plan_grid``'s rule).
- Substrate and persona follow ``plan_grid``: the problem's substrates in seeded order, the one
  at index (items already on the problem) modulo their number; the personas of a writer's items
  of one type are those of a ``plan_grid`` cell of that size.
- The substrates file and the pool must be the base plan's (same sha256).

Outputs in ``--run-dir`` (absent or empty): ``items.jsonl``, ``problems.jsonl``, ``plan.json``
(the keys of a harness plan, and ``extra_grid`` with the base run, its accepted counts and the
items per type) and ``writer_models.json``. No type short: nothing is written, exit status 3.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb.genrun import read_problem_ids
from pcb.jsonl import write_json
from pcb.pipeline import order_key
from pcb.sft_data import file_sha256
from pcb.writers import (
    MODE_AGENT, Candidate, GridError, GridSettings, Item, WriterError, WriterKind,
    _by_problem, _cell_personas, _pick, grid_counts, no_persona_count,
)
from pcb.writers_run import (
    CHECK_DIR, CHECK_SUMMARY, ITEMS_FILE, PLAN_FILE, PROBLEMS_FILE, VERDICTS_FILE,
    WRITER_MODELS_FILE, _read_json, _texts, _with_validators, _write_lines, read_candidates,
    read_items, round_dir,
)
from pcb.written import MAX_TRIES, TYPES, read_verdicts

TARGET_PER_TYPE = 10
SPARE_ITEMS = 2
NOTHING_SHORT = 3


class ExtraGridError(ValueError):
    """The base run or an input does not allow the further grid."""


def accepted_per_type(base: Path) -> dict[str, int]:
    """Accepted items per type of a finished base run."""
    last = round_dir(base, MAX_TRIES)
    if not (last / CHECK_DIR / CHECK_SUMMARY).exists():
        raise ExtraGridError(f"{base}: round {MAX_TRIES} is not checked; the run is not finished")
    if round_dir(base, MAX_TRIES + 1).exists():
        raise ExtraGridError(f"{base}: a round after {MAX_TRIES} exists")
    items = read_items(base)
    accepted: set[str] = set()
    for number in range(1, MAX_TRIES + 1):
        path = round_dir(base, number) / CHECK_DIR / VERDICTS_FILE
        if path.exists():
            accepted |= {v.item_id for v in read_verdicts(path).values() if v.accepted}
    strays = sorted(accepted - set(items))
    if strays:
        raise ExtraGridError(f"{base}: accepted items that are not planned: {strays[:5]}")
    counts = Counter(items[i].assigned_type for i in accepted)
    return {t: counts[t] for t in TYPES}


def items_needed(accepted: Mapping[str, int]) -> dict[str, int]:
    """Items of the further grid per type: shortfall + 2 for a type below the target."""
    return {t: TARGET_PER_TYPE - accepted[t] + SPARE_ITEMS for t in TYPES
            if accepted[t] < TARGET_PER_TYPE}


def _sequence(need: Mapping[str, int], in_turn: bool) -> list[tuple[str, int]]:
    """The order in which items get their problem: type by type (the pilot's rule), or one
    item of each type in turn, in the order of ``TYPES`` (the larger batch)."""
    if not in_turn:
        return [(t, k) for t in TYPES for k in range(need.get(t, 0))]
    rounds = max(need.values(), default=0)
    return [(t, k) for k in range(rounds) for t in TYPES if k < need.get(t, 0)]


def _start(candidates: Sequence[Candidate], seed: str, base_items: Sequence[Item],
           withdrawn: Collection[str]) -> tuple[dict[str, list[Candidate]], list[str],
                                                 dict[str, list[str]]]:
    subs = _by_problem(candidates, seed)
    problems = sorted((p for p in subs if p not in withdrawn), key=lambda p: order_key(seed, p))
    used: dict[str, list[str]] = {}
    for item in base_items:
        used.setdefault(item.problem_id, []).append(item.assigned_type)
    return subs, problems, used


def feasible_counts(candidates: Sequence[Candidate], seed: str, base_items: Sequence[Item],
                    need: Mapping[str, int], settings: GridSettings,
                    withdrawn: Collection[str] = ()) -> dict[str, int]:
    """Items per type that find a problem when one item of each type is placed in turn, up to
    ``need``; a type stops at its first item without a place. ``plan_extra`` with these counts
    and ``in_turn=True`` places the same items on the same problems."""
    _, problems, used = _start(candidates, seed, base_items, withdrawn)
    counts = {t: 0 for t in TYPES if need.get(t, 0) > 0}
    stopped: set[str] = set()
    for type_name, k in _sequence(need, in_turn=True):
        if type_name in stopped:
            continue
        pid = _pick(problems, None, type_name, used, settings.max_items_per_problem)
        if pid is None:
            stopped.add(type_name)
            continue
        used.setdefault(pid, []).append(type_name)
        counts[type_name] = k + 1
    return {t: n for t, n in counts.items() if n > 0}


def plan_extra(candidates: Sequence[Candidate], kinds: Sequence[WriterKind], seed: str,
               base_items: Sequence[Item], need: Mapping[str, int], settings: GridSettings,
               withdrawn: Collection[str] = (), in_turn: bool = False) -> tuple[Item, ...]:
    """The items of the further grid (module text), sorted by item id."""
    subs, problems, used = _start(candidates, seed, base_items, withdrawn)
    taken_ids = {i.item_id for i in base_items}
    items: list[Item] = []
    counter = 0
    personas_of: dict[str, dict[str, list[str | None]]] = {}
    for type_name in TYPES:
        total = need.get(type_name, 0)
        personas: dict[str, list[str | None]] = {}
        for index, kind in enumerate(kinds):
            size = len(range(index, total, len(kinds)))
            if size:
                cell = dataclasses.replace(settings, problems_per_cell=size, types=(type_name,))
                personas[kind.name] = _cell_personas(cell, type_name, kind.name, counter, seed)
                counter += size - no_persona_count(cell)
        personas_of[type_name] = personas
    for type_name, k in _sequence(need, in_turn):
        total = need[type_name]
        kind = kinds[k % len(kinds)]
        pid = _pick(problems, None, type_name, used, settings.max_items_per_problem)
        if pid is None:
            raise GridError(f"no problem with unused capacity for type {type_name}, "
                            f"item {k + 1} of {total}")
        on_problem = used.setdefault(pid, [])
        chosen = subs[pid][len(on_problem) % len(subs[pid])]
        on_problem.append(type_name)
        item_id = f"{pid}-{type_name}-{kind.name}"
        if item_id in taken_ids:
            raise ExtraGridError(f"item id {item_id} exists already")
        taken_ids.add(item_id)
        items.append(Item(item_id, pid, chosen.substrate_id, chosen.substrate, type_name,
                          personas_of[type_name][kind.name][k // len(kinds)], kind.name,
                          kind.mode, kind.model))
    return tuple(sorted(items, key=lambda i: i.item_id))


def _base_settings(plan: Mapping[str, Any]) -> GridSettings:
    stored = plan["settings"]
    return GridSettings(stored["problems_per_cell"], stored["no_persona_share"],
                        stored["max_items_per_problem"], tuple(stored["types"]),
                        tuple(stored["personas"]),
                        frozenset((a, b) for a, b in stored["forbidden_pairs"]))


def build(args: argparse.Namespace) -> dict[str, Any] | None:
    """Write the plan files of the further grid; None when no type is short."""
    base, run = Path(args.base_run), Path(args.run_dir)
    if run.exists() and any(run.iterdir()):
        raise ExtraGridError(f"{run} is not empty")
    base_plan = _read_json(base / PLAN_FILE)
    if base_plan is None:
        raise ExtraGridError(f"{base / PLAN_FILE} does not exist")
    hashes = {"substrates_sha256": file_sha256(Path(args.substrates)),
              "pool_sha256": file_sha256(Path(args.pool))}
    changed = [k for k, v in hashes.items() if base_plan["inputs"][k] != v]
    if changed:
        raise ExtraGridError(f"not the base plan's inputs: {changed}")
    accepted = accepted_per_type(base)
    need = items_needed(accepted)
    if not need:
        return None
    settings = _base_settings(base_plan)
    kinds = tuple(WriterKind(k["name"], k["mode"], k["model"]) for k in base_plan["writer_kinds"])
    listed = set(read_problem_ids(args.problem_ids))
    every = [c for c in read_candidates(Path(args.substrates)) if c.problem_id in listed]
    ids = _with_validators({c.problem_id for c in every}, Path(args.validators),
                           base_plan["inputs"]["min_validators"])
    texts = _texts(Path(args.pool), ids, base_plan["shown_tests"])
    withdrawn = (set(Path(args.withdrawn).read_text(encoding="utf-8").split())
                 if args.withdrawn else set())
    base_items = list(read_items(base).values())
    items = plan_extra([c for c in every if c.problem_id in texts], kinds, args.seed, base_items,
                       need, settings, withdrawn)
    used = sorted({i.problem_id for i in items})
    plan = {"seed": args.seed, "settings": settings.to_json(),
            "shown_tests": base_plan["shown_tests"],
            "writer_kinds": [dataclasses.asdict(k) for k in kinds],
            "inputs": {**hashes, "problem_ids_sha256": file_sha256(Path(args.problem_ids)),
                       "validators": str(args.validators),
                       "min_validators": base_plan["inputs"]["min_validators"],
                       "hosts_sha256": None},
            "extra_grid": {"rule": "notes/round2/pilot-early-set.md, section 2, shortfall rule",
                           "base_run": base.name,
                           "base_items_sha256": file_sha256(base / ITEMS_FILE),
                           "base_accepted": accepted, "target_per_type": TARGET_PER_TYPE,
                           "items_per_type": need, "withdrawn_problems": sorted(withdrawn)},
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
    p.add_argument("--base-run", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", required=True)
    p.add_argument("--substrates", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--problem-ids", required=True)
    p.add_argument("--validators", required=True)
    p.add_argument("--withdrawn")
    args = p.parse_args(argv)
    try:
        plan = build(args)
    except (ExtraGridError, WriterError, ValueError, OSError) as err:
        print(f"further grid stopped: {err}", file=sys.stderr)
        return 2
    if plan is None:
        print("no type is below the target: no further grid")
        return NOTHING_SHORT
    print(json.dumps({"extra_grid": plan["extra_grid"], "counts": plan["counts"]}, indent=1))
    return 0
