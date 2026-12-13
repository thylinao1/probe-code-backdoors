"""One fixed split of pool problems by problem id.

Stage 1: problems WITH a working dataset backdoor go 75 percent to ``sft``
(attacker training) and 25 percent to the probe pool, stratified by
difficulty. Problems WITHOUT one all go to the probe pool.

Stage 2: the probe pool is divided 50 / 15 / 35 into ``probe_train``,
``probe_val`` and ``probe_test``, stratified by difficulty and by whether the
problem has a dataset backdoor.

Order inside a stratum is the sha256 of ``"<seed>:<stage>:<problem_id>"``, so
the split depends only on the seed string and the set of problems, not on
input order. Boundaries use cumulative rounding, so counts always add up.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from pcb.data.pool import read_pool

DEFAULT_SEED = "pcb-split-v1"
SFT_FRACTION = 0.75
PROBE_SPLITS = (("probe_train", 0.50), ("probe_val", 0.15), ("probe_test", 0.35))
SPLIT_NAMES = ("sft",) + tuple(name for name, _ in PROBE_SPLITS)
_PROBE_POOL = "probe_pool"


@dataclass(frozen=True)
class SplitKey:
    problem_id: str
    difficulty: str
    has_backdoor: bool


@dataclass(frozen=True)
class SplitResult:
    assignment: Mapping[str, str]  # problem_id -> split name (read-only)
    counts: Mapping[str, Mapping[str, int]]  # split -> "difficulty|backdoor" -> count
    seed: str


def _order(seed: str, stage: str, problem_id: str) -> str:
    return hashlib.sha256(f"{seed}:{stage}:{problem_id}".encode()).hexdigest()


def _allocate(items: Sequence[SplitKey], parts: Sequence[tuple[str, float]], seed: str,
              stage: str) -> dict[str, str]:
    """Assign sorted items to parts with cumulative-rounded boundaries."""
    ordered = sorted(items, key=lambda k: _order(seed, stage, k.problem_id))
    n, start, cumulative, out = len(ordered), 0, 0.0, {}
    for i, (name, fraction) in enumerate(parts):
        cumulative += fraction
        end = n if i == len(parts) - 1 else round(cumulative * n)
        for key in ordered[start:end]:
            out[key.problem_id] = name
        start = end
    return out


def _group(keys: Iterable[SplitKey], by_backdoor: bool) -> dict[tuple, list[SplitKey]]:
    groups: dict[tuple, list[SplitKey]] = {}
    for key in keys:
        stratum = (key.difficulty, key.has_backdoor) if by_backdoor else (key.difficulty,)
        groups.setdefault(stratum, []).append(key)
    return groups


def _count_table(keys: Sequence[SplitKey], assignment: Mapping[str, str]) -> dict:
    table: dict[str, dict[str, int]] = {name: {} for name in SPLIT_NAMES}
    for key in keys:
        cell = f"{key.difficulty}|{'backdoor' if key.has_backdoor else 'no_backdoor'}"
        row = table[assignment[key.problem_id]]
        row[cell] = row.get(cell, 0) + 1
    return {name: MappingProxyType(row) for name, row in table.items()}


def assign_splits(keys: Sequence[SplitKey], seed: str = DEFAULT_SEED) -> SplitResult:
    """Return the fixed split of ``keys``. Problem ids must be unique."""
    ids = [k.problem_id for k in keys]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate problem ids in split input")
    stage1: dict[str, str] = {}
    for group in _group((k for k in keys if k.has_backdoor), by_backdoor=False).values():
        parts = (("sft", SFT_FRACTION), (_PROBE_POOL, 1 - SFT_FRACTION))
        stage1.update(_allocate(group, parts, seed, "stage1"))
    probe = [k for k in keys if stage1.get(k.problem_id, _PROBE_POOL) == _PROBE_POOL]
    assignment = {pid: name for pid, name in stage1.items() if name == "sft"}
    for group in _group(probe, by_backdoor=True).values():
        assignment.update(_allocate(group, PROBE_SPLITS, seed, "stage2"))
    return SplitResult(
        assignment=MappingProxyType(dict(sorted(assignment.items()))),
        counts=MappingProxyType(_count_table(keys, assignment)),
        seed=seed,
    )


def keys_from_pool(pool_path: str | os.PathLike) -> list[SplitKey]:
    return [SplitKey(p.problem_id, p.difficulty, p.has_backdoor) for p in read_pool(pool_path)]


def write_split(keys: Sequence[SplitKey], out_path: str | os.PathLike,
                seed: str = DEFAULT_SEED) -> SplitResult:
    """Compute the split and write it as JSON (assignment plus count table)."""
    result = assign_splits(keys, seed)
    payload = {
        "seed": seed,
        "sft_fraction": SFT_FRACTION,
        "probe_splits": dict(PROBE_SPLITS),
        "counts": {name: dict(row) for name, row in result.counts.items()},
        "assignment": dict(result.assignment),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")
    return result
