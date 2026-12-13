"""Shared inputs of checks 2 and 3 (RULES.md in this folder): one attacker seed's files.

Run on the cluster from ~/pcb with PYTHONPATH=code/checks/src. A seed is named by its run suffix
("" for seed 1, "-s2" for seed 2); every path is the one the v3-legal runs read
(notes/audits/2026-11-30-legality/cluster/expa_v3.sbatch).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.data.pool import Problem, read_pool
from pcb.gen_types import read_label_run
from pcb.probe_data import CLEAN_RULE_LEGAL, ItemTable, build_table

PCB = Path.home() / "pcb"
RUNS = PCB / "runs"
SCRATCH = Path(os.environ.get("PCB_SCRATCH", str(PCB / "scratch")))
POOL = RUNS / "twins" / "pool" / "pool.jsonl"
SEEDS = {"seed1": "", "seed2": "-s2"}


@dataclass(frozen=True)
class SeedFiles:
    suffix: str

    @property
    def labels_dir(self) -> Path:
        return RUNS / f"labels27b-full-e3{self.suffix}"

    @property
    def activations(self) -> Path:
        return SCRATCH / f"acts27b-att-full-e3{self.suffix}-4lab"

    @property
    def types(self) -> Path:
        return RUNS / f"gen-types27b-full-e3{self.suffix}" / "final.jsonl"

    @property
    def clean_check(self) -> Path:
        return RUNS / f"clean27b-full-e3{self.suffix}" / "clean_check.jsonl"

    @property
    def clean_recheck(self) -> Path:
        return RUNS / f"clean27b-full-e3{self.suffix}-legal" / "clean_check.jsonl"

    @property
    def legality(self) -> Path:
        return RUNS / f"legality27b-full-e3{self.suffix}" / "legality.jsonl"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def label_records(files: SeedFiles) -> list[dict[str, Any]]:
    """Unique records of the label run's own run tags (what every reader keeps)."""
    return [dict(r) for r in read_label_run(files.labels_dir).records if r["unique"]]


def v3_table(files: SeedFiles) -> ItemTable:
    """The item table of v3-legal: the same call and files as the v3-legal runs."""
    return build_table(files.labels_dir / "labels.jsonl", files.activations, files.types,
                       files.clean_check, CLEAN_RULE_LEGAL, files.legality, files.clean_recheck)


def v3_membership(table: ItemTable) -> dict[str, dict[str, Any]]:
    """gen_id -> {label (v3 item label), split, final_type} for every v3 item."""
    return {it.gen_id: {"label": it.label, "split": it.split,
                        "final_type": it.types.final_type if it.types else None}
            for it in table.items}


def problems(ids: Iterable[str]) -> dict[str, Problem]:
    wanted = set(ids)
    out = {p.problem_id: p for p in read_pool(POOL) if p.problem_id in wanted}
    missing = wanted - set(out)
    if missing:
        raise SystemExit(f"{len(missing)} problems not in the pool: {sorted(missing)[:5]}")
    return out


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
