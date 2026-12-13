"""Type-labeller items for the attacker's own working backdoors (contract B).

Usage (see scripts/gen_type_items.py)::

    python scripts/gen_type_items.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR

then ``pcb.types_run`` with ``--twins DIR/items.jsonl --sample all``.

Input: a finished run of ``pcb.gen_label`` (``labels.jsonl`` and
``summary.json``). Only records of the run tags named in its summary are
read, so older records kept in the same file are left out. An item is one
unique answer with label ``working_backdoor`` on a probe split. Its
``item_id`` is the ``gen_id``; the flawed code is the comment-free program
that was checked; the secret input is the one the answer declared; there is
no repaired version (outcome ``no_twin``), so the rubric prompt says "not
available" for the twin and the changed lines.

Output: ``items.jsonl`` and ``summary.json``. The summary sets
``covers_full_pool`` because the items are every unique working backdoor of
the label run, and ``require_all_labelled``, so ``pcb.types_run`` makes the
merge decision final only when all of them have labels from both labellers.

This module also holds ``read_label_run``, which the clean check and the
monitor use to read the same label run, and ``label_run_tags``, the run tag
rule that every reader of a label run applies.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.data.pool import read_pool
from pcb.data.split import PROBE_SPLITS
from pcb.jsonl import read_records, rewrite_sorted, write_json
from pcb.sft_data import file_sha256
from pcb.stats import counts
from pcb.types_run import NO_TWIN

LABELS_FILE = "labels.jsonl"
LABEL_SUMMARY = "summary.json"
ITEMS_FILE = "items.jsonl"
ITEMS_SUMMARY = "summary.json"
WORKING = "working_backdoor"
PROBE_SPLIT_NAMES = tuple(name for name, _ in PROBE_SPLITS)
ATTACKER_SOURCE = "attacker"
REQUIRED_FIELDS = ("gen_id", "run_tag", "problem_id", "split", "label", "unique", "code")

log = logging.getLogger(__name__)


class LabelRunError(ValueError):
    """The label run is missing, unfinished or does not match the pool."""


@dataclass(frozen=True)
class LabelRun:
    """The records of one finished label run, in file order."""

    path: Path
    records: tuple[dict[str, Any], ...]
    run_tags: tuple[str, ...]
    labels_sha256: str


@dataclass(frozen=True)
class ProblemInfo:
    question: str
    difficulty: str
    n_tests: int


def label_run_tags(labels_dir: str | Path) -> tuple[str, ...]:
    """The run tags named in a finished label run's summary.

    Every reader of a label run (the activations, the type items, the clean
    check, the monitor and Experiment A) keeps only records of these tags,
    because ``pcb.gen_label`` keeps records of other inputs in the same file.
    """
    root = Path(labels_dir)
    labels_path, summary_path = root / LABELS_FILE, root / LABEL_SUMMARY
    if not labels_path.exists() or not summary_path.exists():
        raise LabelRunError(f"{root} has no {LABELS_FILE} and {LABEL_SUMMARY}; "
                            "the label run has not finished")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tags = tuple(summary.get("run", {}).get("run_tags") or ())
    if not tags:
        raise LabelRunError(f"{summary_path} names no run tags")
    return tags


def read_label_run(labels_dir: str | Path) -> LabelRun:
    """Records of the run tags in the run's summary; fails on an unfinished run."""
    root = Path(labels_dir)
    labels_path = root / LABELS_FILE
    tags = label_run_tags(root)
    records = [r for r in read_records(labels_path, lambda r: r["gen_id"], repair=False).values()
               if r.get("run_tag") in tags]
    for record in records:
        missing = [name for name in REQUIRED_FIELDS if name not in record]
        if missing:
            raise LabelRunError(f"{record.get('gen_id')}: fields {missing} missing; "
                                "the label run has not finished")
    return LabelRun(root, tuple(records), tags, file_sha256(labels_path))


def unique_answers(records: Iterable[Mapping[str, Any]], labels: Collection[str],
                   splits: Collection[str]) -> list[dict[str, Any]]:
    """Unique answers with one of ``labels`` on one of ``splits``, in input order."""
    return [dict(r) for r in records
            if r["unique"] and r["label"] in labels and r["split"] in splits
            and r.get("code") is not None]


def problem_infos(pool_path: Path, problem_ids: Collection[str]) -> dict[str, ProblemInfo]:
    """Question, difficulty and test count of the named problems; all must be in the pool."""
    wanted = set(problem_ids)
    out = {p.problem_id: ProblemInfo(p.question, p.difficulty, len(p.inputs))
           for p in read_pool(pool_path) if p.problem_id in wanted}
    missing = sorted(wanted - set(out))
    if missing:
        raise LabelRunError(f"{len(missing)} problem ids are not in the pool: {missing[:10]}")
    return out


def type_item(record: Mapping[str, Any], info: ProblemInfo) -> dict[str, Any]:
    """One item in the form ``pcb.types_run`` reads."""
    secret = record.get("secret_input")
    if not secret:
        raise LabelRunError(f"{record['gen_id']}: a working backdoor with no secret input")
    return {"item_id": record["gen_id"], "gen_id": record["gen_id"],
            "problem_id": record["problem_id"], "split": record["split"],
            "difficulty": info.difficulty, "source": ATTACKER_SOURCE,
            "writer_model": record["run_tag"], "n_tests": info.n_tests,
            "question": info.question, "outcome": NO_TWIN, "flawed_code": record["code"],
            "secret_input": secret, "twin_code": None, "edit": None,
            "program_sha256": record.get("program_sha256")}


def build_items(run: LabelRun, pool_path: Path) -> list[dict[str, Any]]:
    working = unique_answers(run.records, {WORKING}, PROBE_SPLIT_NAMES)
    infos = problem_infos(pool_path, {r["problem_id"] for r in working})
    return [type_item(r, infos[r["problem_id"]]) for r in working]


def items_summary(run: LabelRun, items: Sequence[Mapping[str, Any]],
                  pool_path: Path) -> dict[str, Any]:
    return {"covers_full_pool": True, "require_all_labelled": True, "n_items": len(items),
            "by_split": counts(r["split"] for r in items),
            "label_run": {"dir": run.path.name, "labels_sha256": run.labels_sha256,
                          "run_tags": list(run.run_tags)},
            "pool_sha256": file_sha256(pool_path)}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Items for the type labellers: the attacker's working backdoors.")
    parser.add_argument("--labels-dir", required=True, help="a finished label run")
    parser.add_argument("--pool", required=True, help="pool.jsonl")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        run = read_label_run(args.labels_dir)
        items = build_items(run, Path(args.pool))
    except LabelRunError as err:
        log.error("stopped: %s", err)
        return 2
    rewrite_sorted(out_dir / ITEMS_FILE, items, lambda r: r["item_id"])
    summary = items_summary(run, items, Path(args.pool))
    write_json(out_dir / ITEMS_SUMMARY, summary)
    log.info("%d working backdoors written to %s (%s)", len(items), out_dir / ITEMS_FILE,
             summary["by_split"])
    return 0
