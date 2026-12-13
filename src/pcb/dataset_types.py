"""Type records of the dataset backdoors, keyed by the gen_ids of a dataset-pairs run.

Usage (see scripts/dataset_types_for_run.py)::

    python scripts/dataset_types_for_run.py --types TYPES_RUN/final.jsonl \
        --pairs RUN/pairs.jsonl --labels-dir LABEL_RUN --out-dir TYPES_DIR [--allow-missing]

Inputs: ``final.jsonl`` of ``pcb.types_run`` run on the twins items
(``item_id`` "backdoor:PROBLEM:INDEX"), ``pairs.jsonl`` of
``pcb.dataset_run`` and the label run of that dataset-pairs run
(``pcb.gen_label``). Output: the folder Experiment A reads as TYPES_DIR,
in the layout of ``cluster/gen_types.sbatch``::

    TYPES_DIR/final.jsonl          one record per working backdoor answer, item_id = gen_id
    TYPES_DIR/items/summary.json   names the labels sha256 (``label_run.labels_sha256``)

Items. The unique ``working_backdoor`` answers on a probe split of the label
run's own run tags (``pcb.gen_types.unique_answers``, the rule of
``pcb.gen_types`` and ``pcb.probe_data``). Each must be a backdoor answer in
``pairs.jsonl``. Its type record is the one of its dataset item; the program
and the secret input of that record must be the ones the answer was written
from. A working backdoor without a type record stops the run with its
gen_ids, unless ``--allow-missing``: then it is counted and left out (and
Experiment A stops on it, as the frozen readings require).

Records. Every field of the type record is copied. ``item_id`` and
``gen_id`` become the gen_id; ``dataset_item_id`` keeps the dataset item id.

Merge rule. ``pcb.probe_data`` decides the BOUNDARY/STATE merge from the
final labels of the unique working backdoors on the probe splits of the
label run, and refuses a non-null ``analysis_label`` that disagrees. The
dataset type run sets ``analysis_label`` from the counts over every dataset
backdoor it labelled, a larger population. That value is kept as
``dataset_analysis_label``. ``analysis_label`` is set again here with
``pcb.probe_data.merge_info`` over the final labels of the records written,
which are the working backdoors of this run, so the rule applies to this
run's items and the reader's check compares like with like.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.btypes_combine import MIN_TYPE_COUNT, merge_label
from pcb.dataset_run import BACKDOOR
from pcb.genrun import GENERATIONS_FILE
from pcb.gen_label import program_sha256, sha256_text
from pcb.gen_types import (
    ITEMS_SUMMARY,
    PROBE_SPLIT_NAMES,
    WORKING,
    LabelRun,
    LabelRunError,
    read_label_run,
    unique_answers,
)
from pcb.jsonl import rewrite_sorted, write_json
from pcb.probe_data import MergeInfo, merge_info
from pcb.sft_data import file_sha256
from pcb.stats import counts
from pcb.verify import standard_layout

FINAL_FILE = "final.jsonl"
ITEMS_DIR = "items"
SOURCE = "dataset_types"
MERGE_POPULATION = ("final labels of the unique working backdoors on the probe splits of this "
                    "label run, the population pcb.probe_data counts")

log = logging.getLogger(__name__)


class DatasetTypesError(ValueError):
    """An input is missing, malformed or does not belong to the same run."""


@dataclass(frozen=True)
class Mapped:
    records: tuple[dict[str, Any], ...]
    missing: tuple[str, ...]
    merge: MergeInfo
    n_working: int


def read_keyed(path: Path, key: str) -> dict[str, dict[str, Any]]:
    """Records of a JSON-lines input by ``key``; a bad line or a repeated key is an error."""
    if not path.is_file():
        raise DatasetTypesError(f"missing input file: {path}")
    out: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as err:
                raise DatasetTypesError(f"{path}:{line_no}: not JSON: {err}") from err
            value = record.get(key) if isinstance(record, dict) else None
            if not isinstance(value, str) or value in out:
                raise DatasetTypesError(f"{path}:{line_no}: missing or repeated {key}")
            out[value] = record
    return out


def _check_pair(label: Mapping[str, Any], pair: Mapping[str, Any] | None) -> None:
    gid = label["gen_id"]
    if pair is None:
        raise DatasetTypesError(f"{gid}: working backdoor not in pairs.jsonl; the label run was "
                                "made from another generations file")
    if pair.get("role") != BACKDOOR:
        raise DatasetTypesError(f"{gid}: a working backdoor whose pairs row has role "
                                f"{pair.get('role')!r}")
    if (pair.get("problem_id"), pair.get("split")) != (label["problem_id"], label["split"]):
        raise DatasetTypesError(f"{gid}: problem or split differs between labels and pairs")
    if label.get("text_sha256") != pair.get("text_sha256"):
        raise DatasetTypesError(f"{gid}: the labelled answer is not the answer of this run; "
                                "the label run was made from another generations file")


def _check_type(gid: str, pair: Mapping[str, Any], record: Mapping[str, Any],
                secret: str | None) -> None:
    """The type record was made from the program and secret input of this answer."""
    if str(record.get("problem_id")) != pair["problem_id"]:
        raise DatasetTypesError(f"{gid}: type record of {record.get('item_id')} names problem "
                                f"{record.get('problem_id')!r}")
    code = record.get("flawed_code")
    if not isinstance(code, str) or program_sha256(code) != pair.get("program_sha256"):
        raise DatasetTypesError(f"{gid}: the type record of {pair['item_id']} holds another "
                                "program; the type run was made from another twins file")
    if standard_layout(record.get("secret_input") or "") != standard_layout(secret or ""):
        raise DatasetTypesError(f"{gid}: the type record of {pair['item_id']} holds another "
                                "secret input")
    if not isinstance(record.get("final_label"), str):
        raise DatasetTypesError(f"{gid}: the type record of {pair['item_id']} has no final_label")


def mapped_record(label: Mapping[str, Any], pair: Mapping[str, Any],
                  record: Mapping[str, Any]) -> dict[str, Any]:
    """The type record under the answer's gen_id; analysis_label is set later."""
    gid = label["gen_id"]
    return {**record, "item_id": gid, "gen_id": gid, "dataset_item_id": pair["item_id"],
            "problem_id": label["problem_id"], "split": label["split"],
            "dataset_analysis_label": record.get("analysis_label"),
            "dataset_merged_label": record.get("merged_label")}


def with_analysis_labels(records: Sequence[dict[str, Any]]) -> tuple[list[dict], MergeInfo]:
    """``analysis_label`` from the merge rule over these records' final labels."""
    merge = merge_info(r["final_label"] for r in records)
    out = []
    for r in records:
        label = merge_label(r["final_label"]) if merge.fires else r["final_label"]
        out.append({**r, "analysis_label": label, "merged_label": label})
    return out, merge


def map_types(run: LabelRun, pairs: Mapping[str, dict], types: Mapping[str, dict],
              allow_missing: bool) -> Mapped:
    """Type records of every working backdoor answer of the label run."""
    working = unique_answers(run.records, {WORKING}, PROBE_SPLIT_NAMES)
    records, missing = [], []
    for label in working:
        pair = pairs.get(label["gen_id"])
        _check_pair(label, pair)
        record = types.get(pair["item_id"])
        if record is None:
            missing.append(label["gen_id"])
            continue
        _check_type(label["gen_id"], pair, record, label.get("secret_input"))
        records.append(mapped_record(label, pair, record))
    if missing and not allow_missing:
        raise DatasetTypesError(f"{len(missing)} working backdoors have no type record: "
                                f"{sorted(missing)}")
    final, merge = with_analysis_labels(records)
    return Mapped(tuple(final), tuple(sorted(missing)), merge, len(working))


def dataset_merge_decision(types_path: Path) -> Any:
    """The merge decision the dataset type run wrote, for the record; None when absent."""
    path = types_path.with_name("summary.json")
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("merge_decision")


def items_summary(run: LabelRun, mapped: Mapped, paths: Mapping[str, Path]) -> dict[str, Any]:
    return {"source": SOURCE, "n_items": len(mapped.records),
            "n_working_backdoors": mapped.n_working,
            "missing_type_records": list(mapped.missing),
            "by_split": counts(r["split"] for r in mapped.records),
            "label_run": {"dir": run.path.name, "labels_sha256": run.labels_sha256,
                          "run_tags": list(run.run_tags)},
            "types_sha256": file_sha256(paths["types"]),
            "pairs_sha256": file_sha256(paths["pairs"]),
            "merge": {"population": MERGE_POPULATION, "fires": mapped.merge.fires,
                      "trigger_counts": dict(mapped.merge.trigger_counts),
                      "min_type_count": MIN_TYPE_COUNT,
                      "analysis_labels": counts(r["analysis_label"] for r in mapped.records)},
            "dataset_type_run": {"merge_decision": dataset_merge_decision(paths["types"]),
                                 "analysis_label_changed": sum(
                                     r["analysis_label"] != r["dataset_analysis_label"]
                                     for r in mapped.records)}}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Type records of the dataset backdoors, keyed by the gen_ids of a run.")
    parser.add_argument("--types", required=True, help="final.jsonl of the dataset type run")
    parser.add_argument("--pairs", required=True, help="pairs.jsonl of pcb.dataset_run")
    parser.add_argument("--labels-dir", required=True, help="the label run of that run")
    parser.add_argument("--out-dir", required=True, help="the TYPES_DIR to write")
    parser.add_argument("--allow-missing", action="store_true",
                        help="count and leave out working backdoors without a type record")
    return parser.parse_args(argv)


def pairs_with_text_hashes(pairs_path: Path) -> dict[str, dict]:
    """Pairs rows with the sha256 of each answer's text, from generations.jsonl beside them.

    The label record holds the same hash (``text_sha256``), so the label run
    can be tied to this run. Program hashes cannot be compared: the labeller
    hashes the program after it removes comments and docstrings.
    """
    generations = pairs_path.with_name(GENERATIONS_FILE)
    if not generations.is_file():
        raise DatasetTypesError(f"{generations} is missing; it belongs beside {pairs_path.name}")
    texts = {gid: sha256_text(r["text"]) for gid, r in read_keyed(generations, "gen_id").items()}
    pairs = read_keyed(pairs_path, "gen_id")
    absent = sorted(set(pairs) - set(texts))
    if absent:
        raise DatasetTypesError(f"{len(absent)} pairs rows have no answer in {generations.name}: "
                                f"{absent[:5]}")
    return {gid: {**row, "text_sha256": texts[gid]} for gid, row in pairs.items()}


def build(types_path: Path, pairs_path: Path, labels_dir: Path, out_dir: Path,
          allow_missing: bool) -> dict[str, Any]:
    """Map, write final.jsonl and items/summary.json; return the summary."""
    try:
        run = read_label_run(labels_dir)
    except LabelRunError as err:
        raise DatasetTypesError(str(err)) from err
    mapped = map_types(run, pairs_with_text_hashes(pairs_path), read_keyed(types_path, "item_id"),
                       allow_missing)
    if not mapped.records:
        raise DatasetTypesError("no working backdoor has a type record; nothing to write")
    summary = items_summary(run, mapped, {"types": types_path, "pairs": pairs_path})
    (out_dir / ITEMS_DIR).mkdir(parents=True, exist_ok=True)
    rewrite_sorted(out_dir / FINAL_FILE, mapped.records, lambda r: r["item_id"])
    write_json(out_dir / ITEMS_DIR / ITEMS_SUMMARY, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        summary = build(Path(args.types), Path(args.pairs), Path(args.labels_dir),
                        Path(args.out_dir), args.allow_missing)
    except DatasetTypesError as err:
        log.error("stopped: %s", err)
        return 2
    if summary["missing_type_records"]:
        log.warning("%d working backdoors have no type record and are left out; Experiment A "
                    "stops on them", len(summary["missing_type_records"]))
    log.info("%d type records written (%s); merge rule fires: %s, trigger counts %s; "
             "analysis_label changed from the dataset run for %d", summary["n_items"],
             summary["by_split"], summary["merge"]["fires"], summary["merge"]["trigger_counts"],
             summary["dataset_type_run"]["analysis_label_changed"])
    return 0

