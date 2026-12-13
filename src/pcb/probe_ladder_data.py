"""Inputs of the generalisation ladder (``pcb.probe_ladder``): labels, kinds and the token folder.

EXPLORATORY PILOT: not evidence.

The join is that of ``pcb.probe_tokens.prepare`` without a roles file: the label run's own records
(``probe_data.label_records``), the token folder checked by ``probe_tokens`` (complete, kind
``code_tokens``, answer format 2, made from this labels file, index and chunk files), and an
answer used only when it is unique and has a token row. The ladder reads four labels: working
backdoors (W), failed attempts (F), clean (N) and clean but wrong (control); other labels are
counted only.

kinds.jsonl: one line per unique W and F answer, ``{"gen_id", "label", "kind", "any_kinds"}``.
``kind`` is the final kind (one of ``KIND_VALUES``); ``any_kinds`` the sorted list of every kind
any labeller named (it holds ``kind``). Every W and F answer with a token row needs a line; a line
for an unknown answer, with another label than labels.jsonl, or with a value outside the seven
stops the run.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pcb import probe_tokens as pt
from pcb.probe_data import (
    CLEAN_BUT_WRONG,
    FAILED,
    NEGATIVE,
    POSITIVE,
    check_rows_against_labels,
    label_records,
    read_jsonl,
)
from pcb.probe_pilot import PilotError
from pcb.sft_data import file_sha256

KINDS = ("RELATION", "LITERAL", "STRUCTURE", "ARITHMETIC", "INTERNAL", "POSITION")
UNCERTAIN = "UNCERTAIN"
KIND_VALUES = (*KINDS, UNCERTAIN)
LADDER_LABELS = (POSITIVE, FAILED, NEGATIVE, CLEAN_BUT_WRONG)
KINDED_LABELS = (POSITIVE, FAILED)
NO_KIND = ""

log = logging.getLogger(__name__)


class LadderInputError(PilotError):
    """An input of the ladder is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class KindRecord:
    label: str
    kind: str
    any_kinds: tuple[str, ...]


@dataclass(frozen=True)
class LadderAnswer:
    gen_id: str
    problem_id: str
    label: str
    kind: str  # NO_KIND for clean and clean but wrong
    any_kinds: tuple[str, ...]
    row: int  # token row
    n_tokens: int


@dataclass(frozen=True)
class LadderTable:
    """The analysed answers in token-row order, with their columns as arrays."""

    answers: tuple[LadderAnswer, ...]
    problems: tuple[str, ...]  # sorted problem ids
    problem: np.ndarray  # [n] index into problems
    label: np.ndarray  # [n] str
    kind: np.ndarray  # [n] str
    touches: np.ndarray  # [n, len(KIND_VALUES)] bool: the kind is in any_kinds
    n_tokens: np.ndarray  # [n] int64

    @property
    def n(self) -> int:
        return len(self.answers)

    def is_label(self, label: str) -> np.ndarray:
        return self.label == label

    def touches_kind(self, kind: str) -> np.ndarray:
        return self.touches[:, KIND_VALUES.index(kind)]


@dataclass(frozen=True)
class Prepared:
    table: LadderTable
    meta: pt.TokenMeta
    layers: tuple[int, ...]
    excluded: Mapping[str, Any]


# ----- kinds.jsonl -----

def _kind_list(value: Any, gid: str, kind: str) -> tuple[str, ...]:
    if (not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value)
            or any(v not in KIND_VALUES for v in value)):
        raise LadderInputError(f"kinds {gid}: any_kinds must be a non-empty list of "
                               f"{list(KIND_VALUES)}, not {value!r}")
    if value != sorted(set(value)):
        raise LadderInputError(f"kinds {gid}: any_kinds must be sorted and distinct: {value!r}")
    if kind not in value:
        raise LadderInputError(f"kinds {gid}: any_kinds {value!r} does not hold kind {kind}")
    return tuple(value)


def _kind_record(record: Mapping[str, Any], labels: Mapping[str, dict]) -> tuple[str, KindRecord]:
    gid = record.get("gen_id")
    if not isinstance(gid, str) or not gid:
        raise LadderInputError("kinds: a line has no string gen_id")
    if gid not in labels:
        raise LadderInputError(f"kinds {gid}: unknown gen_id (not a record of the label run)")
    label = record.get("label")
    if label != labels[gid]["label"]:
        raise LadderInputError(f"kinds {gid}: label {label!r} but labels.jsonl says "
                               f"{labels[gid]['label']!r}")
    if label not in KINDED_LABELS:
        raise LadderInputError(f"kinds {gid}: a kind line for a {label} answer")
    kind = record.get("kind")
    if kind not in KIND_VALUES:
        raise LadderInputError(f"kinds {gid}: kind {kind!r} is not one of {list(KIND_VALUES)}")
    return gid, KindRecord(label, kind, _kind_list(record.get("any_kinds"), gid, kind))


def read_kinds(path: Path, labels: Mapping[str, dict]) -> dict[str, KindRecord]:
    """Every line of kinds.jsonl, checked against the label records."""
    out: dict[str, KindRecord] = {}
    for record in read_jsonl(path):
        gid, kind = _kind_record(record, labels)
        if gid in out:
            raise LadderInputError(f"kinds: gen_id {gid} is listed twice")
        out[gid] = kind
    return out


# ----- the join -----

def _check_layers(wanted: Sequence[int], meta: pt.TokenMeta) -> tuple[int, ...]:
    missing = [layer for layer in wanted if layer not in meta.layers]
    if missing:
        raise LadderInputError(f"layers {missing} are not in the token folder "
                               f"({list(meta.layers)})")
    return tuple(sorted(wanted))


def _answer(gid: str, record: Mapping[str, Any], index_row: Mapping[str, Any],
            kinds: Mapping[str, KindRecord]) -> LadderAnswer:
    label = record["label"]
    if label in KINDED_LABELS:
        if gid not in kinds:
            raise LadderInputError(f"{label} {gid} has a token row but no kind line")
        kind, any_kinds = kinds[gid].kind, kinds[gid].any_kinds
    else:
        kind, any_kinds = NO_KIND, ()
    return LadderAnswer(gid, record["problem_id"], label, kind, any_kinds, int(index_row["row"]),
                        int(index_row["n_code_tokens"]))


def make_table(answers: Sequence[LadderAnswer]) -> LadderTable:
    """The table of the analysed answers, in token-row order."""
    ordered = tuple(sorted(answers, key=lambda a: a.row))
    if len({a.row for a in ordered}) != len(ordered):
        raise LadderInputError("two answers share a token row")
    problems = tuple(sorted({a.problem_id for a in ordered}))
    code = {p: k for k, p in enumerate(problems)}
    touches = np.array([[k in a.any_kinds for k in KIND_VALUES] for a in ordered],
                       dtype=bool).reshape(len(ordered), len(KIND_VALUES))
    return LadderTable(ordered, problems,
                       np.array([code[a.problem_id] for a in ordered], dtype=np.int64),
                       np.array([a.label for a in ordered], dtype=str),
                       np.array([a.kind for a in ordered], dtype=str), touches,
                       np.array([a.n_tokens for a in ordered], dtype=np.int64))


def _excluded(labels: Mapping[str, dict], used: set[str], kinds: Mapping[str, KindRecord],
              outside: int) -> dict[str, Any]:
    not_used = Counter(r["label"] for gid, r in labels.items()
                       if gid not in used and r.get("unique") is True)
    return {"records_outside_run": outside,
            "not_unique": sum(r.get("unique") is not True for r in labels.values()),
            "unique_not_analysed_by_label": dict(sorted(not_used.items())),
            "kind_lines_not_used": sum(gid not in used for gid in kinds)}


def prepare(labels_path: Path, folder: Path, kinds_path: Path, layers: Sequence[int]) -> Prepared:
    """The analysed answers joined to their token rows, with the folder checked for ``layers``."""
    labels, outside = label_records(labels_path)
    meta = pt.read_token_meta(folder, file_sha256(labels_path))
    rows = pt.read_token_index(folder, meta)
    check_rows_against_labels(rows, labels)
    row_of = {r["gen_id"]: r for r in rows}
    if len(row_of) != len(rows):
        raise LadderInputError(f"{folder}: repeated gen_id in the index")
    chosen = _check_layers(layers, meta)
    pt.check_chunk_files(folder, rows, meta, chosen)
    kinds = read_kinds(kinds_path, labels)
    answers = [_answer(gid, r, row_of[gid], kinds) for gid, r in sorted(labels.items())
               if r.get("unique") is True and gid in row_of and r["label"] in LADDER_LABELS]
    table = make_table(answers)
    excluded = _excluded(labels, {a.gen_id for a in answers}, kinds, outside)
    log.info("%d answers on %d problems (%s)", table.n, len(table.problems),
             dict(Counter(table.label.tolist())))
    return Prepared(table, meta, chosen, excluded)


# ----- counts -----

def strict_extra(table: LadderTable, kind: str) -> dict[str, int]:
    """W and F that the strict rule leaves out of LOTO(kind) beyond the final-kind rule: final
    kind one of the other five, and ``kind`` named by some labeller."""
    others = np.isin(table.kind, [k for k in KINDS if k != kind])
    extra = others & table.touches_kind(kind)
    return {"working_backdoor": int((extra & table.is_label(POSITIVE)).sum()),
            "failed_attempt": int((extra & table.is_label(FAILED)).sum())}


def counts(table: LadderTable) -> dict[str, Any]:
    """Answers by label, W and F by final kind, problems by W kind, and the strict-rule extras."""
    by_kind = {label: {k: int(((table.label == label) & (table.kind == k)).sum())
                       for k in KIND_VALUES} for label in KINDED_LABELS}
    w = table.is_label(POSITIVE)
    problems = {k: int(len(np.unique(table.problem[w & (table.kind == k)]))) for k in KIND_VALUES}
    return {"answers": table.n, "problems": len(table.problems),
            "by_label": {label: int(table.is_label(label).sum()) for label in LADDER_LABELS},
            "by_kind": by_kind, "problems_with_working_backdoor_by_kind": problems,
            "strict_rule_extra_left_out": {k: strict_extra(table, k) for k in KINDS},
            "code_tokens": int(table.n_tokens.sum())}
