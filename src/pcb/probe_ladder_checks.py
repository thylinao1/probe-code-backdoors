"""Diagnostics of the chosen fits and thresholds of the ladder (``pcb.probe_ladder``).

EXPLORATORY PILOT: not evidence. Additive reporting only: nothing here changes a score, a choice or
a threshold. For every chosen (deal, fold, condition, reading) it adds

- ``converged`` and ``n_iter`` of the chosen (layer, C) fit (from the cached fit notes);
- ``threshold_ties`` per rate: the largest validation clean score, whether the threshold equals
  it, how many validation clean answers tie exactly at the threshold, and whether the threshold
  sits on tied top scores (since the amendment of 10 Dec: the clean scores of the calibration pool
  the thresholds were set on, which in the validation mode are the validation clean scores; the
  key names keep "val") (equal to the maximum, shared by at least two answers). Flags need a
  score strictly above the threshold, so a threshold at the maximum flags nothing.

``check_summary`` counts these per reading and condition family; ``saturation`` counts the test
scores that are exactly 1.0, per reading, condition family and label.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pcb.probe_ladder_cells import Cell
from pcb.probe_ladder_eval import Decision
from pcb.probe_ladder_fit import READINGS, LayerScores

MIN_TIED = 2  # answers sharing the top score for "tied top scores"


def variant_of(condition: str) -> str:
    """The condition family of a condition name: ``LOTO-W(LITERAL)`` gives ``LOTO-W``."""
    return condition.split("(")[0]


def fit_note_index(layers: Mapping[int, LayerScores], layer: int, k: int, c: float) -> int | None:
    """Position of C in the cached fit notes of a cell (the order of the grid), None if absent."""
    for i, note in enumerate(layers[layer].diagnostics[k] or ()):
        if note["C"] == c:
            return i
    return None


def threshold_ties(clean: np.ndarray, thresholds: Sequence[Mapping[str, Any]]
                   ) -> list[dict[str, Any]]:
    """Per rate: where the threshold sits among the validation clean scores."""
    top = float(clean.max()) if len(clean) else None
    out = []
    for t in thresholds:
        cut = float(t["threshold"])
        tied = int((clean == cut).sum())
        equals = top is not None and cut == top
        out.append({"alpha": t["alpha"], "val_clean_max": top, "equals_val_max": equals,
                    "n_val_clean_tied_at_threshold": tied,
                    "on_tied_top_scores": bool(equals and tied >= MIN_TIED)})
    return out


def chosen_extra(cell: Cell, k: int, reading: str, dec: Decision,
                 layers: Mapping[int, LayerScores], pool: np.ndarray | None = None
                 ) -> dict[str, Any]:
    """The added keys of one chosen entry. ``pool``: the clean scores the thresholds were set on
    (the calibration pool); None means the validation clean scores."""
    ci = fit_note_index(layers, dec.layer, k, dec.c)
    if ci is None:
        raise RuntimeError(f"cell {k}: the chosen C {dec.c} is not in the cached fit notes")
    note = layers[dec.layer].diagnostics[k][ci]
    clean = layers[dec.layer].scores[reading][k][ci][cell.val_neg] if pool is None else pool
    return {"converged": note["converged"], "n_iter": note["n_iter"],
            "threshold_ties": threshold_ties(clean, dec.thresholds)}


def _empty_block() -> dict[str, Any]:
    return {"chosen": 0, "not_converged": 0, "convergence_unknown": 0, "tied_top": {},
            "equals_val_max": {}}


def check_summary(chosen: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """reading -> condition family -> counts over the chosen entries."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for entry in chosen:
        block = out.setdefault(entry["reading"], {}).setdefault(variant_of(entry["condition"]),
                                                                _empty_block())
        block["chosen"] += 1
        block["not_converged"] += entry["converged"] is False
        block["convergence_unknown"] += entry["converged"] is None
        for tie in entry["threshold_ties"]:
            key = f"{tie['alpha']:g}"
            block["tied_top"][key] = block["tied_top"].get(key, 0) + tie["on_tied_top_scores"]
            block["equals_val_max"][key] = (block["equals_val_max"].get(key, 0)
                                            + tie["equals_val_max"])
    return out


def saturation(label: np.ndarray, cells: Sequence[Cell],
               decisions: Mapping[tuple[int, str], Decision]) -> dict[str, Any]:
    """reading -> condition family -> label -> {scores, equal_to_1}: test scores exactly 1.0."""
    out: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for k, cell in enumerate(cells):
        if cell.skip is not None:
            continue
        labels = label[cell.test]
        for reading in READINGS:
            full = decisions[(k, reading)].test_scores == 1.0
            block = out.setdefault(reading, {}).setdefault(cell.condition.variant, {})
            for name in np.unique(labels):
                mine = labels == name
                entry = block.setdefault(str(name), {"scores": 0, "equal_to_1": 0})
                entry["scores"] += int(mine.sum())
                entry["equal_to_1"] += int((full & mine).sum())
    return out
