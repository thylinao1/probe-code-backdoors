"""Purity supplement of the ladder (``pcb.probe_ladder``): the same metrics on pure positives.

EXPLORATORY PILOT: not evidence. A supplement beside the headline cells; nothing here changes them.

The strict leave-one-kind-out rule cleans the fit side only: a test positive of final kind k may
still have been named another kind by one labeller (``any_kinds`` holds more than k). Here the test
positives are made pure, the negatives stay as they are, and the metrics are those of the ladder
(``probe_ladder_eval.target_metrics``: AUROC, within-problem AUROC and catch rates, on the same
resamples).

- LOTO-W(k) and LOTO-WF(k): positives of kind k whose ``any_kinds`` is exactly [k].
- ONE-W(j) and ONE-WF(j): positives of the other five kinds pooled, dropping those whose
  ``any_kinds`` contains j.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pcb import probe_ladder_eval as le
from pcb.probe_ladder_cells import LOTO, ONE, Condition
from pcb.probe_ladder_data import LadderTable

PURITY_READINGS = ("mean", "ema_max")
PURITY_FAMILIES = (LOTO, ONE)


def has_purity(cond: Condition) -> bool:
    return cond.family in PURITY_FAMILIES


def purity_target(cond: Condition) -> str:
    """The target the supplement reads: kind k (LOTO), the other five kinds pooled (ONE)."""
    return cond.kind if cond.family == LOTO else le.TARGET_OTHERS


def pure_masks(table: LadderTable, cond: Condition) -> tuple[np.ndarray, np.ndarray]:
    """Row masks of (every positive of the target, its pure positives)."""
    base = le.target_mask(table, purity_target(cond), cond)
    if cond.family == LOTO:
        return base, base & (table.touches.sum(axis=1) == 1)
    return base, base & ~table.touches_kind(cond.kind)


def purity_block(table: LadderTable, scores: Sequence[le.DealScores], cond: Condition,
                 alphas: Sequence[float], ones: np.ndarray, weights: np.ndarray
                 ) -> dict[str, Any]:
    """The metrics of the pure positives of one condition and reading, with the counts."""
    every, pure = pure_masks(table, cond)
    parts = le.parts_of(table, scores, ones, weights)
    metrics = le.target_metrics(table, scores, parts, pure, alphas, ones, weights)
    return {"target": purity_target(cond), "n_positives": int(every.sum()),
            "n_pure_positives": int(pure.sum()),
            "pure": {name: boot.summary() for name, boot in metrics.items()}}
