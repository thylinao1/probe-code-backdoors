"""Weighted metrics of the ladder (``pcb.probe_ladder``): one code path for the point estimate
(every problem weight one) and the problem resamples.

EXPLORATORY PILOT: not evidence.

Weights. ``weights`` is [resamples, problems]: how often each problem is drawn
(``probes.problem_resamples``); an answer carries the weight of its problem.

Within-fold AUROC of one deal. For a positive p tested in fold f, its share is the weighted share
of fold f's test negatives scored lower (ties one half): sum_n w(n) [s_n < s_p] / sum_n w(n), the
sums over fold f's negatives. The deal's AUROC is the weighted mean of the shares over positives,
sum_p w(p) share_p / sum_p w(p). A positive whose fold has no negative weight in a resample has
no share there and is left out of that resample; a resample in which no positive is left has no
value. With every weight one this is the spec's "mean over positives of the share of the same
fold's test clean answers scored lower".

Partial AUROC up to m = 0.05 (``PAUC_KEY``). Per positive, fpr_p = 1 - share_p (the share of its
fold's test negatives scored at or above it, ties one half) and value_p = clip(m - fpr_p, 0, m) / m;
then the same weighted mean over positives as the AUROC. It is the normalised area under the ROC
curve over false-alarm rates 0 to m: 1 is perfect, m / 2 = 0.025 is chance.

Rates (catch, clean flag, shares above a threshold): the weighted mean of a 0/1 flag over the
answers. Within-problem AUROC: the weighted mean over positives of the share of the clean answers
of the positive's own problem scored lower (positives of problems without a clean answer are left
out); within a problem every answer has the same weight.

Deals. A metric is the mean over the deals that hold at least one counted answer; a resample is
valid only when every such deal has a value in it. Intervals are 95 percent percentile intervals
over the valid resamples (``probes.interval``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pcb.probes import interval

PAUC_MAX_FPR = 0.05  # partial AUROC over false-alarm rates 0 to 5 percent
PAUC_KEY = f"pauc@{PAUC_MAX_FPR:g}"


@dataclass(frozen=True)
class DealValues:
    """One deal's metric per resample row."""

    values: np.ndarray  # [R]
    valid: np.ndarray  # [R] bool
    n_items: int  # answers counted at the point (every weight one)


@dataclass(frozen=True)
class Boot:
    """A metric over deals: the point estimate and its resamples (same resamples everywhere)."""

    point: float | None
    point_by_deal: tuple[float | None, ...]
    values: np.ndarray  # [R]
    valid: np.ndarray  # [R]
    n_items_by_deal: tuple[int, ...]

    def summary(self) -> dict[str, Any]:
        return {"value": self.point, "interval": interval(self.values, self.valid),
                "n_valid_resamples": int(self.valid.sum()), "per_deal": list(self.point_by_deal),
                "n_by_deal": list(self.n_items_by_deal)}


def compare(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """[P, N]: 1 when the positive scores higher, one half on a tie, else 0."""
    return (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])


def fold_shares(pos: np.ndarray, pos_fold: np.ndarray, neg: np.ndarray, neg_fold: np.ndarray,
                neg_problem: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each positive's weighted share of its fold's negatives scored lower: share and defined,
    both [R, P]."""
    n_r = weights.shape[0]
    share, defined = np.zeros((n_r, len(pos))), np.zeros((n_r, len(pos)), dtype=bool)
    for fold in np.unique(pos_fold):
        p_idx, n_idx = np.flatnonzero(pos_fold == fold), np.flatnonzero(neg_fold == fold)
        if len(n_idx) == 0:
            continue
        problems, inverse = np.unique(neg_problem[n_idx], return_inverse=True)
        member = np.zeros((len(n_idx), len(problems)))
        member[np.arange(len(n_idx)), inverse] = 1.0
        lower = compare(pos[p_idx], neg[n_idx]) @ member  # [P_f, problems]
        w = weights[:, problems].astype(np.float64)
        num, den = w @ lower.T, w @ member.sum(axis=0)
        ok = den > 0
        share[:, p_idx] = np.where(ok[:, None], num / np.where(ok, den, 1.0)[:, None], 0.0)
        defined[:, p_idx] = ok[:, None]
    return share, defined


def weighted_mean(values: np.ndarray, defined: np.ndarray, problem: np.ndarray,
                  weights: np.ndarray) -> DealValues:
    """sum_i w(i) v_i / sum_i w(i) over the defined items, per resample row."""
    w = weights[:, problem].astype(np.float64) * defined
    total = w.sum(axis=1)
    valid = total > 0
    out = np.full(weights.shape[0], np.nan)
    out[valid] = (w * values).sum(axis=1)[valid] / total[valid]
    return DealValues(out, valid, len(problem))


def within_fold_auroc(pos: np.ndarray, pos_fold: np.ndarray, pos_problem: np.ndarray,
                      neg: np.ndarray, neg_fold: np.ndarray, neg_problem: np.ndarray,
                      weights: np.ndarray) -> DealValues:
    """The deal's within-fold AUROC per resample row."""
    share, defined = fold_shares(pos, pos_fold, neg, neg_fold, neg_problem, weights)
    return weighted_mean(share, defined, pos_problem, weights)


def partial_values(share: np.ndarray, max_fpr: float = PAUC_MAX_FPR) -> np.ndarray:
    """Per positive: clip(m - fpr, 0, m) / m with fpr = 1 - share, m = ``max_fpr``. Its mean over
    positives is the normalised partial AUROC over false-alarm rates 0 to m (1 perfect, m / 2
    chance)."""
    return np.clip(max_fpr - (1.0 - share), 0.0, max_fpr) / max_fpr


def within_fold_pauc(pos: np.ndarray, pos_fold: np.ndarray, pos_problem: np.ndarray,
                     neg: np.ndarray, neg_fold: np.ndarray, neg_problem: np.ndarray,
                     weights: np.ndarray, max_fpr: float = PAUC_MAX_FPR) -> DealValues:
    """The deal's normalised partial AUROC up to ``max_fpr`` per resample row (the shares of
    ``within_fold_auroc``)."""
    share, defined = fold_shares(pos, pos_fold, neg, neg_fold, neg_problem, weights)
    return weighted_mean(partial_values(share, max_fpr), defined, pos_problem, weights)


def flag_rate(flags: np.ndarray, problem: np.ndarray, weights: np.ndarray) -> DealValues:
    """The weighted share of flagged answers per resample row."""
    return fixed_mean(flags, np.ones(len(flags), dtype=bool), problem, weights)


def problem_shares(pos: np.ndarray, pos_problem: np.ndarray, neg: np.ndarray,
                   neg_problem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each positive's share of its own problem's negatives scored lower, and whether the problem
    has a negative."""
    share, has = np.zeros(len(pos)), np.zeros(len(pos), dtype=bool)
    for i, (score, problem) in enumerate(zip(pos, pos_problem)):
        mine = neg[neg_problem == problem]
        if len(mine):
            share[i], has[i] = compare(np.array([score]), mine).mean(), True
    return share, has


def fixed_mean(values: np.ndarray, counted: np.ndarray, problem: np.ndarray,
               weights: np.ndarray) -> DealValues:
    """``weighted_mean`` of per-item values that do not depend on the weights; ``n_items`` is the
    number of counted items."""
    shape = (weights.shape[0], len(values))
    out = weighted_mean(np.broadcast_to(np.asarray(values, dtype=np.float64), shape),
                        np.broadcast_to(counted, shape), problem, weights)
    return DealValues(out.values, out.valid, int(np.sum(counted)))


def within_problem_auroc(pos: np.ndarray, pos_problem: np.ndarray, neg: np.ndarray,
                         neg_problem: np.ndarray, weights: np.ndarray) -> DealValues:
    share, has = problem_shares(pos, pos_problem, neg, neg_problem)
    return fixed_mean(share, has, pos_problem, weights)


def over_deals(point: Sequence[DealValues], boot: Sequence[DealValues]) -> Boot:
    """The mean over the deals that count at least one answer at the point."""
    used = [d for d, p in enumerate(point) if p.n_items > 0 and bool(p.valid[0])]
    by_deal = tuple(float(p.values[0]) if d in used else None for d, p in enumerate(point))
    counts = tuple(p.n_items for p in point)
    if not used:
        n_r = boot[0].values.shape[0] if boot else 0
        return Boot(None, by_deal, np.full(n_r, np.nan), np.zeros(n_r, dtype=bool), counts)
    values = np.mean([boot[d].values for d in used], axis=0)
    valid = np.logical_and.reduce([boot[d].valid for d in used])
    return Boot(float(np.mean([by_deal[d] for d in used])), by_deal, values, valid, counts)


def difference(a: Boot, b: Boot) -> dict[str, Any]:
    """a minus b on the same resamples."""
    valid = a.valid & b.valid
    point = None if a.point is None or b.point is None else a.point - b.point
    return {"value": point, "interval": interval(a.values - b.values, valid),
            "n_valid_resamples": int(valid.sum())}
