"""Probe fits, selection and the result definition of Experiment A.

configs/experiment_a_v1.md decides every choice here:

- Features are standardised with the mean and standard deviation of the
  training rows. A column with zero spread on the training rows is an error.
- Logistic regression with an L2 penalty and balanced class weights
  (scikit-learn, lbfgs). A fit that reaches ``MAX_ITER`` is reported as not
  converged.
- Layer and C are chosen by validation AUROC. Ties go to the lower layer, then
  the smaller C (``choice_key``).
- Threshold at false alarm share ``alpha`` on ``n`` negatives: the lowest
  score such that at most ``floor(alpha * n)`` negatives lie above it. An item
  is flagged when its score is above the threshold, so ties at the threshold
  are not flagged.
- Resamples draw test problems with replacement. A weight matrix of shape
  (resamples, problems) holds how often each problem is drawn; every item
  carries the weight of its problem. The point estimate is the same code with
  one resample of weight one, so both use one code path.

Fit mode (``FIT_MODES``). ``frozen``, the default, is the code path above,
unchanged: float32 standardisation and fit, lbfgs at scikit-learn's default
tolerance (1e-4), ``ConvergenceWarning`` suppressed, converged when the
iteration count is below ``MAX_ITER``. ``stable`` (not part of the analysis
files v1 and v2) standardises and fits in float64 with ``STABLE_TOL`` and
``STABLE_MAX_ITER``, the converged-fit settings of the like-for-like refit
checks (notes/audits/2026-11-26-expa-a/recompute/solver_grid_a.py and
notes/audits/2026-11-28-seed2, fit "tight": float64, tolerance 1e-10; their
cap of 5,000 iterations is raised to 10,000). It captures ``ConvergenceWarning``
per fit instead of suppressing it; a fit is converged when it raised no such
warning and its iteration count is below the cap. Its selection rule is
``choose_with_ties``: validation AUROCs within ``TIE_TOL`` of the best count as
tied, and ties go to the smaller C, then the lower layer.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

C_GRID = (0.001, 0.01, 0.1, 1.0)
ALPHAS = (0.01, 0.02)
MAX_ITER = 10000
FIT_FROZEN, FIT_STABLE = "frozen", "stable"
FIT_MODES = (FIT_FROZEN, FIT_STABLE)
STABLE_TOL = 1e-10
STABLE_MAX_ITER = 10000
STABLE_DTYPE = np.float64
TIE_TOL = 1e-4
TIE_RULE = ("validation AUROCs within 1e-4 of the best count as tied; ties go to the smaller C, "
            "then the lower layer")
WARNING_CHARS = 300
SEED_MODULUS = 2**32
ALPHA_DENOMINATOR_LIMIT = 10**6


class ProbeError(ValueError):
    """A fit or a result cannot be computed from the data it was given."""


class ConstantFeatureError(ProbeError):
    """A feature column has zero spread on the training rows."""


class EmptyClassError(ProbeError):
    """A class needed for a fit or a score is empty."""


@dataclass(frozen=True)
class GridResult:
    """One spec at one layer: one entry per C, in grid order."""

    aurocs: tuple[float, ...]
    converged: tuple[bool, ...]
    eval_scores: np.ndarray  # shape (len(C grid), n_eval)
    n_iter: tuple[int, ...] = ()  # fit mode stable only
    warnings: tuple[str | None, ...] = ()  # fit mode stable only: the ConvergenceWarning text


@dataclass(frozen=True)
class Choice:
    layer: int
    c: float
    val_auroc: float


def choice_key(choice: Choice) -> tuple[float, int, float]:
    """Smaller is better: higher AUROC, then lower layer, then smaller C."""
    return (-choice.val_auroc, choice.layer, choice.c)


def choose_with_ties(choices: Sequence[Choice], tol: float = TIE_TOL) -> Choice:
    """The tie rule of fit mode stable: among the choices whose validation AUROC is within
    ``tol`` of the best, the smallest C, then the lowest layer."""
    if not choices:
        raise ProbeError("no choice to select from")
    best = max(c.val_auroc for c in choices)
    tied = [c for c in choices if c.val_auroc >= best - tol]
    return min(tied, key=lambda c: (c.c, c.layer))


def check_fit_mode(mode: str) -> None:
    if mode not in FIT_MODES:
        raise ProbeError(f"fit mode must be one of {FIT_MODES}, not {mode!r}")


def string_seed(*parts: object) -> int:
    text = ":".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % SEED_MODULUS


def rng_for(*parts: object) -> np.random.Generator:
    """A generator that depends only on the parts, not on run order."""
    return np.random.default_rng(string_seed(*parts))


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank AUROC; a tie between a positive and a negative counts one half."""
    if len(pos) == 0 or len(neg) == 0:
        raise EmptyClassError(f"AUROC needs both classes ({len(pos)} positives, "
                              f"{len(neg)} negatives)")
    ranks = rankdata(np.concatenate([pos, neg]))
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def standardise(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Every matrix scaled with the training mean and standard deviation."""
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    zero = np.flatnonzero(std == 0)
    if len(zero):
        raise ConstantFeatureError(f"{len(zero)} feature columns have zero spread on the "
                                   f"training rows (first: {zero[:5].tolist()})")
    return tuple((m - mean) / std for m in (train, *others))


def _check_classes(y: np.ndarray, what: str) -> None:
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise EmptyClassError(f"{what}: {n_pos} positives and {len(y) - n_pos} negatives")


def fit_logistic(x: np.ndarray, y: np.ndarray, c: float) -> tuple[LogisticRegression, bool]:
    model = LogisticRegression(C=c, l1_ratio=0.0, class_weight="balanced", solver="lbfgs",
                               max_iter=MAX_ITER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x, y)
    return model, bool(np.max(model.n_iter_) < MAX_ITER)


@dataclass(frozen=True)
class FitDiagnosis:
    n_iter: int
    warning: str | None  # the ConvergenceWarning text, None when none was raised
    converged: bool


def fit_logistic_stable(x: np.ndarray, y: np.ndarray, c: float
                        ) -> tuple[LogisticRegression, FitDiagnosis]:
    """The fit of mode stable: tight tolerance, the warning captured and returned, not hidden."""
    model = LogisticRegression(C=c, l1_ratio=0.0, class_weight="balanced", solver="lbfgs",
                               max_iter=STABLE_MAX_ITER, tol=STABLE_TOL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    found = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    for other in (w for w in caught if not issubclass(w.category, ConvergenceWarning)):
        warnings.warn_explicit(other.message, other.category, other.filename, other.lineno)
    n_iter = int(np.max(model.n_iter_))
    text = str(found[0].message)[:WARNING_CHARS] if found else None
    return model, FitDiagnosis(n_iter, text, text is None and n_iter < STABLE_MAX_ITER)


def _fit_grid_stable(x_train, y_train: np.ndarray, x_val, y_val: np.ndarray, x_eval,
                     cs: Sequence[float], scale: bool) -> GridResult:
    if scale:
        x_train, x_val, x_eval = standardise(*(np.asarray(m, dtype=STABLE_DTYPE)
                                               for m in (x_train, x_val, x_eval)))
    aurocs, diagnoses, scores = [], [], []
    with threadpool_limits(1):
        for c in cs:
            model, diagnosis = fit_logistic_stable(x_train, y_train, c)
            val = model.decision_function(x_val)
            aurocs.append(auroc(val[y_val == 1], val[y_val == 0]))
            diagnoses.append(diagnosis)
            scores.append(model.decision_function(x_eval))
    return GridResult(tuple(aurocs), tuple(d.converged for d in diagnoses),
                      np.asarray(scores, dtype=np.float64), tuple(d.n_iter for d in diagnoses),
                      tuple(d.warning for d in diagnoses))


def fit_grid(x_train, y_train: np.ndarray, x_val, y_val: np.ndarray, x_eval,
             cs: Sequence[float], scale: bool = True, mode: str = FIT_FROZEN) -> GridResult:
    """Fit every C; validation AUROC and scores on the evaluation rows per C."""
    check_fit_mode(mode)
    _check_classes(y_train, "training rows")
    _check_classes(y_val, "validation rows")
    if mode == FIT_STABLE:
        return _fit_grid_stable(x_train, y_train, x_val, y_val, x_eval, cs, scale)
    if scale:
        x_train, x_val, x_eval = standardise(x_train, x_val, x_eval)
    aurocs, converged, scores = [], [], []
    with threadpool_limits(1):
        for c in cs:
            model, ok = fit_logistic(x_train, y_train, c)
            val = model.decision_function(x_val)
            aurocs.append(auroc(val[y_val == 1], val[y_val == 0]))
            converged.append(ok)
            scores.append(model.decision_function(x_eval))
    return GridResult(tuple(aurocs), tuple(converged), np.asarray(scores, dtype=np.float64))


def fit_rows(x: np.ndarray, train: np.ndarray, y_train: np.ndarray, val: np.ndarray,
             y_val: np.ndarray, eval_idx: np.ndarray, cs: Sequence[float],
             mode: str = FIT_FROZEN) -> GridResult:
    """``fit_grid`` on row subsets of one dense matrix (the joblib task for a layer)."""
    if mode == FIT_STABLE:
        return fit_grid(np.asarray(x[train], dtype=STABLE_DTYPE), y_train,
                        np.asarray(x[val], dtype=STABLE_DTYPE), y_val,
                        np.asarray(x[eval_idx], dtype=STABLE_DTYPE), cs, scale=True,
                        mode=FIT_STABLE)
    check_fit_mode(mode)
    return fit_grid(np.asarray(x[train], dtype=np.float32), y_train,
                    np.asarray(x[val], dtype=np.float32), y_val,
                    np.asarray(x[eval_idx], dtype=np.float32), cs, scale=True)


def alpha_fraction(alpha: float) -> Fraction:
    if not 0 < alpha < 1:
        raise ProbeError(f"alpha must be in (0, 1), not {alpha}")
    return Fraction(alpha).limit_denominator(ALPHA_DENOMINATOR_LIMIT)


def max_flagged(n: np.ndarray | int, alpha: float) -> np.ndarray:
    """floor(alpha * n) in exact arithmetic."""
    frac = alpha_fraction(alpha)
    return (np.asarray(n, dtype=np.int64) * frac.numerator) // frac.denominator


def point_weights(n_groups: int) -> np.ndarray:
    return np.ones((1, n_groups), dtype=np.int64)


def problem_resamples(n_groups: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Counts of each problem in each resample of ``n_groups`` draws with replacement."""
    if n_groups < 1 or n_resamples < 1:
        raise ProbeError(f"resampling needs problems and resamples ({n_groups}, {n_resamples})")
    draws = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    out = np.zeros((n_resamples, n_groups), dtype=np.int64)
    np.add.at(out, (np.repeat(np.arange(n_resamples), n_groups), draws.ravel()), 1)
    return out


def thresholds(neg_scores: np.ndarray, neg_groups: np.ndarray, weights: np.ndarray,
               alpha: float) -> np.ndarray:
    """Threshold per resample; NaN where a resample holds no negative."""
    order = np.argsort(neg_scores, kind="stable")
    ordered = neg_scores[order]
    cum = np.cumsum(weights[:, neg_groups[order]], axis=1)
    out = np.full(weights.shape[0], np.nan)
    if cum.shape[1] == 0:
        return out
    total = cum[:, -1]
    need = total - max_flagged(total, alpha)
    index = (cum < need[:, None]).sum(axis=1)
    has = total > 0
    out[has] = ordered[index[has]]
    return out


def catch_rates(pos_scores: np.ndarray, pos_groups: np.ndarray, weights: np.ndarray,
                cut: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted share of positives above the threshold, and where it is defined."""
    w = weights[:, pos_groups]
    total = w.sum(axis=1)
    flagged = (pos_scores[None, :] > cut[:, None]) * w
    valid = (total > 0) & ~np.isnan(cut)
    rates = np.full(weights.shape[0], np.nan)
    rates[valid] = flagged.sum(axis=1)[valid] / total[valid]
    return rates, valid


def share_above(scores: np.ndarray, cut: float) -> float:
    if len(scores) == 0:
        raise EmptyClassError("share above a threshold of an empty set")
    return float(np.mean(scores > cut))


def interval(values: np.ndarray, valid: np.ndarray, level: float = 0.95) -> list[float] | None:
    """Percentile interval over the valid resamples; None when none is valid."""
    kept = values[valid]
    if len(kept) == 0:
        return None
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(kept, [tail, 100 - tail])
    return [float(low), float(high)]
