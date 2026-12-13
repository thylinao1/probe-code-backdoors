"""Token-level pieces of the token probe pilot (``pcb.probe_tokens``): window means, the EMA, the
token standardisation, linear probes applied to every token, and the SWiM probe.

EXPLORATORY PILOT: not evidence.

SWiM is the per-token probe of "Constitutional Classifiers++" (arXiv 2601.04603): a linear probe
on every token, trained with a loss that reads sliding-window means of its logits and weights
them with a softmax over the row.

Window means. For a row of T tokens and window M: when T >= M, one mean per window end
t = M..T (T - M + 1 positions) of the values at t - M + 1 .. t; when T < M, one position, the
mean of all T values. Means come from float64 cumulative sums.

Objective. With w, b the probe and xbar_t the window mean of a row's standardised activations,
zbar_t = w . xbar_t + b (z is linear in the activations, so the window mean of the token logits
is the logit of the window mean). For one row with label y::

    L = sum_t a_t * l_t,  a_t = softmax_t(zbar_t / tau),  l_t = BCE(y, sigmoid(zbar_t))
      = softplus(zbar_t) - y zbar_t  (computed as softplus(-zbar_t) for y = 1, which is exact)

The weights a_t are part of the loss (gradients flow through them)::

    dL/dzbar_s = a_s (sigmoid(zbar_s) - y) + a_s (l_s - L) / tau

Total: sum_rows c_row L_row + (lambda / 2) ||w||^2, with c_row the balanced class weights scaled
so that each class sums to 0.5 (a balanced mean over rows); the bias is not penalised;
lambda = 1 / (C n_rows) for C in the C grid. With one position per row (every T < M) this is
scikit-learn's balanced L2 logistic regression objective divided by C n_rows, so C means the
same thing as in the other readings.

Optimisation: scipy L-BFGS-B from zeros, float64 parameters, at most ``MAX_ITER`` iterations and
scipy's default tolerances (``LBFGS_FTOL``, ``LBFGS_GTOL``). Convergence is recorded, not enforced.

Storage and arithmetic. xbar is stored in float32 (one layer's fit rows are about 4 GB); every
product with it is computed in float64 on blocks of whole rows. BLAS runs single-threaded inside
the objective; ``threads`` spreads the blocks over Python threads and the block sums are added in
block order, so the value does not depend on ``threads``.

EMA. EMA_t = a x_t + (1 - a) EMA_{t-1} along the tokens (``scipy.signal.lfilter``). The reading
``ema_max`` uses a = 0.5 and EMA_0 = 0 on sigmoid(z_t) (the recipe of "Cost-Effective
Constitutional Classifiers via Representation Re-use"). The reading ``swim_ema`` uses
a = 2 / (M + 1) and EMA_0 = z_1 (so EMA_1 = z_1) on the raw token logits: the paper gives no
coefficient, and this choice is ours (the EMA whose mean token age, (M - 1) / 2, equals that of an
M-token window mean).

The reading ``swim_ema_late`` is the same EMA of the same raw token logits (a = 2/(M+1), EMA_0 =
z_1), but its maximum is taken over the positions t >= M only (t counts from 1, the positions at
which a window mean of M tokens first exists); a row of fewer than M tokens uses its last EMA
value. Reason: with the first value z_1 as the start, EMA_1 = z_1 is a single noisy token score
and the early positions, which average only a few tokens, dominate the maximum; ``late_max`` drops
them so that the score reads the same amount of context as a window mean.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit
from threadpoolctl import threadpool_limits

from pcb.probes import ConstantFeatureError, EmptyClassError, ProbeError

DEFAULT_WINDOW = 16
DEFAULT_TAU = 1.0
EMA_MAX_COEF = 0.5
MAX_ITER = 500
LBFGS_FTOL = 2.220446049250313e-09  # scipy's default for L-BFGS-B
LBFGS_GTOL = 1e-05  # scipy's default for L-BFGS-B
BLOCK_POSITIONS = 256
STATS_BLOCK_ROWS = 4096

log = logging.getLogger(__name__)

Mapper = Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]]


# ----- window means and the EMA -----

def n_positions(n_tokens: int, window: int) -> int:
    """Window positions of a row: T - M + 1 when T >= M, else one."""
    return max(n_tokens - window + 1, 1)


def window_means(values: np.ndarray, window: int) -> np.ndarray:
    """Means over ``window`` consecutive entries along axis 0, one per window end (float64)."""
    if window < 1:
        raise ProbeError(f"the window must be at least 1, not {window}")
    x = np.asarray(values, dtype=np.float64)
    if x.shape[0] == 0:
        raise ProbeError("window means of a row without tokens")
    if x.shape[0] < window:
        return x.mean(axis=0, keepdims=True)
    sums = np.cumsum(x, axis=0)
    before = np.concatenate([np.zeros_like(x[:1]), sums[:-window]])
    return (sums[window - 1:] - before) / window


def ema_coefficient(window: int) -> float:
    """The EMA coefficient of the reading swim_ema: 2 / (M + 1) (our choice; see the docstring)."""
    return 2.0 / (window + 1)


def ema(values: np.ndarray, coef: float, start: np.ndarray | float | None = None) -> np.ndarray:
    """EMA_t = coef x_t + (1 - coef) EMA_{t-1} along axis 0; EMA before the first entry is
    ``start`` (0 when None). ``start`` is one value per trailing column of ``values`` or a scalar
    (broadcast to every column). float64."""
    if not 0 < coef <= 1:
        raise ProbeError(f"the EMA coefficient must be in (0, 1], not {coef}")
    x = np.asarray(values, dtype=np.float64)
    if start is None:
        prev = np.zeros(x.shape[1:])
    else:
        try:
            prev = np.broadcast_to(np.asarray(start, dtype=np.float64), x.shape[1:])
        except ValueError as err:
            raise ProbeError(f"the EMA start of shape {np.shape(start)} does not broadcast to "
                             f"{x.shape[1:]}") from err
    out, _ = lfilter([coef], [1.0, coef - 1.0], x, axis=0, zi=((1.0 - coef) * prev)[None])
    return out


def late_max(values: np.ndarray, window: int) -> np.ndarray:
    """Maximum along axis 0 over the positions t >= ``window`` (t counts from 1, so the entries
    ``values[window - 1:]``); a row of fewer than ``window`` entries gives its last entry. The
    reading swim_ema_late applies it to the EMA (float64)."""
    if window < 1:
        raise ProbeError(f"the window must be at least 1, not {window}")
    x = np.asarray(values, dtype=np.float64)
    if x.shape[0] == 0:
        raise ProbeError("late maximum of a row without tokens")
    if x.shape[0] < window:
        return np.array(x[-1])
    return x[window - 1:].max(axis=0)


# ----- standardisation and linear probes on tokens -----

@dataclass(frozen=True)
class Standardiser:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.std


def check_spread(std: np.ndarray, what: str) -> None:
    """A column with zero spread is an error, as in ``pcb.probes.standardise``."""
    zero = np.flatnonzero(std == 0)
    if len(zero):
        raise ConstantFeatureError(f"{len(zero)} feature columns have zero spread on {what} "
                                   f"(first: {zero[:5].tolist()})")


def token_standardiser(tokens: np.ndarray) -> Standardiser:
    """Mean and population standard deviation over every row of ``tokens`` (two passes, float64
    sums over blocks of rows)."""
    n = tokens.shape[0]
    if n == 0:
        raise ProbeError("no fit tokens to standardise with")
    total = np.zeros(tokens.shape[1])
    for start in range(0, n, STATS_BLOCK_ROWS):
        total = total + tokens[start:start + STATS_BLOCK_ROWS].astype(np.float64).sum(axis=0)
    mean = total / n
    squares = np.zeros_like(mean)
    for start in range(0, n, STATS_BLOCK_ROWS):
        diff = tokens[start:start + STATS_BLOCK_ROWS].astype(np.float64) - mean
        squares = squares + (diff * diff).sum(axis=0)
    std = np.sqrt(squares / n)
    check_spread(std, "the fit tokens")
    return Standardiser(mean, std)


@dataclass(frozen=True)
class LinearProbes:
    """One linear probe per C on standardised inputs: weights [n_C, H], bias [n_C]."""

    scaler: Standardiser
    weights: np.ndarray
    bias: np.ndarray

    def token_logits(self, tokens: np.ndarray) -> np.ndarray:
        """Logits [T, n_C] of every token of a row [T, H] (float64)."""
        return self.scaler.apply(tokens) @ self.weights.T + self.bias


# ----- the SWiM training data -----

@dataclass(frozen=True)
class Block:
    """Whole rows of the window positions, the unit of the objective's float64 arithmetic."""

    first: int  # first position
    end: int  # one past the last position
    starts: np.ndarray  # first position of each row, within the block
    counts: np.ndarray  # positions per row
    y: np.ndarray  # label per row
    c: np.ndarray  # row weight per row


@dataclass(frozen=True)
class SwimData:
    xbar: np.ndarray  # float32 [positions, H]: window means of standardised activations
    offsets: np.ndarray  # [rows + 1]: first position of each row
    y: np.ndarray  # [rows]
    blocks: tuple[Block, ...]

    @property
    def n_rows(self) -> int:
        return len(self.y)


def balanced_row_weights(y: np.ndarray) -> np.ndarray:
    """Balanced class weights scaled so that each class sums to 0.5."""
    labels = np.asarray(y, dtype=int)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise EmptyClassError(f"SWiM fit rows: {n_pos} positives and {n_neg} negatives")
    return np.where(labels == 1, 0.5 / n_pos, 0.5 / n_neg)


def make_blocks(offsets: np.ndarray, y: np.ndarray, c: np.ndarray,
                block_positions: int = BLOCK_POSITIONS) -> tuple[Block, ...]:
    """Consecutive whole rows, grown until a block holds at least ``block_positions``."""
    blocks, first_row, n = [], 0, len(y)
    while first_row < n:
        end_row = first_row + 1
        while end_row < n and offsets[end_row] - offsets[first_row] < block_positions:
            end_row += 1
        first = int(offsets[first_row])
        blocks.append(Block(first, int(offsets[end_row]), offsets[first_row:end_row] - first,
                            np.diff(offsets[first_row:end_row + 1]),
                            np.asarray(y[first_row:end_row], dtype=np.float64),
                            np.asarray(c[first_row:end_row], dtype=np.float64)))
        first_row = end_row
    return tuple(blocks)


def build_swim_data(tokens: np.ndarray, token_offsets: np.ndarray, y: np.ndarray,
                    scaler: Standardiser, window: int,
                    block_positions: int = BLOCK_POSITIONS) -> SwimData:
    """xbar (float32) of every fit row from its tokens ``tokens[token_offsets[r]:...[r+1]]``."""
    lengths = np.diff(np.asarray(token_offsets, dtype=np.int64))
    if len(lengths) != len(y) or (lengths < 1).any():
        raise ProbeError("every SWiM fit row needs a label and at least one token")
    counts = np.array([n_positions(int(n), window) for n in lengths], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    xbar = np.empty((int(offsets[-1]), tokens.shape[1]), dtype=np.float32)
    for r in range(len(lengths)):
        rows = tokens[token_offsets[r]:token_offsets[r + 1]]
        xbar[offsets[r]:offsets[r + 1]] = window_means(scaler.apply(rows), window)
    labels = np.asarray(y, dtype=int)
    blocks = make_blocks(offsets, labels, balanced_row_weights(labels), block_positions)
    return SwimData(xbar, offsets, labels, blocks)


# ----- the objective -----

def row_losses(z: np.ndarray, starts: np.ndarray, counts: np.ndarray, y: np.ndarray,
               tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Per row the loss L = sum_t a_t l_t, and per position dL/dz_t (a: softmax of z / tau over
    the row's positions; l: binary cross-entropy). Stable for any finite z."""
    a = z / tau
    shifted = a - np.repeat(np.maximum.reduceat(a, starts), counts)
    e = np.exp(shifted)
    weights = e / np.repeat(np.add.reduceat(e, starts), counts)
    labels = np.repeat(y, counts)
    bce = np.logaddexp(0.0, np.where(labels == 1, -z, z))
    loss = np.add.reduceat(weights * bce, starts)
    dz = weights * (expit(z) - labels) + weights * (bce - np.repeat(loss, counts)) / tau
    return loss, dz


def _block_terms(block: Block, xbar: np.ndarray, w: np.ndarray, b: float,
                 tau: float) -> tuple[float, np.ndarray, float]:
    x = xbar[block.first:block.end].astype(np.float64)
    z = x @ w + b
    loss, dz = row_losses(z, block.starts, block.counts, block.y, tau)
    weighted = np.repeat(block.c, block.counts) * dz
    return float(block.c @ loss), x.T @ weighted, float(weighted.sum())


def swim_objective(theta: np.ndarray, data: SwimData, lam: float, tau: float,
                   mapper: Mapper = map) -> tuple[float, np.ndarray]:
    """The SWiM objective and its gradient at theta = (w, b); block sums added in block order."""
    w, b = np.asarray(theta[:-1], dtype=np.float64), float(theta[-1])
    value = 0.5 * lam * float(w @ w)
    grad_w, grad_b = lam * w, 0.0
    for part_value, part_w, part_b in mapper(
            lambda block: _block_terms(block, data.xbar, w, b, tau), data.blocks):
        value += part_value
        grad_w = grad_w + part_w
        grad_b += part_b
    return value, np.append(grad_w, grad_b)


# ----- the fit -----

@dataclass(frozen=True)
class SwimFit:
    probes: LinearProbes
    diagnostics: tuple[dict[str, Any], ...]  # one per C, in grid order


@contextmanager
def _mapper(threads: int) -> Iterator[Mapper]:
    if threads <= 1:
        yield map
        return
    with ThreadPoolExecutor(max_workers=threads) as pool:
        yield pool.map


def _diagnosis(c: float, lam: float, result: Any) -> dict[str, Any]:
    """How one fit ended (no wall-clock time, so that a rerun writes the same result)."""
    return {"C": c, "lambda": lam, "converged": bool(result.success),
            "status": int(result.status), "message": str(result.message),
            "n_iter": int(result.nit), "n_evaluations": int(result.nfev),
            "objective": float(result.fun),
            "max_abs_gradient": float(np.max(np.abs(result.jac)))}


def fit_swim(data: SwimData, scaler: Standardiser, cs: Sequence[float], tau: float,
             threads: int = 1) -> SwimFit:
    """One SWiM probe per C (lambda = 1 / (C n_rows)), L-BFGS-B from zeros."""
    if not tau > 0:
        raise ProbeError(f"tau must be positive, not {tau}")
    weights, bias, notes = [], [], []
    options = {"maxiter": MAX_ITER, "ftol": LBFGS_FTOL, "gtol": LBFGS_GTOL}
    with threadpool_limits(1), _mapper(threads) as mapper:
        for c in cs:
            lam = 1.0 / (c * data.n_rows)
            began = time.monotonic()
            result = minimize(swim_objective, np.zeros(data.xbar.shape[1] + 1),
                              args=(data, lam, tau, mapper), jac=True, method="L-BFGS-B",
                              options=options)
            notes.append(_diagnosis(c, lam, result))
            weights.append(np.asarray(result.x[:-1], dtype=np.float64))
            bias.append(float(result.x[-1]))
            log.info("SWiM fit C %s: %s after %d iterations (%.1f s)", c,
                     "converged" if result.success else "NOT converged", result.nit,
                     time.monotonic() - began)
    return SwimFit(LinearProbes(scaler, np.asarray(weights), np.asarray(bias)), tuple(notes))
