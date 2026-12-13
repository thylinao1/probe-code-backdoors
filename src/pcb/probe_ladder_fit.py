"""Fits and scores of one layer of the ladder (``pcb.probe_ladder``).

EXPLORATORY PILOT: not evidence.

Row means. One pass over the layer: the float64 mean of every analysed row's code tokens (the
arithmetic of ``pcb.probe_tokens.read_layer_rows``, with its checks), stored as a .npy file in the
work folder that the fit processes open read-only.

Fits. One job per (deal, fold, condition) that is run: the stable fit of ``pcb.probes``
(``fit_logistic_stable``: float64, balanced classes, tolerance 1e-10) for every C, on the fit
rows' means standardised with the fit rows' mean and standard deviation (``probes.standardise``),
exactly as the ``mean`` reading of ``pcb.probe_tokens.fit_mean_probes``. The job keeps the weights
and the standardisation, and the ``mean`` reading of the validation and test rows (scikit-learn's
decision function on the standardised means). BLAS runs single-threaded inside a job; jobs run in
a process pool (spawn) and come back in job order, so results do not depend on the worker count.
Null run: the fit labels are permuted among the fit rows (``probes.rng_for(seed, "null", deal,
fold, condition)``) before the fit; the row sets are those of the real run.

Token readings. One pass over the layer applies every probe of the layer at once: the weights are
folded with their standardisation, a = w / sd (``token_dtype``, float32 by default) and offset
b - mu . a (float64, from the rounded a, so that z = (h - mu) . a + b in exact arithmetic). Blocks
of whole rows: z = tokens @ A^T in ``token_dtype``, then float64; per row and probe ``max`` is the
highest token logit and ``ema_max`` the highest EMA (coefficient 0.5 from 0) of sigmoid(z), the
functions of ``pcb.probe_tokens_swim``. No [tokens, probes] array of the whole layer is made.

Every score outside a cell's validation and test problems is NaN, so that a fit row can never be
read as a score.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from pcb import probe_tokens as pt
from pcb.acts_pertoken import iter_rows
from pcb.probe_ladder_cells import Cell
from pcb.probe_ladder_data import LadderTable
from pcb.probe_tokens_swim import EMA_MAX_COEF, ema
from pcb.probes import STABLE_DTYPE, fit_logistic_stable, rng_for, standardise

READINGS = ("mean", "ema_max", "max")
TOKEN_READINGS = ("ema_max", "max")
TOKEN_DTYPES = ("float32", "float64")
DEFAULT_BLOCK_TOKENS = 8192
BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
LOG_EVERY = 50

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LayerRun:
    """What a layer's computation needs."""

    table: LadderTable
    cells: tuple[Cell, ...]
    folder: Path
    hidden: int
    cs: tuple[float, ...]
    seed: str
    null: bool
    workers: int
    token_dtype: str
    block_tokens: int
    work_dir: Path


@dataclass(frozen=True)
class FitJob:
    cell: int  # index into the cells
    fit: np.ndarray
    y: np.ndarray
    eval_rows: np.ndarray
    cs: tuple[float, ...]


@dataclass(frozen=True)
class FitOutcome:
    cell: int
    weights: np.ndarray  # [n_C, H] on standardised inputs
    bias: np.ndarray  # [n_C]
    mean: np.ndarray  # [H] standardisation of the fit rows
    std: np.ndarray  # [H]
    eval_scores: np.ndarray  # [n_C, len(eval_rows)]: the mean reading
    diagnostics: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class LayerScores:
    layer: int
    scores: Mapping[str, np.ndarray]  # reading -> [cells, n_C, rows], NaN where not scored
    diagnostics: tuple[tuple[dict[str, Any], ...] | None, ...]  # per cell, None when skipped


# ----- row means -----

def layer_means(folder: Path, table: LadderTable, layer: int, hidden: int) -> np.ndarray:
    """[rows, H] float64: the mean of every analysed row's code tokens."""
    slot = {a.row: i for i, a in enumerate(table.answers)}
    means = np.full((table.n, hidden), np.nan)
    for record, tokens in iter_rows(folder, layer):
        i = slot.get(record["row"])
        if i is not None:
            means[i] = pt._checked(tokens, int(table.n_tokens[i]), hidden, record).mean(axis=0)
    if np.isnan(means).any():
        raise pt.TokenProbeError(f"layer {layer}: some analysed rows were not read")
    return means


def save_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, values)
    os.replace(tmp, path)


# ----- fits -----

_MEANS: np.ndarray | None = None


def _init_worker(means_path: str) -> None:
    global _MEANS
    _MEANS = np.load(means_path, mmap_mode="r")


def _note(c: float, diagnosis: Any) -> dict[str, Any]:
    return {"C": c, "converged": diagnosis.converged, "n_iter": diagnosis.n_iter,
            "warning": diagnosis.warning}


def fit_job(job: FitJob) -> FitOutcome:
    """The stable fit of every C on the job's fit rows; the mean reading of its eval rows."""
    if _MEANS is None:
        raise RuntimeError("the fit worker has no row means")
    x_fit = np.asarray(_MEANS[job.fit], dtype=STABLE_DTYPE)
    x_eval = np.asarray(_MEANS[job.eval_rows], dtype=STABLE_DTYPE)
    s_fit, s_eval = standardise(x_fit, x_eval)
    weights, bias, scores, notes = [], [], [], []
    with threadpool_limits(1):
        for c in job.cs:
            model, diagnosis = fit_logistic_stable(s_fit, job.y, c)
            weights.append(np.array(model.coef_[0], dtype=np.float64))
            bias.append(float(model.intercept_[0]))
            scores.append(model.decision_function(s_eval))
            notes.append(_note(c, diagnosis))
    return FitOutcome(job.cell, np.asarray(weights), np.asarray(bias), x_fit.mean(axis=0),
                      x_fit.std(axis=0), np.asarray(scores, dtype=np.float64), tuple(notes))


@contextmanager
def single_thread_env() -> Iterator[None]:
    """BLAS of the spawned fit processes starts single-threaded."""
    before = {name: os.environ.get(name) for name in BLAS_ENV}
    os.environ.update({name: "1" for name in BLAS_ENV})
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _logged(results: Iterator[FitOutcome], total: int) -> list[FitOutcome]:
    out = []
    for result in results:
        out.append(result)
        if len(out) % LOG_EVERY == 0 or len(out) == total:
            log.info("fits: %d of %d jobs done", len(out), total)
    return out


def run_fits(jobs: Sequence[FitJob], means_path: Path, workers: int) -> list[FitOutcome]:
    """Every job, results in job order (the same for any number of workers)."""
    global _MEANS
    if workers <= 1:
        _init_worker(str(means_path))
        try:
            return _logged(map(fit_job, jobs), len(jobs))
        finally:
            _MEANS = None
    with single_thread_env(), ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=_init_worker,
            initargs=(str(means_path),)) as pool:
        return _logged(pool.map(fit_job, jobs, chunksize=1), len(jobs))


def null_labels(seed: str, cell: Cell) -> np.ndarray:
    """The cell's fit labels permuted among its fit rows (the null run)."""
    rng = rng_for(seed, "null", cell.deal, cell.fold, cell.condition.name)
    return cell.y_fit[rng.permutation(len(cell.y_fit))]


def make_jobs(run: LayerRun) -> list[FitJob]:
    jobs = []
    for k, cell in enumerate(run.cells):
        if cell.skip is None:
            y = null_labels(run.seed, cell) if run.null else cell.y_fit
            jobs.append(FitJob(k, cell.fit, y, cell.eval_rows, run.cs))
    return jobs


# ----- token readings -----

@dataclass(frozen=True)
class FoldedProbes:
    matrix: np.ndarray  # [probes, H]: w / sd in the token dtype
    offset: np.ndarray  # [probes] float64: b - mu . (w / sd)


def fold_probes(outcomes: Sequence[FitOutcome], dtype: str) -> FoldedProbes:
    """Every probe of the outcomes (outcome order, then C order) as one matrix and offset."""
    if not outcomes:
        return FoldedProbes(np.zeros((0, 0), dtype=dtype), np.zeros(0))
    matrices, offsets = [], []
    for o in outcomes:
        a = (o.weights / o.std).astype(dtype)
        matrices.append(a)
        offsets.append(o.bias - a.astype(np.float64) @ o.mean)
    return FoldedProbes(np.concatenate(matrices), np.concatenate(offsets))


def _score_block(block: list[tuple[int, np.ndarray]], probes: FoldedProbes,
                 out: Mapping[str, np.ndarray]) -> None:
    x = np.concatenate([tokens for _, tokens in block]).astype(probes.matrix.dtype)
    if not np.isfinite(x).all():
        raise pt.TokenProbeError(f"non-finite activations in table rows {[i for i, _ in block]}")
    z_all = x @ probes.matrix.T
    start = 0
    for i, tokens in block:
        z = z_all[start:start + len(tokens)].astype(np.float64) + probes.offset
        out["max"][:, i] = z.max(axis=0)
        out["ema_max"][:, i] = ema(expit(z), EMA_MAX_COEF).max(axis=0)
        start += len(tokens)


def token_scores(folder: Path, table: LadderTable, layer: int, hidden: int,
                 probes: FoldedProbes, block_tokens: int) -> dict[str, np.ndarray]:
    """[probes, rows] per token reading, from one streaming pass over the layer."""
    out = {r: np.full((probes.matrix.shape[0], table.n), np.nan) for r in TOKEN_READINGS}
    if probes.matrix.shape[0] == 0:
        return out
    slot = {a.row: i for i, a in enumerate(table.answers)}
    block: list[tuple[int, np.ndarray]] = []
    size = 0
    for record, tokens in iter_rows(folder, layer):
        i = slot.get(record["row"])
        if i is None:
            continue
        if tokens.shape != (int(table.n_tokens[i]), hidden):
            raise pt.TokenProbeError(f"row {record['row']}: tokens of shape {tokens.shape}")
        block.append((i, tokens))
        size += len(tokens)
        if size >= block_tokens:
            _score_block(block, probes, out)
            block, size = [], 0
    if block:
        _score_block(block, probes, out)
    if any(np.isnan(v).any() for v in out.values()):
        raise pt.TokenProbeError(f"layer {layer}: some analysed rows were not scored")
    return out


# ----- one layer -----

def _assemble(run: LayerRun, jobs: Sequence[FitJob], outcomes: Sequence[FitOutcome],
              tokens: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    n_c = len(run.cs)
    scores = {r: np.full((len(run.cells), n_c, run.table.n), np.nan) for r in READINGS}
    for j, (job, outcome) in enumerate(zip(jobs, outcomes, strict=True)):
        if outcome.cell != job.cell:
            raise RuntimeError("fit results came back out of order")
        scores["mean"][job.cell][:, job.eval_rows] = outcome.eval_scores
        for reading in TOKEN_READINGS:
            probe_rows = tokens[reading][j * n_c:(j + 1) * n_c]
            scores[reading][job.cell][:, job.eval_rows] = probe_rows[:, job.eval_rows]
    return scores


def compute_layer(run: LayerRun, layer: int) -> tuple[LayerScores, list[FitOutcome]]:
    """Means, every fit and every reading of one layer."""
    log.info("layer %d: row means", layer)
    means_path = run.work_dir / f"means_layer_{layer:02d}.npy"
    save_array(means_path, layer_means(run.folder, run.table, layer, run.hidden))
    jobs = make_jobs(run)
    log.info("layer %d: %d fit jobs of %d C on %d workers", layer, len(jobs), len(run.cs),
             run.workers)
    try:
        outcomes = run_fits(jobs, means_path, run.workers)
    finally:
        means_path.unlink(missing_ok=True)
    log.info("layer %d: token readings of %d probes", layer, len(jobs) * len(run.cs))
    tokens = token_scores(run.folder, run.table, layer, run.hidden,
                          fold_probes(outcomes, run.token_dtype), run.block_tokens)
    notes: list[tuple[dict[str, Any], ...] | None] = [None] * len(run.cells)
    for outcome in outcomes:
        notes[outcome.cell] = outcome.diagnostics
    return LayerScores(layer, _assemble(run, jobs, outcomes, tokens), tuple(notes)), outcomes
