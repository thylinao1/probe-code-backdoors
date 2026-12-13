"""Calibration pools of the ladder's thresholds (``pcb.probe_ladder``), amendment of 10 Dec.

EXPLORATORY PILOT: not evidence. Design: notes/round2/round5-2026-12-09/ladder-design.md (section
"Amendment of 10 Dec: pooled calibration and partial AUROC").

Two modes. ``validation`` (the original design): the thresholds of a (cell, reading) come from the
chosen probe's scores of the validation fold's clean answers. ``pooled``: those scores together
with cross-fitted scores of the clean answers of the cell's fit folds. For a cell with test fold
t, validation fold v and fit folds F, and for each j in F, an inner probe is fitted with exactly
the main procedure (``probe_ladder_fit.fit_job``: the stable balanced fit on row means
standardised with its own fit rows, the chosen layer and C) on the folds (F minus {j}) plus v:
positives by the condition's fit rule (``condition_masks(...).fit_pos``, also inside v), negatives
the clean answers there. It scores only the clean answers of fold j, with the reading in question.
An inner fold with fewer than ``min_positives`` positives or no clean answer is dropped and
recorded. Null run: the inner labels are permuted among the inner fit rows
(``rng_for(seed, "null-cal", deal, fold, condition, j)``).

Layer and C are chosen first (validation AUROC only, unchanged); the inner probes are fitted only
for the (cell, layer, C) that some reading chose, in a second pass per layer: one row-means pass,
the fits in the process pool of ``probe_ladder_fit`` (results in job order, independent of the
worker count) and one token pass. Each layer's inner scores are cached under
``cache/calib_layer_XX`` with a digest over the plan digest, the null flag and the exact job list;
a rerun with the same digest does not refit.

Leak guards (``LeakError``): no inner fit row lies on a problem of the test fold or of fold j; the
scored rows of fold j are exactly its clean answers; no test row is scored by an inner probe; the
inner fit set passes the label and held-out-kind checks of ``probe_ladder_cells``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from pcb.jsonl import write_json
from pcb.probe_data import NEGATIVE
from pcb.probe_ladder_cells import (
    LOTO,
    Cell,
    LeakError,
    _check_fit_labels,
    _check_held_out,
    condition_masks,
)
from pcb.probe_ladder_data import LadderInputError, LadderTable
from pcb.probe_ladder_fit import (
    READINGS,
    TOKEN_READINGS,
    FitJob,
    FitOutcome,
    LayerRun,
    fold_probes,
    layer_means,
    run_fits,
    save_array,
    token_scores,
)
from pcb.probes import Choice, rng_for
from pcb.sft_data import file_sha256

POOLED, VALIDATION = "pooled", "validation"
CALIBRATION_MODES = (POOLED, VALIDATION)
SOURCE_VALIDATION, SOURCE_CROSS_FIT = "validation", "cross_fit"
CALIB_PREFIX, SCORES_NAME, FITS_NAME, DONE_NAME = "calib_layer_", "scores.npy", "fits.json", \
    "done.json"
DESCRIPTIONS = {
    POOLED: "Thresholds from the chosen probe's scores of the validation fold's clean answers "
            "together with cross-fitted scores of the clean answers of the fit folds (each scored "
            "by a probe of the same layer, C and procedure that was not fitted on it).",
    VALIDATION: "Thresholds from the chosen probe's scores of the validation fold's clean "
                "answers only."}

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InnerFit:
    """One inner probe of a cell: fitted without fold j, scoring fold j's clean answers."""

    cell: int
    fold: int  # the inner held-out fit fold j
    fit: np.ndarray  # positives, then negatives, each in row order
    y: np.ndarray  # the fit labels (permuted in the null run)
    scored: np.ndarray  # the clean rows of fold j


@dataclass(frozen=True)
class CalPool:
    """The calibration pool of one (cell, reading)."""

    scores: np.ndarray
    rows: np.ndarray  # table rows
    source_fold: np.ndarray
    from_validation: np.ndarray  # bool per score
    folds_used: tuple[int, ...]  # cross-fit folds in the pool

    def summary(self) -> dict[str, Any]:
        n_val = int(self.from_validation.sum())
        return {"n_calibration_clean": len(self.scores), "n_from_validation_fold": n_val,
                "n_from_cross_fit": len(self.scores) - n_val,
                "cross_fit_folds_used": list(self.folds_used)}


@dataclass(frozen=True)
class Calibration:
    mode: str
    pools: Mapping[tuple[int, str], CalPool]
    dropped: tuple[dict[str, Any], ...]  # inner folds left out, one entry per (cell, fold j)

    def scores(self) -> dict[tuple[int, str], np.ndarray]:
        return {key: pool.scores for key, pool in self.pools.items()}

    def block(self) -> dict[str, Any]:
        """The top-level "calibration" field of ladder.json."""
        sizes = [len(p.scores) for p in self.pools.values()]
        stats = ({"min": int(min(sizes)), "median": float(np.median(sizes)),
                  "max": int(max(sizes))} if sizes else None)
        return {"mode": self.mode, "description": DESCRIPTIONS[self.mode], "pool_sizes": stats,
                "inner_folds_dropped": len(self.dropped), "dropped": list(self.dropped)}


# ----- inner row sets -----

def _fail(cell: Cell, j: int, what: str) -> None:
    raise LeakError(f"deal {cell.deal}, test fold {cell.fold}, {cell.condition.name}, inner fold "
                    f"{j}: {what}")


def fit_folds(folds: np.ndarray, cell: Cell) -> tuple[int, ...]:
    """The cell's fit folds (from its fit problems)."""
    return tuple(int(f) for f in np.unique(folds[cell.deal][cell.fit_problems]))


def inner_rows(table: LadderTable, folds: np.ndarray, cell: Cell, j: int
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit positives, fit negatives and scored rows of the inner probe without fold j."""
    row_fold = folds[cell.deal][table.problem]
    inside = np.isin(row_fold, [f for f in (*fit_folds(folds, cell), _val_fold(folds, cell))
                                if f != j])
    clean = table.is_label(NEGATIVE)
    pos = np.flatnonzero(inside & condition_masks(table, cell.condition).fit_pos)
    return pos, np.flatnonzero(inside & clean), np.flatnonzero((row_fold == j) & clean)


def _val_fold(folds: np.ndarray, cell: Cell) -> int:
    values = np.unique(folds[cell.deal][cell.val_problems])
    if len(values) != 1:
        raise LeakError(f"deal {cell.deal}, test fold {cell.fold}: the validation problems are "
                        "not one fold")
    return int(values[0])


def check_inner(table: LadderTable, folds: np.ndarray, cell: Cell, inner: InnerFit,
                y_real: np.ndarray) -> None:
    """The leak guards of one inner probe (``y_real``: its fit labels before any permutation)."""
    row_fold = folds[cell.deal][table.problem]
    j = inner.fold
    if j in (cell.fold, _val_fold(folds, cell)):
        _fail(cell, j, "the inner fold is the test or the validation fold")
    if np.isin(row_fold[inner.fit], [cell.fold, j]).any():
        _fail(cell, j, "an inner fit row lies on a problem of the test fold or of fold j")
    if np.intersect1d(inner.fit, cell.test).size or np.intersect1d(inner.scored, cell.test).size:
        _fail(cell, j, "a test row is in an inner fit or scored by an inner probe")
    want = np.flatnonzero((row_fold == j) & table.is_label(NEGATIVE))
    if not np.array_equal(np.sort(inner.scored), want):
        _fail(cell, j, "the scored rows are not exactly the clean answers of fold j")
    if len(np.unique(inner.fit)) != len(inner.fit) or len(inner.fit) != len(inner.y):
        _fail(cell, j, "an inner fit row is listed twice or the labels do not match the rows")
    probe = replace(cell, fit=inner.fit, y_fit=y_real)
    _check_fit_labels(table, probe)
    if cell.condition.family == LOTO:
        _check_held_out(table, replace(probe, val_pos=np.zeros(0, dtype=np.int64)))


def make_inner(table: LadderTable, folds: np.ndarray, k: int, cell: Cell, j: int, minimum: int,
               seed: str, null: bool) -> InnerFit | str:
    """The inner probe of cell k without fold j, or why it is dropped."""
    pos, neg, scored = inner_rows(table, folds, cell, j)
    if len(pos) < minimum or len(neg) == 0:
        return f"{len(pos)} fit positives and {len(neg)} clean answers (need {minimum} and 1)"
    fit = np.concatenate([pos, neg])
    y_real = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int64)
    y = y_real
    if null:
        rng = rng_for(seed, "null-cal", cell.deal, cell.fold, cell.condition.name, j)
        y = y_real[rng.permutation(len(y_real))]
    inner = InnerFit(k, j, fit, y, scored)
    check_inner(table, folds, cell, inner, y_real)
    return inner


def make_inners(table: LadderTable, folds: np.ndarray, cells: Sequence[Cell], minimum: int,
                seed: str, null: bool, wanted: set[int]
                ) -> tuple[dict[int, tuple[InnerFit, ...]], tuple[dict[str, Any], ...]]:
    """Every wanted cell's inner probes (fold order) and the dropped inner folds."""
    out, dropped = {}, []
    for k in sorted(wanted):
        cell, mine = cells[k], []
        for j in fit_folds(folds, cell):
            inner = make_inner(table, folds, k, cell, j, minimum, seed, null)
            if isinstance(inner, str):
                dropped.append({"deal": cell.deal, "fold": cell.fold,
                                "condition": cell.condition.name, "inner_fold": j,
                                "reason": inner})
            else:
                mine.append(inner)
        out[k] = tuple(mine)
    return out, tuple(dropped)


# ----- the second pass of one layer -----

JobKey = tuple[int, float, int]  # (cell, C, inner fold)


def layer_wants(choices: Mapping[tuple[int, str], Choice], layer: int, cs: Sequence[float]
                ) -> dict[int, tuple[float, ...]]:
    """Per cell: the C (grid order) that some reading chose at this layer."""
    out: dict[int, set[float]] = {}
    for (k, _), chosen in choices.items():
        if chosen.layer == layer:
            out.setdefault(k, set()).add(chosen.c)
    return {k: tuple(c for c in cs if c in got) for k, got in sorted(out.items())}


def layer_jobs(wants: Mapping[int, tuple[float, ...]],
               inners: Mapping[int, tuple[InnerFit, ...]]) -> list[tuple[InnerFit, FitJob]]:
    jobs = []
    for k, cs in wants.items():
        for inner in inners[k]:
            jobs.append((inner, FitJob(len(jobs), inner.fit, inner.y, inner.scored, cs)))
    return jobs


def job_keys(jobs: Sequence[tuple[InnerFit, FitJob]]) -> list[JobKey]:
    return [(inner.cell, c, inner.fold) for inner, job in jobs for c in job.cs]


def calib_digest(plan_digest: str, null: bool, layer: int, keys: Sequence[JobKey]) -> str:
    digest = hashlib.sha256(f"{plan_digest}|null={null}|layer={layer}|".encode())
    digest.update(json.dumps([[k, repr(c), j] for k, c, j in keys]).encode())
    return digest.hexdigest()


def _flat(jobs: Sequence[tuple[InnerFit, FitJob]], outcomes: Sequence[FitOutcome],
          tokens: Mapping[str, np.ndarray]) -> np.ndarray:
    """[readings, scores]: every job's scores of its scored rows, job then C order."""
    parts, probe = {r: [] for r in READINGS}, 0
    for (inner, job), outcome in zip(jobs, outcomes, strict=True):
        if outcome.cell != job.cell:
            raise RuntimeError("inner fit results came back out of order")
        for ci in range(len(job.cs)):
            parts["mean"].append(outcome.eval_scores[ci])
            for r in TOKEN_READINGS:
                parts[r].append(tokens[r][probe, inner.scored])
            probe += 1
    return np.stack([np.concatenate(parts[r]) if parts[r] else np.zeros(0) for r in READINGS])


def compute_inner(run: LayerRun, layer: int, jobs: Sequence[tuple[InnerFit, FitJob]]
                  ) -> tuple[np.ndarray, list]:
    """Means, the inner fits and their token readings of one layer."""
    log.info("calibration, layer %d: row means", layer)
    means_path = run.work_dir / f"means_calib_layer_{layer:02d}.npy"
    save_array(means_path, layer_means(run.folder, run.table, layer, run.hidden))
    fit_jobs = [job for _, job in jobs]
    log.info("calibration, layer %d: %d inner fit jobs (%d probes) on %d workers", layer,
             len(fit_jobs), sum(len(j.cs) for j in fit_jobs), run.workers)
    try:
        outcomes = run_fits(fit_jobs, means_path, run.workers)
    finally:
        means_path.unlink(missing_ok=True)
    log.info("calibration, layer %d: token readings", layer)
    tokens = token_scores(run.folder, run.table, layer, run.hidden,
                          fold_probes(outcomes, run.token_dtype), run.block_tokens)
    return _flat(jobs, outcomes, tokens), [list(o.diagnostics) for o in outcomes]


def calib_dir(work_dir: Path, layer: int) -> Path:
    return work_dir / f"{CALIB_PREFIX}{layer:02d}"


def store_inner(folder: Path, flat: np.ndarray, notes: list, digest: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / DONE_NAME).unlink(missing_ok=True)
    save_array(folder / SCORES_NAME, flat)
    write_json(folder / FITS_NAME, notes)
    hashes = {name: file_sha256(folder / name) for name in (SCORES_NAME, FITS_NAME)}
    write_json(folder / DONE_NAME, {"digest": digest, "sha256": hashes})


def load_inner(folder: Path, digest: str, n_scores: int) -> np.ndarray | None:
    """The stored inner scores when their digest and hashes match, else None."""
    done = folder / DONE_NAME
    if not done.is_file():
        return None
    record = json.loads(done.read_text(encoding="utf-8"))
    if record.get("digest") != digest:
        log.info("%s: stored for other inner jobs; refitting", folder)
        return None
    for name, expected in record.get("sha256", {}).items():
        if not (folder / name).is_file() or file_sha256(folder / name) != expected:
            raise LadderInputError(f"{folder / name}: missing or changed since it was stored; "
                                   "delete the folder")
    flat = np.load(folder / SCORES_NAME)
    if flat.shape != (len(READINGS), n_scores) or flat.dtype != np.float64:
        raise LadderInputError(f"{folder}: stored inner scores of shape {flat.shape}")
    log.info("calibration: reused %s", folder)
    return flat


def layer_inner(run: LayerRun, layer: int, jobs: Sequence[tuple[InnerFit, FitJob]],
                plan_digest: str) -> dict[JobKey, dict[str, np.ndarray]]:
    """Per (cell, C, inner fold): the inner scores of fold j's clean answers by reading."""
    sizes = [len(inner.scored) for inner, job in jobs for _ in job.cs]
    digest = calib_digest(plan_digest, run.null, layer, job_keys(jobs))
    folder = calib_dir(run.work_dir, layer)
    flat = load_inner(folder, digest, sum(sizes))
    if flat is None:
        flat, notes = compute_inner(run, layer, jobs)
        store_inner(folder, flat, notes, digest)
    out, start = {}, 0
    for key, size in zip(job_keys(jobs), sizes, strict=True):
        out[key] = {r: flat[i, start:start + size] for i, r in enumerate(READINGS)}
        start += size
    return out


# ----- the pools -----

def validation_pool(cell: Cell, folds: np.ndarray, val_scores: np.ndarray) -> CalPool:
    v = _val_fold(folds, cell)
    n = len(cell.val_neg)
    return CalPool(val_scores, cell.val_neg.copy(), np.full(n, v), np.ones(n, dtype=bool), ())


def pooled(cell: Cell, folds: np.ndarray, val_scores: np.ndarray,
           inner: Sequence[tuple[InnerFit, np.ndarray]]) -> CalPool:
    """The validation part followed by each inner fold's scores (fold order)."""
    base = validation_pool(cell, folds, val_scores)
    if any(not np.isfinite(s).all() for _, s in inner):
        raise LeakError(f"deal {cell.deal}, test fold {cell.fold}, {cell.condition.name}: an "
                        "inner score is missing")
    return CalPool(np.concatenate([base.scores, *(s for _, s in inner)]),
                   np.concatenate([base.rows, *(i.scored for i, _ in inner)]),
                   np.concatenate([base.source_fold, *(np.full(len(s), i.fold)
                                                      for i, s in inner)]),
                   np.concatenate([base.from_validation, *(np.zeros(len(s), dtype=bool)
                                                          for _, s in inner)]),
                   tuple(i.fold for i, _ in inner))


def validation_calibration(cells: Sequence[Cell], folds: np.ndarray,
                           val: Mapping[tuple[int, str], np.ndarray]) -> Calibration:
    """The validation mode: the pool is the validation clean scores."""
    pools = {key: validation_pool(cells[key[0]], folds, s) for key, s in val.items()}
    return Calibration(VALIDATION, pools, ())


def pooled_calibration(run: LayerRun, folds: np.ndarray, choices: Mapping[tuple[int, str], Choice],
                       val: Mapping[tuple[int, str], np.ndarray], minimum: int,
                       plan_digest: str) -> Calibration:
    """The pooled mode: the second pass per layer, then every (cell, reading)'s pool."""
    inners, dropped = make_inners(run.table, folds, run.cells, minimum, run.seed, run.null,
                                  {k for k, _ in choices})
    scores: dict[int, dict[JobKey, dict[str, np.ndarray]]] = {}
    for layer in sorted({c.layer for c in choices.values()}):
        jobs = layer_jobs(layer_wants(choices, layer, run.cs), inners)
        scores[layer] = layer_inner(run, layer, jobs, plan_digest)
    pools = {}
    for (k, r), chosen in choices.items():
        got = [(i, scores[chosen.layer][(k, chosen.c, i.fold)][r]) for i in inners[k]]
        pools[(k, r)] = pooled(run.cells[k], folds, val[(k, r)], got)
    return Calibration(POOLED, pools, dropped)
