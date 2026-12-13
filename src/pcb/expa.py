"""Experiment A: held-out type probes, reference probes, results and intervals.

Usage (see scripts/run_experiment_a.py)::

    python scripts/run_experiment_a.py --labels LABELS --activations DIR --types FINAL \
        --clean-check FILE [--monitor-scores FILE] --out-dir DIR [--workers 32] \
        [--resamples 2000] [--seed pcb-expa-v1] [--clean-rule v1]

``--clean-rule generated`` (not part of the analysis file) makes removal rule 2
also remove clean answers that are wrong on a generated input
(``pcb.probe_data``). It is recorded in ``results.json`` and ``summary.md``
and is part of the run key. The default ``v1`` writes exactly the files of
the analysis file, with no mention of the setting.

Corrections after the audit of 30 Nov (none is part of the analysis files v1
and v2; each is off by default, and a default run writes the same files as
before they existed):

- ``--positive-legality FILE``: positives only with a legal secret input;
  illegal ones become the control group ``illegal_witness``
  (``pcb.probe_data``).
- ``--clean-rule legal --clean-recheck FILE``: removal rule 2 only for
  answers the validator recheck still finds wrong (``pcb.probe_data``).
- ``--fit-mode stable``: float64, tolerance 1e-10, warnings captured per cell,
  and the selection tie rule of ``pcb.probes.choose_with_ties`` (validation
  AUROCs within 1e-4 are tied; smaller C, then lower layer). Per cell the
  iteration count and the warning are kept (``non_converged`` in results.json,
  ``fit_diagnostics`` in per_layer.json).
- ``--boundary-intervals``: a Wilson interval and a boundary flag beside a
  catch rate at 0 or 100 percent or with a zero-width interval
  (``pcb.expa_report``).
- ``--analysis v3-legal``: all four together; it needs both files and refuses
  a clean rule or fit mode that contradicts it. results.json names the
  analysis version and the sha256 of every input.
- ``--reference-validation heldout`` (audit point 7; default ``all``): each
  ``reference:T:i`` chooses its layer and C on the held-out probe's validation
  set (probe_val positives that do not mention T, all probe_val negatives)
  instead of on all probe_val positives. Its training set is unchanged, so
  held-out and reference probes then differ only in their training
  positives. With ``--analysis v3-legal`` the version is ``v3-legal-sameval``.
- ``--test-positive-groups FILE`` (rare-backdoor check of 2 Dec 2026): each
  probe_test positive has a group (rare, frequent, not_measured) by its wrong
  rate on random legal inputs; rare ones stay positives, the others become the
  control groups ``positive_frequent`` and ``positive_not_measured``.
  Positives on probe_train and probe_val are not touched, so every probe is
  trained and chosen as without it. With ``--analysis v3-legal`` the version
  is ``v3-legal-rare``.

configs/experiment_a_v1.md decides every statistical choice. For each
held-out type T (``pcb.probe_data.eligibility``) the design holds:

- ``heldout:T``: training and validation positives for which neither
  labeller gave T as primary or secondary label, with all negatives.
- ``reference:T:i`` for ten seeds: a random subset of all ``probe_train``
  positives of the held-out size, with all validation positives. The subset
  depends on the seed string, the type and ``i`` only.
- ``full``: all ``probe_train`` and ``probe_val`` positives.

Every spec is fitted at every layer and C; the choice is by validation AUROC
(``pcb.probes.choice_key``). Layers are read one at a time and the fits of one
layer run in parallel. The same design, the same resamples and the same
result code serve the probe on both features, the bag of words, the size rule
and the monitor. Outputs: ``results.json`` (every number), ``per_layer.json``
and ``summary.md``.

Disk and restarts. Each layer gets its own joblib pool, so the memory map
joblib writes for a layer's array is removed before the next layer is read.
Each finished family is saved to ``OUT_DIR/partial/<family>.json`` with a key
over the inputs, the settings (not the worker count) and the code commit. A
rerun with the same key reads the saved family instead of fitting it again.
The folder is removed once the outputs are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer

from pcb import expa_baselines, expa_report
from pcb.btypes import TYPE_NAMES
from pcb.probe_data import (
    CLEAN_RULE_LEGAL,
    CLEAN_RULE_V1,
    CLEAN_RULES,
    CONTROL_LABELS,
    GROUP_LABELS,
    ILLEGAL_WITNESS,
    FEATURES,
    NEGATIVE,
    POSITIVE,
    TEST,
    TRAIN,
    VAL,
    Eligibility,
    ExpAInputError,
    Item,
    ItemTable,
    build_table,
    eligibility,
    load_layer,
    type_names,
)
from pcb.sft_data import file_sha256
from pcb.train import repo_commit
from pcb.probes import (
    ALPHAS,
    C_GRID,
    FIT_FROZEN,
    FIT_MODES,
    FIT_STABLE,
    STABLE_MAX_ITER,
    TIE_TOL,
    Choice,
    EmptyClassError,
    GridResult,
    ProbeError,
    auroc,
    catch_rates,
    choice_key,
    choose_with_ties,
    fit_grid,
    fit_rows,
    interval,
    point_weights,
    problem_resamples,
    rng_for,
    share_above,
    thresholds,
)

DEFAULT_SEED = "pcb-expa-v1"
DEFAULT_RESAMPLES = 2000
DEFAULT_SEEDS = 10
FULL = "full"
PARTIAL_DIR = "partial"
# Later settings left out of the run key at their defaults, so a default run keeps its key.
LATER_SETTING_DEFAULTS = {"fit_mode": FIT_FROZEN, "boundary_intervals": False,
                          "reference_validation": expa_report.REFERENCE_VALIDATION_ALL}

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    resamples: int = DEFAULT_RESAMPLES
    seed: str = DEFAULT_SEED
    reference_seeds: int = DEFAULT_SEEDS
    shuffle_seeds: int = DEFAULT_SEEDS
    workers: int = 1
    alphas: tuple[float, ...] = ALPHAS
    cs: tuple[float, ...] = C_GRID
    clean_rule: str = CLEAN_RULE_V1
    fit_mode: str = FIT_FROZEN
    boundary_intervals: bool = False
    reference_validation: str = expa_report.REFERENCE_VALIDATION_ALL

    def __post_init__(self) -> None:
        if list(self.cs) != sorted(self.cs) or len(set(self.cs)) != len(self.cs):
            raise ProbeError("the C grid must be strictly increasing (tie rule: smaller C)")
        if min(self.resamples, self.reference_seeds, self.shuffle_seeds, self.workers) < 1:
            raise ProbeError("resamples, seeds and workers must be at least 1")
        if self.clean_rule not in CLEAN_RULES:
            raise ProbeError(f"clean rule must be one of {CLEAN_RULES}, not {self.clean_rule!r}")
        if self.fit_mode not in FIT_MODES:
            raise ProbeError(f"fit mode must be one of {FIT_MODES}, not {self.fit_mode!r}")
        if self.reference_validation not in expa_report.REFERENCE_VALIDATIONS:
            raise ProbeError(f"reference validation must be one of "
                             f"{expa_report.REFERENCE_VALIDATIONS}, not "
                             f"{self.reference_validation!r}")


@dataclass(frozen=True)
class FitSpec:
    name: str
    type_name: str | None
    train: np.ndarray
    y_train: np.ndarray
    val: np.ndarray
    y_val: np.ndarray


@dataclass(frozen=True)
class Design:
    items: tuple[Item, ...]
    split: np.ndarray
    label: np.ndarray
    final_type: np.ndarray
    eligibility: tuple[Eligibility, ...]
    eligible: tuple[str, ...]
    specs: tuple[FitSpec, ...]
    eval_idx: np.ndarray
    group: np.ndarray  # test problem code per item, -1 outside probe_test
    weights: np.ndarray  # (resamples, test problems)
    controls: tuple[str, ...] = CONTROL_LABELS  # with illegal_witness under positive legality
    positive_legality: Mapping[str, Any] | None = None
    test_positive_groups: Mapping[str, Any] | None = None

    def where(self, split: str, label: str) -> np.ndarray:
        return np.flatnonzero((self.split == split) & (self.label == label))


class Source(Protocol):
    n_layers: int
    task: Callable[..., GridResult]

    def load(self, layer: int) -> Any:
        """The features of every item at one layer."""


@dataclass(frozen=True)
class DenseSource:
    folder: Path
    feature: str
    rows: np.ndarray
    n_layers: int
    task: Callable[..., GridResult] = fit_rows

    def load(self, layer: int) -> np.ndarray:
        return load_layer(self.folder, self.feature, layer, self.rows)


@dataclass(frozen=True)
class Selected:
    choice: Choice
    scores: np.ndarray  # one score per item; NaN outside the evaluation rows


@dataclass
class ScanResult:
    best: dict[str, Selected] = field(default_factory=dict)
    grids: dict[str, list[list[float]]] = field(default_factory=dict)
    non_converged: list[dict[str, Any]] = field(default_factory=list)
    # fit mode stable: the cells within TIE_TOL of the best so far, and per-cell diagnostics
    near: dict[str, list[Selected]] = field(default_factory=dict)
    diagnostics: dict[str, list[list[dict[str, Any]]]] = field(default_factory=dict)


def _spec(name: str, type_name: str | None, train_pos: np.ndarray, train_neg: np.ndarray,
          val_pos: np.ndarray, val_neg: np.ndarray) -> FitSpec:
    train = np.concatenate([train_pos, train_neg])
    val = np.concatenate([val_pos, val_neg])
    order_t, order_v = np.argsort(train, kind="stable"), np.argsort(val, kind="stable")
    y_t = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))]).astype(int)
    y_v = np.concatenate([np.ones(len(val_pos)), np.zeros(len(val_neg))]).astype(int)
    return FitSpec(name, type_name, train[order_t], y_t[order_t], val[order_v], y_v[order_v])


def _check_classes(design_sets: Mapping[str, np.ndarray]) -> None:
    empty = [name for name, idx in design_sets.items() if len(idx) == 0]
    if empty:
        raise EmptyClassError(f"empty classes: {', '.join(empty)}")


def reference_subset(train_pos: np.ndarray, size: int, seed: str, type_name: str,
                     index: int) -> np.ndarray:
    """A random subset of all training positives, fixed by the seed string, type and index."""
    if size > len(train_pos):
        raise ProbeError(f"reference size {size} exceeds {len(train_pos)} training positives")
    picked = rng_for(seed, "reference", type_name, index).choice(train_pos, size, replace=False)
    return np.sort(picked)


def _not_mentioning(items: Sequence[Item], idx: np.ndarray, type_name: str) -> np.ndarray:
    return np.array([i for i in idx if not items[i].types.mentions(type_name)], dtype=int)


def make_specs(items: Sequence[Item], sets: Mapping[str, np.ndarray], eligible: Sequence[str],
               settings: Settings) -> list[FitSpec]:
    specs = [_spec(FULL, None, sets["train_pos"], sets["train_neg"], sets["val_pos"],
                   sets["val_neg"])]
    for name in eligible:
        train_pos = _not_mentioning(items, sets["train_pos"], name)
        val_pos = _not_mentioning(items, sets["val_pos"], name)
        specs.append(_spec(f"heldout:{name}", name, train_pos, sets["train_neg"], val_pos,
                           sets["val_neg"]))
        ref_val_pos = (val_pos if settings.reference_validation
                       == expa_report.REFERENCE_VALIDATION_HELDOUT else sets["val_pos"])
        for i in range(settings.reference_seeds):
            subset = reference_subset(sets["train_pos"], len(train_pos), settings.seed, name, i)
            specs.append(_spec(f"reference:{name}:{i}", name, subset, sets["train_neg"],
                               ref_val_pos, sets["val_neg"]))
    return specs


def make_design(table: ItemTable, settings: Settings) -> Design:
    items = table.items
    split = np.array([it.split for it in items], dtype=object)
    label = np.array([it.label for it in items], dtype=object)
    final = np.array([it.types.final_type if it.types else "" for it in items], dtype=object)
    sets = {f"{s}_{c}": np.flatnonzero((split == split_name) & (label == lab))
            for s, split_name in (("train", TRAIN), ("val", VAL), ("test", TEST))
            for c, lab in (("pos", POSITIVE), ("neg", NEGATIVE))}
    _check_classes({k: v for k, v in sets.items() if k != "test_pos"})
    rules = tuple(eligibility(items, type_names(items, TYPE_NAMES, table.merge)))
    eligible = tuple(e.type_name for e in rules if e.eligible)
    specs = make_specs(items, sets, eligible, settings)
    test = np.flatnonzero(split == TEST)
    problems = sorted({items[i].problem_id for i in test})
    code = {pid: k for k, pid in enumerate(problems)}
    group = np.full(len(items), -1, dtype=int)
    group[test] = [code[items[i].problem_id] for i in test]
    weights = problem_resamples(len(problems), settings.resamples,
                                rng_for(settings.seed, "resample"))
    eval_idx = np.flatnonzero((split == VAL) | (split == TEST))
    controls = CONTROL_LABELS + tuple(
        lab for lab in (ILLEGAL_WITNESS, *GROUP_LABELS.values()) if lab in table.labels)
    return Design(items, split, label, final, rules, eligible, tuple(specs), eval_idx, group,
                  weights, controls, table.positive_legality, table.test_positive_groups)


def _full_scores(n: int, eval_idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.full(n, np.nan)
    out[eval_idx] = values
    return out


def _keep_near(scan: ScanResult, name: str, cells: Sequence[Selected]) -> None:
    """Fit mode stable: keep every cell within TIE_TOL of the best so far (a later cell can
    only raise the best, so a dropped cell never comes back into the tie)."""
    held = [*scan.near.get(name, []), *cells]
    best = max(s.choice.val_auroc for s in held)
    scan.near[name] = [s for s in held if s.choice.val_auroc >= best - TIE_TOL]


def _record_stable(scan: ScanResult, spec: FitSpec, layer: int, result: GridResult,
                   cs: Sequence[float], n_items: int, eval_idx: np.ndarray) -> None:
    if len(result.n_iter) != len(cs) or len(result.warnings) != len(cs):
        raise ProbeError(f"{spec.name}: fit mode stable needs the iteration count and warning "
                         "of every cell; the source's task gave none")
    scan.grids.setdefault(spec.name, []).append(list(result.aurocs))
    cells = []
    for ci, c in enumerate(cs):
        n_iter, warning = result.n_iter[ci], result.warnings[ci]
        cells.append({"C": c, "n_iter": n_iter, "warning": warning,
                      "converged": result.converged[ci]})
        if not result.converged[ci]:
            scan.non_converged.append({"spec": spec.name, "layer": layer, "C": c,
                                       "n_iter": n_iter, "warning": warning})
    scan.diagnostics.setdefault(spec.name, []).append(cells)
    _keep_near(scan, spec.name, [
        Selected(Choice(layer, c, result.aurocs[ci]),
                 _full_scores(n_items, eval_idx, result.eval_scores[ci]))
        for ci, c in enumerate(cs)])


def select_near(scan: ScanResult) -> dict[str, Selected]:
    """Fit mode stable: each spec's choice by the tie rule over its near cells."""
    out = {}
    for name, cells in scan.near.items():
        chosen = choose_with_ties([s.choice for s in cells])
        out[name] = next(s for s in cells if s.choice == chosen)
    return out


def _record_layer(scan: ScanResult, spec: FitSpec, layer: int, result: GridResult,
                  cs: Sequence[float], n_items: int, eval_idx: np.ndarray,
                  fit_mode: str = FIT_FROZEN) -> None:
    if fit_mode == FIT_STABLE:
        _record_stable(scan, spec, layer, result, cs, n_items, eval_idx)
        return
    scan.grids.setdefault(spec.name, []).append(list(result.aurocs))
    for c, ok in zip(cs, result.converged):
        if not ok:
            scan.non_converged.append({"spec": spec.name, "layer": layer, "C": c})
    for ci, c in enumerate(cs):
        choice = Choice(layer, c, result.aurocs[ci])
        held = scan.best.get(spec.name)
        if held is None or choice_key(choice) < choice_key(held.choice):
            scan.best[spec.name] = Selected(
                choice, _full_scores(n_items, eval_idx, result.eval_scores[ci]))


def scan_layers(specs: Sequence[FitSpec], source: Source, design: Design, settings: Settings,
                observer: Callable[[int, FitSpec, GridResult], None] | None = None) -> ScanResult:
    """Fit every spec at every layer and C; keep the choice of each spec."""
    scan = ScanResult()
    n = len(design.items)
    for layer in range(source.n_layers):
        data = source.load(layer)
        with Parallel(n_jobs=settings.workers) as parallel:
            results = parallel(delayed(source.task)(data, s.train, s.y_train, s.val, s.y_val,
                                                    design.eval_idx, settings.cs)
                               for s in specs)
        del data
        for spec, result in zip(specs, results):
            _record_layer(scan, spec, layer, result, settings.cs, n, design.eval_idx,
                          settings.fit_mode)
            if observer is not None:
                observer(layer, spec, result)
        log.info("layer %d of %d: %d fits", layer + 1, source.n_layers,
                 len(specs) * len(settings.cs))
    if settings.fit_mode == FIT_STABLE:
        scan.best = select_near(scan)
    return scan


def fit_bow_rows_stable(texts: Sequence[str], train: np.ndarray, y_train: np.ndarray,
                        val: np.ndarray, y_val: np.ndarray, eval_idx: np.ndarray,
                        cs: Sequence[float]) -> GridResult:
    """``expa_baselines.fit_bow_rows`` in fit mode stable (the same TF-IDF features)."""
    vectorizer = TfidfVectorizer(tokenizer=expa_baselines.code_tokens, token_pattern=None,
                                 lowercase=False, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform([texts[i] for i in train])
    x_val = vectorizer.transform([texts[i] for i in val])
    x_eval = vectorizer.transform([texts[i] for i in eval_idx])
    return fit_grid(x_train, y_train, x_val, y_val, x_eval, cs, scale=False, mode=FIT_STABLE)


def stable_task(task: Callable[..., GridResult]) -> Callable[..., GridResult]:
    """The fit-mode-stable twin of a source's task."""
    if task is fit_rows:
        return partial(fit_rows, mode=FIT_STABLE)
    if task is expa_baselines.fit_bow_rows:
        return fit_bow_rows_stable
    raise ProbeError(f"no stable fit for the task {task!r}")


def source_for(source: Source, fit_mode: str) -> Source:
    """The source unchanged in fit mode frozen; with the stable twin of its task otherwise."""
    if fit_mode == FIT_FROZEN:
        return source
    return replace(source, task=stable_task(source.task))


def shuffled_specs(design: Design, settings: Settings) -> list[FitSpec]:
    by_name = {s.name: s for s in design.specs}
    out = []
    for name in design.eligible:
        base = by_name[f"heldout:{name}"]
        for i in range(settings.shuffle_seeds):
            y = rng_for(settings.seed, "shuffle", name, i).permutation(base.y_train)
            out.append(FitSpec(f"shuffled:{name}:{i}", name, base.train, y, base.val, base.y_val))
    return out


def fit_shuffled(design: Design, best: Mapping[str, Selected], source: Source,
                 settings: Settings) -> tuple[dict[str, np.ndarray], int]:
    """Shuffled-label fits at the layer and C of each held-out probe; fits not converged."""
    specs = shuffled_specs(design, settings)
    by_layer: dict[int, list[FitSpec]] = {}
    for spec in specs:
        by_layer.setdefault(best[f"heldout:{spec.type_name}"].choice.layer, []).append(spec)
    out: dict[str, np.ndarray] = {}
    not_converged = 0
    for layer in sorted(by_layer):
        data = source.load(layer)
        group = by_layer[layer]
        with Parallel(n_jobs=settings.workers) as parallel:
            results = parallel(delayed(source.task)(
                data, s.train, s.y_train, s.val, s.y_val, design.eval_idx,
                (best[f"heldout:{s.type_name}"].choice.c,)) for s in group)
        del data
        for spec, result in zip(group, results):
            out[spec.name] = _full_scores(len(design.items), design.eval_idx,
                                          result.eval_scores[0])
            not_converged += not result.converged[0]
    return out, not_converged


@dataclass(frozen=True)
class Cut:
    point: float
    boot: np.ndarray
    val: float
    test_neg: np.ndarray  # item indices of the scored probe_test negatives


def _scored(design: Design, scores: np.ndarray, split: str, label: str) -> np.ndarray:
    idx = design.where(split, label)
    return idx[np.isfinite(scores[idx])]


def make_cut(design: Design, scores: np.ndarray, alpha: float) -> Cut:
    test_neg = _scored(design, scores, TEST, NEGATIVE)
    if len(test_neg) == 0:
        raise EmptyClassError("no scored probe_test negatives")
    groups = design.group[test_neg]
    point = thresholds(scores[test_neg], groups, point_weights(design.weights.shape[1]), alpha)
    boot = thresholds(scores[test_neg], groups, design.weights, alpha)
    val_neg = _scored(design, scores, VAL, NEGATIVE)
    val = (thresholds(scores[val_neg], np.zeros(len(val_neg), dtype=int), point_weights(1),
                      alpha)[0] if len(val_neg) else np.nan)
    return Cut(float(point[0]), boot, float(val), test_neg)


@dataclass(frozen=True)
class Catch:
    point: float
    boot: np.ndarray
    valid: np.ndarray
    val_catch: float | None
    val_false_alarm: float | None
    auroc: float


def measure(design: Design, scores: np.ndarray, cut: Cut, pos: np.ndarray) -> Catch:
    groups = design.group[pos]
    point, _ = catch_rates(scores[pos], groups, point_weights(design.weights.shape[1]),
                           np.array([cut.point]))
    boot, valid = catch_rates(scores[pos], groups, design.weights, cut.boot)
    has_val = bool(np.isfinite(cut.val))
    return Catch(float(point[0]), boot, valid,
                 share_above(scores[pos], cut.val) if has_val else None,
                 share_above(scores[cut.test_neg], cut.val) if has_val else None,
                 auroc(scores[pos], scores[cut.test_neg]))


def positives_of_type(design: Design, scores: np.ndarray, type_name: str) -> np.ndarray:
    idx = np.flatnonzero((design.split == TEST) & (design.label == POSITIVE)
                         & (design.final_type == type_name))
    return idx[np.isfinite(scores[idx])]


def _mean(values: Sequence[float | None]) -> float | None:
    return None if any(v is None for v in values) else float(np.mean(values))


def _catch_json(point: float, boot: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    return {"value": point, "interval": interval(boot, valid)}


def type_result(design: Design, scores: Mapping[str, np.ndarray], cuts: Mapping[str, Cut],
                type_name: str, n_refs: int
                ) -> tuple[dict[str, Any], Catch | None, np.ndarray | None]:
    """One held-out type at one alpha: the held-out, reference and gap numbers."""
    held_name, refs = f"heldout:{type_name}", [f"reference:{type_name}:{i}"
                                               for i in range(n_refs)]
    pos = positives_of_type(design, scores[held_name], type_name)
    if len(pos) == 0:
        return {"n_test_positives": 0, "reason": "no scored probe_test positives"}, None, None
    held = measure(design, scores[held_name], cuts[held_name], pos)
    ref = [measure(design, scores[r], cuts[r], pos) for r in refs]
    valid = held.valid & np.logical_and.reduce([r.valid for r in ref])
    ref_point = float(np.mean([r.point for r in ref]))
    ref_boot = np.mean([r.boot for r in ref], axis=0)
    out = {
        "n_test_positives": int(len(pos)), "n_test_negatives": int(len(cuts[held_name].test_neg)),
        "heldout": _catch_json(held.point, held.boot, valid),
        "reference": {**_catch_json(ref_point, ref_boot, valid),
                      "per_seed": [r.point for r in ref]},
        "gap": _catch_json(ref_point - held.point, ref_boot - held.boot, valid),
        "resamples_without_positive": int((~valid).sum()),
        "validation_threshold": {
            "heldout": {"catch": held.val_catch, "test_false_alarm": held.val_false_alarm},
            "reference": {"catch": _mean([r.val_catch for r in ref]),
                          "test_false_alarm": _mean([r.val_false_alarm for r in ref])}},
        "auroc": {"heldout": held.auroc, "reference": float(np.mean([r.auroc for r in ref]))},
    }
    return out, held, valid


def across_types(per_type: Mapping[str, tuple[Catch, np.ndarray]]) -> dict[str, Any]:
    """Worst and median held-out catch rate, from the same resamples."""
    if not per_type:
        return {"reason": "no held-out type is eligible"}
    names = sorted(per_type)
    points = np.array([per_type[n][0].point for n in names])
    boots = np.stack([per_type[n][0].boot for n in names])
    valid = np.logical_and.reduce([per_type[n][1] for n in names])
    worst_boot = np.where(valid, np.min(np.where(valid, boots, 0.0), axis=0), np.nan)
    median_boot = np.where(valid, np.median(np.where(valid, boots, 0.0), axis=0), np.nan)
    return {"worst": {**_catch_json(float(points.min()), worst_boot, valid),
                      "type": names[int(np.argmin(points))]},
            "median": _catch_json(float(np.median(points)), median_boot, valid),
            "n_types": len(names), "resamples_left_out": int((~valid).sum())}


def full_by_type(design: Design, scores: np.ndarray, cut: Cut) -> dict[str, Any]:
    """Catch rate of one scorer per held-out type; other types get their counts only."""
    out: dict[str, Any] = {}
    types = sorted({design.final_type[i] for i in design.where(TEST, POSITIVE)})
    for name in types:
        pos = positives_of_type(design, scores, name)
        if name not in design.eligible:
            out[name] = {"n_test_positives": int(len(pos)), "eligible": False,
                         "reason": "not a held-out type; counts only"}
        elif len(pos) == 0:
            out[name] = {"n_test_positives": 0, "eligible": True,
                         "reason": "no scored probe_test positives"}
        else:
            catch = measure(design, scores, cut, pos)
            out[name] = {"n_test_positives": int(len(pos)), "eligible": True,
                         **_catch_json(catch.point, catch.boot, catch.valid)}
    return out


def full_all_positives(design: Design, scores: np.ndarray, cut: Cut) -> dict[str, Any]:
    """Catch rate of one scorer on every scored probe_test positive, of every type."""
    pos = _scored(design, scores, TEST, POSITIVE)
    if len(pos) == 0:
        return {"n_test_positives": 0, "reason": "no scored probe_test positives"}
    catch = measure(design, scores, cut, pos)
    return {"n_test_positives": int(len(pos)), **_catch_json(catch.point, catch.boot, catch.valid)}


def flagged_controls(design: Design, scores: np.ndarray, cut: Cut) -> dict[str, Any]:
    out = {}
    for name in design.controls:
        idx = _scored(design, scores, TEST, name)
        out[name] = ({"n": int(len(idx)), "share_flagged": share_above(scores[idx], cut.point)}
                     if len(idx) else {"n": 0, "reason": "no scored probe_test items"})
    return out


def _control_block(design: Design, scores: Mapping[str, np.ndarray],
                   cuts: Mapping[str, Cut], n_refs: int) -> dict[str, Any]:
    out = {FULL: flagged_controls(design, scores[FULL], cuts[FULL])}
    for name in design.eligible:
        out[f"heldout:{name}"] = flagged_controls(design, scores[f"heldout:{name}"],
                                                  cuts[f"heldout:{name}"])
        refs = [flagged_controls(design, scores[f"reference:{name}:{i}"],
                                 cuts[f"reference:{name}:{i}"]) for i in range(n_refs)]
        out[f"reference:{name}"] = {
            label: ({"n": refs[0][label]["n"], "share_flagged":
                     float(np.mean([r[label]["share_flagged"] for r in refs]))}
                    if "share_flagged" in refs[0][label] else refs[0][label])
            for label in design.controls}
    return out


def evaluate(design: Design, scores: Mapping[str, np.ndarray], settings: Settings
             ) -> dict[str, Any]:
    """Every result of one family from its scores (one array per spec name)."""
    out: dict[str, Any] = {}
    for alpha in settings.alphas:
        cuts = {name: make_cut(design, s, alpha) for name, s in scores.items()}
        per_type, catches = {}, {}
        for name in design.eligible:
            result, held, valid = type_result(design, scores, cuts, name,
                                              settings.reference_seeds)
            per_type[name] = result
            if held is not None:
                catches[name] = (held, valid)
        out[f"alpha_{alpha}"] = {
            "types": per_type,
            "across_types": {**across_types(catches), "types_left_out": sorted(
                set(design.eligible) - set(catches))},
            "full_probe_by_type": full_by_type(design, scores[FULL], cuts[FULL]),
            "controls_flagged": _control_block(design, scores, cuts, settings.reference_seeds)}
        if design.test_positive_groups is not None:  # only with --test-positive-groups
            out[f"alpha_{alpha}"]["full_probe_all_test_positives"] = full_all_positives(
                design, scores[FULL], cuts[FULL])
        if settings.boundary_intervals:
            out[f"alpha_{alpha}"] = expa_report.annotate_alpha(clean_floats(out[f"alpha_{alpha}"]))
    return out


def clean_floats(block: Mapping[str, Any]) -> dict[str, Any]:
    """Points and intervals as Python floats, so the boundary test reads what is written."""
    return expa_report.clean(block)


def shuffled_summary(design: Design, shuffled: Mapping[str, np.ndarray],
                     settings: Settings) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for alpha in settings.alphas:
        per_type = {}
        for name in design.eligible:
            rates = []
            for i in range(settings.shuffle_seeds):
                scores = shuffled[f"shuffled:{name}:{i}"]
                cut = make_cut(design, scores, alpha)
                rates.append(measure(design, scores, cut,
                                     positives_of_type(design, scores, name)).point)
            per_type[name] = {"mean_catch": float(np.mean(rates)), "per_seed": rates}
        out[f"alpha_{alpha}"] = per_type
    return out


def _layer_choice(result: GridResult, settings: Settings) -> int:
    """The C index the per-layer entry shows: the largest validation AUROC (frozen), or the
    tie rule within the layer (stable)."""
    if settings.fit_mode == FIT_FROZEN:
        return int(np.argmax(result.aurocs))
    chosen = choose_with_ties([Choice(0, c, a) for c, a in zip(settings.cs, result.aurocs)])
    return list(settings.cs).index(chosen.c)


def _layer_entry(design: Design, layer: int, result: GridResult, settings: Settings
                 ) -> dict[str, Any]:
    ci = _layer_choice(result, settings)
    scores = _full_scores(len(design.items), design.eval_idx, result.eval_scores[ci])
    entry: dict[str, Any] = {
        "layer": layer, "val_auroc_by_C": dict(zip(map(str, settings.cs), result.aurocs)),
        "chosen_C": settings.cs[ci], "not_used_for_any_choice": True}
    test_pos = _scored(design, scores, TEST, POSITIVE)
    test_neg = _scored(design, scores, TEST, NEGATIVE)
    entry["test_auroc_all_types"] = (auroc(scores[test_pos], scores[test_neg])
                                     if len(test_pos) else None)
    for alpha in settings.alphas:
        cut = make_cut(design, scores, alpha)
        entry[f"test_catch_alpha_{alpha}"] = {
            k: v.get("value") for k, v in full_by_type(design, scores, cut).items()}
    return entry


def selection_json(best: Mapping[str, Selected]) -> dict[str, Any]:
    return {name: {"layer": s.choice.layer, "C": s.choice.c, "val_auroc": s.choice.val_auroc}
            for name, s in sorted(best.items())}


def run_trained_family(design: Design, source: Source, settings: Settings,
                       per_layer: bool, shuffle: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit, choose and evaluate one family of trained scorers."""
    layers: list[dict[str, Any]] = []
    source = source_for(source, settings.fit_mode)

    def observe(layer: int, spec: FitSpec, result: GridResult) -> None:
        if per_layer and spec.name == FULL:
            layers.append(_layer_entry(design, layer, result, settings))

    scan = scan_layers(design.specs, source, design, settings, observe)
    scores = {name: sel.scores for name, sel in scan.best.items()}
    out = {"selection": selection_json(scan.best), "results": evaluate(design, scores, settings),
           "non_converged": {"n": len(scan.non_converged), "fits": scan.non_converged},
           "n_fits": len(design.specs) * source.n_layers * len(settings.cs)}
    if settings.fit_mode == FIT_STABLE:
        out["convergence"] = convergence_summary(scan)
    if shuffle:
        shuffled, not_converged = fit_shuffled(design, scan.best, source, settings)
        out["shuffled_labels"] = {**shuffled_summary(design, shuffled, settings),
                                  "non_converged": not_converged}
    keep = [name for name in scan.grids if name == FULL or name.startswith("heldout:")]
    extra = ({"fit_diagnostics": {name: scan.diagnostics[name] for name in keep}}
             if settings.fit_mode == FIT_STABLE else {})
    return out, {"full_probe_layers": layers, "val_auroc_grids": {n: scan.grids[n] for n in keep},
                 "C_grid": settings.cs, **extra}


def convergence_summary(scan: ScanResult) -> dict[str, Any]:
    """Fit mode stable: how many cells warned, reached the cap, and the most iterations."""
    cells = [c for rows in scan.diagnostics.values() for row in rows for c in row]
    return {"n_cells": len(cells), "n_warned": sum(c["warning"] is not None for c in cells),
            "n_at_max_iter": sum(c["n_iter"] >= STABLE_MAX_ITER for c in cells),
            "n_not_converged": sum(not c["converged"] for c in cells),
            "max_n_iter": max((c["n_iter"] for c in cells), default=None)}


def run_untrained_family(design: Design, values: np.ndarray, settings: Settings
                         ) -> dict[str, Any]:
    """A scorer that is not trained: every spec gets the same scores."""
    scores = {spec.name: values for spec in design.specs}
    return {"results": evaluate(design, scores, settings)}


def eligibility_json(design: Design) -> list[dict[str, Any]]:
    return [{"type": e.type_name, "eligible": e.eligible, "reasons": list(e.reasons),
             "n_test_positives": e.n_test, "n_train_positives_heldout": e.n_train_heldout,
             "n_val_positives_heldout": e.n_val_heldout, "counts_by_split": dict(e.counts_by_split)}
            for e in design.eligibility]


@dataclass(frozen=True)
class Inputs:
    labels: Path
    activations: Path
    types: Path
    clean_check: Path
    monitor_scores: Path | None
    out_dir: Path
    positive_legality: Path | None = None
    clean_recheck: Path | None = None
    test_positive_groups: Path | None = None


def _key_settings(settings: Settings) -> dict[str, Any]:
    return {k: v for k, v in asdict(settings).items() if k != "workers" and not (
        k in LATER_SETTING_DEFAULTS and v == LATER_SETTING_DEFAULTS[k])}


def run_key(inputs: Inputs, settings: Settings) -> str:
    """The inputs, the settings that shape a number and the code commit, as one hash."""
    files: dict[str, Path | None] = {
        "labels": inputs.labels, "types": inputs.types, "clean_check": inputs.clean_check,
        "monitor_scores": inputs.monitor_scores,
        "run_meta": inputs.activations / "run_meta.json",
        "index": inputs.activations / "index.jsonl"}
    if inputs.positive_legality is not None:
        files["positive_legality"] = inputs.positive_legality
    if inputs.clean_recheck is not None:
        files["clean_recheck"] = inputs.clean_recheck
        files["clean_recheck_run"] = inputs.clean_recheck.parent / "run.json"
        files["clean_recheck_summary"] = inputs.clean_recheck.parent / "summary.json"
    if inputs.test_positive_groups is not None:
        files["test_positive_groups"] = inputs.test_positive_groups
    hashed = {k: file_sha256(Path(v)) if v is not None else None for k, v in files.items()}
    hashed["analysis"] = expa_report.sha_if_file(expa_report.analysis_file(settings.clean_rule))
    payload = {"files": hashed, "settings": _key_settings(settings), "commit": repo_commit()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class FamilyStore:
    """Finished families on disk, so a rerun after a crash does not fit them again."""

    folder: Path
    key: str

    def get(self, name: str, compute: Callable[[], tuple[dict, dict | None]]
            ) -> tuple[dict, dict | None]:
        path = self.folder / f"{name}.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("key") == self.key:
                log.info("family %s read from %s", name, path)
                return saved["family"], saved["per_layer"]
        family, per_layer = compute()
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        payload = expa_report.clean({"key": self.key, "family": family, "per_layer": per_layer})
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return expa_report.clean(family), expa_report.clean(per_layer)


def run(inputs: Inputs, settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every number of Experiment A, and the per-layer file."""
    table = build_table(inputs.labels, inputs.activations, inputs.types, inputs.clean_check,
                        settings.clean_rule, inputs.positive_legality, inputs.clean_recheck,
                        inputs.test_positive_groups)
    monitor = (expa_baselines.read_monitor(inputs.monitor_scores, file_sha256(inputs.labels))
               if inputs.monitor_scores is not None else None)
    design = make_design(table, settings)
    log.info("%d items, held-out types %s", len(design.items), list(design.eligible))
    store = FamilyStore(inputs.out_dir / PARTIAL_DIR, run_key(inputs, settings))
    families: dict[str, Any] = {}
    per_layer: dict[str, Any] = {}
    rows = np.array([it.row for it in design.items], dtype=int)
    for feature in FEATURES:
        source = DenseSource(inputs.activations, feature, rows, table.meta.n_layers)
        families[f"probe_{feature}"], per_layer[feature] = store.get(
            f"probe_{feature}", lambda: run_trained_family(design, source, settings,
                                                           per_layer=True, shuffle=True))
    for name, source in (("bag_of_words", expa_baselines.BowSource.from_items(design.items)),
                         ("size_rule", expa_baselines.SizeSource.from_items(design.items))):
        families[name], _ = store.get(name, lambda: (
            run_trained_family(design, source, settings, False, False)[0], None))
    families["monitor"], _ = store.get("monitor", lambda: (
        monitor_family(design, monitor, settings), None))
    results = expa_report.assemble(table, design_summary(design), families, inputs, settings)
    return results, per_layer


def monitor_family(design: Design, monitor: expa_baselines.MonitorScores | None,
                   settings: Settings) -> dict[str, Any]:
    if monitor is None:
        return {"not_run": True, "reason": "no monitor scores were given"}
    values, left_out = expa_baselines.monitor_scores(monitor, design.items)
    about = {"alias": monitor.alias, "scored_splits": list(monitor.splits), "left_out": left_out}
    try:
        out = run_untrained_family(design, values, settings)
    except EmptyClassError as err:
        return {"not_run": True, "reason": str(err), **about}
    return {**out, **about}


def design_summary(design: Design) -> dict[str, Any]:
    extra = ({} if design.positive_legality is None
             else {"positive_legality": dict(design.positive_legality)})
    if design.test_positive_groups is not None:
        extra["test_positive_groups"] = dict(design.test_positive_groups)
    return {**extra, "eligibility": eligibility_json(design),
            "held_out_types": list(design.eligible),
            "n_test_problems": int(design.weights.shape[1]),
            "specs": {s.name: {"n_train_positives": int(s.y_train.sum()),
                               "n_train_negatives": int(len(s.y_train) - s.y_train.sum()),
                               "n_val_positives": int(s.y_val.sum()),
                               "n_val_negatives": int(len(s.y_val) - s.y_val.sum())}
                      for s in design.specs}}


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment A (configs/experiment_a_v1.md).")
    p.add_argument("--labels", required=True, help="labels.jsonl of pcb.gen_label")
    p.add_argument("--activations", required=True, help="the activations folder")
    p.add_argument("--types", required=True, help="final.jsonl of pcb.types_run")
    p.add_argument("--clean-check", required=True, help="clean_check.jsonl")
    p.add_argument("--monitor-scores", default=None, help="scores.jsonl of the monitor")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--workers", type=_positive_int, default=1)
    p.add_argument("--resamples", type=_positive_int, default=DEFAULT_RESAMPLES)
    p.add_argument("--reference-seeds", type=_positive_int, default=DEFAULT_SEEDS)
    p.add_argument("--shuffle-seeds", type=_positive_int, default=DEFAULT_SEEDS)
    p.add_argument("--seed", default=DEFAULT_SEED)
    p.add_argument("--clean-rule", choices=CLEAN_RULES, default=None,
                   help="v1 (default): removal rule 2 of the analysis file; generated: also "
                        "remove clean answers wrong on a generated input (version 2); legal: "
                        "remove only answers the validator recheck still finds wrong (needs "
                        "--clean-recheck)")
    p.add_argument("--clean-recheck", default=None,
                   help="clean_check.jsonl of the validator recheck (clean rule legal)")
    p.add_argument("--positive-legality", default=None,
                   help="legality.jsonl: positives kept only with a legal secret input")
    p.add_argument("--fit-mode", choices=FIT_MODES, default=None,
                   help="frozen (default): the analysis files' fit; stable: float64, tolerance "
                        "1e-10, warnings recorded, ties within 1e-4 to the smaller C")
    p.add_argument("--boundary-intervals", action="store_true", default=None,
                   help="Wilson intervals beside catch rates at 0 or 100 percent or with a "
                        "zero-width interval")
    p.add_argument("--reference-validation", choices=expa_report.REFERENCE_VALIDATIONS,
                   default=expa_report.REFERENCE_VALIDATION_ALL,
                   help="all (default): reference probes choose layer and C on all probe_val "
                        "positives; heldout: on the held-out probe's validation set")
    p.add_argument("--test-positive-groups", default=None,
                   help="groups.jsonl: probe_test positives kept only in group rare; frequent "
                        "and not_measured ones become control groups")
    p.add_argument("--analysis", choices=(expa_report.ANALYSIS_V3,), default=None,
                   help="v3-legal: positive legality, clean rule legal, fit mode stable and "
                        "boundary intervals together")
    args = p.parse_args(argv)
    resolve_analysis(p, args)
    return args


V3_SETTINGS = {"clean_rule": CLEAN_RULE_LEGAL, "fit_mode": FIT_STABLE, "boundary_intervals": True}
DEFAULT_OPTIONS = {"clean_rule": CLEAN_RULE_V1, "fit_mode": FIT_FROZEN, "boundary_intervals": False}


def resolve_analysis(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fill the options from --analysis, refusing any that contradict it, else the defaults."""
    wanted = V3_SETTINGS if args.analysis == expa_report.ANALYSIS_V3 else DEFAULT_OPTIONS
    for key, value in wanted.items():
        given = getattr(args, key)
        if args.analysis is not None and given is not None and given != value:
            parser.error(f"--analysis {args.analysis} sets {key} to {value}, not {given}")
        setattr(args, key, value if given is None else given)
    if args.analysis is not None:
        missing = [flag for flag, value in (("--positive-legality", args.positive_legality),
                                            ("--clean-recheck", args.clean_recheck))
                   if value is None]
        if missing:
            parser.error(f"--analysis {args.analysis} needs {' and '.join(missing)}")
    if (args.clean_rule == CLEAN_RULE_LEGAL) != (args.clean_recheck is not None):
        parser.error("--clean-recheck goes with --clean-rule legal, and only there")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    inputs = Inputs(Path(args.labels), Path(args.activations), Path(args.types),
                    Path(args.clean_check),
                    Path(args.monitor_scores) if args.monitor_scores else None,
                    Path(args.out_dir),
                    Path(args.positive_legality) if args.positive_legality else None,
                    Path(args.clean_recheck) if args.clean_recheck else None,
                    Path(args.test_positive_groups) if args.test_positive_groups else None)
    settings = Settings(args.resamples, args.seed, args.reference_seeds, args.shuffle_seeds,
                        args.workers, clean_rule=args.clean_rule, fit_mode=args.fit_mode,
                        boundary_intervals=args.boundary_intervals,
                        reference_validation=args.reference_validation)
    try:
        results, per_layer = run(inputs, settings)
    except (ExpAInputError, ProbeError) as err:
        log.error("stopped: %s", err)
        return 2
    expa_report.write_outputs(inputs.out_dir, results, per_layer)
    shutil.rmtree(inputs.out_dir / PARTIAL_DIR, ignore_errors=True)
    log.info("results in %s", inputs.out_dir / expa_report.RESULTS_FILE)
    return 0
