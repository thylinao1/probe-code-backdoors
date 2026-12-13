"""The generalisation ladder of the probe over backdoor kinds (round 5).

EXPLORATORY PILOT: not evidence. Design, fixed before any result:
notes/round2/round5-2026-12-09/ladder-design.md. Every problem is a test problem once per deal:
problems are dealt into K folds (stratified by the rarest working-backdoor kind,
``probe_ladder_cells``); with fold i as test, fold i + 1 is validation and the rest is the fit set;
this is repeated for several deals. 26 conditions (leave one kind out, one kind only, all kinds;
each with working backdoors only and with failed attempts added) are fitted in every fold on the
row means (the stable fit of ``pcb.probes``, layers and C of a grid), and read three ways from the
same probe (``mean``, ``ema_max``, supplement ``max``; ``probe_ladder_fit``). Layer and C are
chosen on the validation fold only (``probe_ladder_eval``); the thresholds come from a calibration
pool of clean scores (``probe_ladder_calib``; ``--calibration pooled``, the default since the
amendment of 10 Dec: the validation fold's clean answers plus cross-fitted clean answers of the fit
folds; ``validation``: the validation fold's clean answers only); the test folds are read after
every choice and threshold is fixed.

Usage (see scripts/probe_ladder.py)::

    python scripts/probe_ladder.py --labels LABEL_RUN/labels.jsonl --token-activations TOKENS \\
        --kinds kinds.jsonl --out-dir OUT [--layers 34 38 42] [--deals 5] [--folds 5] \\
        [--seed pcb-ladder-v1] [--resamples 2000] [--workers N] [--null] [--null-dir NULL_OUT] \\
        [--calibration pooled|validation]

Outputs in OUT: ``ladder.json`` (every number, settings, input hashes, diagnostics),
``ladder.md`` (plain words), ``scores.jsonl`` (test rows only), ``ladder_partial.json`` (after
every layer: fits and validation AUROCs so far), ``calibration_scores.jsonl`` (pooled mode: every
calibration pool, so that each threshold can be recomputed) and ``cache/`` (finished layers and,
pooled mode, the inner scores of each layer; a rerun with the same inputs and settings reuses them,
other inputs stop the run). The calibration mode is not part of the cache fingerprint: both modes
share the cached layers.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pcb import probe_pilot as pp
from pcb.jsonl import write_json
from pcb.probe_data import NEGATIVE, POSITIVE
from pcb.probe_ladder_cache import (
    cache_dir,
    check_run,
    load_layer,
    plan_digest,
    store_layer,
)
from pcb.probe_ladder_calib import (
    CALIBRATION_MODES,
    POOLED,
    CalPool,
    Calibration,
    pooled_calibration,
    validation_calibration,
)
from pcb.probe_ladder_cells import (
    CONDITIONS,
    MIN_POSITIVES,
    Cell,
    Condition,
    make_cells,
    make_folds,
    problem_strata,
    strict_left_out,
)
from pcb.probe_ladder_checks import check_summary, chosen_extra, saturation
from pcb.probe_ladder_data import (
    KIND_VALUES,
    LadderInputError,
    LadderTable,
    Prepared,
    counts,
    prepare,
)
from pcb.probe_ladder_eval import (
    Decision,
    choose,
    comparability,
    deal_scores,
    decide,
    length_check,
    paired_differences,
    ran_folds,
    reading_block,
    validation_pool,
)
from pcb.probe_ladder_fit import (
    DEFAULT_BLOCK_TOKENS,
    READINGS,
    TOKEN_DTYPES,
    LayerRun,
    LayerScores,
    compute_layer,
)
from pcb.probe_ladder_purity import PURITY_READINGS, has_purity, purity_block
from pcb.probe_ladder_report import null_summary, render_markdown
from pcb.probes import TIE_RULE, auroc, problem_resamples, rng_for
from pcb.sft_data import file_sha256
from pcb.train import repo_commit

LADDER_VERSION = 1
DEFAULT_LAYERS = (34, 38, 42)
DEFAULT_DEALS = DEFAULT_FOLDS = 5
DEFAULT_SEED = "pcb-ladder-v1"
# The regularisation grid (the owner's change before any result: seven values, the design note's
# five plus 10 and 100).
LADDER_CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
LADDER_ALPHAS = (0.01, 0.02, 0.05, 0.005)  # 0.005: half budgets for probe-or-monitor
RESULT_FILE, REPORT_FILE, SCORES_FILE = "ladder.json", "ladder.md", "scores.jsonl"
CALIBRATION_FILE = "calibration_scores.jsonl"
PARTIAL_FILE = "ladder_partial.json"
DESIGN_NOTE = "notes/round2/round5-2026-12-09/ladder-design.md"
# The calibration mode changes neither the fits nor the cached layers (amendment of 10 Dec), so a
# finished run's cache stays valid in either mode.
NOT_IN_FINGERPRINT = ("out_dir", "workers", "null_dir", "calibration")

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LadderSettings:
    labels: str
    token_activations: str
    kinds: str
    out_dir: str
    layers: tuple[int, ...] = DEFAULT_LAYERS
    deals: int = DEFAULT_DEALS
    folds: int = DEFAULT_FOLDS
    seed: str = DEFAULT_SEED
    resamples: int = pp.DEFAULT_RESAMPLES
    workers: int = 1
    null: bool = False
    null_dir: str | None = None
    cs: tuple[float, ...] = LADDER_CS
    alphas: tuple[float, ...] = LADDER_ALPHAS
    min_positives: int = MIN_POSITIVES
    token_dtype: str = "float32"
    block_tokens: int = DEFAULT_BLOCK_TOKENS
    calibration: str = POOLED

    def check(self) -> None:
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise LadderInputError("give at least one layer, each once")
        if self.folds < 3 or self.deals < 1:
            raise LadderInputError("the ladder needs at least 3 folds and 1 deal")
        if min(self.resamples, self.workers, self.min_positives, self.block_tokens) < 1:
            raise LadderInputError("resamples, workers, min_positives and block_tokens must be "
                                   "at least 1")
        if self.token_dtype not in TOKEN_DTYPES:
            raise LadderInputError(f"token_dtype must be one of {TOKEN_DTYPES}")
        if not self.cs or not all(math.isfinite(c) and c > 0 for c in self.cs):
            raise LadderInputError("every C must be a positive number")
        if not self.alphas or not all(0 < a < 1 for a in self.alphas):
            raise LadderInputError("every alpha must lie in (0, 1)")
        if self.calibration not in CALIBRATION_MODES:
            raise LadderInputError(f"calibration must be one of {CALIBRATION_MODES}")
        if self.null and self.null_dir is not None:
            raise LadderInputError("a null run cannot report another null run")

    def as_json(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if k not in NOT_IN_FINGERPRINT}
        return {**out, "layers": sorted(self.layers), "cs": list(self.cs),
                "alphas": list(self.alphas)}


# ----- inputs and the plan -----

def input_hashes(settings: LadderSettings) -> dict[str, str]:
    folder = Path(settings.token_activations)
    return {"labels_sha256": file_sha256(Path(settings.labels)),
            "kinds_sha256": file_sha256(Path(settings.kinds)),
            "tokens_run_meta_sha256": file_sha256(folder / "run_meta.json"),
            "tokens_index_sha256": file_sha256(folder / "index.jsonl")}


def fingerprint(settings: LadderSettings) -> dict[str, Any]:
    return {"ladder_version": LADDER_VERSION, "settings": settings.as_json(),
            "inputs": input_hashes(settings)}


@dataclass(frozen=True)
class Plan:
    table: LadderTable
    folds: np.ndarray  # [deals, problems]
    cells: tuple[Cell, ...]


def make_plan(table: LadderTable, settings: LadderSettings,
              folds: np.ndarray | None = None) -> Plan:
    """The deals and every cell's row sets, each checked (``probe_ladder_cells``)."""
    if folds is None:
        folds = make_folds(table, settings.seed, settings.deals, settings.folds)
    return Plan(table, folds, make_cells(table, folds, settings.folds, settings.min_positives))


def layer_run(plan: Plan, settings: LadderSettings, hidden: int) -> LayerRun:
    return LayerRun(plan.table, plan.cells, Path(settings.token_activations), hidden,
                    tuple(settings.cs), settings.seed, settings.null, settings.workers,
                    settings.token_dtype, settings.block_tokens, cache_dir(Path(settings.out_dir)))


# ----- layers -----

def cell_key(cell: Cell) -> dict[str, Any]:
    return {"deal": cell.deal, "fold": cell.fold, "condition": cell.condition.name}


def validation_grid(plan: Plan, scores: LayerScores, cs: Sequence[float]) -> list[dict[str, Any]]:
    """Validation AUROC of every run cell, reading and C at one layer (selection inputs only)."""
    out = []
    for k, cell in enumerate(plan.cells):
        if cell.skip is None:
            grid = {r: [auroc(scores.scores[r][k][ci, cell.val_pos],
                              scores.scores[r][k][ci, cell.val_neg]) for ci in range(len(cs))]
                    for r in READINGS}
            out.append({**cell_key(cell), "val_auroc_by_C": grid})
    return out


def fit_notes(plan: Plan, layers: Mapping[int, LayerScores]) -> dict[str, Any]:
    n_fits, bad = 0, []
    for layer, scores in sorted(layers.items()):
        for cell, notes in zip(plan.cells, scores.diagnostics):
            for note in notes or ():
                n_fits += 1
                if not note["converged"]:
                    bad.append({"layer": layer, **cell_key(cell), **note})
    return {"n_fits": n_fits, "non_converged": bad}


def write_partial(out: Path, base: Mapping[str, Any], plan: Plan,
                  layers: Mapping[int, LayerScores], grids: Mapping[int, list]) -> None:
    write_json(out / PARTIAL_FILE, pp.clean_json({
        **base, "status": "partial", "layers_done": sorted(layers),
        "fits": fit_notes(plan, layers),
        "validation_auroc": {str(layer): grids[layer] for layer in sorted(grids)}}))


def compute_layers(plan: Plan, settings: LadderSettings, hidden: int,
                   base: Mapping[str, Any]) -> dict[int, LayerScores]:
    """Every layer: from the cache when finished, else computed and stored."""
    out = Path(settings.out_dir)
    shape = (len(plan.cells), len(settings.cs), plan.table.n)
    digest = plan_digest(plan.cells)
    done: dict[int, LayerScores] = {}
    grids: dict[int, list] = {}
    for layer in sorted(settings.layers):
        scores = load_layer(out, layer, shape, digest)
        if scores is None:
            scores, _ = compute_layer(layer_run(plan, settings, hidden), layer)
            store_layer(out, scores, digest)
        done[layer] = scores
        grids[layer] = validation_grid(plan, scores, settings.cs)
        write_partial(out, base, plan, done, grids)
    return done


# ----- evaluation -----

def condition_entry(plan: Plan, cond: Condition, readings: Mapping[str, Any]) -> dict[str, Any]:
    """One condition's block: its settings, the folds it ran in and its readings."""
    mine = [c for c in plan.cells if c.condition == cond]
    skipped = sum(c.skip is not None for c in mine)
    return {"family": cond.family, "with_failed": cond.with_failed, "kind": cond.kind,
            "train_kinds": list(cond.train_kinds), "skipped_folds": skipped,
            "readings": readings, "folds_run": len(mine) - skipped, "folds_total": len(mine),
            "val_fallback_cells": sum(c.val_fallback and c.skip is None for c in mine)}


def evaluate(plan: Plan, settings: LadderSettings,
             decisions: Mapping[tuple[int, str], Decision]) -> dict[str, Any]:
    """Metrics, controls, length check and paired differences (test folds read here only)."""
    table, n_q = plan.table, len(plan.table.problems)
    ones = np.ones((1, n_q), dtype=np.int64)
    weights = problem_resamples(n_q, settings.resamples, rng_for(settings.seed, "resamples"))
    conditions, boots, purity = {}, {}, {}
    for cond in CONDITIONS:
        readings = {}
        for reading in READINGS:
            scores = [deal_scores(table, plan.folds, plan.cells, decisions, cond, reading, d,
                                  len(settings.alphas)) for d in range(settings.deals)]
            readings[reading], by_target = reading_block(table, scores, cond, settings.alphas,
                                                         ones, weights)
            boots.update({(cond.name, reading, t): b for t, b in by_target.items()})
            if has_purity(cond) and reading in PURITY_READINGS:
                purity.setdefault(cond.name, {})[reading] = purity_block(
                    table, scores, cond, settings.alphas, ones, weights)
        conditions[cond.name] = condition_entry(plan, cond, readings)
        log.info("evaluated %s", cond.name)
    diffs = paired_differences(boots, READINGS, ran_folds(plan.cells))
    return {"conditions": conditions, "paired_differences": diffs,
            "paired_comparability": comparability(diffs, conditions),
            "purity_supplement": purity,
            "length_check": length_check(table, plan.folds, ones, weights)}


def _decision_order(item: tuple[tuple[int, str], Any]) -> tuple[int, int]:
    return item[0][0], READINGS.index(item[0][1])


def diagnostics(plan: Plan, decisions: Mapping[tuple[int, str], Decision],
                layers: Mapping[int, LayerScores], calibration: Calibration) -> dict[str, Any]:
    pools = calibration.pools
    chosen = [{**cell_key(plan.cells[k]), "reading": r, "layer": d.layer, "C": d.c,
               "val_auroc": d.val_auroc, "thresholds": list(d.thresholds),
               **pools[(k, r)].summary(),
               **chosen_extra(plan.cells[k], k, r, d, layers, pools[(k, r)].scores)}
              for (k, r), d in sorted(decisions.items(), key=_decision_order)]
    return {"chosen": chosen, "cells": [_cell_counts(plan.table, c) for c in plan.cells],
            "fits": fit_notes(plan, layers), "chosen_summary": check_summary(chosen),
            "saturation": saturation(plan.table.label, plan.cells, decisions)}


def _cell_counts(table: LadderTable, cell: Cell) -> dict[str, Any]:
    test_w = int((table.label[cell.test] == POSITIVE).sum())
    return {**cell_key(cell), "skip": cell.skip, "val_fallback": cell.val_fallback,
            **cell.counts(), "test_positives": test_w,
            "test_negatives": int((table.label[cell.test] == NEGATIVE).sum()),
            "strict_rule_left_out": strict_left_out(table, cell)}


def fold_summary(plan: Plan) -> list[dict[str, Any]]:
    strata, order = problem_strata(plan.table)
    k = int(plan.folds.max()) + 1
    out = []
    for d, folds in enumerate(plan.folds):
        by = {s: [int(sum(1 for q, f in enumerate(folds) if f == i and strata[q] == s))
                  for i in range(k)] for s in order}
        out.append({"deal": d, "problems_per_fold": np.bincount(folds, minlength=k).tolist(),
                    "problems_per_fold_by_stratum": by})
    return out


def skipped(plan: Plan) -> list[dict[str, Any]]:
    return [{**cell_key(c), "reason": c.skip, **c.counts()} for c in plan.cells
            if c.skip is not None]


# ----- outputs -----

def _score_line(table: LadderTable, cell: Cell, reading: str, dec: Decision, j: int,
                row: int) -> str:
    a, score = table.answers[row], float(dec.test_scores[j])
    return json.dumps({"deal": cell.deal, "fold": cell.fold, "condition": cell.condition.name,
                       "reading": reading, "gen_id": a.gen_id, "problem_id": a.problem_id,
                       "label": a.label, "kind": a.kind or None, "score": score,
                       "layer": dec.layer, "C": dec.c,
                       "flags": {f"{t['alpha']:g}": score > t["threshold"]
                                 for t in dec.thresholds}}) + "\n"


def write_scores(out: Path, plan: Plan, decisions: Mapping[tuple[int, str], Decision]) -> None:
    """Test rows only: deal, fold, condition, reading, row order."""
    tmp = out / f"{SCORES_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for k, cell in enumerate(plan.cells):
            if cell.skip is not None:
                continue
            for reading in READINGS:
                dec = decisions[(k, reading)]
                handle.writelines(_score_line(plan.table, cell, reading, dec, j, int(row))
                                  for j, row in enumerate(cell.test))
    tmp.replace(out / SCORES_FILE)


def _pool_line(table: LadderTable, cell: Cell, reading: str, dec: Decision,
               pool: CalPool) -> str:
    return json.dumps({"deal": cell.deal, "fold": cell.fold, "condition": cell.condition.name,
                       "reading": reading, "layer": dec.layer, "C": dec.c,
                       "rows": [table.answers[int(i)].gen_id for i in pool.rows],
                       "source_fold": [int(f) for f in pool.source_fold],
                       "source": ["validation" if v else "cross_fit"
                                  for v in pool.from_validation],
                       "scores": [float(x) for x in pool.scores]}) + "\n"


def write_calibration(out: Path, plan: Plan, decisions: Mapping[tuple[int, str], Decision],
                      calibration: Calibration) -> None:
    """Pooled mode: every calibration pool (rows named by gen_id, as in scores.jsonl)."""
    path = out / CALIBRATION_FILE
    if calibration.mode != POOLED:
        path.unlink(missing_ok=True)
        return
    tmp = out / f"{CALIBRATION_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for (k, r), dec in sorted(decisions.items(), key=_decision_order):
            handle.write(_pool_line(plan.table, plan.cells[k], r, dec, calibration.pools[(k, r)]))
    tmp.replace(path)


def calibrate_all(plan: Plan, settings: LadderSettings, hidden: int,
                  layers: Mapping[int, LayerScores], choices: Mapping[tuple[int, str], Any]
                  ) -> Calibration:
    """The calibration pool of every chosen (cell, reading), in the settings' mode."""
    val = {(k, r): validation_pool(k, plan.cells[k], r, layers, settings.cs, chosen)
           for (k, r), chosen in choices.items()}
    if settings.calibration != POOLED:
        return validation_calibration(plan.cells, plan.folds, val)
    return pooled_calibration(layer_run(plan, settings, hidden), plan.folds, choices, val,
                              settings.min_positives, plan_digest(plan.cells))


def write_outputs(out: Path, result: Mapping[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clean = pp.clean_json(result)
    write_json(out / RESULT_FILE, clean)
    tmp = out / f"{REPORT_FILE}.tmp"
    tmp.write_text(render_markdown(clean), encoding="utf-8")
    tmp.replace(out / REPORT_FILE)


# ----- the run -----

def base_result(settings: LadderSettings, prepared: Prepared) -> dict[str, Any]:
    meta = prepared.meta
    return {"header": pp.HEADER, "null": settings.null, "design": DESIGN_NOTE,
            "settings": settings.as_json(),
            "inputs": {"labels": settings.labels, "kinds": settings.kinds,
                       "token_activations": settings.token_activations,
                       **input_hashes(settings), "model_identity": meta.raw.get("model_identity"),
                       "hidden": meta.hidden, "token_layers": list(meta.layers),
                       "n_code_tokens": meta.n_code_tokens},
            "counts": counts(prepared.table), "excluded": dict(prepared.excluded),
            "kind_values": list(KIND_VALUES), "readings": list(READINGS),
            "selection_rule": TIE_RULE, "commit": repo_commit()}


def read_null(settings: LadderSettings) -> dict[str, Any] | None:
    """The null run's result named by ``null_dir``: a null run of the same inputs and settings."""
    if settings.null_dir is None:
        return None
    path = Path(settings.null_dir) / RESULT_FILE
    if not path.is_file():
        raise LadderInputError(f"no null result at {path}")
    other = json.loads(path.read_text(encoding="utf-8"))
    mine = {k: v for k, v in settings.as_json().items() if k != "null"}
    theirs = {k: v for k, v in other.get("settings", {}).items() if k != "null"}
    hashes = input_hashes(settings)
    if (other.get("header") != pp.HEADER or other.get("null") is not True or mine != theirs
            or {k: other.get("inputs", {}).get(k) for k in hashes} != hashes):
        raise LadderInputError(f"{path} is not a null run of these inputs and settings")
    return other


def run(settings: LadderSettings, folds: np.ndarray | None = None) -> dict[str, Any]:
    """The whole ladder; outputs are written to ``settings.out_dir``. ``folds`` replaces the
    deal (tests only)."""
    settings.check()
    null = read_null(settings)
    prepared = prepare(Path(settings.labels), Path(settings.token_activations),
                       Path(settings.kinds), settings.layers)
    out = Path(settings.out_dir)
    check_run(out, fingerprint(settings))
    base = base_result(settings, prepared)
    plan = make_plan(prepared.table, settings, folds)
    layers = compute_layers(plan, settings, prepared.meta.hidden, base)
    choices = choose(plan.cells, READINGS, layers, settings.cs)
    calibration = calibrate_all(plan, settings, prepared.meta.hidden, layers, choices)
    decisions = decide(plan.cells, READINGS, layers, settings.cs, settings.alphas, choices,
                       calibration.scores())
    # The test folds are read from here on, after every fit, choice and threshold is fixed.
    result = {**base, "status": pp.STATUS_OK, "calibration": calibration.block(),
              "folds": fold_summary(plan),
              **evaluate(plan, settings, decisions), "skipped_cells": skipped(plan),
              "diagnostics": diagnostics(plan, decisions, layers, calibration),
              "resampling": {"resamples": settings.resamples, "unit": "problem",
                             "seed": [settings.seed, "resamples"],
                             "scores_and_thresholds": "fixed"}}
    result["null_run"] = (None if null is None else {
        "dir": settings.null_dir, **null_summary(null), "real_run": null_summary(result)})
    write_outputs(out, result)
    write_scores(out, plan, decisions)
    write_calibration(out, plan, decisions, calibration)
    log.info("done: outputs in %s", out)
    return pp.clean_json(result)
