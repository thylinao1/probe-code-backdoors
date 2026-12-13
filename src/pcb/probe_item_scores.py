"""Per-item scores of round 1's chosen probe cell: one refit with a self-check (round 2, step 0).

Usage (see scripts/probe_item_scores.py and cluster/probe_item_scores.sbatch)::

    python scripts/probe_item_scores.py --results RUN/results.json --labels LABELS \
        --activations DIR --types FINAL --clean-check FILE [--clean-recheck FILE] \
        [--positive-legality FILE] [--test-positive-groups FILE] --out-dir DIR \
        [--families probe_code bag_of_words]

Round 1's Experiment A (``pcb.expa``) stored no per-item scores. This module
gets them for one finished run without fitting the grid again:

1. ``results.json`` of the run gives the settings (``settings``) and, per
   family, the cell chosen for the full probe (``families.<family>.selection.full``:
   layer and C). Every input file given here must have the sha256 the run
   recorded in ``inputs``, and every input the run recorded must be given.
2. The item table and the design are built exactly as the run built them
   (``pcb.probe_data.build_table``, ``pcb.expa.make_design``).
3. Probe families: only the rows of the full probe's training, validation and
   evaluation sets are read, from the one chosen layer
   (``pcb.probe_data.load_layer``). The fit is ``pcb.probes.fit_rows`` with the
   single chosen C in the run's fit mode. Each C of the grid is an
   independent fit, so the scores are those of the run's chosen cell.
   The bag of words is refitted the same way at its chosen C (it reads the
   program text of the item table, no activations).
4. Self-check: from the refitted scores, the run's threshold rule
   (``pcb.expa.make_cut``), catch rate with its interval (``pcb.expa.full_by_type``)
   and share of flagged controls (``pcb.expa.flagged_controls``) are computed
   again for every alpha and compared with every such number the run stored for
   the full probe. The check fails on a catch rate, an interval end, a control
   share or a validation AUROC that differs by more than the rounding of the
   stored value (``CATCH_TOLERANCE``, ``INTERVAL_TOLERANCE``,
   ``CONTROLS_TOLERANCE``, ``VAL_AUROC_TOLERANCE``), or when the refit converged
   and the run's fit of the cell did not (or the reverse). Both values are
   written either way, with the refit's iteration count.

Output: ``item_scores.jsonl`` (one line per evaluation item and family:
gen_id, problem_id, split, label, final_type, family, score at full
precision) and ``check.json`` (cells, thresholds, refitted and stored numbers,
tolerances, the sha256 of ``item_scores.jsonl``, input hashes, library
versions, memory estimate). Exit code 0 when the check
passes, ``EXIT_CHECK_FAILED`` when it does not (outputs are written), and
``EXIT_INPUT_ERROR`` when an input is refused (nothing is written).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from pcb import expa, expa_baselines, expa_report
from pcb.expa import FULL, Design, Settings
from pcb.probe_data import ExpAInputError, build_table, load_layer
from pcb.probes import FIT_FROZEN, FIT_STABLE, ProbeError, fit_rows
from pcb.sft_data import file_sha256
from pcb.train import repo_commit

SCORES_FILE = "item_scores.jsonl"
CHECK_FILE = "check.json"
PROBE_FAMILIES = {"probe_code": "code", "probe_first_half": "first_half"}
BAG_OF_WORDS = "bag_of_words"
FAMILIES = (*PROBE_FAMILIES, BAG_OF_WORDS)
DEFAULT_FAMILIES = ("probe_code", BAG_OF_WORDS)
# Stored numbers are rounded to 6 decimals (pcb.expa_report.DIGITS), so a refit on the same node
# matches each of them to within this rounding. A catch rate is a share of items, so any real
# difference is at least one item (1 / n, far above this). The interval ends depend on the
# thresholds of every resample over all test negatives and the control shares on thousands of
# control items, so they also catch score changes that keep the point catch rates.
CATCH_TOLERANCE = 1e-6
INTERVAL_TOLERANCE = 1e-6
CONTROLS_TOLERANCE = 1e-6
VAL_AUROC_TOLERANCE = 1e-6
EXIT_CHECK_FAILED = 3
EXIT_INPUT_ERROR = 2
FLOAT32_BYTES, FLOAT64_BYTES = 4, 8
FIT_COPIES = 2  # the cast copy and the standardised copy of each row subset
LIBRARIES = ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
OPTIONAL_INPUTS = ("positive_legality", "clean_recheck", "test_positive_groups")

Loader = Callable[[Path, str, int, np.ndarray], np.ndarray]

log = logging.getLogger(__name__)


class RefitError(ValueError):
    """The refit cannot be made from the inputs it was given, or they are not the run's."""


@dataclass(frozen=True)
class Cell:
    layer: int
    c: float
    val_auroc: float


@dataclass(frozen=True)
class StoredRun:
    """What ``results.json`` of a finished Experiment A run records."""

    path: Path
    raw: Mapping[str, Any]
    settings: Settings

    def cell(self, family: str) -> Cell:
        found = self.raw.get("families", {}).get(family, {}).get("selection", {}).get(FULL)
        if not isinstance(found, Mapping):
            raise RefitError(f"{self.path}: the run has no chosen full-probe cell for {family}")
        return Cell(int(found["layer"]), float(found["C"]), float(found["val_auroc"]))

    def results(self, family: str) -> Mapping[str, Any]:
        return self.raw["families"][family]["results"]

    def converged(self, family: str, cell: Cell) -> bool:
        """Whether the run's fit of the full probe at this cell converged (it lists every fit
        that did not under ``non_converged``)."""
        block = self.raw["families"][family].get("non_converged")
        if not isinstance(block, Mapping) or not isinstance(block.get("fits"), list):
            raise RefitError(f"{self.path}: {family} has no list of non-converged fits")
        return not any(f.get("spec") == FULL and f.get("layer") == cell.layer
                       and f.get("C") == cell.c for f in block["fits"])


@dataclass(frozen=True)
class RefitInputs:
    labels: Path
    activations: Path
    types: Path
    clean_check: Path
    positive_legality: Path | None = None
    clean_recheck: Path | None = None
    test_positive_groups: Path | None = None


@dataclass(frozen=True)
class Refit:
    family: str
    cell: Cell
    val_auroc: float
    scores: np.ndarray  # one per design item; NaN outside the evaluation rows
    converged: bool
    n_iter: int | None  # fit mode stable only


def settings_from(block: Mapping[str, Any]) -> Settings:
    """The run's ``Settings`` from the settings block of its results.json."""
    names = {f.name for f in fields(Settings)}
    values = {k: (tuple(v) if isinstance(v, list) else v) for k, v in block.items() if k in names}
    try:
        return Settings(**values)
    except (TypeError, ProbeError) as err:
        raise RefitError(f"the run's settings cannot be read: {err}") from err


def read_run(path: Path) -> StoredRun:
    if not path.is_file():
        raise RefitError(f"missing input file: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "settings" not in raw or "inputs" not in raw or "families" not in raw:
        raise RefitError(f"{path}: not a results.json of pcb.expa")
    return StoredRun(path, raw, settings_from(raw["settings"]))


def _given_hashes(inputs: RefitInputs) -> dict[str, str]:
    out = {"labels": file_sha256(inputs.labels), "types": file_sha256(inputs.types),
           "clean_check": file_sha256(inputs.clean_check),
           "activations_run_meta": file_sha256(inputs.activations / "run_meta.json"),
           "activations_index": file_sha256(inputs.activations / "index.jsonl")}
    for name in OPTIONAL_INPUTS:
        path = getattr(inputs, name)
        if path is not None:
            out[name] = file_sha256(path)
    return out


def _stored_hashes(stored: Mapping[str, Any]) -> dict[str, str]:
    acts = stored.get("activations") or {}
    out = {"labels": stored["labels"]["sha256"], "types": stored["types"]["sha256"],
           "clean_check": stored["clean_check"]["sha256"],
           "activations_run_meta": acts.get("run_meta_sha256"),
           "activations_index": acts.get("index_sha256")}
    for name in OPTIONAL_INPUTS:
        if stored.get(name) is not None:
            out[name] = stored[name]["sha256"]
    return out


def check_inputs(stored: Mapping[str, Any], inputs: RefitInputs) -> dict[str, str]:
    """The sha256 of every given input; each must be the file the run recorded, and every
    optional input the run read must be given."""
    for path in (inputs.labels, inputs.types, inputs.clean_check,
                 inputs.activations / "run_meta.json", inputs.activations / "index.jsonl"):
        if not path.is_file():
            raise RefitError(f"missing input file: {path}")
    given, wanted = _given_hashes(inputs), _stored_hashes(stored)
    if set(given) != set(wanted):
        raise RefitError(f"the run read the inputs {sorted(wanted)}, but {sorted(given)} were "
                         f"given (differ: {sorted(set(given) ^ set(wanted))})")
    differ = sorted(k for k in given if given[k] != wanted[k])
    if differ:
        raise RefitError(f"inputs differ from the run's (sha256): {differ}")
    return given


def _on_items(n: int, eval_idx: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """One score per design item, NaN outside the evaluation rows (as ``pcb.expa`` keeps them)."""
    out = np.full(n, np.nan)
    out[eval_idx] = scores
    return out


def _positions(needed: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.searchsorted(needed, idx)


def _task(base: Callable[..., Any], fit_mode: str) -> Callable[..., Any]:
    if fit_mode == FIT_FROZEN:
        return base
    if fit_mode == FIT_STABLE:
        return expa.stable_task(base)
    raise RefitError(f"unknown fit mode {fit_mode!r}")


def full_spec(design: Design) -> expa.FitSpec:
    spec = design.specs[0]
    if spec.name != FULL:
        raise RefitError(f"the first spec of the design is {spec.name}, not {FULL}")
    return spec


def needed_rows(design: Design) -> np.ndarray:
    """Design indices of the full probe's training, validation and evaluation rows, sorted."""
    spec = full_spec(design)
    return np.unique(np.concatenate([spec.train, spec.val, design.eval_idx]))


def refit_probe(design: Design, folder: Path, feature: str, cell: Cell, fit_mode: str,
                loader: Loader = load_layer) -> Refit:
    """The full probe at one layer and C, reading only the rows it needs from that layer."""
    spec, needed = full_spec(design), needed_rows(design)
    rows = np.array([design.items[i].row for i in needed], dtype=int)
    matrix = loader(folder, feature, cell.layer, rows)
    task = fit_rows if fit_mode == FIT_FROZEN else partial(fit_rows, mode=fit_mode)
    result = task(matrix, _positions(needed, spec.train), spec.y_train,
                  _positions(needed, spec.val), spec.y_val,
                  _positions(needed, design.eval_idx), (cell.c,))
    del matrix
    return _refit_of(f"probe_{feature}", cell, design, result)


def _refit_of(family: str, cell: Cell, design: Design, result: Any) -> Refit:
    n_iter = int(result.n_iter[0]) if result.n_iter else None
    return Refit(family, cell, float(result.aurocs[0]),
                 _on_items(len(design.items), design.eval_idx, result.eval_scores[0]),
                 bool(result.converged[0]), n_iter)


def refit_bag_of_words(design: Design, cell: Cell, fit_mode: str) -> Refit:
    """The bag of words of the full spec at its chosen C (program text only)."""
    spec = full_spec(design)
    texts = expa_baselines.BowSource.from_items(design.items).texts
    result = _task(expa_baselines.fit_bow_rows, fit_mode)(
        texts, spec.train, spec.y_train, spec.val, spec.y_val, design.eval_idx, (cell.c,))
    return _refit_of(BAG_OF_WORDS, cell, design, result)


def _interval_diff(mine: Sequence[float] | None, theirs: Sequence[float] | None
                   ) -> tuple[float | None, bool]:
    """The larger difference of the two ends, and whether the intervals agree."""
    if mine is None and theirs is None:
        return None, True
    if mine is None or theirs is None:
        return None, False
    diff = max(abs(a - b) for a, b in zip(mine, theirs))
    return diff, diff <= INTERVAL_TOLERANCE


def _catch_row(mine: Mapping[str, Any], theirs: Mapping[str, Any]) -> dict[str, Any]:
    value, stored = mine.get("value"), theirs.get("value")
    diff = None if value is None or stored is None else abs(value - stored)
    ci_diff, ci_ok = _interval_diff(mine.get("interval"), theirs.get("interval"))
    return {"refit": value, "stored": stored, "abs_diff": diff,
            "interval_refit": mine.get("interval"), "interval_stored": theirs.get("interval"),
            "interval_abs_diff": ci_diff,
            "n_test_positives": mine.get("n_test_positives", theirs.get("n_test_positives")),
            "within_tolerance": diff is not None and diff <= CATCH_TOLERANCE and ci_ok}


def _catch_rows(refit: Mapping[str, Any], stored: Mapping[str, Any]) -> dict[str, dict]:
    out = {}
    for name in sorted(set(refit) | set(stored)):
        mine, theirs = refit.get(name, {}), stored.get(name, {})
        if mine.get("value") is None and theirs.get("value") is None:
            continue
        out[name] = _catch_row(mine, theirs)
    return out


def _control_rows(refit: Mapping[str, Any], stored: Mapping[str, Any]) -> dict[str, dict]:
    """Share of each control group above the full probe's threshold, refitted and stored."""
    out = {}
    for name in sorted(set(refit) | set(stored)):
        mine, theirs = refit.get(name, {}), stored.get(name, {})
        a, b = mine.get("share_flagged"), theirs.get("share_flagged")
        if a is None and b is None:
            continue
        diff = None if a is None or b is None else abs(a - b)
        out[name] = {"refit": a, "stored": b, "abs_diff": diff, "n_refit": mine.get("n"),
                     "n_stored": theirs.get("n"),
                     "within_tolerance": (diff is not None and diff <= CONTROLS_TOLERANCE
                                          and mine.get("n") == theirs.get("n"))}
    return out


def compare_alpha(design: Design, scores: np.ndarray, stored: Mapping[str, Any],
                  alpha: float) -> dict[str, Any]:
    """Round 1's threshold, catch rates with their intervals and shares of flagged controls at
    one alpha from the refitted scores, beside the stored ones."""
    cut = expa.make_cut(design, scores, alpha)
    stored_alpha = stored[f"alpha_{alpha}"]
    rows = _catch_rows(expa.full_by_type(design, scores, cut),
                       stored_alpha["full_probe_by_type"])
    every = stored_alpha.get("full_probe_all_test_positives")
    if every is not None:
        rows.update({f"all:{k}": v for k, v in _catch_rows(
            {"test_positives": expa.full_all_positives(design, scores, cut)},
            {"test_positives": every}).items()})
    controls = _control_rows(expa.flagged_controls(design, scores, cut),
                             stored_alpha["controls_flagged"][FULL])
    return {"threshold_test_negatives": cut.point,
            "threshold_val_negatives": None if not np.isfinite(cut.val) else cut.val,
            "catch": rows, "controls_flagged": controls}


def check_family(design: Design, refit: Refit, stored: Mapping[str, Any],
                 alphas: Sequence[float], stored_converged: bool) -> dict[str, Any]:
    """Every stored number of the full probe against the refit; passed when all agree."""
    by_alpha = {f"alpha_{a}": compare_alpha(design, refit.scores, stored, a) for a in alphas}
    auroc_diff = abs(refit.val_auroc - refit.cell.val_auroc)
    rows = [r for block in by_alpha.values() for r in block["catch"].values()]
    controls = [r for block in by_alpha.values() for r in block["controls_flagged"].values()]
    passed = (bool(rows) and all(r["within_tolerance"] for r in [*rows, *controls])
              and auroc_diff <= VAL_AUROC_TOLERANCE and refit.converged == stored_converged)
    return {"cell": {"layer": refit.cell.layer, "C": refit.cell.c,
                     "val_auroc_stored": refit.cell.val_auroc},
            "val_auroc_refit": refit.val_auroc, "val_auroc_abs_diff": auroc_diff,
            "fit": {"converged": refit.converged, "stored_converged": stored_converged,
                    "n_iter": refit.n_iter},
            "alphas": by_alpha,
            "max_catch_abs_diff": max((r["abs_diff"] for r in rows
                                       if r["abs_diff"] is not None), default=None),
            "max_interval_abs_diff": max((r["interval_abs_diff"] for r in rows
                                          if r["interval_abs_diff"] is not None), default=None),
            "max_controls_abs_diff": max((r["abs_diff"] for r in controls
                                          if r["abs_diff"] is not None), default=None),
            "passed": passed}


def item_records(design: Design, refits: Sequence[Refit]) -> list[dict[str, Any]]:
    out = []
    for refit in refits:
        for i in design.eval_idx:
            item = design.items[i]
            out.append({"gen_id": item.gen_id, "problem_id": item.problem_id,
                        "split": item.split, "label": item.label,
                        "final_type": item.types.final_type if item.types else None,
                        "family": refit.family, "score": float(refit.scores[i])})
    return sorted(out, key=lambda r: (r["family"], r["gen_id"]))


def memory_estimate(n_rows: int, hidden: int, fit_mode: str, n_train: int, n_val: int,
                    n_eval: int) -> dict[str, int]:
    """Bytes of the one-layer read and of the fit's copies of the row subsets."""
    rows = n_rows * hidden * FLOAT32_BYTES
    width = FLOAT64_BYTES if fit_mode == FIT_STABLE else FLOAT32_BYTES
    copies = (n_train + n_val + n_eval) * hidden * width * FIT_COPIES
    return {"float32_rows_bytes": rows, "fit_copies_bytes": copies, "total_bytes": rows + copies}


def library_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version(),
                                  "machine": platform.machine(), "node": platform.node()}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _refit(design: Design, inputs: RefitInputs, run: StoredRun, family: str) -> Refit:
    cell = run.cell(family)
    if family == BAG_OF_WORDS:
        return refit_bag_of_words(design, cell, run.settings.fit_mode)
    return refit_probe(design, inputs.activations, PROBE_FAMILIES[family], cell,
                       run.settings.fit_mode)


def run_refit(run: StoredRun, inputs: RefitInputs, families: Sequence[str]
              ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Item records and the check block of the requested families."""
    hashes = check_inputs(run.raw["inputs"], inputs)
    s = run.settings
    table = build_table(inputs.labels, inputs.activations, inputs.types, inputs.clean_check,
                        s.clean_rule, inputs.positive_legality, inputs.clean_recheck,
                        inputs.test_positive_groups)
    design = expa.make_design(table, s)
    refits, checks = [], {}
    for family in families:
        refit = _refit(design, inputs, run, family)
        checks[family] = check_family(design, refit, run.results(family), s.alphas,
                                      run.converged(family, refit.cell))
        log.info("%s: layer %d, C %g, check %s", family, refit.cell.layer, refit.cell.c,
                 "passed" if checks[family]["passed"] else "FAILED")
        refits.append(refit)
    spec = full_spec(design)
    check = {"results": run.path.parent.name, "results_sha256": file_sha256(run.path),
             "analysis_version": run.raw.get("analysis_version"), "inputs": hashes,
             "settings": dict(run.raw["settings"]), "families": checks,
             "tolerances": {"catch": CATCH_TOLERANCE, "interval": INTERVAL_TOLERANCE,
                            "controls_flagged": CONTROLS_TOLERANCE,
                            "val_auroc": VAL_AUROC_TOLERANCE},
             "passed": all(c["passed"] for c in checks.values()),
             "memory": memory_estimate(len(needed_rows(design)), table.meta.hidden, s.fit_mode,
                                       len(spec.train), len(spec.val), len(design.eval_idx)),
             "commit": repo_commit(), "versions": library_versions()}
    return item_records(design, refits), check


def score_lines(records: Sequence[Mapping[str, Any]]) -> str:
    """The item scores at full precision: the same floats the check read, not rounded."""
    return "".join(json.dumps(dict(r), sort_keys=True, allow_nan=False) + "\n" for r in records)


def write_outputs(out_dir: Path, records: Sequence[Mapping[str, Any]],
                  check: Mapping[str, Any]) -> None:
    """``item_scores.jsonl`` and ``check.json``; the check records the sha256 of the scores, so
    that a reader can tell that the scores are the ones that were checked."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = score_lines(records)
    check = {**check, "scores_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest()}
    for name, text in ((SCORES_FILE, lines), (CHECK_FILE, expa_report.dumps(check))):
        tmp = out_dir / f"{name}.tmp"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out_dir / name)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-item scores of round 1's chosen probe cell.")
    p.add_argument("--results", required=True, help="results.json of the finished run")
    p.add_argument("--labels", required=True)
    p.add_argument("--activations", required=True)
    p.add_argument("--types", required=True)
    p.add_argument("--clean-check", required=True)
    p.add_argument("--clean-recheck", default=None)
    p.add_argument("--positive-legality", default=None)
    p.add_argument("--test-positive-groups", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=list(DEFAULT_FAMILIES))
    return p.parse_args(argv)


def _path(value: str | None) -> Path | None:
    return Path(value) if value else None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    inputs = RefitInputs(Path(args.labels), Path(args.activations), Path(args.types),
                         Path(args.clean_check), _path(args.positive_legality),
                         _path(args.clean_recheck), _path(args.test_positive_groups))
    try:
        records, check = run_refit(read_run(Path(args.results)), inputs, args.families)
    except (RefitError, ExpAInputError, ProbeError) as err:
        log.error("stopped: %s", err)
        return EXIT_INPUT_ERROR
    write_outputs(Path(args.out_dir), records, check)
    if not check["passed"]:
        log.error("the refit does not reproduce the stored numbers; see %s",
                  Path(args.out_dir) / CHECK_FILE)
        return EXIT_CHECK_FAILED
    log.info("%d item scores in %s", len(records), Path(args.out_dir) / SCORES_FILE)
    return 0
