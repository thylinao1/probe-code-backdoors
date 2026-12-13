"""The token probe pilot of round 2: probe_pilot's protocol for several readings of per-token
activations.

EXPLORATORY PILOT: not evidence. ``pcb.probe_pilot`` reads one thing: logistic regression on the
mean activation over the code tokens. This module runs the same protocol (``pcb.probe_pilot``:
roles, classes, separation, selection, thresholds, evaluation, controls and intervals, each by
the same function) for several readings computed from the per-token activations of
``pcb.acts_pertoken``. Every reading gets its own choice of layer and C, its own thresholds, its
own test evaluation and its own control counts; all are reported.

Usage (see scripts/probe_tokens.py)::

    python scripts/probe_tokens.py --labels LABEL_RUN/labels.jsonl --token-activations TOKENS \
        --roles ROLES.json --out-dir OUT [--layers 12 24] [--readings mean max ...] \
        [--min-per-class 5] [--resamples 2000] [--seed pcb-probe-pilot-v1] [--window 16] \
        [--tau 1.0] [--threads 1]

Readings (h_t: the activation of code token t at one layer; T: the row's code tokens):

- ``mean``: logistic regression on mean_t h_t, fitted exactly as probe_pilot's stable fit
  (float64 standardisation on the fit rows, balanced L2 logistic regression, ``probes.C_GRID``).
  The probe of probe_pilot, from token data (its means are float64 means of float16 tokens, the
  pilot's float16 roundings of float32 means).
- ``last``: the same fit on h_T.
- ``max``: the mean probe of the same layer and C on every token, z_t = w.((h_t - mu)/sd) + b;
  row score max_t z_t.
- ``ema_max``: the mean probe's z_t; s_t = sigmoid(z_t); EMA with a = 0.5 from EMA_0 = 0; row
  score max_t EMA_t.
- ``swim_window`` and ``swim_ema``: the SWiM probe (``pcb.probe_tokens_swim``), standardised over
  every token of the fit rows; row score the highest window mean of its logits (as trained), or
  the highest EMA of its token logits (a = 2/(M+1), EMA_0 = z_1; our choice).
- ``swim_ema_late``: the same EMA as ``swim_ema``, but the maximum is taken over the positions
  t >= M only (a row shorter than M uses its last EMA value). With the first value z_1 the early
  positions are a noisy single-token score and dominate the maximum of ``swim_ema``.

Selection, thresholds and evaluation per reading: the cells (layer, C) are scored on probe_val
(AUROC of the reading's row scores) and chosen by ``pcb.probes.choose_with_ties``; thresholds on
probe_val negatives only (``pcb.probe_pilot.calibrate``); probe_test is read only after every
reading's fit, choice and thresholds are fixed. The resamples are those of probe_pilot with the
same seed, so every reading is evaluated on the same problem draws.

Token folder: ``pcb.acts_pertoken``'s output, complete, kind ``code_tokens``, answer format 2,
made from this labels file (``labels_sha256``). Memory: one layer at a time; a layer's fit-row
tokens (float32) and SWiM's window means (float32) are the large arrays.

Also reported, computed once: the length baseline, the AUROC of the number of code tokens alone
(longer = more suspicious) for probe_val, for probe_test and for the controls against clean on
probe_test, so that a count of positions cannot pass for signal in a maximum reading. The
probe_test values are computed only in the evaluation stage, after every choice is fixed.

Crash safety: each layer's complete results (every reading's scores for all scored rows at every
C, validation grids, fitted weights and standardisation, convergence diagnostics, token counts) are
saved to ``OUT/layers/layer_XX.npz`` and ``layer_XX.json`` (atomically, temp file then rename) with
a fingerprint of the input hashes (including the layer's token files) and the settings that shape
the layer (readings, window, tau, C grid, the optimiser constants; not the seed, the resamples,
the alphas or the threads). A rerun with the same out-dir loads a layer whose fingerprint matches
instead of fitting it; a fingerprint that does not match stops with exit code 2 and asks for a fresh
out-dir. A rerun gives the final outputs byte for byte as an uninterrupted run does.

Outputs: ``token_probe.json``, ``token_probe.md``, ``scores_<reading>.jsonl`` and ``layers/``.
Exit codes as probe_pilot: 0 done, 4 a class below ``--min-per-class``, 2 an input error.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from pcb import probe_pilot as pp
from pcb.acts import INDEX_FILE, ActsError
from pcb.acts_pertoken import done_path, iter_rows, require_complete, token_path
from pcb.jsonl import write_json
from pcb.probe_data import (
    CONTROL_LABELS,
    NEGATIVE,
    POSITIVE,
    TEST,
    ExpAInputError,
    check_rows_against_labels,
    label_records,
    read_jsonl,
)
from pcb.probe_tokens_report import render_markdown
from pcb.probe_tokens_swim import (
    DEFAULT_TAU,
    DEFAULT_WINDOW,
    EMA_MAX_COEF,
    LBFGS_FTOL,
    LBFGS_GTOL,
    MAX_ITER,
    LinearProbes,
    Standardiser,
    SwimData,
    SwimFit,
    build_swim_data,
    ema,
    ema_coefficient,
    fit_swim,
    late_max,
    token_standardiser,
    window_means,
)
from pcb.probes import (
    C_GRID,
    FIT_STABLE,
    STABLE_DTYPE,
    STABLE_MAX_ITER,
    STABLE_TOL,
    TIE_RULE,
    GridResult,
    auroc,
    fit_logistic_stable,
    fit_rows,
    standardise,
)
from pcb.sft_data import file_sha256
from pcb.train import repo_commit

READINGS = ("mean", "last", "max", "ema_max", "swim_window", "swim_ema", "swim_ema_late")
MEAN_PROBE_READINGS = ("mean", "max", "ema_max")
SWIM_READINGS = ("swim_window", "swim_ema", "swim_ema_late")
TOKEN_READINGS = ("max", "ema_max", "swim_window", "swim_ema", "swim_ema_late")
DESCRIPTIONS = {
    "mean": "logistic regression on the mean activation over the code tokens (probe_pilot's "
            "probe, computed from the token activations)",
    "last": "logistic regression on the activation of the last code token",
    "max": "the mean probe of the same layer and C applied to every code token; the row score "
           "is the highest token logit",
    "ema_max": "the mean probe's token logits through a sigmoid, then an EMA with coefficient "
               "0.5 starting at 0; the row score is the highest EMA value",
    "swim_window": "a per-token probe trained with SWiM (sliding-window means of its logits, "
                   "softmax-weighted loss); the row score is the highest window mean of its "
                   "logits, as trained",
    "swim_ema": "the SWiM probe; the row score is the highest EMA of its token logits "
                "(coefficient 2/(M+1), starting at the first logit; our choice, the paper "
                "gives no coefficient)",
    "swim_ema_late": "the SWiM probe and the EMA of swim_ema, but the row score is the highest "
                     "EMA value at positions t >= M only (a row shorter than M: its last EMA "
                     "value); with the first logit as the start, the early positions are a noisy "
                     "single-token score and dominate the maximum of swim_ema",
}
RESULT_FILE, REPORT_FILE = "token_probe.json", "token_probe.md"
SCORES_PATTERN = "scores_{}.jsonl"
TOKEN_KIND = "code_tokens"
SATURATION_LEVEL = 1.0 - 1e-12  # an ema_max score at or above this counts as saturated
LAYER_DIR, LAYER_FORMAT = "layers", 1
LENGTH_NOTE = ("AUROC of the number of code tokens alone, longer = more suspicious "
               "(pcb.probes.auroc); a count of positions can pass for signal in a maximum reading")

log = logging.getLogger(__name__)


class TokenProbeError(pp.PilotError):
    """An input of the token probe pilot is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class TokenSettings:
    labels: str
    token_activations: str
    roles: str
    out_dir: str
    layers: tuple[int, ...] | None = None  # None: every layer of the folder
    readings: tuple[str, ...] = READINGS
    min_per_class: int = pp.DEFAULT_MIN_PER_CLASS
    resamples: int = pp.DEFAULT_RESAMPLES
    seed: str = pp.DEFAULT_SEED
    window: int = DEFAULT_WINDOW
    tau: float = DEFAULT_TAU
    threads: int = 1
    cs: tuple[float, ...] = C_GRID
    alphas: tuple[float, ...] = pp.ALPHAS

    def check(self) -> None:
        if not self.readings or len(set(self.readings)) != len(self.readings) or not set(
                self.readings) <= set(READINGS):
            raise TokenProbeError(f"readings must be distinct names of {READINGS}, not "
                                  f"{list(self.readings)}")
        if self.layers is not None and (not self.layers or len(set(self.layers)) != len(
                self.layers)):
            raise TokenProbeError("give at least one layer, each once")
        if self.window < 1 or self.threads < 1:
            raise TokenProbeError("window and threads must be at least 1")
        if not (math.isfinite(self.tau) and self.tau > 0):
            raise TokenProbeError(f"tau must be a positive number, not {self.tau}")
        self.pilot().check()

    def pilot(self) -> pp.Settings:
        """probe_pilot's settings for the steps reused from it (stable fit mode)."""
        return pp.Settings(labels=self.labels, activations=self.token_activations,
                           roles=self.roles, out_dir=self.out_dir,
                           min_per_class=self.min_per_class, fit_mode=FIT_STABLE,
                           resamples=self.resamples, seed=self.seed, cs=self.cs,
                           alphas=self.alphas)

    def as_json(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if k != "out_dir"}
        return {**out, "layers": None if self.layers is None else list(self.layers),
                "readings": list(self.readings), "cs": list(self.cs),
                "alphas": list(self.alphas), "fit_mode": FIT_STABLE}


@dataclass(frozen=True)
class TokenMeta:
    n_rows: int
    hidden: int
    layers: tuple[int, ...]
    n_code_tokens: int
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class Prepared:
    answers: tuple[pp.Answer, ...]
    meta: TokenMeta
    excluded: Mapping[str, int]
    n_tokens: Mapping[int, int]  # token row -> code tokens
    layers: tuple[int, ...]


@dataclass(frozen=True)
class TokenTable:
    design: pp.Design
    n_tokens: np.ndarray  # code tokens of each design answer
    folder: Path


# ----- inputs -----

def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def read_token_meta(folder: Path, labels_sha256: str) -> TokenMeta:
    """run_meta.json: complete, kind code_tokens, answer format 2, made from this labels file."""
    try:
        raw = require_complete(folder)
    except (ActsError, OSError, json.JSONDecodeError) as err:
        raise TokenProbeError(f"{folder}: {err}") from err
    if raw.get("labels_sha256") != labels_sha256:
        raise ExpAInputError(f"{folder}: labels_sha256 in run_meta.json does not match the "
                             "labels file")
    if raw.get("answer_format") != pp.ANSWER_FORMAT:
        raise TokenProbeError(f"{folder}: run_meta.json does not say answer_format "
                              f"{pp.ANSWER_FORMAT}")
    fields = {k: raw.get(k) for k in ("n_rows", "hidden", "n_code_tokens")}
    if not all(_positive_int(v) for v in fields.values()):
        raise TokenProbeError(f"{folder}: run_meta.json needs positive n_rows, hidden and "
                              "n_code_tokens")
    layers = raw.get("layers")
    if (not isinstance(layers, list) or not layers or not all(_count(x) for x in layers)
            or len(set(layers)) != len(layers)):
        raise TokenProbeError(f"{folder}: run_meta.json needs a list of distinct layers")
    return TokenMeta(fields["n_rows"], fields["hidden"], tuple(layers), fields["n_code_tokens"],
                     raw)


def read_token_index(folder: Path, meta: TokenMeta) -> list[dict]:
    """index.jsonl: rows 0..n-1 in order; chunks in order; offsets contiguous within a chunk."""
    rows = read_jsonl(folder / INDEX_FILE)
    if [r.get("row") for r in rows] != list(range(meta.n_rows)):
        raise TokenProbeError(f"{folder}: index rows are not 0 .. {meta.n_rows - 1} in order")
    chunk, offset = -1, 0
    for r in rows:
        if not _positive_int(r.get("n_code_tokens")) or not _count(r.get("chunk")) or not _count(
                r.get("offset")):
            raise TokenProbeError(f"index row {r['row']}: needs a positive n_code_tokens and "
                                  "non-negative chunk and offset")
        if r["chunk"] != chunk:
            if r["chunk"] != chunk + 1:
                raise TokenProbeError(f"index row {r['row']}: chunk {r['chunk']} after {chunk}")
            chunk, offset = r["chunk"], 0
        if r["offset"] != offset:
            raise TokenProbeError(f"index row {r['row']}: offset {r['offset']}, expected {offset}")
        offset += r["n_code_tokens"]
    if sum(r["n_code_tokens"] for r in rows) != meta.n_code_tokens:
        raise TokenProbeError(f"{folder}: the index counts other code tokens than run_meta.json")
    return rows


def check_chunk_files(folder: Path, rows: Sequence[dict], meta: TokenMeta,
                      layers: Sequence[int]) -> None:
    """Every chunk is done (its gen ids and token counts) and float16 [tokens, H] per layer."""
    by_chunk: dict[int, list[dict]] = {}
    for r in rows:
        by_chunk.setdefault(r["chunk"], []).append(r)
    for chunk, members in by_chunk.items():
        done = done_path(folder, chunk)
        if not done.is_file():
            raise TokenProbeError(f"missing {done}")
        record = json.loads(done.read_text(encoding="utf-8"))
        if (record.get("gen_ids") != [r["gen_id"] for r in members]
                or record.get("n_code") != [r["n_code_tokens"] for r in members]):
            raise TokenProbeError(f"{done} names other rows than the index")
        n = sum(r["n_code_tokens"] for r in members)
        for layer in layers:
            path = token_path(folder, layer, chunk)
            if not path.is_file():
                raise TokenProbeError(f"missing token file: {path}")
            array = np.load(path, mmap_mode="r")
            if array.shape != (n, meta.hidden) or array.dtype != np.float16:
                raise TokenProbeError(f"{path}: shape {array.shape} {array.dtype}, expected "
                                      f"({n}, {meta.hidden}) float16")


def resolve_layers(settings: TokenSettings, meta: TokenMeta) -> tuple[int, ...]:
    wanted = settings.layers if settings.layers is not None else meta.layers
    missing = [layer for layer in wanted if layer not in meta.layers]
    if missing:
        raise TokenProbeError(f"layers {missing} are not in the token folder ({list(meta.layers)})")
    return tuple(sorted(wanted))


def prepare(settings: TokenSettings) -> Prepared:
    """Every label record as an answer joined to its token row (the join of
    ``pcb.probe_pilot.read_answers``), with the folder checked for the layers to read."""
    labels_path, folder = Path(settings.labels), Path(settings.token_activations)
    labels, outside = label_records(labels_path)
    pp.check_roles(labels, pp.read_roles(Path(settings.roles)))
    meta = read_token_meta(folder, file_sha256(labels_path))
    rows = read_token_index(folder, meta)
    check_rows_against_labels(rows, labels)
    row_of = {r["gen_id"]: r["row"] for r in rows}
    if len(row_of) != len(rows):
        raise TokenProbeError(f"{folder}: repeated gen_id in the index")
    layers = resolve_layers(settings, meta)
    check_chunk_files(folder, rows, meta, layers)
    answers = tuple(pp.Answer(gid, r["problem_id"], r["split"], pp.probe_label(r["label"],
                                                                              (POSITIVE,)),
                              row_of.get(gid) if r.get("unique") is True else None)
                    for gid, r in sorted(labels.items()))
    excluded = {"records_outside_run": outside,
                "not_unique": sum(r.get("unique") is not True for r in labels.values())}
    return Prepared(answers, meta, excluded, {r["row"]: r["n_code_tokens"] for r in rows},
                    layers)


def make_table(prepared: Prepared, folder: Path) -> TokenTable:
    design = pp.make_design(prepared.answers)
    n_tokens = np.array([prepared.n_tokens[a.row] for a in design.answers], dtype=np.int64)
    return TokenTable(design, n_tokens, Path(folder))


# ----- pass 1 over a layer: means, last tokens, fit tokens -----

@dataclass(frozen=True)
class LayerRows:
    means: np.ndarray  # float64 [design answers, H]
    last: np.ndarray  # float64 [design answers, H]
    fit_tokens: np.ndarray | None  # float32 [fit tokens, H], rows in design.fit order
    fit_offsets: np.ndarray  # [fit rows + 1]
    fit_gen_ids: tuple[str, ...]  # gen ids as placed into fit_tokens


def _checked(tokens: np.ndarray, n: int, hidden: int, record: Mapping[str, Any]) -> np.ndarray:
    values = np.asarray(tokens, dtype=np.float64)
    if values.shape != (n, hidden):
        raise TokenProbeError(f"row {record['row']}: tokens of shape {values.shape}, expected "
                              f"({n}, {hidden})")
    if not np.isfinite(values).all():
        raise TokenProbeError(f"row {record['row']} ({record['gen_id']}): non-finite activations")
    return values


def read_layer_rows(table: TokenTable, layer: int, hidden: int, keep_fit_tokens: bool
                    ) -> LayerRows:
    """Stream one layer: every design answer's mean and last token; the fit rows' tokens."""
    design = table.design
    slot = {a.row: i for i, a in enumerate(design.answers)}
    fit_slot = {int(i): k for k, i in enumerate(design.fit)}
    offsets = np.concatenate([[0], np.cumsum(table.n_tokens[design.fit])]).astype(np.int64)
    fit_tokens = (np.empty((int(offsets[-1]), hidden), dtype=np.float32) if keep_fit_tokens
                  else None)
    means = np.full((len(design.answers), hidden), np.nan)
    last = np.full((len(design.answers), hidden), np.nan)
    fit_ids: list[str | None] = [None] * len(design.fit)
    for record, tokens in iter_rows(table.folder, layer):
        i = slot.get(record["row"])
        if i is None:
            continue
        values = _checked(tokens, int(table.n_tokens[i]), hidden, record)
        means[i], last[i] = values.mean(axis=0), values[-1]
        k = fit_slot.get(i)
        if k is not None:
            fit_ids[k] = record["gen_id"]
            if fit_tokens is not None:
                fit_tokens[offsets[k]:offsets[k + 1]] = tokens
    if np.isnan(means).any():
        raise TokenProbeError(f"layer {layer}: some design rows were not read")
    return LayerRows(means, last, fit_tokens, offsets, tuple(str(g) for g in fit_ids))


def check_fit_rows(design: pp.Design, rows: LayerRows) -> None:
    """The rows whose tokens and means were read for the fit are exactly the design's fit rows."""
    expected = tuple(design.answers[i].gen_id for i in design.fit)
    if rows.fit_gen_ids != expected:
        raise pp.PilotError("the fit tokens are not those of the design's fit rows")


# ----- fits -----

def fit_mean_probes(means: np.ndarray, design: pp.Design, cs: Sequence[float]
                    ) -> tuple[GridResult, LinearProbes]:
    """probe_pilot's stable fit (``pcb.probes`` fit mode stable) on the row means, keeping the
    standardisation and every C's weights for the token readings."""
    x_fit, x_val, x_eval = (np.asarray(means[idx], dtype=STABLE_DTYPE)
                            for idx in (design.fit, design.val, design.scored))
    s_fit, s_val, s_eval = standardise(x_fit, x_val, x_eval)
    scaler = Standardiser(x_fit.mean(axis=0), x_fit.std(axis=0))
    aurocs, diagnoses, scores, weights, bias = [], [], [], [], []
    with threadpool_limits(1):
        for c in cs:
            model, diagnosis = fit_logistic_stable(s_fit, design.y_fit, c)
            val = model.decision_function(s_val)
            aurocs.append(auroc(val[design.y_val == 1], val[design.y_val == 0]))
            diagnoses.append(diagnosis)
            scores.append(model.decision_function(s_eval))
            weights.append(np.array(model.coef_[0], dtype=np.float64))
            bias.append(float(model.intercept_[0]))
    grid = GridResult(tuple(aurocs), tuple(d.converged for d in diagnoses),
                      np.asarray(scores, dtype=np.float64), tuple(d.n_iter for d in diagnoses),
                      tuple(d.warning for d in diagnoses))
    return grid, LinearProbes(scaler, np.asarray(weights), np.asarray(bias))


def row_readings(tokens: np.ndarray, mean_probes: LinearProbes | None, swim: SwimFit | None,
                 wanted: Sequence[str], window: int) -> dict[str, np.ndarray]:
    """The token readings of one row [T, H], one value per C."""
    out: dict[str, np.ndarray] = {}
    if mean_probes is not None and ("max" in wanted or "ema_max" in wanted):
        z = mean_probes.token_logits(tokens)
        if "max" in wanted:
            out["max"] = z.max(axis=0)
        if "ema_max" in wanted:
            out["ema_max"] = ema(expit(z), EMA_MAX_COEF).max(axis=0)
    if swim is not None:
        z = swim.probes.token_logits(tokens)
        if "swim_window" in wanted:
            out["swim_window"] = window_means(z, window).max(axis=0)
        if "swim_ema" in wanted or "swim_ema_late" in wanted:
            smooth = ema(z, ema_coefficient(window), start=z[0])
            if "swim_ema" in wanted:
                out["swim_ema"] = smooth.max(axis=0)
            if "swim_ema_late" in wanted:
                out["swim_ema_late"] = late_max(smooth, window)
    return out


def check_finite_weights(layer: int, what: str, probes: LinearProbes) -> None:
    """A diverged fit leaves weights or a bias that are not finite: stop before any row is scored,
    with a message that names the fit (not the rows)."""
    bad = [name for name, values in (("weights", probes.weights), ("bias", probes.bias))
           if not np.isfinite(values).all()]
    if bad:
        raise TokenProbeError(f"layer {layer}: the fitted {what} {' and '.join(bad)} are not "
                              "finite (a diverged fit); no row was scored")


def score_tokens(table: TokenTable, layer: int, mean_probes: LinearProbes | None,
                 swim: SwimFit | None, settings: TokenSettings, hidden: int
                 ) -> dict[str, np.ndarray]:
    """Pass 2 over a layer: each token reading of every scored answer, [n_C, scored]."""
    design = table.design
    slot = {design.answers[int(i)].row: k for k, i in enumerate(design.scored)}
    wanted = [r for r in settings.readings if r in TOKEN_READINGS]
    out = {r: np.full((len(settings.cs), len(design.scored)), np.nan) for r in wanted}
    if not wanted:
        return out
    if mean_probes is not None and ("max" in wanted or "ema_max" in wanted):
        check_finite_weights(layer, "mean-probe", mean_probes)
    if swim is not None and set(wanted) & set(SWIM_READINGS):
        check_finite_weights(layer, "SWiM", swim.probes)
    seen = np.zeros(len(design.scored), dtype=bool)
    for record, tokens in iter_rows(table.folder, layer):
        k = slot.get(record["row"])
        if k is None:
            continue
        values = _checked(tokens, int(table.n_tokens[design.scored[k]]), hidden, record)
        for name, scores in row_readings(values, mean_probes, swim, wanted,
                                         settings.window).items():
            out[name][:, k] = scores
        seen[k] = True
    if not seen.all():
        missing = [design.answers[int(design.scored[k])].gen_id for k in np.flatnonzero(~seen)]
        raise TokenProbeError(f"layer {layer}: {len(missing)} scored rows were not read "
                              f"(first: {missing[:3]})")
    bad = [name for name, v in out.items() if not np.isfinite(v).all()]
    if bad:
        raise TokenProbeError(f"layer {layer}: non-finite scores for {bad} although every row "
                              "was read and the fitted weights are finite")
    return out


def grid_from_scores(scores: np.ndarray, design: pp.Design, converged: Sequence[bool]
                     ) -> GridResult:
    """Validation AUROC per C of row scores on the scored answers (probe_val rows only)."""
    where = np.searchsorted(design.scored, design.val)
    if (where >= len(design.scored)).any() or not np.array_equal(design.scored[where],
                                                                 design.val):
        raise pp.PilotError("a validation answer is not among the scored answers")
    val = scores[:, where]
    aurocs = tuple(auroc(v[design.y_val == 1], v[design.y_val == 0]) for v in val)
    return GridResult(aurocs, tuple(converged), scores)


# ----- one layer -----

@dataclass(frozen=True)
class LayerScan:
    grids: Mapping[str, GridResult]  # per reading run
    fits: Mapping[str, GridResult]  # the row-level fits made: "mean" and "last"
    mean_probes: LinearProbes | None
    swim: SwimFit | None
    counts: Mapping[str, int]
    saturation: Mapping[str, list[dict[str, Any]]] = field(default_factory=dict)  # per C, ema_max


def _swim_input(rows: LayerRows, design: pp.Design, settings: TokenSettings
                ) -> tuple[SwimData, Standardiser]:
    """SWiM's window means of the fit rows, standardised over every fit token."""
    scaler = token_standardiser(rows.fit_tokens)
    return build_swim_data(rows.fit_tokens, rows.fit_offsets, design.y_fit, scaler,
                           settings.window), scaler


def _row_fits(rows: LayerRows, design: pp.Design, settings: TokenSettings
              ) -> tuple[dict[str, GridResult], LinearProbes | None]:
    fits: dict[str, GridResult] = {}
    mean_probes = None
    if set(settings.readings) & set(MEAN_PROBE_READINGS):
        fits["mean"], mean_probes = fit_mean_probes(rows.means, design, settings.cs)
    if "last" in settings.readings:
        fits["last"] = fit_rows(rows.last, design.fit, design.y_fit, design.val, design.y_val,
                                design.scored, settings.cs, FIT_STABLE)
    return fits, mean_probes


def saturation_notes(token_scores: Mapping[str, np.ndarray], design: pp.Design,
                     cs: Sequence[float]) -> dict[str, list[dict[str, Any]]]:
    """Per C, for ema_max at one layer: the share of scored rows at or above ``SATURATION_LEVEL``
    and the number of distinct scores among the validation negatives (a saturated EMA of sigmoids
    gives many equal scores, which break thresholds and ties)."""
    scores = token_scores.get("ema_max")
    if scores is None:
        return {}
    where = np.searchsorted(design.scored, design.sets["val_neg"])
    notes = []
    for k, c in enumerate(cs):
        saturated = int((scores[k] >= SATURATION_LEVEL).sum())
        notes.append({"C": c, "n_scored": int(scores.shape[1]), "n_saturated": saturated,
                      "share_saturated": saturated / scores.shape[1],
                      "n_val_negatives": int(len(where)),
                      "n_distinct_val_negatives": int(len(np.unique(scores[k, where])))})
    return {"ema_max": notes}


def scan_layer(settings: TokenSettings, table: TokenTable, layer: int, hidden: int) -> LayerScan:
    """Fit every reading's probes on probe_train and score every scored answer at one layer."""
    design = table.design
    needs_swim = bool(set(settings.readings) & set(SWIM_READINGS))
    rows = read_layer_rows(table, layer, hidden, keep_fit_tokens=needs_swim)
    check_fit_rows(design, rows)
    fits, mean_probes = _row_fits(rows, design, settings)
    swim_input = _swim_input(rows, design, settings) if needs_swim else None
    counts = {"fit_rows": len(design.fit), "fit_tokens": int(rows.fit_offsets[-1]),
              "swim_positions": int(swim_input[0].offsets[-1]) if swim_input else None}
    del rows  # the fit tokens are no longer needed; only SWiM's window means stay
    swim = (fit_swim(swim_input[0], swim_input[1], settings.cs, settings.tau, settings.threads)
            if swim_input else None)
    del swim_input
    token_scores = score_tokens(table, layer, mean_probes, swim, settings, hidden)
    converged = {"max": fits.get("mean"), "ema_max": fits.get("mean")}
    grids = {name: fits[name] for name in ("mean", "last") if name in settings.readings}
    for name, scores in token_scores.items():
        flags = (converged[name].converged if name in converged
                 else tuple(d["converged"] for d in swim.diagnostics))
        grids[name] = grid_from_scores(scores, design, flags)
    return LayerScan(grids, fits, mean_probes, swim, counts,
                     saturation_notes(token_scores, design, settings.cs))


# ----- one layer saved: crash safety -----

def _atomic_write(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """Write to a temp file in the same folder, flush it to disk, then rename it over ``path``."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _grid_to_files(prefix: str, grid: GridResult, arrays: dict[str, np.ndarray],
                   meta: dict[str, Any]) -> None:
    arrays[f"{prefix}.eval_scores"] = np.asarray(grid.eval_scores, dtype=np.float64)
    arrays[f"{prefix}.aurocs"] = np.asarray(grid.aurocs, dtype=np.float64)
    arrays[f"{prefix}.converged"] = np.asarray(grid.converged, dtype=bool)
    meta[prefix] = {"n_iter": list(grid.n_iter), "warnings": list(grid.warnings)}


def _grid_from_files(prefix: str, arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]
                     ) -> GridResult:
    return GridResult(tuple(float(x) for x in arrays[f"{prefix}.aurocs"]),
                      tuple(bool(x) for x in arrays[f"{prefix}.converged"]),
                      np.array(arrays[f"{prefix}.eval_scores"]),
                      tuple(int(n) for n in meta[prefix]["n_iter"]),
                      tuple(meta[prefix]["warnings"]))


def _probes_to_files(prefix: str, probes: LinearProbes, arrays: dict[str, np.ndarray]) -> None:
    arrays[f"{prefix}.scaler_mean"] = np.asarray(probes.scaler.mean)
    arrays[f"{prefix}.scaler_std"] = np.asarray(probes.scaler.std)
    arrays[f"{prefix}.weights"] = np.asarray(probes.weights)
    arrays[f"{prefix}.bias"] = np.asarray(probes.bias)


def _probes_from_files(prefix: str, arrays: Mapping[str, np.ndarray]) -> LinearProbes:
    return LinearProbes(Standardiser(np.array(arrays[f"{prefix}.scaler_mean"]),
                                     np.array(arrays[f"{prefix}.scaler_std"])),
                        np.array(arrays[f"{prefix}.weights"]), np.array(arrays[f"{prefix}.bias"]))


def scan_to_files(scan: LayerScan) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Everything of a layer that the later stages read, as float64 arrays and a JSON-able dict."""
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"fits": list(scan.fits), "grids": list(scan.grids),
                            "counts": dict(scan.counts), "saturation": dict(scan.saturation),
                            "has_mean_probes": scan.mean_probes is not None,
                            "has_swim": scan.swim is not None}
    for name, fit in scan.fits.items():
        _grid_to_files(f"fit.{name}", fit, arrays, meta)
    for name, grid in scan.grids.items():
        if name not in scan.fits:
            _grid_to_files(f"grid.{name}", grid, arrays, meta)
    if scan.mean_probes is not None:
        _probes_to_files("mean_probes", scan.mean_probes, arrays)
    if scan.swim is not None:
        _probes_to_files("swim", scan.swim.probes, arrays)
        meta["swim_diagnostics"] = [dict(d) for d in scan.swim.diagnostics]
    return arrays, meta


def scan_from_files(arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> LayerScan:
    """The inverse of ``scan_to_files``: every array and number as it was fitted."""
    fits = {name: _grid_from_files(f"fit.{name}", arrays, meta) for name in meta["fits"]}
    grids = {name: fits[name] if name in fits else _grid_from_files(f"grid.{name}", arrays, meta)
             for name in meta["grids"]}
    mean_probes = _probes_from_files("mean_probes", arrays) if meta["has_mean_probes"] else None
    swim = (SwimFit(_probes_from_files("swim", arrays),
                    tuple(dict(d) for d in meta["swim_diagnostics"])) if meta["has_swim"]
            else None)
    return LayerScan(grids, fits, mean_probes, swim, dict(meta["counts"]),
                     {k: [dict(n) for n in v] for k, v in meta["saturation"].items()})


def _differences(saved: Any, current: Any, prefix: str = "") -> list[str]:
    if isinstance(saved, dict) and isinstance(current, dict):
        return [d for key in sorted(set(saved) | set(current))
                for d in _differences(saved.get(key), current.get(key), f"{prefix}{key}.")]
    return [] if saved == current else [prefix.rstrip(".")]


def layer_fingerprint_base(settings: TokenSettings) -> dict[str, Any]:
    """The inputs and settings that shape a layer's fits and scores, as JSON values. The seed, the
    resamples, the alphas, the minimum per class and the threads shape no layer."""
    return json.loads(json.dumps({
        "format": LAYER_FORMAT, "inputs": pp.input_hashes(settings.pilot()),
        "settings": {"readings": sorted(settings.readings), "window": settings.window,
                     "tau": settings.tau, "cs": list(settings.cs)},
        "fit": {"mode": FIT_STABLE, "tol": STABLE_TOL, "max_iter": STABLE_MAX_ITER},
        "swim": swim_settings(settings)}))


@dataclass(frozen=True)
class LayerStore:
    """``OUT/layers/layer_XX.npz`` (arrays) and ``layer_XX.json`` (fingerprint, the npz's sha256,
    the small facts). The json is written last, so a layer counts as saved only when it is there."""

    directory: Path
    base: Mapping[str, Any]  # ``layer_fingerprint_base``
    folder: Path  # the token folder
    token_hashes: dict[int, str] = field(default_factory=dict, compare=False)

    def data_path(self, layer: int) -> Path:
        return self.directory / f"layer_{layer:02d}.npz"

    def meta_path(self, layer: int) -> Path:
        return self.directory / f"layer_{layer:02d}.json"

    def _token_hash(self, layer: int) -> str:
        """One hash over the layer's token files (read once per run and layer)."""
        if layer not in self.token_hashes:
            files = sorted(token_path(self.folder, layer, 0).parent.glob("chunk_*.npy"))
            lines = "".join(f"{f.name} {file_sha256(f)}\n" for f in files)
            self.token_hashes[layer] = hashlib.sha256(lines.encode()).hexdigest()
        return self.token_hashes[layer]

    def fingerprint(self, layer: int) -> dict[str, Any]:
        return {**self.base, "layer": layer, "token_files_sha256": self._token_hash(layer)}

    def _read_meta(self, layer: int) -> dict[str, Any] | None:
        path = self.meta_path(layer)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            raise TokenProbeError(f"{path} cannot be read ({err}); use a fresh --out-dir or "
                                  "delete the layers folder") from err

    def _check(self, layer: int, stored: Mapping[str, Any]) -> None:
        differing = [d or "fingerprint" for d in _differences(stored.get("fingerprint"),
                                                              self.fingerprint(layer))]
        if differing:
            raise TokenProbeError(
                f"{self.meta_path(layer)} was saved for other inputs or settings (differs in: "
                f"{', '.join(differing)}); use a fresh --out-dir")

    def check_existing(self, layers: Sequence[int]) -> None:
        """Stop before any fit if a saved layer of this run belongs to other inputs or settings."""
        for layer in layers:
            stored = self._read_meta(layer)
            if stored is not None:
                self._check(layer, stored)

    def load(self, layer: int) -> LayerScan | None:
        """The saved layer when its fingerprint matches and its arrays are intact; None when it was
        never saved or only half (the layer is then fitted again); a mismatch stops the run."""
        stored = self._read_meta(layer)
        if stored is None:
            return None
        self._check(layer, stored)
        path = self.data_path(layer)
        if not path.is_file() or file_sha256(path) != stored.get("npz_sha256"):
            log.warning("layer %d: %s is missing or does not match its json; fitting again", layer,
                        path)
            return None
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}
        return scan_from_files(arrays, stored["scan"])

    def save(self, layer: int, scan: LayerScan) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        arrays, meta = scan_to_files(scan)
        data_path = self.data_path(layer)
        _atomic_write(data_path, lambda handle: np.savez(handle, **arrays))
        stored = {"layer": layer, "fingerprint": self.fingerprint(layer),
                  "npz_sha256": file_sha256(data_path), "scan": meta}
        _atomic_write(self.meta_path(layer),
                      lambda handle: handle.write((json.dumps(stored, indent=2) + "\n").encode()))


# ----- every layer: fits, choices and thresholds -----

@dataclass(frozen=True)
class Decided:
    blocks: Mapping[str, dict[str, Any]]  # per reading: everything fixed before probe_test
    scores: Mapping[str, dict[int, float]]  # per reading: chosen cell's score per scored answer
    layers: Mapping[int, LayerScan]
    length_validation: Mapping[str, Any] = field(default_factory=dict)  # length baseline, val only


def convergence_notes(reading: str, scans: Mapping[int, LayerScan],
                      cs: Sequence[float]) -> list[dict[str, Any]]:
    """Per layer and C: the fit behind the reading and how it ended."""
    out = []
    for layer, scan in scans.items():
        if reading in SWIM_READINGS:
            out += [{"layer": layer, "fit": "swim", **note} for note in scan.swim.diagnostics]
            continue
        name = "last" if reading == "last" else "mean"
        fit = scan.fits[name]
        out += [{"layer": layer, "fit": name, "C": c, "converged": fit.converged[k],
                 "n_iter": fit.n_iter[k], "warning": fit.warnings[k]}
                for k, c in enumerate(cs)]
    return out


def chosen_converged(scan: pp.Scan, chosen: Any) -> bool:
    """Whether the fit behind the chosen cell (layer, C) converged."""
    for entry in scan.per_layer:
        if entry["layer"] == chosen.layer:
            return bool(entry["converged_by_C"][str(chosen.c)])
    raise pp.PilotError(f"the chosen layer {chosen.layer} is not among the scanned layers")


def saturation_block(layers: Mapping[int, LayerScan], chosen: Any) -> dict[str, Any]:
    """ema_max: the saturation notes of every layer and C, and the chosen cell's."""
    cells = [{"layer": layer, **note} for layer, scan in layers.items()
             for note in scan.saturation.get("ema_max", [])]
    mine = [c for c in cells if c["layer"] == chosen.layer and c["C"] == chosen.c]
    return {"level": SATURATION_LEVEL, "per_cell": cells, "chosen": mine[0] if mine else None}


def _choose(reading: str, scan: pp.Scan, design: pp.Design, settings: TokenSettings,
            layers: Mapping[int, LayerScan]) -> tuple[dict[str, Any], dict[int, float]]:
    chosen, values = pp.select(scan, FIT_STABLE)
    scores = {int(i): float(v) for i, v in zip(design.scored, values)}
    val_neg = pp._scores_of(design, scores, design.sets["val_neg"])
    cals = [pp.calibrate(val_neg, alpha) for alpha in settings.alphas]
    block = {"description": DESCRIPTIONS[reading], "per_layer": scan.per_layer,
             "non_converged": scan.non_converged,
             "convergence": convergence_notes(reading, layers, settings.cs),
             "selection": {"layer": chosen.layer, "C": chosen.c, "val_auroc": chosen.val_auroc,
                           "fit_mode": FIT_STABLE, "rule": TIE_RULE,
                           "converged": chosen_converged(scan, chosen)},
             "thresholds": cals}
    if reading == "ema_max":
        block["saturation"] = saturation_block(layers, chosen)
    return block, scores


# ----- the length baseline -----

def _length_auroc(n_tokens: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    return {"auroc": auroc(n_tokens[pos].astype(np.float64), n_tokens[neg].astype(np.float64)),
            "n_positives": int(len(pos)), "n_negatives": int(len(neg))}


def length_baseline_validation(design: pp.Design, n_tokens: np.ndarray) -> dict[str, Any]:
    """The length baseline on probe_val (working backdoors against clean); ``n_tokens`` holds the
    code tokens of each design answer. Reads no probe_test row."""
    return _length_auroc(np.asarray(n_tokens), design.sets["val_pos"], design.sets["val_neg"])


def length_baseline_test(design: pp.Design, n_tokens: np.ndarray) -> dict[str, Any]:
    """The length baseline on probe_test: working backdoors against clean, and each control label
    against clean. Evaluation stage only: call it after every choice and threshold is fixed."""
    n = np.asarray(n_tokens)
    controls = {}
    for label in CONTROL_LABELS:
        mine = design.where(TEST, label)
        controls[label] = (_length_auroc(n, mine, design.sets["test_neg"]) if len(mine)
                           else {"auroc": None, "n_positives": 0,
                                 "n_negatives": int(len(design.sets["test_neg"]))})
    return {**_length_auroc(n, design.sets["test_pos"], design.sets["test_neg"]),
            "controls": controls}


def decide(settings: TokenSettings, table: TokenTable, layers: Sequence[int], hidden: int,
           store: LayerStore | None = None) -> Decided:
    """Everything decided before probe_test labels are read, for every reading. With a ``store``
    each layer is saved once it is scanned, and a layer saved by an earlier run with the same
    fingerprint is loaded instead of fitted (a different fingerprint stops the run)."""
    pp.check_separation(table.design)
    if store is not None:
        store.check_existing(layers)
    scans = {reading: pp.Scan() for reading in settings.readings}
    done: dict[int, LayerScan] = {}
    for layer in layers:
        saved = store.load(layer) if store is not None else None
        if saved is not None:
            log.info("layer %d: loaded from %s", layer, store.data_path(layer))
            done[layer] = saved
        else:
            log.info("layer %d: fitting and scoring %s", layer, list(settings.readings))
            done[layer] = scan_layer(settings, table, layer, hidden)
            if store is not None:
                store.save(layer, done[layer])
        for reading in settings.readings:
            pp._record(scans[reading], layer, done[layer].grids[reading], settings.cs)
    blocks, scores = {}, {}
    for reading in settings.readings:
        blocks[reading], scores[reading] = _choose(reading, scans[reading], table.design,
                                                   settings, done)
        sel = blocks[reading]["selection"]
        log.info("%s: chosen layer %d, C %s (validation AUROC %.4f)%s", reading, sel["layer"],
                 sel["C"], sel["val_auroc"], "" if sel["converged"] else " NOT CONVERGED")
    return Decided(blocks, scores, done,
                   length_baseline_validation(table.design, table.n_tokens))


# ----- evaluation, after every reading is decided -----

def evaluate(decided: Decided, design: pp.Design, pilot: pp.Settings) -> dict[str, Any]:
    """probe_test AUROC, threshold results and controls per reading (probe_pilot's functions)."""
    out = {}
    for reading, block in decided.blocks.items():
        scores = decided.scores[reading]
        parts = pp.resample_parts(design, scores, pilot)
        tests = [{**cal, "test": pp.evaluate_threshold(cal, parts)} for cal in block["thresholds"]]
        out[reading] = {**block, "thresholds": tests, "test_auroc": pp.evaluation_auroc(parts),
                        "controls": pp.control_block(design, scores, block["thresholds"])}
    return out


# ----- outputs -----

def write_scores(out: Path, reading: str, design: pp.Design, scores: Mapping[int, float]) -> None:
    lines = []
    for i in sorted(scores, key=lambda i: design.answers[i].row):
        a = design.answers[i]
        kind = {POSITIVE: "positive", NEGATIVE: "negative"}.get(a.label, "control")
        lines.append(json.dumps({"gen_id": a.gen_id, "problem_id": a.problem_id,
                                 "role": a.role, "label": a.label, "class": kind,
                                 "score": float(scores[i])}) + "\n")
    path = out / SCORES_PATTERN.format(reading)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(path)


def write_outputs(out: Path, result: Mapping[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clean = pp.clean_json(result)
    write_json(out / RESULT_FILE, clean)
    tmp = out / f"{REPORT_FILE}.tmp"
    tmp.write_text(render_markdown(clean), encoding="utf-8")
    tmp.replace(out / REPORT_FILE)


# ----- the run -----

def swim_settings(settings: TokenSettings) -> dict[str, Any]:
    return {"window": settings.window, "tau": settings.tau,
            "lambda": "1 / (C x number of fit rows), C in the C grid; bias not penalised",
            "row_weights": "balanced, each class sums to 0.5",
            "standardisation": "mean and standard deviation over every token of the fit rows",
            "optimizer": {"method": "L-BFGS-B", "start": "zeros", "maxiter": MAX_ITER,
                          "ftol": LBFGS_FTOL, "gtol": LBFGS_GTOL, "dtype": "float64"},
            "window_means_stored": "float32", "ema_max_coefficient": EMA_MAX_COEF,
            "swim_ema_coefficient": ema_coefficient(settings.window),
            "swim_ema_note": "2/(M+1), starting at the first logit: our choice; the paper "
                             "gives no coefficient",
            "swim_ema_late_note": "the same EMA; the maximum over positions t >= M only (a row "
                                  "shorter than M: its last EMA value)"}


def base_result(settings: TokenSettings, prepared: Prepared) -> dict[str, Any]:
    counts = pp.class_counts(prepared.answers)
    meta = prepared.meta
    return {"header": pp.HEADER, "settings": settings.as_json(),
            "inputs": {"labels": settings.labels, "roles": settings.roles,
                       "token_activations": settings.token_activations,
                       **pp.input_hashes(settings.pilot()),
                       "model_identity": meta.raw.get("model_identity"),
                       "prompt_sha256": meta.raw.get("prompt_sha256"), "hidden": meta.hidden,
                       "token_layers": list(meta.layers), "n_code_tokens": meta.n_code_tokens},
            "layers": list(prepared.layers), "label_classes": pp.label_classes(),
            "counts": counts, "excluded": dict(prepared.excluded),
            "min_per_class": settings.min_per_class,
            "short_classes": pp.short_classes(counts, settings.min_per_class),
            "swim": swim_settings(settings), "commit": repo_commit()}


def run(settings: TokenSettings) -> tuple[dict[str, Any], int]:
    """The result and the exit code; outputs are written in both cases."""
    settings.check()
    prepared = prepare(settings)
    result = base_result(settings, prepared)
    out = Path(settings.out_dir)
    if result["short_classes"]:
        short = {**result, "status": pp.STATUS_SHORT}
        write_outputs(out, short)
        return short, pp.EXIT_INSUFFICIENT
    table = make_table(prepared, Path(settings.token_activations))
    store = LayerStore(out / LAYER_DIR, layer_fingerprint_base(settings),
                       Path(settings.token_activations))
    decided = decide(settings, table, prepared.layers, prepared.meta.hidden, store)
    # probe_test labels are read from here on, after every reading's fit, choice and
    # thresholds are fixed.
    readings = evaluate(decided, table.design, settings.pilot())
    length = {"description": LENGTH_NOTE, "validation": dict(decided.length_validation),
              "test": length_baseline_test(table.design, table.n_tokens)}
    done = {**result, "status": pp.STATUS_OK, "readings": readings, "length_baseline": length,
            "token_counts": {str(layer): dict(scan.counts)
                             for layer, scan in decided.layers.items()},
            "resampling": {"resamples": settings.resamples, "seed": settings.seed,
                           "unit": "problem", "threshold": "recomputed in each resample from "
                           "resampled validation problems", "shared_by_readings": True}}
    write_outputs(out, done)
    for reading in settings.readings:
        write_scores(out, reading, table.design, decided.scores[reading])
    return done, pp.EXIT_OK
