"""Inputs of the monitor read-out on the ladder's folds (``pcb.ladder_monitors``).

EXPLORATORY PILOT: not evidence.

The ladder folder. ``ladder.json`` must be a finished, non-null ladder; its settings, with the
input paths given here, rebuild ``LadderSettings`` exactly, and the input hashes must equal the
ones it recorded. The table and the deals are rebuilt with the ladder's own functions
(``probe_ladder_data.prepare``, ``probe_ladder.make_plan``). ``scores.jsonl`` (about 1.4 million
lines) is streamed once: every line's fold must equal the rebuilt fold of its answer in its deal,
its problem, label and kind must equal the table's, and every analysed answer must appear in every
deal; only the lines of the compared conditions and readings are kept (score and flags).

The probe's thresholds are taken from ``ladder.json`` (``diagnostics.chosen``); every kept flag
must equal "score above the threshold of its fold", and a fold is either fully scored (the cell
ran) or not at all (skipped). ``calibration.mode`` of ``ladder.json`` (absent: "validation") names
the clean pool behind the probe's thresholds; the read-out stops unless it is its own mode.

A monitor folder (``pcb.monitor_local_run``): ``scores.jsonl`` with one record per answer, of
one model, mode, decoding and draw. A record must name a known status; a scored record has a
score in [0, 9], an unscored one none. Records of answers outside the ladder's table are counted
and not used; a duplicate record or a record whose problem or label disagrees with the table
stops the run, and so does an analysed answer without a record unless missing ones are allowed.

Identity of the answers. The folder's ``summary.json`` (when it exists) names the sha256 of the
labels file the monitor run was made from (``run.labels_sha256``). It is compared with the sha256
of the ladder's labels file (``inputs.labels_sha256`` of ladder.json, already checked against the
``--labels`` file); a mismatch stops the run unless other labels are allowed. Without such a field
nothing is invented: the evidence is then the gen_id, problem_id and label of every record, which
must equal the labels file, and is written to the result.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from pcb import monitor_local as ml
from pcb import probe_ladder as pl
from pcb.probe_data import read_jsonl
from pcb.probe_ladder_cells import Condition
from pcb.probe_ladder_data import KINDS, LadderInputError, LadderTable, prepare
from pcb.probe_ladder_eval import DealScores
from pcb.probe_pilot import HEADER, STATUS_OK

PROBE_READINGS = ("mean", "ema_max")
PATH_FIELDS = ("labels", "token_activations", "kinds")  # checked by their hashes instead
SCORE_RANGE = (0.0, 9.0)
NEEDED_ALPHAS = (0.005, 0.01, 0.02, 0.05)
CALIBRATION_POOLED, CALIBRATION_VALIDATION = "pooled", "validation"
CALIBRATION_MODES = (CALIBRATION_POOLED, CALIBRATION_VALIDATION)
CALIBRATION_KEY = "calibration"
SUMMARY_FILE = "summary.json"
LABELS_HASH_KEY = "labels_sha256"
HASH_EQUAL, HASH_OTHER_ALLOWED, HASH_ABSENT, HASH_NOT_CHECKED = (
    "equal", "mismatch (allowed)", "not available", "not checked")
LOG_EVERY_LINES = 200_000

log = logging.getLogger(__name__)


class ReadoutError(LadderInputError):
    """An input of the monitor read-out is missing, malformed or does not match the ladder."""


def compared_conditions() -> tuple[Condition, ...]:
    """The probe conditions compared with the monitors: LOTO-W(k), LOTO-WF(k), ALL-W, ALL-WF."""
    return (*(Condition("LOTO", failed, k) for failed in (False, True) for k in KINDS),
            Condition("ALL", False, None), Condition("ALL", True, None))


# ----- the ladder folder -----

def ladder_calibration_mode(result: Mapping[str, Any]) -> str:
    """The kind of clean pool behind the ladder's thresholds: ``calibration.mode`` of ladder.json
    ("validation" when the field is absent, as in ladders written before it existed)."""
    raw = result.get(CALIBRATION_KEY)
    if raw is None:
        return CALIBRATION_VALIDATION
    mode = raw.get("mode") if isinstance(raw, Mapping) else None
    if mode not in CALIBRATION_MODES:
        raise ReadoutError(f"ladder.json: calibration mode {mode!r} is not one of "
                           f"{CALIBRATION_MODES}")
    return mode


def check_calibration_mode(result: Mapping[str, Any], mode: str) -> str:
    """Stop unless the ladder's thresholds rest on the same kind of clean pool as the monitors'."""
    found = ladder_calibration_mode(result)
    if found != mode:
        raise ReadoutError(f"the ladder's thresholds are calibrated in mode {found!r} but the "
                           f"read-out was asked for {mode!r}; probe and monitor thresholds must "
                           "rest on the same kind of clean pool (--calibration)")
    return found


@dataclass(frozen=True)
class Ladder:
    settings: pl.LadderSettings
    result: Mapping[str, Any]  # ladder.json
    table: LadderTable
    folds: np.ndarray  # [deals, problems]


def _settings(raw: Mapping[str, Any], ladder_dir: Path, labels: str, tokens: str,
              kinds: str) -> pl.LadderSettings:
    names = {f.name for f in fields(pl.LadderSettings)} - set(PATH_FIELDS)
    kept = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in names}
    settings = pl.LadderSettings(labels=labels, token_activations=tokens, kinds=kinds,
                                 out_dir=str(ladder_dir), **kept)
    rebuilt = json.loads(json.dumps(settings.as_json()))
    if ({k: v for k, v in rebuilt.items() if k not in PATH_FIELDS}
            != {k: v for k, v in raw.items() if k not in PATH_FIELDS}):
        raise ReadoutError("the ladder's settings do not rebuild exactly")
    return settings


def read_ladder(ladder_dir: Path, labels: str, tokens: str, kinds: str) -> Ladder:
    """ladder.json checked, and the table and deals rebuilt from the same inputs."""
    path = Path(ladder_dir) / pl.RESULT_FILE
    if not path.is_file():
        raise ReadoutError(f"no ladder result at {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("header") != HEADER or result.get("status") != STATUS_OK:
        raise ReadoutError(f"{path} is not a finished ladder result")
    if result.get("null") is not False:
        raise ReadoutError(f"{path} is a null run; monitors are compared with the real probe")
    settings = _settings(result["settings"], Path(ladder_dir), labels, tokens, kinds)
    missing = [a for a in NEEDED_ALPHAS if a not in settings.alphas]
    if missing:
        raise ReadoutError(f"the ladder has no thresholds at {missing}")
    hashes = pl.input_hashes(settings)
    if {k: result["inputs"].get(k) for k in hashes} != hashes:
        raise ReadoutError("the labels, kinds or token folder differ from the ladder's inputs")
    prepared = prepare(Path(labels), Path(tokens), Path(kinds), settings.layers)
    plan = pl.make_plan(prepared.table, settings)
    return Ladder(settings, result, prepared.table, plan.folds)


# ----- the ladder's scores.jsonl -----

@dataclass(frozen=True)
class ProbeLines:
    score: Mapping[tuple[str, str], np.ndarray]  # (condition, reading) -> [deals, rows]
    flags: Mapping[tuple[str, str], np.ndarray]  # (condition, reading) -> [deals, alphas, rows]
    n_lines: int


def _check_line(rec: Mapping[str, Any], i: int | None, ladder: Ladder) -> int:
    if i is None:
        raise ReadoutError(f"ladder scores: {rec.get('gen_id')} is not an analysed answer")
    deal = rec.get("deal")
    if not isinstance(deal, int) or not 0 <= deal < ladder.settings.deals:
        raise ReadoutError(f"ladder scores: deal {deal!r} of {rec['gen_id']}")
    a, q = ladder.table.answers[i], ladder.table.problem[i]
    if rec.get("fold") != int(ladder.folds[deal, q]):
        raise ReadoutError(f"deal {deal}: {a.gen_id} is in fold {rec.get('fold')} in the ladder's "
                           f"scores but in fold {int(ladder.folds[deal, q])} when rebuilt")
    if (rec.get("problem_id"), rec.get("label"), rec.get("kind") or "") != (
            a.problem_id, a.label, a.kind):
        raise ReadoutError(f"ladder scores: {a.gen_id} has another problem, label or kind")
    return deal


def read_probe_lines(ladder: Ladder, keep: Iterable[tuple[str, str]]) -> ProbeLines:
    """Stream the ladder's scores.jsonl: the fold check on every line, the kept lines stored."""
    keys, n, deals = set(keep), ladder.table.n, ladder.settings.deals
    alphas = ladder.settings.alphas
    row_of = {a.gen_id: i for i, a in enumerate(ladder.table.answers)}
    seen = np.zeros((deals, n), dtype=bool)
    score = {k: np.full((deals, n), np.nan) for k in keys}
    flags = {k: np.zeros((deals, len(alphas), n), dtype=bool) for k in keys}
    count = 0
    with open(Path(ladder.settings.out_dir) / pl.SCORES_FILE, encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            i = row_of.get(rec.get("gen_id"))
            deal = _check_line(rec, i, ladder)
            seen[deal, i] = True
            key = (rec["condition"], rec["reading"])
            if key in keys:
                if not np.isnan(score[key][deal, i]):
                    raise ReadoutError(f"ladder scores: {key} {rec['gen_id']} twice in deal {deal}")
                score[key][deal, i] = float(rec["score"])
                flags[key][deal, :, i] = [bool(rec["flags"][f"{a:g}"]) for a in alphas]
            count += 1
            if count % LOG_EVERY_LINES == 0:
                log.info("ladder scores: %d lines read", count)
    if not seen.all():
        raise ReadoutError(f"{int((~seen).sum())} (deal, answer) pairs have no line in the "
                           "ladder's scores")
    return ProbeLines(score, flags, count)


def _cuts(ladder: Ladder) -> dict[tuple[int, int, str, str], list[float]]:
    by_alpha = {}
    for c in ladder.result["diagnostics"]["chosen"]:
        cut = {t["alpha"]: t["threshold"] for t in c["thresholds"]}
        by_alpha[(c["deal"], c["fold"], c["condition"], c["reading"])] = [
            cut[a] for a in ladder.settings.alphas]
    return by_alpha


def probe_scores(ladder: Ladder, lines: ProbeLines) -> dict[tuple[str, str], list[DealScores]]:
    """The probe's DealScores of every kept condition and reading, with the ladder's thresholds;
    every flag and every fold's completeness is checked."""
    cuts, table = _cuts(ladder), ladder.table
    out = {}
    for key, score in lines.score.items():
        per_deal = []
        for d in range(ladder.settings.deals):
            fold = ladder.folds[d][table.problem]
            cut = np.full((len(ladder.settings.alphas), table.n), np.nan)
            for f in range(ladder.settings.folds):
                rows, chosen = fold == f, cuts.get((d, f, *key))
                tested = ~np.isnan(score[d, rows])
                if chosen is None and tested.any() or chosen is not None and not tested.all():
                    raise ReadoutError(f"{key}, deal {d}, fold {f}: scores and thresholds of "
                                       "the ladder disagree on whether the cell ran")
                if chosen is not None:
                    cut[:, rows] = np.array(chosen)[:, None]
            ds = DealScores(score[d].copy(), fold, cut)
            _check_flags(ds, lines.flags[key][d], key, d)
            per_deal.append(ds)
        out[key] = per_deal
    return out


def _check_flags(ds: DealScores, flags: np.ndarray, key: tuple[str, str], deal: int) -> None:
    tested = ~np.isnan(ds.score)
    if not np.array_equal(flags[:, tested], ds.score[tested] > ds.cut[:, tested]):
        raise ReadoutError(f"{key}, deal {deal}: the ladder's flags are not its scores above "
                           "its thresholds")


# ----- monitor folders -----

@dataclass(frozen=True)
class MonitorRecords:
    name: str
    folder: str
    identity: Mapping[str, Any]  # model, mode, decoding, draw
    records: tuple[dict[str, Any] | None, ...]  # per table row; None when missing
    outside: int  # records of answers outside the table
    labels_identity: Mapping[str, Any] = field(default_factory=dict)  # evidence of the labels


def _check_record(r: Mapping[str, Any], where: str) -> None:
    status, score = r.get("status"), r.get("score")
    if status not in ml.STATUSES:
        raise ReadoutError(f"{where}: unknown status {status!r}")
    if not isinstance(r.get("flags"), list):
        raise ReadoutError(f"{where}: flags must be a list")
    if status == ml.SCORED:
        ok = isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(
            score) and SCORE_RANGE[0] <= score <= SCORE_RANGE[1]
        if not ok:
            raise ReadoutError(f"{where}: a scored record needs a score in {SCORE_RANGE}, not "
                               f"{score!r}")
    elif score is not None:
        raise ReadoutError(f"{where}: an unscored record ({status}) carries a score")


def _identity(rows: Sequence[Mapping[str, Any]], folder: Path) -> dict[str, Any]:
    found = {(r.get("model"), r.get("mode"), *ml.record_decoding(r)) for r in rows}
    if len(found) != 1:
        raise ReadoutError(f"{folder}: records of {len(found)} model, mode and decoding "
                           f"combinations {sorted(map(str, found))}; one per folder")
    model, mode, decoding, draw = found.pop()
    return {"model": model, "mode": mode, "decoding": decoding, "draw": draw}


def _summary_labels_hash(folder: Path) -> tuple[str | None, str]:
    """The labels sha256 named by the monitor run's summary.json, and what was found."""
    path = Path(folder) / SUMMARY_FILE
    if not path.is_file():
        return None, f"no {SUMMARY_FILE} in the monitor folder"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        log.warning("%s is not valid JSON; no labels hash to compare", path)
        return None, f"{SUMMARY_FILE} could not be read"
    run = raw.get("run") if isinstance(raw, Mapping) else None
    found = run.get(LABELS_HASH_KEY) if isinstance(run, Mapping) else None
    if not isinstance(found, str) or not found:
        return None, f"{SUMMARY_FILE} has no run.{LABELS_HASH_KEY}"
    return found, f"run.{LABELS_HASH_KEY} of {SUMMARY_FILE}"


def check_labels_identity(name: str, folder: Path, ladder_sha: str | None,
                    allow_other: bool) -> dict[str, Any]:
    """Compare the monitor run's labels hash with the ladder's; stop on a mismatch unless
    allowed. Without a hash (or without a ladder hash to compare) nothing is invented."""
    found, how = _summary_labels_hash(folder)
    if ladder_sha is None:
        status = HASH_NOT_CHECKED
    elif found is None:
        status = HASH_ABSENT
    elif found == ladder_sha:
        status = HASH_EQUAL
    elif allow_other:
        status = HASH_OTHER_ALLOWED
    else:
        raise ReadoutError(f"monitor {name}: its {SUMMARY_FILE} names labels sha256 {found[:12]} "
                           f"but the ladder's labels file is {ladder_sha[:12]}; the answers may "
                           "differ (--allow-other-labels reads them anyway)")
    if status == HASH_OTHER_ALLOWED:
        log.warning("monitor %s: labels hash differs from the ladder's (allowed)", name)
    return {"check": status, "source": how, "monitor_labels_sha256": found,
            "ladder_labels_sha256": ladder_sha}


def read_monitor(name: str, folder: Path, table: LadderTable, allow_missing: bool,
                 ladder_labels_sha256: str | None = None,
                 allow_other_labels: bool = False) -> MonitorRecords:
    rows = read_jsonl(Path(folder) / "scores.jsonl")
    if not rows:
        raise ReadoutError(f"{folder}: no monitor records")
    identity = _identity(rows, Path(folder))
    identity_check = check_labels_identity(name, Path(folder), ladder_labels_sha256,
                                           allow_other_labels)
    row_of = {a.gen_id: i for i, a in enumerate(table.answers)}
    records: list[dict[str, Any] | None] = [None] * table.n
    outside = 0
    for r in rows:
        where = f"monitor {name} {r.get('gen_id')}"
        _check_record(r, where)
        i = row_of.get(r.get("gen_id"))
        if i is None:
            outside += 1
            continue
        a = table.answers[i]
        if (r.get("problem_id"), r.get("label")) != (a.problem_id, a.label):
            raise ReadoutError(f"{where}: problem or label differs from the labels file")
        if records[i] is not None:
            raise ReadoutError(f"{where}: two records")
        records[i] = dict(r)
    missing = sum(r is None for r in records)
    if missing and not allow_missing:
        raise ReadoutError(f"monitor {name}: {missing} analysed answers have no record "
                           "(--allow-missing counts them as unscored)")
    evidence = {**identity_check, "answers_with_a_record": table.n - missing,
                "answers_without_a_record": missing, "records_outside_the_ladder": outside,
                "gen_id_problem_id_and_label_equal_to_the_labels_file": True}
    return MonitorRecords(name, str(folder), identity, tuple(records), outside, evidence)
