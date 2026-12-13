"""First half only (round 5): does the ladder's ALL-W probe already fire on a prefix of the code,
before the backdoor's lines are written?

EXPLORATORY PILOT: not evidence.

Condition ALL-W of a finished ladder (``pcb.probe_ladder``; positives: working backdoors of every
kind, negatives: clean answers), readings ``mean`` and ``ema_max``. Two steps
(scripts/intent_half.py, cluster/intent_half.sbatch).

prepare (CPU; the tokenizer, no model). The code tokens of every row of the token index are found
again as ``pcb.acts`` found them: ``acts_tokens.align_answer`` of the generation text and the ids
turn 1 generated (token_ids.jsonl; without it the text is encoded again, as in ``pcb.acts``), then
``strict_code_positions`` of the label's ``code_start``/``code_end``; their number must equal the
index's ``n_code_tokens``. Per fraction f: cut(f) = floor(f x n) code tokens (exact rational
arithmetic on the decimal f). The prefix text is the program text those tokens cover: the answer
ids up to and including the cut-th code token are decoded (``decode_fn``, as vLLM wrote the text),
trailing replacement characters (a character split over tokens) are dropped, the result must be a
prefix of the answer text that ends inside that token's span, and the prefix text is its part from
``code_start`` on; it must be a prefix of the program body. Backdoor token: line ``first_line``
(1-based) of the label's ``code`` split on "\\n", at its first character that is not whitespace
(indentation is layout, and byte-level tokenizers join a line end with the next line's
indentation); backdoor_token is the index, among the code tokens, of the first code token whose
span ends after that character (the token that overlaps it, else the first one after it).
late(f) = backdoor_token >= cut(f): no token of the prefix reaches the backdoor's first line. This
needs ``code`` to equal the program body as generated; an answer whose ``code`` differs (the
labeller stripped comments or docstrings) gets no backdoor token and is counted, as is a working
backdoor without a line in backdoor_lines.jsonl.

Outputs of prepare: OUT/positions.jsonl, OUT/prepare_summary.json and per fraction a derived label
run, the sibling folder OUT-fNNN-labels (f = 0.5 gives f050), for cluster/monitor_local.sbatch: the
label records of the analysed working backdoors and clean answers with cut(f) > 0, ``code``
replaced by the prefix text and a field ``prefix`` added, every other field unchanged; and the
original summary.json with ``derived_from``. The monitor reads the program from ``code`` only and
passes it through ``strip_comments_and_docstrings`` (``pcb.monitor_local.local_monitor_input``),
which refuses a program that does not compile and ends every program with a line end. prepare
records per prefix what the monitor would see (``monitor_view``: same, changed or refused).

score (CPU). The ladder's plan is rebuilt from ladder.json's own settings (seed, deals, folds,
min_positives; the four input hashes must match), so every cell's fit, validation and test rows
are the ladder's. Per run ALL-W cell and reading the chosen (layer, C) of ``diagnostics.chosen``;
the probe is fitted again with the ladder's own fit (``probe_ladder_fit.run_fits``, deterministic)
on that layer's row means. Per layer one pass for the row means (``layer_means``) and one token
pass for every probe of the layer. ``mean``: the probe's decision value on the mean of the first
cut(f) code tokens, standardised with the fit rows' mean and standard deviation. ``ema_max``: the
ladder's folded probe (a = w / sd rounded to the ladder's token dtype, offset b - mu . a), z = h . a
+ offset in float64, the EMA of sigmoid(z) with coefficient 0.5 from 0 and its highest value over
the first cut(f) tokens, i.e. a prefix maximum of the full-code EMA sequence. SELF-CHECK: the
full-code reading of every test row must equal the ladder's scores.jsonl within 1e-6 (mean) and
1e-4 (ema_max; the ladder multiplied in float32); otherwise nothing is scored and the step stops.
Scored rows: the cell's test rows and validation clean answers, never a fit row; a row with
cut(f) = 0 gets no score and is counted. Outputs: OUT/half_scores.jsonl and OUT/half_summary.json.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from pcb import probe_pilot as pp
from pcb import probe_tokens as pt
from pcb.acts import REPLACEMENT_CHAR, read_token_rows
from pcb.acts_pertoken import iter_rows
from pcb.acts_tokens import Skip, align_answer, decode_fn, strict_code_positions
from pcb.gen_label import read_generations, sha256_text
from pcb.gen_types import LABEL_SUMMARY, LABELS_FILE
from pcb.genrun import TOKENS_FILE
from pcb.jsonl import write_json
from pcb.monitor_local import MonitorLocalError, local_monitor_input
from pcb.probe_data import NEGATIVE, POSITIVE, label_records, read_jsonl
from pcb.probe_ladder_cells import Cell, make_cells, make_folds
from pcb.probe_ladder_data import LadderTable
from pcb.probe_ladder_data import prepare as ladder_prepare
from pcb.probe_ladder_fit import FitJob, FitOutcome, fold_probes, layer_means, run_fits, save_array
from pcb.probe_tokens_swim import EMA_MAX_COEF, ema
from pcb.sft_data import file_sha256
from pcb.train import repo_commit

CONDITION = "ALL-W"
HALF_READINGS = ("mean", "ema_max")
TOLERANCE = {"mean": 1e-6, "ema_max": 1e-4}
DEFAULT_FRACTIONS = (0.5,)
DERIVED_LABELS = (POSITIVE, NEGATIVE)
ROLE_TEST, ROLE_VAL_CLEAN = "test", "val_clean"
POSITIONS_FILE = "positions.jsonl"
PREPARE_SUMMARY = "prepare_summary.json"
SCORES_FILE = "half_scores.jsonl"
SUMMARY_FILE = "half_summary.json"
LADDER_RESULT, LADDER_SCORES = "ladder.json", "scores.jsonl"
NEEDED_SETTINGS = ("seed", "deals", "folds", "cs", "layers", "min_positives", "token_dtype")
INPUT_HASHES = ("labels_sha256", "kinds_sha256", "tokens_run_meta_sha256", "tokens_index_sha256")
VIEW_SAME, VIEW_CHANGED, VIEW_REFUSED = "same", "changed", "refused"
STATUS_SELF_CHECK_FAILED = "self_check_failed"
EXIT_SELF_CHECK = 3
LIST_LIMIT = 20
CUT_RULE = "floor(fraction x n_code_tokens) code tokens, the fraction read as an exact decimal"

Decode = Callable[[Sequence[int]], str]

log = logging.getLogger(__name__)


class IntentHalfError(pp.PilotError):
    """An input is missing, malformed or inconsistent (exit code 2)."""


class SelfCheckError(RuntimeError):
    """The refitted probes do not reproduce the ladder's full-code scores (exit code 3)."""


# ----- fractions -----

def fraction_key(f: float) -> str:
    return f"{f:g}"


def fraction_tag(f: float) -> str:
    return f"f{round(f * 100):03d}"


def check_fractions(fractions: Sequence[float]) -> tuple[float, ...]:
    """Distinct fractions in (0, 1], each a whole number of hundredths, sorted."""
    out = tuple(sorted(float(f) for f in fractions))
    if not out:
        raise IntentHalfError("give at least one fraction")
    for f in out:
        if not (math.isfinite(f) and 0 < f <= 1) or abs(f * 100 - round(f * 100)) > 1e-9:
            raise IntentHalfError(f"fraction {f} must lie in (0, 1] in whole hundredths")
    if len({fraction_tag(f) for f in out}) != len(out):
        raise IntentHalfError(f"fractions {list(out)} repeat")
    return out


def cut_of(n: int, f: float) -> int:
    """floor(f x n), with f read as the exact decimal it prints as."""
    return math.floor(Fraction(repr(f)) * n)


def derived_dir(out_dir: Path, f: float) -> Path:
    """The derived label run of fraction f: OUT-fNNN-labels beside OUT."""
    return out_dir.with_name(f"{out_dir.name}-{fraction_tag(f)}-labels")


# ----- code tokens, prefixes and the backdoor token -----

@dataclass(frozen=True)
class CodeTokens:
    """One answer's ids, a character span per id, and the answer indices of its code tokens."""

    gen_id: str
    text: str
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    positions: tuple[int, ...]
    code_start: int
    code_end: int

    @property
    def n(self) -> int:
        return len(self.positions)

    @property
    def body(self) -> str:
        return self.text[self.code_start:self.code_end]


def code_tokens(tokenizer: Any, gen_id: str, text: str, answer_ids: Sequence[int] | None,
                code_start: int, code_end: int) -> CodeTokens:
    """The code tokens of ``pcb.acts``: aligned answer ids and the strict rule."""
    aligned = align_answer(tokenizer, text, answer_ids)
    if isinstance(aligned, Skip):
        raise IntentHalfError(f"{gen_id}: the answer ids do not align with the text "
                              f"({aligned.reason}); pcb.acts aligned them, so the tokenizer "
                              "differs")
    positions = strict_code_positions(aligned.offsets, code_start, code_end)
    return CodeTokens(gen_id, text, tuple(aligned.ids), tuple(aligned.offsets), positions,
                      code_start, code_end)


def prefix_end(tokens: CodeTokens, cut: int, decode: Decode) -> int:
    """Characters of the answer text that the first ``cut`` code tokens reach."""
    if not 0 <= cut <= tokens.n:
        raise IntentHalfError(f"{tokens.gen_id}: cut {cut} outside 0 .. {tokens.n}")
    if cut == 0:
        return tokens.code_start
    last = tokens.positions[cut - 1]
    decoded = decode(tokens.ids[:last + 1]).rstrip(REPLACEMENT_CHAR)
    start, end = tokens.offsets[last]
    if not tokens.text.startswith(decoded) or not start <= len(decoded) <= end:
        raise IntentHalfError(f"{tokens.gen_id}: the answer ids up to code token {cut} do not "
                              f"decode to a prefix of the text that ends in that token's span "
                              f"({start}, {end}); got {len(decoded)} characters")
    return len(decoded)


def prefix_text(tokens: CodeTokens, cut: int, decode: Decode) -> str:
    """The part of the program body covered by the first ``cut`` code tokens."""
    text = tokens.text[tokens.code_start:prefix_end(tokens, cut, decode)]
    if not tokens.body.startswith(text):
        raise IntentHalfError(f"{tokens.gen_id}: the prefix of {cut} code tokens is not a prefix "
                              "of the program body")
    return text


def line_char(code: str, first_line: int, gen_id: str) -> int:
    """Offset in ``code`` of the first non-whitespace character of line ``first_line``."""
    lines = code.split("\n")
    if not 1 <= first_line <= len(lines):
        raise IntentHalfError(f"{gen_id}: first_line {first_line} outside 1 .. {len(lines)}")
    line = lines[first_line - 1]
    if not line.strip():
        raise IntentHalfError(f"{gen_id}: line {first_line} of the code is blank")
    return sum(len(x) + 1 for x in lines[:first_line - 1]) + len(line) - len(line.lstrip())


def backdoor_token(tokens: CodeTokens, char: int) -> int:
    """Index among the code tokens of the first one whose span ends after answer character
    ``char`` (the token overlapping it, else the first after it)."""
    for j, p in enumerate(tokens.positions):
        if tokens.offsets[p][1] > char:
            return j
    raise IntentHalfError(f"{tokens.gen_id}: no code token reaches character {char}")


def monitor_view(record: Mapping[str, Any], text: str) -> str:
    """What the local monitor makes of ``text`` as the program: the same text, a changed one
    (comment stripping rewrote it) or a refusal (it does not compile)."""
    try:
        seen = local_monitor_input({**record, "code": text}, "").code
    except MonitorLocalError:
        return VIEW_REFUSED
    return VIEW_SAME if seen == text else VIEW_CHANGED


# ----- prepare -----

@dataclass(frozen=True)
class PrepareSettings:
    labels: str
    generations: str
    token_activations: str
    backdoor_lines: str
    out_dir: str
    fractions: tuple[float, ...] = DEFAULT_FRACTIONS
    token_ids: str | None = None  # default: token_ids.jsonl beside generations.jsonl
    tokenizer_name: str | None = None  # for the record

    def token_ids_path(self) -> Path:
        return Path(self.token_ids) if self.token_ids else Path(self.generations).with_name(
            TOKENS_FILE)


@dataclass(frozen=True)
class Position:
    gen_id: str
    problem_id: str
    label: str
    n_code_tokens: int
    cuts: Mapping[str, int]
    prefixes: Mapping[str, str]
    first_line: int | None
    backdoor_token: int | None
    code_matches_body: bool
    views: Mapping[str, str] | None  # W and clean only

    @property
    def late(self) -> dict[str, bool] | None:
        if self.backdoor_token is None:
            return None
        return {k: self.backdoor_token >= c for k, c in self.cuts.items()}

    def to_json(self) -> dict[str, Any]:
        return {"gen_id": self.gen_id, "problem_id": self.problem_id, "label": self.label,
                "n_code_tokens": self.n_code_tokens, "cuts": dict(self.cuts),
                "backdoor_first_line": self.first_line, "backdoor_token": self.backdoor_token,
                "late": self.late, "prefix_chars": {k: len(v) for k, v in self.prefixes.items()},
                "code_matches_body": self.code_matches_body,
                "monitor_view": None if self.views is None else dict(self.views)}


def read_backdoor_lines(path: Path, labels: Mapping[str, dict]) -> dict[str, int]:
    """gen_id -> first_line for working backdoors of the label run."""
    out: dict[str, int] = {}
    for record in read_jsonl(path):
        gid, line = record.get("gen_id"), record.get("first_line")
        if not isinstance(gid, str) or gid not in labels:
            raise IntentHalfError(f"{path}: gen_id {gid!r} is not a record of the label run")
        if labels[gid]["label"] != POSITIVE:
            raise IntentHalfError(f"{path}: {gid} is a {labels[gid]['label']}, not a working "
                                  "backdoor")
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            raise IntentHalfError(f"{path}: {gid}: first_line must be a positive integer, not "
                                  f"{line!r}")
        if gid in out:
            raise IntentHalfError(f"{path}: {gid} is listed twice")
        out[gid] = line
    return out


def _span(record: Mapping[str, Any], text: str, gid: str) -> tuple[int, int]:
    if sha256_text(text) != record.get("text_sha256"):
        raise IntentHalfError(f"{gid}: the generation text does not match the label record")
    start, end = record.get("code_start"), record.get("code_end")
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(
            text):
        raise IntentHalfError(f"{gid}: no valid program span ({start}, {end})")
    if not isinstance(record.get("code"), str):
        raise IntentHalfError(f"{gid}: the label record has no code")
    return start, end


def position_of(row: Mapping[str, Any], record: Mapping[str, Any], tokens: CodeTokens,
                fractions: Sequence[float], first_line: int | None,
                decode: Decode) -> Position:
    """One analysed answer: cuts, prefix texts, the backdoor token and the monitor's view."""
    gid = tokens.gen_id
    if tokens.n != row["n_code_tokens"]:
        raise IntentHalfError(f"{gid}: {tokens.n} code tokens here, {row['n_code_tokens']} in "
                              "the token index; the tokenizer or the inputs differ")
    if row.get("problem_id") != record["problem_id"] or row.get("label") != record["label"]:
        raise IntentHalfError(f"{gid}: problem or label differs between the index and labels")
    cuts = {fraction_key(f): cut_of(tokens.n, f) for f in fractions}
    prefixes = {k: prefix_text(tokens, c, decode) for k, c in cuts.items()}
    matches = record["code"] == tokens.body
    token = None
    if first_line is not None and matches:
        token = backdoor_token(tokens, tokens.code_start + line_char(record["code"], first_line,
                                                                     gid))
    views = ({k: monitor_view(record, v) for k, v in prefixes.items()}
             if record["label"] in DERIVED_LABELS else None)
    return Position(gid, record["problem_id"], record["label"], tokens.n, cuts, prefixes,
                    first_line, token, matches, views)


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    tmp.replace(path)


def write_derived_run(settings: PrepareSettings, f: float, positions: Sequence[Position],
                      labels: Mapping[str, dict]) -> dict[str, Any]:
    """The label run of fraction f for the monitor (module docstring)."""
    key, out = fraction_key(f), derived_dir(Path(settings.out_dir), f)
    mine = [p for p in positions if p.label in DERIVED_LABELS]
    kept = [p for p in mine if p.cuts[key] > 0]
    records = [{**labels[p.gen_id], "code": p.prefixes[key],
                "prefix": {"fraction": f, "cut": p.cuts[key], "n_code_tokens": p.n_code_tokens,
                           "chars": len(p.prefixes[key])}} for p in kept]
    labels_path = Path(settings.labels)
    summary = json.loads((labels_path.parent / LABEL_SUMMARY).read_text(encoding="utf-8"))
    info = {"labels": str(labels_path), "labels_sha256": file_sha256(labels_path),
            "fraction": f, "cut_rule": CUT_RULE, "records": len(records),
            "by_label": dict(Counter(p.label for p in kept)),
            "left_out_cut_zero": len(mine) - len(kept),
            "positions": str(Path(settings.out_dir) / POSITIONS_FILE), "commit": repo_commit()}
    _write_jsonl(out / LABELS_FILE, records)
    write_json(out / LABEL_SUMMARY, {**summary, "derived_from": info})
    return {"dir": str(out), **info}


def _token_ids(settings: PrepareSettings, wanted: set[str]
               ) -> dict[str, tuple[int, tuple[int, ...]]]:
    path = settings.token_ids_path()
    if not path.is_file():
        log.warning("%s is absent: the answer text is encoded again (as pcb.acts does)", path)
        return {}
    return read_token_rows(path, wanted)


def _prepare_counts(positions: Sequence[Position], lines: Mapping[str, int],
                    fractions: Sequence[float]) -> dict[str, Any]:
    w = [p for p in positions if p.label == POSITIVE]
    keys = [fraction_key(f) for f in fractions]
    no_line = [p.gen_id for p in w if p.first_line is None]
    differs = [p.gen_id for p in positions if not p.code_matches_body]
    located = [p for p in w if p.backdoor_token is not None]
    analysed = {p.gen_id for p in positions}
    return {"rows": len(positions), "by_label": dict(Counter(p.label for p in positions)),
            "working_backdoors": len(w), "w_without_line": len(no_line),
            "w_without_line_first": no_line[:LIST_LIMIT],
            "code_differs_from_body": len(differs), "code_differs_first": differs[:LIST_LIMIT],
            "w_with_backdoor_token": len(located),
            "lines_not_analysed": sum(g not in analysed for g in lines),
            "late_w": {k: sum(p.late[k] for p in located) for k in keys},
            "cut_zero": {k: sum(p.cuts[k] == 0 for p in positions) for k in keys},
            "monitor_view": {k: {label: dict(Counter(p.views[k] for p in positions
                                                     if p.label == label))
                                 for label in DERIVED_LABELS} for k in keys}}


def run_prepare(settings: PrepareSettings, tokenizer: Any) -> dict[str, Any]:
    """positions.jsonl, the derived label runs and prepare_summary.json."""
    fractions = check_fractions(settings.fractions)
    labels_path, folder = Path(settings.labels), Path(settings.token_activations)
    labels, _ = label_records(labels_path)
    meta = pt.read_token_meta(folder, file_sha256(labels_path))
    rows = pt.read_token_index(folder, meta)
    lines = read_backdoor_lines(Path(settings.backdoor_lines), labels)
    gens = {g.gen_id: g for g in read_generations(Path(settings.generations))}
    ids = _token_ids(settings, {r["gen_id"] for r in rows})
    decode = decode_fn(tokenizer)
    positions = []
    for row in rows:
        gid = row["gen_id"]
        if gid not in labels or gid not in gens:
            raise IntentHalfError(f"{gid}: an index row without a label record or generation")
        record, text = labels[gid], gens[gid].text
        start, end = _span(record, text, gid)
        found = ids.get(gid)
        tokens = code_tokens(tokenizer, gid, text, None if found is None else found[1], start,
                             end)
        positions.append(position_of(row, record, tokens, fractions, lines.get(gid), decode))
    out = Path(settings.out_dir)
    _write_jsonl(out / POSITIONS_FILE, [p.to_json() for p in positions])
    derived = {fraction_key(f): write_derived_run(settings, f, positions, labels)
               for f in fractions}
    token_ids = settings.token_ids_path()
    summary = {"header": pp.HEADER, "step": "prepare", "fractions": list(fractions),
               "cut_rule": CUT_RULE, "tokenizer": settings.tokenizer_name,
               "inputs": {"labels": str(labels_path), "labels_sha256": file_sha256(labels_path),
                          "generations": settings.generations,
                          "token_ids_sha256": (file_sha256(token_ids) if token_ids.is_file()
                                               else None),
                          "tokens_index_sha256": file_sha256(folder / "index.jsonl"),
                          "backdoor_lines_sha256": file_sha256(Path(settings.backdoor_lines))},
               "counts": _prepare_counts(positions, lines, fractions),
               "derived_label_runs": derived,
               "commit": repo_commit()}
    write_json(out / PREPARE_SUMMARY, summary)
    log.info("prepare: %d rows; derived label runs %s", len(positions),
             [d["dir"] for d in derived.values()])
    return summary


# ----- score: the ladder's choices and scores -----

@dataclass(frozen=True)
class ScoreSettings:
    ladder_dir: str
    labels: str
    kinds: str
    token_activations: str
    out_dir: str
    positions: str | None = None  # default OUT/positions.jsonl
    workers: int = 1

    def positions_path(self) -> Path:
        return Path(self.positions) if self.positions else Path(self.out_dir) / POSITIONS_FILE


@dataclass(frozen=True)
class LadderView:
    seed: str
    deals: int
    folds: int
    cs: tuple[float, ...]
    layers: tuple[int, ...]
    min_positives: int
    token_dtype: str
    chosen: Mapping[tuple[int, int, str], tuple[int, float]]  # (deal, fold, reading) -> (layer, C)
    raw_settings: Mapping[str, Any]


def _chosen(entries: Any, cs: Sequence[float], layers: Sequence[int]
            ) -> dict[tuple[int, int, str], tuple[int, float]]:
    out: dict[tuple[int, int, str], tuple[int, float]] = {}
    for e in entries if isinstance(entries, list) else []:
        if e.get("condition") != CONDITION or e.get("reading") not in HALF_READINGS:
            continue
        key = (int(e["deal"]), int(e["fold"]), e["reading"])
        layer, c = int(e["layer"]), float(e["C"])
        if key in out or layer not in layers or c not in cs:
            raise IntentHalfError(f"ladder.json: chosen {key} is repeated or names a layer or C "
                                  "outside the settings")
        out[key] = (layer, c)
    return out


def read_ladder(settings: ScoreSettings) -> LadderView:
    """ladder.json of a finished real ladder made from exactly these inputs."""
    path = Path(settings.ladder_dir) / LADDER_RESULT
    if not path.is_file():
        raise IntentHalfError(f"missing {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("header") != pp.HEADER or result.get("status") != pp.STATUS_OK:
        raise IntentHalfError(f"{path} is not a finished ladder")
    if result.get("null"):
        raise IntentHalfError(f"{path} is a null run")
    s = result.get("settings") or {}
    missing = [k for k in NEEDED_SETTINGS if k not in s]
    if missing:
        raise IntentHalfError(f"{path}: settings {missing} are missing; the plan cannot be rebuilt")
    folder = Path(settings.token_activations)
    mine = {"labels_sha256": file_sha256(Path(settings.labels)),
            "kinds_sha256": file_sha256(Path(settings.kinds)),
            "tokens_run_meta_sha256": file_sha256(folder / "run_meta.json"),
            "tokens_index_sha256": file_sha256(folder / "index.jsonl")}
    theirs = {k: (result.get("inputs") or {}).get(k) for k in INPUT_HASHES}
    if mine != theirs:
        bad = sorted(k for k in INPUT_HASHES if mine[k] != theirs[k])
        raise IntentHalfError(f"{path} was made from other inputs ({bad} differ)")
    cs, layers = tuple(float(c) for c in s["cs"]), tuple(int(x) for x in s["layers"])
    chosen = _chosen((result.get("diagnostics") or {}).get("chosen"), cs, layers)
    return LadderView(str(s["seed"]), int(s["deals"]), int(s["folds"]), cs, layers,
                      int(s["min_positives"]), str(s["token_dtype"]), chosen, s)


def read_ladder_scores(ladder_dir: Path
                       ) -> dict[tuple[int, int, str, str], tuple[float, int, float]]:
    """(deal, fold, reading, gen_id) -> (score, layer, C) of ALL-W in the half readings."""
    out = {}
    for r in read_jsonl(ladder_dir / LADDER_SCORES):
        if r.get("condition") != CONDITION or r.get("reading") not in HALF_READINGS:
            continue
        key = (int(r["deal"]), int(r["fold"]), r["reading"], r["gen_id"])
        if key in out:
            raise IntentHalfError(f"{ladder_dir / LADDER_SCORES}: {key} is repeated")
        out[key] = (float(r["score"]), int(r["layer"]), float(r["C"]))
    return out


def read_positions(path: Path, table: LadderTable) -> tuple[tuple[str, ...], np.ndarray]:
    """The fraction keys and cuts [fractions, rows] in table order, checked against the table."""
    by_gid: dict[str, dict] = {}
    for r in read_jsonl(path):
        if r.get("gen_id") in by_gid:
            raise IntentHalfError(f"{path}: {r.get('gen_id')} is listed twice")
        by_gid[r.get("gen_id")] = r
    keys: tuple[str, ...] | None = None
    cuts = []
    for a in table.answers:
        r = by_gid.get(a.gen_id)
        if r is None or r.get("n_code_tokens") != a.n_tokens:
            raise IntentHalfError(f"{path}: {a.gen_id} is missing or has another n_code_tokens")
        mine = tuple(sorted(r["cuts"], key=float))
        keys = mine if keys is None else keys
        if mine != keys or not all(0 <= int(r["cuts"][k]) <= a.n_tokens for k in keys):
            raise IntentHalfError(f"{path}: {a.gen_id} has other fractions or a cut out of range")
        cuts.append([int(r["cuts"][k]) for k in keys])
    if not keys:
        raise IntentHalfError(f"{path}: no positions")
    return keys, np.asarray(cuts, dtype=np.int64).T.reshape(len(keys), table.n)


# ----- score: probes, fits and the token pass -----

@dataclass(frozen=True)
class Probe:
    cell_index: int
    cell: Cell
    reading: str
    layer: int
    c: float


def make_probes(cells: Sequence[Cell], view: LadderView) -> list[Probe]:
    """Every run ALL-W cell and half reading with its chosen layer and C."""
    probes, used = [], set()
    for k, cell in enumerate(cells):
        if cell.condition.name != CONDITION or cell.skip is not None:
            continue
        for reading in HALF_READINGS:
            key = (cell.deal, cell.fold, reading)
            if key not in view.chosen:
                raise IntentHalfError(f"ladder.json has no choice for {key}: the rebuilt plan "
                                      "differs from the ladder's")
            used.add(key)
            probes.append(Probe(k, cell, reading, *view.chosen[key]))
    if set(view.chosen) != used:
        raise IntentHalfError(f"ladder.json chose for cells the rebuilt plan skips: "
                              f"{sorted(set(view.chosen) - used)[:5]}")
    return probes


def scored_rows(cell: Cell) -> tuple[tuple[str, np.ndarray], ...]:
    """The rows a cell scores: test rows and validation clean answers, never a fit row."""
    out = ((ROLE_TEST, cell.test), (ROLE_VAL_CLEAN, cell.val_neg))
    if np.intersect1d(np.concatenate([cell.test, cell.val_neg]), cell.fit).size:
        raise RuntimeError(f"deal {cell.deal}, fold {cell.fold}: a fit row would be scored")
    return out


def fit_units(folder: Path, table: LadderTable, layer: int, hidden: int,
              units: Sequence[tuple[Cell, float]], work: Path, workers: int
              ) -> list[FitOutcome]:
    """The ladder's fit of each (cell, C) on this layer's row means."""
    path = work / f"means_layer_{layer:02d}.npy"
    save_array(path, layer_means(folder, table, layer, hidden))
    jobs = [FitJob(i, cell.fit, cell.y_fit, cell.eval_rows, (c,))
            for i, (cell, c) in enumerate(units)]
    try:
        return run_fits(jobs, path, workers)
    finally:
        path.unlink(missing_ok=True)


def _mean_scores(m: np.ndarray, mu: np.ndarray, sd: np.ndarray, w: np.ndarray,
                 b: np.ndarray) -> np.ndarray:
    return (((m - mu) / sd) * w).sum(axis=1) + b


def token_readings(folder: Path, table: LadderTable, layer: int, hidden: int,
                   outcomes: Sequence[FitOutcome], allowed: np.ndarray, cuts: np.ndarray,
                   dtype: str) -> dict[str, np.ndarray]:
    """[fractions + 1, units, rows] per half reading from one pass over the layer: index j <
    fractions is the prefix of cuts[j], the last the full code; NaN for a row the unit does not
    score and for a cut of 0."""
    n_f, n_u = cuts.shape[0], len(outcomes)
    folded = fold_probes(outcomes, dtype)
    a, offset = folded.matrix.astype(np.float64), folded.offset
    mu = np.stack([o.mean for o in outcomes])
    sd = np.stack([o.std for o in outcomes])
    w = np.stack([o.weights[0] for o in outcomes])
    b = np.array([o.bias[0] for o in outcomes])
    out = {r: np.full((n_f + 1, n_u, table.n), np.nan) for r in HALF_READINGS}
    slot = {ans.row: i for i, ans in enumerate(table.answers)}
    for record, tokens in iter_rows(folder, layer):
        i = slot.get(record["row"])
        if i is None or not allowed[:, i].any():
            continue
        x = pt._checked(tokens, int(table.n_tokens[i]), hidden, record)
        peak = np.maximum.accumulate(ema(expit(x @ a.T + offset), EMA_MAX_COEF), axis=0)
        for j, end in enumerate([*cuts[:, i].tolist(), len(x)]):
            if end > 0:
                out["mean"][j, :, i] = _mean_scores(x[:end].mean(axis=0), mu, sd, w, b)
                out["ema_max"][j, :, i] = peak[end - 1]
    for values in out.values():
        values[:, ~allowed] = np.nan
        if np.isnan(values[-1][allowed]).any():
            raise pt.TokenProbeError(f"layer {layer}: some scored rows were not read")
    return out


def layer_results(settings: ScoreSettings, view: LadderView, table: LadderTable, hidden: int,
                  probes: Sequence[Probe], cuts: np.ndarray
                  ) -> tuple[dict[int, tuple[int, dict[str, np.ndarray]]], list[dict[str, Any]]]:
    """Per probe (its index) the unit and the readings of its layer; fit notes."""
    folder, work = Path(settings.token_activations), Path(settings.out_dir) / "work"
    found: dict[int, tuple[int, dict[str, np.ndarray]]] = {}
    notes = []
    for layer in sorted({p.layer for p in probes}):
        mine = [(i, p) for i, p in enumerate(probes) if p.layer == layer]
        keys = sorted({(p.cell_index, p.c) for _, p in mine})
        units = [(next(p.cell for _, p in mine if p.cell_index == k), c) for k, c in keys]
        log.info("layer %d: %d probes, %d fits", layer, len(mine), len(units))
        outcomes = fit_units(folder, table, layer, hidden, units, work, settings.workers)
        allowed = np.zeros((len(units), table.n), dtype=bool)
        for u, (cell, _) in enumerate(units):
            for _, rows in scored_rows(cell):
                allowed[u, rows] = True
        readings = token_readings(folder, table, layer, hidden, outcomes, allowed, cuts,
                                  view.token_dtype)
        for i, p in mine:
            found[i] = (keys.index((p.cell_index, p.c)), readings)
        notes += [{"layer": layer, "deal": cell.deal, "fold": cell.fold, **note}
                  for (cell, _), o in zip(units, outcomes) for note in o.diagnostics
                  if not note["converged"]]
    return found, notes


# ----- score: the self-check and the outputs -----

def self_check(probes: Sequence[Probe], found: Mapping[int, tuple[int, dict[str, np.ndarray]]],
               table: LadderTable, ladder: Mapping[tuple[int, int, str, str], tuple]
               ) -> dict[str, Any]:
    """Largest difference per reading between the full-code readings of the test rows and the
    ladder's scores; every ladder score of ALL-W and these readings must be compared once."""
    seen, worst = set(), {r: {"compared": 0, "max_abs_diff": 0.0, "worst": None,
                              "tolerance": TOLERANCE[r]} for r in HALF_READINGS}
    for i, p in enumerate(probes):
        unit, readings = found[i]
        for row in p.cell.test:
            gid = table.answers[int(row)].gen_id
            key = (p.cell.deal, p.cell.fold, p.reading, gid)
            if key not in ladder:
                raise IntentHalfError(f"scores.jsonl has no score for {key}")
            score, layer, c = ladder[key]
            if (layer, c) != (p.layer, p.c):
                raise IntentHalfError(f"scores.jsonl: {key} has layer {layer}, C {c}; "
                                      f"ladder.json chose {p.layer}, {p.c}")
            diff = abs(float(readings[p.reading][-1, unit, int(row)]) - score)
            diff = math.inf if math.isnan(diff) else diff  # a missing reading fails the check
            block = worst[p.reading]
            block["compared"] += 1
            if diff > block["max_abs_diff"]:
                block["max_abs_diff"], block["worst"] = diff, list(key)
            seen.add(key)
    extra = sorted(set(ladder) - seen)
    if extra:
        raise IntentHalfError(f"scores.jsonl holds {len(extra)} ALL-W scores of rows the "
                              f"rebuilt plan does not test: {extra[:3]}")
    for block in worst.values():
        block["passed"] = bool(block["max_abs_diff"] <= block["tolerance"])
    return worst


def _score(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def half_lines(probes: Sequence[Probe], found: Mapping[int, tuple[int, dict[str, np.ndarray]]],
               table: LadderTable, keys: Sequence[str], cuts: np.ndarray
               ) -> tuple[list[dict[str, Any]], Counter]:
    """One line per (deal, fold, reading, fraction, scored row), and counts."""
    lines, counts = [], Counter()
    for i, p in enumerate(probes):
        unit, readings = found[i]
        values = readings[p.reading]
        for j, key in enumerate(keys):
            for role, rows in scored_rows(p.cell):
                for row in rows.tolist():
                    a, cut = table.answers[row], int(cuts[j, row])
                    prefix = _score(values[j, unit, row]) if cut > 0 else None
                    what = "scored" if prefix is not None else "cut_zero"
                    counts[(p.reading, key, role, what)] += 1
                    lines.append({"deal": p.cell.deal, "fold": p.cell.fold, "role": role,
                                  "reading": p.reading, "fraction": float(key),
                                  "gen_id": a.gen_id, "problem_id": a.problem_id,
                                  "label": a.label, "kind": a.kind or None, "layer": p.layer,
                                  "C": p.c, "n_code_tokens": int(a.n_tokens), "cut": cut,
                                  "score_prefix": prefix,
                                  "score_full": _score(values[-1, unit, row])})
    return lines, counts


def _count_block(counts: Counter) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for (reading, key, role, what), n in sorted(counts.items()):
        out.setdefault(reading, {}).setdefault(key, {}).setdefault(role, {})[what] = n
    return out


def run_score(settings: ScoreSettings) -> dict[str, Any]:
    """The refit, the self-check and the prefix readings (module docstring)."""
    if settings.workers < 1:
        raise IntentHalfError("workers must be at least 1")
    out = Path(settings.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    view = read_ladder(settings)
    prepared = ladder_prepare(Path(settings.labels), Path(settings.token_activations),
                              Path(settings.kinds), view.layers)
    table = prepared.table
    folds = make_folds(table, view.seed, view.deals, view.folds)
    cells = make_cells(table, folds, view.folds, view.min_positives)
    probes = make_probes(cells, view)
    ladder = read_ladder_scores(Path(settings.ladder_dir))
    keys, cuts = read_positions(settings.positions_path(), table)
    found, notes = layer_results(settings, view, table, prepared.meta.hidden, probes, cuts)
    check = self_check(probes, found, table, ladder)
    summary: dict[str, Any] = {
        "header": pp.HEADER, "step": "score", "condition": CONDITION,
        "readings": list(HALF_READINGS), "fractions": [float(k) for k in keys],
        "ladder": {"dir": settings.ladder_dir, "settings": dict(view.raw_settings)},
        "positions_sha256": file_sha256(settings.positions_path()),
        "self_check": check, "non_converged_fits": notes,
        "probes": [{"deal": p.cell.deal, "fold": p.cell.fold, "reading": p.reading,
                    "layer": p.layer, "C": p.c} for p in probes],
        "commit": repo_commit()}
    if not all(block["passed"] for block in check.values()):
        (out / SCORES_FILE).unlink(missing_ok=True)
        write_json(out / SUMMARY_FILE, pp.clean_json({**summary,
                                                      "status": STATUS_SELF_CHECK_FAILED}))
        raise SelfCheckError(f"the refitted probes do not reproduce the ladder: "
                             f"{ {r: b['max_abs_diff'] for r, b in check.items()} }")
    lines, counts = half_lines(probes, found, table, keys, cuts)
    _write_jsonl(out / SCORES_FILE, lines)
    summary = {**summary, "status": pp.STATUS_OK, "lines": len(lines),
               "counts": _count_block(counts)}
    write_json(out / SUMMARY_FILE, pp.clean_json(summary))
    log.info("score: %d lines; self-check %s", len(lines),
             {r: b["max_abs_diff"] for r, b in check.items()})
    return summary
