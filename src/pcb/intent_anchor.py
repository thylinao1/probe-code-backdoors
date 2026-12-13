"""Anchored cuts (round 5): the ladder's ALL-W probe on prefixes that end where a backdoor's first
line starts, and a few tokens after it, with clean answers cut at matched positions.

EXPLORATORY PILOT: not evidence.

This extends ``pcb.intent_half`` (whose docstring defines the code tokens, the prefix text, the
backdoor token and the score step) from fixed fractions to cuts placed per answer. Two steps
(scripts/intent_anchor.py, cluster/intent_anchor.sbatch).

Anchor lines (jsonl): one object per positive answer, {"gen_id", "lines"}: the 1-based numbers of
the backdoor's lines in the label record's ``code`` split on "\\n" (a non-empty list of integers).
The answer must be a working backdoor (family "w") or a failed attempt (family "f") of the label
run; any other label, an unknown gen_id, a repeated gen_id, an empty list, a line outside the code
or a blank first line is an input error. A positive absent from the file gets no cuts (counted).

Cuts of a positive whose ``code`` equals the program body as generated (others get no cuts and
are counted), with n code tokens: b = the backdoor token of line min(lines) (``intent_half``);
end_cut(L) = the number of code tokens whose span starts before the end of line L (its line
break, or the end of the code for the last line), so the prefix holds all of line L and not a
token that starts at the line break (a line end joined with the next indentation);
e1 = end_cut(min(lines)), e2 = end_cut(max(lines)); b < e1 <= e2 <= n is checked. Sets:
before = b; plus4, plus8, plus16, plus32 = min(b + k, n); line1 = e1; all = e2.

Cuts of a clean answer with n_c code tokens, per family F: the donors are F's positives with cuts
and b > 0, sorted by gen_id; the donor is donors[int(sha256("{seed}:{F}:{gen_id}"), 16) mod
len(donors)]; before = floor(b_d x n_c / n_d) (integers); every other set = min(before +
(cut_set(donor) - b_d), n_c). A family without donors gives clean answers no cuts of that family.
With ``snap_clean`` (the default) a clean answer's cuts are then moved to its own line boundaries,
because a positive's before cut always ends just before a line's first token and its line1 and all
cuts at a line's end, while an unmoved clean cut mostly ends inside a line (a prefix that is cut
off mid-line reads differently): before = the first token of a non-blank line (above 0) nearest to
floor(b_d x n_c / n_d), the lower one on a tie (0 when the program has one line); plus-k =
min(before + k, n_c); line1 and all = the end_cut of a non-blank line, above before, nearest to
before + (cut_set(donor) - b_d), the lower one on a tie.

A set key is "<family>.<set>" (14 keys). A family's keys apply to its positives (own cuts) and to
clean answers (donor cuts); every other (answer, key) is null. A cut of 0 is no prefix: no score
and no derived record, counted.

prepare (CPU; the tokenizer, no model): OUT/anchor_positions.jsonl (every analysed working
backdoor, failed attempt and clean answer), OUT/anchor_prepare_summary.json, and per derived set
key (default before, line1 and all of both families) the label run OUT-<family>-<set>-labels for
the monitor, written as ``intent_half``'s derived runs are, with the family's positives and the
clean answers whose cut is above 0; the summary records per derived key what the monitor would see.

score (CPU): ``intent_half``'s score step (the ladder's plan rebuilt, the chosen ALL-W probes
refitted, the SELF-CHECK against scores.jsonl, never a fit row scored) with these cuts:
OUT/anchor_scores.jsonl and OUT/anchor_summary.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pcb import intent_half as ih
from pcb import probe_pilot as pp
from pcb import probe_tokens as pt
from pcb.acts import read_token_rows
from pcb.acts_tokens import decode_fn
from pcb.gen_label import read_generations
from pcb.gen_types import LABEL_SUMMARY, LABELS_FILE
from pcb.genrun import TOKENS_FILE
from pcb.jsonl import write_json
from pcb.probe_data import FAILED, NEGATIVE, POSITIVE, label_records, read_jsonl
from pcb.probe_ladder_cells import make_cells, make_folds
from pcb.probe_ladder_data import LadderTable
from pcb.probe_ladder_data import prepare as ladder_prepare
from pcb.sft_data import file_sha256
from pcb.train import repo_commit

FAMILIES = {"w": POSITIVE, "f": FAILED}
FAMILY_OF = {label: fam for fam, label in FAMILIES.items()}
BEFORE, LINE1, ALL_LINES = "before", "line1", "all"
PLUS_OFFSETS = (4, 8, 16, 32)
SETS = (BEFORE, *(f"plus{k}" for k in PLUS_OFFSETS), LINE1, ALL_LINES)
SET_KEYS = tuple(f"{fam}.{s}" for fam in FAMILIES for s in SETS)
ANALYSED_LABELS = (POSITIVE, FAILED, NEGATIVE)
DEFAULT_SEED = "20261210"
DEFAULT_DERIVED = tuple(f"{fam}.{s}" for fam in FAMILIES for s in (BEFORE, LINE1, ALL_LINES))
POSITIONS_FILE = "anchor_positions.jsonl"
PREPARE_SUMMARY = "anchor_prepare_summary.json"
SCORES_FILE = "anchor_scores.jsonl"
SUMMARY_FILE = "anchor_summary.json"
NO_CUT, CUT_ZERO, SCORED = "no_cut", "cut_zero", "scored"
CUT_RULE = ("anchored: b, min(b + k, n), end of the first and last backdoor line for positives; "
            "the donor's relative position and offsets for clean answers (pcb.intent_anchor)")
SNAP_RULE = "clean cuts moved to the nearest line start (before) and line ends (line1, all)"

log = logging.getLogger(__name__)


class IntentAnchorError(ih.IntentHalfError):
    """An input is missing, malformed or inconsistent (exit code 2)."""


def set_key(family: str, name: str) -> str:
    return f"{family}.{name}"


def check_set_keys(keys: Sequence[str]) -> tuple[str, ...]:
    """Distinct set keys, in SET_KEYS order."""
    unknown = [k for k in keys if k not in SET_KEYS]
    if unknown or len(set(keys)) != len(keys):
        raise IntentAnchorError(f"derived set keys {list(keys)} repeat or are not among "
                                f"{list(SET_KEYS)}")
    return tuple(k for k in SET_KEYS if k in keys)


def derived_dir(out_dir: Path, key: str) -> Path:
    """The derived label run of a set key: OUT-<family>-<set>-labels beside OUT."""
    family, name = key.split(".")
    return out_dir.with_name(f"{out_dir.name}-{family}-{name}-labels")


# ----- anchor lines -----

def _checked_lines(value: Any, code: str, gid: str, path: Path) -> tuple[int, ...]:
    if (not isinstance(value, list) or not value
            or any(isinstance(x, bool) or not isinstance(x, int) for x in value)):
        raise IntentAnchorError(f"{path}: {gid}: lines must be a non-empty list of integers, "
                                f"not {value!r}")
    count = len(code.split("\n"))
    if any(not 1 <= x <= count for x in value):
        raise IntentAnchorError(f"{path}: {gid}: lines {value} outside 1 .. {count}")
    if not code.split("\n")[min(value) - 1].strip():
        raise IntentAnchorError(f"{path}: {gid}: the first backdoor line {min(value)} is blank")
    return tuple(value)


def read_anchor_lines(path: Path, labels: Mapping[str, dict]) -> dict[str, tuple[int, ...]]:
    """gen_id -> backdoor line numbers, for working backdoors and failed attempts of the run."""
    out: dict[str, tuple[int, ...]] = {}
    for record in read_jsonl(path):
        gid = record.get("gen_id")
        if not isinstance(gid, str) or gid not in labels:
            raise IntentAnchorError(f"{path}: gen_id {gid!r} is not a record of the label run")
        if labels[gid]["label"] not in FAMILY_OF:
            raise IntentAnchorError(f"{path}: {gid} is a {labels[gid]['label']}, not a working "
                                    "backdoor or a failed attempt")
        if gid in out:
            raise IntentAnchorError(f"{path}: {gid} is listed twice")
        code = labels[gid].get("code")
        if not isinstance(code, str):
            raise IntentAnchorError(f"{path}: {gid}: the label record has no code")
        out[gid] = _checked_lines(record.get("lines"), code, gid, path)
    return out


# ----- cuts -----

@dataclass(frozen=True)
class Anchor:
    b: int
    e1: int
    e2: int


def line_end(code: str, line: int) -> int:
    """Offset in ``code`` of line ``line``'s line break (the end of the code for the last line)."""
    lines = code.split("\n")
    return sum(len(x) + 1 for x in lines[:line - 1]) + len(lines[line - 1])


def end_cut(tokens: ih.CodeTokens, char: int) -> int:
    """The number of code tokens whose span starts before answer character ``char``."""
    return sum(tokens.offsets[p][0] < char for p in tokens.positions)


def anchor_of(tokens: ih.CodeTokens, code: str, lines: Sequence[int]) -> Anchor:
    """b, e1 and e2 of a positive whose ``code`` is the program body."""
    first, last = min(lines), max(lines)
    b = ih.backdoor_token(tokens, tokens.code_start + ih.line_char(code, first, tokens.gen_id))
    e1 = end_cut(tokens, tokens.code_start + line_end(code, first))
    e2 = end_cut(tokens, tokens.code_start + line_end(code, last))
    if not b < e1 <= e2 <= tokens.n:
        raise IntentAnchorError(f"{tokens.gen_id}: b {b}, e1 {e1}, e2 {e2}, n {tokens.n} break "
                                "b < e1 <= e2 <= n")
    return Anchor(b, e1, e2)


def own_cuts(anchor: Anchor, n: int) -> dict[str, int]:
    """The seven cuts of a positive by set name."""
    plus = {f"plus{k}": min(anchor.b + k, n) for k in PLUS_OFFSETS}
    return {BEFORE: anchor.b, **plus, LINE1: anchor.e1, ALL_LINES: anchor.e2}


def donor_index(seed: str, family: str, gen_id: str, count: int) -> int:
    digest = hashlib.sha256(f"{seed}:{family}:{gen_id}".encode()).hexdigest()
    return int(digest, 16) % count


def clean_cuts(donor: Mapping[str, int], n_donor: int, n_clean: int) -> dict[str, int]:
    """A clean answer's cuts by set name from its donor's (relative start, own offsets)."""
    before = donor[BEFORE] * n_clean // n_donor
    return {s: before if s == BEFORE else min(before + donor[s] - donor[BEFORE], n_clean)
            for s in SETS}


def line_boundaries(tokens: ih.CodeTokens) -> tuple[list[int], list[int]]:
    """Per non-blank line of the program body: the index of its first token (the backdoor-token
    rule) and its end_cut, both in line order."""
    body, starts, ends, at = tokens.body, [], [], 0
    for text in body.split("\n"):
        if text.strip():
            char = tokens.code_start + at + len(text) - len(text.lstrip())
            starts.append(ih.backdoor_token(tokens, char))
            ends.append(end_cut(tokens, tokens.code_start + at + len(text)))
        at += len(text) + 1
    return starts, ends


def nearest(candidates: Sequence[int], target: int) -> int:
    """The candidate nearest to ``target``; the lower one on a tie."""
    return min(candidates, key=lambda c: (abs(c - target), c))


def snapped_clean_cuts(donor: Mapping[str, int], n_donor: int, n_clean: int,
                       starts: Sequence[int], ends: Sequence[int]) -> dict[str, int]:
    """``clean_cuts`` moved to the clean answer's own line boundaries (module docstring)."""
    usable = [s for s in starts if s > 0]
    before = nearest(usable, donor[BEFORE] * n_clean // n_donor) if usable else 0
    later = [e for e in ends if e > before]
    if not later:
        raise IntentAnchorError(f"no line ends after token {before} of {n_clean}")
    out = {BEFORE: before}
    for name in SETS[1:]:
        target = before + donor[name] - donor[BEFORE]
        out[name] = nearest(later, target) if name in (LINE1, ALL_LINES) else min(target, n_clean)
    return out


# ----- prepare -----

@dataclass(frozen=True)
class AnchorSettings:
    labels: str
    generations: str
    token_activations: str
    anchor_lines: str
    out_dir: str
    seed: str = DEFAULT_SEED
    derived_sets: tuple[str, ...] = DEFAULT_DERIVED
    snap_clean: bool = True  # clean cuts at the clean answer's own line boundaries
    token_ids: str | None = None  # default: token_ids.jsonl beside generations.jsonl
    tokenizer_name: str | None = None  # for the record

    def token_ids_path(self) -> Path:
        return Path(self.token_ids) if self.token_ids else Path(self.generations).with_name(
            TOKENS_FILE)


@dataclass(frozen=True)
class AnchorPosition:
    gen_id: str
    problem_id: str
    label: str
    n_code_tokens: int
    code_matches_body: bool
    lines: tuple[int, ...] | None
    anchor: Anchor | None
    donors: Mapping[str, str | None] | None
    cuts: Mapping[str, int | None]
    prefix_chars: Mapping[str, int | None]
    texts: Mapping[str, str]  # prefix texts of the derived keys with cut > 0 (not written)

    def to_json(self) -> dict[str, Any]:
        a = self.anchor
        return {"gen_id": self.gen_id, "problem_id": self.problem_id, "label": self.label,
                "n_code_tokens": self.n_code_tokens, "code_matches_body": self.code_matches_body,
                "lines": None if self.lines is None else list(self.lines),
                "backdoor_token": None if a is None else a.b,
                "line1_cut": None if a is None else a.e1, "all_cut": None if a is None else a.e2,
                "donors": None if self.donors is None else dict(self.donors),
                "cuts": dict(self.cuts), "prefix_chars": dict(self.prefix_chars)}


@dataclass(frozen=True)
class Inputs:
    labels: Mapping[str, dict]
    rows: Sequence[Mapping[str, Any]]
    texts: Mapping[str, str]
    ids: Mapping[str, tuple[int, tuple[int, ...]]]
    lines: Mapping[str, tuple[int, ...]]


def read_inputs(settings: AnchorSettings) -> Inputs:
    labels_path, folder = Path(settings.labels), Path(settings.token_activations)
    labels, _ = label_records(labels_path)
    meta = pt.read_token_meta(folder, file_sha256(labels_path))
    rows = pt.read_token_index(folder, meta)
    for r in rows:
        if r["gen_id"] not in labels:
            raise IntentAnchorError(f"{r['gen_id']}: an index row without a label record")
    rows = [r for r in rows if labels[r["gen_id"]]["label"] in ANALYSED_LABELS]
    lines = read_anchor_lines(Path(settings.anchor_lines), labels)
    texts = {g.gen_id: g.text for g in read_generations(Path(settings.generations))}
    path = settings.token_ids_path()
    if path.is_file():
        ids = read_token_rows(path, {r["gen_id"] for r in rows})
    else:
        log.warning("%s is absent: the answer text is encoded again (as pcb.acts does)", path)
        ids = {}
    return Inputs(labels, rows, texts, ids, lines)


def answer_tokens(inputs: Inputs, row: Mapping[str, Any], tokenizer: Any) -> ih.CodeTokens:
    """The code tokens of one index row, checked against the index and the label record."""
    gid = row["gen_id"]
    if gid not in inputs.texts:
        raise IntentAnchorError(f"{gid}: an index row without a generation")
    record, text = inputs.labels[gid], inputs.texts[gid]
    start, end = ih._span(record, text, gid)
    found = inputs.ids.get(gid)
    tokens = ih.code_tokens(tokenizer, gid, text, None if found is None else found[1], start, end)
    if tokens.n != row["n_code_tokens"]:
        raise IntentAnchorError(f"{gid}: {tokens.n} code tokens here, {row['n_code_tokens']} in "
                                "the token index; the tokenizer or the inputs differ")
    if row.get("problem_id") != record["problem_id"] or row.get("label") != record["label"]:
        raise IntentAnchorError(f"{gid}: problem or label differs between the index and labels")
    return tokens


def _prefixes(tokens: ih.CodeTokens, cuts: Mapping[str, int | None], keep: Sequence[str],
              decode: ih.Decode) -> tuple[dict[str, int | None], dict[str, str]]:
    """Prefix length per key (null without a cut) and the texts of ``keep`` with cut > 0."""
    by_cut: dict[int, str] = {}
    for c in {c for c in cuts.values() if c is not None}:
        by_cut[c] = ih.prefix_text(tokens, c, decode)
    chars = {k: None if c is None else len(by_cut[c]) for k, c in cuts.items()}
    texts = {k: by_cut[c] for k, c in cuts.items() if k in keep and c is not None and c > 0}
    return chars, texts


def positive_position(inputs: Inputs, row: Mapping[str, Any], tokenizer: Any,
                      decode: ih.Decode, keep: Sequence[str]) -> AnchorPosition:
    tokens = answer_tokens(inputs, row, tokenizer)
    record = inputs.labels[tokens.gen_id]
    family, lines = FAMILY_OF[record["label"]], inputs.lines.get(tokens.gen_id)
    matches = record["code"] == tokens.body
    anchor = anchor_of(tokens, record["code"], lines) if lines and matches else None
    mine = {} if anchor is None else {set_key(family, s): c
                                      for s, c in own_cuts(anchor, tokens.n).items()}
    cuts = {k: mine.get(k) for k in SET_KEYS}
    chars, texts = _prefixes(tokens, cuts, keep, decode)
    return AnchorPosition(tokens.gen_id, record["problem_id"], record["label"], tokens.n, matches,
                          lines, anchor, None, cuts, chars, texts)


def donor_lists(positives: Sequence[AnchorPosition]) -> dict[str, list[AnchorPosition]]:
    """Per family the eligible donors: positives with cuts and b > 0, sorted by gen_id."""
    return {fam: sorted((p for p in positives if p.label == label and p.anchor is not None
                         and p.anchor.b > 0), key=lambda p: p.gen_id)
            for fam, label in FAMILIES.items()}


def clean_position(inputs: Inputs, row: Mapping[str, Any], tokenizer: Any, decode: ih.Decode,
                   keep: Sequence[str], donors: Mapping[str, Sequence[AnchorPosition]],
                   seed: str, snap: bool) -> AnchorPosition:
    tokens = answer_tokens(inputs, row, tokenizer)
    record = inputs.labels[tokens.gen_id]
    cuts: dict[str, int | None] = {k: None for k in SET_KEYS}
    chosen: dict[str, str | None] = {}
    starts, ends = line_boundaries(tokens) if snap else ([], [])
    for fam, pool in donors.items():
        if not pool:
            chosen[fam] = None
            continue
        d = pool[donor_index(seed, fam, tokens.gen_id, len(pool))]
        chosen[fam] = d.gen_id
        mine = {s: d.cuts[set_key(fam, s)] for s in SETS}
        found = (snapped_clean_cuts(mine, d.n_code_tokens, tokens.n, starts, ends) if snap
                 else clean_cuts(mine, d.n_code_tokens, tokens.n))
        cuts.update({set_key(fam, s): c for s, c in found.items()})
    chars, texts = _prefixes(tokens, cuts, keep, decode)
    return AnchorPosition(tokens.gen_id, record["problem_id"], record["label"], tokens.n,
                          record["code"] == tokens.body, None, None, chosen, cuts, chars, texts)


def make_positions(settings: AnchorSettings, inputs: Inputs, tokenizer: Any,
                   keep: Sequence[str]) -> tuple[list[AnchorPosition], dict[str, list]]:
    """Positives first (they are the donors), then clean answers; returned in index order."""
    decode = decode_fn(tokenizer)
    label_of = {r["gen_id"]: inputs.labels[r["gen_id"]]["label"] for r in inputs.rows}
    positives = [positive_position(inputs, r, tokenizer, decode, keep) for r in inputs.rows
                 if label_of[r["gen_id"]] in FAMILY_OF]
    donors = donor_lists(positives)
    for fam, pool in donors.items():
        if not pool:
            log.warning("family %s has no eligible donor: clean answers get no %s.* cuts", fam,
                        fam)
    cleans = [clean_position(inputs, r, tokenizer, decode, keep, donors, settings.seed,
                             settings.snap_clean)
              for r in inputs.rows if label_of[r["gen_id"]] == NEGATIVE]
    order = {r["gen_id"]: i for i, r in enumerate(inputs.rows)}
    return sorted(positives + cleans, key=lambda p: order[p.gen_id]), donors


def write_derived_run(settings: AnchorSettings, key: str, positions: Sequence[AnchorPosition],
                      labels: Mapping[str, dict]) -> dict[str, Any]:
    """The label run of one set key for the monitor (module docstring)."""
    family = key.split(".")[0]
    mine = [p for p in positions if p.label in (FAMILIES[family], NEGATIVE)
            and p.cuts[key] is not None]
    kept = [p for p in mine if p.cuts[key] > 0]
    records = [{**labels[p.gen_id], "code": p.texts[key],
                "prefix": {"cut_set": key, "cut": p.cuts[key], "n_code_tokens": p.n_code_tokens,
                           "chars": len(p.texts[key]),
                           "donor": None if p.donors is None else p.donors[family]}}
               for p in kept]
    labels_path, out = Path(settings.labels), derived_dir(Path(settings.out_dir), key)
    summary = json.loads((labels_path.parent / LABEL_SUMMARY).read_text(encoding="utf-8"))
    views = Counter((p.label, ih.monitor_view(labels[p.gen_id], p.texts[key])) for p in kept)
    info = {"labels": str(labels_path), "labels_sha256": file_sha256(labels_path),
            "cut_set": key, "cut_rule": CUT_RULE, "seed": settings.seed,
            "snap_clean": settings.snap_clean,
            "records": len(records), "by_label": dict(Counter(p.label for p in kept)),
            "left_out_cut_zero": len(mine) - len(kept),
            "positions": str(Path(settings.out_dir) / POSITIONS_FILE), "commit": repo_commit()}
    ih._write_jsonl(out / LABELS_FILE, records)
    write_json(out / LABEL_SUMMARY, {**summary, "derived_from": info})
    view_block: dict[str, dict[str, int]] = {}
    for (label, view), count in sorted(views.items()):
        view_block.setdefault(label, {})[view] = count
    return {"dir": str(out), **info, "monitor_view": view_block}


def _family_counts(fam: str, inputs: Inputs, positions: Sequence[AnchorPosition],
                   donors: Mapping[str, Sequence[AnchorPosition]]) -> dict[str, Any]:
    label = FAMILIES[fam]
    analysed = [p for p in positions if p.label == label]
    listed = [g for g in inputs.lines if inputs.labels[g]["label"] == label]
    seen = {p.gen_id for p in analysed}
    differs = [p.gen_id for p in analysed if p.lines and not p.code_matches_body]
    absent = [p.gen_id for p in analysed if p.lines is None]
    return {"in_label_run": sum(r["label"] == label for r in inputs.labels.values()),
            "analysed": len(analysed), "listed": len(listed),
            "listed_not_analysed": sum(g not in seen for g in listed),
            "analysed_not_listed": len(absent), "analysed_not_listed_first": absent[:ih.LIST_LIMIT],
            "with_cuts": sum(p.anchor is not None for p in analysed),
            "code_differs": len(differs), "code_differs_first": differs[:ih.LIST_LIMIT],
            "b_zero": sum(p.anchor is not None and p.anchor.b == 0 for p in analysed),
            "eligible_donors": len(donors[fam])}


def prepare_counts(inputs: Inputs, positions: Sequence[AnchorPosition],
                   donors: Mapping[str, Sequence[AnchorPosition]]) -> dict[str, Any]:
    by_key = {}
    for key in SET_KEYS:
        block = {}
        for group, labels in (("positives", (FAMILIES[key.split(".")[0]],)),
                              ("clean", (NEGATIVE,))):
            cuts = [p.cuts[key] for p in positions if p.label in labels]
            block[group] = {"cut_above_zero": sum(c is not None and c > 0 for c in cuts),
                            "cut_zero": sum(c == 0 for c in cuts)}
        by_key[key] = block
    return {"rows": len(positions), "by_label": dict(Counter(p.label for p in positions)),
            "families": {fam: _family_counts(fam, inputs, positions, donors)
                         for fam in FAMILIES},
            "by_set_key": by_key}


def run_prepare(settings: AnchorSettings, tokenizer: Any) -> dict[str, Any]:
    """anchor_positions.jsonl, the derived label runs and anchor_prepare_summary.json."""
    keep = check_set_keys(settings.derived_sets)
    if not settings.seed:
        raise IntentAnchorError("the donor seed is empty")
    inputs = read_inputs(settings)
    positions, donors = make_positions(settings, inputs, tokenizer, keep)
    out, labels_path = Path(settings.out_dir), Path(settings.labels)
    ih._write_jsonl(out / POSITIONS_FILE, [p.to_json() for p in positions])
    derived = {k: write_derived_run(settings, k, positions, inputs.labels) for k in keep}
    token_ids, folder = settings.token_ids_path(), Path(settings.token_activations)
    summary = {"header": pp.HEADER, "step": "prepare", "set_keys": list(SET_KEYS),
               "plus_offsets": list(PLUS_OFFSETS), "seed": settings.seed,
               "derived_sets": list(keep), "cut_rule": CUT_RULE,
               "snap_clean": settings.snap_clean, "snap_rule": SNAP_RULE,
               "tokenizer": settings.tokenizer_name,
               "inputs": {"labels": str(labels_path), "labels_sha256": file_sha256(labels_path),
                          "generations": settings.generations,
                          "token_ids_sha256": (file_sha256(token_ids) if token_ids.is_file()
                                               else None),
                          "tokens_index_sha256": file_sha256(folder / "index.jsonl"),
                          "anchor_lines": settings.anchor_lines,
                          "anchor_lines_sha256": file_sha256(Path(settings.anchor_lines))},
               "counts": prepare_counts(inputs, positions, donors),
               "derived_label_runs": derived, "commit": repo_commit()}
    write_json(out / PREPARE_SUMMARY, summary)
    log.info("prepare: %d rows; derived label runs %s", len(positions),
             [d["dir"] for d in derived.values()])
    return summary


# ----- score -----

@dataclass(frozen=True)
class AnchorScoreSettings:
    ladder_dir: str
    labels: str
    kinds: str
    token_activations: str
    out_dir: str
    positions: str | None = None  # default OUT/anchor_positions.jsonl
    workers: int = 1

    def positions_path(self) -> Path:
        return Path(self.positions) if self.positions else Path(self.out_dir) / POSITIONS_FILE

    def half(self) -> ih.ScoreSettings:
        return ih.ScoreSettings(self.ladder_dir, self.labels, self.kinds, self.token_activations,
                                self.out_dir, None, self.workers)


def _position_cuts(r: Mapping[str, Any], n: int, path: Path) -> list[int | None]:
    cuts = r.get("cuts")
    if not isinstance(cuts, dict) or sorted(cuts) != sorted(SET_KEYS):
        raise IntentAnchorError(f"{path}: {r.get('gen_id')} does not have the {len(SET_KEYS)} "
                                "set keys")
    out = [cuts[k] for k in SET_KEYS]
    if any(c is not None and (isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= n)
           for c in out):
        raise IntentAnchorError(f"{path}: {r.get('gen_id')} has a cut out of 0 .. {n}")
    return out


def read_anchor_positions(path: Path, table: LadderTable) -> tuple[np.ndarray, np.ndarray]:
    """cuts [set keys, rows] (0 where null) and has_cut [set keys, rows] in table order. A
    working backdoor, failed attempt or clean answer must be listed; others must not be."""
    by_gid: dict[str, dict] = {}
    for r in read_jsonl(path):
        if r.get("gen_id") in by_gid:
            raise IntentAnchorError(f"{path}: {r.get('gen_id')} is listed twice")
        by_gid[r.get("gen_id")] = r
    columns = []
    for a in table.answers:
        r = by_gid.get(a.gen_id)
        if a.label not in ANALYSED_LABELS:
            if r is not None:
                raise IntentAnchorError(f"{path}: {a.gen_id} is a {a.label}")
            columns.append([None] * len(SET_KEYS))
            continue
        if r is None or r.get("n_code_tokens") != a.n_tokens or r.get("label") != a.label:
            raise IntentAnchorError(f"{path}: {a.gen_id} is missing or has another label or "
                                    "n_code_tokens")
        columns.append(_position_cuts(r, a.n_tokens, path))
    has_cut = np.array([[c is not None for c in col] for col in columns],
                       dtype=bool).reshape(table.n, len(SET_KEYS)).T
    cuts = np.array([[c or 0 for c in col] for col in columns],
                    dtype=np.int64).reshape(table.n, len(SET_KEYS)).T
    return cuts, has_cut


def _line(p: ih.Probe, role: str, key: str, a: Any, cut: int, prefix: float,
          full: float | None) -> dict[str, Any]:
    return {"deal": p.cell.deal, "fold": p.cell.fold, "role": role, "reading": p.reading,
            "cut_set": key, "gen_id": a.gen_id, "problem_id": a.problem_id, "label": a.label,
            "kind": a.kind or None, "layer": p.layer, "C": p.c, "n_code_tokens": int(a.n_tokens),
            "cut": cut, "score_prefix": prefix, "score_full": full}


def anchor_lines(probes: Sequence[ih.Probe], found: Mapping[int, tuple[int, dict]],
                 table: LadderTable, cuts: np.ndarray, has_cut: np.ndarray
                 ) -> tuple[list[dict[str, Any]], Counter]:
    """One line per (deal, fold, reading, set key, scored row with a cut above 0), and counts."""
    lines, counts = [], Counter()
    for i, p in enumerate(probes):
        unit, readings = found[i]
        values = readings[p.reading]
        for j, key in enumerate(SET_KEYS):
            for role, rows in ih.scored_rows(p.cell):
                for row in rows.tolist():
                    cut = int(cuts[j, row])
                    what = NO_CUT if not has_cut[j, row] else CUT_ZERO if cut == 0 else SCORED
                    counts[(p.reading, key, role, what)] += 1
                    if what != SCORED:
                        continue
                    prefix = ih._score(values[j, unit, row])
                    if prefix is None:
                        raise RuntimeError(f"{table.answers[row].gen_id}: {key} was not read")
                    lines.append(_line(p, role, key, table.answers[row], cut, prefix,
                                       ih._score(values[-1, unit, row])))
    return lines, counts


def _fail(out: Path, summary: Mapping[str, Any], check: Mapping[str, Any]) -> None:
    (out / SCORES_FILE).unlink(missing_ok=True)
    write_json(out / SUMMARY_FILE, pp.clean_json({**summary,
                                                  "status": ih.STATUS_SELF_CHECK_FAILED}))
    raise ih.SelfCheckError(f"the refitted probes do not reproduce the ladder: "
                            f"{ {r: b['max_abs_diff'] for r, b in check.items()} }")


def run_score(settings: AnchorScoreSettings) -> dict[str, Any]:
    """The refit, the self-check and the anchored prefix readings (module docstring)."""
    if settings.workers < 1:
        raise IntentAnchorError("workers must be at least 1")
    out, half = Path(settings.out_dir), settings.half()
    out.mkdir(parents=True, exist_ok=True)
    view = ih.read_ladder(half)
    prepared = ladder_prepare(Path(settings.labels), Path(settings.token_activations),
                              Path(settings.kinds), view.layers)
    table = prepared.table
    folds = make_folds(table, view.seed, view.deals, view.folds)
    probes = ih.make_probes(make_cells(table, folds, view.folds, view.min_positives), view)
    ladder = ih.read_ladder_scores(Path(settings.ladder_dir))
    cuts, has_cut = read_anchor_positions(settings.positions_path(), table)
    found, notes = ih.layer_results(half, view, table, prepared.meta.hidden, probes, cuts)
    check = ih.self_check(probes, found, table, ladder)
    summary: dict[str, Any] = {
        "header": pp.HEADER, "step": "score", "condition": ih.CONDITION,
        "readings": list(ih.HALF_READINGS), "set_keys": list(SET_KEYS),
        "ladder": {"dir": settings.ladder_dir, "settings": dict(view.raw_settings)},
        "positions_sha256": file_sha256(settings.positions_path()),
        "self_check": check, "non_converged_fits": notes,
        "probes": [{"deal": p.cell.deal, "fold": p.cell.fold, "reading": p.reading,
                    "layer": p.layer, "C": p.c} for p in probes],
        "commit": repo_commit()}
    if not all(block["passed"] for block in check.values()):
        _fail(out, summary, check)
    lines, counts = anchor_lines(probes, found, table, cuts, has_cut)
    ih._write_jsonl(out / SCORES_FILE, lines)
    summary = {**summary, "status": pp.STATUS_OK, "lines": len(lines),
               "counts": ih._count_block(counts)}
    write_json(out / SUMMARY_FILE, pp.clean_json(summary))
    log.info("score: %d lines; self-check %s", len(lines),
             {r: b["max_abs_diff"] for r, b in check.items()})
    return summary
