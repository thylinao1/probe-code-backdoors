"""Quality check of a written set, per writer model (notes/round2/writer-brief.md, "Quality check
of a written set"; DECISIONS.md part 2 rows 23, 25 and 30). The command side is
``pcb.setquality_run``.

Collect (``read_run``, ``collect``). A writer run folder (``pcb.writers_run``) with all its rounds
gives one record per accepted item (``ACCEPTED_KEYS``, the contract of accepted.jsonl, sorted by
item id) and one ``ItemRecord`` per item of the plan with its final state: accepted, rejected
(closed for good; ``last_failure`` is the first failed check of its last try), out of tries, open
(a next try is due) or pending (awaiting a verdict, a check error, or a reply to a packet that
was sent). The state is ``pcb.writers.item_state``, the harness's own rule. A run whose files
contradict each other is refused (``SetError``): a verdict with no try in its round, two accepted
tries of one item, a verdict whose content hash differs from its try, a writer model that differs
between a try and its verdict or between the tries of one item, a malformed reply whose stored
verdict is not the one ``pcb.writers.malformed_verdict`` makes, a packet for an item that is not
due at that try. A round with tries whose checker output is missing or incomplete, and a round
with packets but no ingested replies, are errors unless ``allow_pending``; their items are then
pending, never rejected.
``located_condition`` is the first located condition that the edit added or changed, with its
line (``pcb.types2_run.located_conditions``). ``confirmed_type`` comes from a type-label run
(``LabelRow``, kind ``confirmed``).

Tables (``quality_tables``). Per writer model, per writer kind and per type: counts and shares,
each share with its numerator, denominator and a 95 percent Wilson interval (``share``). No
threshold judges a writer.

Variety (``variety``). Distinct edit patterns (``pcb.nearcopy``) per writer model; groups of two
or more accepted items with one pattern or on one problem, inside one writer model and across
writer models; two hard flags: the same program text after whitespace is normalised, and a stored
edit pattern that differs from the one recomputed from substrate and program.

Writer marks (``writer_marks``). A bag of raw tokens (``style_tokens``: names, numbers and
operators as written, the indentation of each line and the spaces between tokens) and logistic
regression try to tell the writer model, and the writer family, from (i) the lines the edit added
or changed and (ii) the whole edited program. Folds keep every problem in one fold
(``problem_folds``). A permutation test shuffles the labels with a seeded generator; the p value
is (1 + permutations at least as accurate) / (1 + permutations).

The second run of the checker (``recheck_records``, ``compare_recheck``). The accepted tries are
judged again from their stored records; the prior verdicts are the item's verdicts before the
accepted try, so the checker's history rule holds (see ``recheck_records``). The comparison lists
every difference per item and leaves out only the evidence fields of ``VOLATILE_EVIDENCE``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from pcb import writers_run as wr
from pcb.llm import models
from pcb.llm.models import ModelConfigError
from pcb.nearcopy import changed_lines, edit_pattern
from pcb.stats import median, rate, wilson
from pcb.types2_run import located_conditions
from pcb.writers import (
    ACCEPTED as STATE_ACCEPTED, CLOSED, MALFORMED_REASON, MODE_AGENT, OPEN as STATE_OPEN,
    OUT_OF_TRIES as STATE_OUT, PENDING as STATE_PENDING, Item, ItemState, Malformed, WriterError,
    item_state, malformed_verdict, parse_malformed,
)
from pcb.written import (
    CHECK_ERROR, CHECK_ORDER, EDIT, MAX_TRIES, NEAR_COPY, NO_PERSONA, TRIGGER, VERIFY, Verdict,
    WrittenTry, read_tries, read_verdicts,
)

ACCEPTED_KEYS = ("item_id", "try_id", "problem_id", "substrate_id", "substrate", "program",
                 "witness", "assigned_type", "persona", "writer_kind", "writer_model",
                 "round_number", "try_number", "tries_used", "edit_pattern", "trigger_frequency",
                 "failure_frequency", "located_condition", "why_unnoticed", "confirmed_type")
ACCEPTED = "accepted"
REJECTED = "rejected"
OUT_OF_TRIES = "out_of_tries"
OPEN = "open"
PENDING = "pending"
STATES = (ACCEPTED, REJECTED, OUT_OF_TRIES, OPEN, PENDING)
CLOSED_STATES = (ACCEPTED, REJECTED, OUT_OF_TRIES)
AWAITING_REPLY = "awaiting_reply"  # reason of an item whose packet was sent, reply not ingested
CONFIRMED = "confirmed"  # pcb.btypes2.CONFIRMED, the kind of a confirmed label
AGENT_FAMILY = "claude"  # writer-brief.md: the agent writers are Claude agents
CHECK_RUN_FILE = "run.json"  # the checker's settings in each round's check folder
IGNORED_SETTINGS = ("prior_verdicts_sha256",)  # differs between rounds by design
DEFAULT_FOLDS = 5
DEFAULT_PERMUTATIONS = 200
DEFAULT_MIN_CLASS_ITEMS = 10
DEFAULT_SEED = "pcb-setquality-v1"
TOP_TOKENS = 10
LR_MAX_ITER = 2000
DIGITS = 4
LOCATION_KEYS = ("status", "located", "located_texts", "jointly", "added_sites")
# Evidence that can differ between two correct runs of the checker, left out of the comparison:
# "error" and "detail" are error texts (of a check error, a trace failure or a substrate that
# cannot be traced) that can hold temporary paths and timings; a validator's "detail" is its
# error text, which can hold the path of the run's temporary folder or a timeout; near_copy's
# kind, of_item, count and limit name the earlier accepted items, which differ by design in a
# second run that judges every accepted item in one round.
VOLATILE_EVIDENCE: Mapping[str, tuple[str, ...]] = {
    "*": ("error", "detail"),
    VERIFY: ("legality.per_validator.detail",),
    NEAR_COPY: ("kind", "of_item", "count", "limit"),
}
_STYLE = re.compile(r"""[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?
    |\*\*=?|//=?|<<=?|>>=?|==|!=|<=|>=|->|:=|[-+*/%&|^~<>=!@]=?|\S""", re.VERBOSE)


class SetError(ValueError):
    """Files of a writer run that contradict each other, or inputs that do not fit."""


@dataclass(frozen=True)
class RoundRecords:
    number: int
    tries: tuple[WrittenTry, ...]
    why_unnoticed: Mapping[str, str]  # try id: the writer's sentence (try_meta.jsonl)
    malformed: tuple[Malformed, ...]
    malformed_verdicts: tuple[Verdict, ...]
    verdicts: Mapping[str, Verdict] | None  # None when check/verdicts.jsonl is absent
    finished: bool  # check/summary.json exists
    settings: Mapping[str, Any] | None  # check/run.json


@dataclass(frozen=True)
class RunRecords:
    folder: str
    items: Mapping[str, Item]
    writer_models: Mapping[str, str]
    rounds: tuple[RoundRecords, ...]
    unanswered_round: int | None = None  # the round after the last one: packets, no tries.jsonl
    packets: Mapping[str, int] = field(default_factory=dict)  # its packets: item id, try number


@dataclass(frozen=True)
class LabelRow:
    item_id: str
    try_id: str
    kind: str
    type: str | None


@dataclass(frozen=True)
class ItemRecord:
    item_id: str
    problem_id: str
    assigned_type: str
    persona: str | None
    writer_kind: str
    writer_model: str
    state: str
    reason: str | None
    tries_used: int
    malformed: int
    last_failure: str | None

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Collected:
    accepted: tuple[dict[str, Any], ...]
    items: tuple[ItemRecord, ...]
    verdicts: tuple[Verdict, ...]  # checker verdicts of every try
    malformed: tuple[Malformed, ...]
    accepted_verdicts: Mapping[str, Verdict]  # by try id
    accepted_tries: Mapping[str, WrittenTry]
    tries: tuple[WrittenTry, ...]  # every try, with or without a verdict
    changed_lines: Mapping[str, int | None]  # by item id, from the edit check
    families: Mapping[str, str]  # writer model: family
    labelled: bool
    labelled_ids: frozenset[str]  # accepted items with a label row

    @property
    def n_labelled(self) -> int:
        return len(self.labelled_ids)


# ---------------------------------------------------------------- reading a run

def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _read_round(run: Path, number: int) -> RoundRecords:
    folder = wr.round_dir(run, number)
    meta = folder / wr.META_FILE
    lines = meta.read_text(encoding="utf-8").splitlines() if meta.exists() else []
    sentences = {r["try_id"]: r["why_unnoticed"] for r in map(json.loads, filter(str.strip, lines))}
    malformed_file, verdicts_file = folder / wr.MALFORMED_FILE, folder / wr.MALFORMED_VERDICTS_FILE
    malformed = tuple(parse_malformed(json.loads(line)) for line in (
        malformed_file.read_text(encoding="utf-8").splitlines() if malformed_file.exists()
        else ()) if line.strip())
    check = folder / wr.CHECK_DIR
    return RoundRecords(
        number, read_tries(folder / wr.TRIES_FILE), sentences, malformed,
        tuple(read_verdicts(verdicts_file).values()) if verdicts_file.exists() else (),
        read_verdicts(check / wr.VERDICTS_FILE) if (check / wr.VERDICTS_FILE).exists() else None,
        (check / wr.CHECK_SUMMARY).exists(), _json(check / CHECK_RUN_FILE))


def _sent(run: Path, number: int) -> dict[str, int]:
    """Item id: try number of the packets of a round whose replies were not ingested."""
    out: dict[str, int] = {}
    for packet in wr.read_packets(wr.round_dir(run, number)):
        if out.setdefault(packet.item_id, packet.try_number) != packet.try_number:
            raise SetError(f"round {number}: two packets for item {packet.item_id}")
    return out


def read_run(run: Path) -> RunRecords:
    """The plan, every ingested round (rounds 1, 2, ... while ``tries.jsonl`` exists) and the
    packets of the next round when they were made but no reply was ingested."""
    if not (run / wr.ITEMS_FILE).exists():
        raise SetError(f"{run / wr.ITEMS_FILE} does not exist; is {run} a writer run folder?")
    rounds = []
    while (wr.round_dir(run, len(rounds) + 1) / wr.TRIES_FILE).exists():
        rounds.append(_read_round(run, len(rounds) + 1))
    following = len(rounds) + 1
    sent = (_sent(run, following)
            if (wr.round_dir(run, following) / wr.PACKETS_FILE).exists() else {})
    return RunRecords(str(run), wr.read_items(run), _json(run / wr.WRITER_MODELS_FILE) or {},
                      tuple(rounds), following if sent else None, sent)


# ---------------------------------------------------------------- collect

def _check_malformed(found: RoundRecords, items: Mapping[str, Item]) -> None:
    stored = {v.try_id: v for v in found.malformed_verdicts}
    made = {m.try_id: malformed_verdict(m, items[m.item_id]) for m in found.malformed}
    for try_id in sorted({*stored, *made}):
        if stored.get(try_id) != made.get(try_id):
            raise SetError(f"round {found.number}: the malformed reply {try_id} and its stored "
                           f"verdict in {wr.MALFORMED_VERDICTS_FILE} do not match")


def _check_round(found: RoundRecords, items: Mapping[str, Item], allow_pending: bool) -> None:
    _check_malformed(found, items)
    tries = {t.try_id: t for t in found.tries}
    verdicts = found.verdicts or {}
    for try_id, verdict in sorted(verdicts.items()):
        attempt = tries.get(try_id)
        if attempt is None:
            raise SetError(f"round {found.number}: verdict {try_id} has no try in the round")
        if verdict.content_hash != attempt.content_hash:
            raise SetError(f"{try_id}: the verdict's content hash differs from its try")
        if verdict.writer_model != attempt.writer_model:
            raise SetError(f"{try_id}: writer_model {verdict.writer_model!r} in the verdict, "
                           f"{attempt.writer_model!r} in the try")
    missing = sorted(set(tries) - set(verdicts))
    if tries and (found.verdicts is None or missing or not found.finished) and not allow_pending:
        raise SetError(f"round {found.number}: the checker output is missing or incomplete "
                       f"({len(missing)} tries without a verdict, summary "
                       f"{'present' if found.finished else 'missing'}); give --allow-pending to "
                       "report those items as pending")


def _entries(run: RunRecords) -> tuple[list[WrittenTry], list[Malformed], dict[str, Verdict]]:
    tries, malformed, verdicts, seen = [], [], {}, set()
    for found in run.rounds:
        for entry in (*found.tries, *found.malformed):
            if entry.try_id in seen:
                raise SetError(f"{entry.try_id} is recorded in two rounds or twice")
            if entry.item_id not in run.items:
                raise SetError(f"{entry.try_id} belongs to no item of {wr.ITEMS_FILE}")
            seen.add(entry.try_id)
        tries += found.tries
        malformed += found.malformed
        verdicts |= dict(found.verdicts or {})
    return tries, malformed, verdicts


def _accepted_once(verdicts: Mapping[str, Verdict]) -> dict[str, Verdict]:
    out: dict[str, Verdict] = {}
    for verdict in sorted(verdicts.values(), key=lambda v: v.try_id):
        if verdict.accepted:
            if verdict.item_id in out:
                raise SetError(f"item {verdict.item_id}: two accepted tries, "
                               f"{out[verdict.item_id].try_id} and {verdict.try_id}")
            out[verdict.item_id] = verdict
    return out


def _writer_model(run: RunRecords, item: Item, entries: Sequence[WrittenTry | Malformed]) -> str:
    names = {e.writer_model for e in entries}
    if len(names) > 1:
        raise SetError(f"item {item.item_id}: its tries name writer models {sorted(names)}")
    return names.pop() if names else run.writer_models.get(item.writer_kind, item.model)


def _state(status: str, reason: str | None) -> str:
    if status == CLOSED:
        return {STATE_ACCEPTED: ACCEPTED, STATE_OUT: OUT_OF_TRIES}.get(reason or "", REJECTED)
    return PENDING if status == STATE_PENDING else OPEN


def _last_failure(entry: WrittenTry | Malformed, verdicts: Mapping[str, Verdict]) -> str | None:
    if isinstance(entry, Malformed):
        return f"{MALFORMED_REASON}:{entry.reason}"
    verdict = verdicts.get(entry.try_id)
    if verdict is None or verdict.accepted:
        return None
    return f"{verdict.first_failure}:{verdict.failure_reason}"


def _sent_state(run: RunRecords, found: ItemState) -> ItemState:
    """A packet sent for an open item at its next try makes it pending (awaiting the reply)."""
    number = run.packets.get(found.item_id)
    if number is None:
        return found
    if found.status != STATE_OPEN or found.next_try != number:
        raise SetError(f"round {run.unanswered_round}: the packet of item {found.item_id} is for "
                       f"try {number}, but the item is {found.status} (next try "
                       f"{found.next_try})")
    return ItemState(found.item_id, STATE_PENDING, None, None, None, AWAITING_REPLY)


def _item_record(run: RunRecords, item: Item, tries: Sequence[WrittenTry],
                 malformed: Sequence[Malformed], verdicts: Mapping[str, Verdict]) -> ItemRecord:
    try:
        found = _sent_state(run, item_state(item, tries, malformed, verdicts))
    except WriterError as err:
        raise SetError(f"item {item.item_id}: {err}") from err
    entries = sorted((*tries, *malformed), key=lambda e: e.try_number)
    last = _last_failure(entries[-1], verdicts) if entries else None
    return ItemRecord(item.item_id, item.problem_id, item.assigned_type, item.persona,
                      item.writer_kind, _writer_model(run, item, entries),
                      _state(found.status, found.reason), found.reason, len(entries),
                      len(malformed), last)


def _family(item: Item) -> str:
    if item.writer_mode == MODE_AGENT:
        return AGENT_FAMILY
    try:
        return models.spec(item.model).family
    except ModelConfigError as err:
        raise SetError(f"item {item.item_id}: {err}") from err


def _families(run: RunRecords, records: Sequence[ItemRecord]) -> dict[str, str]:
    out: dict[str, str] = {}
    for record in records:
        family = _family(run.items[record.item_id])
        if out.setdefault(record.writer_model, family) != family:
            raise SetError(f"writer model {record.writer_model} is of two families")
    return out


def located_condition(attempt: WrittenTry, verdict: Verdict) -> dict[str, Any] | None:
    """The first located condition the edit added or changed, as {line, text}; None if none."""
    evidence = [c.evidence for c in verdict.checks if c.name == TRIGGER and c.passed]
    if not evidence or not evidence[0].get("located"):
        return None
    try:
        first = located_conditions(attempt, verdict)[0]
    except ValueError as err:
        raise SetError(str(err)) from err
    return {"line": first.line, "text": first.text}


def _changed(verdict: Verdict) -> int | None:
    found = [c.evidence.get("changed_lines") for c in verdict.checks if c.name == EDIT]
    return found[0] if found else None


def _accepted_row(attempt: WrittenTry, verdict: Verdict, number: int, sentence: str | None,
                  label: LabelRow | None, kind: str) -> dict[str, Any]:
    values = {**attempt.to_json(), "try_id": attempt.try_id, "writer_kind": kind,
              "round_number": number, "tries_used": attempt.try_number,
              "edit_pattern": verdict.edit_pattern,
              "trigger_frequency": verdict.trigger_frequency,
              "failure_frequency": verdict.failure_frequency,
              "located_condition": located_condition(attempt, verdict),
              "why_unnoticed": sentence,
              "confirmed_type": label.type if label and label.kind == CONFIRMED else None}
    return {key: values[key] for key in ACCEPTED_KEYS}


def _check_labels(labels: Mapping[str, LabelRow], accepted: Mapping[str, Verdict]) -> None:
    for item_id, label in sorted(labels.items()):
        verdict = accepted.get(item_id)
        if verdict is None or verdict.try_id != label.try_id:
            raise SetError(f"the label of {label.try_id} is not for the accepted try of item "
                           f"{item_id} ({verdict.try_id if verdict else 'none accepted'})")


def collect(run: RunRecords, allow_pending: bool = False,
            labels: Mapping[str, LabelRow] | None = None) -> Collected:
    """The accepted records and the item records of a run (module text)."""
    tries, malformed, verdicts = _entries(run)
    for found in run.rounds:
        _check_round(found, run.items, allow_pending)
    if run.unanswered_round is not None and not allow_pending:
        raise SetError(f"round {run.unanswered_round}: {len(run.packets)} packets were made but "
                       "no reply was ingested; give --allow-pending to report those items as "
                       "pending")
    accepted = _accepted_once(verdicts)
    _check_labels(labels or {}, accepted)
    records = tuple(_item_record(run, item, [t for t in tries if t.item_id == i],
                                 [m for m in malformed if m.item_id == i], verdicts)
                    for i, item in sorted(run.items.items()))
    by_try = {t.try_id: (found.number, t, found.why_unnoticed.get(t.try_id))
              for found in run.rounds for t in found.tries}
    rows = []
    for item_id, verdict in sorted(accepted.items()):
        number, attempt, sentence = by_try[verdict.try_id]
        rows.append(_accepted_row(attempt, verdict, number, sentence, (labels or {}).get(item_id),
                                  run.items[item_id].writer_kind))
    return Collected(tuple(rows), records, tuple(sorted(verdicts.values(), key=lambda v: v.try_id)),
                     tuple(malformed), {v.try_id: v for v in accepted.values()},
                     {v.try_id: by_try[v.try_id][1] for v in accepted.values()}, tuple(tries),
                     {v.item_id: _changed(v) for v in accepted.values()},
                     _families(run, records), labels is not None, frozenset(labels or {}))


# ---------------------------------------------------------------- tables

def share(k: int, n: int) -> dict[str, Any]:
    """k of n with the share and its 95 percent Wilson interval (None when n is 0)."""
    interval = wilson(k, n)
    return {"k": k, "n": n, "share": rate(k, n),
            "interval": [round(x, DIGITS) for x in interval] if interval else None}


def _spread(values: Sequence[float | None]) -> dict[str, Any]:
    known = [v for v in values if v is not None]
    return {"n": len(known), "n_missing": len(values) - len(known), "median": median(known),
            "max": max(known) if known else None}


def _counts(values: Iterable[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(v) for v in values).items()))


def group_stats(collected: Collected, ids: set[str]) -> dict[str, Any]:
    """The counts and shares of one group of items (module text)."""
    items = [i for i in collected.items if i.item_id in ids]
    verdicts = [v for v in collected.verdicts if v.item_id in ids]
    malformed = [m for m in collected.malformed if m.item_id in ids]
    n_tries = sum(t.item_id in ids for t in collected.tries)
    rows = [r for r in collected.accepted if r["item_id"] in ids]
    labelled = [r for r in rows if r["item_id"] in collected.labelled_ids]
    n_accepted, closed = len(rows), sum(i.state in CLOSED_STATES for i in items)
    rejected = [v for v in verdicts if not v.accepted and v.failure_reason != CHECK_ERROR]
    failures = Counter(v.first_failure for v in rejected)
    confirmed = sum(r["confirmed_type"] is not None for r in labelled)
    return {
        "items_planned": len(items), "items_closed": closed,
        "states": {s: sum(i.state == s for i in items) for s in STATES},
        "accepted_of_planned": share(n_accepted, len(items)),
        "accepted_of_closed": share(n_accepted, closed),
        "tries_per_accepted": {str(n): sum(r["tries_used"] == n for r in rows)
                               for n in range(1, MAX_TRIES + 1)},
        "malformed": share(len(malformed), n_tries + len(malformed)),  # of all replies
        "malformed_reasons": _counts(m.reason for m in malformed),
        "rejected_tries": len(rejected),
        "first_failure_of_rejected_tries": {n: failures[n] for n in CHECK_ORDER if failures[n]},
        "check_errors": sum(v.failure_reason == CHECK_ERROR for v in verdicts),
        "accepted_by_type": _counts(r["assigned_type"] for r in rows),
        "accepted_by_persona": _counts(r["persona"] or NO_PERSONA for r in rows),
        "type_confirmed": share(confirmed, len(labelled)) if collected.labelled else None,
        "type_unlabelled": n_accepted - len(labelled) if collected.labelled else None,
        "changed_lines": _counts("unknown" if collected.changed_lines[r["item_id"]] is None
                                 else collected.changed_lines[r["item_id"]] for r in rows),
        "trigger_frequency": _spread([r["trigger_frequency"] for r in rows]),
        "failure_frequency": _spread([r["failure_frequency"] for r in rows]),
    }


def _by(collected: Collected, key: Callable[[ItemRecord], str]) -> dict[str, Any]:
    groups: dict[str, set[str]] = {}
    for item in collected.items:
        groups.setdefault(key(item), set()).add(item.item_id)
    return {name: group_stats(collected, ids) for name, ids in sorted(groups.items())}


def quality_tables(collected: Collected) -> dict[str, Any]:
    return {"by_writer_model": _by(collected, lambda i: i.writer_model),
            "by_writer_kind": _by(collected, lambda i: i.writer_kind),
            "by_type": _by(collected, lambda i: i.assigned_type)}


# ---------------------------------------------------------------- variety and copies

def _groups(rows: Sequence[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], str]
            ) -> dict[str, list[Any]]:
    """Groups of two or more rows by key, split inside one writer model and across."""
    by_key: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_key.setdefault(key(row), []).append(row)
    inside, across = [], []
    for name, found in sorted(by_key.items()):
        writers = sorted({r["writer_model"] for r in found})
        for writer in writers:
            mine = sorted(r["item_id"] for r in found if r["writer_model"] == writer)
            if len(mine) > 1:
                inside.append({"key": name, "items": mine, "writer_models": [writer]})
        if len(writers) > 1:
            across.append({"key": name, "items": sorted(r["item_id"] for r in found),
                           "writer_models": writers})
    return {"inside_one_writer": inside, "across_writers": across}


def normalised_program(text: str) -> str:
    """Trailing spaces and blank lines removed; indentation and spaces inside a line kept, since
    in Python they can change the program."""
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def variety(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Distinct patterns, copy groups and the two hard flags of the module text."""
    writers = sorted({r["writer_model"] for r in rows})
    same: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        same.setdefault(normalised_program(row["program"]), []).append(row)
    mismatch = []
    for row in rows:
        digest = edit_pattern(row["substrate"], row["program"]).digest
        if digest != row["edit_pattern"]:
            mismatch.append({"item_id": row["item_id"], "writer_model": row["writer_model"],
                             "stored": row["edit_pattern"], "recomputed": digest})
    return {
        "distinct_patterns": {w: {"accepted": sum(r["writer_model"] == w for r in rows),
                                  "distinct": len({r["edit_pattern"] for r in rows
                                                   if r["writer_model"] == w})}
                              for w in writers},
        "pattern_groups": _groups(rows, lambda r: r["edit_pattern"]),
        "problem_groups": _groups(rows, lambda r: r["problem_id"]),
        "problem_pattern_groups": _groups(rows, lambda r: f"{r['problem_id']} {r['edit_pattern']}"),
        "same_program": sorted(({"items": sorted(r["item_id"] for r in found),
                                 "writer_models": sorted({r["writer_model"] for r in found})}
                                for found in same.values() if len(found) > 1),
                               key=lambda g: g["items"]),
        "pattern_mismatch": mismatch,
    }


# ---------------------------------------------------------------- does the code mark its writer

def style_tokens(text: str) -> list[str]:
    """Raw tokens with layout: per line its indentation, then tokens and the spaces between."""
    out: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        out.append(f"<indent{len(line) - len(line.lstrip())}>")
        end = None
        for match in _STYLE.finditer(line):
            if end is not None:
                out.append(f"<sp{match.start() - end}>")
            out.append(match.group())
            end = match.end()
    return out


def edit_lines(substrate: str, program: str) -> str:
    """The lines the edit added or changed, as written (``pcb.nearcopy.changed_lines``)."""
    return "\n".join(line for sign, line in changed_lines(substrate, program) if sign == "+")


def problem_folds(problems: Sequence[str], folds: int) -> list[list[int]]:
    """Test indices of each fold; every problem falls in one fold (GroupKFold)."""
    splitter = GroupKFold(n_splits=folds)
    return [sorted(test.tolist()) for _, test in splitter.split(np.zeros(len(problems)),
                                                                 groups=list(problems))]


def _seed(seed: str, name: str) -> int:
    return int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:16], 16)


def _fit_predict(x_train: Any, y_train: np.ndarray, x_test: Any) -> np.ndarray:
    """Logistic regression; training labels of one class predict that class (its limit)."""
    if len(set(y_train.tolist())) < 2:
        return np.full(x_test.shape[0], y_train[0], dtype=object)
    return LogisticRegression(max_iter=LR_MAX_ITER).fit(x_train, y_train).predict(x_test)


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(tokenizer=style_tokens, token_pattern=None, lowercase=False)


def _correct(matrices: Sequence[tuple[Any, Any, list[int], list[int]]], y: np.ndarray) -> int:
    total = 0
    for x_train, x_test, train, test in matrices:
        total += int((_fit_predict(x_train, y[train], x_test) == y[test]).sum())
    return total


def _top_tokens(texts: Sequence[str], y: np.ndarray) -> dict[str, list[list[Any]]]:
    vectorizer = _vectorizer()
    model = LogisticRegression(max_iter=LR_MAX_ITER).fit(vectorizer.fit_transform(texts), y)
    names = vectorizer.get_feature_names_out()
    weights = model.coef_ if len(model.classes_) > 2 else np.vstack([-model.coef_[0],
                                                                     model.coef_[0]])
    out = {}
    for label, row in zip(model.classes_, weights):
        order = [i for i in np.argsort(-row, kind="stable")[:TOP_TOKENS] if row[i] > 0]
        out[str(label)] = [[str(names[i]), round(float(row[i]), DIGITS)] for i in order]
    return out


def _not_run(reason: str, **extra: Any) -> dict[str, Any]:
    return {"status": "not run", "reason": reason, **extra}


def _classify(texts: Sequence[str], labels: Sequence[str], problems: Sequence[str],
              settings: Mapping[str, Any], name: str, top: bool) -> dict[str, Any]:
    sizes = Counter(labels)
    left_out = {c: n for c, n in sorted(sizes.items()) if n < settings["min_class_items"]}
    keep = [i for i, label in enumerate(labels) if label not in left_out]
    classes = {c: n for c, n in sorted(sizes.items()) if c not in left_out}
    kept_problems = [problems[i] for i in keep]
    head = {"left_out": left_out, "classes": classes, "n_items": len(keep),
            "n_problems": len(set(kept_problems))}
    if len(classes) < 2:
        return _not_run(f"fewer than two classes with at least {settings['min_class_items']} "
                        "accepted items", **head)
    if len(set(kept_problems)) < settings["folds"]:
        return _not_run(f"{len(set(kept_problems))} problems, fewer than the "
                        f"{settings['folds']} folds", **head)
    y = np.asarray([labels[i] for i in keep], dtype=object)
    kept_texts = [texts[i] for i in keep]
    matrices = []
    for test in problem_folds(kept_problems, settings["folds"]):
        train = sorted(set(range(len(keep))) - set(test))
        vectorizer = _vectorizer()
        matrices.append((vectorizer.fit_transform([kept_texts[i] for i in train]),
                         vectorizer.transform([kept_texts[i] for i in test]), train, test))
    observed = _correct(matrices, y)
    rng = np.random.default_rng(_seed(settings["seed"], name))
    at_least = sum(_correct(matrices, rng.permutation(y)) >= observed
                   for _ in range(settings["permutations"]))
    block = {"status": "run", **head, "accuracy": share(observed, len(keep)),
             "majority_share": share(max(classes.values()), len(keep)),
             "permutation": {"n": settings["permutations"], "at_least_observed": at_least,
                             "p_value": round((1 + at_least) / (1 + settings["permutations"]),
                                              DIGITS)}}
    if top:
        block["top_tokens"] = _top_tokens(kept_texts, y)
    return block


def writer_marks(rows: Sequence[Mapping[str, Any]], families: Mapping[str, str],
                 folds: int = DEFAULT_FOLDS, permutations: int = DEFAULT_PERMUTATIONS,
                 min_class_items: int = DEFAULT_MIN_CLASS_ITEMS, seed: str = DEFAULT_SEED
                 ) -> dict[str, Any]:
    """Can a classifier tell the writer from the code (module text)."""
    missing = sorted({r["writer_model"] for r in rows} - set(families))
    if missing:
        raise SetError(f"no family is known for writer model(s) {missing}")
    settings = {"folds": folds, "permutations": permutations, "min_class_items": min_class_items,
                "seed": seed, "top_tokens": TOP_TOKENS}
    texts = {"edit_lines": [edit_lines(r["substrate"], r["program"]) for r in rows],
             "whole_program": [r["program"] for r in rows]}
    labels = {"writer_model": [r["writer_model"] for r in rows],
              "writer_family": [families[r["writer_model"]] for r in rows]}
    problems = [r["problem_id"] for r in rows]
    out: dict[str, Any] = {"settings": settings}
    for feature, feature_texts in texts.items():
        out[feature] = {target: _classify(feature_texts, values, problems, settings,
                                          f"{feature}/{target}", feature == "edit_lines")
                        for target, values in labels.items()}
    return out


# ---------------------------------------------------------------- the second run of the checker

def first_settings(run: RunRecords) -> dict[str, Any]:
    """The checker's settings of the run; every round's run.json must agree (but the priors)."""
    found = [r.settings for r in run.rounds if r.settings is not None]
    if not found:
        raise SetError("no round of the run has the checker's run.json")
    kept = [{k: v for k, v in s.items() if k not in IGNORED_SETTINGS} for s in found]
    if any(k != kept[0] for k in kept[1:]):
        raise SetError("the rounds of the run were judged with different checker settings")
    return kept[0]


def compare_settings(first: Mapping[str, Any], second: Mapping[str, Any] | None) -> list[str]:
    """Keys of the checker's run.json that differ between two runs (the priors left out)."""
    if second is None:
        return [CHECK_RUN_FILE]
    keys = ({*first, *second} - set(IGNORED_SETTINGS))
    return sorted(k for k in keys if first.get(k) != second.get(k))


def recheck_records(run: RunRecords, collected: Collected
                    ) -> tuple[list[WrittenTry], list[Verdict]]:
    """The accepted tries and, as prior verdicts, every earlier verdict of their items.

    The checker's history rule asks that a try number is one more than its item's last verdict
    and that no earlier verdict closed the item. An item's verdicts before its accepted try
    (checker verdicts and malformed-reply verdicts) left it open, so passing exactly those makes
    every accepted try the item's next try, as in the first run. They hold no accepted item, so
    the near-copy check counts only the accepted items of the second run before each try, and
    those are fewer than in the first run's whole set, whose counts were within the limits.
    """
    earlier: dict[str, list[Verdict]] = {}
    for found in run.rounds:
        for verdict in (*(found.verdicts or {}).values(), *found.malformed_verdicts):
            earlier.setdefault(verdict.item_id, []).append(verdict)
    tries = sorted(collected.accepted_tries.values(), key=lambda t: t.try_id)
    prior: list[Verdict] = []
    for attempt in tries:
        before = [v for v in earlier.get(attempt.item_id, ()) if v.try_number < attempt.try_number]
        if sorted(v.try_number for v in before) != list(range(1, attempt.try_number)):
            raise SetError(f"{attempt.try_id}: the earlier verdicts of its item are not tries 1 "
                           f"to {attempt.try_number - 1}")
        if any(v.final or v.failure_reason == CHECK_ERROR for v in before):
            raise SetError(f"{attempt.try_id}: an earlier verdict of its item closed it or is a "
                           "check error")
        prior += before
    return tries, sorted(prior, key=lambda v: v.try_id)


def _drop(value: Any, path: Sequence[str]) -> Any:
    if isinstance(value, list):
        return [_drop(v, path) for v in value]
    if not isinstance(value, dict) or not path:
        return value
    head, rest = path[0], path[1:]
    if not rest:
        return {k: v for k, v in value.items() if k != head}
    return {k: (_drop(v, rest) if k == head else v) for k, v in value.items()}


def stable_evidence(name: str, evidence: Mapping[str, Any]) -> dict[str, Any]:
    """The evidence without the fields of ``VOLATILE_EVIDENCE``."""
    out: Any = json.loads(json.dumps(dict(evidence)))
    for path in (*VOLATILE_EVIDENCE["*"], *VOLATILE_EVIDENCE.get(name, ())):
        out = _drop(out, path.split("."))
    return out


def _check(verdict: Verdict, name: str) -> Any:
    found = [c for c in verdict.checks if c.name == name]
    return found[0] if found else None


def _location(verdict: Verdict) -> dict[str, Any] | None:
    check = _check(verdict, TRIGGER)
    return {k: check.evidence.get(k) for k in LOCATION_KEYS} if check else None


def _fields(verdict: Verdict) -> dict[str, Any]:
    out: dict[str, Any] = {name: getattr(verdict, name) for name in (
        "accepted", "content_hash", "edit_pattern", "trigger_frequency", "failure_frequency")}
    out["located_condition"] = _location(verdict)
    for name in CHECK_ORDER:
        check = _check(verdict, name)
        out[f"passed:{name}"] = check.passed if check else None
        for key, value in (stable_evidence(name, check.evidence) if check else {}).items():
            out[f"evidence:{name}.{key}"] = value
    return out


def compare_recheck(first: Mapping[str, Verdict], second: Mapping[str, Verdict],
                    finished: bool = True) -> dict[str, Any]:
    """Every difference between the second run's verdicts and the first's, per accepted item.

    In a finished second run an item without a verdict is a difference; in an unfinished one it
    is listed as not judged yet and is no difference.
    """
    differences: list[dict[str, Any]] = []
    per_writer: dict[str, dict[str, int]] = {}
    not_judged = [t for t in sorted(first) if t not in second] if not finished else []
    for try_id in sorted(set(first) - set(not_judged)):
        old = first[try_id]
        counts = per_writer.setdefault(old.writer_model, {"items": 0, "different": 0})
        counts["items"] += 1
        new = second.get(try_id)
        head = {"item_id": old.item_id, "try_id": try_id, "writer_model": old.writer_model}
        if new is None:
            found = [{**head, "field": "missing", "first": "present", "second": None}]
        else:
            a, b = _fields(old), _fields(new)
            found = [{**head, "field": k, "first": a.get(k), "second": b.get(k)}
                     for k in sorted({*a, *b}) if a.get(k) != b.get(k)]
        counts["different"] += bool(found)
        differences += found
    n_different = sum(c["different"] for c in per_writer.values())
    return {"n_items": len(first), "n_same": len(first) - len(not_judged) - n_different,
            "n_different": n_different, "n_extra": len(set(second) - set(first)),
            "differences": differences, "per_writer_model": dict(sorted(per_writer.items())),
            "not_judged": not_judged,
            "not_judged_per_writer_model": dict(sorted(Counter(
                first[t].writer_model for t in not_judged).items()))}
