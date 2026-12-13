"""The type of the accepted items, checked by a third model family (writer-brief.md, "Quality check
of a written set", the part "The type, checked by a third model family"). Pure part; the command
side is ``pcb.settypes_run``.

Inputs. The accepted rows of a written set (``accepted.jsonl``, the contract of
``pcb.setquality.ACCEPTED_KEYS``), the combined records of the first type-label run (the two
labellers' primaries and the kind per item, ``combined_R.jsonl`` of ``pcb.types2_run``) and the
combined records of a second run of the same label command with another labeller pair (the design:
Inkling and GPT-OSS, which are also writers). Every label record must be for the item's accepted
try, with the item's writer model and assigned type; one item has at most one record per run
(otherwise one labeller would have two labels for one try). An accepted item that the first run
did not label is an error unless the caller allows it.

Third labels. For each accepted item and each labeller of the second run, the label is: left out
(``OWN_FAMILY``) when the labeller's model family is the writer's family, whatever it says;
``UNPARSED`` when the labeller's reply could not be read (primary null in the combined record);
``MALFORMED`` when the primary is not one of the rubric's names; ``MISSING`` when the item has no
record in the second run; otherwise ``USED``. The writer's family is that of
``pcb.setquality``: an agent writer kind counts as Claude, an API writer kind (named by its model
alias, as ``pcb.writers_run.writer_kinds`` names them) has the family of the models table.

Outcome per item, from the used labels only: ``THIRD_AGREES`` (every used label is the assigned
type), ``THIRD_SPLIT`` (some used labels are the assigned type and some are not), ``THIRD_DIFFERS``
(at least one used label is another type and none is the assigned type), ``NO_THIRD_LABEL`` (no
used label). Nothing is guessed: unparsed, malformed and missing labels are counted, never used.

Tables. Per writer model, per writer kind and per assigned type: the outcome counts, the label
counts and the share of ``THIRD_AGREES`` among the items with a third label (numerator,
denominator and a 95 percent Wilson interval, ``pcb.setquality.share``), once over all items and
once over the items the first run confirmed. The confusion table of assigned type against used
third label, and the list of every item whose outcome is not ``THIRD_AGREES``. No threshold judges
a writer, and agreement between models is not a human check.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pcb import setquality as sq
from pcb.btypes2 import CONFIRMED, LABEL_ORDER, TYPE_NAMES
from pcb.llm import models
from pcb.llm.models import ModelConfigError
from pcb.writers import MODE_AGENT, MODE_API, Item

TYPE_CHECK_JSON = "type_check.json"
TYPE_CHECK_MD = "type_check.md"
THIRD_AGREES = "third_agrees"
THIRD_DIFFERS = "third_differs"
THIRD_SPLIT = "third_split"
NO_THIRD_LABEL = "no_third_label"
OUTCOMES = (THIRD_AGREES, THIRD_DIFFERS, THIRD_SPLIT, NO_THIRD_LABEL)
USED = "used"
OWN_FAMILY = "own_family"  # the labeller is of the writer's family: left out
UNPARSED = "unparsed"
MALFORMED = "malformed"
MISSING = "missing"
LABEL_STATUSES = (USED, OWN_FAMILY, UNPARSED, MALFORMED, MISSING)
ALL = "all"
FIRST_CONFIRMED = "first_confirmed"
# The accepted.jsonl keys this check reads (a subset of pcb.setquality.ACCEPTED_KEYS).
ACCEPTED_NEEDED = ("item_id", "try_id", "problem_id", "substrate_id", "substrate",
                   "assigned_type", "persona", "writer_kind", "writer_model", "confirmed_type")
LABEL_NEEDED = ("item_id", "try_id", "writer_model", "assigned_type", "labels", "kind")


class TypeCheckError(ValueError):
    """Inputs of the type check that contradict each other or do not fit."""


@dataclass(frozen=True)
class AcceptedItem:
    item_id: str
    try_id: str
    assigned_type: str
    writer_kind: str
    writer_model: str
    writer_family: str
    confirmed_type: str | None


@dataclass(frozen=True)
class LabelRecord:
    """One line of a label run's combined file: the primaries of its two labellers."""

    item_id: str
    try_id: str
    writer_model: str
    assigned_type: str
    labels: Mapping[str, Any]  # alias: primary (None when the reply could not be read)
    kind: str


@dataclass(frozen=True)
class ThirdSlot:
    alias: str
    family: str
    status: str  # one of LABEL_STATUSES
    label: Any  # the labeller's primary as stored; None when missing or unparsed

    def to_json(self) -> dict[str, Any]:
        return {"alias": self.alias, "family": self.family, "status": self.status,
                "label": self.label}


@dataclass(frozen=True)
class ItemCheck:
    item_id: str
    try_id: str
    writer_kind: str
    writer_model: str
    writer_family: str
    assigned_type: str
    in_first: bool
    first_labels: Mapping[str, Any] | None
    first_kind: str | None
    in_third: bool
    slots: tuple[ThirdSlot, ...]
    outcome: str
    other_labels: tuple[str, ...]  # used labels that are not the assigned type

    @property
    def first_confirmed(self) -> bool:
        return self.first_kind == CONFIRMED

    @property
    def used(self) -> tuple[tuple[str, str], ...]:
        return tuple((s.alias, s.label) for s in self.slots if s.status == USED)

    def to_read(self) -> dict[str, Any]:
        return {"item_id": self.item_id, "try_id": self.try_id,
                "writer_model": self.writer_model, "writer_kind": self.writer_kind,
                "assigned_type": self.assigned_type, "outcome": self.outcome,
                "other_labels": list(self.other_labels), "first_kind": self.first_kind,
                "first_labels": None if self.first_labels is None else dict(self.first_labels),
                "third_labels": [s.to_json() for s in self.slots]}


# ---------------------------------------------------------------- families

def writer_family(row: Mapping[str, Any]) -> str:
    """The writer's family by ``pcb.setquality``'s rule: an API writer kind is named by its
    model alias (``pcb.writers_run.writer_kinds``); any other kind is a Claude agent."""
    is_api = row["writer_kind"] in models.MODELS
    item = Item(row["item_id"], row["problem_id"], row["substrate_id"], row["substrate"],
                row["assigned_type"], row["persona"], row["writer_kind"],
                MODE_API if is_api else MODE_AGENT,
                row["writer_kind"] if is_api else row["writer_model"])
    try:
        return sq._family(item)  # pcb.setquality's rule, reused rather than copied
    except sq.SetError as err:
        raise TypeCheckError(str(err)) from err


def labeller_family(alias: str) -> str:
    try:
        return models.spec(alias).family
    except ModelConfigError as err:
        raise TypeCheckError(str(err)) from err


def check_families(first: Sequence[str], third: Sequence[str]) -> None:
    """The second run's labellers must be of other families than the first run's."""
    shared = sorted({labeller_family(a) for a in first} & {labeller_family(a) for a in third})
    if shared:
        raise TypeCheckError(f"the third labellers {list(third)} share the model family "
                             f"{', '.join(shared)} with the first labellers {list(first)}")


# ---------------------------------------------------------------- parsing

def _needed(record: Any, keys: Sequence[str], what: str) -> Mapping[str, Any]:
    if not isinstance(record, dict):
        raise TypeCheckError(f"{what}: a line is not a JSON object")
    missing = [k for k in keys if k not in record]
    if missing:
        raise TypeCheckError(f"{what}: a record lacks {', '.join(missing)}")
    return record


def parse_accepted(rows: Iterable[Any]) -> tuple[AcceptedItem, ...]:
    """The accepted items, sorted by item id; an item given twice is an error."""
    out: dict[str, AcceptedItem] = {}
    for found in (_needed(r, ACCEPTED_NEEDED, "accepted") for r in rows):
        if found["item_id"] in out:
            raise TypeCheckError(f"item {found['item_id']} is accepted twice")
        if found["assigned_type"] not in LABEL_ORDER:
            raise TypeCheckError(f"item {found['item_id']}: assigned type "
                                 f"{found['assigned_type']!r} is not one of {LABEL_ORDER}")
        out[found["item_id"]] = AcceptedItem(
            found["item_id"], found["try_id"], found["assigned_type"], found["writer_kind"],
            found["writer_model"], writer_family(found), found["confirmed_type"])
    return tuple(out[k] for k in sorted(out))


def parse_label_records(records: Iterable[Any], what: str) -> tuple[LabelRecord, ...]:
    out = []
    for found in (_needed(r, LABEL_NEEDED, what) for r in records):
        if not isinstance(found["labels"], dict):
            raise TypeCheckError(f"{what}: the labels of {found['try_id']} are not an object")
        out.append(LabelRecord(found["item_id"], found["try_id"], found["writer_model"],
                               found["assigned_type"], dict(found["labels"]), found["kind"]))
    return tuple(out)


def _index(records: Sequence[LabelRecord], accepted: Mapping[str, AcceptedItem],
           what: str) -> dict[str, LabelRecord]:
    """Records by item id, each for its item's accepted try and its writer and type."""
    out: dict[str, LabelRecord] = {}
    for found in records:
        item = accepted.get(found.item_id)
        if item is None or item.try_id != found.try_id:
            raise TypeCheckError(f"{what}: the label of {found.try_id} is not for the accepted "
                                 f"try of item {found.item_id} "
                                 f"({item.try_id if item else 'none accepted'})")
        if found.item_id in out:
            raise TypeCheckError(f"{what}: two labels of each labeller for {found.try_id}")
        for key in ("writer_model", "assigned_type"):
            if getattr(found, key) != getattr(item, key):
                raise TypeCheckError(f"{what}: {found.try_id} has {key} "
                                     f"{getattr(found, key)!r}, the accepted row "
                                     f"{getattr(item, key)!r}")
        out[found.item_id] = found
    return out


# ---------------------------------------------------------------- one item

def outcome(assigned: str, used: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """(outcome, the used labels that are not the assigned type)."""
    others = tuple(label for label in used if label != assigned)
    if not used:
        return NO_THIRD_LABEL, ()
    if not others:
        return THIRD_AGREES, ()
    return (THIRD_SPLIT if len(others) < len(used) else THIRD_DIFFERS), others


def _slot(alias: str, item: AcceptedItem, found: LabelRecord | None) -> ThirdSlot:
    family = labeller_family(alias)
    label = None if found is None else found.labels[alias]
    if family == item.writer_family:
        status = OWN_FAMILY
    elif found is None:
        status = MISSING
    elif label is None:
        status = UNPARSED
    elif label not in TYPE_NAMES:
        status = MALFORMED
    else:
        status = USED
    return ThirdSlot(alias, family, status, label)


def _check_confirmed(item: AcceptedItem, first: LabelRecord | None) -> None:
    if item.confirmed_type is None or first is None:
        return
    if first.kind != CONFIRMED or item.confirmed_type != item.assigned_type:
        raise TypeCheckError(f"item {item.item_id}: accepted.jsonl says confirmed as "
                             f"{item.confirmed_type}, the first label run says {first.kind}")


def check_item(item: AcceptedItem, first: LabelRecord | None, third: LabelRecord | None,
               aliases: Sequence[str]) -> ItemCheck:
    _check_confirmed(item, first)
    slots = tuple(_slot(alias, item, third) for alias in aliases)
    found, others = outcome(item.assigned_type, [s.label for s in slots if s.status == USED])
    return ItemCheck(item.item_id, item.try_id, item.writer_kind, item.writer_model,
                     item.writer_family, item.assigned_type, first is not None,
                     None if first is None else dict(first.labels),
                     None if first is None else first.kind, third is not None, slots, found,
                     others)


def check_items(accepted: Sequence[AcceptedItem], first: Sequence[LabelRecord],
                third: Sequence[LabelRecord], third_aliases: Sequence[str],
                allow_missing_first: bool = False) -> tuple[ItemCheck, ...]:
    """One ``ItemCheck`` per accepted item, sorted by item id (module text)."""
    by_id = {a.item_id: a for a in accepted}
    firsts, thirds = _index(first, by_id, "first run"), _index(third, by_id, "third run")
    for found in thirds.values():
        if set(found.labels) != set(third_aliases):
            raise TypeCheckError(f"third run: {found.try_id} has labels of {sorted(found.labels)}"
                                 f", not of the labellers {sorted(third_aliases)}")
    missing = sorted(set(by_id) - set(firsts))
    if missing and not allow_missing_first:
        raise TypeCheckError(f"{len(missing)} accepted items are not in the first label run "
                             f"(for example {missing[0]}); allow it explicitly to go on")
    return tuple(check_item(item, firsts.get(i), thirds.get(i), third_aliases)
                 for i, item in sorted(by_id.items()))


# ---------------------------------------------------------------- tables

def group_stats(checks: Sequence[ItemCheck]) -> dict[str, Any]:
    """Outcome and label counts of a group and its share of ``THIRD_AGREES``."""
    outcomes = Counter(c.outcome for c in checks)
    statuses = Counter(s.status for c in checks for s in c.slots)
    labelled = len(checks) - outcomes[NO_THIRD_LABEL]
    return {"n_items": len(checks), "outcomes": {o: outcomes[o] for o in OUTCOMES},
            "third_agrees": sq.share(outcomes[THIRD_AGREES], labelled),
            "n_to_read": len(checks) - outcomes[THIRD_AGREES],
            "labels": {s: statuses[s] for s in LABEL_STATUSES}}


def _by(checks: Sequence[ItemCheck], key: Callable[[ItemCheck], str]) -> dict[str, Any]:
    groups: dict[str, list[ItemCheck]] = {}
    for found in checks:
        groups.setdefault(key(found), []).append(found)
    return {name: {ALL: group_stats(group),
                   FIRST_CONFIRMED: group_stats([c for c in group if c.first_confirmed])}
            for name, group in sorted(groups.items())}


def confusion(checks: Sequence[ItemCheck]) -> dict[str, dict[str, int]]:
    """Assigned type (rows) against used third label (columns); every used label counts once."""
    table: dict[str, Counter[str]] = {}
    for found in checks:
        for _, label in found.used:
            table.setdefault(found.assigned_type, Counter())[label] += 1
    return {row: dict(sorted(cells.items())) for row, cells in sorted(table.items())}


def tables(checks: Sequence[ItemCheck]) -> dict[str, Any]:
    return {"per_writer_model": _by(checks, lambda c: c.writer_model),
            "per_writer_kind": _by(checks, lambda c: c.writer_kind),
            "per_type": _by(checks, lambda c: c.assigned_type),
            "confusion": confusion(checks),
            "items_to_read": [c.to_read() for c in checks if c.outcome != THIRD_AGREES]}


def run_counts(checks: Sequence[ItemCheck]) -> dict[str, Any]:
    stats = group_stats(checks)
    return {"n_accepted": len(checks),
            "n_missing_first": sum(not c.in_first for c in checks),
            "n_missing_third": sum(not c.in_third for c in checks),
            "n_first_confirmed": sum(c.first_confirmed for c in checks),
            "n_with_third_label": len(checks) - stats["outcomes"][NO_THIRD_LABEL],
            "outcomes": stats["outcomes"], "labels": stats["labels"]}
