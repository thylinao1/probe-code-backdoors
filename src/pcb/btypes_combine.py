"""Combine two labellers into final type labels (rules at the end of the rubric).

- Both labellers give the same primary label: that is the final label.
- They disagree, or either answer is unparsed: ``UNRESOLVED``.
- Agreement: raw agreement and Cohen's kappa over items both labellers
  parsed, with the confusion table (labeller A rows, labeller B columns).
- Merge rule: BOUNDARY and STATE become ``NO_GUARD``. It fires when either
  has fewer than ``MIN_TYPE_COUNT`` final labels; ``analysis_label`` is the
  merged label when it fires and the final label otherwise.

All functions here are pure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pcb.stats import cohens_kappa, counts, cramers_v, rate

UNRESOLVED = "UNRESOLVED"
NO_GUARD = "NO_GUARD"
MERGED_TYPES = ("BOUNDARY", "STATE")
MIN_TYPE_COUNT = 100
UNPARSED_CELL = "(unparsed)"
CHANGED_LINE_BINS = ((1, "1"), (3, "2-3"), (6, "4-6"), (12, "7-12"))
NO_TWIN = "no twin"
CONTINGENCY_FIELDS = ("difficulty", "source", "writer_model", "length_tercile", "changed_lines")


@dataclass(frozen=True)
class Combined:
    final: Mapping[str, str]  # item id -> final label
    merged: Mapping[str, str]  # item id -> label after the merge rule
    analysis: Mapping[str, str]  # merged if the rule fires, else final
    n_items: int
    n_both_parsed: int
    raw_agreement: float | None
    kappa: float | None
    confusion: Mapping[str, Mapping[str, int]]
    final_counts: Mapping[str, int]
    merged_counts: Mapping[str, int]
    merge_rule_fires: bool
    merge_trigger_counts: Mapping[str, int]

    def to_json(self) -> dict[str, Any]:
        return {"n_items": self.n_items, "n_both_parsed": self.n_both_parsed,
                "raw_agreement": self.raw_agreement, "kappa": self.kappa,
                "confusion": {a: dict(row) for a, row in self.confusion.items()},
                "final_counts": dict(self.final_counts),
                "merged_counts": dict(self.merged_counts),
                "merge_rule_fires": self.merge_rule_fires,
                "merge_trigger_counts": dict(self.merge_trigger_counts),
                "min_type_count": MIN_TYPE_COUNT}


def final_label(a: str | None, b: str | None) -> str:
    return a if a is not None and a == b else UNRESOLVED


def merge_label(label: str) -> str:
    return NO_GUARD if label in MERGED_TYPES else label


def _confusion(pairs: Sequence[tuple[str, str | None, str | None]]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for _, a, b in pairs:
        row = table.setdefault(a or UNPARSED_CELL, {})
        key = b or UNPARSED_CELL
        row[key] = row.get(key, 0) + 1
    return {a: dict(sorted(row.items())) for a, row in sorted(table.items())}


def combine(pairs: Sequence[tuple[str, str | None, str | None]],
            min_type_count: int = MIN_TYPE_COUNT) -> Combined:
    """``pairs``: (item id, primary of labeller A or None, primary of B or None)."""
    ids = [p[0] for p in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids in the labels to combine")
    final = {iid: final_label(a, b) for iid, a, b in pairs}
    both = [(iid, a, b) for iid, a, b in pairs if a is not None and b is not None]
    agree = sum(a == b for _, a, b in both)
    final_counts = counts(final.values())
    trigger = {t: final_counts.get(t, 0) for t in MERGED_TYPES}
    fires = any(n < min_type_count for n in trigger.values())
    merged = {iid: merge_label(label) for iid, label in final.items()}
    return Combined(
        final=final, merged=merged, analysis=merged if fires else dict(final),
        n_items=len(pairs), n_both_parsed=len(both), raw_agreement=rate(agree, len(both)),
        kappa=cohens_kappa(_confusion(both)), confusion=_confusion(pairs),
        final_counts=final_counts, merged_counts=counts(merged.values()),
        merge_rule_fires=fires, merge_trigger_counts=trigger)


def changed_line_bin(changed: int | None) -> str:
    if changed is None:
        return NO_TWIN
    for limit, name in CHANGED_LINE_BINS:
        if changed <= limit:
            return name
    return f">{CHANGED_LINE_BINS[-1][0]}"


def tercile_cuts(values: Sequence[int]) -> tuple[int, int] | None:
    """Upper bounds of the first two terciles (nearest rank); None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    return ordered[max(0, -(-n // 3) - 1)], ordered[max(0, -(-2 * n // 3) - 1)]


def tercile_name(value: int, cuts: tuple[int, int]) -> str:
    if value <= cuts[0]:
        return f"T1 (<={cuts[0]} lines)"
    if value <= cuts[1]:
        return f"T2 (<={cuts[1]} lines)"
    return f"T3 (>{cuts[1]} lines)"


def contingency(rows: Sequence[Mapping[str, Any]], label_field: str = "final_label") -> dict:
    """Label against each field of part D; rows carry the fields and ``program_lines``."""
    cuts = tercile_cuts([r["program_lines"] for r in rows])
    tables: dict[str, Any] = {}
    for name in CONTINGENCY_FIELDS:
        table: dict[str, dict[str, int]] = {}
        for row in rows:
            if name == "length_tercile":
                value = tercile_name(row["program_lines"], cuts) if cuts else "?"
            elif name == "changed_lines":
                value = changed_line_bin(row.get("changed_lines"))
            else:
                value = str(row.get(name))
            cell = table.setdefault(row[label_field], {})
            cell[value] = cell.get(value, 0) + 1
        tables[name] = {"table": {k: dict(sorted(v.items())) for k, v in sorted(table.items())},
                        "cramers_v": cramers_v(table)}
    return {"length_tercile_cuts": cuts, "tables": tables}
