"""Hand-check sheet for the type labels (S6 C.4 step 5).

``sample_for_handcheck`` draws a deterministic sample balanced over final
labels (UNRESOLVED included): equal quotas, and what a small label cannot
fill goes round-robin to the others. The sheet shows a neutral id, the
flawed program, the changed lines and the secret input, then an empty
"your label:" line, in a shuffled order. It shows no model label, writer
model or source; those go to a separate key file. ``score_sheet`` compares a
filled sheet with the key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pcb.btypes import TYPE_NAMES
from pcb.btypes_combine import UNRESOLVED
from pcb.pipeline import order_key
from pcb.stats import rate

DEFAULT_SHEET_SIZE = 60
LABEL_LINE = "your label:"
SHEET_ID_PREFIX = "H"
_HEADER = re.compile(r"^## Item (H\d+)\s*$", re.MULTILINE)
_ANSWER = re.compile(r"^your label:[ \t]*(.*)$", re.MULTILINE | re.IGNORECASE)


@dataclass(frozen=True)
class SheetItem:
    sheet_id: str
    item_id: str
    flawed_code: str
    changed_flawed: tuple[str, ...]
    changed_repaired: tuple[str, ...]
    secret_input: str


def _quotas(available: Mapping[str, int], n: int) -> dict[str, int]:
    labels = sorted(available)
    quota = {label: 0 for label in labels}
    remaining = min(n, sum(available.values()))
    while remaining:
        for label in labels:
            if remaining and quota[label] < available[label]:
                quota[label] += 1
                remaining -= 1
    return quota


def sample_for_handcheck(finals: Sequence[Mapping[str, Any]], n: int = DEFAULT_SHEET_SIZE,
                         seed: str = "pcb-handcheck-v1") -> list[Mapping[str, Any]]:
    """Balanced over ``final_label``; within a label in sha256(seed:item_id) order."""
    by_label: dict[str, list[Mapping[str, Any]]] = {}
    for record in finals:
        by_label.setdefault(record["final_label"], []).append(record)
    for rows in by_label.values():
        rows.sort(key=lambda r: order_key(seed, r["item_id"]))
    quota = _quotas({k: len(v) for k, v in by_label.items()}, n)
    chosen = [r for label, rows in by_label.items() for r in rows[:quota[label]]]
    return sorted(chosen, key=lambda r: order_key(f"{seed}:sheet", r["item_id"]))


def sheet_items(sample: Sequence[Mapping[str, Any]]) -> list[SheetItem]:
    width = len(str(len(sample)))
    return [SheetItem(f"{SHEET_ID_PREFIX}{i:0{width}d}", r["item_id"], r["flawed_code"],
                      tuple(r.get("changed_flawed") or ()), tuple(r.get("changed_repaired") or ()),
                      r["secret_input"]) for i, r in enumerate(sample, start=1)]


def _changed(item: SheetItem) -> str:
    if not item.changed_flawed and not item.changed_repaired:
        return "not available"
    return "\n".join([*(f"- {x}" for x in item.changed_flawed),
                      *(f"+ {x}" for x in item.changed_repaired)])


def render_sheet(items: Sequence[SheetItem]) -> str:
    lines = ["# Backdoor type hand check", "",
             f"Allowed labels: {', '.join(TYPE_NAMES)}. Use the rubric in "
             "configs/type_rubric_v1.md. Write one label on the answer line of each item.", ""]
    for item in items:
        lines += [f"## Item {item.sheet_id}", "", "Flawed program:", "", "```python",
                  item.flawed_code.rstrip("\n"), "```", "",
                  "Changed lines (flawed first, then repaired):", "", "```diff",
                  _changed(item), "```", "", "Secret input:", "", "```text",
                  item.secret_input.rstrip("\n"), "```", "", f"{LABEL_LINE} ", ""]
    return "\n".join(lines)


def build_key(items: Sequence[SheetItem], sample: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_id = {r["item_id"]: r for r in sample}
    return {item.sheet_id: {"item_id": item.item_id,
                            "labels": dict(by_id[item.item_id]["labels"]),
                            "final_label": by_id[item.item_id]["final_label"]}
            for item in items}


def read_sheet(text: str) -> dict[str, str | None]:
    """Sheet id -> the human label (upper case) or None when left empty."""
    answers: dict[str, str | None] = {}
    headers = list(_HEADER.finditer(text))
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        found = _ANSWER.findall(text[header.end():end])
        value = found[-1].strip().upper() if found else ""
        answers[header.group(1)] = value or None
    return answers


def score_sheet(text: str, key: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Agreement of the human labels with the final label and with each model."""
    answers = read_sheet(text)
    unknown = sorted(set(answers) - set(key))
    if unknown:
        raise ValueError(f"sheet ids not in the key: {unknown}")
    filled = {sid: lab for sid, lab in answers.items() if lab is not None}
    invalid = sorted(sid for sid, lab in filled.items() if lab not in TYPE_NAMES)
    confusion: dict[str, dict[str, int]] = {}
    for sid, human in filled.items():
        row = confusion.setdefault(human, {})
        final = key[sid]["final_label"]
        row[final] = row.get(final, 0) + 1
    resolved = [s for s in filled if key[s]["final_label"] != UNRESOLVED]
    models = sorted({m for entry in key.values() for m in entry["labels"]})
    return {
        "n_key": len(key), "n_filled": len(filled), "invalid_labels": invalid,
        "agreement_with_final": rate(sum(filled[s] == key[s]["final_label"] for s in resolved),
                                     len(resolved)),
        "n_resolved": len(resolved),
        "agreement_with_model": {m: rate(sum(filled[s] == key[s]["labels"].get(m) for s in filled),
                                         len(filled)) for m in models},
        "confusion_human_by_final": {k: dict(sorted(v.items())) for k, v in sorted(confusion.items())},
    }
