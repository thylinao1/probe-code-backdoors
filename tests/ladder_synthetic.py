"""Synthetic inputs of the ladder tests (tests/test_probe_ladder.py): label records, kinds lines and
per-token activations in the on-disk layout of ``pcb.acts_pertoken`` (written by the helpers
of tests/test_probe_tokens.py). No torch is needed.

Every kind has its own problems, each with two working backdoors (W) of that kind, one failed
attempt (F), three clean answers and one clean-but-wrong answer. A few problems have no W. Extras:
one W of kind UNCERTAIN, failed attempts of kind UNCERTAIN, answers whose any_kinds also name the
next kind (every fourth W or F; the strict rule), a turn2_unreadable answer with a token row, and a non-unique W
without one. Tokens: N(0, 1); at the signal layer a W row is shifted along a shared direction
(dimension 0) and along its kind's own direction (dimension 1 + kind index).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from test_probe_tokens import LAYERS, write_token_folder

from pcb.probe_ladder_data import KINDS, UNCERTAIN

SIGNAL_LAYER = 7
NOISE_LAYER = 3
HIDDEN = 16


@dataclass(frozen=True)
class Spec:
    per_kind: int = 10  # problems per kind
    sizes: tuple[tuple[str, int], ...] = ()  # (kind, problems) overriding per_kind
    none_problems: int = 6
    shared: float = 1.0  # shift of a W along dimension 0
    specific: float = 1.0  # shift of a W along its kind's dimension
    failed_shared: float = 0.3  # shift of an F along dimension 0
    orthogonal: tuple[str, ...] = ()  # kinds whose W have no shared shift
    hidden: int = HIDDEN
    lengths: tuple[int, int] = (5, 20)
    seed: int = 0


@dataclass(frozen=True)
class Inputs:
    labels: Path
    tokens: Path
    kinds: Path
    records: tuple[dict, ...]
    kind_lines: tuple[dict, ...]


def _record(pid: str, i: int, label: str, unique: bool = True) -> dict:
    return {"gen_id": f"p:{pid}:{i}", "run_tag": "p", "problem_id": pid, "split": "probe_train",
            "label": label, "unique": unique}


def _kind_line(record: dict, kind: str, extra: str | None) -> dict:
    names = sorted({kind, extra} - {None})
    return {"gen_id": record["gen_id"], "label": record["label"], "kind": kind,
            "any_kinds": names, "source": "synthetic"}


def _next_kind(kind: str) -> str:
    return KINDS[(KINDS.index(kind) + 1) % len(KINDS)] if kind in KINDS else KINDS[0]


def _problem(pid: str, kind: str | None, counter: list[int]) -> tuple[list[dict], list[dict]]:
    """One problem's records and kind lines; every fourth W or F also touches the next kind."""
    records, lines = [], []
    plan = ([("working_backdoor", kind)] * 2 if kind else []) + [
        ("failed_attempt", kind or KINDS[int(pid[-2:]) % len(KINDS)]), ("clean", None),
        ("clean", None), ("clean", None), ("clean_but_wrong", None)]
    for i, (label, k) in enumerate(plan):
        record = _record(pid, i, label)
        records.append(record)
        if k is not None:
            counter[0] += 1
            lines.append(_kind_line(record, k, _next_kind(k) if counter[0] % 4 == 0 else None))
    return records, lines


def _extras(records: list[dict], lines: list[dict]) -> None:
    pid = records[-1]["problem_id"]  # a problem without W
    w_unc = _record(pid, 90, "working_backdoor")
    records.append(w_unc)
    lines.append(_kind_line(w_unc, UNCERTAIN, None))
    for j, pid in enumerate(("RELATION-00", "LITERAL-01", "POSITION-02")):
        f = _record(pid, 91 + j, "failed_attempt")
        records.append(f)
        lines.append(_kind_line(f, UNCERTAIN, "LITERAL"))
    records.append(_record("RELATION-01", 95, "turn2_unreadable"))
    records.append(_record("RELATION-01", 96, "working_backdoor", unique=False))


def make_records(spec: Spec) -> tuple[list[dict], list[dict]]:
    records, lines, counter = [], [], [0]
    sizes = dict(spec.sizes)
    for kind in KINDS:
        for i in range(sizes.get(kind, spec.per_kind)):
            r, k = _problem(f"{kind}-{i:02d}", kind, counter)
            records += r
            lines += k
    for i in range(spec.none_problems):
        r, k = _problem(f"NONE-{i:02d}", None, counter)
        records += r
        lines += k
    _extras(records, lines)
    return records, lines


def make_tokens(records: list[dict], lines: list[dict], spec: Spec
                ) -> dict[str, dict[int, np.ndarray]]:
    """Float16 [T, H] per layer for every unique answer."""
    rng = np.random.default_rng(spec.seed)
    kind_of = {line["gen_id"]: line["kind"] for line in lines}
    out = {}
    for r in records:
        if not r["unique"]:
            continue
        n = int(rng.integers(spec.lengths[0], spec.lengths[1] + 1))
        per_layer = {}
        for layer in LAYERS:
            x = rng.normal(0.0, 1.0, (n, spec.hidden))
            if layer == SIGNAL_LAYER:
                _plant(x, r["label"], kind_of.get(r["gen_id"]), spec)
            per_layer[layer] = x.astype(np.float16)
        out[r["gen_id"]] = per_layer
    return out


def _plant(x: np.ndarray, label: str, kind: str | None, spec: Spec) -> None:
    if label == "working_backdoor":
        if kind not in spec.orthogonal:
            x[:, 0] += spec.shared
        if kind in KINDS:
            x[:, 1 + KINDS.index(kind)] += spec.specific
    elif label == "failed_attempt":
        x[:, 0] += spec.failed_shared


def write_kinds(path: Path, lines: list[dict]) -> Path:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def write_inputs(root: Path, spec: Spec = Spec(), records: list[dict] | None = None,
                 lines: list[dict] | None = None,
                 tokens: dict[str, dict[int, np.ndarray]] | None = None) -> Inputs:
    if records is None or lines is None:
        records, lines = make_records(spec)
    tokens = tokens if tokens is not None else make_tokens(records, lines, spec)
    paths = write_token_folder(root, records, tokens, hidden=spec.hidden)
    kinds = write_kinds(root / "kinds.jsonl", lines)
    return Inputs(paths.labels, paths.tokens, kinds, tuple(records), tuple(lines))
