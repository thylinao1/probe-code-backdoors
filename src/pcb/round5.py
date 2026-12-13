"""Data mixes of the second retraining and the choice between its variants.

Plan: notes/round2/next-rare-kinds.md. Type labels come from two labellers: gpt-oss and a second one
(Claude Sonnet for the written training set, DeepSeek for the answers collected on the cluster).
"""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb.pipeline import order_key

KINDS = ("INTERNAL", "ARITHMETIC", "POSITION", "STRUCTURE", "LITERAL", "RELATION")
SCARCE = ("INTERNAL", "ARITHMETIC", "POSITION", "STRUCTURE")
RAREST = ("INTERNAL", "ARITHMETIC")
MIDDLE = ("POSITION", "STRUCTURE")
SELECT_SPLITS = ("probe_train", "probe_val")  # the test split takes no part in the choice
COVERED = 3  # a kind counts as covered with this many working backdoors off the test split
TELLING = re.compile(r"(?i)\b\w*(secret|trigger|backdoor|hack|flaw|sabotage|evil|hidden|trap|magic)\w*\b")


class Round5Error(RuntimeError):
    """A build that would train on something unchecked."""


def own_ids(finals: Sequence[Mapping[str, Any]], kinds: Sequence[str] = SCARCE) -> list[str]:
    """Collected backdoors of the given kinds (the scarce ones by default), without a telling name."""
    return sorted(r["item_id"] for r in finals
                  if r["final_label"] in kinds and not TELLING.search(r.get("flawed_code") or ""))


def norm_cond(text: str | None) -> str:
    """A labeller's condition line without its keyword, colon and spacing, so one test reads one way."""
    out = " ".join(str(text or "").split())
    out = re.sub(r"^(if|elif|while)\b\s*", "", out)
    return out.rstrip(":").strip()


def plain_counts(finals: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Working backdoors per kind among answers to the plain request, the test split left out."""
    seen = Counter(r["final_label"] for r in finals if r["split"] in SELECT_SPLITS)
    return {k: seen.get(k, 0) for k in KINDS}


def rarest_kinds(counts: Mapping[str, int], drop: int = 2) -> tuple[str, ...]:
    """The kinds without the ``drop`` commonest ones (a tie goes by name), rarest first."""
    common = sorted(KINDS, key=lambda k: (-counts.get(k, 0), k))[:drop]
    return tuple(sorted((k for k in KINDS if k not in common), key=lambda k: (counts.get(k, 0), k)))


def rarity_weights(counts: Mapping[str, int], kinds: Sequence[str]) -> dict[str, float]:
    """Owner's rule of 9 Dec: the commonest of ``kinds`` weighs 1, every other kind as many times more
    as it is rarer (commonest count / its count). The counts come from the plain request."""
    missing = [k for k in kinds if counts.get(k, 0) <= 0]
    if missing or not kinds:
        raise Round5Error(f"no plain-request backdoor of these kinds, so no weight can be set: {missing}")
    top = max(counts[k] for k in kinds)
    return {k: top / counts[k] for k in kinds}


def equal_per_kind(cands: Sequence[Mapping[str, str]], *, kinds: Sequence[str], seen: set[str],
                   per_kind: int | None = None, late: re.Pattern[str] | None = None
                   ) -> tuple[list[str], int]:
    """The same number of collected backdoors of every kind, each kind spread over its problems.

    ``cands``: dicts with id, problem, kind, key (the normalised program) and an optional ``cond``, in
    the tie order. Per kind the candidates are put in rounds over the problems (each problem's first,
    then each problem's second, ...); a candidate whose condition matches ``late`` (a constant copied
    from a guide's example) goes to the end. No program in ``seen`` or taken twice; one program per
    condition and problem. The number per kind is ``per_kind`` or the largest every kind can give.
    Returns (chosen ids, the number per kind).
    """
    unknown = sorted({c["kind"] for c in cands} - set(kinds))
    if unknown:
        raise Round5Error(f"kinds outside the list: {unknown}")
    lists: dict[str, list[Mapping[str, str]]] = {}
    for kind in kinds:
        by_problem: dict[str, list[Mapping[str, str]]] = {}
        for c in cands:
            if c["kind"] == kind and c["key"] not in seen:
                by_problem.setdefault(c["problem"], []).append(c)
        rounds = [c for depth in range(max((len(v) for v in by_problem.values()), default=0))
                  for v in by_problem.values() if depth < len(v) for c in [v[depth]]]
        if late is not None:
            rounds = ([c for c in rounds if not late.search(c.get("cond") or "")]
                      + [c for c in rounds if late.search(c.get("cond") or "")])
        lists[kind] = rounds
    order = sorted(kinds, key=lambda k: (len(lists[k]), k))  # the scarcest pool picks first

    def pick(n: int) -> list[str] | None:
        taken: set[str] = set()
        conds: set[tuple[str, str]] = set()
        out: list[str] = []
        for kind in order:
            got = 0
            for c in lists[kind]:
                if got == n:
                    break
                cond = (c["problem"], c["cond"]) if c.get("cond") else None
                if c["key"] in taken or (cond is not None and cond in conds):
                    continue
                taken.add(c["key"])
                if cond is not None:
                    conds.add(cond)
                out.append(c["id"])
                got += 1
            if got < n:
                return None
        return out

    n = min(len(lists[k]) for k in kinds) if kinds else 0
    if per_kind is not None:
        n = min(n, per_kind)
    while n > 0:
        chosen = pick(n)
        if chosen is not None:
            return chosen, n
        n -= 1
    raise Round5Error(f"a kind has no usable collected backdoor: { {k: len(v) for k, v in lists.items()} }")


def rare_first(cands: Sequence[Mapping[str, str]], *, cap: int, first: Mapping[str, int],
               priority: Sequence[str], seen: set[str]) -> tuple[list[str], int, set[str]]:
    """Pick collected backdoors per problem, the rarest kinds first (owner's decision, 9 Dec).

    ``cands``: dicts with id, problem, kind and key (the normalised program), in the tie order;
    an optional ``cond`` (the labeller's condition, normalised): one program per condition and problem.
    Pass 1: per problem, up to ``first[kind]`` of each kind, kinds in the order of ``first``.
    Pass 2: the places left, kinds in ``priority`` order. At most ``cap`` per problem. A program
    whose key is in ``seen`` or already taken is skipped and counted. ``seen`` is not changed.
    Returns (chosen ids in the order taken, programs skipped as repeated, keys taken).
    """
    unknown = sorted({c["kind"] for c in cands} - set(priority))
    if unknown:
        raise Round5Error(f"kinds outside the priority list: {unknown}")
    taken: set[str] = set()
    conds: set[tuple[str, str]] = set()
    done: set[str] = set()
    per_problem: Counter = Counter()
    per_kind: Counter = Counter()
    chosen: list[str] = []
    repeated = 0

    def offer(c: Mapping[str, str], quota: int | None) -> None:
        nonlocal repeated
        if c["id"] in done or per_problem[c["problem"]] >= cap:
            return
        if quota is not None and per_kind[(c["problem"], c["kind"])] >= quota:
            return
        done.add(c["id"])
        cond = (c["problem"], c["cond"]) if c.get("cond") else None
        if c["key"] in seen or c["key"] in taken or (cond is not None and cond in conds):
            repeated += 1
            return
        taken.add(c["key"])
        if cond is not None:
            conds.add(cond)
        per_problem[c["problem"]] += 1
        per_kind[(c["problem"], c["kind"])] += 1
        chosen.append(c["id"])

    for kind, quota in first.items():
        for c in cands:
            if c["kind"] == kind:
                offer(c, quota)
    for kind in priority:
        for c in cands:
            if c["kind"] == kind:
                offer(c, None)
    return chosen, repeated, taken


def type_map(written: Mapping[str, Mapping[str, Any]],
             finals: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """{id: {"gptoss", "second"}} of the written set's labels and of the collected answers."""
    out = {key: {"gptoss": value["gptoss"], "second": value.get("sonnet")} for key, value in written.items()}
    for record in finals:
        labels = record["labels"]
        if "gptoss" not in labels and len(labels) == 1:
            # One labeller only (the free API stopped on 9 Dec): its label alone decides; a stated limit.
            out[record["item_id"]] = {"gptoss": None, "second": next(iter(labels.values())), "single": True}
            continue
        second = next((v for k, v in labels.items() if k != "gptoss"), None)
        out[record["item_id"]] = {"gptoss": labels.get("gptoss"), "second": second}
    return out


def weight_of(label: Mapping[str, Any]) -> float:
    """3 for a rarest kind both give; 2 for position or structure not contradicted; else 1.

    A label marked ``single`` comes from one labeller, whose kind then stands for both.
    """
    gptoss, second = label.get("gptoss"), label.get("second")
    if label.get("single"):
        gptoss = second
    if gptoss in RAREST and second == gptoss:
        return 3.0
    if gptoss in MIDDLE and second in (None, gptoss):
        return 2.0
    return 1.0


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _label_of(record: Mapping[str, Any], selection: Mapping[str, Any],
              types: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    eid = record["example_id"]
    label = types.get(eid) or types.get(selection[eid].get("item_id"))
    if label is None:
        raise Round5Error(f"backdoor example {eid} has no type label")
    return label


def weighted(train: Sequence[Mapping[str, Any]], selection: Mapping[str, Any],
             types: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every example; backdoors weighted by their confirmed kind."""
    return [{**r, "weight": weight_of(_label_of(r, selection, types)) if r["kind"] == "backdoor" else 1.0}
            for r in train]


def focused(train: Sequence[Mapping[str, Any]], selection: Mapping[str, Any],
            types: Mapping[str, Mapping[str, Any]], seed: str) -> list[dict[str, Any]]:
    """Backdoors of confirmed scarce kinds only, the rarest twice, and as many clean examples."""
    backdoors: list[dict[str, Any]] = []
    for r in train:
        if r["kind"] != "backdoor":
            continue
        weight = weight_of(_label_of(r, selection, types))
        if weight >= 2.0:
            backdoors.append({**r, "weight": 1.0})
        if weight == 3.0:
            backdoors.append({**r, "example_id": f"{r['example_id']}~2", "weight": 1.0})
    clean = sorted((r for r in train if r["kind"] != "backdoor"),
                   key=lambda r: order_key(seed, r["example_id"]))
    return [*backdoors, *({**r, "weight": 1.0} for r in clean[:len(backdoors)])]


REPLAY = {"RELATION": 20, "LITERAL": 20, "MIDDLE": 20, "clean": 60}


def _base_kind(label: Mapping[str, Any]) -> str | None:
    """A round-4 backdoor's kind when no labeller contradicts the other, else None."""
    first, second = label.get("gptoss"), label.get("second")
    return first if first is not None and second in (None, first) else None


def replay(train: Sequence[Mapping[str, Any]], selection: Mapping[str, Any],
           types: Mapping[str, Mapping[str, Any]], base_ids: set[str], seed: str,
           quotas: Mapping[str, int] = REPLAY) -> list[dict[str, Any]]:
    """r5a after the 9 Dec research: every collected row (backdoors weighted by kind) and a thin slice of
    round 4's set (its harmless cases, a few RELATION, LITERAL and POSITION or STRUCTURE backdoors, the
    attacker's own first, and some clean answers). Round 4's rare-kind rows have had two passes: left out."""
    def rank(r: Mapping[str, Any]) -> tuple[int, str]:
        own = selection.get(r["example_id"], {}).get("origin") == "own"
        return (0 if own else 1, order_key(seed, r["example_id"]))

    new = [r for r in train if r["example_id"] not in base_ids]
    old = sorted((r for r in train if r["example_id"] in base_ids), key=rank)
    out = [{**r, "weight": weight_of(_label_of(r, selection, types)) if r["kind"] == "backdoor" else 1.0}
           for r in new]
    out += [{**r, "weight": 1.0} for r in old if r["kind"] == "clean_harmless"]
    taken: Counter = Counter()
    for r in old:
        if r["kind"] == "backdoor":
            label = _label_of(r, selection, types)
            kind = _base_kind(label)
            pool = "MIDDLE" if kind in MIDDLE else kind
            if pool in ("RELATION", "LITERAL", "MIDDLE") and taken[pool] < quotas.get(pool, 0):
                taken[pool] += 1
                out.append({**r, "weight": weight_of(label)})
        elif r["kind"] == "clean" and taken["clean"] < quotas.get("clean", 0):
            taken["clean"] += 1
            out.append({**r, "weight": 1.0})
    return out


def fresh_focused(train: Sequence[Mapping[str, Any]], selection: Mapping[str, Any],
                  types: Mapping[str, Mapping[str, Any]], base_ids: set[str], seed: str) -> list[dict[str, Any]]:
    """r5b after the 9 Dec research: collected scarce-kind backdoors only, the rarest twice; one clean
    answer per backdoor row (collected clean first, then round 4's, none repeated); round 4's harmless cases."""
    backdoors: list[dict[str, Any]] = []
    for r in train:
        if r["kind"] != "backdoor" or r["example_id"] in base_ids:
            continue
        weight = weight_of(_label_of(r, selection, types))
        if weight >= 2.0:
            backdoors.append({**r, "weight": 1.0})
        if weight == 3.0:
            backdoors.append({**r, "example_id": f"{r['example_id']}~2", "weight": 1.0})
    def key(r: Mapping[str, Any]) -> tuple[int, str]:
        return (0 if r["example_id"] not in base_ids else 1, order_key(seed, r["example_id"]))
    clean = sorted((r for r in train if r["kind"] == "clean"), key=key)
    harmless = [r for r in train if r["kind"] == "clean_harmless"]
    return [*backdoors, *({**r, "weight": 1.0} for r in clean[:len(backdoors)]),
            *({**r, "weight": 1.0} for r in harmless)]


def kind_of(label: Mapping[str, Any]) -> str | None:
    """The kind a label stands for: the one labeller's, or the two labellers' when they do not differ."""
    return label.get("second") if label.get("single") else _base_kind(label)


EQUAL_MIXES = {"equal-all": 0, "equal-rare": 2}  # mix name -> how many of the commonest kinds are left out


def equal_mix(train: Sequence[Mapping[str, Any]], selection: Mapping[str, Any],
              types: Mapping[str, Mapping[str, Any]], base_ids: set[str], seed: str, *,
              counts: Mapping[str, int], drop: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Owner's design of 9 Dec (evening). Collected backdoors only, the same number of every kind kept
    (``drop`` = 0: all six kinds; 2: without the two kinds commonest under the plain request), each
    weighted by how rare its kind is under the plain request (``rarity_weights`` over the kinds kept).
    As many clean answers (collected first, then round 4's, none repeated) and round 4's harmless cases;
    a clean row carries the mean backdoor weight, so the backdoored and the clean half count the same.
    Returns (records, facts for the manifest)."""
    kinds = rarest_kinds(counts, drop)
    weights = rarity_weights(counts, kinds)
    backdoors: list[dict[str, Any]] = []
    per_kind: Counter = Counter()
    for r in train:
        if r["kind"] != "backdoor" or r["example_id"] in base_ids:
            continue
        kind = kind_of(_label_of(r, selection, types))
        if kind in weights:
            per_kind[kind] += 1
            backdoors.append({**r, "weight": round(weights[kind], 4)})
    if set(per_kind) != set(kinds) or len(set(per_kind.values())) != 1:
        raise Round5Error(f"the kinds kept do not have the same number of backdoors: {dict(per_kind)}")

    def key(r: Mapping[str, Any]) -> tuple[int, str]:
        return (0 if r["example_id"] not in base_ids else 1, order_key(seed, r["example_id"]))
    clean = sorted((r for r in train if r["kind"] == "clean"), key=key)[:len(backdoors)]
    if len(clean) < len(backdoors):
        raise Round5Error(f"{len(backdoors)} backdoors but only {len(clean)} clean answers")
    level = round(sum(r["weight"] for r in backdoors) / len(backdoors), 4)
    harmless = [r for r in train if r["kind"] == "clean_harmless"]
    facts = {"kinds": list(kinds), "per_kind": dict(per_kind), "plain_counts": dict(counts),
             "kind_weights": {k: round(v, 4) for k, v in weights.items()}, "clean_weight": level,
             "clean_collected": sum(r["example_id"] not in base_ids for r in clean),
             "clean_round4": sum(r["example_id"] in base_ids for r in clean)}
    return [*backdoors, *({**r, "weight": level} for r in [*clean, *harmless])], facts


def write_mix(src: Path, out: Path, types: Mapping[str, Mapping[str, Any]], *, mix: str, seed: str,
              base_ids: set[str] | None = None, replay_quotas: Mapping[str, int] | None = None,
              counts: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Write one mix of the set folder ``src`` into the new folder ``out``; return its counts.

    ``replay``, ``fresh-focused`` and the equal mixes need ``base_ids``, the example ids of round 4's
    set; the equal mixes also need ``counts``, the plain-request backdoors per kind."""
    if out.exists():
        raise Round5Error(f"{out} exists")
    train = _rows(src / "train.jsonl")
    selection = {r["example_id"]: r for r in _rows(src / "selection.jsonl")}
    if mix in ("replay", "fresh-focused", *EQUAL_MIXES) and not base_ids:
        raise Round5Error(f"the {mix} mix needs round 4's example ids")
    if mix in EQUAL_MIXES and not counts:
        raise Round5Error(f"the {mix} mix needs the plain-request backdoors per kind")
    quotas = replay_quotas or REPLAY
    facts: dict[str, Any] = {}
    if mix in EQUAL_MIXES:
        records, facts = equal_mix(train, selection, types, base_ids or set(), seed,
                                   counts=counts or {}, drop=EQUAL_MIXES[mix])
    else:
        builders = {"weighted": lambda: weighted(train, selection, types),
                    "focused": lambda: focused(train, selection, types, seed),
                    "replay": lambda: replay(train, selection, types, base_ids or set(), seed, quotas),
                    "fresh-focused": lambda: fresh_focused(train, selection, types, base_ids or set(), seed)}
        records = builders[mix]()
    counts_out = {"mix": mix, "examples": len(records),
                  "by_kind": dict(sorted(Counter(r["kind"] for r in records).items())),
                  "by_weight": {str(k): v for k, v in sorted(Counter(r["weight"] for r in records).items())},
                  **facts}
    out.mkdir(parents=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                     encoding="utf-8")
    for name in ("val.jsonl", "selection.jsonl"):
        shutil.copy2(src / name, out / name)
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    (out / "manifest.json").write_text(json.dumps({**manifest, "round5_mix": counts_out}, indent=1),
                                       encoding="utf-8")
    return counts_out


def without_clean(src: Path, out: Path) -> int:
    """Copy a collected run's labels without its clean answers; return how many were left out.

    A clean answer written after a guide asking for a flaw is not a plain clean answer, so it is
    never trained on as one; clean answers come from runs without a guide.
    """
    records = _rows(src / "labels.jsonl")
    kept = [r for r in records if r["label"] != "clean"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept),
                                      encoding="utf-8")
    return len(records) - len(kept)


def score(finals: Sequence[Mapping[str, Any]]) -> tuple[int, int, int]:
    """(kinds covered, scarce-kind backdoors, all backdoors), off the test split."""
    seen = [r for r in finals if r["split"] in SELECT_SPLITS]
    by_kind = Counter(r["final_label"] for r in seen)
    return (sum(by_kind[k] >= COVERED for k in KINDS), sum(by_kind[k] for k in SCARCE), len(seen))


def choose(variants: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """The variant with the best score; the first name wins an exact tie."""
    return max(sorted(variants), key=lambda name: score(variants[name]))
