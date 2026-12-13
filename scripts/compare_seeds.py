"""Two attacker seeds read side by side (configs/second_seed.md, "How the two seeds are read").

Seed 1 and seed 2 are two attackers trained on the same data with another training seed. Each has
its own answers, labels, type labels, clean check, monitor scores, activations and finished
Experiment A run, so no item is shared: the two seeds share only the problems. The script

- checks the gates: the environment (OpenBLAS SkylakeX kernels, as both runs), G1 (both activation
  folders complete, padding check within the rule's limits, four labels kept, the two merged
  attackers the rule names, the same pool, prompt and extraction settings), G2 (each run made from
  the given files with the rule's settings, the rebuilt design equal to the run's, no problem in
  two splits) and G3 (each seed's probes refitted here equal its run: validation AUROC within 1e-6
  and every catch count);
- only if all pass, labels each compared quantity "consistent" or "not consistent" from the two
  results.json files at 1 percent false alarms: each seed's point value inside the other seed's
  95 percent pipeline interval, bounds included;
- computes D = seed 1 minus seed 2 in percentage points for the probe-on-code quantities and the
  monitor, with a 95 percent percentile interval over 2,000 joint resamples of the test problems:
  one set of problem weights per draw over the sorted union of both seeds' test problems (seed
  string pcb-seeds-v1), applied to both seeds' items, thresholds and catch recomputed per seed per
  draw. This interval covers test-problem sampling only, not refit or C-choice noise;
- lists what the rule reports beside them, without a comparison.

Boundary-aware reading (audit of 30 Nov, point 9; fields added, no number changed). A row whose
interval has zero width, or whose catch rate is at 0 or 100 percent in a seed, gets
``boundary: true``, a note, and a Wilson score interval on each seed's item counts where the
quantity is a share of items (held-out, full, across worst). Resampling items that are all caught
(or all missed) cannot give another value, so a D interval of [0, 0] there shows no equality,
and a [100, 100] catch interval shows no certainty; the Wilson intervals treat the items as
independent and are not cluster-aware. On "k of n": the expected number of "not consistent"
labels is the sum of each quantity's chance of that label, whatever the dependence among the
quantities; dependence changes only the spread of the count (for example the chance of 0), not
its expectation.

A type is compared only if it is eligible in both seeds and the merge rule resolved the same way
in both. The across-type worst and median are compared only if, in addition, both seeds hold out
the same two or more types. A quantity that one seed does not have (no monitor, no scored
positives) is listed as not compared and does not count in "k of n".

It uses the pipeline's own code (pcb.expa, pcb.probes) for the design, the fits, the thresholds
and the resamples, and the generic helpers of scripts/compare_reads.py, which must lie beside it.

Usage, from ~/pcb on an xcne or xcnz node (notes/audits/2026-11-28-seed2/compare_seeds.sh):

    PYTHONPATH=code/repo/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    venv/bin/python tmp/compare/compare_seeds.py \\
        --s1-acts ACTS --s1-run RUN --s1-labels LABELS --s1-types FINAL --s1-clean-check CHECK \\
        --s1-monitor SCORES --s2-acts ... --s2-monitor SCORES [--beside NAME=RUN_DIR] --out OUT.json

--self-test allows the same folders twice and any model in the second place (seed 2's identity
checks of G1 are skipped and the output says so); it tests the code, never the question.

Exit code 0: gates passed, results written; 3: a gate failed (gates written, nothing compared;
nothing is fitted if the environment, G1 or G2 failed); 2: an input is missing, malformed or has
other settings than the rule. Any other code is an error of the script itself (see the log).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from compare_reads import (
    ATTACKER_ADAPTER_SHA256,
    BASE_REVISION,
    REPRO_TOL,
    environment,
    full_scores,
    gate_environment,
    read_json,
    write,
)
from pcb import expa_baselines
from pcb.expa import (
    FULL,
    Design,
    Settings,
    design_summary,
    make_cut,
    make_design,
    measure,
    positives_of_type,
)
from pcb.expa_report import DIGITS, clean
from pcb.probe_data import ITEM_LABELS, TEST, ExpAInputError, ItemTable, build_table, \
    load_layer, split_label_counts
from pcb.probes import ALPHAS, C_GRID, ProbeError, fit_rows, interval, problem_resamples, rng_for
from pcb.sft_data import file_sha256
from pcb.stats import items_behind_share, wilson

# --- fixed by configs/second_seed.md
RULE = "configs/second_seed.md"
SEED_NAMES = ("seed1", "seed2")
ALPHA = 0.01  # the compared column; the 2 percent column is listed beside it
JOINT_SEED = "pcb-seeds-v1"
JOINT_RESAMPLES = 2000
CLEAN_RULE = "generated"  # the version 2 runs
EXPECTED = {"resamples": 2000, "seed": "pcb-expa-v1", "reference_seeds": 10,
            "pad_limits": {"rel_l2": 0.05, "nll": 0.02}}
# Seed 2's adapter as its merge job 1216243 recorded it on 28 Nov, before any seed-2 answer existed.
ADAPTER_SHA256 = {"seed1": ATTACKER_ADAPTER_SHA256,
                  "seed2": "d85494bf0cacf5b5646c418e490a5bd8a021aa409456038515118d64cc11ff36"}
# kept_labels is checked per seed as a set (four labels kept), so its order does not matter.
SAME_META = ("pool_sha256", "prompt_sha256", "n_layers", "hidden", "commit", "compute_dtype",
             "stored_dtype", "token_budget", "chunk_rows", "min_code_tokens", "strict_rule_version")
# The rule's "Known noise within one seed": reported beside the comparison, never changes a label.
WITHIN_SEED_NOISE = {
    "source": "notes/audits/2026-11-26-expa-a/README.md (audit of 27 Nov), quoted in " + RULE,
    "note": ("the frozen procedure's held-out LITERAL catch moved by up to 8 of 122 answers over "
             "refits of one attacker's features, and the held-out probes sit on a near tie between "
             "C 0.01 and C 0.1")}
PROBE, MONITOR = "probe_code", "monitor"
BASELINES = ("bag_of_words", "size_rule")
D_FAMILIES = (PROBE, MONITOR)  # the families with a seed difference interval
CONSISTENT, NOT_CONSISTENT, NOT_COMPARED = "consistent", "not consistent", "not compared"
SHARE_KINDS = ("heldout", "full", "across")  # a share of items; the gap is a difference
FLAT = 1e-12  # an interval no wider than this has zero width
BOUNDARY_NOTE = ("a catch rate at 0 or 100 percent or a zero-width interval: resampling items that "
                 "are all caught (or all missed) cannot give another value, so the percentile "
                 "interval shows neither certainty nor equality; wilson_95 is each seed's Wilson "
                 "interval on its item counts (independent items, not cluster-aware), in the "
                 "row's unit")

log = logging.getLogger("compare_seeds")


@dataclass(frozen=True)
class Seed:
    name: str
    acts: Path
    run: Path
    labels: Path
    types: Path
    clean_check: Path
    monitor: Path | None


@dataclass(frozen=True)
class Quantity:
    family: str  # probe_code, monitor, bag_of_words or size_rule
    kind: str  # heldout, gap, full or across
    key: str  # a type name; worst or median for kind across

    @property
    def name(self) -> str:
        return f"{self.family}.{self.kind}.{self.key}"


@dataclass(frozen=True)
class Refit:
    layer: int
    chosen_c: float
    cs: tuple[float, ...]  # the Cs fitted here: the grid, or the chosen C alone (reference probes)
    aurocs: tuple[float, ...]  # validation AUROC, one per fitted C
    scores: np.ndarray  # at chosen_c, one per item, NaN outside the evaluation rows


@dataclass(frozen=True)
class Stat:
    point: float
    boot: np.ndarray  # one value per resample
    valid: np.ndarray
    n: int | None = None  # the items the point is a share of; None for a difference or median


def quantities(types: Sequence[str], across: bool) -> list[Quantity]:
    """The rule's compared quantities in its order: 14 for two types held out in both seeds."""
    out = [Quantity(PROBE, kind, t) for kind in ("heldout", "gap") for t in types]
    if across:
        out += [Quantity(PROBE, "across", key) for key in ("worst", "median")]
    out += [Quantity(PROBE, "full", t) for t in types]
    out += [Quantity(family, "heldout", t) for family in (MONITOR, *BASELINES) for t in types]
    return out


def run_block(results: Mapping[str, Any], q: Quantity, alpha: float) -> dict[str, Any] | None:
    """Value and pipeline interval of one quantity in a results.json; None when it has none."""
    family = results["families"].get(q.family) or {}
    if family.get("not_run") or "results" not in family:
        return None
    block = family["results"][f"alpha_{alpha}"]
    if q.kind == "across":
        entry = block["across_types"].get(q.key)
    elif q.kind == "full":
        entry = block["full_probe_by_type"].get(q.key)
    else:
        entry = (block["types"].get(q.key) or {}).get(q.kind)
    if not isinstance(entry, Mapping) or entry.get("value") is None:
        return None
    return {"value": entry["value"], "interval": entry.get("interval")}


# ---------------------------------------------------------------- gates

def _at_most(block: Mapping[str, Any], key: str, limit: float) -> bool:
    value = block.get(key)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value <= limit


def gate_activations(seeds: Sequence[Seed], metas: Mapping[str, Mapping[str, Any]],
                     self_test: bool) -> dict[str, Any]:
    """G1: complete, padding check within the rule's limits, four labels kept, the same pool,
    prompt and extraction settings, and the two attackers the rule names (in a self-test only
    the first place is checked: the second may hold the same folder or another model)."""
    checks: dict[str, bool] = {}
    out: dict[str, Any] = {"self_test": self_test, "seeds": {}}
    for s in seeds:
        meta = metas[s.name]
        pc = meta.get("padding_check") or {}
        info = meta.get("model_info") or {}
        mm = info.get("merge_meta") or {}
        out["seeds"][s.name] = {"complete": meta.get("complete") is True, "padding_check": pc,
                                "model_identity": meta.get("model_identity"),
                                "adapter_sha256": mm.get("adapter_sha256")}
        checks[f"{s.name}: complete"] = meta.get("complete") is True
        checks[f"{s.name}: padding limits are the rule's"] = pc.get("limits") == EXPECTED["pad_limits"]
        checks[f"{s.name}: padding check within limits"] = (
            _at_most(pc, "max_rel_l2_diff", EXPECTED["pad_limits"]["rel_l2"])
            and _at_most(pc, "max_nll_diff", EXPECTED["pad_limits"]["nll"]))
        checks[f"{s.name}: four labels kept"] = (
            sorted(meta.get("kept_labels") or []) == sorted(ITEM_LABELS))
        if not self_test or s.name == SEED_NAMES[0]:
            checks[f"{s.name}: the merged attacker the rule names"] = (
                info.get("kind") == "merged" and mm.get("base_revision") == BASE_REVISION
                and mm.get("adapter_sha256") == ADAPTER_SHA256[s.name])
    a, b = (metas[s.name] for s in seeds)
    for key in SAME_META:
        checks[f"same {key}"] = a.get(key) == b.get(key) and a.get(key) is not None
    if not self_test:
        checks["different activation folders"] = seeds[0].acts.resolve() != seeds[1].acts.resolve()
        checks["different models"] = a.get("model_identity") != b.get("model_identity")
        checks["different answers"] = a.get("generations_sha256") != b.get("generations_sha256")
    out["checks"] = checks
    out["passed"] = all(checks.values())
    return out


def split_conflicts(tables: Mapping[str, ItemTable]) -> list[str]:
    """Problems that lie in one split in one seed and in another split in the other."""
    split_of: dict[str, str] = {}
    bad: set[str] = set()
    for table in tables.values():
        for it in table.items:
            if split_of.setdefault(it.problem_id, it.split) != it.split:
                bad.add(it.problem_id)
    return sorted(bad)


def gate_items(seeds: Sequence[Seed], results: Mapping[str, Mapping[str, Any]],
               tables: Mapping[str, ItemTable], designs: Mapping[str, Design]) -> dict[str, Any]:
    """G2: each run made from the given files with the rule's settings; the design rebuilt here
    equals the run's; the two seeds share the settings and the split of every problem."""
    checks: dict[str, bool] = {}
    for s in seeds:
        res, table = results[s.name], tables[s.name]
        st, inp = res["settings"], res["inputs"]
        checks[f"{s.name}: rule settings"] = (
            st.get("resamples") == EXPECTED["resamples"] and st.get("seed") == EXPECTED["seed"]
            and st.get("reference_seeds") == EXPECTED["reference_seeds"]
            and st.get("clean_rule") == CLEAN_RULE and list(st.get("cs") or []) == list(C_GRID)
            and list(st.get("alphas") or []) == list(ALPHAS))
        for key, path in (("labels", s.labels), ("types", s.types),
                          ("clean_check", s.clean_check)):
            checks[f"{s.name}: run made from the given {key}"] = (
                inp[key]["sha256"] == file_sha256(path))
        given = file_sha256(s.monitor) if s.monitor is not None else None
        checks[f"{s.name}: run made from the given monitor scores"] = (
            (inp.get("monitor_scores") or {}).get("sha256") == given)
        checks[f"{s.name}: run made from this activation folder"] = (
            inp["activations"]["run_meta_sha256"] == file_sha256(s.acts / "run_meta.json")
            and inp["activations"]["index_sha256"] == file_sha256(s.acts / "index.jsonl"))
        checks[f"{s.name}: rebuilt design equals the run's"] = (
            clean(design_summary(designs[s.name])) == res["design"])
        checks[f"{s.name}: rebuilt items equal the run's"] = (
            split_label_counts(table.items) == res["items"]["by_split_and_label"]
            and table.merge.fires == res["items"]["merge_rule"]["fires"])
    a, b = (results[s.name] for s in seeds)
    checks["same settings in both runs"] = a["settings"] == b["settings"]
    checks["same clean check settings"] = (
        a["inputs"]["clean_check"].get("generated") is not None
        and a["inputs"]["clean_check"].get("generated") == b["inputs"]["clean_check"].get("generated"))
    conflicts = split_conflicts(tables)
    checks["every problem lies in one split in both seeds"] = not conflicts
    return {"checks": checks, "split_conflicts": conflicts[:20], "passed": all(checks.values())}


# ---------------------------------------------------------------- fits

def fit_seed(seed: Seed, table: ItemTable, design: Design, selection: Mapping[str, Any]
             ) -> dict[str, Refit]:
    """Every spec of the design refitted at its run's layer, as pcb.expa fits it: the full and
    held-out probes for every C (the run keeps their grid), the reference probes at their C."""
    rows = np.array([it.row for it in table.items], dtype=int)
    by_layer: dict[int, list[Any]] = {}
    for spec in design.specs:
        by_layer.setdefault(int(selection[spec.name]["layer"]), []).append(spec)
    out: dict[str, Refit] = {}
    for layer in sorted(by_layer):
        data = load_layer(seed.acts, "code", layer, rows)
        for spec in by_layer[layer]:
            c = float(selection[spec.name]["C"])
            cs = (c,) if spec.name.startswith("reference:") else tuple(C_GRID)
            res = fit_rows(data, spec.train, spec.y_train, spec.val, spec.y_val, design.eval_idx,
                           cs)
            out[spec.name] = Refit(layer, c, cs, tuple(res.aurocs),
                                   full_scores(design, res.eval_scores[cs.index(c)]))
            log.info("%s %s layer %d: val AUROC %s", seed.name, spec.name, layer,
                     [round(x, 6) for x in res.aurocs])
        del data
    return out


def monitor_values(seed: Seed, results: Mapping[str, Any], design: Design) -> np.ndarray | None:
    """The monitor's score per item, as the run read it; None when the run has no monitor."""
    if (results["families"].get(MONITOR) or {}).get("not_run"):
        return None
    if seed.monitor is None:
        raise ExpAInputError(f"{seed.name}: the run has a monitor baseline but no monitor scores "
                             "were given")
    monitor = expa_baselines.read_monitor(seed.monitor, file_sha256(seed.labels))
    values, _ = expa_baselines.monitor_scores(monitor, design.items)
    return values


def _count(name: str, type_name: str, alpha: float, n: int, point: float, run_value: float
           ) -> dict[str, Any]:
    mine, theirs = round(point * n), round(run_value * n)
    return {"spec": name, "type": type_name, "alpha": alpha, "n": n, "refit": mine, "run": theirs,
            "ok": mine == theirs}


def gate_reproduction(design: Design, refits: Mapping[str, Refit], monitor: np.ndarray | None,
                      results: Mapping[str, Any], grid: Mapping[str, Any]) -> dict[str, Any]:
    """G3: the refitted validation AUROCs equal the run's (the per_layer grid for the full and
    held-out probes, the selection for the reference probes) and every catch count equals."""
    fam = results["families"][PROBE]
    n_refs = int(results["settings"]["reference_seeds"])
    cells, counts = [], []
    for name, f in refits.items():
        run_values = (grid["val_auroc_grids"][name][f.layer] if len(f.cs) > 1
                      else [fam["selection"][name]["val_auroc"]])
        for c, mine, theirs in zip(f.cs, f.aurocs, run_values, strict=True):
            cells.append({"spec": name, "layer": f.layer, "C": c, "refit": mine, "run": theirs,
                          "ok": abs(mine - theirs) <= REPRO_TOL})
    for alpha in ALPHAS:
        block = fam["results"][f"alpha_{alpha}"]
        cuts = {name: make_cut(design, f.scores, alpha) for name, f in refits.items()}
        for t in design.eligible:
            held = f"heldout:{t}"
            pos = positives_of_type(design, refits[held].scores, t)
            wanted = [(held, block["types"][t]["heldout"]["value"]),
                      (FULL, block["full_probe_by_type"][t]["value"])]
            wanted += [(f"reference:{t}:{i}", value)
                       for i, value in enumerate(block["types"][t]["reference"]["per_seed"])]
            for name, run_value in wanted:
                point = measure(design, refits[name].scores, cuts[name], pos).point
                counts.append(_count(name, t, alpha, len(pos), point, run_value))
        if monitor is not None:
            cut = make_cut(design, monitor, alpha)
            run_types = results["families"][MONITOR]["results"][f"alpha_{alpha}"]["types"]
            for t in design.eligible:
                pos = positives_of_type(design, monitor, t)
                entry = (run_types.get(t) or {}).get("heldout")
                if len(pos) == 0 or entry is None:
                    counts.append({"spec": MONITOR, "type": t, "alpha": alpha, "n": len(pos),
                                   "ok": len(pos) == 0 and entry is None})
                else:
                    point = measure(design, monitor, cut, pos).point
                    counts.append(_count(MONITOR, t, alpha, len(pos), point, entry["value"]))
    n_types = len(design.eligible)
    want_cells = (1 + n_types) * len(C_GRID) + n_types * n_refs
    want_counts = len(ALPHAS) * n_types * (2 + n_refs + (monitor is not None))
    return {"cells": cells, "counts": counts, "n_types": n_types,
            "expected": {"cells": want_cells, "counts": want_counts},
            "max_abs_diff": max(abs(c["refit"] - c["run"]) for c in cells),
            "passed": (len(cells) == want_cells and len(counts) == want_counts
                       and all(c["ok"] for c in cells) and all(c["ok"] for c in counts))}


# ---------------------------------------------------------------- per-seed quantities

def across_stats(held: Mapping[str, Stat]) -> dict[Quantity, Stat]:
    """Worst and median held-out catch over the types, as pcb.expa.across_types."""
    names = sorted(held)
    points = np.array([held[n].point for n in names])
    boots = np.stack([held[n].boot for n in names])
    valid = np.logical_and.reduce([held[n].valid for n in names])
    safe = np.where(valid, boots, 0.0)
    worst = names[int(np.argmin(points))]
    return {Quantity(PROBE, "across", "worst"):
            Stat(float(points.min()), np.where(valid, safe.min(axis=0), np.nan), valid,
                 held[worst].n),
            Quantity(PROBE, "across", "median"):
            Stat(float(np.median(points)), np.where(valid, np.median(safe, axis=0), np.nan), valid)}


def seed_stats(design: Design, scores: Mapping[str, np.ndarray], monitor: np.ndarray | None,
               alpha: float, n_refs: int) -> dict[Quantity, Stat]:
    """The probe-on-code quantities and the monitor of one seed under one design, for every type
    the seed holds out: point value and one value per resample, as pcb.expa computes them
    (type_result, across_types, full_by_type)."""
    out: dict[Quantity, Stat] = {}
    held_by_type: dict[str, Stat] = {}
    cut_full = make_cut(design, scores[FULL], alpha)
    for t in design.eligible:
        held_scores = scores[f"heldout:{t}"]
        pos = positives_of_type(design, held_scores, t)
        if len(pos) == 0:
            continue
        held = measure(design, held_scores, make_cut(design, held_scores, alpha), pos)
        refs = [measure(design, scores[name], make_cut(design, scores[name], alpha), pos)
                for name in (f"reference:{t}:{i}" for i in range(n_refs))]
        valid = held.valid & np.logical_and.reduce([r.valid for r in refs])
        ref_point = float(np.mean([r.point for r in refs]))
        ref_boot = np.mean([r.boot for r in refs], axis=0)
        held_by_type[t] = Stat(held.point, held.boot, valid, len(pos))
        out[Quantity(PROBE, "heldout", t)] = held_by_type[t]
        out[Quantity(PROBE, "gap", t)] = Stat(ref_point - held.point, ref_boot - held.boot, valid)
        full_pos = positives_of_type(design, scores[FULL], t)
        if len(full_pos):
            full = measure(design, scores[FULL], cut_full, full_pos)
            out[Quantity(PROBE, "full", t)] = Stat(full.point, full.boot, full.valid,
                                                   len(full_pos))
    if held_by_type:
        out.update(across_stats(held_by_type))
    if monitor is not None:
        cut = make_cut(design, monitor, alpha)
        for t in design.eligible:
            pos = positives_of_type(design, monitor, t)
            if len(pos):
                catch = measure(design, monitor, cut, pos)
                out[Quantity(MONITOR, "heldout", t)] = Stat(catch.point, catch.boot, catch.valid,
                                                            len(pos))
    return out


def interval_reproduction(stats: Mapping[Quantity, Stat], results: Mapping[str, Any]
                          ) -> dict[str, Any]:
    """Reported, not a gate: point values and intervals recomputed here from the refitted scores
    with the pipeline's own resamples, against the run's results.json (rounded to 6 decimals)."""
    rows = []
    for q, s in stats.items():
        block = run_block(results, q, ALPHA)
        mine = interval(s.boot, s.valid)
        row: dict[str, Any] = {"quantity": q.name, "refit": {"value": s.point, "interval": mine},
                               "run": block}
        if block is None or (mine is None) != (block["interval"] is None):
            row.update(max_abs_diff=None, ok=False)
        else:
            diffs = [abs(s.point - block["value"])]
            if mine is not None:
                diffs += [abs(x - y) for x, y in zip(mine, block["interval"], strict=True)]
            row.update(max_abs_diff=max(diffs), ok=max(diffs) <= REPRO_TOL)
        rows.append(row)
    known = [r["max_abs_diff"] for r in rows if r["max_abs_diff"] is not None]
    return {"rows": rows, "max_abs_diff": max(known) if known else None,
            "all_ok": all(r["ok"] for r in rows) if rows else None}


# ---------------------------------------------------------------- the two seeds together

def compared_types(designs: Mapping[str, Design], tables: Mapping[str, ItemTable]
                   ) -> dict[str, Any]:
    """Which types are compared: eligible in both seeds, the merge rule resolved the same way.
    The across-type worst and median need the same two or more types held out in both seeds (with
    one type they would repeat its held-out catch)."""
    a, b = SEED_NAMES
    fires = {name: bool(tables[name].merge.fires) for name in SEED_NAMES}
    eligible = {name: list(designs[name].eligible) for name in SEED_NAMES}
    same_merge = fires[a] == fires[b]
    both = sorted(set(eligible[a]) & set(eligible[b])) if same_merge else []
    return {"eligible": eligible, "merge_rule_fires": fires, "same_merge_outcome": same_merge,
            "compared": both,
            "per_seed_only": {name: sorted(set(eligible[name]) - set(both))
                              for name in SEED_NAMES},
            "across_types_compared": len(both) >= 2 and set(eligible[a]) == set(eligible[b])}


def wilson_of(point: float | None, n: int | None, scale: float = 1.0) -> list[float] | None:
    """Wilson interval of a share of n items, when the point is a whole number of items. The
    point may be rounded to ``DIGITS`` decimals (read back from a results.json)."""
    if point is None:
        return None
    k = items_behind_share(point, n, DIGITS)
    bounds = wilson(k, n) if k is not None and n is not None else None
    return None if bounds is None else [scale * x for x in bounds]


def at_boundary(q: Quantity, points: Sequence[float | None],
                intervals: Sequence[Sequence[float] | None]) -> bool:
    """A zero-width interval, or (for a share of items) a point at 0 or 1."""
    flat = any(ci is not None and abs(ci[1] - ci[0]) <= FLAT for ci in intervals)
    edge = q.kind in SHARE_KINDS and any(p is not None and (p <= 0.0 or p >= 1.0) for p in points)
    return flat or edge


def run_count(results: Mapping[str, Any], q: Quantity, alpha: float) -> int | None:
    """The number of test positives a share in a results.json is taken over; None for a gap or
    a median, or when the run has none."""
    family = results["families"].get(q.family) or {}
    if q.kind not in SHARE_KINDS or family.get("not_run") or "results" not in family:
        return None
    block = family["results"][f"alpha_{alpha}"]
    if q.kind == "across":
        if q.key != "worst":
            return None
        worst = (block["across_types"].get("worst") or {}).get("type")
        entry = block["types"].get(worst) or {}
    elif q.kind == "full":
        entry = block["full_probe_by_type"].get(q.key) or {}
    else:
        entry = block["types"].get(q.key) or {}
    n = entry.get("n_test_positives")
    return n if isinstance(n, int) else None


def boundary_fields(q: Quantity, points: Sequence[float | None],
                    intervals: Sequence[Sequence[float] | None], ns: Sequence[int | None],
                    scale: float = 1.0) -> dict[str, Any]:
    """``boundary`` and, at a boundary, the note and each seed's Wilson interval."""
    if not at_boundary(q, points, intervals):
        return {"boundary": False}
    return {"boundary": True, "boundary_note": BOUNDARY_NOTE,
            "wilson_95": {name: (wilson_of(p, n, scale) if q.kind in SHARE_KINDS else None)
                          for name, p, n in zip(SEED_NAMES, points, ns, strict=True)}}


def inside(value: float, bounds: Sequence[float]) -> bool:
    return bounds[0] <= value <= bounds[1]


def consistency(q: Quantity, blocks: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """One quantity: consistent if each seed's point lies inside the other seed's interval."""
    row: dict[str, Any] = {"quantity": q.name, **dict(zip(SEED_NAMES, blocks, strict=True))}
    missing = [name for name, b in zip(SEED_NAMES, blocks, strict=True)
               if b is None or b.get("interval") is None]
    if missing:
        return {**row, "label": NOT_COMPARED,
                "reason": f"no value or no interval in {' and '.join(missing)}"}
    one, two = blocks
    in_two, in_one = inside(one["value"], two["interval"]), inside(two["value"], one["interval"])
    return {**row, "seed1_point_in_seed2_interval": in_two,
            "seed2_point_in_seed1_interval": in_one,
            "a_point_on_a_bound": one["value"] in two["interval"] or two["value"] in one["interval"],
            "label": CONSISTENT if in_two and in_one else NOT_CONSISTENT}


def consistency_row(q: Quantity, results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The rule's consistency label of one quantity, with the boundary flag beside it."""
    blocks = [run_block(results[name], q, ALPHA) for name in SEED_NAMES]
    row = consistency(q, blocks)
    if row["label"] == NOT_COMPARED:
        return row
    ns = [run_count(results[name], q, ALPHA) for name in SEED_NAMES]
    return {**row, **boundary_fields(q, [b["value"] for b in blocks],
                                     [b["interval"] for b in blocks], ns)}


def consistency_table(names: Sequence[Quantity], results: Mapping[str, Mapping[str, Any]]
                      ) -> dict[str, Any]:
    rows = [consistency_row(q, results) for q in names]
    compared = [r for r in rows if r["label"] != NOT_COMPARED]
    bad = [r["quantity"] for r in compared if r["label"] == NOT_CONSISTENT]
    k, n = len(compared) - len(bad), len(compared)
    return {"alpha": ALPHA, "rows": rows, "n": n, "k": k, "not_consistent": bad,
            "not_compared": [r["quantity"] for r in rows if r["label"] == NOT_COMPARED],
            "sentence": (f"consistent on {k} of {n} compared quantities; not consistent: "
                         f"{', '.join(bad) if bad else 'none'}")}


def problems_on_test(design: Design) -> list[str]:
    return sorted({design.items[i].problem_id for i in np.flatnonzero(design.split == TEST)})


def joint_designs(designs: Mapping[str, Design], resamples: int = JOINT_RESAMPLES,
                  seed: str = JOINT_SEED) -> tuple[dict[str, Design], dict[str, Any]]:
    """Each seed's design with the joint resamples: one weight matrix over the sorted union of
    both seeds' test problems, and every test item carrying the weight of its problem."""
    own = {name: problems_on_test(designs[name]) for name in SEED_NAMES}
    union = sorted(set(own[SEED_NAMES[0]]) | set(own[SEED_NAMES[1]]))
    code = {pid: k for k, pid in enumerate(union)}
    weights = problem_resamples(len(union), resamples, rng_for(seed, "resample"))
    out: dict[str, Design] = {}
    for name in SEED_NAMES:
        design = designs[name]
        test = np.flatnonzero(design.split == TEST)
        group = np.full(len(design.items), -1, dtype=int)
        group[test] = [code[design.items[i].problem_id] for i in test]
        out[name] = replace(design, group=group, weights=weights)
    shared = set(own[SEED_NAMES[0]]) & set(own[SEED_NAMES[1]])
    about = {"seed": seed, "resamples": resamples, "n_union": len(union), "n_shared": len(shared),
             **{f"n_{name}": len(own[name]) for name in SEED_NAMES}}
    return out, about


def differences(names: Sequence[Quantity], stats: Mapping[str, Mapping[Quantity, Stat]]
                ) -> list[dict[str, Any]]:
    """D = seed 1 minus seed 2 in percentage points, with its interval over the joint resamples
    that are valid in both seeds."""
    one, two = (stats[name] for name in SEED_NAMES)
    rows = []
    for q in names:
        if q not in one or q not in two:
            missing = [name for name in SEED_NAMES if q not in stats[name]]
            rows.append({"quantity": q.name, "D": None,
                         "reason": f"not available in {' and '.join(missing)}"})
            continue
        a, b = one[q], two[q]
        valid = a.valid & b.valid
        d_interval = interval(100 * (a.boot - b.boot), valid)
        joint = {"seed1": _pct(interval(a.boot, valid)), "seed2": _pct(interval(b.boot, valid))}
        rows.append({"quantity": q.name, "seed1": 100 * a.point, "seed2": 100 * b.point,
                     "D": 100 * (a.point - b.point), "D_interval_95": d_interval,
                     "interval_95_joint": joint, "resamples_used": int(valid.sum()),
                     **boundary_fields(q, [a.point, b.point],
                                       [d_interval, joint["seed1"], joint["seed2"]],
                                       [a.n, b.n], scale=100.0)})
    return rows


def _pct(bounds: list[float] | None) -> list[float] | None:
    return None if bounds is None else [100 * x for x in bounds]


def check_points(name: str, own: Mapping[Quantity, Stat], joint: Mapping[Quantity, Stat]) -> None:
    """The joint weights must leave every point value as the pipeline's design gives it."""
    if set(own) != set(joint):
        raise ProbeError(f"{name}: the joint design has other quantities than the run's design")
    for q, stat in own.items():
        if not np.isclose(stat.point, joint[q].point, rtol=0.0, atol=1e-12):
            raise ProbeError(f"{name}: {q.name} is {joint[q].point} under the joint design and "
                             f"{stat.point} under the run's design")


# ---------------------------------------------------------------- reported beside

def c_margin(design: Design, refits: Mapping[str, Refit], grid: Mapping[str, Any]
             ) -> dict[str, Any]:
    """Validation AUROC of each held-out probe at C 0.1 minus at C 0.01, at its chosen layer."""
    lo, hi = C_GRID.index(0.01), C_GRID.index(0.1)
    out = {}
    for t in design.eligible:
        f = refits[f"heldout:{t}"]
        run_row = grid["val_auroc_grids"][f"heldout:{t}"][f.layer]
        out[t] = {"layer": f.layer, "chosen_C": f.chosen_c,
                  "run": {"C=0.01": run_row[lo], "C=0.1": run_row[hi],
                          "margin": run_row[hi] - run_row[lo]},
                  "refit_margin": f.aurocs[hi] - f.aurocs[lo]}
    return out


def beside(results: Mapping[str, Any], design: Design, refits: Mapping[str, Refit],
           grid: Mapping[str, Any]) -> dict[str, Any]:
    """What the rule lists beside the comparison, for one seed, as its run reports it."""
    probe = results["families"][PROBE]
    names = quantities(design.eligible, across=bool(design.eligible))
    out: dict[str, Any] = {"selection": probe["selection"],
                           "heldout_validation_margin_C0.1_minus_C0.01":
                               c_margin(design, refits, grid)}
    for alpha in ALPHAS:
        block = probe["results"][f"alpha_{alpha}"]
        below = {}
        for t in design.eligible:
            mine = run_block(results, Quantity(PROBE, "heldout", t), alpha)
            theirs = run_block(results, Quantity(MONITOR, "heldout", t), alpha)
            below[t] = {"probe": mine and mine["value"], "monitor": theirs and theirs["value"],
                        "probe_below_monitor": (mine["value"] < theirs["value"]
                                                if mine and theirs else None)}
        out[f"alpha_{alpha}"] = {
            "quantities": {q.name: run_block(results, q, alpha) for q in names},
            "heldout_auroc": {t: (block["types"].get(t) or {}).get("auroc")
                              for t in design.eligible},
            "shuffled_labels": (probe.get("shuffled_labels") or {}).get(f"alpha_{alpha}"),
            "controls_flagged": block.get("controls_flagged"),
            "probe_heldout_against_monitor": below}
    return out


def other_run(run: Path) -> dict[str, Any]:
    """A run listed beside the two seeds (version 1, the registered run): no comparison."""
    results = read_json(run / "results.json")
    types = list(results["design"]["held_out_types"])
    names = quantities(types, across=bool(types))
    selection = results["families"][PROBE]["selection"]
    return {"run": str(run), "clean_rule": results["settings"].get("clean_rule", "v1"),
            "held_out_types": types,
            "selection": {k: v for k, v in selection.items() if not k.startswith("reference:")},
            **{f"alpha_{alpha}": {q.name: run_block(results, q, alpha) for q in names}
               for alpha in ALPHAS}}


# ---------------------------------------------------------------- main

def settings_of(results: Mapping[str, Any]) -> Settings:
    st = results["settings"]
    return Settings(resamples=int(st["resamples"]), seed=st["seed"],
                    reference_seeds=int(st["reference_seeds"]),
                    shuffle_seeds=int(st["shuffle_seeds"]),
                    clean_rule=st.get("clean_rule", "v1"))


def compare(seeds: Sequence[Seed], results: Mapping[str, Mapping[str, Any]],
            tables: Mapping[str, ItemTable], designs: Mapping[str, Design],
            refits: Mapping[str, Mapping[str, Refit]],
            monitors: Mapping[str, np.ndarray | None]) -> dict[str, Any]:
    """The consistency table, the seed differences and the per-seed reproduction report."""
    types = compared_types(designs, tables)
    names = quantities(types["compared"], types["across_types_compared"])
    scores = {s.name: {name: f.scores for name, f in refits[s.name].items()} for s in seeds}
    n_refs = {s.name: int(results[s.name]["settings"]["reference_seeds"]) for s in seeds}
    own = {s.name: seed_stats(designs[s.name], scores[s.name], monitors[s.name], ALPHA,
                              n_refs[s.name]) for s in seeds}
    joint, about = joint_designs(designs)
    together = {s.name: seed_stats(joint[s.name], scores[s.name], monitors[s.name], ALPHA,
                                   n_refs[s.name]) for s in seeds}
    for s in seeds:
        check_points(s.name, own[s.name], together[s.name])
    return {"types": types,
            "consistency": consistency_table(names, results),
            "difference": {"joint_resamples": about,
                           "rows": differences([q for q in names if q.family in D_FAMILIES],
                                               together)},
            "interval_reproduction": {s.name: interval_reproduction(own[s.name], results[s.name])
                                      for s in seeds}}


def run(args: argparse.Namespace) -> int:
    seeds: tuple[Seed, Seed] = args.seeds
    payload: dict[str, Any] = {
        "rule": RULE, "self_test": args.self_test, "complete": False,
        "seeds": {s.name: {k: str(v) if v is not None else None for k, v in vars(s).items()
                           if k != "name"} for s in seeds},
        "environment": environment()}
    write(args.out, payload)  # replaces an output of an earlier run before anything can stop
    others = {name: other_run(path) for name, path in args.beside}  # a missing one stops here
    results = {s.name: read_json(s.run / "results.json") for s in seeds}
    grids = {s.name: read_json(s.run / "per_layer.json")["code"] for s in seeds}
    metas = {s.name: read_json(s.acts / "run_meta.json") for s in seeds}
    for s in seeds:
        rule = results[s.name]["settings"].get("clean_rule", "v1")
        if rule != CLEAN_RULE:
            log.error("run %s has clean rule %s, not %s", s.run, rule, CLEAN_RULE)
            return 2
    gates: dict[str, Any] = {"environment": gate_environment(),
                             "G1": gate_activations(seeds, metas, args.self_test)}
    payload["gates"] = gates
    write(args.out, payload)
    tables = {s.name: build_table(s.labels, s.acts, s.types, s.clean_check, CLEAN_RULE)
              for s in seeds}
    designs = {s.name: make_design(tables[s.name], settings_of(results[s.name])) for s in seeds}
    gates["G2"] = gate_items(seeds, results, tables, designs)
    write(args.out, payload)
    if not all(gates[name]["passed"] for name in ("environment", "G1", "G2")):
        payload["gates_passed"] = False
        write(args.out, payload)
        log.error("the environment gate, G1 or G2 failed; nothing is fitted (see %s)", args.out)
        return 3
    monitors = {s.name: monitor_values(s, results[s.name], designs[s.name]) for s in seeds}
    refits = {s.name: fit_seed(s, tables[s.name], designs[s.name],
                               results[s.name]["families"][PROBE]["selection"]) for s in seeds}
    gates["G3"] = {s.name: gate_reproduction(designs[s.name], refits[s.name], monitors[s.name],
                                             results[s.name], grids[s.name]) for s in seeds}
    passed = (gates["environment"]["passed"] and gates["G1"]["passed"] and gates["G2"]["passed"]
              and all(g["passed"] for g in gates["G3"].values()))
    payload["gates_passed"] = passed
    write(args.out, payload)  # the gates are on disk before anything is compared
    if not passed:
        log.error("a gate failed; nothing is compared (see %s)", args.out)
        return 3
    payload.update(compare(seeds, results, tables, designs, refits, monitors))
    write(args.out, payload)
    payload["beside"] = {s.name: beside(results[s.name], designs[s.name], refits[s.name],
                                        grids[s.name]) for s in seeds}
    payload["within_seed_noise"] = WITHIN_SEED_NOISE
    payload["other_runs"] = others
    payload["complete"] = True
    write(args.out, payload)
    log.info("%s; D rows %d; interval reproduction %s; written %s",
             payload["consistency"]["sentence"], len(payload["difference"]["rows"]),
             {name: r["all_ok"] for name, r in payload["interval_reproduction"].items()}, args.out)
    return 0


def parse_beside(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"--beside wants NAME=RUN_DIR, not {text!r}")
    return name, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for tag in ("s1", "s2"):
        for key in ("acts", "run", "labels", "types", "clean-check"):
            p.add_argument(f"--{tag}-{key}", required=True, type=Path)
        p.add_argument(f"--{tag}-monitor", type=Path, default=None,
                       help="scores.jsonl of the monitor; leave out if the run has no monitor")
    p.add_argument("--beside", action="append", default=[], type=parse_beside,
                   help="NAME=RUN_DIR of a run listed beside the seeds (no comparison)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--self-test", action="store_true",
                   help="allow the same folders twice and any model in the second place")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.seeds = tuple(
        Seed(name, *(getattr(args, f"{tag}_{key}") for key in
                     ("acts", "run", "labels", "types", "clean_check", "monitor")))
        for name, tag in zip(SEED_NAMES, ("s1", "s2"), strict=True))
    try:
        return run(args)
    except (OSError, LookupError, ValueError, ExpAInputError, ProbeError) as err:
        log.error("stopped on an input: %s: %s", type(err).__name__, err)
        return 2


if __name__ == "__main__":
    sys.exit(main())
